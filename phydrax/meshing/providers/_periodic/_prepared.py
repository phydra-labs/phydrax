#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
from math import prod
from typing import Any, final, overload, TYPE_CHECKING

import equinox as eqx
import numpy as np

from ...._fingerprint import canonical_fingerprint
from ...._physical import SpatialCoordinateContract
from ...._strict import StrictModule
from ...._trainable import NonTrainableState
from ....discretization._cell_geometry import CellGeometrySpec
from ....meshing._certification_schedule import MeshCertificationSchedule
from ....meshing._contracts import (
    SurfaceMeshingSpec,
    VolumeFillStrategy,
    VolumeMeshingSpec,
)
from ....meshing._native_construction import (
    NativeCertificationRequest,
    NativeMeshConstruction,
    NativeMeshOrganization,
)
from ....meshing._organization import (
    MeshAttribute,
    MeshAttributeRole,
    MeshZone,
    MeshZoneRole,
)
from ....meshing._result import MeshingComplianceReport
from ....meshing._scope import MeshingEntityKind, MeshingScope
from ....meshing._sizing import UniformSizeControl
from ....typing import checked
from ..._canonical import canonicalize_cell_mesh
from ..._periodic import periodic_delaunay_mesh, PeriodicPointOrbits
from .._native_options import NativeMeshingOptions
from .._native_periodic_constraints import (
    validate_periodic_mesh_constraints,
    validate_periodic_source_controls,
)
from .._native_periodic_power import periodic_power_mesh
from .._native_periodic_size import (
    periodic_metric_from_uniform_controls,
    periodic_size_compliance,
)
from ._authority import (
    _owner_local_periodic_adaptive_target,
    _owner_local_periodic_assembly_from_state,
    _owner_local_periodic_mesh_authority,
    _owner_local_periodic_source_authority,
    _require_stored_power_face_evidence,
)
from ._controls_adapt import (
    _adapt_periodic_tetrahedra,
    _adapt_periodic_triangles,
    _cell_regions_in_entity_order,
    _minimum_periodic_triangle_angle,
    _periodic_metric_controls,
    _periodic_quotient_entity_ids,
    _periodic_quotient_entity_set_id,
    _publish_algebraic_periodic_carrier,
)
from ._migration import (
    _migrate_owner_local_periodic_delaunay_data,
    _migrate_owner_local_periodic_power_source,
    _partition_owner_local_periodic_power_cells,
)
from ._owner_delaunay import (
    _initial_owner_local_periodic_coordinate_ancestry,
    _owner_local_periodic_candidate_from_mesh_data,
    _owner_local_periodic_delaunay_candidate,
    _owner_local_periodic_delaunay_mesh_data,
    _owner_local_periodic_source_from_view,
)
from ._source import NativePeriodicSource


if TYPE_CHECKING:
    from ...._execution_runtime import ExecutionGroup
    from ....discretization._cell_mesh import CellMesh
    from ....discretization._exact_power_geometry import ExactPowerCellGeometrySource
    from ....discretization._periodic_cell import PeriodicCell
    from ....discretization._view_support import OwnerLocalCellGeometry
    from ....graph._partition import GraphPartitionPlan
    from ....lifecycle import Composition, CompositionEntry
    from ....meshing._controls import RegionControl
    from ..._assembly import MeshAssembly
    from ..._device_adaptation import OwnerLocalPeriodicAdaptiveExecution
    from ..._distribution import OwnerLocalGraphMigrationEvidence
    from ..._lineage import VertexInterpolationStencil
    from ..._periodic import OwnerLocalPeriodicCandidate
    from ._source import _OwnerLocalPeriodicMeshAuthority


@final
class PreparedNativePeriodic(StrictModule, NonTrainableState):
    source: NativePeriodicSource
    specification: SurfaceMeshingSpec | VolumeMeshingSpec
    options: NativeMeshingOptions
    coordinate_contract: SpatialCoordinateContract
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        source: NativePeriodicSource,
        specification: SurfaceMeshingSpec | VolumeMeshingSpec,
        options: NativeMeshingOptions,
        coordinate_contract: SpatialCoordinateContract,
        /,
    ) -> None:
        if not isinstance(specification, (SurfaceMeshingSpec, VolumeMeshingSpec)):
            raise TypeError(
                "specification must be SurfaceMeshingSpec or VolumeMeshingSpec."
            )
        self.source = source
        self.specification = specification
        self.options = options
        self.coordinate_contract = coordinate_contract
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-native-periodic",
                "source_binding": source.binding_id,
                "specification": specification.specification_id,
                "route": options.route,
                "coordinate_contract": coordinate_contract.spatial_id,
            }
        )

    def _admit_owner_local_periodic_request(
        self,
        execution_group: ExecutionGroup,
        graph_partition_plan: GraphPartitionPlan | None,
        /,
    ) -> tuple[
        tuple[int, ...],
        int,
        PeriodicPointOrbits,
        np.ndarray,
        str,
        CompositionEntry,
        Composition,
        str,
    ]:
        """Require one registered group and agree on the authored common request."""
        import jax

        from ...._execution_runtime import ExecutionGroup
        from ....graph._partition import GraphPartitionPlan
        from ....meshing._distribution import (
            _owner_group_allgather,
            _owner_group_fail_if_any,
        )
        from ..._periodic import PeriodicPointOrbits

        point_owners = self.source.point_owner_ranks
        if (
            not isinstance(execution_group, ExecutionGroup)
            or point_owners is None
            or not isinstance(self.source.domain, PeriodicPointOrbits)
        ):
            raise TypeError(
                "Owner-local periodic execution requires an ExecutionGroup and typed point ownership."
            )
        if graph_partition_plan is not None and not isinstance(
            graph_partition_plan, GraphPartitionPlan
        ):
            raise TypeError("graph_partition_plan must be GraphPartitionPlan or None.")
        members = execution_group.spec.process_indices
        devices = execution_group.devices
        if (
            not execution_group.is_member
            or tuple(device.process_index for device in devices) != members
            or jax.process_index() not in members
        ):
            raise ValueError(
                "Owner-local execution does not match its registered process group."
            )
        rank = members.index(jax.process_index())
        domain = self.source.domain
        owner_local_route = self.options.route
        if owner_local_route not in ("periodic_delaunay", "periodic_power"):
            raise ValueError("Owner-local periodic execution requires a periodic route.")
        common_request = canonical_fingerprint(
            {
                "source_id": self.source.source_id,
                "source_revision": self.source.source_revision,
                "periodic_cell": domain.cell.cell_id,
                "specification": self.specification.specification_id,
                "route": owner_local_route,
                "coordinate_contract": self.coordinate_contract.spatial_id,
                "graph_partition_plan": (
                    None if graph_partition_plan is None else graph_partition_plan.plan_id
                ),
            }
        )
        request_records = _owner_group_allgather(
            np.frombuffer(bytes.fromhex(common_request), dtype=np.uint8),
            execution_group,
            "periodic_owner_request",
        )
        if any(
            np.asarray(record, dtype=np.uint8).tobytes().hex() != common_request
            for record in request_records
        ):
            raise ValueError("Owner-local periodic ranks supplied different requests.")
        if graph_partition_plan is not None and (
            graph_partition_plan.part_count != len(members)
        ):
            _owner_group_fail_if_any(
                "GraphPartitionPlan part count differs from the owner group.",
                execution_group,
                "periodic_owner_request",
                "periodic graph partition plan",
            )
        source_entry, source_composition, source_content_id = (
            _owner_local_periodic_source_authority(
                self.source, execution_group, "periodic_owner_source"
            )
        )
        return (
            members,
            rank,
            domain,
            point_owners,
            owner_local_route,
            source_entry,
            source_composition,
            source_content_id,
        )

    def _bootstrap_owner_local_periodic_geometry(
        self,
        domain: PeriodicPointOrbits,
        point_owners: np.ndarray,
        owner_local_route: str,
        source_content_id: str,
        rank: int,
        execution_group: ExecutionGroup,
        /,
    ) -> tuple[
        dict[str, Any],
        dict[str, Any],
        NativePeriodicSource | ExactPowerCellGeometrySource,
        str | None,
        str,
        NativePeriodicSource,
        tuple[Any, ...],
        VertexInterpolationStencil | None,
        tuple[tuple[Fraction, ...], ...] | None,
        tuple[tuple[int, tuple[Fraction, ...]], ...],
    ]:
        """Construct exact local closure or power cells before accepting the common mesh."""
        from ..._distribution import _owner_group_allgather, _owner_group_fail_if_any

        controls = ()
        source_coordinate_stencil: VertexInterpolationStencil | None = None
        exact_vertex_coordinate_offsets: tuple[tuple[Fraction, ...], ...] | None = None
        coordinate_root_bank: tuple[tuple[int, tuple[Fraction, ...]], ...] = ()
        if owner_local_route == "periodic_delaunay":
            local_nonzero_weight = bool(
                self.source.site_weights is not None
                and np.any(np.asarray(self.source.site_weights, dtype=np.float64) != 0.0)
            )
            weight_flags = _owner_group_allgather(
                np.asarray([local_nonzero_weight], dtype=np.bool_),
                execution_group,
                "periodic_owner_weights",
            )
            if np.any(np.asarray(weight_flags, dtype=np.bool_)):
                raise ValueError(
                    "Periodic Delaunay is unweighted; nonzero site weights require periodic_power."
                )
            candidate = _owner_local_periodic_delaunay_candidate(
                self.source,
                point_owners,
                np.asarray(point_owners, dtype=np.int32) == rank,
                rank,
                execution_group,
                source_content_id,
                initial_margin=1.0,
                axis_name="periodic_owner_closure",
            )
            controls = tuple(self.specification.size_controls)
            top_scope = (
                self.specification.scope
                if isinstance(self.specification, SurfaceMeshingSpec)
                else self.specification.boundary_scope
            )
            local_error = None
            for control in controls:
                if not isinstance(control, UniformSizeControl):
                    local_error = "Owner-local periodic controls must be uniform sizes."
                    continue
                if (
                    control.scope.source_id != self.source.source_id
                    or control.scope.source_revision != self.source.source_revision
                    or control.scope.scope_id != top_scope.scope_id
                ):
                    local_error = (
                        "Owner-local periodic size controls must bind the complete "
                        "authored fundamental-domain scope."
                    )
            _owner_group_fail_if_any(
                local_error,
                execution_group,
                "periodic_owner_controls",
                "periodic size-control identity",
            )
            from .._native_periodic_power import (
                _owner_local_periodic_site_weights_for_support,
            )

            final_domain = PeriodicPointOrbits(
                domain.cell, candidate["points"], candidate["point_ids"]
            )
            final_site_weights = _owner_local_periodic_site_weights_for_support(
                self.source,
                candidate["point_ids"],
                candidate["point_owner_ranks"],
                rank,
                execution_group,
                axis_name="periodic_owner_source_weights",
            )
            final_source = NativePeriodicSource(
                final_domain,
                self.source.source_id,
                self.source.source_revision,
                site_weights=final_site_weights,
                point_owner_ranks=candidate["point_owner_ranks"],
            )
            source_authority_value: (
                NativePeriodicSource | ExactPowerCellGeometrySource
            ) = final_source
            source_map_id = None
            source_context_id = final_source.binding_id
            mesh_data = _owner_local_periodic_delaunay_mesh_data(
                final_source, candidate, rank
            )
            source_coordinate_stencil, initial_offsets = (
                _initial_owner_local_periodic_coordinate_ancestry(
                    final_source, mesh_data, domain.cell
                )
            )
            exact_vertex_coordinate_offsets = (
                initial_offsets if source_coordinate_stencil is not None else None
            )
            mesh_data["source_coordinate_stencil"] = source_coordinate_stencil
            mesh_data["exact_vertex_coordinate_offsets"] = exact_vertex_coordinate_offsets
            point_ids = np.asarray(final_domain.point_ids, dtype=np.int64)
            point_coordinates = np.asarray(final_domain.points, dtype=np.float64)
            point_order = np.argsort(point_ids, kind="stable")
            coordinate_root_bank = tuple(
                (
                    int(point_ids[row]),
                    tuple(
                        Fraction.from_float(float(value))
                        for value in point_coordinates[row]
                    ),
                )
                for row in point_order
            )
        else:
            from .._native_periodic_power import (
                _owner_local_periodic_power_candidate,
                _owner_local_periodic_power_mesh_data,
            )

            power = _owner_local_periodic_power_candidate(
                self.source,
                rank,
                execution_group,
                source_content_id,
                axis_name="periodic_owner_power",
            )
            candidate = power["candidate"]
            final_source = power["source"]
            source_map = power["source_map"]
            if source_map is None:
                source_authority_value = final_source
                source_map_id = None
                source_context_id = source_authority_value.binding_id
            else:
                source_authority_value = source_map
                source_map_id = source_map.source_map_id
                context = source_map.periodic_source_context
                if context is None:
                    raise ValueError(
                        "Owner-local periodic power lost its exact source context."
                    )
                source_context_id = context.context_id
            mesh_data = _owner_local_periodic_power_mesh_data(power, rank)
            # Power cells are the authored sites' Laguerre cells; they carry no
            # Delaunay coordinate ancestry.
            source_coordinate_stencil = None
            exact_vertex_coordinate_offsets = None
        return (
            candidate,
            mesh_data,
            source_authority_value,
            source_map_id,
            source_context_id,
            final_source,
            controls,
            source_coordinate_stencil,
            exact_vertex_coordinate_offsets,
            coordinate_root_bank,
        )

    def _accept_bootstrapped_periodic_mesh(
        self,
        source_entry: CompositionEntry,
        source_content_id: str,
        candidate: dict[str, Any],
        mesh_data: dict[str, Any],
        owner_local_route: str,
        source_map_id: str | None,
        source_context_id: str,
        rank: int,
        execution_group: ExecutionGroup,
        /,
    ) -> _OwnerLocalPeriodicMeshAuthority:
        """Check local site coverage before collectively proving initial mesh authority."""
        from ..._distribution import _owner_group_fail_if_any

        cell_ids = np.asarray(mesh_data["cell_ids"], dtype=np.int64)
        cell_owner_ranks = np.asarray(mesh_data["cell_owner_ranks"], dtype=np.int32)
        if owner_local_route == "periodic_delaunay":
            owned_source_ids = np.asarray(candidate["point_ids"], dtype=np.int64)[
                np.asarray(candidate["source_owned"], dtype=np.bool_)
            ]
            owned_vertex_sources = np.asarray(
                mesh_data["vertex_source_ids"], dtype=np.int64
            )[np.asarray(mesh_data["vertex_owner_ranks"], dtype=np.int32) == rank]
            local_error = (
                None
                if np.setdiff1d(owned_source_ids, owned_vertex_sources).size == 0
                else "An owned periodic Delaunay site has no local quotient vertex."
            )
        else:
            owned_source_ids = np.asarray(candidate["point_ids"], dtype=np.int64)[
                np.asarray(candidate["source_owned"], dtype=np.bool_)
            ]
            owned_cells = cell_ids[cell_owner_ranks == rank]
            local_error = (
                None
                if np.unique(owned_cells).size == owned_cells.size
                and np.setdiff1d(owned_cells, owned_source_ids).size == 0
                else "An owner-local power cell lacks one unique authored site."
            )
        _owner_group_fail_if_any(
            local_error,
            execution_group,
            "periodic_owner_acceptance",
            "periodic source coverage",
        )
        return _owner_local_periodic_mesh_authority(
            mesh_data,
            self.source,
            candidate,
            source_entry,
            source_content_id,
            self.coordinate_contract.spatial_id,
            self.specification.specification_id,
            owner_local_route,
            source_map_id,
            source_context_id,
            rank,
            execution_group,
            "periodic_owner_acceptance",
        )

    def _stage_owner_local_delaunay_graph(
        self,
        final_source: NativePeriodicSource,
        candidate: dict[str, Any],
        local_periodic_candidate: OwnerLocalPeriodicCandidate,
        mesh_data: dict[str, Any],
        mesh_authority: _OwnerLocalPeriodicMeshAuthority,
        source_entry: CompositionEntry,
        source_content_id: str,
        graph_partition_plan: GraphPartitionPlan,
        rank: int,
        execution_group: ExecutionGroup,
        periodic_cell: PeriodicCell,
        /,
    ) -> tuple[
        dict[str, Any],
        dict[str, Any],
        NativePeriodicSource,
        _OwnerLocalPeriodicMeshAuthority,
        VertexInterpolationStencil | None,
        tuple[tuple[Fraction, ...], ...] | None,
        tuple[tuple[int, tuple[Fraction, ...]], ...],
        OwnerLocalGraphMigrationEvidence,
        OwnerLocalPeriodicCandidate,
    ]:
        """Migrate exact Delaunay rows and reprove invariant quotient authority."""
        from ..._distribution import _owner_group_fail_if_any

        members = execution_group.spec.process_indices
        dimension = periodic_cell.ambient_dimension
        owner_local_route = "periodic_delaunay"
        source_map_id = None
        from ..._distribution import (
            _partition_owner_local_periodic_candidate,
            OwnerLocalGraphMigrationEvidence,
        )

        source_candidate_id = local_periodic_candidate.candidate_id
        source_mesh_authority = mesh_authority
        graph_result = _partition_owner_local_periodic_candidate(
            local_periodic_candidate,
            graph_partition_plan,
            execution_group,
            axis_name="periodic_owner_graph_partition",
        )
        final_source, mesh_data, target_cell_ids = (
            _migrate_owner_local_periodic_delaunay_data(
                final_source,
                local_periodic_candidate,
                mesh_data,
                graph_result,
                rank,
                execution_group,
                "periodic_owner_graph_migration",
            )
        )
        if not isinstance(final_source.domain, PeriodicPointOrbits):
            raise TypeError("Periodic graph migration lost its point-orbit source.")
        final_domain = final_source.domain
        candidate = dict(candidate)
        candidate["points"] = np.asarray(final_domain.points, dtype=np.float64)
        candidate["point_ids"] = np.asarray(final_domain.point_ids, dtype=np.int64)
        candidate["point_owner_ranks"] = np.asarray(
            final_source.point_owner_ranks, dtype=np.int32
        )
        candidate["source_owned"] = candidate["point_owner_ranks"] == rank
        source_context_id = final_source.binding_id
        # The compact view keeps the authored source as its source value;
        # migration lives only in the actual geometry authority. The
        # migrated bank must still carry the same authored content.
        _, _, renewed_source_content_id = _owner_local_periodic_source_authority(
            final_source,
            execution_group,
            "periodic_owner_graph_source",
        )
        if renewed_source_content_id != source_content_id:
            raise ValueError(
                "Graph repartition changed authored periodic source identity."
            )
        source_coordinate_stencil = mesh_data["source_coordinate_stencil"]
        exact_vertex_coordinate_offsets = mesh_data["exact_vertex_coordinate_offsets"]
        point_ids = np.asarray(final_domain.point_ids, dtype=np.int64)
        point_coordinates = np.asarray(final_domain.points, dtype=np.float64)
        coordinate_root_bank = tuple(
            (
                int(point_ids[row]),
                tuple(
                    Fraction.from_float(float(value)) for value in point_coordinates[row]
                ),
            )
            for row in np.argsort(point_ids, kind="stable")
        )
        migrated_authority = _owner_local_periodic_mesh_authority(
            mesh_data,
            self.source,
            candidate,
            source_entry,
            source_content_id,
            self.coordinate_contract.spatial_id,
            self.specification.specification_id,
            owner_local_route,
            source_map_id,
            source_context_id,
            rank,
            execution_group,
            "periodic_owner_graph_migration_authority",
        )
        final_source = mesh_data.get("expanded_source_authority", final_source)
        source_coordinate_stencil = mesh_data.get(
            "source_coordinate_stencil", source_coordinate_stencil
        )
        exact_vertex_coordinate_offsets = mesh_data.get(
            "exact_vertex_coordinate_offsets", exact_vertex_coordinate_offsets
        )
        local_error = (
            None
            if migrated_authority.topology_id == source_mesh_authority.topology_id
            and migrated_authority.geometry_id == source_mesh_authority.geometry_id
            and migrated_authority.face_coverage_id
            == source_mesh_authority.face_coverage_id
            else "Graph migration changed periodic topology, exact geometry, or facet coverage."
        )
        _owner_group_fail_if_any(
            local_error,
            execution_group,
            "periodic_owner_graph_migration_identity",
            "periodic graph migration identity",
        )
        mesh_authority = migrated_authority
        owner_directory = mesh_authority.owner_directory
        graph_migration_evidence = OwnerLocalGraphMigrationEvidence(
            graph_result,
            source_candidate_id,
            source_mesh_authority.part_id,
            source_mesh_authority.face_coverage_id,
            source_mesh_authority.owner_directory.directory_id,
            mesh_authority.part_id,
            owner_directory.directory_id,
            execution_group.spec.group_id,
            rank,
            len(members),
            target_cell_ids,
        )
        local_periodic_candidate = _owner_local_periodic_candidate_from_mesh_data(
            final_source,
            candidate["candidate_revision_id"],
            mesh_data,
            mesh_authority,
            source_entry,
            source_content_id,
            self.coordinate_contract.spatial_id,
            rank,
            len(members),
            dimension,
            periodic_cell,
        )
        return (
            candidate,
            mesh_data,
            final_source,
            mesh_authority,
            source_coordinate_stencil,
            exact_vertex_coordinate_offsets,
            coordinate_root_bank,
            graph_migration_evidence,
            local_periodic_candidate,
        )

    def _stage_owner_local_periodic_size_adaptation(
        self,
        local_periodic_candidate: OwnerLocalPeriodicCandidate,
        final_source: NativePeriodicSource,
        candidate: dict[str, Any],
        source_entry: CompositionEntry,
        source_content_id: str,
        source_map_id: str | None,
        source_context_id: str,
        source_coordinate_stencil: VertexInterpolationStencil | None,
        exact_vertex_coordinate_offsets: tuple[tuple[Fraction, ...], ...] | None,
        coordinate_root_bank: tuple[tuple[int, tuple[Fraction, ...]], ...],
        graph_partition_plan: GraphPartitionPlan | None,
        rank: int,
        execution_group: ExecutionGroup,
        periodic_cell: PeriodicCell,
        /,
    ) -> tuple[
        OwnerLocalPeriodicAdaptiveExecution,
        dict[str, Any],
        _OwnerLocalPeriodicMeshAuthority,
        NativePeriodicSource,
        VertexInterpolationStencil | None,
        tuple[tuple[Fraction, ...], ...] | None,
    ]:
        """Bind adapted quotient size and exact coordinate ancestry before publication."""
        owner_local_route = "periodic_delaunay"
        from ..._device_adaptation import _adapt_owner_local_periodic

        adaptive_execution = _adapt_owner_local_periodic(
            local_periodic_candidate,
            self.specification,
            execution_group,
            rank,
            axis_name="periodic_owner_adaptation",
            graph_partition_plan=graph_partition_plan,
        )
        (
            mesh_data,
            mesh_authority,
            source_coordinate_stencil,
            exact_vertex_coordinate_offsets,
        ) = _owner_local_periodic_adaptive_target(
            adaptive_execution,
            source_coordinate_stencil,
            exact_vertex_coordinate_offsets,
            coordinate_root_bank,
            self.source,
            candidate,
            source_entry,
            source_content_id,
            self.coordinate_contract.spatial_id,
            self.specification.specification_id,
            owner_local_route,
            source_map_id,
            source_context_id,
            rank,
            execution_group,
            periodic_cell,
        )
        final_source = mesh_data.get("expanded_source_authority", final_source)
        face_coverage_id = mesh_authority.face_coverage_id
        shell_certificate = dict(candidate["periodic_shell_certificate"])
        shell_certificate["exact_fundamental_volume"] = (
            mesh_authority.exact_volume.numerator,
            mesh_authority.exact_volume.denominator,
        )
        shell_certificate["expected_fundamental_volume"] = (
            mesh_authority.expected_volume.numerator,
            mesh_authority.expected_volume.denominator,
        )
        shell_certificate["quotient_face_coverage_id"] = face_coverage_id
        shell_certificate["size_evidence_id"] = (
            adaptive_execution.size_evidence.evidence_id
        )
        candidate["periodic_shell_certificate"] = shell_certificate
        return (
            adaptive_execution,
            mesh_data,
            mesh_authority,
            final_source,
            source_coordinate_stencil,
            exact_vertex_coordinate_offsets,
        )

    def _stage_owner_local_power_graph(
        self,
        final_source: NativePeriodicSource,
        candidate: dict[str, Any],
        mesh_data: dict[str, Any],
        mesh_authority: _OwnerLocalPeriodicMeshAuthority,
        source_content_id: str,
        graph_partition_plan: GraphPartitionPlan,
        rank: int,
        execution_group: ExecutionGroup,
        /,
    ) -> tuple[
        dict[str, Any],
        dict[str, Any],
        NativePeriodicSource | ExactPowerCellGeometrySource,
        str | None,
        str,
        _OwnerLocalPeriodicMeshAuthority,
        CompositionEntry,
        Composition,
        str,
        OwnerLocalGraphMigrationEvidence,
    ]:
        """Migrate authored power sites, then reprove regenerated cells and authority."""
        from ..._distribution import _owner_group_fail_if_any
        from .._native_periodic_power import (
            _owner_local_periodic_power_candidate,
            _owner_local_periodic_power_mesh_data,
        )

        members = execution_group.spec.process_indices
        owner_local_route = "periodic_power"
        from ..._distribution import OwnerLocalGraphMigrationEvidence

        source_mesh_authority = mesh_authority
        source_candidate_id = str(candidate["candidate_revision_id"])
        graph_result = _partition_owner_local_periodic_power_cells(
            mesh_data,
            graph_partition_plan,
            execution_group,
            axis_name="periodic_owner_power_graph_partition",
        )
        migrated_source, target_site_ids, target_active_cell_ids = (
            _migrate_owner_local_periodic_power_source(
                final_source,
                candidate["point_ids"],
                candidate["point_owner_ranks"],
                candidate["source_owned"],
                graph_result,
                rank,
                execution_group,
                axis_name="periodic_owner_power_source_migration",
            )
        )
        power = _owner_local_periodic_power_candidate(
            migrated_source,
            rank,
            execution_group,
            source_content_id,
            axis_name="periodic_owner_power_graph_regeneration",
        )
        candidate = power["candidate"]
        final_power_source = power["source"]
        regenerated_owned_ids = np.asarray(
            final_power_source.domain.point_ids, dtype=np.int64
        )[np.asarray(final_power_source.point_owner_ranks, dtype=np.int32) == rank]
        local_error = (
            None
            if np.array_equal(
                np.sort(regenerated_owned_ids),
                np.sort(target_site_ids),
            )
            else "Rebuilt periodic power source omitted or duplicated an authored site."
        )
        _owner_group_fail_if_any(
            local_error,
            execution_group,
            "periodic_owner_power_source_rows",
            "periodic power source row coverage",
        )
        renewed_source_entry, renewed_source_composition, renewed_content_id = (
            _owner_local_periodic_source_authority(
                final_power_source,
                execution_group,
                "periodic_owner_power_source_rebind",
            )
        )
        local_error = (
            None
            if renewed_content_id == source_content_id
            else "Periodic power ownership migration changed authored source identity."
        )
        _owner_group_fail_if_any(
            local_error,
            execution_group,
            "periodic_owner_power_source_rebind",
            "periodic power source identity",
        )
        source_entry = renewed_source_entry
        source_composition = renewed_source_composition
        source_content_id = renewed_content_id
        source_map = power["source_map"]
        if source_map is None:
            source_authority_value = final_power_source
            source_map_id = None
            source_context_id = final_power_source.binding_id
        else:
            source_authority_value = source_map
            source_map_id = source_map.source_map_id
            context = source_map.periodic_source_context
            if context is None:
                raise ValueError(
                    "Repartitioned periodic power lost its exact source context."
                )
            source_context_id = context.context_id
        mesh_data = _owner_local_periodic_power_mesh_data(power, rank)
        local_error = (
            None
            if np.array_equal(
                np.sort(
                    np.asarray(mesh_data["cell_ids"], dtype=np.int64)[
                        np.asarray(mesh_data["owned"], dtype=np.bool_)
                    ]
                ),
                np.sort(np.asarray(target_active_cell_ids, dtype=np.int64)),
            )
            else "Rebuilt periodic power cells differ from graph target ownership."
        )
        _owner_group_fail_if_any(
            local_error,
            execution_group,
            "periodic_owner_power_graph_cells",
            "periodic power graph cell ownership",
        )
        migrated_authority = _owner_local_periodic_mesh_authority(
            mesh_data,
            self.source,
            candidate,
            source_entry,
            source_content_id,
            self.coordinate_contract.spatial_id,
            self.specification.specification_id,
            owner_local_route,
            source_map_id,
            source_context_id,
            rank,
            execution_group,
            "periodic_owner_power_graph_authority",
        )
        local_error = (
            None
            if migrated_authority.topology_id == source_mesh_authority.topology_id
            and migrated_authority.geometry_id == source_mesh_authority.geometry_id
            and migrated_authority.periodic_topology_id
            == source_mesh_authority.periodic_topology_id
            and migrated_authority.face_coverage_id
            == source_mesh_authority.face_coverage_id
            else "Periodic power graph repartition changed quotient geometry or coverage."
        )
        _owner_group_fail_if_any(
            local_error,
            execution_group,
            "periodic_owner_power_graph_identity",
            "periodic power graph identity",
        )
        mesh_authority = migrated_authority
        face_coverage_id = mesh_authority.face_coverage_id
        owner_directory = mesh_authority.owner_directory
        graph_migration_evidence = OwnerLocalGraphMigrationEvidence(
            graph_result,
            source_candidate_id,
            source_mesh_authority.part_id,
            source_mesh_authority.face_coverage_id,
            source_mesh_authority.owner_directory.directory_id,
            mesh_authority.part_id,
            owner_directory.directory_id,
            execution_group.spec.group_id,
            rank,
            len(members),
            mesh_data["graph_cell_ids"],
        )
        shell_certificate = dict(candidate["periodic_shell_certificate"])
        shell_certificate["exact_fundamental_volume"] = (
            mesh_authority.exact_volume.numerator,
            mesh_authority.exact_volume.denominator,
        )
        shell_certificate["expected_fundamental_volume"] = (
            mesh_authority.expected_volume.numerator,
            mesh_authority.expected_volume.denominator,
        )
        shell_certificate["quotient_face_coverage_id"] = face_coverage_id
        candidate["periodic_shell_certificate"] = shell_certificate
        return (
            candidate,
            mesh_data,
            source_authority_value,
            source_map_id,
            source_context_id,
            mesh_authority,
            source_entry,
            source_composition,
            source_content_id,
            graph_migration_evidence,
        )

    def _execute_owner_local(
        self,
        execution_group: ExecutionGroup,
        /,
        *,
        graph_partition_plan: GraphPartitionPlan | None = None,
    ) -> MeshAssembly:
        (
            members,
            rank,
            domain,
            point_owners,
            owner_local_route,
            source_entry,
            source_composition,
            source_content_id,
        ) = self._admit_owner_local_periodic_request(
            execution_group, graph_partition_plan
        )
        dimension = domain.ambient_dimension
        (
            candidate,
            mesh_data,
            source_authority_value,
            source_map_id,
            source_context_id,
            final_source,
            controls,
            source_coordinate_stencil,
            exact_vertex_coordinate_offsets,
            coordinate_root_bank,
        ) = self._bootstrap_owner_local_periodic_geometry(
            domain,
            point_owners,
            owner_local_route,
            source_content_id,
            rank,
            execution_group,
        )
        mesh_authority = self._accept_bootstrapped_periodic_mesh(
            source_entry,
            source_content_id,
            candidate,
            mesh_data,
            owner_local_route,
            source_map_id,
            source_context_id,
            rank,
            execution_group,
        )
        if owner_local_route == "periodic_delaunay":
            # The Delaunay neighbor halo may have grown the resident source bank.
            final_source = mesh_data.get("expanded_source_authority", final_source)
            source_authority_value = final_source
            source_context_id = final_source.binding_id
            final_domain = final_source.domain
            source_coordinate_stencil = mesh_data.get(
                "source_coordinate_stencil", source_coordinate_stencil
            )
            exact_vertex_coordinate_offsets = mesh_data.get(
                "exact_vertex_coordinate_offsets", exact_vertex_coordinate_offsets
            )
            point_ids = np.asarray(final_domain.point_ids, dtype=np.int64)
            point_coordinates = np.asarray(final_domain.points, dtype=np.float64)
            coordinate_root_bank = tuple(
                (
                    int(point_ids[row]),
                    tuple(
                        Fraction.from_float(float(value))
                        for value in point_coordinates[row]
                    ),
                )
                for row in np.argsort(point_ids, kind="stable")
            )
        face_coverage_id = mesh_authority.face_coverage_id
        shell_certificate = dict(candidate["periodic_shell_certificate"])
        shell_certificate["exact_fundamental_volume"] = (
            mesh_authority.exact_volume.numerator,
            mesh_authority.exact_volume.denominator,
        )
        shell_certificate["expected_fundamental_volume"] = (
            mesh_authority.expected_volume.numerator,
            mesh_authority.expected_volume.denominator,
        )
        shell_certificate["quotient_face_coverage_id"] = face_coverage_id
        candidate["periodic_shell_certificate"] = shell_certificate
        adaptive_execution: OwnerLocalPeriodicAdaptiveExecution | None = None
        graph_migration_evidence: OwnerLocalGraphMigrationEvidence | None = None
        if owner_local_route == "periodic_delaunay":
            local_periodic_candidate = _owner_local_periodic_candidate_from_mesh_data(
                final_source,
                candidate["candidate_revision_id"],
                mesh_data,
                mesh_authority,
                source_entry,
                source_content_id,
                self.coordinate_contract.spatial_id,
                rank,
                len(members),
                dimension,
                domain.cell,
            )
            if graph_partition_plan is not None:
                (
                    candidate,
                    mesh_data,
                    final_source,
                    mesh_authority,
                    source_coordinate_stencil,
                    exact_vertex_coordinate_offsets,
                    coordinate_root_bank,
                    graph_migration_evidence,
                    local_periodic_candidate,
                ) = self._stage_owner_local_delaunay_graph(
                    final_source,
                    candidate,
                    local_periodic_candidate,
                    mesh_data,
                    mesh_authority,
                    source_entry,
                    source_content_id,
                    graph_partition_plan,
                    rank,
                    execution_group,
                    domain.cell,
                )
                source_authority_value = final_source
                source_context_id = final_source.binding_id
            shell_certificate = dict(candidate["periodic_shell_certificate"])
            shell_certificate["owner_local_candidate_id"] = (
                local_periodic_candidate.candidate_id
            )
            candidate["periodic_shell_certificate"] = shell_certificate
            # A base specification without size controls publishes the exact
            # owner-local Delaunay candidate; size controls request adaptation.
            if controls:
                (
                    adaptive_execution,
                    mesh_data,
                    mesh_authority,
                    final_source,
                    source_coordinate_stencil,
                    exact_vertex_coordinate_offsets,
                ) = self._stage_owner_local_periodic_size_adaptation(
                    local_periodic_candidate,
                    final_source,
                    candidate,
                    source_entry,
                    source_content_id,
                    source_map_id,
                    source_context_id,
                    source_coordinate_stencil,
                    exact_vertex_coordinate_offsets,
                    coordinate_root_bank,
                    graph_partition_plan,
                    rank,
                    execution_group,
                    domain.cell,
                )
                source_authority_value = final_source
                source_context_id = final_source.binding_id
        elif graph_partition_plan is not None:
            (
                candidate,
                mesh_data,
                source_authority_value,
                source_map_id,
                source_context_id,
                mesh_authority,
                source_entry,
                source_composition,
                source_content_id,
                graph_migration_evidence,
            ) = self._stage_owner_local_power_graph(
                final_source,
                candidate,
                mesh_data,
                mesh_authority,
                source_content_id,
                graph_partition_plan,
                rank,
                execution_group,
            )
        return _owner_local_periodic_assembly_from_state(
            self.source,
            self.specification,
            self.coordinate_contract,
            source_entry,
            source_composition,
            source_authority_value,
            owner_local_route,
            candidate,
            mesh_data,
            mesh_authority,
            source_map_id,
            source_context_id,
            rank,
            execution_group,
            source_coordinate_stencil,
            exact_vertex_coordinate_offsets,
            graph_migration_evidence,
            adaptive_execution,
            graph_partition_plan=graph_partition_plan,
            axis_name="periodic_owner",
        )

    def _prepare_serial_periodic_carrier(
        self, /
    ) -> tuple[
        CellMesh,
        CellGeometrySpec | None,
        CellMesh | None,
        CellGeometrySpec | None,
        np.ndarray,
        str,
        np.ndarray | None,
    ]:
        """Construct authored points or bind the canonical represented quotient carrier."""
        constructed_geometry = None
        if isinstance(self.source.domain, PeriodicPointOrbits):
            constructed = (
                periodic_power_mesh(
                    self.source.domain,
                    self.source.site_weights,
                    source_id=self.source.source_id,
                    source_revision=self.source.source_revision,
                )
                if self.options.route == "periodic_power"
                else periodic_delaunay_mesh(self.source.domain)
            )
            mesh = canonicalize_cell_mesh(constructed.mesh)
            constructed_geometry = constructed.geometry
            if constructed_geometry is not None:
                constructed_geometry.resolve(mesh)
            if self.options.route == "periodic_power":
                from ....discretization._exact_power_geometry import (
                    ExactPowerCellGeometrySource,
                )

                if constructed_geometry is None:
                    raise ValueError(
                        "Periodic power construction requires its exact geometry map."
                    )
                source_map = constructed_geometry.source_map
                if not isinstance(source_map, ExactPowerCellGeometrySource):
                    raise TypeError(
                        "Periodic power geometry must retain ExactPowerCellGeometrySource."
                    )
                source_map.require_periodic_mesh(mesh)
            source_mesh = None
            source_geometry = None
            source_ids = np.asarray(self.source.scope_entity_ids(0), dtype=np.int64)
            source_size_entity_set_id = self.source.scope_entity_set_id(0)
            source_regions = None
        else:
            original_mesh = self.source.domain
            mesh = canonicalize_cell_mesh(original_mesh)
            source_mesh = mesh
            source_geometry = CellGeometrySpec.affine(mesh)
            source_ids = _periodic_quotient_entity_ids(mesh, 0)
            source_size_entity_set_id = _periodic_quotient_entity_set_id(mesh, 0)
            source_regions = None
            if self.source.cell_regions is not None:
                original_regions = _cell_regions_in_entity_order(
                    original_mesh, self.source.cell_regions
                )
                original_ids = np.asarray(
                    original_mesh.entity_set(
                        original_mesh.topological_dimension
                    ).entity_ids,
                    dtype=np.int64,
                )
                region_by_id = {
                    int(identifier): int(region)
                    for identifier, region in zip(
                        original_ids, original_regions, strict=True
                    )
                }
                source_regions = np.asarray(
                    [
                        region_by_id[int(identifier)]
                        for block in mesh.blocks
                        for identifier in np.asarray(block.global_ids, dtype=np.int64)
                    ],
                    dtype=np.int64,
                )
        return (
            mesh,
            constructed_geometry,
            source_mesh,
            source_geometry,
            source_ids,
            source_size_entity_set_id,
            source_regions,
        )

    def _adapt_serial_periodic_carrier(
        self,
        mesh: CellMesh,
        constructed_geometry: CellGeometrySpec | None,
        source_regions: np.ndarray | None,
        /,
    ) -> tuple[
        CellMesh,
        CellGeometrySpec | None,
        tuple[np.ndarray, ...] | None,
        np.ndarray | None,
        dict[int, RegionControl],
    ]:
        """Apply the exact algebraic or dimension-specific metric route before certification."""
        target_scope_ids = None
        if self.options.route == "periodic_power":
            region_by_code = {}
            target_regions = None
        else:
            metric_controls = _periodic_metric_controls(
                self.source, self.specification, mesh, source_regions
            )
            region_by_code = metric_controls[4]
            algebraic_carrier = None
            policy = self.specification.size_compliance
            specification = self.specification
            if (
                mesh.topological_dimension == 2
                and isinstance(specification, SurfaceMeshingSpec)
                and policy.absolute_tolerance == 0.0
                and policy.relative_tolerance == 0.0
            ):
                from .._native_periodic_algebraic import (
                    construct_exact_algebraic_carrier,
                    construct_orbit_lattice_band_carrier,
                    prove_orbit_lattice_bands,
                    prove_source_action_bands,
                )

                if isinstance(self.source.domain, PeriodicPointOrbits):
                    if prove_orbit_lattice_bands(self.source, specification) is not None:
                        algebraic_carrier = construct_orbit_lattice_band_carrier(
                            self.source, specification
                        )
                elif prove_source_action_bands(self.source, specification):
                    algebraic_carrier = construct_exact_algebraic_carrier(
                        self.source, specification
                    )
            if algebraic_carrier is not None:
                mesh, constructed_geometry, algebraic_regions = (
                    _publish_algebraic_periodic_carrier(self.source, algebraic_carrier)
                )
                quotient_ids = _periodic_quotient_entity_ids(mesh, 0)
                target_scope_ids = tuple(
                    quotient_ids for _ in self.specification.size_controls
                )
                target_regions = algebraic_regions if source_regions is not None else None
            elif mesh.topological_dimension == 2:
                (
                    mesh,
                    target_scope_ids,
                    target_regions,
                    _,
                    region_by_code,
                ) = _adapt_periodic_triangles(
                    self.source,
                    self.specification,
                    mesh,
                    source_regions,
                    metric_controls,
                )
            elif mesh.topological_dimension == 3:
                (
                    mesh,
                    target_scope_ids,
                    target_regions,
                    _,
                    region_by_code,
                ) = _adapt_periodic_tetrahedra(
                    self.source,
                    self.specification,
                    mesh,
                    source_regions,
                    metric_controls,
                    self.coordinate_contract,
                )
            else:
                raise ValueError(
                    "Periodic Delaunay metric adaptation requires dimension two or three."
                )
        return (
            mesh,
            constructed_geometry,
            target_scope_ids,
            target_regions,
            region_by_code,
        )

    @overload
    def execute(self, /) -> NativeMeshConstruction: ...

    @overload
    def execute(
        self,
        /,
        *,
        execution_group: ExecutionGroup,
        graph_partition_plan: GraphPartitionPlan | None = None,
    ) -> MeshAssembly: ...

    def execute(
        self,
        /,
        *,
        execution_group: ExecutionGroup | None = None,
        graph_partition_plan: GraphPartitionPlan | None = None,
    ) -> NativeMeshConstruction | MeshAssembly:
        from ...._execution_runtime import ExecutionGroup
        from ....graph._partition import GraphPartitionPlan

        if execution_group is not None and not isinstance(
            execution_group, ExecutionGroup
        ):
            raise TypeError("execution_group must be the current ExecutionGroup.")
        if graph_partition_plan is not None and not isinstance(
            graph_partition_plan, GraphPartitionPlan
        ):
            raise TypeError("graph_partition_plan must be GraphPartitionPlan or None.")
        if graph_partition_plan is not None and execution_group is None:
            raise ValueError("graph_partition_plan requires an ExecutionGroup.")
        if self.source.point_owner_ranks is not None:
            if execution_group is None:
                raise ValueError(
                    "Owner-local periodic plans require the current ExecutionGroup."
                )
            return self._execute_owner_local(
                execution_group,
                graph_partition_plan=graph_partition_plan,
            )
        if execution_group is not None:
            raise ValueError(
                "execution_group applies only to an owner-local periodic source."
            )
        if graph_partition_plan is not None:
            raise ValueError(
                "graph_partition_plan applies only to an owner-local periodic source."
            )
        (
            mesh,
            constructed_geometry,
            source_mesh,
            source_geometry,
            source_ids,
            source_size_entity_set_id,
            source_regions,
        ) = self._prepare_serial_periodic_carrier()
        mesh, constructed_geometry, target_scope_ids, target_regions, region_by_code = (
            self._adapt_serial_periodic_carrier(
                mesh, constructed_geometry, source_regions
            )
        )
        region_by_target_id = None
        if target_regions is not None:
            old_cell_ids = np.asarray(
                mesh.entity_set(mesh.topological_dimension).entity_ids, dtype=np.int64
            )
            region_by_target_id = {
                int(identifier): int(region)
                for identifier, region in zip(old_cell_ids, target_regions, strict=True)
            }
        canonical_mesh = canonicalize_cell_mesh(mesh)
        if canonical_mesh is not mesh:
            mesh = canonical_mesh
            if region_by_target_id is not None:
                canonical_cell_ids = np.asarray(
                    mesh.entity_set(mesh.topological_dimension).entity_ids, dtype=np.int64
                )
                if set(region_by_target_id) != set(map(int, canonical_cell_ids)):
                    raise ValueError(
                        "Periodic material IDs changed during canonicalization."
                    )
                target_regions = np.asarray(
                    [
                        region_by_target_id[int(identifier)]
                        for identifier in canonical_cell_ids
                    ],
                    dtype=np.int64,
                )
        if self.options.route == "periodic_power":
            requested, achieved, issues = (), (), ()
        else:
            requested, achieved, issues = periodic_size_compliance(
                mesh,
                self.specification,
                self.source.source_id,
                self.source.source_revision,
                source_ids,
                source_entity_set_id=source_size_entity_set_id,
                target_scope_entity_ids=target_scope_ids,
            )
        if (
            isinstance(self.specification, SurfaceMeshingSpec)
            and self.specification.quality_target is not None
        ):
            quality = self.specification.quality_target
            minimum_angle = _minimum_periodic_triangle_angle(mesh)
            requested = (*requested, ("minimum_angle", float(quality.minimum_angle)))
            achieved = (*achieved, ("minimum_angle", minimum_angle))
            if quality.hard and minimum_angle < quality.minimum_angle:
                issues = (*issues, "minimum_angle")
        compliance = MeshingComplianceReport(
            self.specification.specification_id,
            issues=issues,
            requested=requested,
            achieved=achieved,
        )
        certification = NativeCertificationRequest(
            MeshCertificationSchedule("periodic"),
            self.source.source_id,
            self.source.source_revision,
        )
        attributes = ()
        zones = []
        if target_regions is not None:
            cell_entities = mesh.entity_set(mesh.topological_dimension)
            scope = MeshingScope.whole(mesh, mesh.topological_dimension)
            if scope.entity_set_id != cell_entities.entity_set_id:
                raise ValueError(
                    "Periodic material scope does not match the adapted cell set."
                )
            attributes = (
                MeshAttribute(
                    "periodic-material-id",
                    MeshAttributeRole.MATERIAL,
                    scope,
                    target_regions,
                ),
            )
            target_cell_ids = np.asarray(cell_entities.entity_ids, dtype=np.int64)
            for code, control in sorted(region_by_code.items()):
                ids = target_cell_ids[np.asarray(target_regions, dtype=np.int64) == code]
                if ids.size == 0:
                    raise ValueError(
                        "Periodic adaptation removed a declared material region."
                    )
                zone_scope = MeshingScope(
                    mesh.mesh_id,
                    mesh.numeric_version,
                    MeshingEntityKind.MESH,
                    mesh.topological_dimension,
                    cell_entities.entity_set_id,
                    ids,
                )
                zones.append(
                    MeshZone(
                        control.region_name,
                        MeshZoneRole.REGION,
                        zone_scope,
                        material_id=control.material_id,
                        region_role=control.role,
                    )
                )
        if self.options.route == "periodic_power" and constructed_geometry is None:
            raise ValueError(
                "Periodic power construction requires its exact geometry map."
            )
        geometry = (
            CellGeometrySpec.affine(mesh)
            if constructed_geometry is None
            else constructed_geometry
        )
        return NativeMeshConstruction(
            mesh,
            self.coordinate_contract,
            compliance,
            certification,
            geometry=geometry,
            organization=NativeMeshOrganization(
                attributes=attributes, zones=tuple(zones)
            ),
            source_mesh=source_mesh,
            source_geometry=source_geometry,
        )


@checked
def prepare_native_periodic(
    source: NativePeriodicSource,
    specification: SurfaceMeshingSpec | VolumeMeshingSpec,
    options: NativeMeshingOptions,
    coordinate_contract: SpatialCoordinateContract,
    /,
) -> PreparedNativePeriodic:
    source.validate_restored()
    if not isinstance(specification, (SurfaceMeshingSpec, VolumeMeshingSpec)):
        raise TypeError("specification must be SurfaceMeshingSpec or VolumeMeshingSpec.")
    if not isinstance(options, NativeMeshingOptions) or options.route not in (
        "periodic_delaunay",
        "periodic_power",
    ):
        raise ValueError("options must select periodic_delaunay or periodic_power.")
    dimension = source.ambient_dimension
    owner_local = source.point_owner_ranks is not None
    if (
        specification.target.topological_dimension != dimension
        or specification.target.ambient_dimension != dimension
    ):
        raise ValueError(
            "Periodic meshing requires a full-dimensional target matching the source lattice."
        )
    if specification.target.geometry_order != 1:
        raise ValueError(
            "Periodic meshing supports affine (geometry_order=1) cells only."
        )
    periodic_power = options.route == "periodic_power"
    families = specification.target.cell_families
    if periodic_power:
        if (
            not isinstance(source.domain, PeriodicPointOrbits)
            or dimension != 3
            or not isinstance(specification, VolumeMeshingSpec)
            or specification.fill_strategy is not VolumeFillStrategy.POLYHEDRAL
            or set(families.required) != {"polyhedron"}
        ):
            raise ValueError(
                "Periodic power requires a 3D point-orbit source and an exclusively polyhedral volume target."
            )
        if specification.size_controls:
            raise ValueError(
                "Periodic power has no site-size adaptation route; size controls must be absent."
            )
        required_kind = "polyhedron"
    else:
        required_kind = {2: "triangle", 3: "tetrahedron"}.get(dimension)
        if required_kind is None or set(families.required) != {required_kind}:
            raise ValueError(
                "Periodic Delaunay requires only the corresponding simplex family as its required target."
            )
    size_controls = tuple(
        control
        for control in specification.size_controls
        if isinstance(control, UniformSizeControl)
    )
    if len(size_controls) != len(specification.size_controls):
        raise ValueError("Periodic adaptation supports only uniform size controls.")
    if specification.maximum_deviation is not None:
        raise ValueError(
            "Periodic point or mesh sources have no analytic CAD deviation authority."
        )
    scope = (
        specification.scope
        if isinstance(specification, SurfaceMeshingSpec)
        else specification.boundary_scope
    )
    domain_entity_ids = np.asarray(source.scope_entity_ids(dimension), dtype=np.int64)
    if (
        scope.entity_dimension != dimension
        or scope.entity_set_id != source.scope_entity_set_id(dimension)
        or not np.array_equal(
            np.sort(np.asarray(scope.entity_ids, dtype=np.int64)),
            np.sort(domain_entity_ids),
        )
    ):
        raise ValueError(
            "Periodic top-dimensional scope must bind the authored fundamental-domain entity bank."
        )
    if isinstance(source.domain, PeriodicPointOrbits):
        point_ids = np.asarray(source.scope_entity_ids(0), dtype=np.int64)
        if owner_local:
            if (
                specification.protected_features
                or specification.region_controls
                or specification.patch_controls
                or specification.periodic_constraints
                or (
                    isinstance(specification, SurfaceMeshingSpec)
                    and specification.quality_target is not None
                )
                or (
                    isinstance(specification, VolumeMeshingSpec)
                    and (
                        specification.layer_controls
                        or specification.region_seeds
                        or specification.hole_seeds
                    )
                )
            ):
                raise ValueError(
                    "Periodic Delaunay point-orbit generation does not yet own protected, material, patch, layered, quality-target, or additional source-pair controls."
                )
            for control in size_controls:
                if (
                    control.scope.source_id != source.source_id
                    or control.scope.source_revision != source.source_revision
                    or control.scope.scope_id != scope.scope_id
                ):
                    raise ValueError(
                        "Owner-local periodic size controls must bind the complete authored fundamental-domain scope."
                    )
        else:
            validate_periodic_source_controls(
                source.source_id,
                source.source_revision,
                point_ids,
                specification,
            )
        if (
            not owner_local
            and not periodic_power
            and source.site_weights is not None
            and np.any(np.asarray(source.site_weights, dtype=np.float64) != 0.0)
        ):
            raise ValueError(
                "Periodic Delaunay is unweighted; nonzero site weights require periodic_power."
            )
        if not periodic_power and not owner_local:
            if any(
                control.scope.entity_set_id != source.scope_entity_set_id(0)
                for control in size_controls
            ):
                raise ValueError(
                    "Periodic point size controls must use the authored point-orbit entity set."
                )
            selected = np.unique(
                np.concatenate(
                    tuple(
                        np.asarray(control.scope.entity_ids, dtype=np.int64)
                        for control in size_controls
                    )
                    + (np.zeros((0,), dtype=np.int64),)
                )
            )
            if not np.array_equal(selected, np.sort(point_ids)):
                raise ValueError(
                    "Periodic size controls must cover every authored point orbit."
                )
    else:
        if periodic_power:
            raise ValueError(
                "Periodic power requires authored periodic point-orbit source identities."
            )
        mesh = source.domain
        if any(block.cell_kind != required_kind for block in mesh.blocks):
            raise ValueError(
                "Represented periodic sources must use the required simplex family."
            )
        if specification.patch_controls or (
            isinstance(specification, VolumeMeshingSpec)
            and (
                specification.layer_controls
                or specification.region_seeds
                or specification.hole_seeds
            )
        ):
            raise ValueError(
                "Periodic source patch, layer, and seed controls require an authored geometry-domain owner."
            )
        validate_periodic_mesh_constraints(
            mesh,
            source.source_id,
            source.source_revision,
            tuple(specification.periodic_constraints),
        )
        source_ids = _periodic_quotient_entity_ids(mesh, 0)
        size_entity_set_id = _periodic_quotient_entity_set_id(mesh, 0)
        if any(
            control.scope.entity_set_id != size_entity_set_id for control in size_controls
        ):
            raise ValueError(
                "Periodic mesh size controls must use its quotient vertex entity set."
            )
        periodic_metric_from_uniform_controls(
            mesh,
            specification,
            source.source_id,
            source.source_revision,
            source_ids,
            size_entity_set_id,
        )
        _periodic_metric_controls(source, specification, mesh, source.cell_regions)
    return PreparedNativePeriodic(source, specification, options, coordinate_contract)


def _periodic_archive_shard_banks(
    shard: OwnerLocalCellGeometry | None,
    power_request: bool,
    /,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Resolve current native source authority and the authored archive header."""
    from ....discretization._view_support import OwnerLocalCellGeometry

    if not isinstance(shard, OwnerLocalCellGeometry):
        raise TypeError("Shard stream values must be OwnerLocalCellGeometry.")
    authored_source = shard.source_value
    if (
        not isinstance(authored_source, NativePeriodicSource)
        or not isinstance(authored_source.domain, PeriodicPointOrbits)
        or authored_source.source_id != shard.source_id
        or authored_source.source_revision != shard.source_revision
    ):
        raise TypeError("Archived periodic shard lacks its typed authored source.")
    source, source_map = _owner_local_periodic_source_from_view(shard)
    source_authority = shard.source_geometry_authority
    if source_map is not None:
        if not power_request:
            raise ValueError("Archived exact power map differs from its typed request.")
        route = "periodic_power"
    elif isinstance(source_authority, NativePeriodicSource):
        if power_request:
            if (
                shard.source_map_id is not None
                or np.asarray(shard.vertex_ids).size
                or shard.blocks
            ):
                raise ValueError(
                    "Nonempty periodic power geometry lacks its exact power map."
                )
            route = "periodic_power"
        else:
            route = "periodic_delaunay"
    else:
        raise TypeError(
            "Archived periodic shard has no concrete source geometry authority."
        )
    if route == "periodic_power":
        _require_stored_power_face_evidence(shard)
    if (
        not isinstance(source.domain, PeriodicPointOrbits)
        or source.point_owner_ranks is None
        or shard.serial_source_view
        or shard.periodic_topology_id is None
    ):
        raise TypeError("Archived shard must retain its exact periodic point source.")
    periodic_cell = source.domain.cell
    points = np.asarray(source.domain.points, dtype=np.float64)
    point_ids = np.asarray(source.domain.point_ids, dtype=np.int64)
    point_owners = np.asarray(source.point_owner_ranks, dtype=np.int32)
    shard_site_ids = np.asarray(shard.source_point_ids, dtype=np.int64)
    shard_site_owners = np.asarray(shard.source_owner_ranks, dtype=np.int32)
    shard_site_owned = np.asarray(shard.source_owned, dtype=np.bool_)
    owner_by_id = {
        int(identifier): int(owner)
        for identifier, owner in zip(
            shard_site_ids.tolist(),
            shard_site_owners.tolist(),
            strict=True,
        )
    }
    owned_by_id = {
        int(identifier): bool(owned_value)
        for identifier, owned_value in zip(
            shard_site_ids.tolist(),
            shard_site_owned.tolist(),
            strict=True,
        )
    }
    if (
        points.shape != (point_ids.size, source.ambient_dimension)
        or point_owners.shape != point_ids.shape
        or shard_site_owners.shape != shard_site_ids.shape
        or shard_site_owned.shape != shard_site_ids.shape
        or set(point_ids.tolist()) != set(shard_site_ids.tolist())
        or any(
            owner_by_id[int(identifier)] != int(owner)
            or owned_by_id[int(identifier)] != (int(owner) == shard.owner_rank)
            for identifier, owner in zip(
                point_ids.tolist(), point_owners.tolist(), strict=True
            )
        )
    ):
        raise ValueError("Archived source point ownership rows are malformed.")
    owned = np.asarray(
        [owned_by_id[int(identifier)] for identifier in point_ids.tolist()],
        dtype=np.bool_,
    )
    weights = (
        None
        if source.site_weights is None
        else np.asarray(source.site_weights, dtype=np.float64)
    )
    if authored_source.site_weights is not None and weights is None:
        authored_weights = np.asarray(authored_source.site_weights, dtype=np.float64)
        if np.any(authored_weights != 0.0):
            raise ValueError("Periodic source authority dropped nonzero site weights.")
        weights = np.zeros(point_ids.shape, dtype=np.float64)
    if weights is not None and weights.shape != point_ids.shape:
        raise ValueError("Archived source weights differ from site IDs.")
    if route == "periodic_delaunay" and weights is not None and np.any(weights != 0.0):
        raise ValueError("Weighted periodic sources require exact power geometry.")
    adaptive = shard.adaptive_result
    specification_id = shard.specification_id
    if (
        not isinstance(specification_id, str)
        or not specification_id
        or adaptive is not None
        and adaptive.specification_id != specification_id
    ):
        raise ValueError("Archived periodic specification identity is missing or stale.")
    graph_plan_id = (
        None
        if adaptive is None or adaptive.graph_partition_plan is None
        else adaptive.graph_partition_plan.plan_id
    )
    if shard.graph_migration_evidence is not None:
        evidence_plan_id = shard.graph_migration_evidence.result.plan_id
        if graph_plan_id is not None and evidence_plan_id != graph_plan_id:
            raise ValueError("Archived graph evidence differs from its plan.")
        graph_plan_id = evidence_plan_id
    vectors = np.asarray(periodic_cell.vectors, dtype=np.float64)
    origin = np.asarray(periodic_cell.origin, dtype=np.float64)
    header: dict[str, Any] = {
        "source_content_id": shard.owner_directory_data.source_manifest_id,
        "source_id": source.source_id,
        "source_revision": source.source_revision,
        "source_mesh_id": shard.source_mesh_id,
        "source_topology_id": shard.source_topology_id,
        "source_geometry_id": shard.source_geometry_id,
        "periodic_topology_id": shard.periodic_topology_id,
        "coordinate_contract": shard.coordinate_contract.to_dict(),
        "coordinate_contract_id": shard.coordinate_contract_id,
        "specification_id": specification_id,
        "graph_partition_plan_id": graph_plan_id,
        "route": route,
        "weighted": weights is not None,
        "periodic_cell": {
            "cell_id": periodic_cell.cell_id,
            "vectors_shape": list(vectors.shape),
            "vectors_bits": [int(value) for value in vectors.view(np.uint64).reshape(-1)],
            "origin_bits": [int(value) for value in origin.view(np.uint64).reshape(-1)],
            "periodic_axes": list(periodic_cell.periodic_axes),
            "condition": float(periodic_cell.certified_condition_number).hex(),
        },
    }
    return header, points, point_ids, owned, weights


def _read_periodic_archive_shards(
    stored_shards: Iterable[OwnerLocalCellGeometry],
    power_request: bool,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> tuple[dict[str, Any] | None, dict[int, tuple[tuple[int, ...], int | None]], int]:
    """Read the archived stream collectively and retain only authenticated owned rows."""
    import json

    from ..._distribution import _owner_group_allgather, _owner_group_fail_if_any

    members = execution_group.spec.process_indices
    iterator = iter(stored_shards)
    local_header: dict[str, Any] | None = None
    local_point_records: dict[int, tuple[tuple[int, ...], int | None]] = {}
    local_shard_count = 0
    while True:
        shard: OwnerLocalCellGeometry | None = None
        local_error = None
        try:
            shard = next(iterator)
        except StopIteration:
            pass
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
        present = shard is not None
        presence = np.asarray(
            _owner_group_allgather(
                np.asarray([int(present)], dtype=np.int32),
                execution_group,
                f"{axis_name}_shard_presence",
            ),
            dtype=np.int32,
        ).reshape(-1)
        _owner_group_fail_if_any(
            local_error,
            execution_group,
            f"{axis_name}_shard_read",
            "periodic archived shard stream",
        )
        if presence.shape != (len(members),) or np.any(presence < 0):
            raise ValueError("Periodic shard stream presence record is malformed.")
        if not np.any(presence):
            break
        local_error = None
        try:
            if present:
                header, points, point_ids, owned, weights = _periodic_archive_shard_banks(
                    shard, power_request
                )
                header_bytes = json.dumps(
                    header, sort_keys=True, separators=(",", ":")
                ).encode("ascii")
                if local_header is not None:
                    prior_bytes = json.dumps(
                        local_header, sort_keys=True, separators=(",", ":")
                    ).encode("ascii")
                    if prior_bytes != header_bytes:
                        raise ValueError("Archived periodic source shards disagree.")
                else:
                    local_header = header
                point_bits = points.view(np.uint64)
                weight_bits = None if weights is None else weights.view(np.uint64)
                for row in np.flatnonzero(owned).tolist():
                    identifier = int(point_ids[row])
                    record = (
                        tuple(int(value) for value in point_bits[row].tolist()),
                        None if weight_bits is None else int(weight_bits[row]),
                    )
                    if identifier in local_point_records:
                        raise ValueError(
                            "An authored source site occurs in multiple stored owner shards."
                        )
                    local_point_records[identifier] = record
                local_shard_count += 1
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
        _owner_group_fail_if_any(
            local_error,
            execution_group,
            f"{axis_name}_shard_validation",
            "periodic archived source shard",
        )
    return local_header, local_point_records, local_shard_count


def rebuild_owner_local_periodic_assembly_from_shards(
    stored_shards: Iterable[OwnerLocalCellGeometry],
    execution_group: ExecutionGroup,
    /,
    *,
    current_specification: SurfaceMeshingSpec | VolumeMeshingSpec,
    graph_partition_plan: GraphPartitionPlan | None = None,
    axis_name: str = "periodic_shard_reattachment",
) -> MeshAssembly:
    """Reattach streamed archived source shards to a current owner group.

    The stream contains disjoint stored local views. Only authored owned point
    rows cross the reattachment boundary; current owners are recomputed from
    stable site IDs, and the existing native route rebuilds support and graph
    migration before the new local assembly is returned.
    """
    import json

    import jax

    from ...._execution_runtime import ExecutionGroup
    from ....discretization._periodic_cell import PeriodicCell
    from ....discretization._view_support import OwnerLocalCellGeometry
    from ....graph._partition import GraphPartitionPlan
    from ....meshing._assembly import MeshAssembly
    from ....meshing._contracts import (
        SurfaceMeshingSpec,
        VolumeFillStrategy,
        VolumeMeshingSpec,
    )
    from ..._distribution import (
        _owner_exchange_message_banks,
        _owner_group_allgather,
        _owner_group_fail_if_any,
    )

    if (
        not isinstance(execution_group, ExecutionGroup)
        or not execution_group.is_member
        or not isinstance(current_specification, (SurfaceMeshingSpec, VolumeMeshingSpec))
        or graph_partition_plan is not None
        and not isinstance(graph_partition_plan, GraphPartitionPlan)
        or not isinstance(axis_name, str)
        or not axis_name.strip()
    ):
        raise TypeError("Periodic shard reattachment requires typed current inputs.")
    members = execution_group.spec.process_indices
    devices = execution_group.devices
    try:
        rank = members.index(jax.process_index())
    except ValueError as error:
        raise ValueError(
            "The current process is outside the reattachment group."
        ) from error
    if (
        tuple(device.process_index for device in devices) != members
        or graph_partition_plan is not None
        and graph_partition_plan.part_count != len(members)
    ):
        raise ValueError("Periodic shard reattachment group and graph plan differ.")
    power_request = (
        isinstance(current_specification, VolumeMeshingSpec)
        and current_specification.fill_strategy is VolumeFillStrategy.POLYHEDRAL
        and set(current_specification.target.cell_families.required) == {"polyhedron"}
    )
    local_header, local_point_records, local_shard_count = _read_periodic_archive_shards(
        stored_shards, power_request, execution_group, axis_name
    )
    shard_counts = np.asarray(
        _owner_group_allgather(
            np.asarray([local_shard_count], dtype=np.int64),
            execution_group,
            f"{axis_name}_shard_counts",
        ),
        dtype=np.int64,
    ).reshape(-1)
    if shard_counts.shape != (len(members),) or int(np.sum(shard_counts)) == 0:
        raise ValueError("Periodic shard stream did not provide a source declaration.")
    local_header_bytes = (
        b""
        if local_header is None
        else json.dumps(local_header, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    )
    lengths = np.asarray(
        _owner_group_allgather(
            np.asarray([len(local_header_bytes)], dtype=np.int64),
            execution_group,
            f"{axis_name}_header_lengths",
        ),
        dtype=np.int64,
    ).reshape(-1)
    if lengths.shape != (len(members),) or np.any(lengths < 0):
        raise ValueError("Periodic source declaration lengths are malformed.")
    header_width = max(1, int(np.max(lengths, initial=0)))
    local_header_row = np.zeros((header_width,), dtype=np.uint8)
    if local_header_bytes:
        local_header_row[: len(local_header_bytes)] = np.frombuffer(
            local_header_bytes, dtype=np.uint8
        )
    header_rows = np.asarray(
        _owner_group_allgather(
            local_header_row,
            execution_group,
            f"{axis_name}_header_values",
        ),
        dtype=np.uint8,
    )
    common_headers = tuple(
        bytes(header_rows[row, : int(lengths[row])])
        for row in range(len(members))
        if lengths[row] > 0
    )
    local_error = None
    try:
        if not common_headers or any(
            value != common_headers[0] for value in common_headers
        ):
            raise ValueError("Archived source declarations disagree across shards.")
        header_value = json.loads(common_headers[0])
        if not isinstance(header_value, dict):
            raise ValueError("Periodic source declaration is not a JSON object.")
        header = header_value
        source_id = str(header["source_id"])
        source_revision = str(header["source_revision"])
        scope = (
            current_specification.scope
            if isinstance(current_specification, SurfaceMeshingSpec)
            else current_specification.boundary_scope
        )
        if (
            not source_id
            or not source_revision
            or scope.source_id != source_id
            or scope.source_revision != source_revision
            or current_specification.specification_id != header["specification_id"]
            or header["graph_partition_plan_id"]
            != (None if graph_partition_plan is None else graph_partition_plan.plan_id)
        ):
            raise ValueError(
                "Current periodic source/specification differs from its archive."
            )
        if graph_partition_plan is not None and (
            graph_partition_plan.part_count != len(members)
        ):
            raise ValueError("Current graph plan does not match the owner group.")
        cell_header = header["periodic_cell"]
        if not isinstance(cell_header, dict):
            raise ValueError("Periodic cell declaration is malformed.")
        vectors_shape = tuple(int(value) for value in cell_header["vectors_shape"])
        vectors_bits = np.asarray(cell_header["vectors_bits"], dtype=np.uint64)
        origin_bits = np.asarray(cell_header["origin_bits"], dtype=np.uint64)
        if (
            len(vectors_shape) != 2
            or vectors_shape[0] <= 0
            or vectors_shape[1] != vectors_shape[0]
            or vectors_bits.size != prod(vectors_shape)
            or origin_bits.shape != (vectors_shape[1],)
        ):
            raise ValueError("Periodic source lattice declaration has invalid shape.")
        periodic_cell = PeriodicCell(
            vectors_bits.reshape(vectors_shape).view(np.float64),
            origin=origin_bits.view(np.float64),
            periodic_axes=tuple(bool(value) for value in cell_header["periodic_axes"]),
            maximum_condition_number=float.fromhex(str(cell_header["condition"])),
        )
        if periodic_cell.cell_id != cell_header["cell_id"]:
            raise ValueError(
                "Restored periodic lattice differs from its exact source ID."
            )
        coordinate_contract = SpatialCoordinateContract.from_dict(
            header["coordinate_contract"]
        )
        if coordinate_contract.spatial_id != header["coordinate_contract_id"]:
            raise ValueError("Restored spatial coordinate contract changed identity.")
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
        source_id = ""
        source_revision = ""
        periodic_cell = None
        coordinate_contract = None
        header = {}
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_declaration",
        "periodic shard source declaration",
    )
    if periodic_cell is None or coordinate_contract is None:
        raise RuntimeError(
            "Periodic shard declaration returned no typed lattice contract."
        )
    dimension = periodic_cell.ambient_dimension
    weighted = bool(header["weighted"])
    width = 1 + dimension + int(weighted)
    parts = len(members)
    outgoing_rows: list[list[np.ndarray]] = [[] for _ in range(parts)]
    local_point_rows: dict[int, tuple[tuple[int, ...], int | None]] = {}
    local_error = None
    try:
        for identifier, (coordinate_bits, weight_bits) in local_point_records.items():
            digest = bytes.fromhex(
                canonical_fingerprint(("periodic-source-point-owner", identifier))
            )
            owner = digest[0] % parts
            identifier_bits = int(np.asarray(identifier, dtype=np.int64).view(np.uint64))
            row_values = [
                identifier_bits,
                *coordinate_bits,
                *(() if weight_bits is None else (weight_bits,)),
            ]
            if len(row_values) != width:
                raise ValueError(
                    "Periodic source point row does not match its declaration."
                )
            row = np.asarray(row_values, dtype=np.uint64)
            if owner == rank:
                local_point_rows[identifier] = (coordinate_bits, weight_bits)
            else:
                outgoing_rows[owner].append(row)
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_source_encode",
        "periodic current source owner routing",
    )
    outgoing = tuple(
        np.stack(rows) if rows else np.zeros((0, width), dtype=np.uint64)
        for rows in outgoing_rows
    )
    incoming = _owner_exchange_message_banks(
        outgoing,
        rank,
        execution_group,
        f"{axis_name}_source_points",
    )
    local_error = None
    try:
        for rows in incoming.values():
            values = np.asarray(rows, dtype=np.uint64)
            if values.ndim != 2 or values.shape[1] != width:
                raise ValueError("Periodic source owner rows have an invalid layout.")
            for row in values:
                identifier = int(np.asarray(row[0], dtype=np.uint64).view(np.int64))
                coordinate_bits = tuple(int(value) for value in row[1 : 1 + dimension])
                weight_bits = int(row[-1]) if weighted else None
                if identifier in local_point_rows:
                    raise ValueError(
                        "Periodic source owner routing duplicated a site ID."
                    )
                local_point_rows[identifier] = (coordinate_bits, weight_bits)
        point_ids = np.asarray(sorted(local_point_rows), dtype=np.int64)
        point_bits = np.asarray(
            [local_point_rows[int(identifier)][0] for identifier in point_ids],
            dtype=np.uint64,
        ).reshape((-1, dimension))
        points = point_bits.view(np.float64)
        site_weights = (
            None
            if not weighted
            else np.asarray(
                [local_point_rows[int(identifier)][1] for identifier in point_ids],
                dtype=np.uint64,
            ).view(np.float64)
        )
        point_owner_ranks = np.full(point_ids.shape, rank, dtype=np.int32)
        source = NativePeriodicSource(
            PeriodicPointOrbits(periodic_cell, points, point_ids),
            source_id,
            source_revision,
            site_weights=site_weights,
            point_owner_ranks=point_owner_ranks,
        )
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
        source = None
        point_ids = np.empty((0,), dtype=np.int64)
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_source_build",
        "periodic reattached source bank",
    )
    if source is None:
        raise RuntimeError("Periodic source reattachment produced no local source.")
    _, _, source_content_id = _owner_local_periodic_source_authority(
        source,
        execution_group,
        f"{axis_name}_source_authority",
    )
    local_error = (
        None
        if source_content_id == header["source_content_id"]
        else "Streamed source rows changed the authored periodic source content."
    )
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_source_identity",
        "periodic reattached source identity",
    )
    if header["route"] == "periodic_delaunay":
        options = NativeMeshingOptions("periodic_delaunay")
    elif header["route"] == "periodic_power":
        options = NativeMeshingOptions("periodic_power")
    else:
        raise ValueError("Archived periodic route is not supported.")
    prepared = prepare_native_periodic(
        source,
        current_specification,
        options,
        coordinate_contract,
    )
    assembly = prepared.execute(
        execution_group=execution_group,
        graph_partition_plan=graph_partition_plan,
    )
    if not isinstance(assembly, MeshAssembly) or not assembly.owner_local:
        raise TypeError("Periodic shard reattachment did not produce MeshAssembly.")
    if len(assembly.parts) != 1:
        raise ValueError("Periodic reattachment requires one local assembly part.")
    view = assembly.parts[0].carrier
    local_error = (
        None
        if isinstance(view, OwnerLocalCellGeometry)
        else "Periodic reattachment produced the wrong local geometry carrier."
    )
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_result_view",
        "periodic changed-placement local view",
    )
    if not isinstance(view, OwnerLocalCellGeometry):
        raise RuntimeError("Periodic reattachment accepted no local geometry carrier.")
    view.require_owner_directory_current(
        execution_group,
        axis_name=f"{axis_name}_result_directory",
    )
    local_error = (
        None
        if (
            view.owner_directory_data.source_manifest_id == header["source_content_id"]
            and view.owner_directory_data.group_id == execution_group.spec.group_id
            and view.owner_directory_data.part_count == len(members)
            and view.owner_directory_data.rank == rank
            and view.source_id == header["source_id"]
            and view.source_revision == header["source_revision"]
            and view.source_mesh_id == header["source_mesh_id"]
            and view.source_topology_id == header["source_topology_id"]
            and view.source_geometry_id == header["source_geometry_id"]
            and view.periodic_topology_id == header["periodic_topology_id"]
            and view.coordinate_contract_id == header["coordinate_contract_id"]
            and view.owner_rank == rank
        )
        else "Reattached periodic assembly changed a global source/topology/geometry identity."
    )
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_result_identity",
        "periodic changed-placement assembly identity",
    )
    return assembly
