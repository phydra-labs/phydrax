#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from numbers import Integral
from typing import Any, TYPE_CHECKING

import numpy as np
from jax.typing import ArrayLike

from ...._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ...._physical import SpatialCoordinateContract
from ....discretization._cell_geometry import CellGeometrySpec
from ....discretization._cell_mesh import CellMesh
from ....meshing._contracts import (
    SurfaceMeshingSpec,
    VolumeFillStrategy,
    VolumeMeshingSpec,
)
from ..._distribution import _owner_local_multiset_identity
from ..._periodic import PeriodicPointOrbits
from ._migration import (
    _migrate_owner_local_periodic_delaunay_data,
    _migrate_owner_local_periodic_power_source,
)
from ._owner_delaunay import (
    _compose_owner_local_periodic_coordinate_ancestry,
    _evaluate_owner_local_periodic_coordinate_ancestry,
    _owner_local_periodic_adaptive_mesh_data,
    _owner_local_periodic_candidate_from_accepted_view,
    _owner_local_periodic_candidate_from_mesh_data,
    _owner_local_periodic_delaunay_candidate,
    _owner_local_periodic_delaunay_mesh_data,
    _owner_local_periodic_delaunay_neighbor_halo,
    _owner_local_periodic_delaunay_view_mesh_data,
    _owner_local_periodic_source_from_view,
)
from ._source import (
    _OwnerLocalPeriodicFaceRows,
    _OwnerLocalPeriodicMeshAuthority,
    _OwnerLocalPeriodicSourceRefresh,
    _OwnerLocalPeriodicSuccessorAuthority,
    NativePeriodicSource,
)


if TYPE_CHECKING:
    from ...._execution_runtime import ExecutionGroup
    from ....discretization._exact_power_geometry import ExactPowerCellGeometrySource
    from ....discretization._periodic_cell import PeriodicCell
    from ....discretization._view_support import (
        OwnerLocalCellBlock,
        OwnerLocalCellGeometry,
    )
    from ....graph._partition import GraphPartitionPlan
    from ....lifecycle import Composition, CompositionEntry
    from ..._assembly import MeshAssembly
    from ..._device_adaptation import (
        OwnerLocalPeriodicAdaptiveExecution,
        OwnerLocalPeriodicAdaptiveResult,
    )
    from ..._distribution import (
        OwnerLocalGraphMigrationEvidence,
        OwnerLocalGraphPartitionEvidence,
    )
    from ..._lineage import VertexInterpolationStencil
    from ..._periodic import OwnerLocalPeriodicCandidate


def _complete_periodic_authority_halo(
    mesh_data: dict[str, Any],
    candidate: dict[str, Any],
    source: NativePeriodicSource,
    route: str,
    owned_cell_rows: np.ndarray,
    source_context_id: str | None,
    rank: int,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> tuple[np.ndarray, str | None]:
    """Close and verify every resident neighbor before binding exact owner identities."""
    from ..._distribution import _owner_group_fail_if_any

    if route == "periodic_delaunay":
        _owner_local_periodic_delaunay_neighbor_halo(
            mesh_data, candidate, source, rank, execution_group, axis_name
        )
        # A halo that grew the resident source bank publishes the expanded
        # source (built from the candidate bank); the owner directory binds the
        # same context as the published view.
        expanded = mesh_data.get("expanded_source_authority")
        if expanded is not None:
            source_context_id = expanded.binding_id
        cell_ids = np.asarray(mesh_data["cell_ids"], dtype=np.int64)
        graph_cell_ids = np.asarray(mesh_data["graph_cell_ids"], dtype=np.int64)
        owned_cell_rows = np.searchsorted(cell_ids, graph_cell_ids).astype(
            np.int64, copy=False
        )
        _owner_group_fail_if_any(
            None
            if owned_cell_rows.shape == graph_cell_ids.shape
            and np.all(owned_cell_rows < cell_ids.size)
            and np.array_equal(cell_ids[owned_cell_rows], graph_cell_ids)
            else "Periodic graph rows differ after neighbor halo materialization.",
            execution_group,
            axis_name,
            "periodic neighbor halo graph rows",
        )
    elif route == "periodic_power":
        resident_ids = np.asarray(mesh_data["cell_ids"], dtype=np.int64)
        resident_owners = np.asarray(mesh_data["cell_owner_ranks"], dtype=np.int32)
        neighbor_ids = np.asarray(mesh_data["graph_neighbor_ids"], dtype=np.int64)
        neighbor_owners = np.asarray(
            mesh_data["graph_neighbor_owner_ranks"], dtype=np.int32
        )
        resident_by_id = dict(zip(resident_ids, resident_owners, strict=True))
        _owner_group_fail_if_any(
            None
            if all(
                int(resident_by_id.get(int(identifier), -1)) == int(owner)
                for identifier, owner in zip(neighbor_ids, neighbor_owners, strict=True)
            )
            else "A periodic power face neighbor is absent or has the wrong owner.",
            execution_group,
            axis_name,
            "periodic power neighbor closure",
        )
    return owned_cell_rows, source_context_id


def _owner_local_periodic_mesh_authority(
    mesh_data: dict[str, Any],
    source: NativePeriodicSource,
    candidate: dict[str, Any],
    source_entry: CompositionEntry,
    source_content_id: str,
    coordinate_contract_id: str,
    specification_id: str,
    route: str,
    source_map_id: str | None,
    source_context_id: str | None,
    rank: int,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> _OwnerLocalPeriodicMeshAuthority:
    from ...._execution_runtime import ExecutionGroup
    from ....lifecycle import CompositionEntry
    from ..._distribution import ShardedOwnerDirectoryWitness

    if (
        not isinstance(source, NativePeriodicSource)
        or not isinstance(source_entry, CompositionEntry)
        or not isinstance(execution_group, ExecutionGroup)
    ):
        raise TypeError("Periodic mesh identity requires canonical source/group inputs.")
    if not isinstance(source.domain, PeriodicPointOrbits):
        raise TypeError("Periodic mesh identity requires periodic point orbits.")
    domain = source.domain
    exact_volume, expected_volume = _owner_local_require_periodic_volume(
        tuple(mesh_data["exact_cell_measures"]),
        np.asarray(mesh_data["owned"], dtype=np.bool_),
        domain.cell,
        execution_group,
        axis_name,
    )
    face_coverage_id, local_cell_faces, owned_cell_rows = (
        _owner_local_periodic_face_graph(
            mesh_data,
            domain.cell,
            rank,
            execution_group,
            source.source_id,
            source.source_revision,
            source_content_id,
            f"{axis_name}_faces",
        )
    )
    owned_cell_rows, source_context_id = _complete_periodic_authority_halo(
        mesh_data,
        candidate,
        source,
        route,
        owned_cell_rows,
        source_context_id,
        rank,
        execution_group,
        axis_name,
    )
    cell_ids = np.asarray(mesh_data["cell_ids"], dtype=np.int64)
    key_offsets = np.asarray(mesh_data["cell_key_offsets"], dtype=np.int64)
    key_sources = np.asarray(mesh_data["cell_key_source_ids"], dtype=np.int64)
    key_windings = np.asarray(mesh_data["cell_key_relative_windings"], dtype=np.int64)
    topology_payload = tuple(
        (
            int(cell_ids[row]),
            tuple(
                (
                    int(key_sources[index]),
                    tuple(int(value) for value in key_windings[index]),
                )
                for index in range(int(key_offsets[row]), int(key_offsets[row + 1]))
            ),
            local_cell_faces[int(np.searchsorted(owned_cell_rows, row))],
        )
        for row in owned_cell_rows
    )
    topology_id = _owner_local_multiset_identity(
        "periodic-quotient-topology",
        {
            "periodic_cell": domain.cell.cell_id,
            "periodic_axes": domain.cell.periodic_axes,
            "lattice_vectors": array_tree_fingerprint(
                np.asarray(domain.cell.vectors, dtype=np.float64)
            ),
            "dimension": domain.ambient_dimension,
        },
        tuple((record[0], record) for record in topology_payload),
        source.source_id,
        None,
        execution_group,
        f"{axis_name}_topology",
    )
    vertex_owner_ranks = np.asarray(mesh_data["vertex_owner_ranks"], dtype=np.int32)
    owned_vertex_rows = np.flatnonzero(vertex_owner_ranks == rank)
    exact_vertex_coordinates = mesh_data["exact_vertex_coordinates"]
    vertex_ids = np.asarray(mesh_data["vertex_ids"], dtype=np.int64)
    vertex_source_ids = np.asarray(mesh_data["vertex_source_ids"], dtype=np.int64)
    vertex_absolute_windings = np.asarray(
        mesh_data["vertex_absolute_windings"], dtype=np.int64
    )
    vertex_coordinate_bits = np.asarray(
        mesh_data["vertex_coordinates"], dtype=np.float64
    ).view(np.uint64)
    if vertex_coordinate_bits.shape != (vertex_ids.size, domain.ambient_dimension):
        raise ValueError("Periodic exact geometry coordinates do not match vertex IDs.")
    geometry_records = tuple(
        (
            int(vertex_ids[row]),
            (
                tuple(
                    (value.numerator, value.denominator)
                    for value in exact_vertex_coordinates[int(row)]
                ),
                tuple(int(value) for value in vertex_coordinate_bits[int(row)]),
                int(vertex_source_ids[int(row)]),
                tuple(int(value) for value in vertex_absolute_windings[int(row)]),
            ),
        )
        for row in owned_vertex_rows
    )
    geometry_id = _owner_local_multiset_identity(
        "periodic-exact-geometry",
        {
            "coordinate_contract": coordinate_contract_id,
            "periodic_cell": domain.cell.cell_id,
            "dimension": domain.ambient_dimension,
            "source_content": source_content_id,
        },
        geometry_records,
        source.source_id,
        source.source_revision,
        execution_group,
        f"{axis_name}_geometry",
    )
    owner_directory = ShardedOwnerDirectoryWitness(
        execution_group,
        rank,
        source_content_id,
        "periodic-owner-directory",
        candidate["point_ids"],
        candidate["point_owner_ranks"],
        candidate["source_owned"],
        mesh_data["cell_ids"],
        mesh_data["cell_owner_ranks"],
        mesh_data["vertex_ids"],
        mesh_data["vertex_owner_ranks"],
        source_map_id=source_map_id,
        source_context_id=source_context_id,
        axis_name=f"{axis_name}_directory",
    )
    periodic_topology_id = canonical_fingerprint(
        {
            "kind": "periodic-owner-local-topology",
            "topology": topology_id,
            "periodic_cell": domain.cell.cell_id,
        }
    )
    part_id = canonical_fingerprint(
        {
            "kind": "owner-local-periodic-part",
            "source_manifest": source_content_id,
            "topology": topology_id,
            "geometry": geometry_id,
            "distribution": owner_directory.directory_id,
            "specification": specification_id,
            "route": route,
            "face_coverage_id": face_coverage_id,
        }
    )
    return _OwnerLocalPeriodicMeshAuthority(
        face_coverage_id,
        local_cell_faces,
        owned_cell_rows,
        topology_id,
        geometry_id,
        periodic_topology_id,
        part_id,
        owner_directory,
        exact_volume,
        expected_volume,
    )


def _owner_local_periodic_successor_authority(
    mesh_authority: _OwnerLocalPeriodicMeshAuthority,
    source_authority_value: NativePeriodicSource | ExactPowerCellGeometrySource,
    source_entry: CompositionEntry,
    source_composition: Composition,
    route: str,
    execution_group: ExecutionGroup,
    /,
    *,
    axis_name: str,
) -> _OwnerLocalPeriodicSuccessorAuthority:
    from ...._execution_runtime import ExecutionGroup
    from ....discretization._exact_power_geometry import ExactPowerCellGeometrySource
    from ....lifecycle import Composition, CompositionEntry
    from ..._distribution import ShardedOwnerDirectoryWitness

    if not isinstance(mesh_authority, _OwnerLocalPeriodicMeshAuthority):
        raise TypeError("mesh_authority must be _OwnerLocalPeriodicMeshAuthority.")
    if not isinstance(
        source_authority_value,
        (NativePeriodicSource, ExactPowerCellGeometrySource),
    ):
        raise TypeError("source_authority_value must be typed periodic source authority.")
    if (
        not isinstance(source_entry, CompositionEntry)
        or not isinstance(source_composition, Composition)
        or not isinstance(execution_group, ExecutionGroup)
    ):
        raise TypeError(
            "Periodic successor authority requires accepted source/group values."
        )
    if (
        route not in ("periodic_delaunay", "periodic_power")
        or not isinstance(axis_name, str)
        or not axis_name.strip()
        or source_composition.entry(source_entry.entry_id).record_id
        != source_entry.record_id
    ):
        raise ValueError("Periodic successor authority inputs are inconsistent.")
    owner_directory = mesh_authority.owner_directory
    if not isinstance(owner_directory, ShardedOwnerDirectoryWitness):
        raise TypeError(
            "Periodic successor directory must be ShardedOwnerDirectoryWitness."
        )
    directory_entry = owner_directory.composition_entry()
    part_authority = CompositionEntry(
        source_authority_value,
        entry_id="periodic-part",
        role="topology",
        owner_id=f"phydrax.meshing.providers.native_periodic.{route}",
        structure_id=mesh_authority.topology_id,
        revision_id=mesh_authority.part_id,
        semantics_id=mesh_authority.geometry_id,
        dependencies=(
            source_entry.binding("structure"),
            source_entry.binding("revision"),
            source_entry.binding("semantics"),
            directory_entry.binding("structure"),
        ),
    )
    bound_witness = owner_directory.bind_source_authority(
        part_authority.record_id,
        execution_group,
        axis_name=f"{axis_name}_directory_binding",
    )
    bound_entry = bound_witness.composition_entry()
    accepted_composition = Composition(
        (*source_composition.entries, bound_entry, part_authority),
        boundary_id=mesh_authority.part_id,
    )
    if (
        accepted_composition.entry(part_authority.entry_id).record_id
        != part_authority.record_id
        or bound_witness.source_authority_id != part_authority.record_id
    ):
        raise ValueError(
            "Periodic successor composition lost its current part authority."
        )
    return _OwnerLocalPeriodicSuccessorAuthority(
        source_entry,
        source_composition,
        mesh_authority,
        part_authority,
        bound_witness,
        accepted_composition,
    )


def _require_owner_local_periodic_adaptive_target_current(
    view: OwnerLocalCellGeometry,
    source: NativePeriodicSource,
    source_authority: NativePeriodicSource,
    source_content_id: str,
    specification: SurfaceMeshingSpec | VolumeMeshingSpec,
    execution_group: ExecutionGroup,
    local_rank: int,
    /,
    *,
    axis_name: str,
) -> None:
    from ...._execution_runtime import ExecutionGroup
    from ....discretization._view_support import OwnerLocalCellGeometry
    from ....meshing._distribution import _owner_group_fail_if_any

    if (
        not isinstance(view, OwnerLocalCellGeometry)
        or not isinstance(source, NativePeriodicSource)
        or not isinstance(source.domain, PeriodicPointOrbits)
        or source.point_owner_ranks is None
        or not isinstance(source_authority, NativePeriodicSource)
        or not isinstance(source_authority.domain, PeriodicPointOrbits)
        or source_authority.point_owner_ranks is None
        or source_authority.source_id != source.source_id
        or source_authority.source_revision != source.source_revision
        or source_authority.binding_id != view.source_context_id
        or not isinstance(specification, (SurfaceMeshingSpec, VolumeMeshingSpec))
        or not isinstance(execution_group, ExecutionGroup)
        or view.adaptive_result is None
        or view.owner_rank != local_rank
        or specification.specification_id != view.adaptive_result.specification_id
        or not isinstance(axis_name, str)
        or not axis_name.strip()
        or not isinstance(source_content_id, str)
        or not source_content_id
        or view.owner_directory_data.source_manifest_id != source_content_id
        or view.owner_directory_data.group_id != execution_group.spec.group_id
        or view.owner_directory_data.rank != local_rank
        or view.owner_directory_data.part_count
        != len(execution_group.spec.process_indices)
    ):
        raise TypeError(
            "Adaptive periodic target replay requires current typed operands."
        )
    source_entry, source_composition, replayed_content_id = (
        _owner_local_periodic_source_authority(
            source,
            execution_group,
            f"{axis_name}_source_authority",
        )
    )
    _owner_group_fail_if_any(
        None
        if replayed_content_id == source_content_id
        else "Replayed adaptive source content differs from the local owner view.",
        execution_group,
        f"{axis_name}_source_content",
        "stored adaptive periodic source content",
    )
    mesh_error = None
    candidate: dict[str, Any] = {}
    try:
        mesh_data = _owner_local_periodic_delaunay_view_mesh_data(
            view,
            source_authority,
            source.domain.cell,
        )
        # The view stores its resident source-site rows by identifier; their
        # coordinates are the rows of the current bound source bank.
        bank_ids = np.asarray(source_authority.domain.point_ids, dtype=np.int64)
        bank_points = np.asarray(source_authority.domain.points, dtype=np.float64)
        view_point_ids = np.asarray(view.source_point_ids, dtype=np.int64)
        bank_order = np.argsort(bank_ids, kind="stable")
        positions = np.searchsorted(bank_ids, view_point_ids, sorter=bank_order)
        if np.any(positions >= bank_ids.size) or not np.array_equal(
            bank_ids[bank_order[np.minimum(positions, bank_ids.size - 1)]],
            view_point_ids,
        ):
            raise ValueError(
                "Adaptive periodic view source sites are absent from the current "
                "bound source bank."
            )
        candidate = {
            "points": np.ascontiguousarray(bank_points[bank_order[positions]]),
            "point_ids": view_point_ids,
            "point_owner_ranks": np.asarray(view.source_owner_ranks, dtype=np.int32),
            "source_owned": np.asarray(view.source_owned, dtype=np.bool_),
        }
    except Exception as error:
        mesh_error = f"{type(error).__name__}: {error}"
        mesh_data = {}
    _owner_group_fail_if_any(
        mesh_error,
        execution_group,
        axis_name,
        "stored adaptive target exact mesh",
    )

    mesh_authority = _owner_local_periodic_mesh_authority(
        mesh_data,
        source,
        candidate,
        source_entry,
        source_content_id,
        view.coordinate_contract_id,
        specification.specification_id,
        "periodic_delaunay",
        view.source_map_id,
        view.source_context_id,
        local_rank,
        execution_group,
        f"{axis_name}_authority",
    )
    successor = _owner_local_periodic_successor_authority(
        mesh_authority,
        source_authority,
        source_entry,
        source_composition,
        "periodic_delaunay",
        execution_group,
        axis_name=f"{axis_name}_successor",
    )
    shell = view.periodic_shell_certificate
    expected_entity_set_ids = {
        degree: canonical_fingerprint(
            {
                "kind": "periodic-owner-local-entity-set",
                "topology": mesh_authority.topology_id,
                "dimension": degree,
            }
        )
        for degree in range(view.topological_dimension + 1)
    }
    local_error = None
    if (
        mesh_authority.face_coverage_id != view.periodic_face_coverage_id
        or mesh_authority.topology_id != view.source_topology_id
        or mesh_authority.geometry_id != view.source_geometry_id
        or mesh_authority.periodic_topology_id != view.periodic_topology_id
        or mesh_authority.part_id != view.part_id
        or mesh_authority.owner_directory.directory_id != view.distribution_id
        or successor.bound_witness.directory_id != view.distribution_id
        or successor.part_authority.semantics_id != view.source_geometry_id
        or successor.part_authority.structure_id != view.source_topology_id
        or successor.bound_witness.source_authority_id
        != successor.part_authority.record_id
        or expected_entity_set_ids != dict(view.entity_set_ids)
        or not isinstance(shell, dict)
        or shell.get("quotient_face_coverage_id") != mesh_authority.face_coverage_id
        or shell.get("exact_fundamental_volume")
        != (
            mesh_authority.exact_volume.numerator,
            mesh_authority.exact_volume.denominator,
        )
        or shell.get("expected_fundamental_volume")
        != (
            mesh_authority.expected_volume.numerator,
            mesh_authority.expected_volume.denominator,
        )
        or shell.get("owner_local_candidate_id") != view.adaptive_result.candidate_id
        or shell.get("size_evidence_id") != view.adaptive_result.size_evidence.evidence_id
    ):
        local_error = "Replayed adaptive periodic target authority changed."
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        axis_name,
        "stored adaptive target quotient authority",
    )


def _owner_local_periodic_source_content_identity(
    source: NativePeriodicSource,
    rank: int,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> str:
    from ..._periodic import PeriodicPointOrbits

    if (
        not isinstance(source, NativePeriodicSource)
        or not isinstance(source.domain, PeriodicPointOrbits)
        or source.point_owner_ranks is None
    ):
        raise TypeError("Periodic source-content identity requires owned point orbits.")
    point_ids = np.asarray(source.domain.point_ids, dtype=np.int64)
    points = np.asarray(source.domain.points, dtype=np.float64)
    owners = np.asarray(source.point_owner_ranks, dtype=np.int32)
    weights = (
        None
        if source.site_weights is None
        else np.asarray(source.site_weights, dtype=np.float64)
    )
    if (
        point_ids.ndim != 1
        or points.shape != (point_ids.size, source.ambient_dimension)
        or owners.shape != point_ids.shape
        or (weights is not None and weights.shape != point_ids.shape)
    ):
        raise ValueError("Periodic source-content banks are not aligned.")
    local_rows = np.flatnonzero(owners == rank)
    records = tuple(
        (
            int(point_ids[row]),
            (
                tuple(
                    (value.numerator, value.denominator)
                    for value in (
                        Fraction.from_float(float(component)) for component in points[row]
                    )
                ),
                tuple(int(value) for value in points[row].view(np.uint64)),
                (
                    (0, 1)
                    if weights is None
                    else (
                        Fraction.from_float(float(weights[row])).numerator,
                        Fraction.from_float(float(weights[row])).denominator,
                    )
                ),
                (
                    0
                    if weights is None
                    else int(np.asarray(weights[row], dtype=np.float64).view(np.uint64))
                ),
            ),
        )
        for row in local_rows
    )
    return _owner_local_multiset_identity(
        "periodic-point-source-content",
        {
            "periodic_cell": source.domain.cell.cell_id,
            "dimension": source.ambient_dimension,
            "weighted": weights is not None,
        },
        records,
        source.source_id,
        source.source_revision,
        execution_group,
        axis_name,
    )


def _owner_local_require_periodic_volume(
    exact_cell_measures: tuple[Fraction, ...],
    owned: ArrayLike,
    cell: PeriodicCell,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> tuple[Fraction, Fraction]:

    from ..._distribution import _owner_group_allgather, _owner_group_fail_if_any

    values = tuple(exact_cell_measures)
    owned_mask = np.asarray(owned, dtype=np.bool_)
    local_error = None
    if (
        owned_mask.ndim != 1
        or owned_mask.shape != (len(values),)
        or any(not isinstance(value, Fraction) for value in values)
    ):
        local_error = "Exact periodic cell measures are not aligned with owned rows."
    local_total = sum(
        (value for value, is_owned in zip(values, owned_mask, strict=True) if is_owned),
        Fraction(0),
    )
    if local_total < 0:
        local_error = "Exact periodic owner volume is negative."
    _owner_group_fail_if_any(
        local_error, execution_group, axis_name, "exact periodic owner volume"
    )
    encoded = f"{local_total.numerator}/{local_total.denominator}".encode("ascii")
    lengths = _owner_group_allgather(
        np.asarray([len(encoded)], dtype=np.int64), execution_group, axis_name
    ).reshape(-1)
    width = int(np.max(lengths, initial=0))
    local_bytes = np.zeros((width,), dtype=np.uint8)
    local_bytes[: len(encoded)] = np.frombuffer(encoded, dtype=np.uint8)
    gathered = _owner_group_allgather(local_bytes, execution_group, axis_name)
    total = Fraction(0)
    for row, length in zip(gathered, lengths, strict=True):
        numerator_bytes, denominator_bytes = (
            np.asarray(row[: int(length)], dtype=np.uint8).tobytes().split(b"/", 1)
        )
        total += Fraction(int(numerator_bytes), int(denominator_bytes))
    vectors = np.asarray(cell.vectors, dtype=np.float64)
    exact = tuple(
        tuple(Fraction.from_float(float(value)) for value in row) for row in vectors
    )
    if len(exact) == 2:
        determinant = exact[0][0] * exact[1][1] - exact[0][1] * exact[1][0]
    elif len(exact) == 3:
        first, second, third = exact
        determinant = (
            first[0] * (second[1] * third[2] - second[2] * third[1])
            - first[1] * (second[0] * third[2] - second[2] * third[0])
            + first[2] * (second[0] * third[1] - second[1] * third[0])
        )
    else:
        raise ValueError("Periodic volume proof requires a 2D or 3D lattice.")
    expected = abs(determinant)
    if expected <= 0 or total != expected:
        raise ValueError(
            "Owner-local periodic cells do not exactly cover one fundamental cell."
        )
    return total, expected


def _canonical_periodic_vertex_orbits(mesh: CellMesh, /) -> tuple[np.ndarray, np.ndarray]:
    """Representative-free vertex orbits of a bound periodic mesh.

    Each lifted vertex row maps to the global ID of its minimum-ID orbit member and
    its reduced deck exponent relative to that member, so two quotients of one
    lifted carrier that differ only in their representative choice agree.
    """
    from ....discretization._periodic_exact import (
        identification_orders,
        reduce_periodic_exponents,
    )

    topology = mesh.periodic_topology
    if topology is None:
        raise ValueError("Canonical periodic vertex orbits require a bound quotient.")
    representatives = np.asarray(topology.vertex_representatives, dtype=np.int64)
    shifts = np.asarray(topology.vertex_shifts, dtype=np.int64)
    identifiers = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    anchors = np.empty_like(representatives)
    if representatives.size:
        rows = np.arange(representatives.size, dtype=np.int64)
        order = np.lexsort((rows, identifiers, representatives))
        sorted_reps = representatives[order]
        group_starts = np.empty((sorted_reps.size,), dtype=np.bool_)
        group_starts[0] = True
        group_starts[1:] = sorted_reps[1:] != sorted_reps[:-1]
        group_start_positions = np.maximum.accumulate(
            np.where(group_starts, rows, np.int64(0))
        )
        anchors[order] = order[group_start_positions]
    relative = reduce_periodic_exponents(
        shifts - shifts[anchors], identification_orders(topology.cell)
    )
    return identifiers[anchors], np.asarray(relative, dtype=np.int64)


def _canonical_periodic_face_key(
    source_ids: ArrayLike,
    absolute_windings: ArrayLike,
    orders: ArrayLike,
    /,
) -> tuple[tuple[tuple[int, tuple[int, ...]], ...], int]:
    from ....discretization._periodic_exact import reduce_periodic_exponents

    identifiers = np.asarray(source_ids, dtype=np.int64)
    windings = np.asarray(absolute_windings, dtype=np.int64)
    orders_ = np.asarray(orders, dtype=np.int64)
    if (
        identifiers.ndim != 1
        or windings.ndim != 2
        or windings.shape[0] != identifiers.size
        or orders_.shape != (windings.shape[1],)
        or identifiers.size < 2
    ):
        raise ValueError("Periodic face quotient keys are malformed.")
    anchor = min(
        range(identifiers.size),
        key=lambda row: (
            int(identifiers[row]),
            tuple(int(value) for value in windings[row]),
        ),
    )
    relative = np.asarray(
        reduce_periodic_exponents(windings - windings[anchor][None, :], orders_),
        dtype=np.int64,
    )
    cycle = tuple(
        (
            int(identifier),
            tuple(
                int(value)
                for value in np.asarray(exponent, dtype=np.int64).reshape((-1,)).tolist()
            ),
        )
        for identifier, exponent in zip(identifiers, relative, strict=True)
    )
    if len(set(cycle)) != len(cycle):
        raise ValueError("Periodic face quotient keys repeat an exact vertex.")

    if len(cycle) == 2:
        ordered = tuple(sorted(cycle))
        return (ordered, 1) if cycle == ordered else (ordered, -1)

    def minimal_rotation(
        values: tuple[tuple[int, tuple[int, ...]], ...], /
    ) -> tuple[tuple[int, tuple[int, ...]], ...]:
        return min(tuple(values[index:] + values[:index]) for index in range(len(values)))

    forward = minimal_rotation(cycle)
    reverse = minimal_rotation(tuple(reversed(cycle)))
    if forward == reverse:
        raise ValueError("Periodic face orientation is indeterminate.")
    return (forward, 1) if forward < reverse else (reverse, -1)


type _PeriodicFaceKey = tuple[tuple[int, tuple[int, ...]], ...]
type _PeriodicFaceIncidence = tuple[int, int, int, int, int, tuple[int, ...]]


def _owner_local_periodic_adjacency(
    incidences: dict[_PeriodicFaceKey, list[_PeriodicFaceIncidence]],
    owned_ids: np.ndarray,
    rank: int,
    parts: int,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Route certified face relationships to the cell owners' adjacency tables."""
    from ..._distribution import _owner_exchange_message_banks, _owner_group_fail_if_any

    local_error = None
    neighbor_outgoing: list[list[np.ndarray]] = [[] for _ in range(parts)]
    local_neighbor_rows: list[np.ndarray] = []
    for records in incidences.values():
        (
            (first_sign, first_id, first_owner, *_),
            (second_sign, second_id, second_owner, *_),
        ) = records
        del first_sign, second_sign
        for cell_id, owner, neighbor_id, neighbor_owner in (
            (first_id, first_owner, second_id, second_owner),
            (second_id, second_owner, first_id, first_owner),
        ):
            row = np.asarray([cell_id, neighbor_id, neighbor_owner], dtype=np.int64)
            if owner == rank:
                local_neighbor_rows.append(row)
            else:
                neighbor_outgoing[owner].append(row)
    neighbor_messages = tuple(
        np.stack(rows) if rows else np.zeros((0, 3), dtype=np.int64)
        for rows in neighbor_outgoing
    )
    neighbor_incoming = _owner_exchange_message_banks(
        neighbor_messages, rank, execution_group, axis_name
    )
    local_neighbor_rows.extend(
        np.asarray(bank, dtype=np.int64)[index]
        for bank in neighbor_incoming.values()
        for index in range(np.asarray(bank).shape[0])
    )
    adjacency: dict[int, dict[tuple[int, int], int]] = {
        int(cell_id): {} for cell_id in owned_ids
    }
    for row in local_neighbor_rows:
        cell_id, neighbor_id, neighbor_owner = map(int, row)
        if cell_id not in adjacency or not 0 <= neighbor_owner < parts:
            local_error = "Periodic cell adjacency returned to a nonowner."
            continue
        if cell_id != neighbor_id:
            key = (neighbor_id, neighbor_owner)
            adjacency[cell_id][key] = adjacency[cell_id].get(key, 0) + 1
    _owner_group_fail_if_any(
        local_error, execution_group, axis_name, "periodic quotient adjacency"
    )
    ordered_owned_ids = np.sort(owned_ids, kind="stable")
    offsets = np.zeros((ordered_owned_ids.size + 1,), dtype=np.int64)
    neighbor_ids: list[int] = []
    neighbor_owners: list[int] = []
    neighbor_weights: list[int] = []
    for row, cell_id in enumerate(ordered_owned_ids):
        neighbors = sorted(adjacency[int(cell_id)].items())
        neighbor_ids.extend(neighbor for (neighbor, _), _ in neighbors)
        neighbor_owners.extend(owner for (_, owner), _ in neighbors)
        neighbor_weights.extend(weight for _, weight in neighbors)
        offsets[row + 1] = len(neighbor_ids)
    neighbor_id_array = np.asarray(neighbor_ids, dtype=np.int64)
    neighbor_owner_array = np.asarray(neighbor_owners, dtype=np.int32)
    neighbor_weight_array = np.asarray(neighbor_weights, dtype=np.int64)
    return (
        ordered_owned_ids,
        offsets,
        neighbor_id_array,
        neighbor_owner_array,
        neighbor_weight_array,
    )


def _owner_local_require_periodic_face_coverage(
    face_records: tuple[
        tuple[tuple[tuple[int, tuple[int, ...]], ...], int, int, int], ...
    ],
    owned_cell_ids: np.ndarray,
    dimension: int,
    rank: int,
    execution_group: ExecutionGroup,
    source_id: str,
    source_revision: str,
    source_content_id: str,
    periodic_cell_id: str,
    native_evidence: tuple[Any, ...] | None,
    periodic_orders: np.ndarray,
    axis_name: str,
    /,
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from ....discretization._periodic_exact import reduce_periodic_exponents
    from ..._distribution import (
        _owner_exchange_message_banks,
        _owner_group_allgather,
        _owner_group_fail_if_any,
    )

    parts = len(execution_group.spec.process_indices)
    owned_ids = np.asarray(owned_cell_ids, dtype=np.int64)
    local_error = None
    if owned_ids.ndim != 1 or np.unique(owned_ids).size != owned_ids.size:
        local_error = "Owned periodic cell IDs must be one unique integer row."
    expected: dict[tuple[Any, int, int], tuple[int, int, tuple[int, ...], int]] = {}
    if native_evidence is not None:
        for key, sign, cell_id, neighbor, owner, action, tet in native_evidence:
            identity = (key, int(sign), int(cell_id))
            if (
                identity in expected
                or len(action) != dimension
                or int(tet) < -1
                or int(neighbor) < 0
                or not 0 <= int(owner) < parts
            ):
                local_error = "Native periodic power face evidence is malformed."
            expected[identity] = (int(neighbor), int(owner), tuple(action), int(tet))
        if len(expected) != len(face_records) or set(expected) != {
            (key, int(sign), int(cell_id)) for key, sign, cell_id, _ in face_records
        }:
            local_error = (
                "Native periodic power face evidence does not cover owned faces."
            )
    local_maximum = max(
        (
            len(
                tuple(
                    value
                    for identifier, winding in key
                    for value in (identifier, *winding)
                )
            )
            for key, _, _, _ in face_records
        ),
        default=0,
    )
    widths = _owner_group_allgather(
        np.asarray([local_maximum], dtype=np.int64),
        execution_group,
        axis_name,
    ).reshape(-1)
    width = int(np.max(widths, initial=0))
    row_width = 6 + dimension + width
    outgoing_rows: list[list[np.ndarray]] = [[] for _ in range(parts)]
    local_rows: list[np.ndarray] = []
    for key, sign, cell_id, cell_owner in face_records:
        if (
            sign not in (-1, 1)
            or len(key) < 2
            or any(len(winding) != dimension for _, winding in key)
            or not 0 <= cell_owner < parts
            or cell_owner != rank
        ):
            local_error = "Periodic quotient face incidence is malformed."
            continue
        flattened = tuple(
            value for identifier, winding in key for value in (identifier, *winding)
        )
        destination_hash = canonical_fingerprint(
            {"kind": "periodic-face-shard", "key": key}
        )
        destination = int(destination_hash[:16], 16) % parts
        row = np.zeros((row_width,), dtype=np.int64)
        row[:4] = (sign, cell_id, cell_owner, len(flattened))
        hint = expected.get((key, int(sign), int(cell_id)))
        row[4:6] = (-1, -1) if hint is None else hint[:2]
        if hint is not None:
            row[6 : 6 + dimension] = hint[2]
        row[6 + dimension : 6 + dimension + len(flattened)] = np.asarray(
            flattened, dtype=np.int64
        )
        if destination == rank:
            local_rows.append(row)
        else:
            outgoing_rows[destination].append(row)
    outgoing = tuple(
        np.stack(rows) if rows else np.zeros((0, row_width), dtype=np.int64)
        for rows in outgoing_rows
    )
    incoming = _owner_exchange_message_banks(outgoing, rank, execution_group, axis_name)
    if local_error is None:
        local_rows.extend(
            np.asarray(bank, dtype=np.int64)[index]
            for bank in incoming.values()
            for index in range(np.asarray(bank).shape[0])
        )
    incidences: dict[_PeriodicFaceKey, list[_PeriodicFaceIncidence]] = {}
    for row in local_rows:
        sign, cell_id, cell_owner, length = map(int, row[:4])
        values = np.asarray(row[6 + dimension : 6 + dimension + length], dtype=np.int64)
        if (
            sign not in (-1, 1)
            or cell_owner < 0
            or cell_owner >= parts
            or length < 2 * (dimension + 1)
            or length % (dimension + 1)
            or length > width
        ):
            local_error = "Sharded periodic face-key rows are malformed."
            continue
        stride = dimension + 1
        key = tuple(
            (
                int(values[offset]),
                tuple(int(value) for value in values[offset + 1 : offset + stride]),
            )
            for offset in range(0, length, stride)
        )
        incidences.setdefault(key, []).append(
            (
                sign,
                cell_id,
                cell_owner,
                int(row[4]),
                int(row[5]),
                tuple(int(value) for value in row[6 : 6 + dimension]),
            )
        )
    if local_error is None and any(
        len(records) != 2 or sum(record[0] for record in records) != 0
        for records in incidences.values()
    ):
        local_error = (
            "Periodic quotient faces must have exactly two oppositely oriented cells."
        )
    if local_error is None:
        for records in incidences.values():
            if len(records) != 2:
                continue
            first, second = records
            if (first[3] < 0) != (second[3] < 0):
                local_error = "Native periodic face evidence is missing on one owner."
                break
            if first[3] >= 0 and (
                (first[3], first[4]) != (second[1], second[2])
                or (second[3], second[4]) != (first[1], first[2])
                or np.any(
                    reduce_periodic_exponents(
                        np.asarray(first[5], dtype=np.int64)
                        + np.asarray(second[5], dtype=np.int64),
                        periodic_orders,
                    )
                    != 0
                )
            ):
                local_error = (
                    "Native periodic face neighbor or action disagrees with its owner."
                )
                break
    _owner_group_fail_if_any(
        local_error, execution_group, axis_name, "periodic quotient face coverage"
    )

    (
        ordered_owned_ids,
        offsets,
        neighbor_id_array,
        neighbor_owner_array,
        neighbor_weight_array,
    ) = _owner_local_periodic_adjacency(
        incidences, owned_ids, rank, parts, execution_group, axis_name
    )
    local_face_records = tuple(
        (
            key,
            tuple(sorted((record[0], record[1]) for record in records)),
        )
        for key, records in incidences.items()
    )
    face_counts = _owner_group_allgather(
        np.asarray([len(local_face_records)], dtype=np.int64),
        execution_group,
        axis_name,
    ).reshape(-1)
    if int(np.sum(face_counts)) == 0:
        raise ValueError("Periodic quotient face proof has no cell incidence.")
    face_coverage_id = _owner_local_multiset_identity(
        "periodic-face-coverage",
        {
            "periodic_cell": periodic_cell_id,
            "dimension": dimension,
            "source_content": source_content_id,
        },
        local_face_records,
        source_id,
        source_revision,
        execution_group,
        axis_name,
    )
    return (
        face_coverage_id,
        ordered_owned_ids,
        offsets,
        neighbor_id_array,
        neighbor_owner_array,
        neighbor_weight_array,
    )


def _owner_local_periodic_face_graph(
    mesh_data: dict[str, Any],
    periodic_cell: PeriodicCell,
    rank: int,
    execution_group: ExecutionGroup,
    source_id: str,
    source_revision: str,
    source_content_id: str,
    axis_name: str,
    /,
) -> tuple[str, _OwnerLocalPeriodicFaceRows, np.ndarray]:
    from ....discretization._periodic_exact import identification_orders

    dimension = periodic_cell.ambient_dimension
    cell_ids = np.asarray(mesh_data["cell_ids"], dtype=np.int64)
    owned_cell_rows = np.flatnonzero(np.asarray(mesh_data["owned"], dtype=np.bool_))
    vertex_source_ids = np.asarray(mesh_data["vertex_source_ids"], dtype=np.int64)
    vertex_absolute_windings = np.asarray(
        mesh_data["vertex_absolute_windings"], dtype=np.int64
    )
    cell_vertices = np.asarray(mesh_data["vertices"], dtype=np.int64)
    cell_vertex_valid = np.asarray(mesh_data["vertex_valid"], dtype=np.bool_)
    orders = identification_orders(periodic_cell)
    blocks = tuple(mesh_data["blocks"])
    if blocks and blocks[0]["cell_kind"] == "polyhedron":
        block_rows: dict[int, tuple[dict[str, Any], int]] = {}
        for block_record in blocks:
            for local_row, global_row in enumerate(
                np.asarray(block_record["cell_rows"], dtype=np.int64)
            ):
                row = int(global_row)
                if row in block_rows:
                    raise ValueError(
                        "Periodic polyhedron cell row occurs in multiple blocks."
                    )
                block_rows[row] = (block_record, local_row)
        if set(block_rows) != set(range(cell_ids.size)):
            raise ValueError("Periodic polyhedron blocks do not cover local cell rows.")
        face_rows = []
        for row in owned_cell_rows:
            block_record, local_row = block_rows[int(row)]
            face_offsets = np.asarray(block_record["face_vertex_offsets"], dtype=np.int64)
            face_values = np.asarray(block_record["face_vertex_values"], dtype=np.int64)
            cell_face_offsets = np.asarray(
                block_record["cell_face_offsets"], dtype=np.int64
            )
            cell_face_values = np.asarray(
                block_record["cell_face_values"], dtype=np.int64
            )
            cell_face_signs = np.asarray(block_record["cell_face_signs"], dtype=np.int8)
            cell_faces = []
            for incidence in range(
                int(cell_face_offsets[local_row]),
                int(cell_face_offsets[local_row + 1]),
            ):
                face = int(cell_face_values[incidence])
                start, stop = map(int, face_offsets[face : face + 2])
                loop = face_values[start:stop]
                face_key, orientation = _canonical_periodic_face_key(
                    vertex_source_ids[loop],
                    vertex_absolute_windings[loop],
                    orders,
                )
                cell_faces.append(
                    (face_key, int(cell_face_signs[incidence]) * orientation)
                )
            face_rows.append(tuple(sorted(cell_faces)))
        local_cell_faces = tuple(face_rows)
    else:
        face_rows = []
        for row in owned_cell_rows:
            local_vertices = cell_vertices[row][cell_vertex_valid[row]]
            if local_vertices.size != dimension + 1:
                raise ValueError("Periodic simplex cell has invalid face arity.")
            cell_faces = []
            for omitted in range(dimension + 1):
                face_vertices = local_vertices[
                    np.asarray(
                        [index for index in range(dimension + 1) if index != omitted],
                        dtype=np.int64,
                    )
                ]
                face_key, orientation = _canonical_periodic_face_key(
                    vertex_source_ids[face_vertices],
                    vertex_absolute_windings[face_vertices],
                    orders,
                )
                sign = (1 if omitted % 2 == 0 else -1) * orientation
                cell_faces.append((face_key, sign))
            face_rows.append(tuple(sorted(cell_faces)))
        local_cell_faces = tuple(face_rows)
    cell_owner_ranks = np.asarray(mesh_data["cell_owner_ranks"], dtype=np.int32)
    face_records = tuple(
        (
            key,
            sign,
            int(cell_ids[int(owned_cell_rows[position])]),
            int(cell_owner_ranks[int(owned_cell_rows[position])]),
        )
        for position, cell_faces in enumerate(local_cell_faces)
        for key, sign in cell_faces
    )
    (
        face_coverage_id,
        graph_cell_ids,
        graph_cell_offsets,
        graph_neighbor_ids,
        graph_neighbor_owner_ranks,
        graph_neighbor_weights,
    ) = _owner_local_require_periodic_face_coverage(
        face_records,
        cell_ids[owned_cell_rows],
        dimension,
        rank,
        execution_group,
        source_id,
        source_revision,
        source_content_id,
        periodic_cell.cell_id,
        mesh_data.get("native_face_evidence"),
        orders,
        axis_name,
    )
    cell_row_by_id = {
        int(identifier): row for row, identifier in enumerate(cell_ids.tolist())
    }
    graph_cell_rows = np.asarray(
        [cell_row_by_id.get(int(identifier), -1) for identifier in graph_cell_ids],
        dtype=np.int64,
    )
    if np.any(graph_cell_rows < 0) or not np.array_equal(
        cell_ids[graph_cell_rows], graph_cell_ids
    ):
        raise ValueError("Periodic graph rows differ from owned cell identities.")
    mesh_data["graph_cell_ids"] = graph_cell_ids
    mesh_data["graph_cell_offsets"] = graph_cell_offsets
    mesh_data["graph_neighbor_ids"] = graph_neighbor_ids
    mesh_data["graph_neighbor_owner_ranks"] = graph_neighbor_owner_ranks
    mesh_data["graph_neighbor_weights"] = graph_neighbor_weights
    mesh_data["graph_cell_owner_ranks"] = np.full(
        graph_cell_ids.shape, rank, dtype=np.int32
    )
    mesh_data["graph_cell_weights"] = np.ones(graph_cell_ids.shape, dtype=np.int64)
    return face_coverage_id, local_cell_faces, owned_cell_rows


def _owner_local_periodic_source_authority(
    source: NativePeriodicSource,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> tuple[CompositionEntry, Composition, str]:
    import jax

    from ...._execution_runtime import ExecutionGroup
    from ....lifecycle import Composition, CompositionEntry
    from ..._distribution import _owner_group_allgather

    if (
        not isinstance(source, NativePeriodicSource)
        or not isinstance(source.domain, PeriodicPointOrbits)
        or source.point_owner_ranks is None
        or not isinstance(execution_group, ExecutionGroup)
    ):
        raise TypeError(
            "Owner-local source authority requires typed periodic point shards."
        )
    if not isinstance(axis_name, str) or not axis_name.strip():
        raise ValueError("axis_name must be a non-empty string.")
    members = execution_group.spec.process_indices
    process_index = int(jax.process_index())
    if not execution_group.is_member or process_index not in members:
        raise ValueError("Source authority process is outside its execution group.")
    local_rank = members.index(process_index)
    domain = source.domain
    common = canonical_fingerprint(
        {
            "source_id": source.source_id,
            "source_revision": source.source_revision,
            "periodic_cell": domain.cell.cell_id,
            "periodic_axes": domain.cell.periodic_axes,
            "lattice_vectors": array_tree_fingerprint(
                np.asarray(domain.cell.vectors, dtype=np.float64)
            ),
            "dimension": domain.ambient_dimension,
            "has_site_weights": source.site_weights is not None,
        }
    )
    common_records = _owner_group_allgather(
        np.frombuffer(bytes.fromhex(common), dtype=np.uint8),
        execution_group,
        axis_name,
    )
    if any(
        np.asarray(record, dtype=np.uint8).tobytes().hex() != common
        for record in common_records
    ):
        raise ValueError(
            "Owner-local periodic ranks disagree on source or lattice identity."
        )
    source_content_id = _owner_local_periodic_source_content_identity(
        source,
        local_rank,
        execution_group,
        f"{axis_name}_content",
    )
    point_ids = np.asarray(domain.point_ids, dtype=np.int64)
    owners = np.asarray(source.point_owner_ranks, dtype=np.int32)
    local_site_rows = np.flatnonzero(owners == local_rank)
    source_entity_id = _owner_local_multiset_identity(
        "periodic-point-source-entities",
        {
            "periodic_cell": domain.cell.cell_id,
            "dimension": domain.ambient_dimension,
        },
        tuple((int(point_ids[row]), ()) for row in local_site_rows),
        source.source_id,
        source.source_revision,
        execution_group,
        f"{axis_name}_entities",
    )
    semantics_id = canonical_fingerprint(
        {
            "kind": "owner-local-periodic-source",
            "common_source": common,
            "source_entities": source_entity_id,
        }
    )
    entry = CompositionEntry(
        source,
        entry_id="periodic-source",
        role="topology",
        owner_id="phydrax.meshing.providers.native_periodic",
        structure_id=domain.cell.cell_id,
        revision_id=source.source_revision,
        semantics_id=semantics_id,
    )
    composition = Composition((entry,), boundary_id=semantics_id)
    return entry, composition, source_content_id


def _refresh_owner_local_periodic_delaunay_source(
    source: NativePeriodicSource,
    execution_group: ExecutionGroup,
    local_rank: int,
    /,
    *,
    axis_name: str = "periodic_owner_motion_source",
) -> _OwnerLocalPeriodicSourceRefresh:
    from ...._execution_runtime import ExecutionGroup
    from ..._periodic import PeriodicPointOrbits

    if (
        not isinstance(source, NativePeriodicSource)
        or not isinstance(source.domain, PeriodicPointOrbits)
        or source.point_owner_ranks is None
        or not isinstance(execution_group, ExecutionGroup)
    ):
        raise TypeError(
            "Periodic Delaunay source refresh requires owned periodic point rows."
        )
    if (
        isinstance(local_rank, bool)
        or not isinstance(local_rank, Integral)
        or not 0 <= int(local_rank) < len(execution_group.spec.process_indices)
    ):
        raise ValueError("local_rank is outside the periodic owner group.")
    if not isinstance(axis_name, str) or not axis_name.strip():
        raise ValueError("axis_name must be a non-empty string.")
    if source.site_weights is not None and np.any(
        np.asarray(source.site_weights, dtype=np.float64) != 0.0
    ):
        raise ValueError(
            "Weighted periodic sites retain power-diagram identity; Delaunay motion refuses."
        )
    point_owners = np.asarray(source.point_owner_ranks, dtype=np.int32)
    source_entry, source_composition, source_content_id = (
        _owner_local_periodic_source_authority(
            source, execution_group, f"{axis_name}_source"
        )
    )
    candidate = _owner_local_periodic_delaunay_candidate(
        source,
        point_owners,
        point_owners == int(local_rank),
        int(local_rank),
        execution_group,
        source_content_id,
        initial_margin=1.0,
        axis_name=f"{axis_name}_closure",
    )

    final_domain = PeriodicPointOrbits(
        source.domain.cell,
        candidate["points"],
        candidate["point_ids"],
    )
    final_source = NativePeriodicSource(
        final_domain,
        source.source_id,
        source.source_revision,
        point_owner_ranks=candidate["point_owner_ranks"],
    )
    mesh_data = _owner_local_periodic_delaunay_mesh_data(
        final_source,
        candidate,
        int(local_rank),
    )
    point_ids = np.asarray(final_domain.point_ids, dtype=np.int64)
    point_coordinates = np.asarray(final_domain.points, dtype=np.float64)
    point_order = np.argsort(point_ids, kind="stable")
    exact_root_coordinates = tuple(
        (
            int(point_ids[row]),
            tuple(Fraction.from_float(float(value)) for value in point_coordinates[row]),
        )
        for row in point_order
    )
    return _OwnerLocalPeriodicSourceRefresh(
        source_entry,
        source_composition,
        source_content_id,
        candidate,
        final_source,
        mesh_data,
        exact_root_coordinates,
    )


def _bind_stored_periodic_replay_route(
    view: OwnerLocalCellGeometry,
    source: NativePeriodicSource,
    source_authority: NativePeriodicSource | ExactPowerCellGeometrySource,
    source_manifest_id: str,
    current_specification: SurfaceMeshingSpec | VolumeMeshingSpec,
    execution_group: ExecutionGroup,
    axis_name: str,
    graph_partition_plan: GraphPartitionPlan | None,
    /,
) -> tuple[str, int, str, CompositionEntry]:
    """Agree on the authored route, graph plan, and source-content authority."""
    from ....discretization._exact_power_geometry import ExactPowerCellGeometrySource
    from ....graph._partition import GraphPartitionPlan
    from ..._distribution import (
        _owner_group_fail_if_any,
        OwnerLocalGraphMigrationEvidence,
    )

    power_request = (
        isinstance(current_specification, VolumeMeshingSpec)
        and current_specification.fill_strategy is VolumeFillStrategy.POLYHEDRAL
        and set(current_specification.target.cell_families.required) == {"polyhedron"}
    )
    route_error = None
    if type(source_authority) is ExactPowerCellGeometrySource:
        route = "periodic_power"
        if not power_request:
            route_error = (
                "An exact power map requires its typed polyhedral power specification."
            )
    elif isinstance(source_authority, NativePeriodicSource):
        route = "periodic_power" if power_request else "periodic_delaunay"
        if power_request and (view.source_map_id is not None or view.vertex_ids.size):
            route_error = "A nonempty periodic power view lacks its exact power map."
    else:
        route = ""
        route_error = "Stored periodic part authority has no concrete source owner."
    plan_error = route_error
    if graph_partition_plan is not None and not isinstance(
        graph_partition_plan, GraphPartitionPlan
    ):
        plan_error = "Current periodic graph plan is not GraphPartitionPlan."
    elif (graph_partition_plan is None) != (view.graph_migration_evidence is None):
        plan_error = "Current periodic graph plan differs from stored migration evidence."
    elif graph_partition_plan is not None:
        graph_evidence = view.graph_migration_evidence
        if (
            not isinstance(graph_evidence, OwnerLocalGraphMigrationEvidence)
            or graph_evidence.result.plan_id != graph_partition_plan.plan_id
        ):
            plan_error = (
                "Current periodic graph plan differs from its migration evidence."
            )
    _owner_group_fail_if_any(
        plan_error,
        execution_group,
        f"{axis_name}_graph_plan",
        "stored periodic graph plan binding",
    )
    rank = view.owner_rank
    source_content_id = _owner_local_periodic_source_content_identity(
        source,
        rank,
        execution_group,
        f"{axis_name}_source_content",
    )
    _owner_group_fail_if_any(
        None
        if source_content_id == source_manifest_id
        else "Restored periodic source content differs from its owner-directory root.",
        execution_group,
        f"{axis_name}_source_content_binding",
        "stored periodic source-content binding",
    )
    source_entry, _, authority_content_id = _owner_local_periodic_source_authority(
        source,
        execution_group,
        f"{axis_name}_source_authority",
    )
    _owner_group_fail_if_any(
        None
        if authority_content_id == source_content_id
        else "Rebuilt periodic source authority changed its source content.",
        execution_group,
        f"{axis_name}_source_authority",
        "stored periodic source authority",
    )
    return route, rank, source_content_id, source_entry


def _replay_owned_delaunay_candidate(
    view: OwnerLocalCellGeometry,
    source: NativePeriodicSource,
    source_authority: NativePeriodicSource | ExactPowerCellGeometrySource,
    source_entry: CompositionEntry,
    source_content_id: str,
    current_specification: SurfaceMeshingSpec | VolumeMeshingSpec,
    graph_partition_plan: GraphPartitionPlan | None,
    rank: int,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> tuple[dict[str, Any], dict[str, Any], str, PeriodicCell, dict[str, Any]]:
    """Independently replay Delaunay closure and any accepted graph relocation."""
    from ..._distribution import _owner_group_fail_if_any

    if (
        not isinstance(source.domain, PeriodicPointOrbits)
        or source.point_owner_ranks is None
    ):
        raise TypeError("Stored periodic Delaunay source lacks owned point orbits.")
    candidate = _owner_local_periodic_delaunay_candidate(
        source,
        source.point_owner_ranks,
        np.asarray(source.point_owner_ranks, dtype=np.int32) == rank,
        rank,
        execution_group,
        source_content_id,
        initial_margin=1.0,
        axis_name=f"{axis_name}_delaunay",
    )
    final_domain = PeriodicPointOrbits(
        source.domain.cell, candidate["points"], candidate["point_ids"]
    )
    final_source = NativePeriodicSource(
        final_domain,
        source.source_id,
        source.source_revision,
        point_owner_ranks=candidate["point_owner_ranks"],
    )
    mesh_data = _owner_local_periodic_delaunay_mesh_data(final_source, candidate, rank)
    source_context_id = final_source.binding_id
    periodic_cell = source.domain.cell
    shell_certificate = dict(candidate["periodic_shell_certificate"])
    if graph_partition_plan is not None:
        from ..._distribution import (
            _partition_owner_local_periodic_candidate,
            OwnerLocalGraphMigrationEvidence,
        )

        if source_entry is None:
            raise ValueError("Graph migration restore lacks its current source.")
        pre_graph_authority = _owner_local_periodic_mesh_authority(
            mesh_data,
            source,
            candidate,
            source_entry,
            source_content_id,
            view.coordinate_contract_id,
            current_specification.specification_id,
            "periodic_delaunay",
            view.source_map_id,
            source_context_id,
            rank,
            execution_group,
            f"{axis_name}_graph_source_authority",
        )
        final_source = mesh_data.get("expanded_source_authority", final_source)
        source_context_id = final_source.binding_id
        source_candidate = _owner_local_periodic_candidate_from_mesh_data(
            final_source,
            candidate["candidate_revision_id"],
            mesh_data,
            pre_graph_authority,
            source_entry,
            source_content_id,
            view.coordinate_contract_id,
            rank,
            len(execution_group.spec.process_indices),
            periodic_cell.ambient_dimension,
            periodic_cell,
        )
        graph_result = _partition_owner_local_periodic_candidate(
            source_candidate,
            graph_partition_plan,
            execution_group,
            axis_name=f"{axis_name}_graph_partition",
        )
        final_source, mesh_data, target_cell_ids = (
            _migrate_owner_local_periodic_delaunay_data(
                final_source,
                source_candidate,
                mesh_data,
                graph_result,
                rank,
                execution_group,
                f"{axis_name}_graph_migration",
            )
        )
        if not isinstance(final_source.domain, PeriodicPointOrbits):
            raise TypeError("Periodic graph migration lost point-orbit authority.")
        final_domain = final_source.domain
        candidate = dict(candidate)
        candidate["points"] = np.asarray(final_domain.points, dtype=np.float64)
        candidate["point_ids"] = np.asarray(final_domain.point_ids, dtype=np.int64)
        candidate["point_owner_ranks"] = np.asarray(
            final_source.point_owner_ranks, dtype=np.int32
        )
        candidate["source_owned"] = candidate["point_owner_ranks"] == rank
        source_context_id = final_source.binding_id
        migrated_authority = _owner_local_periodic_mesh_authority(
            mesh_data,
            source,
            candidate,
            source_entry,
            source_content_id,
            view.coordinate_contract_id,
            current_specification.specification_id,
            "periodic_delaunay",
            view.source_map_id,
            source_context_id,
            rank,
            execution_group,
            f"{axis_name}_graph_target_authority",
        )
        final_source = mesh_data.get("expanded_source_authority", final_source)
        source_context_id = final_source.binding_id
        local_error = (
            None
            if migrated_authority.topology_id == pre_graph_authority.topology_id
            and migrated_authority.geometry_id == pre_graph_authority.geometry_id
            and migrated_authority.face_coverage_id
            == pre_graph_authority.face_coverage_id
            else "Replayed graph migration changed exact periodic geometry or coverage."
        )
        _owner_group_fail_if_any(
            local_error,
            execution_group,
            f"{axis_name}_graph_identity",
            "stored periodic graph migration identity",
        )
        renewed_evidence = OwnerLocalGraphMigrationEvidence(
            graph_result,
            source_candidate.candidate_id,
            pre_graph_authority.part_id,
            pre_graph_authority.face_coverage_id,
            pre_graph_authority.owner_directory.directory_id,
            migrated_authority.part_id,
            migrated_authority.owner_directory.directory_id,
            execution_group.spec.group_id,
            rank,
            len(execution_group.spec.process_indices),
            target_cell_ids,
        )
        local_error = (
            None
            if view.graph_migration_evidence is not None
            and renewed_evidence.evidence_id == view.graph_migration_evidence.evidence_id
            else "Replayed graph migration evidence differs from the stored owner result."
        )
        _owner_group_fail_if_any(
            local_error,
            execution_group,
            f"{axis_name}_graph_evidence",
            "stored periodic graph migration evidence",
        )
    if (
        not isinstance(source_authority, NativePeriodicSource)
        or source_authority.binding_id != final_source.binding_id
    ):
        raise ValueError("Replayed Delaunay closure changed its accepted source context.")
    return candidate, mesh_data, source_context_id, periodic_cell, shell_certificate


def _require_replayed_power_graph_current(
    view: OwnerLocalCellGeometry,
    source: NativePeriodicSource,
    mesh_data: dict[str, Any],
    periodic_cell: PeriodicCell,
    graph_partition_plan: GraphPartitionPlan,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> None:
    """Check retained power labels and the exact replayed owner map."""
    from ..._distribution import (
        _owner_group_fail_if_any,
        OwnerLocalGraphMigrationEvidence,
    )

    graph_evidence = view.graph_migration_evidence
    local_error = None
    try:
        if (
            not isinstance(graph_evidence, OwnerLocalGraphMigrationEvidence)
            or graph_evidence.result.plan_id != graph_partition_plan.plan_id
            or not graph_evidence.result.feasible
            or graph_evidence.target_part_id != view.part_id
            or graph_evidence.target_directory_id != view.distribution_id
            or graph_evidence.periodic_face_coverage_id != view.periodic_face_coverage_id
            or graph_evidence.group_id != execution_group.spec.group_id
        ):
            raise ValueError(
                "Stored periodic power graph evidence differs from its target view."
            )
        graph_ids = np.asarray(graph_evidence.result.entity_ids, dtype=np.int64)
        graph_owners = np.asarray(graph_evidence.result.owners, dtype=np.int32)
        owned_rows = np.asarray(mesh_data["owned"], dtype=np.bool_)
        source_ids = np.asarray(mesh_data["cell_ids"], dtype=np.int64)[owned_rows]
        source_owners = np.asarray(mesh_data["cell_owner_ranks"], dtype=np.int32)[
            owned_rows
        ]
        if (
            graph_ids.ndim != 1
            or graph_owners.shape != graph_ids.shape
            or np.unique(graph_ids).size != graph_ids.size
        ):
            raise ValueError("Stored power graph labels are malformed.")
        graph_owner_records = tuple(
            (int(identifier), int(owner))
            for identifier, owner in zip(
                graph_ids.tolist(), graph_owners.tolist(), strict=True
            )
        )
        current_owner_records = tuple(
            (int(identifier), int(owner))
            for identifier, owner in zip(
                source_ids.tolist(), source_owners.tolist(), strict=True
            )
        )
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
        graph_evidence = None
        graph_owner_records = ()
        current_owner_records = ()
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_power_graph_rows",
        "stored periodic power graph rows",
    )
    if graph_evidence is None:
        raise RuntimeError("Collective power graph validation returned no evidence.")
    owner_header = {
        "periodic_cell": periodic_cell.cell_id,
        "graph_plan": graph_partition_plan.plan_id,
    }
    graph_owner_map_id = _owner_local_multiset_identity(
        "periodic-power-cell-owner-map",
        owner_header,
        graph_owner_records,
        source.source_id,
        source.source_revision,
        execution_group,
        f"{axis_name}_power_graph_result",
    )
    current_owner_map_id = _owner_local_multiset_identity(
        "periodic-power-cell-owner-map",
        owner_header,
        current_owner_records,
        source.source_id,
        source.source_revision,
        execution_group,
        f"{axis_name}_power_graph_current",
    )
    local_error = (
        None
        if graph_owner_map_id == current_owner_map_id
        and np.array_equal(
            np.sort(np.asarray(graph_evidence.target_cell_ids, dtype=np.int64)),
            np.sort(source_ids),
        )
        else "Stored periodic power graph owner map differs from its exact cells."
    )
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_power_graph_identity",
        "stored periodic power graph identity",
    )


def _replay_owned_power_candidate(
    view: OwnerLocalCellGeometry,
    source: NativePeriodicSource,
    source_authority: NativePeriodicSource | ExactPowerCellGeometrySource,
    source_content_id: str,
    graph_partition_plan: GraphPartitionPlan | None,
    rank: int,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    ExactPowerCellGeometrySource | None,
    str | None,
    str,
    PeriodicCell,
    dict[str, Any],
]:
    """Independently replay lifted power cells and the accepted coordinate-map authority."""
    from ....discretization._exact_power_geometry import ExactPowerCellGeometrySource
    from .._native_periodic_power import (
        _owner_local_periodic_power_candidate,
        _owner_local_periodic_power_mesh_data,
    )

    source_map_id = None
    if not isinstance(source.domain, PeriodicPointOrbits):
        raise TypeError("Stored periodic power source lacks point orbits.")
    power = _owner_local_periodic_power_candidate(
        source,
        rank,
        execution_group,
        source_content_id,
        axis_name=f"{axis_name}_power",
    )
    candidate = power["candidate"]
    source_map = power["source_map"]
    if source_map is None:
        source_authority_value = power["source"]
        if (
            not isinstance(source_authority, NativePeriodicSource)
            or view.source_map_id is not None
            or view.vertex_ids.size
            or source_authority.binding_id != source_authority_value.binding_id
        ):
            raise ValueError("Replayed empty power shard changed its source authority.")
        source_context_id = source_authority_value.binding_id
    else:
        if (
            type(source_authority) is not ExactPowerCellGeometrySource
            or source_authority.source_id != source.source_id
            or source_authority.source_revision != source.source_revision
            or source_authority.source_map_id != source_map.source_map_id
        ):
            raise ValueError("Replayed exact power map changed its source identity.")
        source_map_id = source_map.source_map_id
        context = source_map.periodic_source_context
        authority_context = source_authority.periodic_source_context
        if (
            context is None
            or authority_context is None
            or context.context_id != authority_context.context_id
        ):
            raise ValueError("Replayed exact power map lost its periodic context.")
        source_context_id = context.context_id
    mesh_data = _owner_local_periodic_power_mesh_data(power, rank)
    periodic_cell = source.domain.cell
    shell_certificate = dict(candidate["periodic_shell_certificate"])
    if graph_partition_plan is not None:
        _require_replayed_power_graph_current(
            view,
            source,
            mesh_data,
            periodic_cell,
            graph_partition_plan,
            execution_group,
            axis_name,
        )
    return (
        candidate,
        mesh_data,
        source_map,
        source_map_id,
        source_context_id,
        periodic_cell,
        shell_certificate,
    )


def _replay_stored_periodic_candidate(
    view: OwnerLocalCellGeometry,
    source: NativePeriodicSource,
    source_authority: NativePeriodicSource | ExactPowerCellGeometrySource,
    source_entry: CompositionEntry,
    source_content_id: str,
    current_specification: SurfaceMeshingSpec | VolumeMeshingSpec,
    graph_partition_plan: GraphPartitionPlan | None,
    route: str,
    rank: int,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    ExactPowerCellGeometrySource | None,
    str | None,
    str,
    dict[str, Any],
    PeriodicCell,
]:
    """Fence failures across both native candidate owners before returning replay data."""
    from ..._distribution import _owner_group_fail_if_any

    local_error: str | None = None
    candidate: dict[str, Any] | None = None
    mesh_data: dict[str, Any] | None = None
    source_map: ExactPowerCellGeometrySource | None = None
    source_map_id: str | None = None
    source_context_id: str | None = None
    shell_certificate: dict[str, Any] | None = None
    periodic_cell = None
    if route == "periodic_delaunay":
        try:
            candidate, mesh_data, source_context_id, periodic_cell, shell_certificate = (
                _replay_owned_delaunay_candidate(
                    view,
                    source,
                    source_authority,
                    source_entry,
                    source_content_id,
                    current_specification,
                    graph_partition_plan,
                    rank,
                    execution_group,
                    axis_name,
                )
            )
        except Exception as error:
            local_error = str(error)
    elif route == "periodic_power":
        try:
            (
                candidate,
                mesh_data,
                source_map,
                source_map_id,
                source_context_id,
                periodic_cell,
                shell_certificate,
            ) = _replay_owned_power_candidate(
                view,
                source,
                source_authority,
                source_content_id,
                graph_partition_plan,
                rank,
                execution_group,
                axis_name,
            )
        except Exception as error:
            local_error = str(error)
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        axis_name,
        "stored native periodic candidate replay",
    )
    if (
        candidate is None
        or mesh_data is None
        or periodic_cell is None
        or source_context_id is None
        or shell_certificate is None
    ):
        raise RuntimeError(
            "Collective periodic candidate replay returned no local result."
        )
    return (
        candidate,
        mesh_data,
        source_map,
        source_map_id,
        source_context_id,
        shell_certificate,
        periodic_cell,
    )


def _bind_exact_periodic_shell_coverage(
    shell_certificate: dict[str, Any],
    exact_volume: Fraction,
    expected_volume: Fraction,
    face_coverage_id: str,
    /,
) -> None:
    """Bind the same exact volume and quotient-face claims at publication and replay."""
    shell_certificate["exact_fundamental_volume"] = (
        exact_volume.numerator,
        exact_volume.denominator,
    )
    shell_certificate["expected_fundamental_volume"] = (
        expected_volume.numerator,
        expected_volume.denominator,
    )
    shell_certificate["quotient_face_coverage_id"] = face_coverage_id


def _reprove_periodic_quotient_identities(
    view: OwnerLocalCellGeometry,
    source: NativePeriodicSource,
    mesh_data: dict[str, Any],
    periodic_cell: PeriodicCell,
    source_content_id: str,
    shell_certificate: dict[str, Any],
    rank: int,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> tuple[str, str, str, str, dict[int, str]]:
    """Reprove the periodic face graph, exact volume and canonical global IDs."""
    face_coverage_id, local_cell_faces, owned_cell_rows = (
        _owner_local_periodic_face_graph(
            mesh_data,
            periodic_cell,
            rank,
            execution_group,
            source.source_id,
            source.source_revision,
            source_content_id,
            f"{axis_name}_faces",
        )
    )
    exact_volume, expected_volume = _owner_local_require_periodic_volume(
        tuple(mesh_data["exact_cell_measures"]),
        np.asarray(mesh_data["owned"], dtype=np.bool_),
        periodic_cell,
        execution_group,
        f"{axis_name}_volume",
    )
    _bind_exact_periodic_shell_coverage(
        shell_certificate, exact_volume, expected_volume, face_coverage_id
    )
    cell_ids = np.asarray(mesh_data["cell_ids"], dtype=np.int64)
    cell_key_offsets = np.asarray(mesh_data["cell_key_offsets"], dtype=np.int64)
    cell_key_sources = np.asarray(mesh_data["cell_key_source_ids"], dtype=np.int64)
    cell_key_windings = np.asarray(
        mesh_data["cell_key_relative_windings"], dtype=np.int64
    )
    topology_payload = tuple(
        (
            int(cell_ids[row]),
            tuple(
                (
                    int(cell_key_sources[index]),
                    tuple(int(value) for value in cell_key_windings[index]),
                )
                for index in range(
                    int(cell_key_offsets[row]), int(cell_key_offsets[row + 1])
                )
            ),
            local_cell_faces[position],
        )
        for position, row in enumerate(owned_cell_rows)
    )
    topology_id = _owner_local_multiset_identity(
        "periodic-quotient-topology",
        {
            "periodic_cell": periodic_cell.cell_id,
            "periodic_axes": periodic_cell.periodic_axes,
            "lattice_vectors": array_tree_fingerprint(
                np.asarray(periodic_cell.vectors, dtype=np.float64)
            ),
            "dimension": periodic_cell.ambient_dimension,
        },
        tuple((record[0], record) for record in topology_payload),
        source.source_id,
        None,
        execution_group,
        f"{axis_name}_topology",
    )
    vertex_owner_ranks = np.asarray(mesh_data["vertex_owner_ranks"], dtype=np.int32)
    owned_vertex_rows = np.flatnonzero(vertex_owner_ranks == rank)
    exact_vertex_coordinates = tuple(mesh_data["exact_vertex_coordinates"])
    vertex_ids = np.asarray(mesh_data["vertex_ids"], dtype=np.int64)
    vertex_coordinate_bits = np.asarray(
        mesh_data["vertex_coordinates"], dtype=np.float64
    ).view(np.uint64)
    if vertex_coordinate_bits.shape != (
        vertex_ids.size,
        periodic_cell.ambient_dimension,
    ):
        raise ValueError("Replayed exact geometry float bits do not match vertex IDs.")
    vertex_source_ids = np.asarray(mesh_data["vertex_source_ids"], dtype=np.int64)
    vertex_absolute_windings = np.asarray(
        mesh_data["vertex_absolute_windings"], dtype=np.int64
    )
    geometry_records = tuple(
        (
            int(vertex_ids[row]),
            (
                tuple(
                    (value.numerator, value.denominator)
                    for value in exact_vertex_coordinates[int(row)]
                ),
                tuple(int(value) for value in vertex_coordinate_bits[int(row)]),
                int(vertex_source_ids[row]),
                tuple(int(value) for value in vertex_absolute_windings[int(row)]),
            ),
        )
        for row in owned_vertex_rows
    )
    geometry_id = _owner_local_multiset_identity(
        "periodic-exact-geometry",
        {
            "coordinate_contract": view.coordinate_contract_id,
            "periodic_cell": periodic_cell.cell_id,
            "dimension": periodic_cell.ambient_dimension,
            "source_content": source_content_id,
        },
        geometry_records,
        source.source_id,
        source.source_revision,
        execution_group,
        f"{axis_name}_geometry",
    )
    periodic_topology_id = canonical_fingerprint(
        {
            "kind": "periodic-owner-local-topology",
            "topology": topology_id,
            "periodic_cell": periodic_cell.cell_id,
        }
    )
    entity_set_ids = {
        degree: canonical_fingerprint(
            {
                "kind": "periodic-owner-local-entity-set",
                "topology": topology_id,
                "dimension": degree,
            }
        )
        for degree in range(periodic_cell.ambient_dimension + 1)
    }
    return (
        face_coverage_id,
        topology_id,
        geometry_id,
        periodic_topology_id,
        entity_set_ids,
    )


def _bind_replayed_delaunay_candidate_to_shell(
    view: OwnerLocalCellGeometry,
    source: NativePeriodicSource,
    candidate: dict[str, Any],
    mesh_data: dict[str, Any],
    periodic_cell: PeriodicCell,
    source_content_id: str,
    source_context_id: str,
    shell_certificate: dict[str, Any],
    face_coverage_id: str,
    topology_id: str,
    geometry_id: str,
    periodic_topology_id: str,
    rank: int,
    execution_group: ExecutionGroup,
    /,
) -> None:
    """Rebuild the exact Delaunay candidate ID carried by the shell certificate."""
    from ..._periodic import OwnerLocalPeriodicCandidate

    source_distribution_id = view.distribution_id
    source_part_id = view.part_id
    source_point_exact = tuple(
        tuple(Fraction.from_float(float(value)) for value in point)
        for point in np.asarray(candidate["points"], dtype=np.float64)
    )
    replayed_candidate = OwnerLocalPeriodicCandidate(
        rank,
        len(execution_group.spec.process_indices),
        periodic_cell.ambient_dimension,
        mesh_data["local_mesh"],
        periodic_cell,
        source_id=source.source_id,
        source_revision=source.source_revision,
        source_manifest_id=source_content_id,
        source_mesh_id=view.source_mesh_id,
        source_distribution_id=source_distribution_id,
        source_part_id=source_part_id,
        source_geometry_id=geometry_id,
        coordinate_contract_id=view.coordinate_contract_id,
        source_topology_id=topology_id,
        periodic_topology_id=periodic_topology_id,
        face_coverage_id=face_coverage_id,
        candidate_revision_id=candidate["candidate_revision_id"],
        periodic_cell_id=periodic_cell.cell_id,
        source_context_id=source_context_id,
        geometry_layout_id=mesh_data["geometry_layout_id"],
        source_point_coordinates=candidate["points"],
        source_point_ids=candidate["point_ids"],
        source_owner_ranks=candidate["point_owner_ranks"],
        source_owned=candidate["source_owned"],
        source_point_exact_coordinates=source_point_exact,
        cell_ids=mesh_data["cell_ids"],
        cell_owner_ranks=mesh_data["cell_owner_ranks"],
        cell_key_offsets=mesh_data["cell_key_offsets"],
        cell_key_source_ids=mesh_data["cell_key_source_ids"],
        cell_key_relative_windings=mesh_data["cell_key_relative_windings"],
        cell_windings=mesh_data["cell_windings"],
        vertex_ids=mesh_data["vertex_ids"],
        vertex_owner_ranks=mesh_data["vertex_owner_ranks"],
        vertex_source_ids=mesh_data["vertex_source_ids"],
        vertex_absolute_windings=mesh_data["vertex_absolute_windings"],
        exact_vertex_coordinates=mesh_data["exact_vertex_coordinates"],
        exact_cell_measures=tuple(mesh_data["exact_cell_measures"]),
        owned_cell_ids=mesh_data["graph_cell_ids"],
        owned_cell_owner_ranks=mesh_data["graph_cell_owner_ranks"],
        owned_cell_weights=mesh_data["graph_cell_weights"],
        cell_neighbor_offsets=mesh_data["graph_cell_offsets"],
        cell_neighbor_ids=mesh_data["graph_neighbor_ids"],
        cell_neighbor_owner_ranks=mesh_data["graph_neighbor_owner_ranks"],
        cell_neighbor_weights=mesh_data["graph_neighbor_weights"],
    )
    shell_certificate["owner_local_candidate_id"] = replayed_candidate.candidate_id


def _replayed_periodic_polyhedral_incidence_matches(
    block: OwnerLocalCellBlock, expected: dict[str, Any], /
) -> bool:
    """Compare reconstructed loops, per-cell face order, and signs exactly."""
    face_offsets = np.asarray(expected["face_vertex_offsets"], dtype=np.int64)
    face_values = np.asarray(expected["face_vertex_values"], dtype=np.int32)
    expected_loops = tuple(
        face_values[face_offsets[row] : face_offsets[row + 1]]
        for row in range(face_offsets.size - 1)
    )
    cell_face_offsets = np.asarray(expected["cell_face_offsets"], dtype=np.int64)
    cell_face_values = np.asarray(expected["cell_face_values"], dtype=np.int64)
    expected_faces = tuple(
        tuple(
            expected_loops[int(face)]
            for face in cell_face_values[
                cell_face_offsets[row] : cell_face_offsets[row + 1]
            ]
        )
        for row in range(cell_face_offsets.size - 1)
    )
    expected_signs = tuple(
        np.asarray(expected["cell_face_signs"], dtype=np.int8)[
            cell_face_offsets[row] : cell_face_offsets[row + 1]
        ]
        for row in range(cell_face_offsets.size - 1)
    )
    return not (
        not np.array_equal(
            np.asarray(block.polyhedron_face_ids),
            np.asarray(expected["face_ids"], dtype=np.int64),
        )
        or len(block.polyhedron_face_vertex_loops or ()) != len(expected_loops)
        or any(
            not np.array_equal(np.asarray(left), right)
            for left, right in zip(
                block.polyhedron_face_vertex_loops or (),
                expected_loops,
                strict=True,
            )
        )
        or len(block.polyhedron_faces or ()) != len(expected_faces)
        or any(
            len(stored_cell) != len(replayed_cell)
            or any(
                not np.array_equal(np.asarray(left), right)
                for left, right in zip(stored_cell, replayed_cell, strict=True)
            )
            for stored_cell, replayed_cell in zip(
                block.polyhedron_faces or (),
                expected_faces,
                strict=True,
            )
        )
        or len(block.polyhedron_face_signs or ()) != len(expected_signs)
        or any(
            not np.array_equal(np.asarray(left), right)
            for left, right in zip(
                block.polyhedron_face_signs or (),
                expected_signs,
                strict=True,
            )
        )
    )


def _periodic_replayed_blocks_error(
    view: OwnerLocalCellGeometry, mesh_data: dict[str, Any], /
) -> str | None:
    """Require the exact local periodic block rows and signed incidence."""
    local_error = None
    expected_blocks = tuple(mesh_data["blocks"])
    if len(view.blocks) != len(expected_blocks):
        local_error = "Stored periodic block count differs from native replay."
    for block, expected in zip(view.blocks, expected_blocks):
        if local_error is not None:
            break
        if (
            block.name != expected["name"]
            or block.cell_kind != expected["cell_kind"]
            or block.element.element_id != expected["element"].element_id
            or canonical_fingerprint(block.chart_arguments)
            != canonical_fingerprint(expected.get("chart_arguments"))
        ):
            local_error = (
                "Stored periodic cell element identity differs from native replay."
            )
            break
        for name in (
            "cell_rows",
            "cell_ids",
            "vertices",
            "vertex_valid",
            "coordinate_routes",
            "element_rows",
            "source_cell_ids",
            "cell_measures",
            "cell_vertex_shifts",
        ):
            stored = getattr(block, name)
            replayed = expected.get(name)
            if (stored is None) != (replayed is None) or (
                stored is not None
                and not np.array_equal(np.asarray(stored), np.asarray(replayed))
            ):
                local_error = f"Stored periodic block {name} differs from native replay."
                break
        if local_error is not None:
            break
        if block.cell_kind == "polyhedron":
            if not _replayed_periodic_polyhedral_incidence_matches(block, expected):
                local_error = (
                    "Stored periodic polyhedral incidence differs from native replay."
                )
                break
    return local_error


def _periodic_replayed_local_geometry_error(
    view: OwnerLocalCellGeometry,
    mesh_data: dict[str, Any],
    source_map: ExactPowerCellGeometrySource | None,
    /,
) -> str | None:
    """Reconstruct the local carrier and verify its exact orbit and map identities."""
    from ....discretization._cell_geometry_validity import cell_geometry_id
    from ....discretization._periodic_exact import identification_id

    local_error = None
    try:
        local_mesh, local_geometry = view.reconstruct_local_geometry()
        replay_mesh = mesh_data["local_mesh"]
        if (local_mesh is None) != (replay_mesh is None):
            raise ValueError("Replayed local mesh emptiness changed.")
        if local_mesh is None:
            if local_geometry is not None or view.local_geometry_id is not None:
                raise ValueError("Empty periodic shard gained a local geometry.")
        else:
            if replay_mesh is None:
                raise ValueError("Replayed nonempty mesh is absent.")
            if (
                local_mesh.topological_dimension != replay_mesh.topological_dimension
                or (local_mesh.periodic_topology is None)
                != (replay_mesh.periodic_topology is None)
                or (
                    local_mesh.periodic_topology is None
                    and local_mesh.topology_id != replay_mesh.topology_id
                )
                or (
                    local_mesh.periodic_topology is not None
                    and replay_mesh.periodic_topology is not None
                    and (
                        identification_id(local_mesh.periodic_topology.cell)
                        != identification_id(replay_mesh.periodic_topology.cell)
                        or local_mesh.periodic_topology.lifted_topology_id
                        != replay_mesh.periodic_topology.lifted_topology_id
                    )
                )
                or not np.array_equal(
                    np.asarray(local_mesh.coordinates),
                    np.asarray(replay_mesh.coordinates),
                )
                or not np.array_equal(
                    np.asarray(local_mesh.vertex_global_ids),
                    np.asarray(replay_mesh.vertex_global_ids),
                )
                or tuple(
                    (block.name, block.cell_kind, block.block_id)
                    for block in local_mesh.blocks
                )
                != tuple(
                    (block.name, block.cell_kind, block.block_id)
                    for block in replay_mesh.blocks
                )
            ):
                raise ValueError("Replayed owner-local mesh connectivity changed.")
            if local_mesh.periodic_topology is not None and any(
                not np.array_equal(stored, replayed)
                for stored, replayed in zip(
                    _canonical_periodic_vertex_orbits(local_mesh),
                    _canonical_periodic_vertex_orbits(replay_mesh),
                    strict=True,
                )
            ):
                raise ValueError("Replayed owner-local vertex orbits changed.")
            # The view's canonical carrier fixes the orbit representatives; the
            # replayed coordinate map must reproduce its geometry exactly.
            replay_geometry = (
                CellGeometrySpec.power(local_mesh, source_map)
                if source_map is not None
                else CellGeometrySpec.affine(local_mesh)
            )
            if local_geometry is None:
                raise ValueError("Replayed owner-local shard lost its geometry.")
            if cell_geometry_id(local_geometry) != cell_geometry_id(replay_geometry):
                raise ValueError(
                    "Reconstructed owner-local coordinate map differs from its "
                    "native replay."
                )
            if cell_geometry_id(local_geometry) != view.local_geometry_id:
                raise ValueError(
                    "Reconstructed owner-local coordinate map differs from its "
                    "stored geometry identity."
                )
    except Exception as error:
        local_error = str(error)
    return local_error


def _periodic_view_replay_error(
    view: OwnerLocalCellGeometry,
    mesh_data: dict[str, Any],
    candidate: dict[str, Any],
    periodic_cell: PeriodicCell,
    source_map: ExactPowerCellGeometrySource | None,
    shell_certificate: dict[str, Any],
    face_coverage_id: str,
    topology_id: str,
    geometry_id: str,
    periodic_topology_id: str,
    entity_set_ids: dict[int, str],
    /,
) -> str | None:
    """Compare stored evidence in the original mismatch-precedence order."""
    stored_shell = dict(view.periodic_shell_certificate or {})
    changed_shell_keys = sorted(
        key
        for key in set(shell_certificate) | set(stored_shell)
        if key not in shell_certificate
        or key not in stored_shell
        or canonical_fingerprint(shell_certificate[key])
        != canonical_fingerprint(stored_shell[key])
    )
    changed_components = tuple(
        name
        for name, unchanged in (
            ("topology", topology_id == view.source_topology_id),
            ("geometry", geometry_id == view.source_geometry_id),
            ("periodic topology", periodic_topology_id == view.periodic_topology_id),
            ("face coverage", face_coverage_id == view.periodic_face_coverage_id),
            (
                f"shell certificate {changed_shell_keys}",
                not changed_shell_keys,
            ),
        )
        if not unchanged
    )
    local_error = (
        None
        if not changed_components
        else "Replayed periodic topology, geometry, or shell evidence changed: "
        + ", ".join(changed_components)
        + "."
    )
    array_pairs = (
        ("cell_rows", "cell_rows"),
        ("cell_ids", "cell_ids"),
        ("owned", "owned"),
        ("cell_measures", "cell_measures"),
        ("cell_owner_ranks", "cell_owner_ranks"),
        ("vertex_rows", "vertex_rows"),
        ("vertex_ids", "vertex_ids"),
        ("vertex_coordinates", "vertex_coordinates"),
        ("coordinate_rows", "coordinate_rows"),
        ("coordinates", "coordinates"),
        ("vertex_source_ids", "vertex_source_ids"),
        ("vertex_owner_ranks", "vertex_owner_ranks"),
        ("vertex_absolute_windings", "vertex_absolute_windings"),
        ("cell_key_offsets", "cell_key_offsets"),
        ("cell_key_source_ids", "cell_key_source_ids"),
        ("cell_key_relative_windings", "cell_key_relative_windings"),
        ("periodic_cell_ids", "periodic_cell_ids"),
        ("vertex_representative_ids", "vertex_representative_ids"),
        ("vertex_windings", "vertex_windings"),
        ("cell_windings", "cell_windings"),
        ("support_fractional_lower", "support_fractional_lower"),
        ("support_fractional_upper", "support_fractional_upper"),
    )
    for view_name, data_name in array_pairs:
        expected = mesh_data[data_name]
        stored = getattr(view, view_name)
        if stored is None or not np.array_equal(np.asarray(stored), np.asarray(expected)):
            local_error = f"Stored periodic {view_name} differs from native replay."
            break
    expected_exact_vertex = (
        None
        if not np.asarray(mesh_data["vertex_ids"]).size
        else tuple(tuple(row) for row in mesh_data["exact_vertex_coordinates"])
    )
    if view.exact_vertex_coordinates != expected_exact_vertex or tuple(
        view.exact_coordinates
    ) != tuple(mesh_data["exact_coordinates"]):
        local_error = "Stored exact coordinate banks differ from native replay."
    if local_error is None:
        for view_name, data_name in (
            ("local_entity_ids", "local_entity_ids"),
            ("entity_vertex_offsets", "entity_vertex_offsets"),
            ("entity_vertex_values", "entity_vertex_values"),
        ):
            stored = dict(getattr(view, view_name))
            expected = mesh_data[data_name]
            if set(stored) != set(expected) or any(
                not np.array_equal(np.asarray(stored[key]), np.asarray(expected[key]))
                for key in expected
            ):
                local_error = f"Stored periodic {view_name} differs from native replay."
                break
    if local_error is None:
        local_error = _periodic_replayed_blocks_error(view, mesh_data)
    if local_error is None:
        for view_name, data_name in (
            ("owned_cell_ids", "graph_cell_ids"),
            ("owned_cell_owner_ranks", "graph_cell_owner_ranks"),
            ("owned_cell_weights", "graph_cell_weights"),
            ("cell_neighbor_offsets", "graph_cell_offsets"),
            ("cell_neighbor_ids", "graph_neighbor_ids"),
            ("cell_neighbor_owner_ranks", "graph_neighbor_owner_ranks"),
            ("cell_neighbor_weights", "graph_neighbor_weights"),
        ):
            if not np.array_equal(
                np.asarray(getattr(view, view_name)),
                np.asarray(mesh_data[data_name]),
            ):
                local_error = f"Stored periodic {view_name} differs from face/CSR replay."
                break
    if local_error is None:
        local_error = _periodic_replayed_local_geometry_error(view, mesh_data, source_map)
    if local_error is None:
        if (
            view.geometry_layout_id != mesh_data["geometry_layout_id"]
            or dict(view.entity_set_ids) != entity_set_ids
            or view.periodic_lift_id != periodic_cell.cell_id
            or not np.array_equal(
                np.asarray(view.periodic_lift_matrix),
                np.asarray(periodic_cell.vectors),
            )
            or not view.coordinates_are_lifted
            or view.candidate_revision_id != candidate["candidate_revision_id"]
            or view.certified_periodic_margin != candidate["certified_periodic_margin"]
        ):
            local_error = "Stored periodic view metadata differs from native replay."
    return local_error


def _require_owner_local_periodic_view_current(
    view: OwnerLocalCellGeometry,
    source: NativePeriodicSource,
    source_authority: NativePeriodicSource | ExactPowerCellGeometrySource,
    source_manifest_id: str,
    current_specification: SurfaceMeshingSpec | VolumeMeshingSpec,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
    *,
    graph_partition_plan: GraphPartitionPlan | None = None,
) -> OwnerLocalPeriodicCandidate | None:
    from ...._execution_runtime import ExecutionGroup
    from ....discretization._exact_power_geometry import ExactPowerCellGeometrySource
    from ....discretization._view_support import OwnerLocalCellGeometry
    from ..._distribution import _owner_group_fail_if_any, ShardedOwnerDirectoryData

    if (
        not isinstance(view, OwnerLocalCellGeometry)
        or not isinstance(source, NativePeriodicSource)
        or not isinstance(source.domain, PeriodicPointOrbits)
        or source.point_owner_ranks is None
        or not isinstance(
            source_authority,
            (NativePeriodicSource, ExactPowerCellGeometrySource),
        )
        or not isinstance(current_specification, (SurfaceMeshingSpec, VolumeMeshingSpec))
        or current_specification.specification_id != view.specification_id
        or not isinstance(execution_group, ExecutionGroup)
        or not isinstance(axis_name, str)
        or not axis_name.strip()
        or not isinstance(view.owner_directory_data, ShardedOwnerDirectoryData)
        or view.owner_directory_data.source_manifest_id != source_manifest_id
        or view.owner_directory_data.group_id != execution_group.spec.group_id
        or view.owner_directory_data.rank != view.owner_rank
        or view.owner_directory_data.part_count
        != len(execution_group.spec.process_indices)
        or source.source_id != view.source_id
        or source.source_revision != view.source_revision
        or not isinstance(source_manifest_id, str)
        or not source_manifest_id
    ):
        raise TypeError(
            "Periodic restore requires its current typed source/view authority."
        )
    if view.adaptive_result is not None:
        if not isinstance(source_authority, NativePeriodicSource):
            raise TypeError(
                "Adaptive simplex restore requires its exact periodic source."
            )
        _require_owner_local_periodic_adaptive_target_current(
            view,
            source,
            source_authority,
            source_manifest_id,
            current_specification,
            execution_group,
            view.owner_rank,
            axis_name=f"{axis_name}_current_target",
        )
        mesh_data = _owner_local_periodic_delaunay_view_mesh_data(
            view, source_authority, source.domain.cell
        )
        return _owner_local_periodic_candidate_from_accepted_view(
            view,
            source_authority,
            mesh_data,
            source_manifest_id,
            view.owner_rank,
            len(execution_group.spec.process_indices),
        )
    route, rank, source_content_id, source_entry = _bind_stored_periodic_replay_route(
        view,
        source,
        source_authority,
        source_manifest_id,
        current_specification,
        execution_group,
        axis_name,
        graph_partition_plan,
    )
    (
        candidate,
        mesh_data,
        source_map,
        source_map_id,
        source_context_id,
        shell_certificate,
        periodic_cell,
    ) = _replay_stored_periodic_candidate(
        view,
        source,
        source_authority,
        source_entry,
        source_content_id,
        current_specification,
        graph_partition_plan,
        route,
        rank,
        execution_group,
        axis_name,
    )
    if (
        source_map_id != view.source_map_id
        or source_context_id != view.source_context_id
        or candidate["candidate_revision_id"] != view.candidate_revision_id
        or not np.array_equal(
            np.asarray(candidate["point_ids"], dtype=np.int64),
            np.asarray(view.source_point_ids, dtype=np.int64),
        )
        or not np.array_equal(
            np.asarray(candidate["point_owner_ranks"], dtype=np.int32),
            np.asarray(view.source_owner_ranks, dtype=np.int32),
        )
        or not np.array_equal(
            np.asarray(candidate["source_owned"], dtype=np.bool_),
            np.asarray(view.source_owned, dtype=np.bool_),
        )
    ):
        local_error = (
            "Replayed periodic source/support shard changed its accepted identity."
        )
    else:
        local_error = None
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        axis_name,
        "stored periodic source/support identity",
    )
    face_coverage_id, topology_id, geometry_id, periodic_topology_id, entity_set_ids = (
        _reprove_periodic_quotient_identities(
            view,
            source,
            mesh_data,
            periodic_cell,
            source_content_id,
            shell_certificate,
            rank,
            execution_group,
            axis_name,
        )
    )
    if route == "periodic_delaunay":
        _bind_replayed_delaunay_candidate_to_shell(
            view,
            source,
            candidate,
            mesh_data,
            periodic_cell,
            source_content_id,
            source_context_id,
            shell_certificate,
            face_coverage_id,
            topology_id,
            geometry_id,
            periodic_topology_id,
            rank,
            execution_group,
        )
    local_error = _periodic_view_replay_error(
        view,
        mesh_data,
        candidate,
        periodic_cell,
        source_map,
        shell_certificate,
        face_coverage_id,
        topology_id,
        geometry_id,
        periodic_topology_id,
        entity_set_ids,
    )
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        axis_name,
        "stored periodic geometry and quotient replay",
    )


def _prepare_periodic_repartition_source(
    assembly: MeshAssembly,
    partition_evidence: OwnerLocalGraphPartitionEvidence,
    current_specification: SurfaceMeshingSpec | VolumeMeshingSpec,
    graph_partition_plan: GraphPartitionPlan,
    execution_group: ExecutionGroup,
    rank: int,
    axis_name: str,
    /,
) -> tuple[
    OwnerLocalCellGeometry,
    NativePeriodicSource,
    ExactPowerCellGeometrySource | None,
    SpatialCoordinateContract,
    PeriodicPointOrbits,
    str,
    str,
    Mapping[str, Any],
    str,
]:
    """Admit the requested labels and bind the accepted owner-local source epoch."""
    from ....discretization._exact_power_geometry import ExactPowerCellGeometrySource
    from ....discretization._view_support import OwnerLocalCellGeometry
    from ....graph._partition import GraphPartitionPlan
    from ....meshing._assembly import MeshAssembly
    from ..._distribution import (
        _owner_group_fail_if_any,
        OwnerLocalGraphPartitionEvidence,
    )

    members = execution_group.spec.process_indices
    local_error = None
    view: OwnerLocalCellGeometry | None = None
    source: NativePeriodicSource | None = None
    source_map: ExactPowerCellGeometrySource | None = None
    coordinate_contract: SpatialCoordinateContract | None = None
    source_domain: PeriodicPointOrbits | None = None
    source_candidate_revision_id: str | None = None
    source_face_coverage_id: str | None = None
    source_shell_certificate: Mapping[str, Any] | None = None
    route = ""
    try:
        if (
            not isinstance(assembly, MeshAssembly)
            or not isinstance(partition_evidence, OwnerLocalGraphPartitionEvidence)
            or not isinstance(
                current_specification, (SurfaceMeshingSpec, VolumeMeshingSpec)
            )
            or not isinstance(graph_partition_plan, GraphPartitionPlan)
            or not isinstance(axis_name, str)
            or not axis_name.strip()
            or not execution_group.is_member
            or assembly.owner_local is not True
            or assembly.local_rank != rank
            or len(assembly.parts) != 1
            or graph_partition_plan.part_count != len(members)
        ):
            raise TypeError(
                "Periodic repartition requires a current owner-local assembly."
            )
        part = assembly.parts[0]
        if not isinstance(part.carrier, OwnerLocalCellGeometry):
            raise TypeError("Periodic repartition requires OwnerLocalCellGeometry.")
        view = part.carrier
        if (
            view.owner_rank != rank
            or view.owner_directory_data.rank != rank
            or view.owner_directory_data.group_id != execution_group.spec.group_id
            or view.owner_directory_data.part_count != len(members)
            or view.part_id != part.part_id
            or view.coordinate_contract_id != part.coordinate_contract.spatial_id
            or view.specification_id != current_specification.specification_id
            or view.periodic_topology_id is None
            or view.periodic_face_coverage_id is None
            or partition_evidence.source_view_id != view.local_view_id
            or partition_evidence.periodic_face_coverage_id
            != view.periodic_face_coverage_id
            or partition_evidence.owner_directory_id != view.distribution_id
            or partition_evidence.result.plan_id != graph_partition_plan.plan_id
            or not partition_evidence.result.feasible
            or not np.array_equal(
                np.asarray(partition_evidence.result.entity_ids, dtype=np.int64),
                np.asarray(view.owned_cell_ids, dtype=np.int64),
            )
            or np.asarray(partition_evidence.result.owners).shape
            != np.asarray(view.owned_cell_ids).shape
        ):
            raise ValueError(
                "Graph labels do not bind this current periodic owner view: "
                f"specification={view.specification_id == current_specification.specification_id}, "
                f"view={partition_evidence.source_view_id == view.local_view_id}, "
                f"coverage={partition_evidence.periodic_face_coverage_id == view.periodic_face_coverage_id}, "
                f"directory={partition_evidence.owner_directory_id == view.distribution_id}, "
                f"plan={partition_evidence.result.plan_id == graph_partition_plan.plan_id}, "
                f"feasible={partition_evidence.result.feasible}, "
                f"entities={np.array_equal(np.asarray(partition_evidence.result.entity_ids, dtype=np.int64), np.asarray(view.owned_cell_ids, dtype=np.int64))}."
            )
        coordinate_contract = part.coordinate_contract
        authority = view.source_geometry_authority
        power_specification = (
            isinstance(current_specification, VolumeMeshingSpec)
            and current_specification.fill_strategy is VolumeFillStrategy.POLYHEDRAL
            and set(current_specification.target.cell_families.required) == {"polyhedron"}
        )
        if isinstance(authority, ExactPowerCellGeometrySource):
            if not power_specification:
                raise ValueError(
                    "Exact periodic power geometry requires a polyhedral specification."
                )
            route = "periodic_power"
        elif isinstance(authority, NativePeriodicSource) and power_specification:
            if (
                view.cell_ids.size
                or view.vertex_ids.size
                or view.source_map_id is not None
            ):
                raise ValueError(
                    "Nonempty periodic power geometry requires its exact source map."
                )
            route = "periodic_power"
        elif isinstance(authority, NativePeriodicSource):
            route = "periodic_delaunay"
        else:
            raise TypeError("Periodic owner view has no concrete source authority.")
        source, source_map = _owner_local_periodic_source_from_view(view)
        source_domain_candidate = source.domain
        if not isinstance(source_domain_candidate, PeriodicPointOrbits):
            raise TypeError("Periodic repartition source lacks point orbits.")
        source_domain = source_domain_candidate
        if (
            source.source_id != view.source_id
            or source.source_revision != view.source_revision
            or source_domain.cell.cell_id != view.periodic_lift_id
            or source.ambient_dimension != view.topological_dimension
            or source.point_owner_ranks is None
        ):
            raise ValueError("Periodic source and accepted owner view differ.")
        if (
            route == "periodic_power"
            and source_map is None
            and (view.cell_ids.size or view.vertex_ids.size)
        ) or (route == "periodic_delaunay" and source_map is not None):
            raise ValueError("Periodic owner route lacks its exact source map.")
        if (
            route == "periodic_delaunay"
            and source.site_weights is not None
            and np.any(np.asarray(source.site_weights, dtype=np.float64) != 0.0)
        ):
            raise ValueError("Weighted periodic sources require exact power geometry.")
        source_candidate_revision_id = view.candidate_revision_id
        source_face_coverage_id = view.periodic_face_coverage_id
        source_shell_certificate = view.periodic_shell_certificate
        if (
            source_candidate_revision_id is None
            or source_face_coverage_id is None
            or not isinstance(source_shell_certificate, Mapping)
        ):
            raise ValueError(
                "Accepted periodic view lacks its current shell certificate."
            )
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_input",
        "periodic graph repartition source",
    )
    if (
        view is None
        or source is None
        or source_domain is None
        or coordinate_contract is None
        or source_candidate_revision_id is None
        or source_face_coverage_id is None
        or source_shell_certificate is None
    ):
        raise RuntimeError(
            "Periodic repartition passed validation without typed source state."
        )
    view.require_owner_directory_current(
        execution_group,
        axis_name=f"{axis_name}_source_directory",
    )
    return (
        view,
        source,
        source_map,
        coordinate_contract,
        source_domain,
        source_candidate_revision_id,
        source_face_coverage_id,
        source_shell_certificate,
        route,
    )


def _repartition_owner_local_periodic_assembly(
    assembly: MeshAssembly,
    partition_evidence: OwnerLocalGraphPartitionEvidence,
    execution_group: ExecutionGroup,
    /,
    *,
    current_specification: SurfaceMeshingSpec | VolumeMeshingSpec,
    graph_partition_plan: GraphPartitionPlan,
    axis_name: str = "owner_local_periodic_repartition",
) -> MeshAssembly:
    import jax

    from ...._execution_runtime import ExecutionGroup
    from ....discretization._cell_geometry_validity import cell_geometry_id
    from ..._distribution import (
        _owner_group_fail_if_any,
        _owner_group_fail_with_reasons,
        OwnerLocalGraphMigrationEvidence,
    )
    from .._native_periodic_power import (
        _owner_local_periodic_power_candidate,
        _owner_local_periodic_power_mesh_data,
    )

    if not isinstance(execution_group, ExecutionGroup):
        raise TypeError("execution_group must be ExecutionGroup.")
    members = execution_group.spec.process_indices
    try:
        rank = members.index(jax.process_index())
    except ValueError as error:
        raise ValueError(
            "The current process is outside the periodic graph group."
        ) from error
    (
        view,
        source,
        source_map,
        coordinate_contract,
        source_domain,
        source_candidate_revision_id,
        source_face_coverage_id,
        source_shell_certificate,
        route,
    ) = _prepare_periodic_repartition_source(
        assembly,
        partition_evidence,
        current_specification,
        graph_partition_plan,
        execution_group,
        rank,
        axis_name,
    )
    authored_source = view.source_value
    if not isinstance(authored_source, NativePeriodicSource):
        raise TypeError("Periodic repartition lacks its authored source value.")
    source_entry, source_composition, source_content_id = (
        _owner_local_periodic_source_authority(
            authored_source,
            execution_group,
            f"{axis_name}_source_authority",
        )
    )
    _owner_group_fail_if_any(
        None
        if source_content_id == view.owner_directory_data.source_manifest_id
        else "Current periodic source content differs from its owner directory.",
        execution_group,
        f"{axis_name}_source_content",
        "periodic repartition source content",
    )
    if source_entry is None or source_composition is None:
        raise RuntimeError("Periodic repartition rebuilt no typed source authority.")

    source_candidate_state: dict[str, Any] = {}
    source_mesh_data: dict[str, Any] = {}
    current_source = source
    source_candidate: OwnerLocalPeriodicCandidate | None = None
    local_error = None
    if route == "periodic_delaunay":
        try:
            source_mesh_data = _owner_local_periodic_delaunay_view_mesh_data(
                view, source, source_domain.cell
            )
            source_candidate = _owner_local_periodic_candidate_from_accepted_view(
                view, source, source_mesh_data, source_content_id, rank, len(members)
            )
            source_candidate_state = {
                "points": np.asarray(source_domain.points, dtype=np.float64),
                "point_ids": np.asarray(source_domain.point_ids, dtype=np.int64),
                "point_owner_ranks": np.asarray(source.point_owner_ranks, dtype=np.int32),
                "source_owned": np.asarray(source.point_owner_ranks, dtype=np.int32)
                == rank,
                "candidate_revision_id": source_candidate_revision_id,
                "certified_periodic_margin": view.certified_periodic_margin,
                "periodic_shell_certificate": dict(source_shell_certificate),
            }
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
    else:
        try:
            current_power = _owner_local_periodic_power_candidate(
                source,
                rank,
                execution_group,
                source_content_id,
                axis_name=f"{axis_name}_power_source",
            )
            current_source = current_power["source"]
            current_map = current_power["source_map"]
            source_mesh_data = _owner_local_periodic_power_mesh_data(current_power, rank)
            _owner_local_periodic_face_graph(
                source_mesh_data,
                source_domain.cell,
                rank,
                execution_group,
                source.source_id,
                source.source_revision,
                source_content_id,
                f"{axis_name}_power_source_faces",
            )
            source_mesh, source_geometry = view.reconstruct_local_geometry()
            generated_mesh = current_power["mesh"]
            generated_geometry = current_power["geometry"]
            current_exact_vertices = (
                ()
                if view.exact_vertex_coordinates is None
                else tuple(tuple(point) for point in view.exact_vertex_coordinates)
            )
            generated_exact_vertices = tuple(
                tuple(point) for point in source_mesh_data["exact_vertex_coordinates"]
            )
            if (
                (None if generated_mesh is None else generated_mesh.mesh_id)
                != view.local_mesh_id
                or (None if source_mesh is None else source_mesh.mesh_id)
                != view.local_mesh_id
                or (
                    None
                    if generated_geometry is None
                    else cell_geometry_id(generated_geometry)
                )
                != view.local_geometry_id
                or (
                    None if source_geometry is None else cell_geometry_id(source_geometry)
                )
                != view.local_geometry_id
                or not np.array_equal(
                    np.asarray(source_mesh_data["cell_ids"], dtype=np.int64),
                    np.asarray(view.cell_ids, dtype=np.int64),
                )
                or not np.array_equal(
                    np.asarray(source_mesh_data["cell_owner_ranks"], dtype=np.int32),
                    np.asarray(view.cell_owner_ranks, dtype=np.int32),
                )
                or not np.array_equal(
                    np.asarray(source_mesh_data["graph_cell_ids"], dtype=np.int64),
                    np.asarray(view.owned_cell_ids, dtype=np.int64),
                )
                or not np.array_equal(
                    np.asarray(
                        source_mesh_data["graph_cell_owner_ranks"], dtype=np.int32
                    ),
                    np.asarray(view.owned_cell_owner_ranks, dtype=np.int32),
                )
                or not np.array_equal(
                    np.asarray(source_mesh_data["graph_cell_weights"]),
                    np.asarray(view.owned_cell_weights),
                )
                or not np.array_equal(
                    np.asarray(source_mesh_data["graph_cell_offsets"], dtype=np.int64),
                    np.asarray(view.cell_neighbor_offsets, dtype=np.int64),
                )
                or not np.array_equal(
                    np.asarray(source_mesh_data["graph_neighbor_ids"], dtype=np.int64),
                    np.asarray(view.cell_neighbor_ids, dtype=np.int64),
                )
                or not np.array_equal(
                    np.asarray(
                        source_mesh_data["graph_neighbor_owner_ranks"], dtype=np.int32
                    ),
                    np.asarray(view.cell_neighbor_owner_ranks, dtype=np.int32),
                )
                or not np.array_equal(
                    np.asarray(
                        source_mesh_data["graph_neighbor_weights"], dtype=np.int64
                    ),
                    np.asarray(view.cell_neighbor_weights, dtype=np.int64),
                )
                or not np.array_equal(
                    np.asarray(source_mesh_data["vertex_ids"], dtype=np.int64),
                    np.asarray(view.vertex_ids, dtype=np.int64),
                )
                or not np.array_equal(
                    np.asarray(
                        source_mesh_data["vertex_coordinates"], dtype=np.float64
                    ).view(np.uint64),
                    np.asarray(view.vertex_coordinates, dtype=np.float64).view(np.uint64),
                )
                or generated_exact_vertices != current_exact_vertices
                or not np.array_equal(
                    np.asarray(
                        tuple(
                            float(value)
                            for value in source_mesh_data["exact_cell_measures"]
                        ),
                        dtype=np.float64,
                    ),
                    np.asarray(view.cell_measures, dtype=np.float64),
                )
                or current_power["candidate"]["candidate_revision_id"]
                != view.candidate_revision_id
            ):
                raise ValueError(
                    "Regenerated periodic power source differs from its accepted view."
                )
            if current_map is None:
                if view.source_map_id is not None or view.vertex_ids.size:
                    raise ValueError(
                        "Nonempty periodic power view lost its exact source map."
                    )
            elif (
                current_map.source_map_id != view.source_map_id
                or current_map.periodic_source_context is None
                or current_map.periodic_source_context.context_id
                != view.source_context_id
            ):
                raise ValueError(
                    "Regenerated exact power map differs from its accepted context."
                )
            source_candidate_state = dict(current_power["candidate"])
            source_candidate_state.update(
                {
                    "points": np.asarray(current_source.domain.points, dtype=np.float64),
                    "point_ids": np.asarray(
                        current_source.domain.point_ids, dtype=np.int64
                    ),
                    "point_owner_ranks": np.asarray(
                        current_source.point_owner_ranks, dtype=np.int32
                    ),
                    "source_owned": np.asarray(
                        current_source.point_owner_ranks, dtype=np.int32
                    )
                    == rank,
                }
            )
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_with_reasons(
        local_error, execution_group, f"{axis_name}_source_replay"
    )

    source_content_id = _owner_local_periodic_source_content_identity(
        current_source,
        rank,
        execution_group,
        f"{axis_name}_source_content",
    )
    target_mesh_data: dict[str, Any] = {}
    target_candidate_state: dict[str, Any] = {}
    target_source = current_source
    target_source_map_id: str | None = None
    target_source_context_id: str | None = None
    target_source_authority: NativePeriodicSource | ExactPowerCellGeometrySource
    target_cell_ids = np.empty((0,), dtype=np.int64)
    if route == "periodic_delaunay":
        candidate = source_candidate
        if candidate is None:
            raise RuntimeError("Periodic Delaunay candidate was not constructed.")
        target_source, target_mesh_data, target_cell_ids = (
            _migrate_owner_local_periodic_delaunay_data(
                current_source,
                candidate,
                source_mesh_data,
                partition_evidence.result,
                rank,
                execution_group,
                f"{axis_name}_delaunay",
            )
        )
        local_error = None
        target_domain: PeriodicPointOrbits | None = None
        try:
            target_domain_candidate = target_source.domain
            if not isinstance(target_domain_candidate, PeriodicPointOrbits):
                raise TypeError("Migrated Delaunay source lost its point-orbit bank.")
            target_domain = target_domain_candidate
            target_candidate_state = dict(source_candidate_state)
            target_candidate_state.update(
                {
                    "points": np.asarray(target_domain.points, dtype=np.float64),
                    "point_ids": np.asarray(target_domain.point_ids, dtype=np.int64),
                    "point_owner_ranks": np.asarray(
                        target_source.point_owner_ranks, dtype=np.int32
                    ),
                    "source_owned": np.asarray(
                        target_source.point_owner_ranks, dtype=np.int32
                    )
                    == rank,
                }
            )
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
        _owner_group_fail_if_any(
            local_error,
            execution_group,
            f"{axis_name}_delaunay_target",
            "periodic Delaunay target source",
        )
        if target_domain is None:
            raise RuntimeError("Periodic Delaunay target source was not rebuilt.")
        target_source_authority = target_source
        target_source_map_id = None
        target_source_context_id = target_source.binding_id
    else:
        local_error = None
        target_site_ids = np.empty((0,), dtype=np.int64)
        target_active_cell_ids = np.empty((0,), dtype=np.int64)
        try:
            (
                migrated_source,
                target_site_ids,
                target_active_cell_ids,
            ) = _migrate_owner_local_periodic_power_source(
                current_source,
                source_candidate_state["point_ids"],
                source_candidate_state["point_owner_ranks"],
                source_candidate_state["source_owned"],
                partition_evidence.result,
                rank,
                execution_group,
                axis_name=f"{axis_name}_power_sites",
            )
            target_power = _owner_local_periodic_power_candidate(
                migrated_source,
                rank,
                execution_group,
                source_content_id,
                axis_name=f"{axis_name}_power_target",
            )
            target_power_source = target_power["source"]
            if not isinstance(target_power_source, NativePeriodicSource):
                raise TypeError(
                    "Regenerated periodic power source is not NativePeriodicSource."
                )
            target_domain_candidate = target_power_source.domain
            if not isinstance(target_domain_candidate, PeriodicPointOrbits):
                raise TypeError(
                    "Regenerated periodic power source lost its point orbits."
                )
            target_domain = target_domain_candidate
            if target_power_source.point_owner_ranks is None:
                raise ValueError("Regenerated periodic power source lacks owner ranks.")
            target_source = target_power_source
            target_owned_site_ids = np.asarray(target_domain.point_ids, dtype=np.int64)[
                np.asarray(target_power_source.point_owner_ranks, dtype=np.int32) == rank
            ]
            if not np.array_equal(
                np.sort(target_owned_site_ids),
                np.sort(np.asarray(target_site_ids, dtype=np.int64)),
            ):
                raise ValueError(
                    "Periodic power migration omitted or duplicated authored sites."
                )
            target_mesh_data = _owner_local_periodic_power_mesh_data(target_power, rank)
            target_cell_ids = np.asarray(target_mesh_data["cell_ids"], dtype=np.int64)[
                np.asarray(target_mesh_data["owned"], dtype=np.bool_)
            ]
            if not np.array_equal(
                target_cell_ids,
                np.asarray(target_active_cell_ids, dtype=np.int64),
            ):
                raise ValueError(
                    "Periodic power migration changed active site-cell ownership."
                )
            target_candidate_state = dict(target_power["candidate"])
            target_candidate_state.update(
                {
                    "points": np.asarray(target_domain.points, dtype=np.float64),
                    "point_ids": np.asarray(target_domain.point_ids, dtype=np.int64),
                    "point_owner_ranks": np.asarray(
                        target_power_source.point_owner_ranks, dtype=np.int32
                    ),
                    "source_owned": np.asarray(
                        target_power_source.point_owner_ranks, dtype=np.int32
                    )
                    == rank,
                }
            )
            target_map = target_power["source_map"]
            if target_map is None:
                if (
                    target_cell_ids.size
                    or np.asarray(target_mesh_data["vertex_ids"]).size
                ):
                    raise ValueError(
                        "Nonempty periodic power target lacks its exact source map."
                    )
                target_source_authority = target_source
                target_source_map_id = None
                target_source_context_id = target_source.binding_id
            else:
                if target_map.periodic_source_context is None:
                    raise ValueError(
                        "Periodic power target lost its exact source context."
                    )
                target_source_authority = target_map
                target_source_map_id = target_map.source_map_id
                target_source_context_id = target_map.periodic_source_context.context_id
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
        _owner_group_fail_if_any(
            local_error,
            execution_group,
            f"{axis_name}_power_migration",
            "periodic power graph migration",
        )

    target_content_id = _owner_local_periodic_source_content_identity(
        target_source,
        rank,
        execution_group,
        f"{axis_name}_target_content",
    )
    _owner_group_fail_if_any(
        None
        if target_content_id == source_content_id
        else "Periodic graph repartition changed authored site coordinates or weights.",
        execution_group,
        f"{axis_name}_source_identity",
        "periodic graph source identity preservation",
    )
    target_mesh_authority = _owner_local_periodic_mesh_authority(
        target_mesh_data,
        target_source,
        target_candidate_state,
        source_entry,
        target_content_id,
        coordinate_contract.spatial_id,
        current_specification.specification_id,
        route,
        target_source_map_id,
        target_source_context_id,
        rank,
        execution_group,
        f"{axis_name}_target_authority",
    )
    target_source = target_mesh_data.get("expanded_source_authority", target_source)
    target_source_context_id = target_source.binding_id
    target_source_authority = target_source
    _owner_group_fail_if_any(
        None
        if target_mesh_authority.topology_id == view.source_topology_id
        and target_mesh_authority.geometry_id == view.source_geometry_id
        and target_mesh_authority.periodic_topology_id == view.periodic_topology_id
        and target_mesh_authority.face_coverage_id == view.periodic_face_coverage_id
        else "Periodic graph repartition changed global topology, geometry, or quotient faces.",
        execution_group,
        f"{axis_name}_global_identity",
        "periodic graph global identity",
    )
    local_error = None
    migration_evidence: OwnerLocalGraphMigrationEvidence | None = None
    try:
        migration_evidence = OwnerLocalGraphMigrationEvidence(
            partition_evidence.result,
            source_candidate_revision_id,
            view.part_id,
            source_face_coverage_id,
            view.distribution_id,
            target_mesh_authority.part_id,
            target_mesh_authority.owner_directory.directory_id,
            execution_group.spec.group_id,
            rank,
            len(members),
            target_cell_ids,
        )
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_evidence",
        "periodic graph migration evidence",
    )
    if migration_evidence is None:
        raise RuntimeError("Periodic graph migration evidence was not constructed.")
    return _owner_local_periodic_assembly_from_state(
        target_source,
        current_specification,
        coordinate_contract,
        source_entry,
        source_composition,
        target_source_authority,
        route,
        target_candidate_state,
        target_mesh_data,
        target_mesh_authority,
        target_source_map_id,
        target_source_context_id,
        rank,
        execution_group,
        target_mesh_data.get("source_coordinate_stencil"),
        target_mesh_data.get("exact_vertex_coordinate_offsets"),
        migration_evidence,
        None,
        graph_partition_plan=graph_partition_plan,
        source_adaptive_result=view.adaptive_result,
        axis_name=f"{axis_name}_publication",
    )


def _adapt_owner_local_periodic_assembly(
    assembly: MeshAssembly,
    specification: SurfaceMeshingSpec | VolumeMeshingSpec,
    execution_group: ExecutionGroup,
    /,
    *,
    axis_name: str = "owner_local_periodic_continuation",
) -> MeshAssembly:
    """Continue accepted periodic simplex geometry from its live bisection families."""
    import jax

    from ....discretization._view_support import OwnerLocalCellGeometry
    from ..._device_adaptation import _adapt_owner_local_periodic
    from ..._distribution import _owner_group_fail_if_any

    rank = execution_group.spec.process_indices.index(jax.process_index())
    view = assembly.parts[0].carrier if len(assembly.parts) == 1 else None
    local_error = None
    if (
        not assembly.owner_local
        or assembly.local_rank != rank
        or not isinstance(view, OwnerLocalCellGeometry)
        or not isinstance(specification, (SurfaceMeshingSpec, VolumeMeshingSpec))
        or view.owner_rank != rank
        or view.adaptive_result is None
        or view.adaptive_result.live_forest is None
        or not isinstance(view.periodic_shell_certificate, Mapping)
    ):
        local_error = "Periodic continuation requires accepted owner-local live families."
    _owner_group_fail_if_any(
        local_error, execution_group, axis_name, "periodic continuation source"
    )
    if (
        not isinstance(view, OwnerLocalCellGeometry)
        or view.adaptive_result is None
        or not isinstance(view.periodic_shell_certificate, Mapping)
    ):
        raise ValueError("Periodic continuation source validation failed.")
    view.require_owner_directory_current(
        execution_group, axis_name=f"{axis_name}_directory"
    )
    source, source_map = _owner_local_periodic_source_from_view(view)
    if source_map is not None or not isinstance(source.domain, PeriodicPointOrbits):
        raise ValueError(
            "Periodic simplex continuation requires exact point-orbit geometry."
        )
    authored = view.source_value
    if not isinstance(authored, NativePeriodicSource):
        raise TypeError("Periodic continuation lacks its authored source.")
    entry, composition, content_id = _owner_local_periodic_source_authority(
        authored, execution_group, f"{axis_name}_source"
    )
    if entry is None or composition is None:
        raise ValueError("Periodic continuation has no source composition.")
    mesh_data = _owner_local_periodic_delaunay_view_mesh_data(
        view, source, source.domain.cell
    )
    candidate = _owner_local_periodic_candidate_from_accepted_view(
        view,
        source,
        mesh_data,
        content_id,
        rank,
        len(execution_group.spec.process_indices),
    )
    execution = _adapt_owner_local_periodic(
        candidate,
        specification,
        execution_group,
        rank,
        axis_name=axis_name,
        live_forest=view.adaptive_result.live_forest,
    )
    candidate_state = {
        "points": np.asarray(source.domain.points, dtype=np.float64),
        "point_ids": np.asarray(source.domain.point_ids, dtype=np.int64),
        "point_owner_ranks": np.asarray(source.point_owner_ranks, dtype=np.int32),
        "source_owned": np.asarray(source.point_owner_ranks, dtype=np.int32) == rank,
        "candidate_revision_id": view.candidate_revision_id,
        "certified_periodic_margin": view.certified_periodic_margin,
        "periodic_shell_certificate": dict(view.periodic_shell_certificate),
    }
    candidate_state["periodic_shell_certificate"]["owner_local_candidate_id"] = (
        candidate.candidate_id
    )
    root_bank = tuple(
        (
            int(identifier),
            tuple(
                Fraction.from_float(float(value))
                for value in np.asarray(point).reshape(-1).tolist()
            ),
        )
        for identifier, point in sorted(
            zip(
                np.asarray(source.domain.point_ids, dtype=np.int64),
                np.asarray(source.domain.points, dtype=np.float64),
                strict=True,
            ),
            key=lambda row: int(row[0]),
        )
    )
    mesh_data, authority, stencil, offsets = _owner_local_periodic_adaptive_target(
        execution,
        view.source_coordinate_stencil,
        view.exact_vertex_coordinate_offsets,
        root_bank,
        source,
        candidate_state,
        entry,
        content_id,
        assembly.parts[0].coordinate_contract.spatial_id,
        specification.specification_id,
        "periodic_delaunay",
        None,
        source.binding_id,
        rank,
        execution_group,
        source.domain.cell,
    )
    target_source = mesh_data.get("expanded_source_authority", source)
    shell = candidate_state["periodic_shell_certificate"]
    shell["exact_fundamental_volume"] = (
        authority.exact_volume.numerator,
        authority.exact_volume.denominator,
    )
    shell["expected_fundamental_volume"] = (
        authority.expected_volume.numerator,
        authority.expected_volume.denominator,
    )
    shell["quotient_face_coverage_id"] = authority.face_coverage_id
    shell["size_evidence_id"] = execution.size_evidence.evidence_id
    return _owner_local_periodic_assembly_from_state(
        authored,
        specification,
        assembly.parts[0].coordinate_contract,
        entry,
        composition,
        target_source,
        "periodic_delaunay",
        candidate_state,
        mesh_data,
        authority,
        None,
        target_source.binding_id,
        rank,
        execution_group,
        stencil,
        offsets,
        None,
        execution,
        axis_name=f"{axis_name}_publication",
    )


def _owner_local_periodic_adaptive_target(
    adaptive_execution: OwnerLocalPeriodicAdaptiveExecution,
    source_coordinate_stencil: VertexInterpolationStencil | None,
    exact_vertex_coordinate_offsets: tuple[tuple[Fraction, ...], ...] | None,
    coordinate_root_bank: tuple[tuple[int, tuple[Fraction, ...]], ...],
    source: NativePeriodicSource,
    candidate: dict[str, Any],
    source_entry: CompositionEntry,
    source_content_id: str,
    coordinate_contract_id: str,
    specification_id: str,
    route: str,
    source_map_id: str | None,
    source_context_id: str | None,
    rank: int,
    execution_group: ExecutionGroup,
    periodic_cell: PeriodicCell,
    /,
) -> tuple[
    dict[str, Any],
    _OwnerLocalPeriodicMeshAuthority,
    VertexInterpolationStencil | None,
    tuple[tuple[Fraction, ...], ...] | None,
]:
    """Accept one size-controlled adaptation and bind its exact target authority."""
    from ..._distribution import _owner_group_fail_if_any

    local_error = adaptive_execution.refusal
    if local_error is None and not adaptive_execution.size_evidence.compliant:
        local_error = "Periodic Delaunay target does not satisfy its exact size controls."
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        "periodic_owner_adaptation_acceptance",
        "periodic exact size compliance",
    )
    target_error = None
    target_mesh_data: dict[str, Any]
    try:
        target_mesh_data = _owner_local_periodic_adaptive_mesh_data(
            adaptive_execution,
            periodic_cell,
            rank,
        )
    except Exception as error:
        target_error = f"{type(error).__name__}: {error}"
        target_mesh_data = {}
    _owner_group_fail_if_any(
        target_error,
        execution_group,
        "periodic_owner_adaptation_target",
        "periodic target local mesh",
    )
    ancestry_error = None
    if adaptive_execution.part_transition is None:
        if np.asarray(target_mesh_data["vertex_ids"]).size:
            ancestry_error = "Periodic target vertices lack a committed exact transition."
        source_coordinate_stencil = None
        exact_vertex_coordinate_offsets = None
    else:
        try:
            (
                source_coordinate_stencil,
                exact_vertex_coordinate_offsets,
            ) = _compose_owner_local_periodic_coordinate_ancestry(
                source_coordinate_stencil,
                ()
                if exact_vertex_coordinate_offsets is None
                else exact_vertex_coordinate_offsets,
                adaptive_execution.part_transition,
            )
            expected_coordinates = tuple(
                tuple(point) for point in target_mesh_data["exact_vertex_coordinates"]
            )
            replayed_coordinates = (
                ()
                if source_coordinate_stencil is None
                else _evaluate_owner_local_periodic_coordinate_ancestry(
                    source_coordinate_stencil,
                    exact_vertex_coordinate_offsets,
                    coordinate_root_bank,
                )
            )
            if replayed_coordinates != expected_coordinates:
                raise ValueError(
                    "Exact periodic midpoint ancestry differs from native target coordinates."
                )
            if source_coordinate_stencil is None:
                exact_vertex_coordinate_offsets = None
        except Exception as error:
            ancestry_error = f"{type(error).__name__}: {error}"
            source_coordinate_stencil = None
            exact_vertex_coordinate_offsets = None
    _owner_group_fail_if_any(
        ancestry_error,
        execution_group,
        "periodic_owner_adaptation_ancestry",
        "periodic exact midpoint ancestry",
    )
    target_mesh_data["source_coordinate_stencil"] = source_coordinate_stencil
    target_mesh_data["exact_vertex_coordinate_offsets"] = exact_vertex_coordinate_offsets
    mesh_authority = _owner_local_periodic_mesh_authority(
        target_mesh_data,
        source,
        candidate,
        source_entry,
        source_content_id,
        coordinate_contract_id,
        specification_id,
        route,
        source_map_id,
        source_context_id,
        rank,
        execution_group,
        "periodic_owner_adaptation_target",
    )
    # Neighbor-halo closure rebinds the cumulative ancestry to the expanded
    # resident vertex bank.
    return (
        target_mesh_data,
        mesh_authority,
        target_mesh_data["source_coordinate_stencil"],
        target_mesh_data["exact_vertex_coordinate_offsets"],
    )


def _publish_periodic_assembly_record(
    record: dict[str, Any],
    part_name: str,
    coordinate_contract: SpatialCoordinateContract,
    mesh_authority: _OwnerLocalPeriodicMeshAuthority,
    directory_id: str,
    dimension: int,
    rank: int,
    execution_group: ExecutionGroup,
    graph_migration_evidence: OwnerLocalGraphMigrationEvidence | None,
    adaptive_execution: OwnerLocalPeriodicAdaptiveExecution | None,
    source_adaptive_result: OwnerLocalPeriodicAdaptiveResult | None,
    graph_partition_plan: GraphPartitionPlan | None,
    axis_name: str,
    /,
) -> MeshAssembly:
    """Construct and collectively publish one view, replaying adaptive authority if present."""
    from ....discretization._view_support import OwnerLocalCellGeometry
    from ..._assembly import MeshAssembly, MeshPart, MeshPartManifest
    from ..._device_adaptation import OwnerLocalPeriodicAdaptiveResult
    from ..._distribution import _owner_group_fail_if_any

    local_error = None
    local_assembly: MeshAssembly | None = None
    try:
        local_geometry = OwnerLocalCellGeometry.from_owner_local_result(record)
        if adaptive_execution is not None:
            adaptive_result = OwnerLocalPeriodicAdaptiveResult.from_execution(
                adaptive_execution, local_geometry
            )
            record["adaptive_result"] = adaptive_result
            record["graph_migration_evidence"] = graph_migration_evidence
            local_geometry = OwnerLocalCellGeometry.from_owner_local_result(record)
        elif source_adaptive_result is not None:
            if graph_partition_plan is None:
                raise RuntimeError(
                    "Adaptive ownership migration requires its accepted graph plan."
                )
            rebound_result = source_adaptive_result.rebind_after_ownership_migration(
                local_geometry,
                graph_partition_plan,
                execution_group,
                axis_name=f"{axis_name}_adaptive_rebind",
            )
            record["adaptive_result"] = rebound_result
            record["graph_migration_evidence"] = graph_migration_evidence
            local_geometry = OwnerLocalCellGeometry.from_owner_local_result(record)
        part = MeshPart(
            part_name, local_geometry, coordinate_contract=coordinate_contract
        )
        manifest = MeshPartManifest(
            part_name,
            mesh_authority.part_id,
            coordinate_contract,
            dimension,
            dimension,
            source_topology_id=mesh_authority.topology_id,
            source_geometry_id=mesh_authority.geometry_id,
            distribution_id=directory_id,
        )
        local_assembly = MeshAssembly((part,), global_parts=(manifest,), local_rank=rank)
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_publication",
        "owner-local periodic assembly",
    )
    if local_assembly is None:
        raise RuntimeError(
            "Owner-local periodic assembly returned without collective acceptance."
        )
    return local_assembly


def _owner_local_periodic_assembly_from_state(
    source: NativePeriodicSource,
    specification: SurfaceMeshingSpec | VolumeMeshingSpec,
    coordinate_contract: SpatialCoordinateContract,
    source_entry: CompositionEntry,
    source_composition: Composition,
    source_authority_value: NativePeriodicSource | ExactPowerCellGeometrySource,
    owner_local_route: str,
    candidate: dict[str, Any],
    mesh_data: dict[str, Any],
    mesh_authority: _OwnerLocalPeriodicMeshAuthority,
    source_map_id: str | None,
    source_context_id: str | None,
    rank: int,
    execution_group: ExecutionGroup,
    source_coordinate_stencil: VertexInterpolationStencil | None,
    exact_vertex_coordinate_offsets: tuple[tuple[Fraction, ...], ...] | None,
    graph_migration_evidence: OwnerLocalGraphMigrationEvidence | None,
    adaptive_execution: OwnerLocalPeriodicAdaptiveExecution | None,
    /,
    *,
    graph_partition_plan: GraphPartitionPlan | None = None,
    source_adaptive_result: OwnerLocalPeriodicAdaptiveResult | None = None,
    axis_name: str,
) -> MeshAssembly:
    from ...._execution_runtime import ExecutionGroup
    from ....discretization._exact_power_geometry import ExactPowerCellGeometrySource
    from ....graph._partition import GraphPartitionPlan
    from ....lifecycle import Composition, CompositionEntry
    from ..._device_adaptation import (
        OwnerLocalPeriodicAdaptiveExecution,
        OwnerLocalPeriodicAdaptiveResult,
    )

    if (
        not isinstance(source, NativePeriodicSource)
        or not isinstance(specification, (SurfaceMeshingSpec, VolumeMeshingSpec))
        or not isinstance(coordinate_contract, SpatialCoordinateContract)
        or not isinstance(source_entry, CompositionEntry)
        or not isinstance(source_composition, Composition)
        or not isinstance(
            source_authority_value,
            (NativePeriodicSource, ExactPowerCellGeometrySource),
        )
        or owner_local_route not in ("periodic_delaunay", "periodic_power")
        or not isinstance(mesh_authority, _OwnerLocalPeriodicMeshAuthority)
        or not isinstance(execution_group, ExecutionGroup)
        or not execution_group.is_member
        or not isinstance(axis_name, str)
        or not axis_name.strip()
        or adaptive_execution is not None
        and not isinstance(adaptive_execution, OwnerLocalPeriodicAdaptiveExecution)
        or source_adaptive_result is not None
        and not isinstance(source_adaptive_result, OwnerLocalPeriodicAdaptiveResult)
        or graph_partition_plan is not None
        and not isinstance(graph_partition_plan, GraphPartitionPlan)
    ):
        raise TypeError("Owner-local periodic publication requires typed state.")
    from ..._periodic import PeriodicPointOrbits

    source_domain_value = source.domain
    if not isinstance(source_domain_value, PeriodicPointOrbits):
        raise TypeError(
            "Owner-local periodic publication requires periodic point orbits."
        )
    source_domain = source_domain_value
    if (
        source_adaptive_result is not None
        and graph_partition_plan is None
        or adaptive_execution is not None
        and source_adaptive_result is not None
    ):
        raise ValueError("Periodic adaptive publication has inconsistent rebind state.")
    shell_certificate = dict(candidate["periodic_shell_certificate"])
    _bind_exact_periodic_shell_coverage(
        shell_certificate,
        mesh_authority.exact_volume,
        mesh_authority.expected_volume,
        mesh_authority.face_coverage_id,
    )
    candidate["periodic_shell_certificate"] = shell_certificate
    successor_authority = _owner_local_periodic_successor_authority(
        mesh_authority,
        source_authority_value,
        source_entry,
        source_composition,
        owner_local_route,
        execution_group,
        axis_name=f"{axis_name}_successor",
    )
    part_authority = successor_authority.part_authority
    bound_witness = successor_authority.bound_witness
    accepted_composition = successor_authority.accepted_composition
    dimension = source.ambient_dimension
    part_name = source.source_id
    entity_set_ids = {
        degree: canonical_fingerprint(
            {
                "kind": "periodic-owner-local-entity-set",
                "topology": mesh_authority.topology_id,
                "dimension": degree,
            }
        )
        for degree in range(dimension + 1)
    }
    record: dict[str, Any] = {
        "part_name": part_name,
        "part_id": mesh_authority.part_id,
        "distribution_id": bound_witness.directory_id,
        "source_id": source.source_id,
        "source_revision": source.source_revision,
        "source_mesh_id": source_entry.structure_id,
        "source_topology_id": mesh_authority.topology_id,
        "source_geometry_id": mesh_authority.geometry_id,
        "source_map_id": source_map_id,
        "geometry_layout_id": mesh_data["geometry_layout_id"],
        "coordinate_contract_id": coordinate_contract.spatial_id,
        "specification_id": specification.specification_id,
        "coordinate_contract": coordinate_contract,
        "topological_dimension": dimension,
        "cell_rows": mesh_data["cell_rows"],
        "cell_ids": mesh_data["cell_ids"],
        "owned": mesh_data["owned"],
        "cell_measures": mesh_data["cell_measures"],
        "cell_owner_ranks": mesh_data["cell_owner_ranks"],
        "owned_cell_ids": mesh_data["graph_cell_ids"],
        "owned_cell_owner_ranks": mesh_data["graph_cell_owner_ranks"],
        "owned_cell_weights": mesh_data["graph_cell_weights"],
        "cell_neighbor_offsets": mesh_data["graph_cell_offsets"],
        "cell_neighbor_ids": mesh_data["graph_neighbor_ids"],
        "cell_neighbor_owner_ranks": mesh_data["graph_neighbor_owner_ranks"],
        "cell_neighbor_weights": mesh_data["graph_neighbor_weights"],
        "support_cell_mask": mesh_data["support_cell_mask"],
        "vertex_rows": mesh_data["vertex_rows"],
        "vertex_ids": mesh_data["vertex_ids"],
        "vertex_coordinates": mesh_data["vertex_coordinates"],
        "exact_vertex_coordinates": (
            None
            if not np.asarray(mesh_data["vertex_ids"]).size
            else mesh_data["exact_vertex_coordinates"]
        ),
        "coordinate_rows": mesh_data["coordinate_rows"],
        "coordinates": mesh_data["coordinates"],
        "exact_coordinates": mesh_data["exact_coordinates"],
        "source_coordinate_stencil": source_coordinate_stencil,
        "exact_vertex_coordinate_offsets": exact_vertex_coordinate_offsets,
        "entity_set_ids": entity_set_ids,
        "local_entity_ids": mesh_data["local_entity_ids"],
        "entity_vertex_offsets": mesh_data["entity_vertex_offsets"],
        "entity_vertex_values": mesh_data["entity_vertex_values"],
        "cell_key_offsets": mesh_data["cell_key_offsets"],
        "cell_key_source_ids": mesh_data["cell_key_source_ids"],
        "cell_key_relative_windings": mesh_data["cell_key_relative_windings"],
        "vertex_source_ids": mesh_data["vertex_source_ids"],
        "source_point_ids": candidate["point_ids"],
        "source_owner_ranks": candidate["point_owner_ranks"],
        "source_owned": candidate["source_owned"],
        "vertex_owner_ranks": mesh_data["vertex_owner_ranks"],
        "vertex_absolute_windings": mesh_data["vertex_absolute_windings"],
        "candidate_revision_id": candidate["candidate_revision_id"],
        "certified_periodic_margin": candidate["certified_periodic_margin"],
        "periodic_shell_certificate": candidate["periodic_shell_certificate"],
        "periodic_topology_id": mesh_authority.periodic_topology_id,
        "periodic_cell_ids": mesh_data["periodic_cell_ids"],
        "vertex_representative_ids": mesh_data["vertex_representative_ids"],
        "vertex_windings": mesh_data["vertex_windings"],
        "cell_windings": mesh_data["cell_windings"],
        "source_context_id": source_context_id,
        "periodic_lift_id": source_domain.cell.cell_id,
        "periodic_lift_matrix": np.asarray(source_domain.cell.vectors, dtype=np.float64),
        "coordinates_are_lifted": True,
        "support_fractional_lower": mesh_data["support_fractional_lower"],
        "support_fractional_upper": mesh_data["support_fractional_upper"],
        "blocks": mesh_data["blocks"],
        "rank": rank,
        "serial_source_view": False,
        "part_authority": part_authority,
        "accepted_composition": accepted_composition,
        "owner_directory_witness": bound_witness,
        "graph_migration_evidence": (
            None
            if adaptive_execution is not None or source_adaptive_result is not None
            else graph_migration_evidence
        ),
    }
    return _publish_periodic_assembly_record(
        record,
        part_name,
        coordinate_contract,
        mesh_authority,
        bound_witness.directory_id,
        dimension,
        rank,
        execution_group,
        graph_migration_evidence,
        adaptive_execution,
        source_adaptive_result,
        graph_partition_plan,
        axis_name,
    )


def _require_stored_power_face_evidence(view: OwnerLocalCellGeometry, /) -> None:
    """Rebind archived native face witnesses to the stored local mesh and graph."""
    from collections import Counter
    from fractions import Fraction

    from ....discretization._cell_complex import PolyhedralConnectivity
    from ....discretization._exact_power_geometry import ExactPowerCellGeometrySource
    from ....discretization._periodic_exact import identification_orders
    from ....discretization.fem._partition_form_moments import _clip_polygon, _planes
    from ....geometry._exact_polyhedral_geometry import _cross3, _sub3

    shell = view.periodic_shell_certificate
    if not isinstance(shell, Mapping) or "native_power_face_evidence" not in shell:
        raise ValueError("Archived periodic power shard lacks native face evidence.")
    evidence = tuple(shell["native_power_face_evidence"])
    mesh, geometry = view.reconstruct_local_geometry()
    if mesh is None:
        if evidence:
            raise ValueError("Empty periodic power shard has native face evidence.")
        return
    if geometry is None or not isinstance(
        geometry.source_map, ExactPowerCellGeometrySource
    ):
        raise ValueError("Archived periodic power face evidence lacks its exact source.")
    source_map = geometry.source_map
    context = source_map.periodic_source_context
    if context is None or not isinstance(mesh.connectivity, PolyhedralConnectivity):
        raise ValueError("Archived periodic power face evidence lacks its quotient.")
    orders = identification_orders(context.periodic_source.cell)
    image_owners = np.asarray(context.image_owners, dtype=np.int64)
    image_windings = np.asarray(context.image_windings, dtype=np.int64)
    source_ids = np.asarray(context.periodic_source.point_ids, dtype=np.int64)
    witness_offsets = np.asarray(source_map.vertex_site_offsets, dtype=np.int64)
    witness_sites = np.asarray(source_map.vertex_sites, dtype=np.int64)
    output_rows = np.asarray(source_map.output_vertex_indices, dtype=np.int64)
    vertex_ids = np.asarray(view.vertex_source_ids, dtype=np.int64)
    vertex_windings = np.asarray(view.vertex_absolute_windings, dtype=np.int64)
    owner_by_id = dict(
        zip(
            np.asarray(view.source_point_ids, dtype=np.int64).tolist(),
            np.asarray(view.source_owner_ranks, dtype=np.int64).tolist(),
            strict=True,
        )
    )
    carrier_points = tuple(
        tuple(Fraction.from_float(float(value)) for value in row)
        for row in np.asarray(source_map.carrier_points, dtype=np.float64)
    )
    carrier_tets = np.asarray(source_map.carrier_tets, dtype=np.int64)

    def face_meets_tet(loop: np.ndarray, tet_index: int) -> bool:
        polygon = tuple(source_map.exact_vertices[int(output_rows[int(v)])] for v in loop)
        tet = tuple(carrier_points[int(v)] for v in carrier_tets[tet_index])
        polygon = _clip_polygon(polygon, _planes("tetrahedron", tet))
        if len(polygon) < 3:
            return False
        if any(len(point) != 3 for point in polygon):
            raise ValueError("Clipped periodic power face is not three-dimensional.")
        points = tuple((x, y, z) for x, y, z in polygon)
        origin = points[0]
        return any(
            any(_cross3(_sub3(points[i], origin), _sub3(points[i + 1], origin)))
            for i in range(1, len(points) - 1)
        )

    resident_ids = set(np.asarray(view.cell_ids, dtype=np.int64).tolist())
    expected = {}
    for key, sign, cell_id, neighbor, owner, action, tet in evidence:
        identity = (key, int(sign), int(cell_id))
        if identity in expected or owner_by_id.get(int(neighbor)) != int(owner):
            raise ValueError("Archived native power face has invalid neighbor ownership.")
        if not -1 <= int(tet) < len(source_map.carrier_tets):
            raise ValueError("Archived native power face has invalid carrier evidence.")
        if int(neighbor) == int(cell_id) and tuple(action) == (0, 0, 0):
            raise ValueError("Archived native power face names the same image twice.")
        # This periodic-power route selects only unshifted base images and
        # each such cell is convex. A resident zero-action peer is therefore
        # the only case whose opposite component is represented locally.
        # Component-general routes cannot infer this from site IDs alone.
        local_counterpart = int(neighbor) in resident_ids and tuple(action) == (0, 0, 0)
        if (int(tet) == -1) != local_counterpart:
            raise ValueError(
                "Archived native power face lost its remote carrier evidence."
            )
        expected[identity] = (int(neighbor), int(owner), tuple(action), int(tet))
    connectivity = mesh.connectivity
    face_offsets = np.asarray(connectivity.face_vertex_offsets, dtype=np.int64)
    face_values = np.asarray(connectivity.face_vertex_values, dtype=np.int64)
    cell_offsets = np.asarray(connectivity.cell_face_offsets, dtype=np.int64)
    cell_faces = np.asarray(connectivity.cell_face_values, dtype=np.int64)
    cell_signs = np.asarray(connectivity.cell_face_sign_values, dtype=np.int64)
    cell_ids = np.asarray(mesh.entity_set(3).entity_ids, dtype=np.int64)
    owned_ids = set(np.asarray(view.owned_cell_ids, dtype=np.int64).tolist())
    graph_counts: Counter[tuple[int, int, int]] = Counter()
    seen = set()
    for row, cell_id_value in enumerate(cell_ids):
        cell_id = int(cell_id_value)
        if cell_id not in owned_ids:
            continue
        for incidence in range(cell_offsets[row], cell_offsets[row + 1]):
            face = int(cell_faces[incidence])
            loop = face_values[face_offsets[face] : face_offsets[face + 1]]
            key, orientation = _canonical_periodic_face_key(
                vertex_ids[loop], vertex_windings[loop], orders
            )
            identity = (key, int(cell_signs[incidence]) * orientation, cell_id)
            if identity not in expected or identity in seen:
                raise ValueError(
                    "Archived native power face orientation or geometry differs."
                )
            seen.add(identity)
            neighbor, owner, action, tet = expected[identity]
            if tet >= 0 and not face_meets_tet(loop, tet):
                raise ValueError("Archived native power face misses its carrier tet.")
            for vertex in loop:
                witness_row = int(output_rows[int(vertex)])
                first, last = witness_offsets[witness_row : witness_row + 2]
                images = witness_sites[first:last]
                signatures = {
                    (
                        int(source_ids[image_owners[image]]),
                        tuple(int(value) for value in image_windings[image]),
                    )
                    for image in images
                }
                if (cell_id, (0, 0, 0)) not in signatures or (
                    neighbor,
                    action,
                ) not in signatures:
                    raise ValueError("Archived native power bisector evidence differs.")
            if neighbor != cell_id:
                graph_counts[(cell_id, neighbor, owner)] += 1
    if seen != set(expected):
        raise ValueError("Archived native power face evidence is incomplete.")
    offsets = np.asarray(view.cell_neighbor_offsets, dtype=np.int64)
    neighbors = np.asarray(view.cell_neighbor_ids, dtype=np.int64)
    owners = np.asarray(view.cell_neighbor_owner_ranks, dtype=np.int64)
    weights = np.asarray(view.cell_neighbor_weights, dtype=np.int64)
    graph_ids = np.asarray(view.owned_cell_ids, dtype=np.int64)
    recorded = Counter(
        {
            (int(cell_id), int(neighbors[index]), int(owners[index])): int(weights[index])
            for row, cell_id in enumerate(graph_ids)
            for index in range(offsets[row], offsets[row + 1])
        }
    )
    if graph_counts != recorded:
        raise ValueError("Archived native power faces disagree with the owner graph.")
