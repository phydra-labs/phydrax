#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""State containers, exact source records, and topology queries for tetra metric adaptation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from fractions import Fraction
from functools import cached_property
from itertools import combinations
from math import lcm
from typing import Any, final, NamedTuple

import equinox as eqx
import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..._exact_kernels import exact_kernel_parallelism
from ..._fingerprint import canonical_fingerprint
from ..._geometry_predicates import orient3d, PredicateMode, PredicateSign
from ..._meshcore import (
    _raise_for_call,
    IntervalBoxProgram,
    IntervalBranchProgram,
    metric_band_quanta,
    metric_congruence_defects,
    metric_interpolations,
    metric_lengths,
    metric_logarithms,
    metric_midpoints,
    metric_relative_determinants,
    metric_tensor_properties,
    metric_tetra_quality,
    metric_tetra_quality_min,
    MetricSource,
    parallel_for,
    PlcBoundaryPolicy,
    TetMesh3D,
    TetMeshArrays,
    TetMeshImplicitSource,
    TetMeshPeriodicState,
    TetMeshSourceComplex,
    tetrahedra_positive_orientation,
)
from ..._physical import SpatialCoordinateContract
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...discretization import CellGeometrySpec, CellMesh
from ...discretization._cell_complex import TetrahedralConnectivity
from ...discretization._cell_geometry_validity import cell_geometry_id
from ...discretization._topology import (
    row_positions,
    sorted_rows,
    sorted_unique_rows,
    unique_rows_inverse,
)
from ...linalg._exact import solve_exact
from .._lineage import EntityLineageKind
from .._metric import _tensor_array
from .._result import CellMeshingResult
from .._topology_edit import CellTopologyEdit, entity_keys, EntityRelations
from ..providers._native_periodic_tet import tet_mesh_periodic_state


_LOWER = 1.0 / np.sqrt(2.0)


_UPPER = np.sqrt(2.0)


_IMPROVEMENT = 1.0e-6


# A metric split point is the metric midpoint rounded to the dyadic grid
# 2**-bits of its edge: 5 bits place it within 1/64 of the edge length.
_SPLIT_PARAMETER_BITS = 5


# Band violations |log(l / band edge)| are compared in quanta of 2**-10: far
# below the band's log half-width log(sqrt(2)) ~ 0.35, so an edge entering
# the band is always progress, while moves changing no violation by a quantum
# are not progress (they would otherwise smooth without bound).
_VIOLATION_QUANTUM = 2.0**-10


# kMetricDeterminantFloor of native quality improvement (improve3d.hpp): below
# this relative determinant |det E| / max_v prod |e| a cell's binary64 metric
# determinant det(E^T E) is not certainly positive. No edit creates such a cell.
_DETERMINANT_FLOOR = 2.0**-22


# Coordinates lie in the exact domain, of magnitude at most 2^120, so an edge
# vector has components of at most 2^121 and a form d^T M d sums nine products
# of at most 2^242 times the largest entry. Entries up to this bound cannot
# overflow it: a larger tensor has no finite length to measure.
_METRIC_ENTRY_BOUND = 2.0**778


# An interior vertex moves along the coordinate axes.
_AXES = np.eye(3, dtype=np.float64)


_AXES.setflags(write=False)


_TETRA_EDGE_CORNERS = tuple(combinations(range(4), 2))


_TETRA_FACE_CORNERS = ((1, 3, 2), (0, 2, 3), (0, 3, 1), (0, 1, 2))


_TETRA_EDGES = np.asarray(_TETRA_EDGE_CORNERS, dtype=np.int32)


_TETRA_FACES = np.asarray(_TETRA_FACE_CORNERS, dtype=np.int32)


_TETRA_EDGES.setflags(write=False)


_TETRA_FACES.setflags(write=False)


def _edge_key(vertices: Iterable[int], /) -> tuple[int, int]:
    try:
        first, second = vertices
    except ValueError as error:
        raise ValueError(
            "A tetra edge key must contain exactly two vertex IDs."
        ) from error
    first, second = int(first), int(second)
    return (first, second) if first <= second else (second, first)


def _face_key(vertices: Iterable[int], /) -> tuple[int, int, int]:
    values = sorted(int(value) for value in vertices)
    if len(values) != 3:
        raise ValueError("A tetra face key must contain exactly three vertex IDs.")
    return values[0], values[1], values[2]


def _tetra_key(vertices: Iterable[int], /) -> tuple[int, int, int, int]:
    values = tuple(int(value) for value in vertices)
    if len(values) != 4:
        raise ValueError("A tetra cell must contain exactly four vertex IDs.")
    return values[0], values[1], values[2], values[3]


class TetraMetricStatus(StrEnum):
    COMPLETE = "complete"
    STALLED = "stalled"
    NUMERICAL_STOP = "numerical_stop"


class TetraMetricUnmetKind(StrEnum):
    """Why an out-of-band edge remains when adaptation stops.

    ``SOURCE_BOUNDARY``: a short edge whose collapse the source boundary forbids
    in both directions (each endpoint fixed, protected, pinned at a source
    corner, or carried by a source triangle/edge that does not hold the other
    endpoint). ``UNREPRESENTABLE``: a long edge refused a split because no
    short dyadic point of it has a consistent binary64 realization.
    ``UNIMPROVED``: an admissible operation exists, but none strictly decreased
    the termination objective within the determinant floor and exact checks.
    """

    SOURCE_BOUNDARY = "source_boundary"
    UNREPRESENTABLE = "unrepresentable"
    UNIMPROVED = "unimproved"


class TetraMetricUnmetEdge(NamedTuple):
    """Witness of one out-of-band edge: its target vertex IDs and metric length."""

    kind: TetraMetricUnmetKind
    vertex_ids: tuple[int, int]
    metric_length: float


@final
class TetraMetricEvidence(StrictModule, NonTrainableState):
    """Actual native operation counts and final SPD-metric measurements.

    The metric lengths, the metric quality and the region volume error are
    binary64 values of the deterministic native kernels (``metric_lengths``,
    ``metric_tetra_quality``, ``metric_relative_determinants``): the same
    mesh gives the same values on every platform, within the error bounds
    stated at the kernels (``exp`` 4 ulp, ``log`` 6 ulp, ``x^(2/3)`` relative
    ``2^-43``). They are measurements of the adapted mesh. During adaptation
    every acceptance that uses such a value is an exact comparison of kernel
    values, and the validity of an edit rests on exact predicates alone.
    """

    status: TetraMetricStatus = eqx.field(static=True)
    passes: int = eqx.field(static=True)
    splits: int = eqx.field(static=True)
    collapses: int = eqx.field(static=True)
    flips23: int = eqx.field(static=True)
    flips32: int = eqx.field(static=True)
    ring_reconnections: int = eqx.field(static=True)
    relocations: int = eqx.field(static=True)
    rejected_topology: int = eqx.field(static=True)
    rejected_protected: int = eqx.field(static=True)
    rejected_uncertain: int = eqx.field(static=True)
    rejected_invalid: int = eqx.field(static=True)
    retriangulations: int = eqx.field(static=True)
    measured_edges: int = eqx.field(static=True)
    out_of_range_edges: int = eqx.field(static=True)
    minimum_metric_length: float = eqx.field(static=True)
    maximum_metric_length: float = eqx.field(static=True)
    minimum_metric_quality: float = eqx.field(static=True)
    maximum_region_volume_error: float = eqx.field(static=True)
    source_boundary_edges: int = eqx.field(static=True)
    unrepresentable_edges: int = eqx.field(static=True)
    unimproved_edges: int = eqx.field(static=True)
    unmet_edges: tuple[TetraMetricUnmetEdge, ...] = eqx.field(static=True)
    implicit_refusals: tuple[int, int] | None = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        status: TetraMetricStatus,
        passes: int,
        splits: int,
        collapses: int,
        flips23: int,
        flips32: int,
        ring_reconnections: int,
        relocations: int,
        rejected_topology: int,
        rejected_protected: int,
        rejected_uncertain: int,
        rejected_invalid: int,
        retriangulations: int,
        measured_edges: int,
        out_of_range_edges: int,
        minimum_metric_length: float,
        maximum_metric_length: float,
        minimum_metric_quality: float,
        maximum_region_volume_error: float,
        unmet_edges: tuple[TetraMetricUnmetEdge, ...],
        implicit_refusals: tuple[int, int] | None = None,
    ) -> None:
        if not isinstance(status, TetraMetricStatus):
            raise TypeError("status must be TetraMetricStatus.")
        counts = (
            passes,
            splits,
            collapses,
            flips23,
            flips32,
            ring_reconnections,
            relocations,
            rejected_topology,
            rejected_protected,
            rejected_uncertain,
            rejected_invalid,
            measured_edges,
            out_of_range_edges,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in (*counts, retriangulations)
        ):
            raise ValueError("Tetra metric counts must be nonnegative integers.")
        if implicit_refusals is not None and (
            len(implicit_refusals) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in implicit_refusals
            )
        ):
            raise ValueError(
                "Implicit source refusal counts must be nonnegative integers."
            )
        values = (
            minimum_metric_length,
            maximum_metric_length,
            minimum_metric_quality,
            maximum_region_volume_error,
        )
        if any(
            not isinstance(value, float) or not np.isfinite(value) or value < 0.0
            for value in values
        ):
            raise ValueError("Tetra metric measurements must be finite and nonnegative.")
        if out_of_range_edges > measured_edges:
            raise ValueError("out_of_range_edges cannot exceed measured_edges.")
        unmet = tuple(unmet_edges)
        if any(
            not isinstance(edge, TetraMetricUnmetEdge)
            or not isinstance(edge.kind, TetraMetricUnmetKind)
            for edge in unmet
        ):
            raise TypeError("unmet_edges must hold TetraMetricUnmetEdge records.")
        if len(unmet) != out_of_range_edges:
            raise ValueError("Every out-of-range edge needs exactly one unmet record.")
        kinds = [edge.kind for edge in unmet]
        self.status = status
        self.passes = passes
        self.splits = splits
        self.collapses = collapses
        self.flips23 = flips23
        self.flips32 = flips32
        self.ring_reconnections = ring_reconnections
        self.relocations = relocations
        self.rejected_topology = rejected_topology
        self.rejected_protected = rejected_protected
        self.rejected_uncertain = rejected_uncertain
        self.rejected_invalid = rejected_invalid
        self.retriangulations = retriangulations
        self.measured_edges = measured_edges
        self.out_of_range_edges = out_of_range_edges
        self.minimum_metric_length = minimum_metric_length
        self.maximum_metric_length = maximum_metric_length
        self.minimum_metric_quality = minimum_metric_quality
        self.maximum_region_volume_error = maximum_region_volume_error
        self.source_boundary_edges = kinds.count(TetraMetricUnmetKind.SOURCE_BOUNDARY)
        self.unrepresentable_edges = kinds.count(TetraMetricUnmetKind.UNREPRESENTABLE)
        self.unimproved_edges = kinds.count(TetraMetricUnmetKind.UNIMPROVED)
        self.unmet_edges = unmet
        self.implicit_refusals = implicit_refusals
        identity = {
            "kind": "tetra-metric-evidence",
            "status": status.value,
            "counts": counts,
            "measurements": values,
            "unmet": tuple(
                (edge.kind.value, edge.vertex_ids, edge.metric_length) for edge in unmet
            ),
        }
        if retriangulations:
            identity["retriangulations"] = retriangulations
        if implicit_refusals is not None:
            identity["implicit_refusals"] = implicit_refusals
        self.evidence_id = canonical_fingerprint(identity)

    @property
    def converged(self) -> bool:
        return self.status is TetraMetricStatus.COMPLETE


type _ExactVertexRows = tuple[tuple[Fraction, Fraction, Fraction], ...]


@final
@dataclass(frozen=True)
class _ExactSourceVertices:
    carrier: np.ndarray
    authored_rows: _ExactVertexRows | None

    @cached_property
    def rows(self) -> _ExactVertexRows:
        if self.authored_rows is not None:
            return self.authored_rows
        return tuple(
            (Fraction(float(x)), Fraction(float(y)), Fraction(float(z)))
            for x, y, z in self.carrier
        )


@final
@dataclass(frozen=True)
class TetraMetricOutcome:
    """Numerical topology edit, vertex metric, and truthful termination evidence."""

    edit: CellTopologyEdit
    metric: np.ndarray
    evidence: TetraMetricEvidence
    _exact_source: _ExactSourceVertices

    @property
    def exact_source_vertices(self) -> _ExactVertexRows:
        """Exact source rows in coordinate order, realized only by readers."""
        return self._exact_source.rows


class _ImplicitMetricSource(NamedTuple):
    value: IntervalBranchProgram
    gradient: IntervalBoxProgram
    tolerance: float
    source_id: str
    source_revision: str
    binding_id: str
    frame_id: str


class _TetTopology(NamedTuple):
    edge_cells: dict[tuple[int, int], tuple[int, ...]]
    face_cells: dict[tuple[int, int, int], tuple[int, ...]]
    vertex_cells: dict[int, tuple[int, ...]]
    cell_vertex_ids: np.ndarray
    vertex_row: dict[int, int]
    cell_row: dict[int, int]
    facet_row: dict[tuple[int, int, int], int]
    segment_row: dict[tuple[int, int], int]


type _SourceTetRecord = tuple[
    int,
    tuple[int, ...],
    tuple[tuple[Fraction, ...], ...],
    tuple[Fraction, ...],
    tuple[float, ...],
    tuple[float, ...],
    tuple[tuple[int, ...], ...],
    int,
]


@final
@dataclass(frozen=True, slots=True, eq=False)
class _SourceRecords:
    """Source cell records in ascending cell ID with their binary64 boxes.

    ``lower`` and ``upper`` repeat each record's box corners as arrays, one row
    per record, so a point is compared against every box in one operation.
    """

    records: tuple[_SourceTetRecord, ...]
    lower: np.ndarray
    upper: np.ndarray

    def __iter__(self) -> Iterator[_SourceTetRecord]:
        return iter(self.records)

    def __len__(self) -> int:
        return len(self.records)


class _EditCounters(NamedTuple):
    splits: int = 0
    collapses: int = 0
    flips23: int = 0
    flips32: int = 0
    ring_reconnections: int = 0
    relocations: int = 0
    rejected_topology: int = 0
    rejected_protected: int = 0
    rejected_uncertain: int = 0
    rejected_invalid: int = 0
    retriangulations: int = 0


@final
@dataclass(slots=True)
class _RelocationSearch:
    """One pending proposal and its finite continuation on an unchanged star."""

    candidates: Iterator[dict[str, Any]]
    proposal: dict[str, Any] | None = None


type _RelocationCaches = tuple[dict[int, _RelocationSearch | None], ...]


@final
@dataclass(frozen=True, eq=False)
class _SourceRegionVolumes(Mapping[int, float]):
    """Ordered source measures, first evaluated by the evidence phase."""

    points: np.ndarray
    cells: np.ndarray
    regions: np.ndarray

    @cached_property
    def _totals(self) -> dict[int, float]:
        return _region_volumes(self.points, self.cells, self.regions)

    def __getitem__(self, region: int, /) -> float:
        return self._totals[region]

    def __iter__(self) -> Iterator[int]:
        return iter(self._totals)

    def __len__(self) -> int:
        return len(self._totals)


@final
@dataclass
class _NativeState:
    native: TetMesh3D
    source_mesh: CellMesh
    source_points: np.ndarray
    exact_source: _ExactSourceVertices
    source_has_authored_rounding: bool
    implicit_groups: frozenset[int]
    target_mesh: CellMesh
    source_metric: np.ndarray
    source_metric_log: np.ndarray
    periodic_vertex_windings: dict[int, np.ndarray]
    # ``tet_mesh_periodic_state`` of ``target_mesh`` with its cell regions in
    # block order, replaced with every committed periodic edit (``None`` off a
    # periodic lift); the next edit's source quotient state.
    periodic_state: TetMeshPeriodicState | None
    source_cell_ids: np.ndarray
    source_vertex_ids: np.ndarray
    source_cell_vertices: np.ndarray
    source_cell_regions: np.ndarray
    source_region_volumes: Mapping[int, float]
    source_cell_blocks: np.ndarray
    source_identity: tuple[str, str, str, str]
    source_face_ids: np.ndarray
    source_segment_ids: np.ndarray
    initial_fixed_ids: np.ndarray
    protected_edge_keys: np.ndarray
    source_edge_codes: np.ndarray
    source_faces: np.ndarray
    source_face_groups: np.ndarray
    source_face_declared: np.ndarray
    source_segments: np.ndarray
    next_native_vertex: int
    next_native_cell: int
    next_native_facet: int
    next_native_segment: int
    next_target_vertex: int
    next_target_cell: int
    block_families: tuple[tuple[str, str], ...]
    history_vertex: list[tuple[int, int, EntityLineageKind]]
    history_cells: list[tuple[int, int, EntityLineageKind]]
    changed_source_cell_ids: set[int]
    # Edges refused for having no binary64-consistent split point.
    unrepresentable_edges: set[tuple[int, int]]
    # Host tables derived from exactly ``snapshot`` (see ``_snapshot_tables``).
    tables: _SnapshotTables | None = None
    # Exact affine frames of carrier simplices, keyed by their ordered source
    # vertex IDs (``_source_carrier_frame``): a pure function of the immutable
    # source, built once per adaptation.
    source_frames: dict[tuple[int, ...], _EntityFrame] = field(default_factory=dict)
    # Corners, projector and orthonormal basis of a carrier's affine hull:
    # kernel values that depend only on the same immutable source.
    source_projections: dict[
        tuple[int, ...], tuple[np.ndarray, np.ndarray, np.ndarray]
    ] = field(default_factory=dict)
    # The native exact source (``_source_bank``), created on first use.
    source_bank: _SourceBank | None = None
    _host_source_records: _SourceRecords | None = field(default=None, init=False)

    @cached_property
    def snapshot(self) -> TetMeshArrays:
        snapshot = self.native.arrays()
        if not (
            np.array_equal(np.sort(snapshot.vertex_ids), np.sort(self.source_vertex_ids))
            and np.array_equal(np.sort(snapshot.cell_ids), self.source_cell_ids)
        ):
            raise ValueError(
                "Native tetra source IDs do not preserve exact lifted ancestry."
            )
        return snapshot

    @property
    def source_exact_points(self) -> _ExactVertexRows:
        return self.exact_source.rows

    @source_exact_points.setter
    def source_exact_points(self, rows: _ExactVertexRows) -> None:
        self.exact_source = _ExactSourceVertices(self.source_points, rows)

    @cached_property
    def source_vertex_rows(self) -> dict[int, int]:
        return {
            identifier: row
            for row, identifier in enumerate(self.source_vertex_ids.tolist())
        }

    # Mutable tables of the host phase schedule. The native route seeds the
    # same identity stencils and ancestry directly in its array banks.
    @cached_property
    def vertex_target_ids(self) -> dict[int, int]:
        return {identifier: identifier for identifier in self.source_vertex_ids.tolist()}

    @cached_property
    def cell_target_ids(self) -> dict[int, int]:
        return {identifier: identifier for identifier in self.source_cell_ids.tolist()}

    @cached_property
    def cell_blocks(self) -> dict[int, int]:
        return dict(
            zip(
                self.source_cell_ids.tolist(),
                self.source_cell_blocks.tolist(),
                strict=True,
            )
        )

    @cached_property
    def cell_ancestry(self) -> dict[int, dict[int, EntityLineageKind]]:
        return {
            identifier: {identifier: EntityLineageKind.PRESERVED}
            for identifier in self.source_cell_ids.tolist()
        }

    @cached_property
    def vertex_stencils(self) -> dict[int, dict[int, Fraction]]:
        one = Fraction(1)
        return {
            identifier: {identifier: one}
            for identifier in self.source_vertex_ids.tolist()
        }

    @cached_property
    def metric_by_vertex(self) -> dict[int, np.ndarray]:
        return {
            identifier: self.source_metric[row].copy()
            for row, identifier in enumerate(self.source_vertex_ids.tolist())
        }

    @cached_property
    def protected_edge_ids(self) -> set[tuple[int, int]]:
        return {tuple(row) for row in self.protected_edge_keys.tolist()}

    @cached_property
    def source_edge_ids(self) -> dict[tuple[int, int], int]:
        keys = entity_keys(self.source_mesh, 1)
        ids = np.asarray(self.source_mesh.entity_set(1).entity_ids)
        return dict(zip(map(tuple, keys.tolist()), ids.tolist(), strict=True))

    @cached_property
    def edge_classes(self) -> dict[tuple[int, int], int]:
        return dict(
            zip(self.source_edge_ids, self.source_edge_codes.tolist(), strict=True)
        )

    @cached_property
    def fixed_vertices(self) -> set[int]:
        return set(self.initial_fixed_ids.tolist())

    @cached_property
    def source_face_group_rows(self) -> dict[int, int]:
        return {
            identifier: row
            for row, identifier in enumerate(self.source_face_ids.tolist())
        }

    @cached_property
    def source_segment_group_rows(self) -> dict[int, int]:
        return {
            identifier: row
            for row, identifier in enumerate(self.source_segment_ids.tolist())
        }

    @cached_property
    def source_face_keys(self) -> np.ndarray:
        return np.sort(self.source_vertex_ids[self.source_faces], axis=1)

    @cached_property
    def source_segment_keys(self) -> np.ndarray:
        return self.source_vertex_ids[self.source_segments]

    @cached_property
    def source_group_triangles(self) -> dict[int, tuple[tuple[int, int, int], ...]]:
        groups: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
        for group, (a, b, c) in zip(
            self.source_face_groups.tolist(), self.source_face_keys.tolist(), strict=True
        ):
            groups[group].append((a, b, c))
        return {group: tuple(triangles) for group, triangles in groups.items()}

    @cached_property
    def source_face_vertices(self) -> dict[int, frozenset[int]]:
        return {
            group: frozenset(vertex for triangle in triangles for vertex in triangle)
            for group, triangles in self.source_group_triangles.items()
        }

    @cached_property
    def source_segment_vertices(self) -> dict[int, frozenset[int]]:
        return {
            row: frozenset(key)
            for row, key in enumerate(self.source_segment_keys.tolist())
        }

    @cached_property
    def declared_source_faces(self) -> frozenset[frozenset[int]]:
        return frozenset(
            map(frozenset, self.source_face_keys[self.source_face_declared].tolist())
        )

    @property
    def source_records(self) -> _SourceRecords:
        """Exact inverse records for the host proposal engine, not the native loop."""
        records = self._host_source_records
        if records is None:
            records = _source_tetra_inverse(
                self.source_points,
                self.source_cell_vertices,
                self.source_vertex_ids,
                self.source_cell_ids,
                exact_points=self.source_exact_points,
            )
            self._host_source_records = records
        return records


@final
@dataclass(slots=True)
class _SnapshotTables:
    """Host tables of one native snapshot, built lazily and shared by every
    phase that reads that snapshot.

    ``snapshot`` is the identity key: each native commit replaces
    ``_NativeState.snapshot`` together with every state map these tables read
    (``vertex_target_ids``, ``metric_by_vertex``, ``target_mesh``), so a
    refused edit, a retry and the next candidate scan reuse the tables.
    """

    snapshot: TetMeshArrays
    topology: _TetTopology | None = None
    edge_rows: np.ndarray | None = None
    metric_table: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    edge_controls: (
        tuple[dict[tuple[int, int], int], dict[tuple[int, int], bool]] | None
    ) = None
    boundary_records: _BoundaryRecords | None = None
    facet_groups: dict[tuple[int, int, int], int] | None = None
    orbit_groups: dict[int, tuple[tuple[tuple[int, ...], ...], ...]] | None = None
    edge_orbits: tuple[tuple[tuple[int, int], ...], ...] | None = None
    face_orbits: tuple[tuple[tuple[int, int, int], ...], ...] | None = None
    vertex_orbits: tuple[tuple[int, ...], ...] | None = None
    vertex_orbit_members: dict[int, tuple[int, ...]] | None = None
    replacement_keys: (
        dict[str, tuple[tuple[tuple[int, ...], ...], frozenset[tuple[int, ...]]]] | None
    ) = None


class _CandidateTetraSnapshot(NamedTuple):
    points: np.ndarray
    tetrahedra: np.ndarray
    tetrahedron_regions: np.ndarray
    vertex_ids: np.ndarray
    cell_ids: np.ndarray


def _band_violations(lengths: np.ndarray, /) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Max-first quantized long and short distances ``|log(l / band edge)|``.

    Each violation is counted in quanta ``_VIOLATION_QUANTUM`` rounded up, so
    any violation is at least one quantum and an in-band edge is none. A
    length that is zero, infinite or not a number has no finite count: it was
    not measured, which is neither inside the band nor a violation of it.
    """
    above, below = metric_band_quanta(
        np.asarray(lengths, dtype=np.float64).reshape((-1,))
    )
    if not (np.all(np.isfinite(above)) and np.all(np.isfinite(below))):
        raise FloatingPointError("A metric edge length is not a positive finite number.")

    def quanta(counts: np.ndarray) -> tuple[int, ...]:
        return tuple(
            sorted((int(value) for value in counts[counts != 0.0].tolist()), reverse=True)
        )

    return quanta(above), quanta(below)


def _objective_decreases(
    removed: np.ndarray, added: np.ndarray, quality_gain: bool, /
) -> bool:
    """Whether a local edit strictly decreases the termination objective.

    The objective is lexicographic: the multiset of quantized long violations,
    then of short violations (``_band_violations``), each in max-first order
    (compare violations sorted descending; a proper prefix is smaller), then
    the cell quality. ``removed`` and ``added`` are the metric lengths of the
    measured edges the edit deletes or creates (or whose length it changes),
    and ``quality_gain`` states that the edit replaces cells whose minimum
    quality ``q`` only by cells better than ``q + _IMPROVEMENT``. Each
    component is a multiset order on a total order, compatible with multiset
    union, so a local decrease is a global one; the quantized violations take
    finitely many values and a mesh has finitely many binary64 states, so
    strictly decreasing edits terminate.
    """
    removed_long, removed_short = _band_violations(removed)
    added_long, added_short = _band_violations(added)
    if added_long != removed_long:
        return added_long < removed_long
    if added_short != removed_short:
        return added_short < removed_short
    return quality_gain


def _metric_logarithms(tensors: np.ndarray, /) -> np.ndarray:
    logarithms, valid = metric_logarithms(tensors)
    if not np.all(valid):
        raise FloatingPointError("Log-Euclidean interpolation requires SPD metrics.")
    return logarithms


def _clears_determinant_floor(corners: np.ndarray, /) -> bool:
    """Whether every created cell clears the improvement determinant floor."""
    _, relative = metric_relative_determinants(corners.reshape((-1, 4, 3)))
    return bool(np.all(relative > _DETERMINANT_FLOOR))


def _floor_oriented(corners: np.ndarray, /) -> bool:
    """Whether cells are positively oriented above the determinant floor.

    The evaluated determinant is within ``50 * 2^-53`` times the largest vertex
    edge product of the exact one, and a relative determinant above
    ``_DETERMINANT_FLOOR`` (2^-22) exceeds that bound by orders of magnitude,
    so the float sign is the exact orientation.
    """
    determinants, relative = metric_relative_determinants(corners.reshape((-1, 4, 3)))
    return bool(np.all(determinants > 0.0)) and bool(
        np.all(relative > _DETERMINANT_FLOOR)
    )


def _metric_midpoint(
    first: np.ndarray,
    second: np.ndarray,
    first_metric: np.ndarray,
    second_metric: np.ndarray,
    /,
) -> tuple[float, np.ndarray]:
    """Parameter and point of an edge at half its metric length."""
    parameters, points = metric_midpoints(
        first[None], second[None], first_metric[None], second_metric[None]
    )
    return float(parameters[0]), points[0]


def _tetra_orientation(
    points: np.ndarray, cells: np.ndarray, mode: PredicateMode, /
) -> np.ndarray:
    """Exact orientation signs; a filtered-mode uncertainty is resolved exactly."""
    if cells.shape[0] == 0:
        return np.zeros((0,), dtype=np.int8)
    corners = points[cells]
    result = orient3d(
        corners[:, 0], corners[:, 1], corners[:, 2], corners[:, 3], mode=mode
    )
    signs = np.asarray(result.signs).copy()
    certain = np.asarray(result.certain)
    if mode is not PredicateMode.EXACT and not np.all(certain):
        uncertain = np.flatnonzero(~certain)
        resolved = orient3d(
            *(corners[uncertain, corner] for corner in range(4)), mode=PredicateMode.EXACT
        )
        signs[uncertain] = np.asarray(resolved.signs)
        certain = certain.copy()
        certain[uncertain] = np.asarray(resolved.certain)
    oriented = np.select(
        (signs == PredicateSign.POSITIVE, signs == PredicateSign.NEGATIVE), (1, -1), 0
    )
    return np.where(~certain, 2, oriented).astype(np.int8)


def _grouped_rows(
    keys: np.ndarray, rows: np.ndarray, /
) -> tuple[list[list[int]], list[tuple[int, ...]]]:
    """Distinct key rows in ascending lexicographic order, each with its
    ascending incidence rows (repeats kept), from ``(n, k)`` keys."""
    if keys.shape[0] == 0:
        return [], []
    order = np.lexsort(
        (rows, *(keys[:, column] for column in range(keys.shape[1] - 1, -1, -1)))
    )
    ordered_keys = keys[order]
    ordered_rows = rows[order].tolist()
    starts = np.concatenate(
        ([0], np.flatnonzero(np.any(ordered_keys[1:] != ordered_keys[:-1], axis=1)) + 1)
    )
    bounds = np.append(starts, keys.shape[0]).tolist()
    return ordered_keys[starts].tolist(), [
        tuple(ordered_rows[begin:end]) for begin, end in zip(bounds[:-1], bounds[1:])
    ]


def _topology(snapshot: TetMeshArrays, /) -> _TetTopology:
    """Edge, face and vertex cell incidence of a snapshot.

    Every dict iterates its keys in ascending order and lists incident cell
    rows in ascending order (``_edge_key``/``_face_key`` keys, Python ints).
    """
    vertex_ids = np.asarray(snapshot.vertex_ids, dtype=np.int64)
    cell_ids = np.asarray(snapshot.cell_ids, dtype=np.int64)
    local_cells = np.asarray(snapshot.tetrahedra, dtype=np.int64).reshape((-1, 4))
    cells = np.asarray(vertex_ids[local_cells], dtype=np.int64).reshape((-1, 4))
    rows = np.arange(cells.shape[0], dtype=np.int64)
    edge_keys, edge_incidence = _grouped_rows(
        np.sort(cells[:, _TETRA_EDGES], axis=2).reshape((-1, 2)), np.repeat(rows, 6)
    )
    face_keys, face_incidence = _grouped_rows(
        np.sort(cells[:, _TETRA_FACES], axis=2).reshape((-1, 3)), np.repeat(rows, 4)
    )
    vertex_keys, vertex_incidence = _grouped_rows(
        cells.reshape((-1, 1)), np.repeat(rows, 4)
    )
    facet_keys = np.sort(vertex_ids[np.asarray(snapshot.faces, dtype=np.int64)], axis=1)
    segment_keys = np.sort(
        vertex_ids[np.asarray(snapshot.segments, dtype=np.int64)], axis=1
    )
    return _TetTopology(
        dict(zip(map(tuple, edge_keys), edge_incidence, strict=True)),
        dict(zip(map(tuple, face_keys), face_incidence, strict=True)),
        {key[0]: value for key, value in zip(vertex_keys, vertex_incidence, strict=True)},
        cells,
        {int(identifier): row for row, identifier in enumerate(vertex_ids.tolist())},
        {int(identifier): row for row, identifier in enumerate(cell_ids.tolist())},
        {
            (int(row[0]), int(row[1]), int(row[2])): index
            for index, row in enumerate(facet_keys.tolist())
        },
        {
            (int(row[0]), int(row[1])): index
            for index, row in enumerate(segment_keys.tolist())
        },
    )


def _snapshot_tables(state: _NativeState, /) -> _SnapshotTables:
    tables = state.tables
    if tables is None or tables.snapshot is not state.snapshot:
        tables = _SnapshotTables(state.snapshot)
        state.tables = tables
    return tables


def _state_topology(state: _NativeState, /) -> _TetTopology:
    """Topology of the current snapshot, built once per snapshot."""
    tables = _snapshot_tables(state)
    if tables.topology is None:
        tables.topology = _topology(tables.snapshot)
    return tables.topology


def _state_edge_rows(state: _NativeState, /) -> np.ndarray:
    """``(E, 2)`` snapshot vertex rows of the topology's edges, in key order."""
    tables = _snapshot_tables(state)
    if tables.edge_rows is None:
        topology = _state_topology(state)
        vertex_ids = np.asarray(tables.snapshot.vertex_ids, dtype=np.int64)
        keys = np.asarray(list(topology.edge_cells), dtype=np.int64).reshape((-1, 2))
        order = np.argsort(vertex_ids, kind="stable")
        rows = order[np.searchsorted(vertex_ids[order], keys)]
        rows.setflags(write=False)
        tables.edge_rows = rows
    return tables.edge_rows


def _disjoint_candidates(
    candidates: list[tuple[tuple[Any, ...], Any, frozenset[int]]], /
) -> list[Any]:
    """Deterministic greedy maximal set over complete finite cavity records."""
    selected: list[Any] = []
    occupied: set[int] = set()
    for _, value, cavity in sorted(candidates, key=lambda row: row[0]):
        if occupied.isdisjoint(cavity):
            selected.append(value)
            occupied.update(cavity)
    return selected


def _oriented_tetrahedra(
    points: np.ndarray,
    topology: _TetTopology,
    cells: np.ndarray,
    mode: PredicateMode,
    /,
    *,
    reversible: bool = False,
) -> np.ndarray | None:
    """Local rows of cells that are all positively oriented in the given order.

    A cell is never reoriented on its own: a negatively oriented cell in an
    otherwise positive set is inverted. ``reversible`` admits a set whose cells
    are all negative, i.e. given in the uniformly mirrored corner order, and
    returns it uniformly reversed.
    """
    local = np.asarray(
        [[topology.vertex_row[int(vertex)] for vertex in cell] for cell in cells],
        dtype=np.int64,
    ).reshape((-1, 4))
    signs = _tetra_orientation(points, local, mode)
    if np.all(signs == 1):
        return local
    if reversible and np.all(signs == -1):
        local[:, [2, 3]] = local[:, [3, 2]]
        return local
    return None


def _edge_ring(
    topology: _TetTopology, edge: tuple[int, int], cell_rows: tuple[int, ...], /
) -> tuple[int, ...] | None:
    adjacency: dict[int, set[int]] = defaultdict(set)
    for cell_row in cell_rows:
        other = [
            int(vertex)
            for vertex in topology.cell_vertex_ids[cell_row]
            if int(vertex) not in edge
        ]
        if len(other) != 2:
            return None
        a, b = other
        adjacency[a].add(b)
        adjacency[b].add(a)
    if len(adjacency) < 3 or any(len(neighbors) != 2 for neighbors in adjacency.values()):
        return None
    start = min(adjacency)
    previous = start
    current = min(adjacency[start])
    ring = [start, current]
    while current != start:
        following = next(
            (value for value in sorted(adjacency[current]) if value != previous), None
        )
        if following is None or len(ring) > len(adjacency):
            return None
        previous, current = current, following
        if current != start:
            if current in ring:
                return None
            ring.append(current)
    if len(ring) != len(adjacency):
        return None
    return tuple(ring)


def _best_ring_triangulation(
    points: np.ndarray,
    metrics: np.ndarray,
    topology: _TetTopology,
    edge: tuple[int, int],
    ring: tuple[int, ...],
    mode: PredicateMode,
    /,
) -> tuple[tuple[tuple[int, int, int, int], ...], float] | None:
    """Band-first, then max-min quality triangulation of a finite edge ring.

    A ring triangle ``(a, b, c)`` in ring order yields ``(e0, a, b, c)`` and
    ``(e1, a, c, b)``; one orientation of the ring orders every such cell
    positively. Both ring orientations are tried. Minimizing new-edge band
    violations before quality avoids discarding a feasible triangulation just
    because a higher-quality one would create an inadmissibly long diagonal.
    """
    count = len(ring)
    if count < 3:
        return None
    best_result: tuple[tuple[tuple[int, int, int, int], ...], float] | None = None
    best_key: tuple[tuple[int, ...], tuple[int, ...], float] | None = None
    for oriented_ring in (ring, ring[::-1]):
        result = _ring_triangulation(points, metrics, topology, edge, oriented_ring, mode)
        if result is None:
            continue
        introduced = sorted(
            {
                _edge_key((cell[first], cell[second]))
                for cell in result[0]
                for first, second in _TETRA_EDGE_CORNERS
                if _edge_key((cell[first], cell[second])) not in topology.edge_cells
            }
        )
        violation = _band_violations(
            _edge_set_lengths(points, metrics, topology, introduced)
        )
        key = (*violation, -result[1])
        if best_key is None or key < best_key:
            best_result, best_key = result, key
    return best_result


def _ring_triangulation(
    points: np.ndarray,
    metrics: np.ndarray,
    topology: _TetTopology,
    edge: tuple[int, int],
    ring: tuple[int, ...],
    mode: PredicateMode,
    /,
) -> tuple[tuple[tuple[int, int, int, int], ...], float] | None:
    count = len(ring)
    best = np.full((count, count), -np.inf, dtype=np.float64)
    split = np.full((count, count), -1, dtype=np.int32)
    violations: dict[tuple[int, int], tuple[tuple[int, ...], tuple[int, ...]]] = {}
    pairs = list(combinations(range(count), 2))
    lengths = _edge_set_lengths(
        points, metrics, topology, [(ring[first], ring[last]) for first, last in pairs]
    )
    diagonals = {
        pair: (
            ((), ())
            if _edge_key((ring[pair[0]], ring[pair[1]])) in topology.edge_cells
            else _band_violations(np.asarray((length,)))
        )
        for pair, length in zip(pairs, lengths, strict=True)
    }
    for index in range(count - 1):
        best[index, index + 1] = np.inf
        violations[index, index + 1] = ((), ())
    # Evaluate both cells of every ring triangle ``(first, pivot, last)`` in
    # one batch; every kernel is row-independent, so each triangle's values
    # equal its separate evaluation.
    triangles = [
        (first, pivot, last)
        for first in range(count)
        for last in range(first + 2, count)
        for pivot in range(first + 1, last)
    ]
    ring_rows = np.asarray(
        [topology.vertex_row[vertex] for vertex in ring], dtype=np.int64
    )
    first_rows, pivot_rows, last_rows = (
        ring_rows[np.asarray([triangle[axis] for triangle in triangles], dtype=np.int64)]
        for axis in range(3)
    )
    apex = np.full(first_rows.shape, topology.vertex_row[edge[0]], dtype=np.int64)
    opposite = np.full(first_rows.shape, topology.vertex_row[edge[1]], dtype=np.int64)
    created = np.stack(
        (
            np.stack((apex, first_rows, pivot_rows, last_rows), axis=1),
            np.stack((opposite, first_rows, last_rows, pivot_rows), axis=1),
        ),
        axis=1,
    ).reshape((-1, 4))
    determinants, relative = metric_relative_determinants(points[created])
    floor_cleared = (determinants > 0.0) & (relative > _DETERMINANT_FLOOR)
    cell_quality = metric_tetra_quality(points, metrics, created)
    admitted = (
        (floor_cleared & np.isfinite(cell_quality) & (cell_quality > 0.0))
        .reshape((-1, 2))
        .all(axis=1)
    )
    pair_quality = cell_quality.reshape((-1, 2)).min(axis=1)
    triangle_quality = {
        triangle: float(quality)
        for triangle, quality, valid in zip(
            triangles, pair_quality.tolist(), admitted.tolist(), strict=True
        )
        if valid
    }
    for span in range(2, count):
        for first in range(count - span):
            last = first + span
            best_score = -np.inf
            best_split = -1
            best_key: tuple[tuple[int, ...], tuple[int, ...], float] | None = None
            for pivot in range(first + 1, last):
                left_score = best[first, pivot]
                right_score = best[pivot, last]
                if left_score == -np.inf or right_score == -np.inf:
                    continue
                # Created cells must clear the determinant floor, which also
                # certifies their binary64 orientation (``_floor_oriented``).
                quality = triangle_quality.get((first, pivot, last))
                if quality is None:
                    continue
                score = min(left_score, right_score, quality)
                left = violations[first, pivot]
                right = violations[pivot, last]
                closing = diagonals[first, last]
                # A subproblem owns its closing diagonal, so every introduced
                # edge contributes once, including an open boundary ring's
                # new closing edge.
                combined = tuple(
                    tuple(sorted(left[axis] + right[axis] + closing[axis], reverse=True))
                    for axis in range(2)
                )
                key = (combined[0], combined[1], -score)
                if best_key is None or key < best_key:
                    best_score, best_split, best_key = score, pivot, key
            best[first, last] = best_score
            split[first, last] = best_split
            if best_key is not None:
                violations[first, last] = (best_key[0], best_key[1])
    if split[0, count - 1] < 0:
        return None
    cells: list[tuple[int, int, int, int]] = []
    intervals = [(0, count - 1)]
    while intervals:
        first, last = intervals.pop()
        if last - first < 2:
            continue
        pivot = int(split[first, last])
        if pivot < 0:
            return None
        a, b, c = ring[first], ring[pivot], ring[last]
        cells.extend(((edge[0], a, b, c), (edge[1], a, c, b)))
        intervals.append((pivot, last))
        intervals.append((first, pivot))
    return tuple(cells), float(best[0, count - 1])


def _fraction_stencil(
    sources: tuple[int, ...], weights: tuple[Fraction, ...], /
) -> dict[int, Fraction]:
    merged: dict[int, Fraction] = {}
    for source, weight in zip(sources, weights, strict=True):
        if weight:
            identifier = int(source)
            merged[identifier] = (
                merged[identifier] + weight if identifier in merged else weight
            )
    return {source: weight for source, weight in sorted(merged.items()) if weight}


def _binary64_ancestry(stencil: dict[int, Fraction], /) -> tuple[np.ndarray, np.ndarray]:
    ordered = sorted(stencil)
    identifiers = np.asarray(ordered, dtype=np.uint64)
    exact = [stencil[identifier] for identifier in ordered]
    converted = [float(weight) for weight in exact]
    weights = np.asarray(converted, dtype=np.float64)
    # Integer forms of ``Fraction(float(w)) == w`` and ``sum(w) == 1``.
    for rounded, weight in zip(converted, exact, strict=True):
        if rounded.as_integer_ratio() != (weight.numerator, weight.denominator):
            raise FloatingPointError(
                "Exact source ancestry is not representable in binary64."
            )
    denominator = lcm(*(weight.denominator for weight in exact))
    if (
        sum(weight.numerator * (denominator // weight.denominator) for weight in exact)
        != denominator
    ):
        raise FloatingPointError(
            "Represented source ancestry weights do not sum exactly to one."
        )
    return identifiers, weights


def _ancestry_csr(
    stencils: list[dict[int, Fraction]], /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    offsets = np.zeros((len(stencils) + 1,), dtype=np.int64)
    identifiers: list[int] = []
    weights: list[float] = []
    for row, stencil in enumerate(stencils):
        source_ids, source_weights = _binary64_ancestry(stencil)
        identifiers.extend(int(value) for value in source_ids.tolist())
        weights.extend(float(value) for value in source_weights.tolist())
        offsets[row + 1] = len(identifiers)
    return (
        offsets,
        np.asarray(identifiers, dtype=np.uint64),
        np.asarray(weights, dtype=np.float64),
    )


def _source_stencil_point(
    source_points: np.ndarray,
    source_vertex_rows: dict[int, int],
    stencil: dict[int, Fraction],
    /,
) -> np.ndarray:
    exact = [
        sum(
            (
                stencil[identifier]
                * Fraction(float(source_points[source_vertex_rows[identifier], axis]))
                for identifier in stencil
            ),
            Fraction(0),
        )
        for axis in range(3)
    ]
    point = np.asarray([float(value) for value in exact], dtype=np.float64)
    if not np.all(np.isfinite(point)):
        raise FloatingPointError("Exact source stencil realization is not finite.")
    return point


def _current_edge_stencil(
    state: _NativeState, proposal: _SplitProposal, /
) -> dict[int, Fraction]:
    parameter = Fraction(float(proposal.parameter))
    stencil = _fraction_stencil(proposal.edge, (Fraction(1) - parameter, parameter))
    _binary64_ancestry(stencil)
    vertex_ids = np.asarray(state.snapshot.vertex_ids, dtype=np.int64)
    rows = {int(identifier): row for row, identifier in enumerate(vertex_ids.tolist())}
    point = _source_stencil_point(
        np.asarray(state.snapshot.points, dtype=np.float64), rows, stencil
    )
    if not np.array_equal(point, np.asarray(proposal.point, dtype=np.float64)):
        raise FloatingPointError(
            "Current lifted split ancestry does not reproduce its exact carrier."
        )
    return stencil


def _native_ancestor_windings(
    state: _NativeState, ancestor_ids: ArrayLike, /
) -> np.ndarray:
    identifiers = np.asarray(ancestor_ids, dtype=np.int64)
    if state.target_mesh.periodic_topology is None:
        return np.zeros((identifiers.size, 3), dtype=np.int64)
    try:
        return np.asarray(
            [
                state.periodic_vertex_windings[int(identifier)]
                for identifier in identifiers
            ],
            dtype=np.int64,
        ).reshape((-1, 3))
    except KeyError as error:
        raise FloatingPointError(
            "Periodic native ancestry references a vertex outside the current quotient map."
        ) from error


def _source_metric_from_stencil(
    source_metric: np.ndarray,
    source_vertex_rows: dict[int, int],
    stencil: dict[int, Fraction],
    /,
    *,
    source_metric_log: np.ndarray | None = None,
) -> np.ndarray:
    identifiers, weights = _binary64_ancestry(stencil)
    rows = np.asarray(
        [source_vertex_rows[int(identifier)] for identifier in identifiers],
        dtype=np.int64,
    )
    # One row over the stencil's own support in ascending source identifier
    # order; a support of equal tensors returns its tensor unchanged.
    values, valid = metric_interpolations(
        np.asarray((0, rows.size), dtype=np.int64),
        rows,
        weights,
        source_metric,
        source_metric_log,
    )
    if not valid[0]:
        raise FloatingPointError(
            "Source metric interpolation is not a finite SPD tensor."
        )
    return values[0]


def _source_tetra_inverse(
    points: np.ndarray,
    cells: np.ndarray,
    global_vertex_ids: np.ndarray,
    cell_ids: np.ndarray,
    /,
    *,
    exact_points: tuple[tuple[Fraction, Fraction, Fraction], ...] | None = None,
) -> _SourceRecords:
    records: list[_SourceTetRecord] = []
    for row, vertices in enumerate(cells):
        coordinates = [
            exact_points[int(vertex)]
            if exact_points is not None
            else tuple(Fraction(float(value)) for value in points[int(vertex)])
            for vertex in vertices
        ]
        origin = coordinates[0]
        matrix = [
            [coordinates[column + 1][axis] - origin[axis] for column in range(3)]
            for axis in range(3)
        ]
        identity = [
            [Fraction(int(row == column)) for column in range(3)] for row in range(3)
        ]
        inverse = tuple(tuple(row) for row in solve_exact(matrix, identity))
        affine = tuple(
            (
                *inverse_row,
                -sum(
                    (inverse_row[axis] * origin[axis] for axis in range(3)), Fraction(0)
                ),
            )
            for inverse_row in inverse
        )
        denominator = lcm(
            *(value.denominator for affine_row in affine for value in affine_row)
        )
        integer_affine = tuple(
            tuple(
                value.numerator * (denominator // value.denominator)
                for value in affine_row
            )
            for affine_row in affine
        )
        records.append(
            (
                int(cell_ids[row]),
                tuple(int(global_vertex_ids[int(vertex)]) for vertex in vertices),
                inverse,
                origin,
                tuple(
                    float(min(corner[axis] for corner in coordinates))
                    for axis in range(3)
                ),
                tuple(
                    float(max(corner[axis] for corner in coordinates))
                    for axis in range(3)
                ),
                integer_affine,
                denominator,
            )
        )
    return _source_records(tuple(sorted(records, key=lambda row: row[0])))


def _source_records(records: tuple[_SourceTetRecord, ...], /) -> _SourceRecords:
    """Bind records already in ascending cell ID to their box arrays."""
    lower = np.asarray([record[4] for record in records], dtype=np.float64)
    upper = np.asarray([record[5] for record in records], dtype=np.float64)
    lower = lower.reshape((len(records), 3))
    upper = upper.reshape((len(records), 3))
    lower.setflags(write=False)
    upper.setflags(write=False)
    return _SourceRecords(records, lower, upper)


def _integer_point(
    point: tuple[Fraction, Fraction, Fraction], /
) -> tuple[tuple[int, int, int], int]:
    """An exact point as integer coordinates over one common denominator."""
    denominator = lcm(*(value.denominator for value in point))
    return (
        (
            point[0].numerator * (denominator // point[0].denominator),
            point[1].numerator * (denominator // point[1].denominator),
            point[2].numerator * (denominator // point[2].denominator),
        ),
        denominator,
    )


def _record_weights(
    scaled_point: tuple[int, int, int],
    point_denominator: int,
    record: _SourceTetRecord,
    /,
) -> tuple[int, tuple[int, ...], tuple[Fraction, ...]] | None:
    """Exact barycentric weights of an integer point in one source cell."""
    common = record[7] * point_denominator
    remaining = common
    tail = []
    for row in record[6]:
        weight = (
            row[0] * scaled_point[0]
            + row[1] * scaled_point[1]
            + row[2] * scaled_point[2]
            + row[3] * point_denominator
        )
        if weight < 0 or weight > remaining:
            return None
        tail.append(weight)
        remaining -= weight
    return (
        record[0],
        record[1],
        tuple(Fraction(value, common) for value in (remaining, *tail)),
    )


def _source_cell_weights(
    point: tuple[Fraction, Fraction, Fraction],
    record: _SourceTetRecord,
    /,
) -> tuple[int, tuple[int, ...], tuple[Fraction, ...]] | None:
    """Exact barycentric weights of a point in one source cell, or ``None``."""
    scaled_point, point_denominator = _integer_point(point)
    return _record_weights(scaled_point, point_denominator, record)


def _locate_source_weights(
    point: tuple[Fraction, Fraction, Fraction],
    source_records: _SourceRecords,
    /,
) -> tuple[int, tuple[int, ...], tuple[Fraction, ...]] | None:
    """First source cell (by ID) containing an exact point, with its exact
    barycentric weights in the cell's vertex order."""
    try:
        rounded = (float(point[0]), float(point[1]), float(point[2]))
    except OverflowError:
        # Source vertices are finite binary64, so an overflowed coordinate
        # lies outside every source box.
        return None
    # Correct rounding is monotone and the bounds are binary64 source
    # vertices: rounding a point within a closed box cannot leave it. The
    # float comparison therefore never drops a containing cell; the exact
    # integer test below decides among the boxes that pass.
    inside = np.flatnonzero(
        np.all(
            (source_records.lower <= rounded) & (rounded <= source_records.upper),
            axis=1,
        )
    )
    if inside.size == 0:
        return None
    scaled_point, point_denominator = _integer_point(point)
    records = source_records.records
    for row in inside.tolist():
        located = _record_weights(scaled_point, point_denominator, records[row])
        if located is not None:
            return located
    return None


def _locate_source_stencil(
    point: np.ndarray,
    source_records: _SourceRecords,
    /,
) -> tuple[int, dict[int, Fraction]] | None:
    query = tuple(Fraction(float(value)) for value in point)
    located = _locate_source_weights((query[0], query[1], query[2]), source_records)
    if located is None:
        return None
    cell_id, vertices, weights = located
    return cell_id, _fraction_stencil(vertices, weights)


type _EntityFrame = tuple[
    tuple[Fraction, ...],
    tuple[tuple[Fraction, ...], ...] | None,
]


def _entity_frame(corners: tuple[tuple[Fraction, ...], ...], /) -> _EntityFrame:
    origin = corners[0]
    axes = tuple(
        tuple(corner[axis] - origin[axis] for axis in range(3)) for corner in corners[1:]
    )
    gram = tuple(
        tuple(
            sum((a * b for a, b in zip(first, second, strict=True)), Fraction(0))
            for second in axes
        )
        for first in axes
    )
    if len(axes) == 1:
        if gram[0][0] == 0:
            return origin, None
        gradients = (tuple(value / gram[0][0] for value in axes[0]),)
    else:
        determinant = gram[0][0] * gram[1][1] - gram[0][1] * gram[1][0]
        if determinant == 0:
            return origin, None
        gradients = (
            tuple(
                (axes[0][k] * gram[1][1] - axes[1][k] * gram[0][1]) / determinant
                for k in range(3)
            ),
            tuple(
                (axes[1][k] * gram[0][0] - axes[0][k] * gram[1][0]) / determinant
                for k in range(3)
            ),
        )
    return origin, gradients


def _fresh_ids(first: int, count: int, name: str, /) -> np.ndarray:
    if count < 0 or first < 0 or first + count > np.iinfo(np.int64).max:
        raise OverflowError(f"{name} exceeds the stable int64 identifier range.")
    return np.arange(first, first + count, dtype=np.int64)


def _relation_records(
    dimension: int,
    source_keys: list[tuple[int, ...]],
    target_keys: list[tuple[int, ...]],
    kinds: list[EntityLineageKind],
    /,
) -> EntityRelations:
    width = 1 if dimension in (0, 3) else dimension + 1
    if not source_keys:
        return EntityRelations(
            dimension,
            np.zeros((0, width), dtype=np.int64),
            np.zeros((0, width), dtype=np.int64),
            np.zeros((0,), dtype=np.int32),
        )
    records = sorted(
        set(zip(source_keys, target_keys, kinds, strict=True)),
        key=lambda row: (row[0], row[1], int(row[2])),
    )
    return EntityRelations(
        dimension,
        np.asarray([row[0] for row in records], dtype=np.int64).reshape((-1, width)),
        np.asarray([row[1] for row in records], dtype=np.int64).reshape((-1, width)),
        np.asarray([int(row[2]) for row in records], dtype=np.int32),
    )


class _SourceFacets(NamedTuple):
    rows: np.ndarray
    ids: np.ndarray
    oriented: np.ndarray
    counts: np.ndarray
    sides: np.ndarray


def _constrained_source_facets(
    mesh: CellMesh,
    cells: np.ndarray,
    entity_to_cell: np.ndarray | None,
    regions: np.ndarray,
    face_ids: np.ndarray,
    facet_codes: np.ndarray,
    /,
) -> _SourceFacets:
    """Reuse source incidence, gathering and orienting only constrained rows."""
    connectivity = mesh.connectivity
    relation = mesh.topology.incidences[2].relation
    valid = np.asarray(relation.valid, dtype=np.bool_)
    facets = np.asarray(relation.source_indices)
    incident = np.asarray(relation.target_indices)
    counts = (
        np.asarray(connectivity.face_cell_counts)
        if isinstance(connectivity, TetrahedralConnectivity)
        else np.bincount(facets[valid], minlength=face_ids.size)
    )
    selected = (counts == 1) | ((facet_codes > 0) & (counts > 0))
    if regions.size and np.all(regions == regions[0]):
        lowest = highest = np.broadcast_to(regions[0], counts.shape)
    else:
        owners = incident[valid]
        if entity_to_cell is not None:
            owners = entity_to_cell[owners]
        incident_regions = regions[owners]
        incident_faces = facets[valid]
        lowest = np.full(face_ids.size, np.iinfo(np.int32).max, dtype=np.int32)
        highest = np.full(face_ids.size, -1, dtype=np.int32)
        np.minimum.at(lowest, incident_faces, incident_regions)
        np.maximum.at(highest, incident_faces, incident_regions)
        selected |= (counts > 0) & (lowest != highest)
    eligible = valid & selected[facets]
    facets, incident = facets[eligible], incident[eligible]
    if entity_to_cell is not None:
        incident = entity_to_cell[incident]
    order = np.lexsort((incident, facets))
    facet_rows, starts = np.unique(facets[order], return_index=True)
    by_id = np.argsort(face_ids[facet_rows])
    facet_rows, starts = facet_rows[by_id], starts[by_id]
    owner_cells = cells[incident[order[starts]]]
    if isinstance(connectivity, TetrahedralConnectivity):
        face_vertices = np.asarray(connectivity.faces)[facet_rows]
        on_face = np.any(owner_cells[:, :, None] == face_vertices[:, None], axis=-1)
    else:
        keys = entity_keys(mesh, 2)[facet_rows]
        owner_points = np.asarray(mesh.vertex_global_ids)[owner_cells]
        on_face = np.any(owner_points[:, :, None] == keys[:, None], axis=-1)
    if np.any(np.count_nonzero(on_face, axis=1) != 3):
        raise ValueError("A constrained tetra facet has no source identity.")
    oriented = np.take_along_axis(
        owner_cells, _TETRA_FACES[np.argmin(on_face, axis=1)], axis=1
    ).astype(np.int32, copy=False)
    face_counts = counts[facet_rows]
    signatures = np.stack(
        (face_counts, lowest[facet_rows], highest[facet_rows], facet_codes[facet_rows]),
        axis=1,
    )
    _, sides, _ = unique_rows_inverse(signatures)
    # The native complex rejects non-manifold faces. Before that rejection,
    # their coplanarity admission still distinguishes all incident regions.
    mixed = np.flatnonzero((face_counts > 2) & (signatures[:, 1] != signatures[:, 2]))
    if mixed.size:
        profiles: dict[tuple[int, int, tuple[int, ...]], int] = {}
        offset = int(sides.max()) + 1
        ordered_incident = incident[order]
        for row in mixed:
            start, count = starts[row], face_counts[row]
            profile = (
                int(count),
                int(signatures[row, 3]),
                tuple(
                    np.unique(regions[ordered_incident[start : start + count]]).tolist()
                ),
            )
            sides[row] = profiles.setdefault(profile, offset + len(profiles))
    return _SourceFacets(facet_rows, face_ids[facet_rows], oriented, face_counts, sides)


def _packed_row_edges(first: np.ndarray, second: np.ndarray, /) -> np.ndarray:
    """Lexicographic keys of undirected edges over nonnegative int32 rows."""
    return (np.minimum(first, second).astype(np.int64) << 32) | np.maximum(first, second)


def _paired_source_face_edges(faces: np.ndarray, segments: np.ndarray, /) -> np.ndarray:
    """Linear indices for oppositely oriented face edges used exactly twice."""
    first, second = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    keys = _packed_row_edges(first, second)
    order = np.argsort(keys, kind="stable")
    distinct = np.r_[True, keys[order[1:]] != keys[order[:-1]], True]
    starts = np.flatnonzero(distinct)
    twins = starts[:-1][np.diff(starts) == 2]
    a, b = order[twins], order[twins + 1]
    selected = first[a] == second[b]
    if segments.size:
        selected &= ~np.isin(keys[a], _packed_row_edges(*segments.T))
    return np.stack((a[selected], b[selected]), axis=1)


def _coplanar_face_groups(
    points: np.ndarray,
    facets: _SourceFacets,
    paired_edges: np.ndarray,
    /,
) -> np.ndarray:
    """Connected components across unconstrained, coplanar sides of like facets."""
    first, second = paired_edges.T // 3
    same = facets.sides[first] == facets.sides[second]
    first, second = first[same], second[same]
    faces = facets.oriented
    apex = faces[second, (paired_edges[same, 1] + 2) % 3]
    tests = np.column_stack((faces[first], apex))
    signs = _tetra_orientation(points, tests, PredicateMode.EXACT)
    if np.any(signs == 2):
        raise ValueError("Exact source facet coplanarity is unresolved.")
    coplanar = signs == 0
    count = faces.shape[0]
    graph = coo_matrix(
        (
            np.ones(np.count_nonzero(coplanar), dtype=np.int8),
            (first[coplanar], second[coplanar]),
        ),
        shape=(count, count),
    )
    _, labels = connected_components(graph, directed=False)
    return labels


def _declared_face_planes(points: np.ndarray, faces: np.ndarray, /) -> np.ndarray:
    """``(F, 3, 3)`` exact planes (origin, two axes) of source triangles.

    A triangle ``abc`` declares ``(a, b - a, c - a)`` when both axes are exact
    binary64 differences; otherwise its row is NaN (undeclared). The plane is
    then exactly the triangle's plane and a point ``a + s (b - a) + t (c - a)``
    has source weights ``(1 - s - t, s, t)``.
    """
    planes = points[faces]
    origin = planes[:, :1]
    ends = planes[:, 1:]
    axes = ends - origin
    # Undo the larger-magnitude term. Either the original subtraction is
    # exact by Sterbenz's lemma, or this reverse subtraction is exact and
    # recovers the smaller term iff the candidate axis lost no bits.
    exact = np.where(
        np.abs(ends) >= np.abs(origin), axes - ends == -origin, axes + origin == ends
    )
    planes[:, 1:] = axes
    planes[~np.all(exact, axis=(1, 2))] = np.nan
    return planes


def _cartesian_source_seams(
    mesh: CellMesh,
    facets: _SourceFacets,
    paired_edges: np.ndarray,
    face_groups: np.ndarray,
    declared_planes: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Source edge rows and tangent axes of Cartesian ridges."""
    constant_axes = np.all(declared_planes[:, 1:] == 0.0, axis=1)
    group_axes = np.where(
        np.count_nonzero(constant_axes, axis=1) == 1,
        np.argmax(constant_axes, axis=1),
        -1,
    )
    first, second = paired_edges.T // 3
    a, b = group_axes[face_groups[first]], group_axes[face_groups[second]]
    select = (
        (facets.counts[first] == 1)
        & (facets.counts[second] == 1)
        & (a >= 0)
        & (b >= 0)
        & (a != b)
    )
    axes = 3 - a[select] - b[select]
    first = first[select]
    corner = paired_edges[select, 0] % 3
    near = facets.oriented[first, corner]
    far = facets.oriented[first, (corner + 1) % 3]
    connectivity = mesh.connectivity
    if isinstance(connectivity, TetrahedralConnectivity):
        candidates = np.asarray(connectivity.face_edges)[facets.rows[first]]
        candidates_edges = np.asarray(connectivity.edges)[candidates]
        known = _packed_row_edges(candidates_edges[..., 0], candidates_edges[..., 1])
        matches = known == _packed_row_edges(near, far)[:, None]
        if not np.all(np.any(matches, axis=1)):
            raise ValueError("A Cartesian source seam has no source edge identity.")
        return candidates[np.arange(axes.size), np.argmax(matches, axis=1)], axes
    ids = np.asarray(mesh.vertex_global_ids)
    queries = np.sort(np.stack((ids[near], ids[far]), axis=1), axis=1)
    edges = row_positions(entity_keys(mesh, 1), queries)
    if np.any(edges < 0):
        raise ValueError("A Cartesian source seam has no source edge identity.")
    return edges, axes


def _ridge_endpoint_witnesses(
    points: np.ndarray,
    faces: np.ndarray,
    groups: np.ndarray,
    live_segments: np.ndarray,
    seams: np.ndarray,
    seam_axes: np.ndarray,
    seam_ids: np.ndarray,
    fixed: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Source vertices strictly between two collinear Cartesian ridge edges."""
    endpoints = seams.ravel()
    order = np.argsort(endpoints, kind="stable")
    vertices, starts, counts = np.unique(
        endpoints[order], return_index=True, return_counts=True
    )
    candidate = (counts == 2) & ~fixed[vertices]
    if live_segments.size:
        candidate &= ~np.isin(vertices, live_segments)
    vertices, starts = vertices[candidate], starts[candidate]
    first, second = order[starts], order[starts + 1]
    axis = seam_axes[first // 2]
    point = points[vertices]
    location = points[vertices, axis]
    a = points[endpoints[first ^ 1], axis]
    b = points[endpoints[second ^ 1], axis]
    group_pairs = sorted_unique_rows(
        np.stack((faces.ravel(), np.repeat(groups, 3)), axis=1)
    )
    group_counts = np.bincount(group_pairs[:, 0], minlength=points.shape[0])
    keep = (
        (group_counts[vertices] == 2)
        & (axis == seam_axes[second // 2])
        & (np.minimum(a, b) < location)
        & (location < np.maximum(a, b))
        # Expansion realization canonicalizes zero; preserve the carrier's bits.
        & ~np.any((point == 0.0) & np.signbit(point), axis=1)
    )
    endpoint = np.where(seam_ids[first // 2] < seam_ids[second // 2], first, second)[keep]
    return vertices[keep], seam_ids[endpoint // 2], endpoint % 2


def _cell_volume(points: np.ndarray, cells: np.ndarray, /) -> np.ndarray:
    determinants, _ = metric_relative_determinants(points[cells])
    return np.abs(determinants) / 6.0


def _region_volumes(
    points: np.ndarray, cells: np.ndarray, regions: np.ndarray, /
) -> dict[int, float]:
    measures = _cell_volume(points, cells)
    if regions.shape != measures.shape:
        raise ValueError("Every tetrahedron must have one region.")
    if not regions.size:
        return {}
    # Accumulate in original cell order within each region. A pairwise sum
    # would change the historical volume and the evidence ID.
    with np.errstate(over="ignore", invalid="ignore"):
        if np.all(regions == regions[0]):
            np.add.accumulate(measures, out=measures)
            return {int(regions[0]): float(measures[-1])}
        labels, inverse = np.unique(regions, return_inverse=True)
        totals = np.zeros(labels.size, dtype=np.float64)
        np.add.at(totals, inverse, measures)
    return dict(zip(labels.tolist(), totals.tolist(), strict=True))


def _relative_region_error(
    before: Mapping[int, float], after: Mapping[int, float], /
) -> float:
    if before.keys() != after.keys():
        return float("inf")
    return max(
        (
            abs(after[region] - value) / max(abs(value), np.finfo(np.float64).tiny)
            for region, value in before.items()
        ),
        default=0.0,
    )


def _native_periodic_state(
    mesh: CellMesh, cell_regions: np.ndarray | None, /
) -> TetMeshPeriodicState | None:
    if mesh.periodic_topology is None:
        return None
    return tet_mesh_periodic_state(mesh, cell_regions)


def _refresh_native_periodic_windings(state: _NativeState, /) -> None:
    mesh = state.target_mesh
    if mesh.periodic_topology is None:
        state.periodic_vertex_windings = {}
        return
    periodic_state = state.periodic_state
    if (
        periodic_state is None
        or periodic_state.identity_map.source_mesh_id != mesh.mesh_id
    ):
        raise ValueError("Periodic native windings require a bound periodic target.")
    native_by_target = {
        int(target): int(native) for native, target in state.vertex_target_ids.items()
    }
    windings: dict[int, np.ndarray] = {}
    for orbit in periodic_state.orbits:
        for member in orbit.members:
            native_id = native_by_target.get(int(member.vertex_id))
            if native_id is None:
                raise ValueError("Periodic native winding names an absent native vertex.")
            windings[native_id] = np.asarray(member.winding, dtype=np.int64).copy()
    state.periodic_vertex_windings = windings


def _validate_periodic_metric_values(
    mesh: CellMesh,
    metric_by_vertex_id: dict[int, np.ndarray],
    periodic_state: TetMeshPeriodicState | None = None,
    /,
) -> None:
    """``periodic_state``: the mesh's native quotient state when already built."""
    if mesh.periodic_topology is None:
        return
    if periodic_state is None:
        periodic_state = _native_periodic_state(mesh, None)
    if periodic_state is None:
        raise ValueError("Periodic metric validation requires a native quotient state.")
    linear: list[np.ndarray] = []
    metrics: list[np.ndarray] = []
    references: list[np.ndarray] = []
    missing: str | None = None
    for orbit in periodic_state.orbits:
        representative = metric_by_vertex_id.get(int(orbit.representative_vertex_id))
        if representative is None:
            missing = "Periodic metric evidence is missing an orbit representative."
            break
        for member in orbit.members:
            metric = metric_by_vertex_id.get(int(member.vertex_id))
            if metric is None:
                missing = "Periodic metric evidence is missing a lifted vertex."
                break
            linear.append(
                np.asarray(member.representative_to_member, dtype=np.float64)[:, :3]
            )
            metrics.append(metric)
            references.append(representative)
        if missing is not None:
            break
    # A metric M at the image of the isometry x -> A x + t agrees with the
    # representative's metric R when M = A R A^T: lengths of mapped segments
    # are equal, and the transpose of an isometry is its inverse. The defect
    # is measured at the member, M - A R A^T, the quantity the allowance is
    # stated for: its norm does not change with the frame of the
    # representative. Every member before a missing one is judged first.
    isometries = np.asarray(linear, dtype=np.float64).reshape((-1, 3, 3))
    errors, scales = metric_congruence_defects(
        np.ascontiguousarray(np.swapaxes(isometries, 1, 2)),
        np.asarray(references, dtype=np.float64).reshape((-1, 3, 3)),
        np.asarray(metrics, dtype=np.float64).reshape((-1, 3, 3)),
    )
    tolerance = (256.0 * np.finfo(np.float64).eps) * np.maximum(
        scales, np.finfo(np.float64).tiny
    )
    if not np.all(errors <= tolerance):
        raise ValueError(
            "SPD metric values must transform equivariantly across periodic vertex orbits."
        )
    if missing is not None:
        raise ValueError(missing)


def _implicit_metric_source(source: CellMeshingResult, /) -> _ImplicitMetricSource | None:
    """Lower the actual accepted implicit authority when its source tube applies."""
    from ...geometry._source_boundary_records import SourceBoundaryChartWitness
    from ..providers._native_implicit import _implicit_field_programs
    from ..providers._native_sources import NativeImplicitSource

    report = source.certification
    if report is None or source.mesh.periodic_topology is not None:
        return None
    inputs = report.inputs
    authority = inputs.feature_source
    witness = inputs.fidelity_witness
    if (
        not isinstance(authority, NativeImplicitSource)
        or authority.discovery is None
        or authority.authoring_profile is None
        or not isinstance(witness, SourceBoundaryChartWitness)
        or not witness.implicit_cell_keys.size
        or inputs.source is None
        or inputs.fidelity_tolerance is None
        or (inputs.source.source_id, inputs.source.source_revision)
        != (authority.source_id, authority.source_revision)
    ):
        return None
    report.require_current(source.mesh, source.geometry)
    report.require_passed()
    profile = authority.authoring_profile
    profile.require_bound(authority.geometry, source.coordinate_contract)
    tolerance = float(inputs.fidelity_tolerance)
    for query, scoped_witness, scoped_tolerance in inputs.scoped_fidelity:
        if query is inputs.source and scoped_witness is witness:
            tolerance = min(tolerance, float(scoped_tolerance))
    if tolerance <= 0.0 or tolerance >= profile.tube_radius:
        return None
    value, gradient = _implicit_field_programs(authority.geometry)
    return _ImplicitMetricSource(
        value,
        gradient,
        tolerance,
        authority.source_id,
        authority.source_revision,
        authority.binding_id,
        source.coordinate_contract.reference_frame,
    )


def _canonical_lagrange_layout(
    mesh: CellMesh, geometry: CellGeometrySpec, points: np.ndarray, /
) -> bool:
    """Recognize the exact binary64 nodal map without expanding its cells."""
    from ...discretization.fem import lagrange_element

    if (
        mesh.periodic_topology is not None
        or geometry.source_map is not None
        or geometry.source_mesh_id is not None
        or geometry.exact_coordinate_bank is not None
        or geometry.restriction_source is not None
        or geometry.block_names != tuple(block.name for block in mesh.blocks)
        or not np.array_equal(np.asarray(geometry.coordinates), points)
    ):
        return False
    linear = lagrange_element("tetrahedron", 1)
    covered = np.zeros(points.shape[0], dtype=np.bool_)
    for block, element, route in zip(
        mesh.blocks, geometry.elements, geometry.geometry_dofs, strict=True
    ):
        if block.cell_kind != "tetrahedron" or element is not linear:
            return False
        vertices = np.asarray(block.vertices)
        if not np.array_equal(np.asarray(route), vertices):
            return False
        covered[vertices] = True
    if not np.all(covered):
        raise ValueError("Exact source geometry does not cover every metric vertex.")
    return True


def _admit_metric_bank(values: np.ndarray, vertex_count: int, /) -> np.ndarray:
    metric = _tensor_array(values, vertex_count)
    if metric.shape[1:] != (3, 3):
        raise ValueError(
            "Tetra adaptation requires a true 3x3 SPD metric at every vertex."
        )
    symmetric, positive_definite = metric_tensor_properties(metric)
    if not np.all(symmetric) or not np.all(positive_definite):
        raise ValueError(
            "Tetra adaptation requires finite symmetric positive-definite metrics."
        )
    if np.any(np.abs(metric) > _METRIC_ENTRY_BOUND):
        raise ValueError(
            "Tetra adaptation requires metric entries of magnitude at most 2**778: "
            "larger ones cannot be measured over the exact coordinate domain."
        )
    return metric


def _plain_tetra_source_is_current(source: CellMeshingResult, /) -> bool:
    mesh = source.mesh
    audit = source.audit
    if (
        source.certification is not None
        or not audit.passed
        or audit.recorded
        or audit.unresolved
        or audit.manifold_scope is not None
        or not audit.validity.all_certified
        or audit.mesh_id != mesh.mesh_id
        or audit.geometry_id != cell_geometry_id(source.geometry)
        or not source.coordinate_contract.reference_frame
    ):
        return False
    checks = dict(audit.check_counts)
    for name in (
        "coincident_vertices",
        "collapsed_cells",
        "duplicate_cells",
        "nonmanifold_facets",
        "nonmanifold_edges",
        "nonmanifold_vertices",
        "inconsistent_orientation",
        "self_intersection",
        "invalid_geometry",
    ):
        if name not in audit.evaluated_checks or checks.get(name) != 0:
            return False
    audit.validity.require_bound(source.geometry, mesh=mesh)
    return True


def _noop_metric_length_extrema(
    points: np.ndarray, metric: np.ndarray, edges: np.ndarray, workers: int, /
) -> tuple[float, float]:
    """Measure the original ordered edges without retaining the length bank."""
    count = edges.shape[0]
    block = 65_536
    points = np.ascontiguousarray(points)
    metric = np.ascontiguousarray(metric)

    def extrema(rows: np.ndarray, /) -> tuple[float, float]:
        values = metric_lengths(points, metric, rows)
        return float(np.min(values)), float(np.max(values))

    if count <= block:
        return extrema(edges)
    first = extrema(edges[:block])
    if not _LOWER <= first[0] <= first[1] <= _UPPER:
        # A single witness rules out strict-band identity; the caller does
        # not publish extrema on a rejected no-op.
        return first
    bounds = np.empty(((count + block - 1) // block, 2), dtype=np.float64)

    def measure(begin: int, end: int, chunk: int, /) -> None:
        bounds[chunk + 1] = extrema(edges[begin + block : end + block])

    bounds[0] = first
    status = parallel_for(count - block, measure, chunk_size=block, parallelism=workers)
    _raise_for_call(status, "tetrahedral metric length extrema")
    return float(np.min(bounds[:, 0])), float(np.max(bounds[:, 1]))


def strict_plain_tetra_metric_noop(
    source: CellMeshingResult, metric_values: np.ndarray, /
) -> TetraMetricEvidence | None:
    """Measure strict-band completion of an unprotected, single-region P1 mesh."""
    mesh = source.mesh
    connectivity = mesh.connectivity
    if not isinstance(connectivity, TetrahedralConnectivity) or len(mesh.blocks) != 1:
        return None
    points = np.asarray(mesh.coordinates, dtype=np.float64)
    cells = np.asarray(mesh.blocks[0].vertices)
    if (
        not points.size
        or not cells.size
        or max(points.shape[0], cells.shape[0]) >= np.iinfo(np.int32).max // 4
        or not _canonical_lagrange_layout(mesh, source.geometry, points)
        or not _plain_tetra_source_is_current(source)
    ):
        return None
    workers = exact_kernel_parallelism()
    if not tetrahedra_positive_orientation(points, cells, parallelism=workers):
        return None
    metric = _admit_metric_bank(metric_values, points.shape[0])
    edges = np.asarray(connectivity.edges)
    vertex_ids = np.asarray(mesh.vertex_global_ids)
    if not np.all(vertex_ids[:-1] < vertex_ids[1:]) or not np.all(
        edges[:, 0] < edges[:, 1]
    ):
        reverse = vertex_ids[edges[:, 0]] > vertex_ids[edges[:, 1]]
        if np.any(reverse):
            edges = edges.copy()
            edges[reverse] = edges[reverse, ::-1]
    minimum_length, maximum_length = _noop_metric_length_extrema(
        points, metric, edges, workers
    )
    if not _LOWER <= minimum_length <= maximum_length <= _UPPER:
        return None
    minimum_quality = metric_tetra_quality_min(points, metric, cells, parallelism=workers)
    if not minimum_quality > 0.0:
        return None
    # Admission measured every edge; there is no protected or unmet subset.
    return TetraMetricEvidence(
        status=TetraMetricStatus.COMPLETE,
        passes=1,
        splits=0,
        collapses=0,
        flips23=0,
        flips32=0,
        ring_reconnections=0,
        relocations=0,
        rejected_topology=0,
        rejected_protected=0,
        rejected_uncertain=0,
        rejected_invalid=0,
        retriangulations=0,
        measured_edges=edges.shape[0],
        out_of_range_edges=0,
        minimum_metric_length=minimum_length,
        maximum_metric_length=maximum_length,
        minimum_metric_quality=minimum_quality,
        maximum_region_volume_error=0.0,
        unmet_edges=(),
    )


def _source_segment_rows(mesh: CellMesh, rows: np.ndarray, /) -> np.ndarray:
    """Gather source edges with endpoints in increasing global-ID order."""
    connectivity = mesh.connectivity
    vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    if isinstance(connectivity, TetrahedralConnectivity):
        segments = np.asarray(connectivity.edges, dtype=np.int32)[rows]
        reverse = vertex_ids[segments[:, 0]] > vertex_ids[segments[:, 1]]
        segments[reverse] = segments[reverse, ::-1]
        return segments
    keys = entity_keys(mesh, 1)[rows]
    return (
        row_positions(vertex_ids[:, None], keys.reshape(-1, 1))
        .reshape(-1, 2)
        .astype(np.int32)
    )


def _prepare_exact_source(
    mesh: CellMesh, geometry: CellGeometrySpec, points: np.ndarray, /
) -> tuple[_ExactSourceVertices, bool]:
    if _canonical_lagrange_layout(mesh, geometry, points):
        return _ExactSourceVertices(points, None), False
    from .._adaptation import _metric_exact_source_vertices, _piecewise_linear_geometry

    if not _piecewise_linear_geometry(mesh, geometry):
        raise ValueError(
            "Native tetra metric adaptation requires an exact P1 source map."
        )
    from ...discretization.fem import lagrange_element

    if (
        mesh.periodic_topology is None
        and geometry.source_map is None
        and geometry.exact_coordinate_bank is None
        and geometry.restriction_source is None
        and all(
            element is lagrange_element(element.cell_kind, 1)
            for element in geometry.elements
        )
    ):
        # Linear-map equality proves the vertex values, including a
        # noncanonical coefficient layout with no exact authored override.
        covered = np.zeros(points.shape[0], dtype=np.bool_)
        for block in mesh.blocks:
            covered[np.asarray(block.vertices)] = True
        if not np.all(covered):
            raise ValueError("Exact source geometry does not cover every metric vertex.")
        return _ExactSourceVertices(points, None), False
    exact_rows = _metric_exact_source_vertices(mesh, geometry)
    rows = tuple((row[0], row[1], row[2]) for row in exact_rows)
    if not np.array_equal(
        np.asarray([[float(value) for value in row] for row in rows]), points
    ):
        raise ValueError(
            "Tetra source vertices are not canonical exact-source roundings."
        )
    has_authored_rounding = any(
        value != float(value) for point in rows for value in point
    )
    return _ExactSourceVertices(points, rows), has_authored_rounding


class _PreparedSourceBoundary(NamedTuple):
    source: TetMeshSourceComplex
    facet_ids: np.ndarray
    face_sources: np.ndarray
    live_segments: np.ndarray
    live_segment_ids: np.ndarray
    protected_edge_keys: np.ndarray
    implicit_groups: frozenset[int]


def _prepare_source_boundary(
    mesh: CellMesh,
    points: np.ndarray,
    vertex_ids: np.ndarray,
    facets: _SourceFacets,
    edge_ids: np.ndarray,
    edge_codes: np.ndarray,
    protected: np.ndarray,
    fixed: np.ndarray,
    /,
    *,
    has_implicit_source: bool,
    periodic: bool,
    derive_cartesian_seams: bool,
) -> _PreparedSourceBoundary:
    live_rows = np.flatnonzero((edge_codes > 0) | protected)
    live_rows = live_rows[np.argsort(edge_ids[live_rows])]
    live_segment_ids = edge_ids[live_rows]
    live_segments = _source_segment_rows(mesh, live_rows)
    protected_edge_keys = sorted_rows(vertex_ids[live_segments[protected[live_rows]]])
    faces = facets.oriented
    paired_edges = _paired_source_face_edges(faces, live_segments)
    row_groups = _coplanar_face_groups(points, facets, paired_edges)
    implicit_rows = np.empty(0, dtype=np.int64)
    if has_implicit_source:
        if periodic:
            raise ValueError(
                "Implicit tetra source admission does not support periodic state."
            )
        implicit_rows = np.flatnonzero(facets.counts == 1)
        if not implicit_rows.size:
            raise ValueError("Implicit tetra source requires actual exterior facets.")
        row_groups[implicit_rows] = (
            int(np.max(row_groups, initial=-1)) + 1 + facets.sides[implicit_rows]
        )
    _, representatives, inverse = np.unique(
        row_groups, return_index=True, return_inverse=True
    )
    # Native group order is the first member's global facet ID.
    order = np.argsort(representatives)
    representatives = representatives[order]
    face_ids = facets.ids[representatives]
    rank = np.empty(order.shape, dtype=np.int32)
    rank[order] = np.arange(order.size, dtype=np.int32)
    face_groups = rank[inverse]
    implicit_groups = frozenset(face_groups[implicit_rows].tolist())

    witness_strata = np.zeros(vertex_ids.size, dtype=np.int8)
    witness_entities = np.full(vertex_ids.size, -1, dtype=np.int32)
    witness_parameters = np.zeros((vertex_ids.size, 2), dtype=np.float64)
    segments, segment_ids = live_segments, live_segment_ids
    if periodic:
        face_planes = np.full((faces.shape[0], 3, 3), np.nan, dtype=np.float64)
    else:
        planes = _declared_face_planes(points, faces[representatives])
        face_planes = planes[face_groups]
        face_planes[implicit_rows] = np.nan
        if not has_implicit_source and derive_cartesian_seams:
            ridge_rows, axes = _cartesian_source_seams(
                mesh, facets, paired_edges, face_groups, planes
            )
            if ridge_rows.size:
                ridges = _source_segment_rows(mesh, ridge_rows)
                ridge_ids = edge_ids[ridge_rows]
                rows, ids, endpoints = _ridge_endpoint_witnesses(
                    points,
                    faces,
                    face_groups,
                    live_segments,
                    ridges,
                    axes,
                    ridge_ids,
                    fixed,
                )
                segment_ids = np.concatenate((live_segment_ids, ridge_ids))
                order = np.argsort(segment_ids)
                segment_ids = segment_ids[order]
                segments = np.concatenate((live_segments, ridges))[order]
                witness_strata[rows] = 1  # SourceStratum::kSegment
                witness_entities[rows] = np.searchsorted(segment_ids, ids)
                witness_parameters[rows, 0] = endpoints
    source = TetMeshSourceComplex(
        points=points,
        faces=faces,
        face_group_rows=face_groups,
        face_tolerances=np.zeros(faces.shape[0], dtype=np.float64),
        segments=segments,
        segment_group_rows=np.arange(segment_ids.size, dtype=np.int32),
        segment_tolerances=np.zeros(segment_ids.size, dtype=np.float64),
        witness_strata=witness_strata,
        witness_entities=witness_entities,
        witness_parameters=witness_parameters,
        face_ids=face_ids,
        segment_ids=segment_ids,
        face_planes=face_planes,
        face_plane_tolerances=np.zeros(faces.shape[0], dtype=np.float64),
    )
    return _PreparedSourceBoundary(
        source,
        facets.ids,
        face_ids[face_groups],
        live_segments,
        live_segment_ids,
        protected_edge_keys,
        implicit_groups,
    )


def _admit_native_tetrahedron_cell_rows(
    mesh: CellMesh,
    points: np.ndarray,
    metric: np.ndarray,
    vertex_ids: np.ndarray,
    cell_classes: ArrayLike,
    /,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    TetMeshPeriodicState | None,
]:
    """Bind canonical oriented tetrahedra and region labels before per-orbit metric reproof."""
    from .._local_metric import _integer_array

    block_cells = []
    block_cell_ids = []
    block_numbers = []
    for block_index, block in enumerate(mesh.blocks):
        cells = np.asarray(block.vertices, dtype=np.int64)
        identifiers = np.asarray(block.global_ids, dtype=np.int64)
        if cells.ndim != 2 or cells.shape[1] != 4:
            raise ValueError("Every native tetrahedron block must have arity four.")
        block_cells.append(cells)
        block_cell_ids.append(identifiers)
        block_numbers.append(np.full((identifiers.size,), block_index, dtype=np.int32))
    unsorted_cells = (
        block_cells[0] if len(block_cells) == 1 else np.concatenate(block_cells)
    )
    unsorted_ids = (
        block_cell_ids[0] if len(block_cell_ids) == 1 else np.concatenate(block_cell_ids)
    )
    unsorted_blocks = (
        block_numbers[0] if len(block_numbers) == 1 else np.concatenate(block_numbers)
    )
    source_cells, source_cell_ids, source_cell_blocks = (
        unsorted_cells,
        unsorted_ids,
        unsorted_blocks,
    )
    if np.any(unsorted_ids[1:] < unsorted_ids[:-1]):
        order = np.argsort(unsorted_ids, kind="stable")
        source_cells, source_cell_ids, source_cell_blocks = (
            unsorted_cells[order],
            unsorted_ids[order],
            unsorted_blocks[order],
        )
    native_cells = source_cells.astype(np.int32)
    if source_cells.size and not tetrahedra_positive_orientation(
        points, native_cells, parallelism=exact_kernel_parallelism()
    ):
        orientation = _tetra_orientation(points, source_cells, PredicateMode.EXACT)
        if np.any(orientation == 2):
            raise ValueError("Exact source tetrahedron orientation is unresolved.")
        negative = orientation < 0
        if np.any(negative):
            if mesh.periodic_topology is not None:
                raise ValueError(
                    "Periodic native tetra source cells must preserve lifted corner order."
                )
            native_cells[negative, 1], native_cells[negative, 2] = (
                native_cells[negative, 2],
                native_cells[negative, 1],
            )
            source_cells = native_cells.astype(np.int64)
        if np.any(orientation == 0):
            raise ValueError("Source tetrahedra must have nonzero exact orientation.")

    cell_entity_ids = np.asarray(mesh.entity_set(3).entity_ids, dtype=np.int64)
    cell_values = _integer_array(cell_classes, cell_entity_ids.size, "cell_classes")
    if np.any(cell_values < 0) or np.any(cell_values > np.iinfo(np.int32).max):
        raise ValueError("Tetra region identities must fit nonnegative int32 labels.")
    regions = cell_values.astype(np.int32, copy=False)
    entity_to_cell = None
    if not np.array_equal(cell_entity_ids, source_cell_ids):
        entity_to_cell = np.searchsorted(source_cell_ids, cell_entity_ids)
        regions = np.empty(source_cell_ids.size, dtype=np.int32)
        regions[entity_to_cell] = cell_values
    periodic_state = None
    if mesh.periodic_topology is not None:
        periodic_state = _native_periodic_state(
            mesh, regions[np.searchsorted(source_cell_ids, unsorted_ids)]
        )
    if periodic_state is not None:
        _validate_periodic_metric_values(
            mesh,
            {
                int(identifier): metric[row]
                for row, identifier in enumerate(vertex_ids.tolist())
            },
            periodic_state,
        )
    return (
        source_cells,
        native_cells,
        source_cell_ids,
        source_cell_blocks,
        regions,
        entity_to_cell,
        periodic_state,
    )


def _prepare_native_state(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    coordinate_contract: SpatialCoordinateContract,
    metric_values: np.ndarray,
    /,
    *,
    cell_classes: ArrayLike,
    facet_classes: ArrayLike,
    edge_classes: ArrayLike,
    protected_edges: ArrayLike,
    fixed_vertices: ArrayLike,
    implicit_source: _ImplicitMetricSource | None = None,
    derive_cartesian_seams: bool = False,
) -> _NativeState:
    """Prepare a source-bound P1 tetrahedral complex and persistent native owner."""
    if not isinstance(mesh, CellMesh):
        raise TypeError("mesh must be CellMesh.")
    if (
        mesh.topological_dimension != 3
        or mesh.ambient_dimension != 3
        or not mesh.blocks
        or any(
            block.cell_kind not in ("tetrahedron", "simplex:3") for block in mesh.blocks
        )
    ):
        raise ValueError("Native tetra metric adaptation requires 3D tetrahedron blocks.")
    from .._local_metric import _boolean_array, _integer_array

    points = np.asarray(mesh.coordinates, dtype=np.float64)
    exact_source, has_authored_rounding = _prepare_exact_source(mesh, geometry, points)
    vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    if vertex_ids.shape != (points.shape[0],):
        raise ValueError("Source vertex identities do not align with coordinates.")
    metric = _admit_metric_bank(metric_values, points.shape[0])

    (
        source_cells,
        native_cells,
        source_cell_ids,
        source_cell_blocks,
        regions,
        entity_to_cell,
        periodic_state,
    ) = _admit_native_tetrahedron_cell_rows(
        mesh, points, metric, vertex_ids, cell_classes
    )

    edge_ids = np.asarray(mesh.entity_set(1).entity_ids, dtype=np.int64)
    face_ids = np.asarray(mesh.entity_set(2).entity_ids, dtype=np.int64)
    edge_codes = _integer_array(edge_classes, edge_ids.size, "edge_classes")
    facet_codes = _integer_array(facet_classes, face_ids.size, "facet_classes")
    if (
        np.any(edge_codes < 0)
        or np.any(edge_codes > np.iinfo(np.int32).max)
        or np.any(facet_codes < 0)
        or np.any(facet_codes > np.iinfo(np.int32).max)
    ):
        raise ValueError("Tetra feature classes must fit nonnegative int32 labels.")
    protected = _boolean_array(protected_edges, edge_ids.size, "protected_edges")
    fixed = _boolean_array(fixed_vertices, vertex_ids.size, "fixed_vertices")
    facets = _constrained_source_facets(
        mesh, source_cells, entity_to_cell, regions, face_ids, facet_codes
    )
    boundary = _prepare_source_boundary(
        mesh,
        points,
        vertex_ids,
        facets,
        edge_ids,
        edge_codes,
        protected,
        fixed,
        has_implicit_source=implicit_source is not None,
        periodic=periodic_state is not None,
        derive_cartesian_seams=derive_cartesian_seams and not has_authored_rounding,
    )
    source_complex = boundary.source

    source_map = geometry.source_map
    frame_id = coordinate_contract.reference_frame
    if not isinstance(frame_id, str) or not frame_id:
        raise ValueError(
            "Tetra adaptation requires the literal coordinate reference frame."
        )
    if implicit_source is not None:
        source_identity = (
            implicit_source.source_id,
            implicit_source.source_revision,
            implicit_source.binding_id,
            frame_id,
        )
    elif source_map is None:
        source_identity = (
            mesh.mesh_id,
            mesh.numeric_version,
            "",
            frame_id,
        )
    else:
        source_identity = (
            source_map.source_id,
            source_map.source_revision,
            source_map.source_map_id,
            frame_id,
        )
    if any(not isinstance(value, str) for value in source_identity):
        raise TypeError("Tetra source identity fields must be exact strings.")
    native_implicit = (
        None
        if implicit_source is None
        else TetMeshImplicitSource(
            implicit_source.value,
            implicit_source.gradient,
            np.asarray(sorted(boundary.implicit_groups), dtype=np.int32),
            implicit_source.tolerance,
            0,
            implicit_source.source_id,
            implicit_source.source_revision,
            implicit_source.binding_id,
            implicit_source.frame_id,
        )
    )

    native = TetMesh3D(
        points,
        native_cells,
        regions,
        source_complex.faces,
        boundary.face_sources,
        boundary.live_segments,
        boundary.live_segment_ids,
        boundary_policy=PlcBoundaryPolicy.CONFORMING,
        protection_radii=np.zeros((vertex_ids.size,), dtype=np.float64),
        protected_vertices=np.asarray(fixed, dtype=np.int8),
        vertex_ids=vertex_ids,
        cell_ids=source_cell_ids,
        facet_ids=boundary.facet_ids,
        segment_ids=boundary.live_segment_ids,
        source=source_complex,
        implicit_source=native_implicit,
        source_id=source_identity[0],
        source_revision=source_identity[1],
        source_map_id=source_identity[2],
        frame_id=source_identity[3],
        periodic_state=periodic_state,
    )
    families = tuple((block.name, block.cell_kind) for block in mesh.blocks)
    periodic_vertex_windings = (
        {
            int(member.vertex_id): np.asarray(member.winding, dtype=np.int64).copy()
            for orbit in periodic_state.orbits
            for member in orbit.members
        }
        if periodic_state is not None
        else {}
    )
    return _NativeState(
        native=native,
        exact_source=exact_source,
        source_mesh=mesh,
        source_points=points,
        source_has_authored_rounding=has_authored_rounding,
        implicit_groups=boundary.implicit_groups,
        target_mesh=mesh,
        periodic_vertex_windings=periodic_vertex_windings,
        periodic_state=periodic_state,
        source_metric=metric,
        source_metric_log=_metric_logarithms(metric),
        source_cell_ids=source_cell_ids,
        source_vertex_ids=vertex_ids,
        source_cell_vertices=source_cells,
        source_cell_regions=regions,
        source_region_volumes=_SourceRegionVolumes(points, source_cells, regions),
        source_cell_blocks=source_cell_blocks,
        source_identity=source_identity,
        initial_fixed_ids=vertex_ids[fixed],
        source_face_ids=source_complex.face_ids,
        source_segment_ids=source_complex.segment_ids,
        protected_edge_keys=boundary.protected_edge_keys,
        source_edge_codes=edge_codes,
        source_faces=source_complex.faces,
        source_face_groups=source_complex.face_group_rows,
        source_face_declared=~np.isnan(source_complex.face_planes[:, 0, 0]),
        source_segments=source_complex.segments,
        next_native_vertex=int(np.max(vertex_ids)) + 1,
        next_native_cell=int(np.max(source_cell_ids, initial=-1)) + 1,
        next_native_facet=int(np.max(boundary.facet_ids, initial=-1)) + 1,
        next_native_segment=int(np.max(boundary.live_segment_ids, initial=-1)) + 1,
        next_target_vertex=int(np.max(vertex_ids)) + 1,
        next_target_cell=int(np.max(source_cell_ids, initial=-1)) + 1,
        block_families=families,
        history_vertex=[],
        history_cells=[],
        changed_source_cell_ids=set(),
        unrepresentable_edges=set(),
    )


class _SplitProposal(NamedTuple):
    edge: tuple[int, int]
    parameter: float
    point: np.ndarray
    metric: np.ndarray
    stencil: dict[int, Fraction]
    native_vertex_id: int
    target_vertex_id: int


def _stencil_image(
    state: _NativeState, stencil: dict[int, Fraction], /
) -> tuple[Fraction, Fraction, Fraction]:
    """Exact P1 source image ``sum_i w_i X_i`` of a source-vertex stencil."""
    coordinates = state.source_exact_points
    rows = state.source_vertex_rows
    image = [Fraction(0), Fraction(0), Fraction(0)]
    for identifier, weight in stencil.items():
        point = coordinates[rows[identifier]]
        for axis in range(3):
            image[axis] += weight * point[axis]
    return image[0], image[1], image[2]


class _BoundaryRecords(NamedTuple):
    """Current constrained facets and segments keyed by native vertex IDs."""

    # key -> (facet ID, group row, ordered vertices, orientation, protected)
    facets: dict[tuple[int, int, int], tuple[int, int, tuple[int, int, int], int, bool]]
    # key -> (segment ID, group row, ordered vertices, protected)
    segments: dict[tuple[int, int], tuple[int, int, tuple[int, int], bool]]
    vertex_facets: dict[int, tuple[tuple[int, int, int], ...]]
    vertex_segments: dict[int, tuple[tuple[int, int], ...]]


def _boundary_records(state: _NativeState, /) -> _BoundaryRecords:
    tables = _snapshot_tables(state)
    if tables.boundary_records is None:
        tables.boundary_records = _snapshot_boundary_records(
            state.snapshot,
            state.source_face_group_rows,
            state.source_segment_group_rows,
        )
    return tables.boundary_records


def _snapshot_boundary_records(
    snapshot: TetMeshArrays,
    face_group_rows: Mapping[int, int],
    segment_group_rows: Mapping[int, int],
    /,
) -> _BoundaryRecords:
    vertex_ids = np.asarray(snapshot.vertex_ids, dtype=np.int64)
    facets: dict[
        tuple[int, int, int], tuple[int, int, tuple[int, int, int], int, bool]
    ] = {}
    vertex_facets: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for row, identifier, source_id, orientation, protected in zip(
        vertex_ids[np.asarray(snapshot.faces, dtype=np.int64)].reshape((-1, 3)).tolist(),
        np.asarray(snapshot.facet_ids, dtype=np.int64).tolist(),
        np.asarray(snapshot.face_sources, dtype=np.int64).tolist(),
        np.asarray(snapshot.facet_orientations, dtype=np.int8).tolist(),
        np.asarray(snapshot.protected_facets, dtype=np.bool_).tolist(),
        strict=True,
    ):
        group = face_group_rows.get(int(source_id))
        if group is None:
            raise ValueError("A constrained native facet lost its source group.")
        ordered = (int(row[0]), int(row[1]), int(row[2]))
        key = _face_key(ordered)
        facets[key] = (int(identifier), group, ordered, int(orientation), bool(protected))
        for vertex in ordered:
            vertex_facets[vertex].append(key)
    segments: dict[tuple[int, int], tuple[int, int, tuple[int, int], bool]] = {}
    vertex_segments: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for row, identifier, source_id, protected in zip(
        vertex_ids[np.asarray(snapshot.segments, dtype=np.int64)]
        .reshape((-1, 2))
        .tolist(),
        np.asarray(snapshot.segment_ids, dtype=np.int64).tolist(),
        np.asarray(snapshot.segment_sources, dtype=np.int64).tolist(),
        np.asarray(snapshot.protected_segments, dtype=np.bool_).tolist(),
        strict=True,
    ):
        group = segment_group_rows.get(int(source_id))
        if group is None:
            raise ValueError("A constrained native segment lost its source group.")
        ordered_segment = (int(row[0]), int(row[1]))
        key = _edge_key(ordered_segment)
        segments[key] = (int(identifier), group, ordered_segment, bool(protected))
        for vertex in ordered_segment:
            vertex_segments[vertex].append(key)
    return _BoundaryRecords(
        facets,
        segments,
        {vertex: tuple(keys) for vertex, keys in vertex_facets.items()},
        {vertex: tuple(keys) for vertex, keys in vertex_segments.items()},
    )


def _implicit_only_vertex(
    state: _NativeState, records: _BoundaryRecords, vertex: int, /
) -> bool:
    """Whether only interval-admitted implicit facets carry this unprotected vertex."""
    facets = records.vertex_facets.get(vertex, ())
    return (
        bool(facets)
        and not records.vertex_segments.get(vertex)
        and all(
            records.facets[key][1] in state.implicit_groups and not records.facets[key][4]
            for key in facets
        )
    )


def _carrier_entity(
    state: _NativeState, records: _BoundaryRecords, vertex: int, /
) -> frozenset[int] | None:
    """Source vertices spanning the smallest source entity under a boundary vertex.

    ``None`` marks an interior vertex. A boundary vertex lies on the planar
    source facet (its triangles' vertices), on the curve shared by two facets
    or on a source segment (their common vertices) carrying every incident
    constrained facet and segment; with fewer than two it is pinned.
    """
    entity: frozenset[int] | None = None
    for key in records.vertex_facets.get(vertex, ()):
        carried = state.source_face_vertices[records.facets[key][1]]
        entity = carried if entity is None else entity & carried
    for key in records.vertex_segments.get(vertex, ()):
        carried = state.source_segment_vertices[records.segments[key][1]]
        entity = carried if entity is None else entity & carried
    return entity


def _carrier_simplices(
    state: _NativeState, records: _BoundaryRecords, vertex: int, /
) -> tuple[tuple[int, ...], ...] | None:
    """Source simplices a boundary vertex may move in (``None``: interior).

    A vertex on one source segment moves along it; on one planar facet, within
    its source triangles; on the curve shared by two facets, along the source
    edges common to both; otherwise (a corner) nowhere (empty).
    """
    facets = {records.facets[key][1] for key in records.vertex_facets.get(vertex, ())}
    segments = {
        records.segments[key][1] for key in records.vertex_segments.get(vertex, ())
    }
    if not facets and not segments:
        return None
    if segments:
        if len(segments) != 1:
            return ()
        return (tuple(sorted(state.source_segment_vertices[next(iter(segments))])),)
    triangles = [state.source_group_triangles[group] for group in sorted(facets)]
    if len(triangles) == 1:
        return triangles[0]
    if len(triangles) != 2:
        return ()

    def edges(group: tuple[tuple[int, int, int], ...]) -> set[tuple[int, int]]:
        return {
            _edge_key((triangle[corner], triangle[(corner + 1) % 3]))
            for triangle in group
            for corner in range(3)
        }

    return tuple(sorted(edges(triangles[0]) & edges(triangles[1])))


class _SourceBank(NamedTuple):
    """The native exact source of one adaptation.

    Its points are in ascending source vertex ID, so the support of a native
    carrier (ascending rows) is a stencil in ascending ID; its cells are in
    ascending cell ID, the order in which a point is located.
    """

    source: MetricSource
    identifiers: tuple[int, ...]
    """Source vertex ID of each bank row."""
    rows: dict[int, int]
    """Bank row of each source vertex ID."""
    cells: dict[int, int]
    """Bank cell row of each source cell ID."""


def _source_bank(state: _NativeState, /) -> _SourceBank:
    bank = state.source_bank
    if bank is None:
        identifiers = tuple(sorted(state.source_vertex_rows))
        rows = {identifier: row for row, identifier in enumerate(identifiers)}
        order = [state.source_vertex_rows[identifier] for identifier in identifiers]
        bank = _SourceBank(
            MetricSource(
                state.source_points[order],
                [state.source_exact_points[row] for row in order],
                np.asarray(
                    [
                        [rows[int(vertex)] for vertex in record[1]]
                        for record in state.source_records.records
                    ],
                    dtype=np.int64,
                ).reshape((-1, 4)),
                state.source_metric[order],
                state.source_metric_log[order],
            ),
            identifiers,
            rows,
            {
                int(record[0]): row
                for row, record in enumerate(state.source_records.records)
            },
        )
        state.source_bank = bank
    return bank


def _edge_set_lengths(
    points: np.ndarray,
    metrics: np.ndarray,
    topology: _TetTopology,
    edges: list[tuple[int, int]],
    /,
) -> np.ndarray:
    rows = np.asarray(
        [[topology.vertex_row[a], topology.vertex_row[b]] for a, b in edges],
        dtype=np.int64,
    ).reshape((-1, 2))
    return metric_lengths(points, metrics, rows)


def _facet_group_map(
    state: _NativeState, snapshot: TetMeshArrays, /
) -> dict[tuple[int, int, int], int]:
    tables = _snapshot_tables(state)
    shared = snapshot is tables.snapshot
    if shared and tables.facet_groups is not None:
        return tables.facet_groups
    vertex_ids = np.asarray(snapshot.vertex_ids, dtype=np.int64)
    rows = vertex_ids[np.asarray(snapshot.faces, dtype=np.int64)]
    sources = np.asarray(snapshot.face_sources, dtype=np.int64)
    result: dict[tuple[int, int, int], int] = {}
    for vertices, source_id in zip(rows.tolist(), sources.tolist(), strict=True):
        group = state.source_face_group_rows.get(int(source_id))
        if group is None:
            raise ValueError("A constrained native facet lost its source group.")
        result[_face_key(vertices)] = group
    if shared:
        tables.facet_groups = result
    return result


def _boundary_edit_fields(
    state: _NativeState,
    removed_facet_ids: list[int],
    new_facets: list[tuple[tuple[int, int, int], int, int]],
    removed_segment_ids: list[int],
    new_segments: list[tuple[tuple[int, int], int]],
    /,
) -> tuple[dict[str, Any], dict[tuple[int, int, int], int], int, int]:
    """Native edit fields retiring constrained facets/segments for replacements.

    Replacement facets keep the vertex order, group row and orientation of the
    facet they continue; fresh native IDs follow the current allocators.
    """
    fields: dict[str, Any] = {}
    next_facet = state.next_native_facet + len(new_facets)
    next_segment = state.next_native_segment + len(new_segments)
    if removed_facet_ids:
        fields["removed_facet_ids"] = np.asarray(
            sorted(removed_facet_ids), dtype=np.uint64
        )
    if new_facets:
        fields |= {
            "replacement_facet_ids": _fresh_ids(
                state.next_native_facet, len(new_facets), "native facet IDs"
            ).astype(np.uint64),
            "replacement_facet_vertices": np.asarray(
                [vertices for vertices, _, _ in new_facets], dtype=np.uint64
            ).reshape((-1, 3)),
            "replacement_facet_sources": np.asarray(
                [group for _, group, _ in new_facets], dtype=np.int32
            ),
            "replacement_facet_orientations": np.asarray(
                [orientation for _, _, orientation in new_facets], dtype=np.int8
            ),
            "replacement_protected_facets": np.zeros((len(new_facets),), dtype=np.int8),
        }
    if removed_segment_ids:
        fields["removed_segment_ids"] = np.asarray(
            sorted(removed_segment_ids), dtype=np.uint64
        )
    if new_segments:
        fields |= {
            "replacement_segment_ids": _fresh_ids(
                state.next_native_segment, len(new_segments), "native segment IDs"
            ).astype(np.uint64),
            "replacement_segment_vertices": np.asarray(
                [vertices for vertices, _ in new_segments], dtype=np.uint64
            ).reshape((-1, 2)),
            "replacement_segment_sources": np.asarray(
                [group for _, group in new_segments], dtype=np.int32
            ),
            "replacement_protected_segments": np.zeros(
                (len(new_segments),), dtype=np.int8
            ),
        }
    groups = {_face_key(vertices): group for vertices, group, _ in new_facets}
    return fields, groups, next_facet, next_segment


# The 53 resolutions of a carrier and the coarsest one repeated by a
# coarse-and-fine search.
_ALL_CARRIERS = 54


def _bank_simplices(
    state: _NativeState,
    bank: _SourceBank,
    simplices: tuple[tuple[int, ...], ...] | None,
    /,
) -> tuple[tuple[tuple[int, ...], bool], ...] | None:
    """Carrier simplices as bank rows, each with whether it is a declared face."""
    if simplices is None:
        return None
    return tuple(
        (
            tuple(bank.rows[vertex] for vertex in simplex),
            len(simplex) != 2 and frozenset(simplex) in state.declared_source_faces,
        )
        for simplex in simplices
    )


def _intermediate_relations(
    source: CellMesh,
    dimension: int,
    target_keys: list[tuple[int, ...]],
    stencils: Mapping[int, Iterable[int]],
    /,
) -> EntityRelations:
    source_rows = entity_keys(source, dimension)
    source_keys = [
        tuple(int(value) for value in row if int(value) >= 0)
        for row in source_rows.tolist()
    ]
    source_set = set(source_keys)
    width = dimension + 1
    rows_by_vertex: dict[int, set[int]] | None = None
    relations: set[tuple[tuple[int, ...], tuple[int, ...], EntityLineageKind]] = set()
    for target_key in target_keys:
        if target_key in source_set:
            relations.add((target_key, target_key, EntityLineageKind.PRESERVED))
        support: set[int] = set()
        for vertex in target_key:
            support.update(stencils[int(vertex)])
        if not support or len(support) > width:
            continue
        # Full simplex support fits a source row of this width only by
        # equality. Smaller supports still need every incident source row.
        if source_rows.shape[1] <= width and len(support) == width:
            key = tuple(sorted(support))
            if key != target_key and key in source_set:
                relations.add((key, target_key, EntityLineageKind.REFINED_FROM))
            continue
        if rows_by_vertex is None:
            rows_by_vertex = defaultdict(set)
            for row, key in enumerate(source_keys):
                for vertex in key:
                    rows_by_vertex[vertex].add(row)
        candidates: set[int] | None = None
        for vertex in support:
            rows = rows_by_vertex.get(vertex, set())
            candidates = set(rows) if candidates is None else candidates & rows
            if not candidates:
                break
        for row in candidates or ():
            source_key = source_keys[row]
            if source_key != target_key and support <= set(source_key):
                relations.add((source_key, target_key, EntityLineageKind.REFINED_FROM))
    ordered = sorted(relations, key=lambda row: (row[0], row[1], int(row[2])))
    return _relation_records(
        dimension,
        [row[0] for row in ordered],
        [row[1] for row in ordered],
        [row[2] for row in ordered],
    )
