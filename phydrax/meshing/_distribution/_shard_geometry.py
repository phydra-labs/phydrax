#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Mesh partition policy, shard geometry views, distributions, and transitions."""

from __future__ import annotations

import operator
from enum import StrEnum
from math import prod
from typing import Any, final, NamedTuple, TYPE_CHECKING, TypedDict

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import (
    array_tree_fingerprint,
    canonical_fingerprint,
)
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...discretization import CellPartition, PointCloudPlan, PreparedTensorGrid
from ...discretization._cell_complex import PolyhedralConnectivity
from ...discretization._cell_geometry import (
    CellGeometryCoordinateMap,
    PerCellRestrictedCellGeometryElement,
)
from ...discretization._cell_geometry_validity import cell_geometry_id
from ...discretization._cell_mesh import CellMesh
from ...discretization._partition import (
    CellAdjacency,
    CellPartitionHalo,
    inherit_cell_owners,
    mesh_cell_adjacency,
    padded_part_table,
)
from ...discretization._periodic_cell import PeriodicCell
from ...discretization._periodic_exact import identification_orders
from ...discretization._periodic_topology import _entity_vertex_rows
from ...discretization.fem import (
    FiniteElementDiscretization,
    FiniteElementDistributedPhasePlan,
    FiniteElementPartitionWorksetPlan,
)
from ...discretization.finite_volume import (
    FiniteVolumeDecompositionPlan,
    FiniteVolumeDiscretization,
)
from ...discretization.iga import IsogeometricPlan
from ...discretization.spatial import hilbert_encode_integer, morton_encode_integer
from ...graph._partition import GraphPartitionPlan, partition_graph, WeightedCSRGraph
from ...sparse import EdgeRelation, gather_routes, route_reduce, RouteReduction
from ...typing import checked
from .._assembly import MeshPart
from .._lineage import MeshLineage
from .._metis import metis_identity, metis_partition, MetisPartitionError
from .._periodic import (
    _periodic_cell_layout,
    _periodic_collapse_owners,
    _periodic_expand_owners,
    _periodic_lifted_adjacency,
    _periodic_quotient_adjacency,
    _periodic_quotient_cell_centroids,
    _periodic_quotient_weights,
    _PeriodicCellLayout,
    periodic_orbit_closure,
)
from .._result import CellMeshingResult
from ._owner_directory import ShardedOwnerDirectoryWitness


if TYPE_CHECKING:
    from ...lifecycle import (
        Composition,
        CompositionEntry,
        CompositionRebindReceipt,
        CompositionTransport,
    )


_MAXIMUM_CURVE_DEPTH = 21


class _LocalCellGeometryBlock(TypedDict):
    name: str
    cell_kind: str
    cell_rows: np.ndarray
    cell_ids: np.ndarray
    vertices: np.ndarray
    vertex_valid: np.ndarray
    coordinate_routes: np.ndarray
    element: object


class _LocalCellGeometry(TypedDict):
    part_id: str
    distribution_id: str
    cell_rows: np.ndarray
    cell_ids: np.ndarray
    owned: np.ndarray
    vertex_rows: np.ndarray
    vertex_ids: np.ndarray
    vertex_coordinates: np.ndarray
    coordinate_rows: np.ndarray
    coordinates: np.ndarray
    geometry_layout_id: str
    blocks: tuple[_LocalCellGeometryBlock, ...]


class OwnerLocalCoordinateMap(NamedTuple):
    """Exact coordinate rows of one owner-local shard under a group-wide map ID.

    The map identity is the collective multiset identity of every owner's
    exact rows; each rank stores only the rows resident in its local view.
    """

    source_id: str
    source_revision: str
    source_map_id: str
    coordinate_rows: tuple[int, ...]
    exact_coordinates: tuple[tuple[Any, ...], ...]

    def source_coordinates(
        self, rows: ArrayLike | None = None, /
    ) -> tuple[tuple[Any, ...], ...]:
        if len(self.coordinate_rows) != len(self.exact_coordinates) or len(
            set(self.coordinate_rows)
        ) != len(self.coordinate_rows):
            raise ValueError("Owner-local coordinate-map rows are malformed.")
        if rows is None:
            return self.exact_coordinates
        identifiers = np.asarray(rows)
        if identifiers.ndim != 1 or identifiers.dtype.kind not in "iu":
            raise ValueError("Owner-local coordinate-map lookups need integer rows.")
        row_values = dict(zip(self.coordinate_rows, self.exact_coordinates, strict=True))
        try:
            return tuple(row_values[int(row)] for row in identifiers)
        except KeyError as error:
            raise ValueError(
                "Owner-local coordinate map omits a requested source row."
            ) from error


class OwnerLocalCellShardRows(NamedTuple):
    """One rank's authored owned simplex rows of an ordinary distributed mesh.

    ``cell_vertex_ids`` names global vertex IDs per owned cell; ``vertex_ids``
    and ``vertex_coordinates`` cover exactly the vertices of the owned cells.
    ``entity_keys[k]``/``entity_ids[k]`` give the global IDs of every
    intermediate entity of degree ``k`` in the owned-cell closure, keyed by its
    sorted global vertex IDs. No row describes another owner's cells.
    """

    cell_ids: np.ndarray
    cell_vertex_ids: np.ndarray
    vertex_ids: np.ndarray
    vertex_coordinates: np.ndarray
    entity_keys: tuple[np.ndarray, ...]
    entity_ids: tuple[np.ndarray, ...]


_OWNER_LOCAL_SHARD_SIMPLICES = {"triangle": 2, "tetrahedron": 3}


def _shard_entity_keys(
    cell_vertex_ids: np.ndarray, degree: int, /
) -> tuple[tuple[int, ...], ...]:
    """Sorted global-vertex keys of each cell's degree entities, combination order."""
    from itertools import combinations

    arity = cell_vertex_ids.shape[1]
    return tuple(
        tuple(sorted(int(value) for value in cell_vertex_ids[row, list(combo)]))
        for row in range(cell_vertex_ids.shape[0])
        for combo in combinations(range(arity), degree + 1)
    )


def _shard_simplex_measure(points: np.ndarray, /) -> float:
    edges = points[1:] - points[0]
    return float(abs(np.linalg.det(edges)) / float(prod(range(1, edges.shape[0] + 1))))


def _periodic_mesh(part: MeshPart, /) -> CellMesh | None:
    carrier = part.carrier
    return carrier.mesh if isinstance(carrier, CellMeshingResult) else None


class MeshPartitionKind(StrEnum):
    """Ownership route: curve, native graph, explicit METIS comparison, or provider."""

    MORTON = "morton"
    HILBERT = "hilbert"
    GRAPH = "graph"
    METIS = "metis"
    PROVIDER = "provider"


@final
class MeshPartitionPolicy(StrictModule, NonTrainableState):
    """How cell ownership is produced, balanced, and ghosted.

    ``maximum_imbalance`` is the requested maximum part-weight / mean-part-weight
    target for graph routes and the target whose measured feasibility is reported
    for every route. Curve routes also retain ``curve_depth``; only the explicit
    METIS comparison uses ``graph_seed``. Equal curve codes are ordered by stable
    global cell ID.

    """

    kind: MeshPartitionKind = eqx.field(static=True)
    part_count: int = eqx.field(static=True)
    halo_width: int = eqx.field(static=True)
    maximum_imbalance: float = eqx.field(static=True)
    curve_depth: int = eqx.field(static=True)
    graph_seed: int = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        kind: MeshPartitionKind,
        part_count: int,
        /,
        *,
        halo_width: int = 1,
        maximum_imbalance: float = 1.05,
        curve_depth: int = 16,
        graph_seed: int = 0,
    ) -> None:
        if not isinstance(kind, MeshPartitionKind):
            raise TypeError("kind must be MeshPartitionKind.")
        counts = (part_count, halo_width, curve_depth, graph_seed)
        if any(isinstance(value, bool) for value in counts):
            raise TypeError("Partition policy counts must be integers.")
        parts, width, depth, seed = (operator.index(value) for value in counts)
        tolerance = float(maximum_imbalance)
        if parts <= 0 or width < 0 or seed < 0:
            raise ValueError(
                "Partition count must be positive; halo width and seed non-negative."
            )
        if not 1 <= depth <= _MAXIMUM_CURVE_DEPTH:
            raise ValueError(
                f"Curve depth must lie in [1, {_MAXIMUM_CURVE_DEPTH}] bits per axis."
            )
        if not np.isfinite(tolerance) or tolerance < 1.0:
            raise ValueError("Maximum imbalance must be finite and at least one.")
        if (
            kind not in (MeshPartitionKind.MORTON, MeshPartitionKind.HILBERT)
            and depth != 16
        ):
            raise ValueError("curve_depth applies only to Morton and Hilbert routes.")
        if kind is not MeshPartitionKind.METIS and seed != 0:
            raise ValueError(
                "graph_seed applies only to the explicit METIS comparison route."
            )
        self.kind = kind
        self.part_count = parts
        self.halo_width = width
        self.maximum_imbalance = tolerance
        self.curve_depth = depth
        self.graph_seed = seed
        self.policy_id = canonical_fingerprint(
            {
                "kind": "mesh-partition-policy",
                "route": kind.value,
                "part_count": parts,
                "halo_width": width,
                "maximum_imbalance": tolerance,
                "curve_depth": depth
                if kind in (MeshPartitionKind.MORTON, MeshPartitionKind.HILBERT)
                else None,
                "graph_seed": seed if kind is MeshPartitionKind.METIS else None,
            }
        )


@final
class MeshPartitionEvidence(StrictModule, NonTrainableState):
    """Measured balance and communication cost of one ownership.

    ``imbalance`` is max part weight over mean part weight, ``edge_cut`` the
    number of face-adjacent cell pairs with different owners, and
    ``halo_replicas`` the total number of ghost copies over all parts.
    """

    part_weights: Array
    imbalance: Array
    edge_cut: Array
    halo_replicas: Array
    feasible: bool = eqx.field(static=True)
    feasibility_status: str = eqx.field(static=True)
    kind: MeshPartitionKind = eqx.field(static=True)
    provenance: str = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)

    def __init__(
        self,
        owner: np.ndarray,
        weights: np.ndarray,
        adjacency: CellAdjacency,
        halo_replicas: int,
        part_count: int,
        kind: MeshPartitionKind,
        provenance: str,
        feasible: bool,
        /,
    ) -> None:
        part_weights = np.bincount(owner, weights=weights, minlength=part_count)
        imbalance = np.max(part_weights) / np.mean(part_weights)
        pairs = adjacency.undirected_pairs()
        edge_cut = np.count_nonzero(owner[pairs[:, 0]] != owner[pairs[:, 1]])
        self.part_weights = jnp.asarray(part_weights, dtype=jnp.float64)
        self.imbalance = jnp.asarray(imbalance, dtype=jnp.float64)
        self.edge_cut = jnp.asarray(edge_cut, dtype=jnp.int64)
        self.halo_replicas = jnp.asarray(halo_replicas, dtype=jnp.int64)
        self.feasible = bool(feasible)
        self.feasibility_status = "feasible" if feasible else "balance_not_reached"
        self.kind = kind
        self.provenance = provenance
        self.evidence_id = canonical_fingerprint(
            {
                "kind": "mesh-partition-evidence",
                "route": kind.value,
                "provenance": provenance,
                "part_weights": array_tree_fingerprint(part_weights),
                "edge_cut": edge_cut,
                "halo_replicas": halo_replicas,
                "feasible": bool(feasible),
            }
        )


def _native_cell_ids(part: MeshPart) -> np.ndarray:
    from ...discretization._view_support import OwnerLocalCellGeometry

    carrier = part.carrier
    if isinstance(carrier, CellMeshingResult):
        return np.concatenate(
            tuple(np.asarray(block.global_ids) for block in carrier.mesh.blocks)
        ).astype(np.int64)
    if isinstance(carrier, PreparedTensorGrid):
        return np.arange(prod(carrier.cells().shape), dtype=np.int64)
    if isinstance(carrier, PointCloudPlan):
        return np.arange(carrier.points.shape[0], dtype=np.int64)
    if isinstance(carrier, IsogeometricPlan):
        return np.arange(prod(carrier.topology.axis_sizes), dtype=np.int64)
    if isinstance(carrier, OwnerLocalCellGeometry):
        raise TypeError(
            "Owner-local cell views require their collective sharded distribution."
        )
    raise TypeError("Unsupported mesh carrier for global MeshDistribution.")


def _periodic_layout(
    part: MeshPart, /
) -> tuple[CellMesh | None, _PeriodicCellLayout | None]:
    mesh = _periodic_mesh(part)
    return mesh, None if mesh is None else _periodic_cell_layout(mesh)


def _require_periodic_mesh(mesh: CellMesh | None, /) -> CellMesh:
    if mesh is None:
        raise RuntimeError("Periodic quotient layout lost its source mesh.")
    return mesh


def _rows_of(native: np.ndarray, identifiers: ArrayLike, /) -> np.ndarray:
    """Native rows of ``identifiers``; -1 where an ID is not a native cell."""
    values = np.asarray(identifiers, dtype=np.int64).reshape(-1)
    sorter = np.argsort(native, kind="stable")
    located = np.minimum(np.searchsorted(native, values, sorter=sorter), native.size - 1)
    rows = sorter[located]
    return np.where(native[rows] == values, rows, -1)


def _tensor_owners(shape: tuple[int, ...], splits: tuple[int, ...]) -> np.ndarray:
    if len(splits) != len(shape) or any(
        split <= 0 or size % split for size, split in zip(shape, splits, strict=True)
    ):
        raise ValueError(
            "Cartesian split factors must divide the native cell shape exactly."
        )
    local = tuple(size // split for size, split in zip(shape, splits, strict=True))
    owners = np.empty(shape, dtype=np.int32)
    for rank, route in enumerate(np.ndindex(splits)):
        slices = tuple(
            slice(index * size, (index + 1) * size)
            for index, size in zip(route, local, strict=True)
        )
        owners[slices] = rank
    return owners.reshape(-1)


def _structured_adjacency(
    shape: tuple[int, ...], periodic: tuple[bool, ...], /
) -> CellAdjacency:
    cells = np.arange(prod(shape), dtype=np.int64).reshape(shape)
    pairs = []
    for axis, (size, wrap) in enumerate(zip(shape, periodic, strict=True)):
        if wrap and size > 1:
            following = np.roll(cells, -1, axis=axis)
            pairs.append(np.stack((cells.reshape(-1), following.reshape(-1)), axis=1))
        else:
            lower = np.take(cells, np.arange(size - 1), axis=axis).reshape(-1)
            upper = np.take(cells, np.arange(1, size), axis=axis).reshape(-1)
            pairs.append(np.stack((lower, upper), axis=1))
    return CellAdjacency(np.concatenate(pairs), cells.size)


def _carrier_adjacency(part: MeshPart, /) -> CellAdjacency:
    carrier = part.carrier
    match carrier:
        case CellMeshingResult():
            layout = _periodic_cell_layout(carrier.mesh)
            return (
                mesh_cell_adjacency(carrier.mesh)
                if layout is None
                else _periodic_lifted_adjacency(carrier.mesh, layout)
            )
        case PreparedTensorGrid():
            return _structured_adjacency(
                carrier.cells().shape,
                tuple(axis.periodic for axis in carrier.structured_axes),
            )
        case IsogeometricPlan():
            shape = carrier.topology.span_shape
            return _structured_adjacency(shape, (False,) * len(shape))
        case PointCloudPlan():
            # Point stencils are provider-defined; residency must be explicit.
            return CellAdjacency(
                np.zeros((0, 2), dtype=np.int64), carrier.points.shape[0]
            )
        case _:
            raise TypeError("Unsupported mesh carrier.")


def _cell_weights(value: ArrayLike | None, count: int, /) -> np.ndarray:
    if value is None:
        return np.ones((count,), dtype=np.float64)
    weights = np.asarray(value, dtype=np.float64)
    if (
        weights.shape != (count,)
        or not np.all(np.isfinite(weights))
        or np.any(weights <= 0.0)
    ):
        raise ValueError("Cell weights must be finite, positive, one per cell.")
    return weights


def _supplied_halos(
    halos: tuple[ArrayLike, ...],
    native: np.ndarray,
    owner: np.ndarray,
    reach: CellPartitionHalo,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate explicit residency against the required reach; (parts, rows)."""
    values = tuple(np.asarray(value) for value in halos)
    if len(values) != reach.part_count:
        raise ValueError("Exactly one halo residency vector is required per partition.")
    if any(
        value.ndim != 1 or (value.size and not np.issubdtype(value.dtype, np.integer))
        for value in values
    ):
        raise ValueError("Halo residency requires unique native global IDs.")
    sizes = np.asarray([value.size for value in values], dtype=np.int64)
    parts = np.repeat(np.arange(reach.part_count, dtype=np.int64), sizes)
    identifiers = np.concatenate(
        tuple(value.astype(np.int64) for value in values) + (np.zeros((0,), np.int64),)
    )
    rows = _rows_of(native, identifiers)
    keys = parts * native.size + rows
    if np.any(rows < 0) or np.unique(keys).size != keys.size:
        raise ValueError("Halo residency requires unique native global IDs.")
    if np.any(owner[rows] == parts):
        raise ValueError("Halo residency cannot include locally owned entities.")
    halo_offsets = np.asarray(reach.halo_offsets)
    required = np.repeat(
        np.arange(reach.part_count, dtype=np.int64), np.diff(halo_offsets)
    ) * native.size + np.asarray(reach.halo_cells, dtype=np.int64)
    if not np.all(np.isin(required, keys)):
        raise ValueError("Halo residency omits the required native adjacency reach.")
    order = np.lexsort((identifiers, parts))
    return parts[order], rows[order]


def _split_rows(
    parts: np.ndarray, rows: np.ndarray, part_count: int, /
) -> tuple[np.ndarray, ...]:
    offsets = np.cumsum(np.bincount(parts, minlength=part_count))[:-1]
    return tuple(np.split(rows.astype(np.int32), offsets))


def _padded_rows(rows: tuple[Array, ...], /) -> np.ndarray:
    offsets = np.concatenate(([0], np.cumsum([value.size for value in rows])))
    return padded_part_table(
        offsets,
        np.concatenate(
            tuple(np.asarray(value) for value in rows) + (np.zeros((0,), np.int32),)
        ),
    )


@final
class MeshDistribution(StrictModule, NonTrainableState):
    """Revision-bound native ownership and halo residency, independent of a solver.

    Ownership is normalized into the carrier's native cell/span/point ordering.
    Owned and halo rows of every part are sorted by global ID; halo IDs are
    unique and never locally owned. The default halo is the ``halo_width``-layer
    face-adjacency reach of each part. Compact carriers remain intact.
    """

    part: MeshPart
    partition: CellPartition
    cell_global_ids: Array
    cell_weights: Array
    owned_rows: tuple[Array, ...]
    halo_rows: tuple[Array, ...]
    halo_global_ids: tuple[Array, ...]
    dependencies: Array
    evidence: MeshPartitionEvidence
    split_factors: tuple[int, ...] | None = eqx.field(static=True)
    halo_width: int = eqx.field(static=True)
    distribution_id: str = eqx.field(static=True)

    def __init__(
        self,
        part: MeshPart,
        partition: CellPartition,
        /,
        *,
        cell_global_ids: ArrayLike | None = None,
        halo_global_ids: tuple[ArrayLike, ...] | None = None,
        split_factors: tuple[int, ...] | None = None,
        halo_width: int = 1,
        cell_weights: ArrayLike | None = None,
        partition_kind: MeshPartitionKind = MeshPartitionKind.PROVIDER,
        partition_provenance: str = "supplied-ownership",
        partition_feasible: bool = True,
    ) -> None:
        if not isinstance(part, MeshPart) or not isinstance(partition, CellPartition):
            raise TypeError("Mesh distribution requires MeshPart and CellPartition.")
        if not isinstance(partition_kind, MeshPartitionKind):
            raise TypeError("partition_kind must be MeshPartitionKind.")
        width = operator.index(halo_width)
        if isinstance(halo_width, bool) or width < 0:
            raise ValueError("Halo width must be a non-negative integer.")
        native = _native_cell_ids(part)
        ids = native if cell_global_ids is None else np.asarray(cell_global_ids)
        if ids.shape != native.shape or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError(
                "Distribution cell IDs must cover the exact native global IDs once."
            )
        position = _rows_of(ids.astype(np.int64), native)
        if np.any(position < 0) or np.unique(ids).size != ids.size:
            raise ValueError(
                "Distribution cell IDs must cover the exact native global IDs once."
            )
        if partition.cell_owner.shape != native.shape:
            raise ValueError("Ownership must cover the exact native cell count.")
        normalized = CellPartition(
            np.asarray(partition.cell_owner)[position], partition.part_count
        )
        owner = np.asarray(normalized.cell_owner)
        periodic_mesh, periodic_layout = _periodic_layout(part)
        weights = _cell_weights(cell_weights, native.size)[position]
        evidence_owner = owner
        evidence_weights = weights
        evidence_adjacency = None
        if periodic_layout is not None:
            periodic_mesh = _require_periodic_mesh(periodic_mesh)
            evidence_owner = _periodic_collapse_owners(owner, periodic_layout)
            evidence_weights, weights = _periodic_quotient_weights(
                weights, periodic_layout
            )
            evidence_adjacency = _periodic_quotient_adjacency(periodic_mesh)
        splits = (
            None
            if split_factors is None
            else tuple(operator.index(value) for value in split_factors)
        )
        if splits is not None:
            if not isinstance(part.carrier, PreparedTensorGrid):
                raise TypeError(
                    "Cartesian split factors require a compact tensor carrier."
                )
            expected = _tensor_owners(part.carrier.cells().shape, splits)
            if prod(splits) != partition.part_count or not np.array_equal(
                owner, expected
            ):
                raise ValueError(
                    "Cartesian split factors do not reproduce the supplied ownership."
                )
        if (
            isinstance(part.carrier, PointCloudPlan)
            and partition.part_count > 1
            and halo_global_ids is None
        ):
            raise ValueError(
                "Distributed point carriers require explicit stencil halo residency."
            )
        if periodic_layout is not None:
            periodic_mesh = _require_periodic_mesh(periodic_mesh)
            adjacency = _periodic_lifted_adjacency(periodic_mesh, periodic_layout)
        else:
            adjacency = _carrier_adjacency(part)
        reach = CellPartitionHalo(
            normalized, adjacency, layers=width, cell_global_ids=native
        )
        if halo_global_ids is None:
            halo_parts = np.repeat(
                np.arange(partition.part_count), np.diff(np.asarray(reach.halo_offsets))
            )
            halo_rows = np.asarray(reach.halo_cells, dtype=np.int64)
        else:
            halo_parts, halo_rows = _supplied_halos(halo_global_ids, native, owner, reach)
        owned_parts = owner[np.asarray(reach.owned_cells)]
        owned_rows = _split_rows(
            owned_parts, np.asarray(reach.owned_cells), partition.part_count
        )
        split_halos = _split_rows(halo_parts, halo_rows, partition.part_count)
        dependencies = np.zeros(
            (partition.part_count, partition.part_count), dtype=np.bool_
        )
        dependencies[halo_parts, owner[halo_rows]] = True
        evidence = MeshPartitionEvidence(
            evidence_owner,
            evidence_weights,
            adjacency if evidence_adjacency is None else evidence_adjacency,
            halo_rows.size,
            partition.part_count,
            partition_kind,
            str(partition_provenance),
            partition_feasible,
        )
        halo_ids = tuple(native[rows] for rows in split_halos)
        self.part = part
        self.partition = normalized
        self.cell_global_ids = jnp.asarray(native, dtype=jnp.int64)
        self.cell_weights = jnp.asarray(weights, dtype=jnp.float64)
        self.owned_rows = tuple(jnp.asarray(rows) for rows in owned_rows)
        self.halo_rows = tuple(jnp.asarray(rows) for rows in split_halos)
        self.halo_global_ids = tuple(
            jnp.asarray(value, dtype=jnp.int64) for value in halo_ids
        )
        self.dependencies = jnp.asarray(dependencies)
        self.evidence = evidence
        self.split_factors = splits
        self.halo_width = width
        self.distribution_id = canonical_fingerprint(
            {
                "kind": "mesh-distribution",
                "part": part.part_id,
                "partition": normalized.partition_id,
                "cell_ids": array_tree_fingerprint(native),
                "halos": array_tree_fingerprint(halo_ids),
                "split_factors": splits,
                "halo_width": width,
                "evidence": evidence.evidence_id,
            }
        )

    def require_current(self, part: MeshPart, /) -> None:
        if not isinstance(part, MeshPart):
            raise TypeError("require_current requires a MeshPart.")
        if part.part_id != self.part.part_id:
            raise ValueError("Mesh distribution is stale for this part revision.")

    @classmethod
    def cartesian(
        cls, part: MeshPart, split_factors: tuple[int, ...], /, *, halo_width: int = 1
    ) -> MeshDistribution:
        if not isinstance(part, MeshPart) or not isinstance(
            part.carrier, PreparedTensorGrid
        ):
            raise TypeError("Cartesian distribution requires a compact tensor MeshPart.")
        splits = tuple(operator.index(value) for value in split_factors)
        owner = _tensor_owners(part.carrier.cells().shape, splits)
        return cls(
            part,
            CellPartition(owner, prod(splits)),
            split_factors=splits,
            halo_width=halo_width,
        )

    def local_cell_rows(self, rank: int, /, *, include_halo: bool = True) -> Array:
        """Return canonical cell rows held by one rank, owned rows then halo rows."""
        rank_ = operator.index(rank)
        if not 0 <= rank_ < self.partition.part_count:
            raise ValueError("Distribution rank is out of range.")
        owned = self.owned_rows[rank_]
        return jnp.concatenate((owned, self.halo_rows[rank_])) if include_halo else owned

    def local_cell_ids(self, rank: int, /, *, include_halo: bool = True) -> Array:
        """Stable canonical IDs corresponding to :meth:`local_cell_rows`."""
        return self.cell_global_ids[self.local_cell_rows(rank, include_halo=include_halo)]

    def expand_halos(
        self, requested_global_ids: tuple[ArrayLike, ...], /
    ) -> MeshDistribution:
        """Add discovered remote cells and preserve periodic orbit residency.

        Each rank supplies only the IDs its local search discovered. Callers
        exchange/expand repeatedly until their search reports no unresolved
        off-owner candidates; a configured ``halo_width`` is never a search
        completeness claim.
        """
        requests = tuple(np.asarray(value) for value in requested_global_ids)
        part_count = self.partition.part_count
        if len(requests) != part_count or any(
            value.ndim != 1 or (value.size and value.dtype.kind not in "iu")
            for value in requests
        ):
            raise ValueError("One integer request vector is required per owner rank.")
        native = np.asarray(self.cell_global_ids, dtype=np.int64)
        owner = np.asarray(self.partition.cell_owner, dtype=np.int64)
        periodic_mesh, periodic_layout = _periodic_layout(self.part)
        halo_ids = []
        changed = False
        for rank, request in enumerate(requests):
            ids = request.astype(np.int64, copy=False)
            if periodic_layout is not None:
                periodic_mesh = _require_periodic_mesh(periodic_mesh)
                closure = periodic_orbit_closure(
                    periodic_mesh, periodic_mesh.topological_dimension, ids
                )
                ids = closure.require_source(
                    periodic_mesh, periodic_mesh.topological_dimension
                )
            additions = np.unique(
                np.concatenate(
                    (np.asarray(self.halo_global_ids[rank], dtype=np.int64), ids)
                )
            )
            rows = _rows_of(native, additions)
            if np.any(rows < 0):
                raise ValueError(
                    "Halo expansion references a cell outside this mesh revision."
                )
            additions = additions[owner[rows] != rank]
            previous = np.asarray(self.halo_global_ids[rank], dtype=np.int64)
            changed = changed or not np.array_equal(additions, previous)
            halo_ids.append(additions)
        if not changed:
            return self
        weights = np.asarray(self.cell_weights, dtype=np.float64)
        if periodic_layout is not None:
            orbit_counts = np.bincount(
                periodic_layout.orbit_rows, minlength=periodic_layout.entity_ids.size
            )
            weights = weights * orbit_counts[periodic_layout.orbit_rows]
        return MeshDistribution(
            self.part,
            self.partition,
            cell_global_ids=native,
            halo_global_ids=tuple(halo_ids),
            split_factors=self.split_factors,
            halo_width=self.halo_width,
            cell_weights=weights,
            partition_kind=self.evidence.kind,
            partition_provenance=self.evidence.provenance,
            partition_feasible=self.evidence.feasible,
        )

    def local_cell_geometry(
        self, rank: int, /, *, include_halo: bool = True
    ) -> _LocalCellGeometry:
        """Select compact local cell/coordinate arrays from the canonical result.

        The returned record is an owner-local data view, not a second mesh or
        an acceptance result. Cell and coordinate row maps retain the source
        canonical ordering; cell IDs are sorted for deterministic conflict work.
        """
        if not isinstance(self.part.carrier, CellMeshingResult):
            raise TypeError(
                "Owner-local geometry selection requires a CellMeshingResult carrier."
            )
        result = self.part.carrier
        mesh = result.mesh
        rows = np.asarray(
            self.local_cell_rows(rank, include_halo=include_halo), dtype=np.int64
        )
        ids = np.asarray(self.cell_global_ids, dtype=np.int64)[rows]
        owned = np.isin(
            rows, np.asarray(self.owned_rows[operator.index(rank)], dtype=np.int64)
        )
        order = np.argsort(ids, kind="stable")
        rows, ids, owned = rows[order], ids[order], owned[order]
        elements, coordinate_routes, coordinates = result.geometry.resolve(mesh)
        block_counts = np.asarray(
            [block.cell_count for block in mesh.blocks], dtype=np.int64
        )
        block_offsets = np.concatenate(
            (np.zeros((1,), dtype=np.int64), np.cumsum(block_counts))
        )
        selected_records = []
        coordinate_rows: list[np.ndarray] = []
        vertex_rows: list[np.ndarray] = []
        for block_index, (block, element, route) in enumerate(
            zip(mesh.blocks, elements, coordinate_routes, strict=True)
        ):
            start, stop = map(int, block_offsets[block_index : block_index + 2])
            selected = np.flatnonzero((rows >= start) & (rows < stop))
            local_rows = rows[selected] - start
            cell_vertices = np.asarray(block.vertices, dtype=np.int64)[local_rows]
            vertex_valid = np.asarray(block.vertex_valid, dtype=np.bool_)[local_rows]
            dof_routes = np.asarray(route, dtype=np.int64)[local_rows]
            coordinate_rows.append(dof_routes[dof_routes >= 0])
            vertex_rows.append(cell_vertices[vertex_valid])
            selected_records.append(
                (
                    block,
                    element,
                    selected,
                    local_rows,
                    cell_vertices,
                    vertex_valid,
                    dof_routes,
                )
            )
        unique_coordinates = (
            np.unique(np.concatenate(coordinate_rows))
            if any(values.size for values in coordinate_rows)
            else np.zeros((0,), dtype=np.int64)
        )
        unique_vertices = (
            np.unique(np.concatenate(vertex_rows))
            if any(values.size for values in vertex_rows)
            else np.zeros((0,), dtype=np.int64)
        )
        local_blocks: list[_LocalCellGeometryBlock] = []
        for (
            block,
            element,
            selected,
            local_rows,
            cell_vertices,
            vertex_valid,
            dof_routes,
        ) in selected_records:
            local_vertices = np.where(
                vertex_valid,
                np.searchsorted(unique_vertices, np.maximum(cell_vertices, 0)),
                -1,
            ).astype(np.int32)
            local_coordinate_routes = np.where(
                dof_routes >= 0,
                np.searchsorted(unique_coordinates, np.maximum(dof_routes, 0)),
                -1,
            ).astype(np.int32)
            local_blocks.append(
                {
                    "name": block.name,
                    "cell_kind": block.cell_kind,
                    "cell_rows": local_rows,
                    "cell_ids": ids[selected],
                    "vertices": local_vertices,
                    "vertex_valid": vertex_valid,
                    "coordinate_routes": local_coordinate_routes,
                    "element": element,
                }
            )
        return {
            "part_id": self.part.part_id,
            "distribution_id": self.distribution_id,
            "cell_rows": rows,
            "cell_ids": ids,
            "owned": owned,
            "vertex_rows": unique_vertices,
            "vertex_ids": np.asarray(mesh.vertex_global_ids, dtype=np.int64)[
                unique_vertices
            ],
            "vertex_coordinates": np.asarray(mesh.coordinates)[unique_vertices],
            "coordinate_rows": unique_coordinates,
            "coordinates": np.asarray(coordinates)[unique_coordinates],
            "geometry_layout_id": result.geometry.geometry_layout_id,
            "blocks": tuple(local_blocks),
        }

    def owner_local_cell_shard_rows(self, rank: int, /) -> OwnerLocalCellShardRows:
        """Select only ``rank``'s authored owned simplex rows for sharded publication.

        The rows feed ``prepare_owner_local_cell_shard`` on that rank; halo cells
        are not selected here and are resolved collectively from their owners.
        """
        if not isinstance(self.part.carrier, CellMeshingResult):
            raise TypeError("Shard rows require a CellMeshingResult carrier.")
        mesh = self.part.carrier.mesh
        if len(mesh.blocks) != 1 or mesh.blocks[0].cell_kind not in (
            _OWNER_LOCAL_SHARD_SIMPLICES
        ):
            raise ValueError("Shard rows require one simplex cell block.")
        rank_ = operator.index(rank)
        if not 0 <= rank_ < self.partition.part_count:
            raise ValueError("Distribution rank is out of range.")
        dimension = mesh.topological_dimension
        rows = np.sort(np.asarray(self.owned_rows[rank_], dtype=np.int64))
        block = mesh.blocks[0]
        global_vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
        cell_vertex_ids = global_vertex_ids[
            np.asarray(block.vertices, dtype=np.int64)[rows]
        ]
        cell_ids = np.asarray(block.global_ids, dtype=np.int64)[rows]
        vertex_rows = np.unique(np.asarray(block.vertices, dtype=np.int64)[rows])
        entity_vertices = _entity_vertex_rows(mesh)
        entity_keys: list[np.ndarray] = []
        entity_ids: list[np.ndarray] = []
        for degree in range(1, dimension):
            needed = set(_shard_entity_keys(cell_vertex_ids, degree))
            identifiers = np.asarray(mesh.entity_set(degree).entity_ids, dtype=np.int64)
            keys = []
            ids = []
            for entity_row, identifier in enumerate(identifiers.tolist()):
                key = tuple(
                    sorted(
                        int(global_vertex_ids[vertex])
                        for vertex in np.asarray(entity_vertices[degree][entity_row])
                    )
                )
                if key in needed:
                    keys.append(key)
                    ids.append(identifier)
            entity_keys.append(np.asarray(keys, dtype=np.int64).reshape((-1, degree + 1)))
            entity_ids.append(np.asarray(ids, dtype=np.int64))
        return OwnerLocalCellShardRows(
            cell_ids,
            cell_vertex_ids,
            global_vertex_ids[vertex_rows],
            np.asarray(mesh.coordinates, dtype=np.float64)[vertex_rows],
            tuple(entity_keys),
            tuple(entity_ids),
        )

    def owner_local_geometry_record(
        self,
        rank: int,
        part_authority: CompositionEntry,
        accepted_composition: Composition,
        owner_directory_witness: ShardedOwnerDirectoryWitness,
        /,
        *,
        source_id: str | None = None,
        source_revision: str | None = None,
        acceptance_receipt: CompositionRebindReceipt | None = None,
        include_halo: bool = True,
    ) -> dict[str, Any]:
        """Bind a serial distribution slice to the accepted owner-local view contract.

        This adapter is for serial inputs that already carry one complete
        ``MeshPart``. Owner-local native generation supplies local mesh shards
        directly and never calls this whole-result conversion.
        """
        from ...lifecycle import Composition, CompositionEntry, CompositionRebindReceipt

        if not isinstance(part_authority, CompositionEntry) or not isinstance(
            accepted_composition, Composition
        ):
            raise TypeError(
                "Owner-local source binding requires a CompositionEntry in its accepted Composition."
            )
        if acceptance_receipt is not None and not isinstance(
            acceptance_receipt, CompositionRebindReceipt
        ):
            raise TypeError(
                "acceptance_receipt must be CompositionRebindReceipt or None."
            )
        if acceptance_receipt is not None and (
            not acceptance_receipt.published
            or not acceptance_receipt.boundary_accepted
            or acceptance_receipt.composition.composition_id
            != accepted_composition.composition_id
        ):
            raise ValueError("Owner-local source binding is not an accepted boundary.")
        if (
            accepted_composition.entry(part_authority.entry_id).record_id
            != part_authority.record_id
        ):
            raise ValueError("Part authority is not the accepted composition entry.")
        if not isinstance(self.part.carrier, CellMeshingResult):
            raise TypeError(
                "Owner-local geometry conversion requires a CellMeshingResult carrier."
            )
        if not isinstance(include_halo, bool):
            raise TypeError("include_halo must be a bool.")
        rank_ = operator.index(rank)
        if not 0 <= rank_ < self.partition.part_count:
            raise ValueError("Distribution rank is out of range.")
        if (
            not isinstance(owner_directory_witness, ShardedOwnerDirectoryWitness)
            or owner_directory_witness.rank != rank_
            or owner_directory_witness.source_authority_id != part_authority.record_id
        ):
            raise ValueError(
                "Owner directory witness is not bound to this accepted part."
            )
        directory_entry = accepted_composition.entry(
            owner_directory_witness.directory_entry_id
        )
        if (
            directory_entry.value is not owner_directory_witness
            or directory_entry.structure_id != owner_directory_witness.directory_id
            or not any(
                dependency.entry_id == owner_directory_witness.directory_entry_id
                and dependency.facet == "structure"
                and dependency.bound_id == owner_directory_witness.directory_id
                for dependency in part_authority.dependencies
            )
        ):
            raise ValueError(
                "Accepted part authority does not bind its directory witness."
            )
        for name, value in (
            ("source_id", source_id),
            ("source_revision", source_revision),
        ):
            if value is not None and not isinstance(value, str):
                raise TypeError(f"{name} must be a string when supplied.")
        source_id = None if source_id is None else source_id.strip()
        source_revision = None if source_revision is None else source_revision.strip()

        from ..providers._native_periodic import NativePeriodicSource

        authority_value = part_authority.value
        result = self.part.carrier
        mesh = result.mesh
        geometry = result.geometry
        source_map = geometry.source_map
        source_map_id = geometry.source_map_id
        if source_map is None:
            if isinstance(authority_value, NativePeriodicSource):
                map_source_id = authority_value.source_id
                map_source_revision = authority_value.source_revision
                if (source_id is not None and source_id != map_source_id) or (
                    source_revision is not None and source_revision != map_source_revision
                ):
                    raise ValueError("Native periodic source identity changed.")
                source_id, source_revision = map_source_id, map_source_revision
            else:
                source_id = self.part.name if source_id is None else source_id
                source_revision = (
                    self.part.part_id if source_revision is None else source_revision
                )
        else:
            if not isinstance(source_map, CellGeometryCoordinateMap):
                raise TypeError(
                    "Result source map does not satisfy its typed identity contract."
                )
            map_source_id, map_source_revision = (
                source_map.source_id,
                source_map.source_revision,
            )
            if (
                source_map.source_map_id != source_map_id
                or (source_id is not None and source_id != map_source_id)
                or (
                    source_revision is not None and source_revision != map_source_revision
                )
            ):
                raise ValueError("Cell geometry source-map identity changed.")
            source_id, source_revision = map_source_id, map_source_revision
        if not source_id or not source_revision:
            raise ValueError("Owner-local geometry requires exact source identities.")
        source_geometry_id = cell_geometry_id(geometry)
        if (
            part_authority.revision_id != self.part.part_id
            or part_authority.structure_id != mesh.topology_id
            or part_authority.semantics_id != source_geometry_id
        ):
            raise ValueError(
                "Accepted part authority does not bind this mesh and exact geometry revision."
            )
        bound_entries = tuple(
            (dependency, accepted_composition.entry(dependency.entry_id))
            for dependency in part_authority.dependencies
        )
        source_mesh_dependencies = tuple(
            (dependency, entry)
            for dependency, entry in bound_entries
            if dependency.facet == "structure"
            and dependency.entry_id != owner_directory_witness.directory_entry_id
        )
        source_mesh_ids = {entry.structure_id for _, entry in source_mesh_dependencies}
        if len(source_mesh_ids) != 1:
            raise ValueError(
                "Accepted part authority must bind exactly one source artifact structure."
            )
        source_mesh_id = next(iter(source_mesh_ids))
        if not any(
            dependency.facet == "revision" and entry.revision_id == source_revision
            for dependency, entry in bound_entries
        ) or (
            source_map_id is not None
            and not any(
                dependency.facet == "semantics" and entry.semantics_id == source_map_id
                for dependency, entry in bound_entries
            )
        ):
            raise ValueError(
                "Accepted part authority lacks source revision/map dependencies."
            )
        from ...discretization._exact_power_geometry import (
            ExactPowerCellGeometrySource,
        )

        if isinstance(source_map, ExactPowerCellGeometrySource):
            context = source_map.periodic_source_context
            source_context_id = None if context is None else context.context_id
        elif isinstance(authority_value, NativePeriodicSource):
            source_context_id = authority_value.binding_id
        else:
            source_context_id = None
        if (
            source_map_id != owner_directory_witness.local_source_map_id
            or source_context_id != owner_directory_witness.local_source_context_id
        ):
            raise ValueError(
                "Owner directory witness does not bind the exact local map/context shard."
            )

        selected = self.local_cell_geometry(rank_, include_halo=include_halo)
        cell_rows = np.asarray(selected["cell_rows"], dtype=np.int64)
        cell_ids = np.asarray(selected["cell_ids"], dtype=np.int64)
        vertex_rows = np.asarray(selected["vertex_rows"], dtype=np.int64)
        vertex_ids = np.asarray(selected["vertex_ids"], dtype=np.int64)
        cell_owner_ranks = np.asarray(self.partition.cell_owner, dtype=np.int32)[
            cell_rows
        ]
        owned = cell_owner_ranks == rank_
        if not np.array_equal(
            cell_ids, np.asarray(owner_directory_witness.local_cell_ids, dtype=np.int64)
        ) or not np.array_equal(
            cell_owner_ranks,
            np.asarray(owner_directory_witness.local_cell_owner_ranks, dtype=np.int32),
        ):
            raise ValueError(
                "Serial cell slice differs from its sharded owner directory."
            )
        source_point_ids = np.asarray(
            owner_directory_witness.local_source_point_ids, dtype=np.int64
        )
        source_owner_ranks = np.asarray(
            owner_directory_witness.local_source_owner_ranks, dtype=np.int32
        )
        source_owned = np.asarray(
            owner_directory_witness.local_source_owned, dtype=np.bool_
        )
        vertex_owner_ranks = owner_directory_witness.owner_ranks_for_ids(
            vertex_ids, directory_kind="mesh-vertices"
        )
        if not np.array_equal(
            vertex_ids,
            np.asarray(owner_directory_witness.local_vertex_ids, dtype=np.int64),
        ) or not np.array_equal(
            vertex_owner_ranks,
            np.asarray(owner_directory_witness.local_vertex_owner_ranks, dtype=np.int32),
        ):
            raise ValueError(
                "Serial vertex slice differs from its sharded owner directory."
            )
        cell_measures_all = np.asarray(
            result.quality.evaluation.measures, dtype=np.float64
        )
        if cell_measures_all.shape != self.cell_global_ids.shape:
            raise ValueError("Certified cell measures do not follow native mesh order.")
        cell_measures = cell_measures_all[cell_rows]
        exact_coordinates = geometry.source_coordinates(selected["coordinate_rows"])
        exact_vertex_coordinates = (
            geometry.source_coordinates(vertex_rows)
            if np.asarray(geometry.coordinates).shape
            == np.asarray(mesh.coordinates).shape
            and np.array_equal(
                np.asarray(geometry.coordinates), np.asarray(mesh.coordinates)
            )
            else None
        )

        topological_dimension = mesh.topological_dimension
        entity_vertices = _entity_vertex_rows(mesh)
        if len(entity_vertices) != topological_dimension + 1:
            raise ValueError("Cell mesh entity vertex rows omit a topology dimension.")
        selected_entity_rows: list[np.ndarray | None] = [
            None for _ in range(topological_dimension + 1)
        ]
        selected_entity_rows[topological_dimension] = cell_rows
        for degree in range(topological_dimension, 0, -1):
            incidence = mesh.topology.incidences[degree - 1].relation
            source_rows = np.asarray(incidence.source_indices, dtype=np.int64)
            target_rows = np.asarray(incidence.target_indices, dtype=np.int64)
            valid_routes = np.asarray(incidence.valid, dtype=np.bool_)
            parent_rows = selected_entity_rows[degree]
            if parent_rows is None:
                raise RuntimeError("Local entity closure lost its parent rows.")
            selected_entity_rows[degree - 1] = np.unique(
                source_rows[
                    valid_routes & np.isin(target_rows, parent_rows, assume_unique=False)
                ]
            )

        entity_set_ids: dict[int, str] = {}
        local_entity_ids: dict[int, np.ndarray] = {}
        entity_vertex_offsets: dict[int, np.ndarray] = {}
        entity_vertex_values: dict[int, np.ndarray] = {}
        for degree, rows_at_degree in enumerate(selected_entity_rows):
            if rows_at_degree is None:
                raise RuntimeError("Local entity closure omitted a topology degree.")
            entity_set = mesh.entity_set(degree)
            global_entity_ids = np.asarray(entity_set.entity_ids, dtype=np.int64)
            active = np.asarray(entity_set.active_mask, dtype=np.bool_)
            if np.any(~active[rows_at_degree]):
                raise ValueError("Local cell closure references an inactive entity.")
            if degree == 0:
                ordered_rows = vertex_rows
                if not np.array_equal(np.sort(rows_at_degree), vertex_rows):
                    raise ValueError(
                        "Local vertex closure differs from compact cell vertices."
                    )
            elif degree == topological_dimension:
                ordered_rows = cell_rows
                if not np.array_equal(global_entity_ids[ordered_rows], cell_ids):
                    raise ValueError(
                        "Local cell entity IDs differ from selected cell IDs."
                    )
            else:
                intermediate_ids = global_entity_ids[rows_at_degree]
                ordered_rows = rows_at_degree[np.argsort(intermediate_ids, kind="stable")]
            local_entity_ids[degree] = global_entity_ids[ordered_rows]
            entity_set_ids[degree] = entity_set.entity_set_id
            offsets = np.zeros((ordered_rows.size + 1,), dtype=np.int64)
            values: list[np.ndarray] = []
            for local_row, entity_row in enumerate(ordered_rows):
                vertex_route = np.asarray(
                    entity_vertices[degree][int(entity_row)], dtype=np.int64
                )
                local_route = np.searchsorted(vertex_rows, vertex_route)
                if np.any(local_route >= vertex_rows.size) or not np.array_equal(
                    vertex_rows[local_route], vertex_route
                ):
                    raise ValueError(
                        "Local entity incidence escapes compact vertex rows."
                    )
                values.append(local_route.astype(np.int32, copy=False))
                offsets[local_row + 1] = offsets[local_row] + local_route.size
            entity_vertex_offsets[degree] = offsets
            entity_vertex_values[degree] = (
                np.concatenate(values).astype(np.int32, copy=False)
                if values
                else np.zeros((0,), dtype=np.int32)
            )

        block_counts = np.asarray(
            [block.cell_count for block in mesh.blocks], dtype=np.int64
        )
        block_offsets = np.concatenate(
            (np.zeros((1,), dtype=np.int64), np.cumsum(block_counts))
        )
        block_index_by_name = {
            block.name: index for index, block in enumerate(mesh.blocks)
        }
        restriction = geometry.restriction_source
        periodic = mesh.periodic_topology
        periodic_cell: PeriodicCell | None = None
        if periodic is not None:
            if not isinstance(periodic.cell, PeriodicCell):
                raise TypeError("Owner-local periodic conversion requires PeriodicCell.")
            periodic_cell = periodic.cell
        periodic_topology_id = None if periodic is None else periodic.periodic_topology_id
        if periodic is None:
            periodic_cell_ids = None
            vertex_representative_ids = None
            vertex_windings = None
            cell_windings = None
            vertex_source_ids = vertex_ids
            vertex_absolute_windings = np.zeros((vertex_ids.size, 0), dtype=np.int64)
            cell_key_offsets = np.arange(cell_ids.size + 1, dtype=np.int64)
            cell_key_source_ids = cell_ids.copy()
            cell_key_relative_windings = np.empty((cell_ids.size, 0), dtype=np.int64)
            cell_key_rows = None
            vertex_shifts = None
            periodic_orders = None
        else:
            degree = topological_dimension
            lifted_start, lifted_stop = map(
                int, np.asarray(periodic.lifted_offsets)[degree : degree + 2]
            )
            quotient_start = int(np.asarray(periodic.quotient_offsets)[degree])
            quotient_cell_rows = (
                np.asarray(periodic.orbit_indices, dtype=np.int64)[
                    lifted_start:lifted_stop
                ]
                - quotient_start
            )
            quotient_ids = np.asarray(
                periodic.quotient.entity_sets[degree].entity_ids, dtype=np.int64
            )
            periodic_cell_ids = quotient_ids[quotient_cell_rows[cell_rows]]
            cell_windings = np.asarray(periodic.orbit_shifts, dtype=np.int64)[
                lifted_start:lifted_stop
            ][cell_rows]
            vertex_representatives = np.asarray(
                periodic.vertex_representatives, dtype=np.int64
            )
            vertex_shifts = np.asarray(periodic.vertex_shifts, dtype=np.int64)
            vertex_representative_ids = np.asarray(mesh.vertex_global_ids)[
                vertex_representatives[vertex_rows]
            ]
            vertex_windings = vertex_shifts[vertex_rows]
            vertex_source_ids = vertex_representative_ids
            vertex_absolute_windings = vertex_windings
            key_offsets = np.asarray(periodic.entity_key_offsets, dtype=np.int64)
            key_values = np.asarray(periodic.entity_key_values, dtype=np.int64)
            periodic_orders = identification_orders(periodic.cell)
            stride = periodic_orders.size + 1
            cell_key_rows = []
            for cell_row in cell_rows:
                key_row = quotient_start + int(quotient_cell_rows[int(cell_row)])
                start, stop = map(int, key_offsets[key_row : key_row + 2])
                key = key_values[start:stop]
                if key.size % stride:
                    raise ValueError(
                        "Periodic quotient cell key has malformed vertex rows."
                    )
                cell_key_rows.append(key.reshape((-1, stride)))
            cell_key_offsets = np.zeros((cell_ids.size + 1,), dtype=np.int64)
            np.cumsum([row.shape[0] for row in cell_key_rows], out=cell_key_offsets[1:])
            flattened_keys = (
                np.concatenate(cell_key_rows, axis=0)
                if cell_key_rows
                else np.zeros((0, stride), dtype=np.int64)
            )
            cell_key_source_ids = flattened_keys[:, 0]
            cell_key_relative_windings = flattened_keys[:, 1:]

        elements, _, _ = geometry.resolve(mesh)
        local_blocks: list[dict[str, Any]] = []
        for block_record in selected["blocks"]:
            block_index = block_index_by_name[str(block_record["name"])]
            block = mesh.blocks[block_index]
            local_rows = np.asarray(block_record["cell_rows"], dtype=np.int64)
            block_ids = np.asarray(block_record["cell_ids"], dtype=np.int64)
            global_rows = int(block_offsets[block_index]) + local_rows
            element = elements[block_index]
            chart_arguments = None
            if isinstance(element, PerCellRestrictedCellGeometryElement):
                source_cell_ids = np.asarray(element.source_cell_ids, dtype=np.int64)[
                    local_rows
                ]
                chart_arguments = tuple(
                    element.chart_arguments(int(row)) for row in local_rows
                )
                element = PerCellRestrictedCellGeometryElement(
                    element.source_element,
                    element.cell_kind,
                    block_ids,
                    source_cell_ids,
                    chart_arguments,
                )
                element_rows = np.arange(block_ids.size, dtype=np.int32)
            elif restriction is not None:
                source_index = restriction.block_names.index(block.name)
                source_cell_ids = np.asarray(
                    restriction.parent_cell_ids[source_index], dtype=np.int64
                )[local_rows]
                element_rows = local_rows.astype(np.int32, copy=False)
            else:
                source_cell_ids = np.array(block_ids, dtype=np.int64, copy=True)
                element_rows = local_rows.astype(np.int32, copy=False)
            local_block = {
                **block_record,
                "element": element,
                "element_rows": element_rows,
                "source_cell_ids": source_cell_ids,
                "cell_measures": cell_measures_all[global_rows],
                "chart_arguments": chart_arguments,
                "cell_vertex_shifts": None,
            }
            if periodic is not None:
                if vertex_windings is None or vertex_shifts is None:
                    raise ValueError("Periodic local cell shifts are missing.")
                local_vertices = np.asarray(block.vertices, dtype=np.int64)[local_rows]
                local_valid = np.asarray(block.vertex_valid, dtype=np.bool_)[local_rows]
                shifts = np.zeros(
                    (local_rows.size, block.arity, vertex_windings.shape[1]),
                    dtype=np.int64,
                )
                for local_row in range(local_rows.size):
                    active_vertices = local_vertices[local_row, local_valid[local_row]]
                    absolute = vertex_shifts[active_vertices]
                    shifts[local_row, local_valid[local_row]] = absolute
                local_block["cell_vertex_shifts"] = shifts
            if block.cell_kind == "polyhedron":
                connectivity = mesh.connectivity
                if not isinstance(connectivity, PolyhedralConnectivity):
                    raise TypeError("Polyhedron blocks require packed face incidence.")
                connectivity_cell_ids = np.asarray(
                    connectivity.cell_global_ids, dtype=np.int64
                )
                connectivity_row_by_id = {
                    int(identifier): row
                    for row, identifier in enumerate(connectivity_cell_ids)
                }
                selected_connectivity_rows = np.asarray(
                    [connectivity_row_by_id[int(identifier)] for identifier in block_ids],
                    dtype=np.int64,
                )
                cell_face_offsets_source = np.asarray(
                    connectivity.cell_face_offsets, dtype=np.int64
                )
                cell_face_values_source = np.asarray(
                    connectivity.cell_face_values, dtype=np.int64
                )
                cell_face_signs_source = np.asarray(
                    connectivity.cell_face_sign_values, dtype=np.int8
                )
                selected_faces = []
                selected_signs = []
                for connectivity_row in selected_connectivity_rows:
                    start, stop = map(
                        int,
                        cell_face_offsets_source[connectivity_row : connectivity_row + 2],
                    )
                    selected_faces.append(cell_face_values_source[start:stop])
                    selected_signs.append(cell_face_signs_source[start:stop])
                face_rows = (
                    np.unique(np.concatenate(selected_faces))
                    if selected_faces
                    else np.zeros((0,), dtype=np.int64)
                )
                face_ids_source = np.asarray(connectivity.face_global_ids, dtype=np.int64)
                face_rows = face_rows[
                    np.argsort(face_ids_source[face_rows], kind="stable")
                ]
                face_row_to_local = {
                    int(face_row): local_face
                    for local_face, face_row in enumerate(face_rows)
                }
                local_cell_face_offsets = np.zeros(
                    (len(selected_faces) + 1,), dtype=np.int64
                )
                local_cell_face_values: list[int] = []
                local_cell_face_signs: list[int] = []
                for cell, (faces, signs) in enumerate(
                    zip(selected_faces, selected_signs, strict=True)
                ):
                    local_cell_face_values.extend(
                        face_row_to_local[int(face)] for face in faces
                    )
                    local_cell_face_signs.extend(int(value) for value in signs)
                    local_cell_face_offsets[cell + 1] = len(local_cell_face_values)
                face_vertex_offsets_source = np.asarray(
                    connectivity.face_vertex_offsets, dtype=np.int64
                )
                face_vertex_values_source = np.asarray(
                    connectivity.face_vertex_values, dtype=np.int64
                )
                local_face_vertex_offsets = np.zeros(
                    (face_rows.size + 1,), dtype=np.int64
                )
                local_face_vertex_values: list[int] = []
                for local_face, face_row in enumerate(face_rows):
                    start, stop = map(
                        int, face_vertex_offsets_source[face_row : face_row + 2]
                    )
                    global_vertices = face_vertex_values_source[start:stop]
                    local_vertices = np.searchsorted(vertex_rows, global_vertices)
                    if np.any(local_vertices >= vertex_rows.size) or not np.array_equal(
                        vertex_rows[local_vertices], global_vertices
                    ):
                        raise ValueError("Polyhedron face escapes local vertex rows.")
                    local_face_vertex_values.extend(
                        int(value) for value in local_vertices
                    )
                    local_face_vertex_offsets[local_face + 1] = len(
                        local_face_vertex_values
                    )
                local_block.update(
                    {
                        "face_ids": face_ids_source[face_rows],
                        "cell_face_offsets": local_cell_face_offsets,
                        "cell_face_values": np.asarray(
                            local_cell_face_values, dtype=np.int64
                        ),
                        "cell_face_signs": np.asarray(
                            local_cell_face_signs, dtype=np.int8
                        ),
                        "face_vertex_offsets": local_face_vertex_offsets,
                        "face_vertex_values": np.asarray(
                            local_face_vertex_values, dtype=np.int32
                        ),
                    }
                )
            local_blocks.append(local_block)

        return {
            "part_name": self.part.name,
            "part_id": self.part.part_id,
            "distribution_id": owner_directory_witness.directory_id,
            "source_id": source_id,
            "source_revision": source_revision,
            "source_mesh_id": source_mesh_id,
            "source_topology_id": mesh.topology_id,
            "source_geometry_id": source_geometry_id,
            "source_map_id": source_map_id,
            "source_context_id": source_context_id,
            "geometry_layout_id": geometry.geometry_layout_id,
            "coordinate_contract_id": result.coordinate_contract.spatial_id,
            "coordinate_contract": result.coordinate_contract,
            "topological_dimension": topological_dimension,
            "part_authority": part_authority,
            "accepted_composition": accepted_composition,
            "acceptance_receipt": acceptance_receipt,
            "owner_directory_witness": owner_directory_witness,
            "rank": rank_,
            "cell_rows": cell_rows,
            "cell_ids": cell_ids,
            "owned": owned,
            "cell_measures": cell_measures,
            "vertex_rows": vertex_rows,
            "vertex_ids": vertex_ids,
            "vertex_coordinates": np.asarray(selected["vertex_coordinates"]),
            "exact_vertex_coordinates": exact_vertex_coordinates,
            "coordinate_rows": np.asarray(selected["coordinate_rows"], dtype=np.int64),
            "source_point_ids": source_point_ids,
            "source_owner_ranks": source_owner_ranks,
            "source_owned": source_owned,
            "vertex_owner_ranks": vertex_owner_ranks,
            "coordinates": np.asarray(selected["coordinates"], dtype=np.float64),
            "exact_coordinates": exact_coordinates,
            "entity_set_ids": entity_set_ids,
            "local_entity_ids": local_entity_ids,
            "entity_vertex_offsets": entity_vertex_offsets,
            "entity_vertex_values": entity_vertex_values,
            "cell_key_offsets": cell_key_offsets,
            "cell_key_source_ids": cell_key_source_ids,
            "cell_key_relative_windings": cell_key_relative_windings,
            "cell_owner_ranks": cell_owner_ranks,
            "support_cell_mask": np.zeros((cell_ids.size,), dtype=np.bool_),
            "vertex_source_ids": vertex_source_ids,
            "vertex_absolute_windings": vertex_absolute_windings,
            "candidate_revision_id": None,
            "certified_periodic_margin": None,
            "periodic_shell_certificate": None,
            "periodic_lift_matrix": (
                None if periodic_cell is None else np.asarray(periodic_cell.vectors)
            ),
            "periodic_lift_id": (
                None if periodic_cell is None else periodic_cell.cell_id
            ),
            "coordinates_are_lifted": True,
            "serial_source_view": True,
            "periodic_topology_id": periodic_topology_id,
            "periodic_cell_ids": periodic_cell_ids,
            "vertex_representative_ids": vertex_representative_ids,
            "vertex_windings": vertex_windings,
            "cell_windings": cell_windings,
            "blocks": tuple(local_blocks),
        }

    def gather(
        self, rank: int, values: ArrayLike, /, *, include_halo: bool = True
    ) -> Array:
        """Gather owned entities then halo entities, each in increasing global-ID order."""
        rank_ = operator.index(rank)
        field = jnp.asarray(values)
        if not 0 <= rank_ < self.partition.part_count:
            raise ValueError("Distribution rank is out of range.")
        if field.ndim == 0 or field.shape[0] != self.cell_global_ids.size:
            raise ValueError("Distributed fields must follow native cell order.")
        rows = (
            jnp.concatenate((self.owned_rows[rank_], self.halo_rows[rank_]))
            if include_halo
            else self.owned_rows[rank_]
        )
        return field[rows]

    def lower_finite_element(
        self, part: MeshPart, discretization: FiniteElementDiscretization, /
    ) -> FiniteElementDistributedPhasePlan:
        """Lower exact ownership/residency to native FE worksets and interface phases."""
        self.require_current(part)
        if not isinstance(part.carrier, CellMeshingResult) or not isinstance(
            discretization, FiniteElementDiscretization
        ):
            raise TypeError(
                "FE lowering requires a certified cell part and prepared FE discretization."
            )
        result = part.carrier
        if discretization.mesh.mesh_id != result.mesh.mesh_id or array_tree_fingerprint(
            discretization.mesh
        ) != array_tree_fingerprint(result.mesh):
            raise ValueError(
                "FE discretization does not use the exact distribution mesh revision."
            )
        if (
            discretization.default_runtime.geometry_layout_id
            != result.geometry.geometry_layout_id
            or not np.array_equal(
                np.asarray(discretization.default_runtime.coordinates),
                np.asarray(result.geometry.coordinates),
            )
        ):
            raise ValueError(
                "FE discretization geometry differs from the certified part revision."
            )
        owned = _padded_rows(self.owned_rows)
        halo = _padded_rows(self.halo_rows)
        worksets = FiniteElementPartitionWorksetPlan(
            self.partition,
            owned,
            owned >= 0,
            halo,
            halo >= 0,
            self.dependencies,
            self.dependencies.T,
        )
        return FiniteElementDistributedPhasePlan(
            discretization, self.partition, worksets=worksets
        )

    def lower_finite_volume(
        self, part: MeshPart, discretization: FiniteVolumeDiscretization, /
    ) -> FiniteVolumeDecompositionPlan:
        """Lower Cartesian ownership to a real named-sharding FV execution plan."""
        self.require_current(part)
        if not isinstance(part.carrier, PreparedTensorGrid) or not isinstance(
            discretization, FiniteVolumeDiscretization
        ):
            raise TypeError(
                "Structured FV lowering requires a compact tensor part and prepared FV discretization."
            )
        grid = part.carrier
        revision = canonical_fingerprint(array_tree_fingerprint(grid))
        if (
            discretization.grid.prepared_id != grid.prepared_id
            or canonical_fingerprint(array_tree_fingerprint(discretization.grid))
            != revision
        ):
            raise ValueError(
                "FV discretization does not use the exact distribution grid revision."
            )
        splits = self.split_factors
        if splits is None:
            if self.partition.part_count != 1:
                raise ValueError("FV lowering requires explicit Cartesian split factors.")
            splits = (1,) * len(grid.axis_names)
        return FiniteVolumeDecompositionPlan(
            grid.cells().shape,
            splits,
            grid.axis_names,
            halo_width=self.halo_width,
            periodic=tuple(axis.periodic for axis in grid.structured_axes),
            grid_revision=revision,
        )


def _cell_centroids(part: MeshPart, /) -> np.ndarray:
    carrier = part.carrier
    match carrier:
        case CellMeshingResult():
            coordinates = np.asarray(carrier.mesh.coordinates, dtype=np.float64)
            centroids = []
            for block in carrier.mesh.blocks:
                valid = np.asarray(block.vertex_valid, dtype=np.bool_)
                vertices = np.where(valid, np.asarray(block.vertices), 0)
                total = np.sum(
                    np.where(valid[..., None], coordinates[vertices], 0.0), axis=1
                )
                centroids.append(total / np.sum(valid, axis=1)[:, None])
            return np.concatenate(centroids)
        case PreparedTensorGrid():
            centers = np.meshgrid(
                *(
                    np.asarray(axis.interval_centers, dtype=np.float64)
                    for axis in carrier.structured_axes
                ),
                indexing="ij",
            )
            return np.stack(tuple(value.reshape(-1) for value in centers), axis=-1)
        case PointCloudPlan():
            return np.asarray(carrier.points, dtype=np.float64)
        case _:
            raise TypeError(
                "Space-filling-curve partitions require cell, tensor, or point carriers."
            )


def _curve_codes(
    centroids: np.ndarray, kind: MeshPartitionKind, depth: int, /
) -> np.ndarray:
    if not np.all(np.isfinite(centroids)):
        raise ValueError("Space-filling-curve partitions require finite centroids.")
    lower = np.min(centroids, axis=0)
    extent = np.max(np.max(centroids, axis=0) - lower)
    # One isotropic scale keeps the curve's locality in physical distance.
    resolution = (1 << depth) - 1
    scale = resolution / extent if extent > 0.0 else 0.0
    integer = np.clip(np.floor((centroids - lower) * scale), 0, resolution).astype(
        np.int64
    )
    match kind:
        case MeshPartitionKind.MORTON:
            codes = morton_encode_integer(jnp.asarray(integer), depth)
        case MeshPartitionKind.HILBERT:
            codes = hilbert_encode_integer(jnp.asarray(integer), depth)
        case _:
            raise ValueError("Curve codes require the MORTON or HILBERT route.")
    return np.asarray(codes)


def _contiguous_ranges(
    order: np.ndarray, weights: np.ndarray, part_count: int, /
) -> np.ndarray:
    """Split a curve order into weighted contiguous ranges, every part non-empty.

    A cell joins the part whose ideal weight interval contains its weight
    midpoint, so each part deviates from total/part_count by at most one cell
    weight; cut indices are then made strictly increasing so no part is empty.
    """
    count = order.size
    if part_count > count:
        raise ValueError("part_count exceeds the number of cells.")
    ordered = weights[order]
    prefix = np.cumsum(ordered)
    midpoint = part_count * (prefix - 0.5 * ordered) / prefix[-1]
    ideal = np.minimum(np.floor(midpoint).astype(np.int64), part_count - 1)
    levels = np.arange(1, part_count, dtype=np.int64)
    cuts = np.searchsorted(ideal, levels, side="left")
    cuts = np.maximum.accumulate(np.maximum(cuts - levels, 0)) + levels
    cuts = np.minimum(cuts, count - part_count + levels)
    owner = np.empty((count,), dtype=np.int32)
    owner[order] = np.searchsorted(cuts, np.arange(count), side="right")
    return owner


def _balance_feasible(
    owner: np.ndarray, weights: np.ndarray, part_count: int, target: float, /
) -> bool:
    part_weights = np.bincount(owner, weights=weights, minlength=part_count)
    if part_weights.size != part_count or np.any(part_weights == 0):
        return False
    mean = float(np.sum(weights, dtype=np.float64)) / part_count
    return float(np.max(part_weights)) <= target * mean * (
        1.0 + 8.0 * np.finfo(np.float64).eps
    )


def _partition_owners(
    part: MeshPart,
    weights: np.ndarray,
    policy: MeshPartitionPolicy,
    ownership: ArrayLike | None,
    /,
) -> tuple[np.ndarray, str, bool]:
    if ownership is not None and policy.kind is not MeshPartitionKind.PROVIDER:
        raise ValueError("Supplied ownership requires the PROVIDER partition route.")
    periodic_mesh, periodic_layout = _periodic_layout(part)
    partition_weights = weights
    cell_ids = _native_cell_ids(part)
    if periodic_layout is not None:
        partition_weights, _ = _periodic_quotient_weights(weights, periodic_layout)
        cell_ids = periodic_layout.entity_ids
    match policy.kind:
        case MeshPartitionKind.MORTON | MeshPartitionKind.HILBERT:
            if periodic_layout is None:
                centroids = _cell_centroids(part)
            else:
                periodic_mesh = _require_periodic_mesh(periodic_mesh)
                centroids = _periodic_quotient_cell_centroids(
                    periodic_mesh, periodic_layout
                )
            codes = _curve_codes(centroids, policy.kind, policy.curve_depth)
            order = np.lexsort((cell_ids, codes))
            quotient_owner = _contiguous_ranges(
                order, partition_weights, policy.part_count
            )
            provenance = f"{policy.kind.value}-curve-weighted-ranges"
            owner = (
                quotient_owner
                if periodic_layout is None
                else _periodic_expand_owners(quotient_owner, periodic_layout)
            )
            return (
                owner,
                provenance,
                _balance_feasible(
                    quotient_owner,
                    partition_weights,
                    policy.part_count,
                    policy.maximum_imbalance,
                ),
            )
        case MeshPartitionKind.GRAPH:
            if policy.part_count > partition_weights.size:
                raise ValueError("part_count exceeds the number of cells.")
            if periodic_layout is None:
                adjacency = _carrier_adjacency(part)
            else:
                periodic_mesh = _require_periodic_mesh(periodic_mesh)
                adjacency = _periodic_quotient_adjacency(periodic_mesh)
            graph = WeightedCSRGraph(
                adjacency.offsets,
                adjacency.neighbors,
                vertex_weights=partition_weights,
                entity_ids=cell_ids,
            )
            result = partition_graph(
                graph,
                GraphPartitionPlan(
                    policy.part_count,
                    maximum_imbalance=policy.maximum_imbalance,
                    require_nonempty=True,
                ),
            )
            quotient_owner = np.asarray(result.owners, dtype=np.int32)
            owner = (
                quotient_owner
                if periodic_layout is None
                else _periodic_expand_owners(quotient_owner, periodic_layout)
            )
            return owner, result.provenance, result.feasible
        case MeshPartitionKind.METIS:
            if policy.part_count > partition_weights.size:
                raise ValueError("part_count exceeds the number of cells.")
            if periodic_layout is None:
                adjacency = _carrier_adjacency(part)
            else:
                periodic_mesh = _require_periodic_mesh(periodic_mesh)
                adjacency = _periodic_quotient_adjacency(periodic_mesh)
            quotient_owner = metis_partition(
                np.asarray(adjacency.offsets),
                np.asarray(adjacency.neighbors),
                partition_weights,
                policy.part_count,
                imbalance=policy.maximum_imbalance,
                seed=policy.graph_seed,
            )
            if np.unique(quotient_owner).size != policy.part_count:
                raise MetisPartitionError("METIS left at least one part empty.")
            owner = (
                quotient_owner
                if periodic_layout is None
                else _periodic_expand_owners(quotient_owner, periodic_layout)
            )
            return (
                owner,
                metis_identity(),
                _balance_feasible(
                    quotient_owner,
                    partition_weights,
                    policy.part_count,
                    policy.maximum_imbalance,
                ),
            )
        case MeshPartitionKind.PROVIDER:
            if ownership is None:
                raise ValueError("The PROVIDER partition route requires ownership.")
            owner = np.asarray(ownership)
            if owner.shape != weights.shape or owner.dtype.kind not in "iu":
                raise ValueError("Provider ownership must be an integer per native cell.")
            quotient_owner = (
                owner
                if periodic_layout is None
                else _periodic_collapse_owners(owner, periodic_layout)
            )
            if periodic_layout is not None:
                owner = _periodic_expand_owners(quotient_owner, periodic_layout)
            return (
                owner,
                "provider-ownership",
                _balance_feasible(
                    quotient_owner,
                    partition_weights,
                    policy.part_count,
                    policy.maximum_imbalance,
                ),
            )
        case _:
            raise ValueError("Unsupported mesh partition kind.")


def prepare_mesh_distribution(
    part: MeshPart,
    /,
    *,
    policy: MeshPartitionPolicy,
    cell_weights: ArrayLike | None = None,
    ownership: ArrayLike | None = None,
) -> MeshDistribution:
    """Partition one part by ``policy`` and build its ghost layers.

    ``cell_weights`` and provider ``ownership`` follow native cell order.
    GRAPH is always the native meshcore partition; METIS is an explicit
    comparison route and is never selected as a fallback.
    """
    if not isinstance(part, MeshPart):
        raise TypeError("part must be MeshPart.")
    if not isinstance(policy, MeshPartitionPolicy):
        raise TypeError("policy must be MeshPartitionPolicy.")
    weights = _cell_weights(cell_weights, _native_cell_ids(part).size)
    owner, provenance, feasible = _partition_owners(part, weights, policy, ownership)
    return MeshDistribution(
        part,
        CellPartition(owner, policy.part_count),
        halo_width=policy.halo_width,
        cell_weights=weights,
        partition_kind=policy.kind,
        partition_provenance=provenance,
        partition_feasible=feasible,
    )


def _lineage_routes(
    source: MeshDistribution, target_part: MeshPart, lineage: MeshLineage, /
) -> tuple[np.ndarray, np.ndarray]:
    """Validated (source rows, target rows) cell routes covering both meshes."""
    if not isinstance(source, MeshDistribution) or not isinstance(target_part, MeshPart):
        raise TypeError("Transitions require a MeshDistribution and a target MeshPart.")
    if not isinstance(lineage, MeshLineage):
        raise TypeError("lineage must be MeshLineage.")
    if not isinstance(source.part.carrier, CellMeshingResult) or not isinstance(
        target_part.carrier, CellMeshingResult
    ):
        raise TypeError("Distribution transitions require certified cell parts.")
    if target_part.name != source.part.name:
        raise ValueError("Distribution transitions must stay on one named part.")
    source_mesh, target_mesh = source.part.carrier.mesh, target_part.carrier.mesh
    if (
        lineage.source_topology_id != source_mesh.topology_id
        or lineage.target_topology_id != target_mesh.topology_id
    ):
        raise ValueError(
            "Mesh lineage endpoints do not match the source distribution and target part."
        )
    dimension = source_mesh.topological_dimension
    records = tuple(value for value in lineage.entities if value.dimension == dimension)
    if target_mesh.topological_dimension != dimension or not records:
        raise ValueError("Mesh lineage lacks a cell-dimension record.")
    cells = records[0]
    if (
        cells.source_entity_set_id != source_mesh.entity_set(dimension).entity_set_id
        or cells.target_entity_set_id != target_mesh.entity_set(dimension).entity_set_id
    ):
        raise ValueError("Cell lineage entity sets do not match the meshes.")
    source_ids = np.asarray(source.cell_global_ids)
    target_ids = _native_cell_ids(target_part)
    source_rows = _rows_of(source_ids, cells.source_global_ids)
    target_rows = _rows_of(target_ids, cells.target_global_ids)
    created = _rows_of(target_ids, cells.created_target_ids)
    deleted = _rows_of(source_ids, cells.deleted_source_ids)
    if np.any(source_rows < 0) or np.any(deleted < 0):
        raise ValueError("Cell lineage references IDs outside the source mesh.")
    if np.any(target_rows < 0) or np.any(created < 0):
        raise ValueError("Cell lineage references IDs outside the target mesh.")
    if not np.all(np.isin(np.arange(target_ids.size), np.union1d(target_rows, created))):
        raise ValueError("Cell lineage must account for every target cell.")
    if not np.all(np.isin(np.arange(source_ids.size), np.union1d(source_rows, deleted))):
        raise ValueError("Cell lineage must account for every source cell.")
    return source_rows, target_rows


def _grow_ownership(owner: np.ndarray, adjacency: CellAdjacency, /) -> np.ndarray:
    """Give unowned cells the majority owner of owned face neighbors, layer by layer."""
    pairs = adjacency.undirected_pairs().astype(np.int64)
    first = np.concatenate((pairs[:, 0], pairs[:, 1]))
    second = np.concatenate((pairs[:, 1], pairs[:, 0]))
    grown = owner.copy()
    while True:
        frontier = (grown[second] < 0) & (grown[first] >= 0)
        if not np.any(frontier):
            return grown
        proposed, _ = inherit_cell_owners(
            grown, first[frontier], second[frontier], grown.size
        )
        grown = np.where(grown < 0, proposed, grown)


def _relabel_to_inherited(
    fresh: np.ndarray, inherited: np.ndarray, weights: np.ndarray, part_count: int, /
) -> np.ndarray:
    """Rename fresh parts to the inherited ranks they overlap most (assignment)."""
    # Imported lazily: the transport package is heavy and unrelated to meshing import.
    from ...transport import solve_multidimensional_assignment

    defined = inherited >= 0
    overlap = np.bincount(
        fresh[defined] * part_count + inherited[defined],
        weights=weights[defined],
        minlength=part_count * part_count,
    ).reshape(part_count, part_count)
    anchors = np.zeros((part_count, 1), dtype=np.float64)
    assignment = solve_multidimensional_assignment(
        anchors,
        anchors,
        cost=np.max(overlap) - overlap,
        maximum_atoms=part_count,
    )
    mapping = np.empty((part_count,), dtype=np.int32)
    mapping[np.asarray(assignment.source_indices)] = np.asarray(assignment.target_indices)
    return mapping[fresh]


def _transition_owners(
    source: MeshDistribution,
    target_part: MeshPart,
    routes: tuple[np.ndarray, np.ndarray],
    weights: np.ndarray,
    policy: MeshPartitionPolicy,
    ownership: ArrayLike | None,
    /,
) -> tuple[np.ndarray, bool, str, bool]:
    """Carry inherited ownership on the lifted or periodic quotient complex."""
    parts = policy.part_count
    source_mesh = _periodic_mesh(source.part)
    target_mesh = _periodic_mesh(target_part)
    if source_mesh is None or target_mesh is None:
        raise TypeError(
            "Distribution ownership transitions require certified cell parts."
        )
    source_layout = _periodic_cell_layout(source_mesh)
    target_layout = _periodic_cell_layout(target_mesh)
    if (source_layout is None) != (target_layout is None):
        raise ValueError(
            "Distribution transitions cannot change periodic quotient topology."
        )
    if policy.kind is MeshPartitionKind.PROVIDER:
        owner, provenance, feasible = _partition_owners(
            target_part, weights, policy, ownership
        )
        return owner, True, f"transition-{provenance}", feasible
    if source_layout is None or target_layout is None:
        inherited, _ = inherit_cell_owners(
            np.asarray(source.partition.cell_owner), routes[0], routes[1], weights.size
        )
        grown = _grow_ownership(inherited, _carrier_adjacency(target_part))
        if np.all(grown >= 0):
            part_weights = np.bincount(grown, weights=weights, minlength=parts)
            if (
                np.all(part_weights > 0.0)
                and np.max(part_weights) / np.mean(part_weights)
                <= policy.maximum_imbalance
            ):
                return grown, False, "transition-inherited", True
        fresh, provenance, feasible = _partition_owners(
            target_part, weights, policy, ownership
        )
        relabeled = _relabel_to_inherited(fresh, inherited, weights, parts)
        return relabeled, True, f"transition-rebalanced:{provenance}", feasible
    source_owner = _periodic_collapse_owners(
        np.asarray(source.partition.cell_owner), source_layout
    )
    quotient_weights, _ = _periodic_quotient_weights(weights, target_layout)
    source_orbits = source_layout.orbit_rows[routes[0]]
    target_orbits = target_layout.orbit_rows[routes[1]]
    orbit_routes = np.unique(np.stack((source_orbits, target_orbits), axis=1), axis=0)
    inherited, _ = inherit_cell_owners(
        source_owner,
        orbit_routes[:, 0],
        orbit_routes[:, 1],
        target_layout.entity_ids.size,
    )
    grown = _grow_ownership(inherited, _periodic_quotient_adjacency(target_mesh))
    if np.all(grown >= 0):
        part_weights = np.bincount(grown, weights=quotient_weights, minlength=parts)
        if (
            np.all(part_weights > 0.0)
            and np.max(part_weights) / np.mean(part_weights) <= policy.maximum_imbalance
        ):
            return (
                _periodic_expand_owners(grown, target_layout),
                False,
                "transition-inherited",
                True,
            )
    fresh, provenance, feasible = _partition_owners(
        target_part, weights, policy, ownership
    )
    fresh_quotient = _periodic_collapse_owners(fresh, target_layout)
    relabeled = _relabel_to_inherited(fresh_quotient, inherited, quotient_weights, parts)
    return (
        _periodic_expand_owners(relabeled, target_layout),
        True,
        f"transition-rebalanced:{provenance}",
        feasible,
    )


@final
class MeshDistributionTransition(StrictModule, NonTrainableState):
    """Ownership carried through mesh lineage onto an adapted part revision.

    Each lineage route is one message slot; slots are ordered by (source rank,
    target rank, target global ID, source global ID). ``send`` gathers source
    cells into slots and ``receive`` reduces slots onto target cells, so
    :meth:`transfer` moves cell data exactly as rank-to-rank migration would.
    ``message_offsets`` groups slots by the source-rank-major pair
    ``source_rank * part_count + target_rank``. Global IDs are never renumbered.
    """

    source: MeshDistribution
    target: MeshDistribution
    send: EdgeRelation
    receive: EdgeRelation
    message_source_ranks: Array
    message_target_ranks: Array
    message_offsets: Array
    migration_counts: Array
    target_defined: Array
    migrated_cells: Array
    migration_volume: Array
    rebalanced: bool = eqx.field(static=True)
    lineage_id: str = eqx.field(static=True)
    transition_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        source: MeshDistribution,
        target: MeshDistribution,
        source_rows: ArrayLike,
        target_rows: ArrayLike,
        lineage: MeshLineage,
        /,
        *,
        rebalanced: bool,
    ) -> None:
        if not isinstance(source, MeshDistribution) or not isinstance(
            target, MeshDistribution
        ):
            raise TypeError("Transition endpoints must be MeshDistribution values.")
        parts = source.partition.part_count
        if target.partition.part_count != parts:
            raise ValueError("Distribution transitions keep the part count.")
        sources = np.asarray(source_rows, dtype=np.int64)
        targets = np.asarray(target_rows, dtype=np.int64)
        source_count = source.cell_global_ids.size
        target_count = target.cell_global_ids.size
        if (
            sources.ndim != 1
            or targets.shape != sources.shape
            or np.any((sources < 0) | (sources >= source_count))
            or np.any((targets < 0) | (targets >= target_count))
        ):
            raise ValueError("Transition routes must address native source/target rows.")
        sender = np.asarray(source.partition.cell_owner, dtype=np.int64)[sources]
        receiver = np.asarray(target.partition.cell_owner, dtype=np.int64)[targets]
        order = np.lexsort(
            (
                np.asarray(source.cell_global_ids)[sources],
                np.asarray(target.cell_global_ids)[targets],
                receiver,
                sender,
            )
        )
        sources, targets = sources[order], targets[order]
        sender, receiver = sender[order], receiver[order]
        slots = np.arange(sources.size, dtype=np.int32)
        pair_counts = np.bincount(sender * parts + receiver, minlength=parts * parts)
        offsets = np.concatenate(([0], np.cumsum(pair_counts)))
        remote = np.unique(targets[sender != receiver])
        volume = np.sum(np.asarray(target.cell_weights)[remote])
        self.source = source
        self.target = target
        self.send = EdgeRelation(
            sources, slots, source_size=source_count, target_size=sources.size
        )
        self.receive = EdgeRelation(
            slots, targets, source_size=sources.size, target_size=target_count
        )
        self.message_source_ranks = jnp.asarray(sender, dtype=jnp.int32)
        self.message_target_ranks = jnp.asarray(receiver, dtype=jnp.int32)
        self.message_offsets = jnp.asarray(offsets, dtype=jnp.int64)
        self.migration_counts = jnp.asarray(
            pair_counts.reshape(parts, parts), dtype=jnp.int64
        )
        self.target_defined = jnp.asarray(
            np.bincount(targets, minlength=target_count) > 0
        )
        self.migrated_cells = jnp.asarray(remote.size, dtype=jnp.int64)
        self.migration_volume = jnp.asarray(volume, dtype=jnp.float64)
        self.rebalanced = bool(rebalanced)
        self.lineage_id = lineage.lineage_id
        self.transition_id = canonical_fingerprint(
            {
                "kind": "mesh-distribution-transition",
                "source": source.distribution_id,
                "target": target.distribution_id,
                "lineage": lineage.lineage_id,
                "sources": array_tree_fingerprint(sources),
                "targets": array_tree_fingerprint(targets),
                "rebalanced": self.rebalanced,
            }
        )

    def _rank(self, rank: int, /) -> int:
        index = operator.index(rank)
        if not 0 <= index < self.source.partition.part_count:
            raise ValueError("Transition rank is out of range.")
        return index

    def sent_by(self, rank: int, /) -> Array:
        """Message slots sent by ``rank``, grouped by receiving rank."""
        index = self._rank(rank)
        parts = self.source.partition.part_count
        offsets = np.asarray(self.message_offsets)
        return jnp.arange(offsets[index * parts], offsets[(index + 1) * parts])

    def received_by(self, rank: int, /) -> Array:
        """Message slots received by ``rank``, grouped by sending rank."""
        index = self._rank(rank)
        parts = self.source.partition.part_count
        offsets = np.asarray(self.message_offsets)
        pairs = np.arange(parts) * parts + index
        starts, stops = offsets[pairs], offsets[pairs + 1]
        counts = stops - starts
        shift = np.repeat(starts - (np.cumsum(counts) - counts), counts)
        return jnp.asarray(np.arange(np.sum(counts)) + shift, dtype=jnp.int32)

    def transfer(
        self, source_values: ArrayLike, /, *, reduction: RouteReduction = "mean"
    ) -> Array:
        """Migrate native-order source cell data onto native target cells.

        Preserved and refined cells copy their parent value; merged cells reduce
        their sources with ``reduction``. Created cells (``~target_defined``)
        receive zero and must be initialized by the consumer.
        """
        values = jnp.asarray(source_values)
        if values.ndim == 0 or values.shape[0] != self.source.cell_global_ids.size:
            raise ValueError("Transferred values must follow source native cell order.")
        return route_reduce(
            self.receive, gather_routes(self.send, values), reduction=reduction
        )

    def composition_transport(
        self, source: CompositionEntry, target: CompositionEntry, /
    ) -> CompositionTransport:
        """Ownership-migration evidence of this transition for one cell-state entry.

        Entry values are native-order rows of extensive cell content (leading
        axis = cells); `source` lives on the source distribution and `target` on
        the target distribution (entry structure identities are their
        `distribution_id`). A migration moves every physical row between owners
        and never creates or duplicates content: created target rows need an
        explicit physical remap or initialization rule, and deleted or refined
        source rows (a parent copied into several children) need a physical
        remap, so all three are refused. Merged rows sum their sources, the only
        route reduction that conserves extensive content. Partition cell weights
        are load-balance costs, not measures, so they never scale content. The
        transport reports per-component content over all rows with the
        recursive-summation roundoff bound, and succeeds only when `target` is
        the migration image of `source` within roundoff, so a staged value
        cannot borrow this route's evidence.
        """

        # Lazy: the lifecycle package sits above the meshing owners.
        from ...lifecycle import CompositionEntry, CompositionTransport

        if not isinstance(source, CompositionEntry) or not isinstance(
            target, CompositionEntry
        ):
            raise TypeError("Composition transports bind CompositionEntry values.")
        if (
            source.structure_id != self.source.distribution_id
            or target.structure_id != self.target.distribution_id
        ):
            raise ValueError(
                "Composition entries do not live on this transition's distributions."
            )
        if not np.all(np.asarray(self.target_defined)):
            raise ValueError(
                "Created target rows hold no migrated content; they need an explicit "
                "physical remap or initialization rule, never an ownership migration."
            )
        sent = np.bincount(
            np.asarray(self.send.source_indices), minlength=self.send.source_size
        )
        if np.any(sent != 1):
            raise ValueError(
                "Ownership migration moves every source row exactly once; deleted or "
                "refined rows need an explicit physical remap."
            )
        values = jnp.asarray(source.value)
        if not jnp.issubdtype(values.dtype, jnp.inexact):
            raise TypeError("Migrated cell content must be a real or complex array.")
        image = self.transfer(values, reduction="sum")
        staged = jnp.asarray(target.value)
        if staged.shape != image.shape or staged.dtype != image.dtype:
            raise ValueError("Staged target does not match the migrated row layout.")
        eps = jnp.finfo(jnp.real(image).dtype).eps
        contributors = jnp.asarray(
            np.bincount(
                np.asarray(self.receive.target_indices, dtype=np.int64),
                minlength=self.receive.target_size,
            ),
            dtype=jnp.int64,
        )
        abs_image = route_reduce(
            self.receive,
            gather_routes(self.send, jnp.abs(values)),
            reduction="sum",
        )
        row_factors = (
            jnp.maximum(contributors - 1, 0)
            .astype(abs_image.dtype)
            .reshape((self.receive.target_size,) + (1,) * (values.ndim - 1))
        )
        # 1-to-1 copies require exact equality (row_factors == 0); merges bound
        # roundoff strictly from the contributors to that target row and component.
        row_tolerance = 4 * row_factors * eps * abs_image
        exact = jnp.abs(staged - image) <= row_tolerance
        finite = jnp.all(jnp.isfinite(image)) & jnp.all(jnp.isfinite(staged))
        # Both sums carry at most (rows - 1) eps sum|v| recursive-summation error.
        tolerance = 2 * values.shape[0] * eps * jnp.sum(jnp.abs(values), axis=0)
        return CompositionTransport(
            "ownership-migration",
            (source.entry_id,),
            (target,),
            source_structure_ids=(self.source.distribution_id,),
            route_id=self.transition_id,
            successful=finite & jnp.all(exact),
            source_content=jnp.sum(values, axis=0),
            target_content=jnp.sum(staged, axis=0),
            content_tolerance=tolerance,
        )


def prepare_distribution_transition(
    source: MeshDistribution,
    target_part: MeshPart,
    lineage: MeshLineage,
    /,
    *,
    policy: MeshPartitionPolicy,
    cell_weights: ArrayLike | None = None,
    ownership: ArrayLike | None = None,
) -> MeshDistributionTransition:
    """Carry ownership through ``lineage`` onto ``target_part`` and rebuild ghosts.

    Refined and preserved cells inherit their parent's owner, merged cells the
    majority owner, and created cells the majority owner of owned neighbors.
    If that ownership exceeds ``policy.maximum_imbalance`` (or leaves a part
    empty) the target is repartitioned by ``policy`` and parts are renamed to
    the source ranks they overlap most, minimizing migration. The PROVIDER
    route takes target ``ownership`` as supplied.
    """
    if not isinstance(policy, MeshPartitionPolicy):
        raise TypeError("policy must be MeshPartitionPolicy.")
    if ownership is not None and policy.kind is not MeshPartitionKind.PROVIDER:
        raise ValueError("Supplied ownership requires the PROVIDER partition route.")
    routes = _lineage_routes(source, target_part, lineage)
    if policy.part_count != source.partition.part_count:
        raise ValueError("Distribution transitions keep the source part count.")
    weights = _cell_weights(cell_weights, _native_cell_ids(target_part).size)
    owner, rebalanced, provenance, feasible = _transition_owners(
        source, target_part, routes, weights, policy, ownership
    )
    target = MeshDistribution(
        target_part,
        CellPartition(owner, policy.part_count),
        halo_width=policy.halo_width,
        cell_weights=weights,
        partition_kind=policy.kind,
        partition_provenance=provenance,
        partition_feasible=feasible,
    )
    return MeshDistributionTransition(
        source, target, routes[0], routes[1], lineage, rebalanced=rebalanced
    )
