#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from fractions import Fraction
from numbers import Integral
from typing import Any, final, NamedTuple, TYPE_CHECKING, TypedDict

import equinox as eqx
import numpy as np
from jax.typing import ArrayLike

from ...._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ...._strict import StrictModule
from ...._trainable import NonTrainableState
from ....discretization._cell_mesh import CellMesh
from ....discretization._periodic_topology import PeriodicMeshTopology
from ....geometry._source_identity import _numeric_entity_ids
from ....typing import checked
from ..._periodic import PeriodicPointOrbits


if TYPE_CHECKING:
    from ....lifecycle import Composition, CompositionEntry
    from ..._distribution import ShardedOwnerDirectoryWitness


type _OwnerLocalPeriodicFaceKey = tuple[tuple[int, tuple[int, ...]], ...]


type _OwnerLocalPeriodicFaceRow = tuple[tuple[_OwnerLocalPeriodicFaceKey, int], ...]


type _OwnerLocalPeriodicFaceRows = tuple[_OwnerLocalPeriodicFaceRow, ...]


class _PeriodicGraphVertexCoordinateAncestryPayload(TypedDict):
    source_entity_set_id: str
    preserves_constants: bool
    source_ids: list[int]
    weight_bits: list[int]
    exact_weights: list[list[int]]
    exact_offsets: list[list[int]]


class _PeriodicGraphVertexPayload(TypedDict):
    vertex_id: int
    coordinate_bits: list[int]
    exact_coordinates: list[list[int]]
    source_id: int
    owner_rank: int
    absolute_winding: list[int]
    representative_id: int
    quotient_winding: list[int]
    coordinate_ancestry: _PeriodicGraphVertexCoordinateAncestryPayload | None


class _PeriodicGraphCellPayload(TypedDict):
    cell_id: int
    source_owner: int
    target_owner: int
    vertices: list[_PeriodicGraphVertexPayload]
    cell_vertex_shifts: list[list[int]]
    key_source_ids: list[int]
    key_relative_windings: list[list[int]]
    cell_winding: list[int]
    measure: list[int]
    support_lower_bits: list[int]
    support_upper_bits: list[int]
    neighbors: list[int]
    neighbor_owners: list[int]
    neighbor_weights: list[int]


class _PeriodicGraphSourcePointPayload(TypedDict):
    point_id: int
    owner_rank: int
    coordinate_bits: list[int]


class _PeriodicGraphMigrationPayload(TypedDict):
    cells: list[_PeriodicGraphCellPayload]
    source_points: list[_PeriodicGraphSourcePointPayload]


class _PeriodicHaloCellPayload(TypedDict):
    cell: _PeriodicGraphCellPayload
    source_points: list[_PeriodicGraphSourcePointPayload]


class _OwnerLocalPeriodicMeshAuthority(NamedTuple):
    face_coverage_id: str
    local_cell_faces: _OwnerLocalPeriodicFaceRows
    owned_cell_rows: np.ndarray
    topology_id: str
    geometry_id: str
    periodic_topology_id: str
    part_id: str
    owner_directory: ShardedOwnerDirectoryWitness
    exact_volume: Fraction
    expected_volume: Fraction


class _OwnerLocalPeriodicSuccessorAuthority(NamedTuple):
    source_entry: CompositionEntry
    source_composition: Composition
    mesh_authority: _OwnerLocalPeriodicMeshAuthority
    part_authority: CompositionEntry
    bound_witness: ShardedOwnerDirectoryWitness
    accepted_composition: Composition


class _OwnerLocalPeriodicSourceRefresh(NamedTuple):
    source_entry: CompositionEntry
    source_composition: Composition
    source_content_id: str
    candidate: dict[str, Any]
    final_source: NativePeriodicSource
    mesh_data: dict[str, Any]
    exact_root_coordinates: tuple[tuple[int, tuple[Fraction, ...]], ...]


@final
class NativePeriodicSource(StrictModule, NonTrainableState):
    """Bind periodic sites or a represented quotient mesh to owned source scopes."""

    domain: PeriodicPointOrbits | CellMesh
    point_owner_ranks: np.ndarray | None
    site_weights: np.ndarray | None
    cell_regions: np.ndarray | None
    source_id: str = eqx.field(static=True)
    source_revision: str = eqx.field(static=True)
    binding_id: str = eqx.field(static=True)
    ambient_dimension: int = eqx.field(static=True)
    scope_entity_id_banks: tuple[np.ndarray, ...]
    scope_entity_key_banks: tuple[tuple[tuple[str, tuple[str, ...]], ...], ...] = (
        eqx.field(static=True)
    )
    scope_entity_set_ids: tuple[str, ...] = eqx.field(static=True)

    @checked
    def __init__(
        self,
        domain: PeriodicPointOrbits | CellMesh,
        source_id: str,
        source_revision: str,
        /,
        *,
        cell_regions: ArrayLike | None = None,
        site_weights: ArrayLike | None = None,
        point_owner_ranks: ArrayLike | None = None,
    ) -> None:
        source = str(source_id).strip()
        revision = str(source_revision).strip()
        if not source or not revision:
            raise ValueError(
                "source_id and source_revision must be non-empty physical source identities."
            )
        dimension_banks: list[np.ndarray] = [
            np.empty((0,), dtype=np.int64) for _ in range(4)
        ]
        key_banks: list[tuple[tuple[str, tuple[str, ...]], ...]] = [() for _ in range(4)]
        set_ids: list[str] = ["" for _ in range(4)]
        point_owners = None
        match domain:
            case PeriodicPointOrbits():
                dimension = domain.cell.ambient_dimension
                weights = None
                if site_weights is not None:
                    raw_weights = np.asarray(site_weights)
                    if (
                        raw_weights.shape != (np.asarray(domain.point_ids).size,)
                        or raw_weights.dtype.kind not in "iuf"
                    ):
                        raise ValueError(
                            "site_weights must be one signed finite real per authored periodic point ID."
                        )
                    weights = np.array(raw_weights, dtype=np.float64, copy=True)
                    if not np.all(np.isfinite(weights)):
                        raise ValueError("site_weights must be finite.")
                    weights.setflags(write=False)
                if point_owner_ranks is not None:
                    raw_owners = np.asarray(point_owner_ranks)
                    if (
                        raw_owners.shape != np.asarray(domain.point_ids).shape
                        or raw_owners.dtype.kind not in "iu"
                        or np.any(raw_owners < 0)
                        or np.any(raw_owners > np.iinfo(np.int32).max)
                    ):
                        raise ValueError(
                            "point_owner_ranks must be one nonnegative group rank per local authored site."
                        )
                    point_owners = np.array(raw_owners, dtype=np.int32, copy=True)
                    point_owners.setflags(write=False)
                if cell_regions is not None:
                    raise ValueError(
                        "Periodic point orbits have no authored material-region table."
                    )
                regions = None
                domain_id = domain.orbits_id
                point_ids = np.sort(np.asarray(domain.point_ids, dtype=np.int64))
                dimension_banks[0] = np.array(point_ids, copy=True)
                key_banks[0] = tuple(
                    (
                        f"periodic-point:{domain.cell.cell_id}:{int(point_id)}",
                        (),
                    )
                    for point_id in point_ids.tolist()
                )
                set_ids[0] = domain.orbits_id
                fundamental_id = _numeric_entity_ids(
                    "periodic-fundamental-domain",
                    (domain.cell.cell_id,),
                    ((),),
                )
                dimension_banks[dimension] = np.asarray(fundamental_id, dtype=np.int64)
                key_banks[dimension] = ((domain.cell.cell_id, ()),)
                set_ids[dimension] = domain.cell.cell_id
            case CellMesh():
                if site_weights is not None:
                    raise ValueError(
                        "site_weights require an authored PeriodicPointOrbits source, not a represented CellMesh."
                    )
                if point_owner_ranks is not None:
                    raise ValueError(
                        "point_owner_ranks apply only to owner-local periodic point sources."
                    )
                weights = None
                periodic = domain.periodic_topology
                if not isinstance(periodic, PeriodicMeshTopology):
                    raise ValueError(
                        "A represented periodic source must carry PeriodicMeshTopology."
                    )
                periodic.require_lifted(
                    domain.topology, domain.topology_id, domain.blocks
                )
                periodic.require_coordinates(domain.coordinates)
                dimension = domain.ambient_dimension
                count = sum(block.cell_count for block in domain.blocks)
                if cell_regions is None:
                    regions = None
                else:
                    raw_regions = np.asarray(cell_regions)
                    if (
                        raw_regions.shape != (count,)
                        or raw_regions.dtype.kind not in "iu"
                    ):
                        raise ValueError(
                            "cell_regions must be one integer material ID per represented cell."
                        )
                    if raw_regions.size and (
                        np.any(raw_regions < 0)
                        or np.any(raw_regions > np.iinfo(np.int32).max)
                    ):
                        raise ValueError(
                            "cell_regions must fit nonnegative int32 material IDs."
                        )
                    regions = np.array(raw_regions, dtype=np.int32, copy=True)
                domain_id = canonical_fingerprint(
                    {
                        "kind": "represented-periodic-mesh-source",
                        "mesh_id": domain.mesh_id,
                        "numeric_version": domain.numeric_version,
                        "mesh_topology": domain.topology_id,
                        "coordinates": array_tree_fingerprint(domain.coordinates),
                        "periodic_topology": periodic.periodic_topology_id,
                    }
                )
                for entity_dimension in range(4):
                    if entity_dimension <= domain.topological_dimension:
                        entity_set = domain.entity_set(entity_dimension)
                        identifiers = np.sort(
                            np.asarray(entity_set.entity_ids, dtype=np.int64)
                        )
                        dimension_banks[entity_dimension] = np.array(
                            identifiers, copy=True
                        )
                        key_banks[entity_dimension] = tuple(
                            (
                                f"mesh:{domain.mesh_id}:d{entity_dimension}:id:{int(identifier)}",
                                (),
                            )
                            for identifier in identifiers.tolist()
                        )
                        set_ids[entity_dimension] = entity_set.entity_set_id
                    else:
                        set_ids[entity_dimension] = canonical_fingerprint(
                            {
                                "kind": "empty-periodic-mesh-source-scope",
                                "mesh_id": domain.mesh_id,
                                "numeric_version": domain.numeric_version,
                                "dimension": entity_dimension,
                            }
                        )
            case _:
                raise TypeError("domain must be PeriodicPointOrbits or CellMesh.")

        for entity_dimension in range(4):
            identifiers = np.asarray(dimension_banks[entity_dimension], dtype=np.int64)
            if identifiers.ndim != 1 or np.any(identifiers < 0):
                raise ValueError(
                    "Periodic source scope IDs must be nonnegative integer vectors."
                )
            if np.unique(identifiers).size != identifiers.size:
                raise ValueError(
                    "Periodic source scope IDs must be unique within each dimension."
                )
            if len(key_banks[entity_dimension]) != identifiers.size:
                raise ValueError(
                    "Periodic source key banks must align with their scope IDs."
                )
            identifiers.setflags(write=False)
            dimension_banks[entity_dimension] = identifiers
            if not set_ids[entity_dimension]:
                set_ids[entity_dimension] = canonical_fingerprint(
                    {
                        "kind": "empty-periodic-source-scope",
                        "source": (source, revision),
                        "domain": domain_id,
                        "dimension": entity_dimension,
                    }
                )

        if regions is not None:
            regions = np.ascontiguousarray(regions, dtype=np.int32)
            regions.flags.writeable = False
        self.domain = domain
        self.site_weights = weights
        self.point_owner_ranks = point_owners
        self.cell_regions = regions
        self.source_id = source
        self.source_revision = revision
        self.ambient_dimension = dimension
        self.scope_entity_id_banks = tuple(dimension_banks)
        self.scope_entity_key_banks = tuple(key_banks)
        self.scope_entity_set_ids = tuple(set_ids)
        site_weight_identity = None
        point_owner_identity = None
        if isinstance(domain, PeriodicPointOrbits):
            site_order = np.argsort(
                np.asarray(domain.point_ids, dtype=np.int64), kind="stable"
            )
            site_weight_identity = (
                None if weights is None else array_tree_fingerprint(weights[site_order])
            )
            point_owner_identity = (
                None
                if point_owners is None
                else array_tree_fingerprint(point_owners[site_order])
            )
        self.binding_id = canonical_fingerprint(
            {
                "kind": "native-periodic-source",
                "source_id": source,
                "source_revision": revision,
                "domain": domain_id,
                "scope_ids": tuple(
                    array_tree_fingerprint(values)
                    for values in self.scope_entity_id_banks
                ),
                "scope_keys": self.scope_entity_key_banks,
                "scope_sets": self.scope_entity_set_ids,
                "cell_regions": None
                if regions is None
                else array_tree_fingerprint(regions),
                "site_weights": site_weight_identity,
                "point_owner_ranks": point_owner_identity,
            }
        )

    def scope_entity_ids(self, dimension: int, /) -> np.ndarray:
        if isinstance(dimension, (bool, np.bool_)) or not isinstance(dimension, Integral):
            raise TypeError("dimension must be one integer source dimension.")
        index = int(dimension)
        if not 0 <= index < 4:
            raise ValueError("Periodic source dimensions must lie in 0..3.")
        return self.scope_entity_id_banks[index]

    def scope_entity_set_id(self, dimension: int, /) -> str:
        if isinstance(dimension, (bool, np.bool_)) or not isinstance(dimension, Integral):
            raise TypeError("dimension must be one integer source dimension.")
        index = int(dimension)
        if not 0 <= index < 4:
            raise ValueError("Periodic source dimensions must lie in 0..3.")
        return self.scope_entity_set_ids[index]

    def source_entity_key_for_scope(
        self, dimension: int, entity_id: int, /
    ) -> tuple[str, tuple[str, ...]]:
        if isinstance(dimension, (bool, np.bool_)) or not isinstance(dimension, Integral):
            raise TypeError("dimension must be one integer source dimension.")
        index = int(dimension)
        if not 0 <= index < 4:
            raise ValueError("Periodic source dimensions must lie in 0..3.")
        if isinstance(entity_id, (bool, np.bool_)) or not isinstance(entity_id, Integral):
            raise TypeError("entity_id must be one stable integer scope ID.")
        identifiers = self.scope_entity_id_banks[index]
        position = int(np.searchsorted(identifiers, int(entity_id)))
        if position >= identifiers.size or int(identifiers[position]) != int(entity_id):
            raise ValueError("entity_id is absent from this periodic source dimension.")
        return self.scope_entity_key_banks[index][position]

    def validate_restored(self, /) -> None:
        rebuilt = NativePeriodicSource(
            self.domain,
            self.source_id,
            self.source_revision,
            cell_regions=(
                None
                if isinstance(self.domain, PeriodicPointOrbits)
                else self.cell_regions
            ),
            site_weights=(
                self.site_weights
                if isinstance(self.domain, PeriodicPointOrbits)
                else None
            ),
            point_owner_ranks=(
                self.point_owner_ranks
                if isinstance(self.domain, PeriodicPointOrbits)
                else None
            ),
        )
        if (
            rebuilt.binding_id != self.binding_id
            or (rebuilt.cell_regions is None) != (self.cell_regions is None)
            or (
                rebuilt.cell_regions is not None
                and self.cell_regions is not None
                and not np.array_equal(rebuilt.cell_regions, self.cell_regions)
            )
            or (rebuilt.site_weights is None) != (self.site_weights is None)
            or (
                rebuilt.site_weights is not None
                and self.site_weights is not None
                and not np.array_equal(rebuilt.site_weights, self.site_weights)
            )
        ):
            raise ValueError("Stored native periodic source binding changed.")

    @classmethod
    @checked
    def from_stored_fields(
        cls: type[NativePeriodicSource],
        value: NativePeriodicSource,
        /,
    ) -> NativePeriodicSource:
        """Rebuild periodic source scopes and validate their immutable identity."""
        if type(value) is not cls:
            raise TypeError("value must be NativePeriodicSource.")
        if isinstance(value.domain, PeriodicPointOrbits):
            domain = PeriodicPointOrbits.from_stored_fields(value.domain)
            renewed = cls(
                domain,
                value.source_id,
                value.source_revision,
                site_weights=value.site_weights,
                point_owner_ranks=value.point_owner_ranks,
            )
        elif isinstance(value.domain, CellMesh):
            renewed = cls(
                value.domain,
                value.source_id,
                value.source_revision,
                cell_regions=value.cell_regions,
            )
        else:
            raise TypeError("Stored native periodic source has an unsupported domain.")
        if renewed.binding_id != value.binding_id:
            raise ValueError(
                "Rebuilt native periodic source changed its binding identity."
            )
        renewed.validate_restored()
        return renewed
