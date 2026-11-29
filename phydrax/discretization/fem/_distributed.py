#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...linalg import AbstractLinearOperator, ConstraintMap
from ...typing import checked
from .._partition import (
    CellAdjacency,
    CellPartition,
    CellPartitionHalo,
    inherit_cell_owners,
    padded_part_table,
)
from ._generic import FiniteElementDiscretization, FiniteElementDofMap
from ._hp import FiniteElementHPLineage
from ._hp_runtime import FiniteElementHPEpoch
from ._mortar import FiniteElementMortarPlan


def _all_orientation_actions_full_rank(
    transform_array: np.ndarray, expected_rank: int, /
) -> bool:
    """Verify full rank across all cell orientation matrices in one batched SVD."""
    if transform_array.shape[0] == 0 or expected_rank == 0:
        return True
    singular_values = np.linalg.svd(transform_array, compute_uv=False)
    tolerance = (
        singular_values.max(axis=-1, keepdims=True)
        * expected_rank
        * np.finfo(singular_values.dtype).eps
    )
    return bool(
        np.all(np.count_nonzero(singular_values > tolerance, axis=-1) == expected_rank)
    )


@final
class FiniteElementDofOwnership(StrictModule, NonTrainableState):
    """Semantic DOF identities and owner ranks for one accepted FE shard."""

    dof_keys: Array
    owner_ranks: Array
    field_layout_id: str = eqx.field(static=True)
    identity_id: str = eqx.field(static=True)
    orientation_action_id: str = eqx.field(static=True)
    distribution_id: str = eqx.field(static=True)
    topology_id: str = eqx.field(static=True)
    geometry_id: str = eqx.field(static=True)
    local_rank: int = eqx.field(static=True)
    part_count: int = eqx.field(static=True)
    ownership_id: str = eqx.field(static=True)

    def __init__(
        self,
        dof_keys: ArrayLike,
        owner_ranks: ArrayLike,
        /,
        *,
        field_layout_id: str,
        identity_id: str,
        orientation_action_id: str,
        distribution_id: str,
        topology_id: str,
        geometry_id: str,
        local_rank: int,
        part_count: int,
    ) -> None:
        keys = np.asarray(dof_keys)
        owners = np.asarray(owner_ranks)
        identities = (
            field_layout_id,
            identity_id,
            orientation_action_id,
            distribution_id,
            topology_id,
            geometry_id,
        )
        if (
            keys.dtype != np.dtype(np.int64)
            or keys.ndim != 2
            or keys.shape[1] != 3
            or np.any(keys < 0)
            or np.unique(keys, axis=0).shape[0] != keys.shape[0]
            or owners.shape != (keys.shape[0],)
            or not np.issubdtype(owners.dtype, np.integer)
            or isinstance(local_rank, (bool, np.bool_))
            or not isinstance(local_rank, (int, np.integer))
            or isinstance(part_count, (bool, np.bool_))
            or not isinstance(part_count, (int, np.integer))
            or int(part_count) <= 0
            or not 0 <= int(local_rank) < int(part_count)
            or (owners.size and np.any(owners != int(local_rank)))
            or any(not isinstance(value, str) or not value for value in identities)
        ):
            raise ValueError("Finite-element DOF ownership metadata is malformed.")
        rank = int(local_rank)
        parts = int(part_count)
        owner_values = owners.astype(np.int32, copy=False)
        self.dof_keys = jnp.asarray(keys)
        self.owner_ranks = jnp.asarray(owner_values)
        self.field_layout_id = field_layout_id
        self.identity_id = identity_id
        self.orientation_action_id = orientation_action_id
        self.distribution_id = distribution_id
        self.topology_id = topology_id
        self.geometry_id = geometry_id
        self.local_rank = rank
        self.part_count = parts
        self.ownership_id = canonical_fingerprint(
            {
                "kind": "finite-element-dof-ownership",
                "keys": array_tree_fingerprint(keys),
                "owners": array_tree_fingerprint(owner_values),
                "field_layout": field_layout_id,
                "identity": identity_id,
                "orientation_action": orientation_action_id,
                "distribution": distribution_id,
                "topology": topology_id,
                "geometry": geometry_id,
                "local_rank": rank,
                "part_count": parts,
            }
        )

    @classmethod
    def from_stored_fields(
        cls,
        value: FiniteElementDofOwnership,
        /,
    ) -> FiniteElementDofOwnership:
        if type(value) is not cls:
            raise TypeError("Stored FE ownership must be FiniteElementDofOwnership.")
        rebuilt = cls(
            value.dof_keys,
            value.owner_ranks,
            field_layout_id=value.field_layout_id,
            identity_id=value.identity_id,
            orientation_action_id=value.orientation_action_id,
            distribution_id=value.distribution_id,
            topology_id=value.topology_id,
            geometry_id=value.geometry_id,
            local_rank=value.local_rank,
            part_count=value.part_count,
        )
        if rebuilt.ownership_id != value.ownership_id:
            raise ValueError("Stored FE ownership changed its canonical identity.")
        return rebuilt


@final
class FiniteElementDofIdentityPlan(StrictModule, NonTrainableState):
    """Canonical keys and owner ranks for every row in one local FE map."""

    dof_keys: Array
    owner_ranks: Array
    cell_ids: Array
    cell_owner_ranks: Array
    vertex_ids: Array
    vertex_owner_ranks: Array
    field_layout_id: str = eqx.field(static=True)
    identity_id: str = eqx.field(static=True)
    orientation_action_id: str = eqx.field(static=True)
    distribution_id: str = eqx.field(static=True)
    topology_id: str = eqx.field(static=True)
    geometry_id: str = eqx.field(static=True)
    dof_map_id: str = eqx.field(static=True)
    local_rank: int = eqx.field(static=True)
    part_count: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        dof_keys: ArrayLike,
        owner_ranks: ArrayLike,
        /,
        *,
        field_layout_id: str,
        identity_id: str,
        orientation_action_id: str,
        distribution_id: str,
        topology_id: str,
        geometry_id: str,
        dof_map_id: str,
        local_rank: int,
        part_count: int,
        cell_ids: ArrayLike,
        cell_owner_ranks: ArrayLike,
        vertex_ids: ArrayLike,
        vertex_owner_ranks: ArrayLike,
    ) -> None:
        keys = np.asarray(dof_keys)
        owners = np.asarray(owner_ranks)
        cells = np.asarray(cell_ids)
        cell_owners = np.asarray(cell_owner_ranks)
        vertices = np.asarray(vertex_ids)
        vertex_owners = np.asarray(vertex_owner_ranks)
        identities = (
            field_layout_id,
            identity_id,
            orientation_action_id,
            distribution_id,
            topology_id,
            geometry_id,
            dof_map_id,
        )
        if (
            keys.dtype != np.dtype(np.int64)
            or keys.ndim != 2
            or keys.shape[1] != 3
            or np.any(keys < 0)
            or np.unique(keys, axis=0).shape[0] != keys.shape[0]
            or owners.shape != (keys.shape[0],)
            or not np.issubdtype(owners.dtype, np.integer)
            or cells.dtype.kind not in "iu"
            or cells.ndim != 1
            or cell_owners.shape != cells.shape
            or not np.issubdtype(cell_owners.dtype, np.integer)
            or vertices.dtype.kind not in "iu"
            or vertices.ndim != 1
            or vertex_owners.shape != vertices.shape
            or not np.issubdtype(vertex_owners.dtype, np.integer)
            or np.unique(cells).size != cells.size
            or np.unique(vertices).size != vertices.size
            or (cells.size and np.any(cells < 0))
            or (
                cells.dtype.kind == "u"
                and cells.size
                and int(np.max(cells)) > np.iinfo(np.int64).max
            )
            or (vertices.size and np.any(vertices < 0))
            or (
                vertices.dtype.kind == "u"
                and vertices.size
                and int(np.max(vertices)) > np.iinfo(np.int64).max
            )
            or isinstance(local_rank, (bool, np.bool_))
            or not isinstance(local_rank, (int, np.integer))
            or isinstance(part_count, (bool, np.bool_))
            or not isinstance(part_count, (int, np.integer))
            or int(part_count) <= 0
            or not 0 <= int(local_rank) < int(part_count)
            or (owners.size and (np.any(owners < 0) or np.any(owners >= part_count)))
            or (
                cell_owners.size
                and (np.any(cell_owners < 0) or np.any(cell_owners >= part_count))
            )
            or (
                vertex_owners.size
                and (np.any(vertex_owners < 0) or np.any(vertex_owners >= part_count))
            )
            or any(not isinstance(value, str) or not value for value in identities)
        ):
            raise ValueError("Finite-element DOF identity plan is malformed.")
        owner_values = owners.astype(np.int32, copy=False)
        cell_values = cells.astype(np.int64, copy=False)
        cell_owner_values = cell_owners.astype(np.int32, copy=False)
        vertex_values = vertices.astype(np.int64, copy=False)
        vertex_owner_values = vertex_owners.astype(np.int32, copy=False)
        rank = int(local_rank)
        parts = int(part_count)
        self.dof_keys = jnp.asarray(keys)
        self.owner_ranks = jnp.asarray(owner_values)
        self.cell_ids = jnp.asarray(cell_values)
        self.cell_owner_ranks = jnp.asarray(cell_owner_values)
        self.vertex_ids = jnp.asarray(vertex_values)
        self.vertex_owner_ranks = jnp.asarray(vertex_owner_values)
        self.field_layout_id = field_layout_id
        self.identity_id = identity_id
        self.orientation_action_id = orientation_action_id
        self.distribution_id = distribution_id
        self.topology_id = topology_id
        self.geometry_id = geometry_id
        self.dof_map_id = dof_map_id
        self.local_rank = rank
        self.part_count = parts
        self.plan_id = canonical_fingerprint(
            {
                "kind": "finite-element-dof-identity-plan",
                "keys": array_tree_fingerprint(keys),
                "owners": array_tree_fingerprint(owner_values),
                "cells": array_tree_fingerprint(cell_values),
                "cell_owners": array_tree_fingerprint(cell_owner_values),
                "vertices": array_tree_fingerprint(vertex_values),
                "vertex_owners": array_tree_fingerprint(vertex_owner_values),
                "field_layout": field_layout_id,
                "identity": identity_id,
                "orientation_action": orientation_action_id,
                "distribution": distribution_id,
                "topology": topology_id,
                "geometry": geometry_id,
                "dof_map": dof_map_id,
                "local_rank": rank,
                "part_count": parts,
            }
        )

    @property
    def owned_local_indices(self) -> Array:
        return jnp.asarray(
            np.flatnonzero(np.asarray(self.owner_ranks) == self.local_rank),
            dtype=jnp.int32,
        )

    def ownership(self, /) -> FiniteElementDofOwnership:
        rows = np.flatnonzero(np.asarray(self.owner_ranks) == self.local_rank)
        return FiniteElementDofOwnership(
            np.asarray(self.dof_keys)[rows],
            np.full((rows.size,), self.local_rank, dtype=np.int32),
            field_layout_id=self.field_layout_id,
            identity_id=self.identity_id,
            orientation_action_id=self.orientation_action_id,
            distribution_id=self.distribution_id,
            topology_id=self.topology_id,
            geometry_id=self.geometry_id,
            local_rank=self.local_rank,
            part_count=self.part_count,
        )

    def shard_values(
        self, values: ArrayLike, /
    ) -> tuple[Array, FiniteElementDofOwnership]:
        """Select owner rows from this local FE coordinate vector."""
        array = jnp.asarray(values)
        if array.ndim == 0 or array.shape[0] != self.dof_keys.shape[0]:
            raise ValueError("FE values do not match the identity plan's local rows.")
        return array[self.owned_local_indices], self.ownership()


def finite_element_dof_identity_plan(
    discretization: FiniteElementDiscretization,
    field_index: int,
    /,
    *,
    field_layout_id: str,
    distribution_id: str,
    topology_id: str,
    geometry_id: str,
    local_rank: int,
    part_count: int,
    cell_ids: ArrayLike,
    cell_owner_ranks: ArrayLike,
    vertex_ids: ArrayLike,
    vertex_owner_ranks: ArrayLike,
    periodic_quotient: bool = False,
    coordinate_spec: object | None = None,
) -> FiniteElementDofIdentityPlan:
    """Build stable FE keys from entity, cell, and canonical moment metadata."""
    if not isinstance(discretization, FiniteElementDiscretization):
        raise TypeError("discretization must be FiniteElementDiscretization.")
    if (
        isinstance(field_index, (bool, np.bool_))
        or not isinstance(field_index, (int, np.integer))
        or not 0 <= int(field_index) < len(discretization.dof_maps)
    ):
        raise ValueError("field_index is outside the local FE discretization.")
    if (
        isinstance(part_count, (bool, np.bool_))
        or not isinstance(part_count, (int, np.integer))
        or int(part_count) <= 0
        or isinstance(local_rank, (bool, np.bool_))
        or not isinstance(local_rank, (int, np.integer))
        or not 0 <= int(local_rank) < int(part_count)
        or not isinstance(periodic_quotient, (bool, np.bool_))
    ):
        raise ValueError("Owner-local FE rank and quotient declarations are invalid.")
    mesh = discretization.mesh
    if periodic_quotient:
        if mesh.periodic_topology is None:
            raise ValueError("Periodic quotient FE layouts require a periodic mesh.")
        return _periodic_finite_element_dof_identity_plan(
            discretization,
            int(field_index),
            field_layout_id=field_layout_id,
            distribution_id=distribution_id,
            topology_id=topology_id,
            geometry_id=geometry_id,
            local_rank=int(local_rank),
            part_count=int(part_count),
            cell_ids=cell_ids,
            cell_owner_ranks=cell_owner_ranks,
            vertex_ids=vertex_ids,
            vertex_owner_ranks=vertex_owner_ranks,
            coordinate_spec=coordinate_spec,
        )
    index = int(field_index)
    dof_map = discretization.dof_maps[index]
    elements = discretization.elements[index]
    cells = np.asarray(cell_ids)
    cell_owners = np.asarray(cell_owner_ranks)
    vertices = np.asarray(vertex_ids)
    vertex_owners = np.asarray(vertex_owner_ranks)
    if (
        cells.dtype.kind not in "iu"
        or cells.ndim != 1
        or (cells.size and np.any(cells < 0))
        or (
            cells.dtype.kind == "u"
            and cells.size
            and int(np.max(cells)) > np.iinfo(np.int64).max
        )
        or cell_owners.shape != cells.shape
        or not np.issubdtype(cell_owners.dtype, np.integer)
        or vertices.dtype.kind not in "iu"
        or vertices.ndim != 1
        or (vertices.size and np.any(vertices < 0))
        or (
            vertices.dtype.kind == "u"
            and vertices.size
            and int(np.max(vertices)) > np.iinfo(np.int64).max
        )
        or vertex_owners.shape != vertices.shape
        or not np.issubdtype(vertex_owners.dtype, np.integer)
        or np.unique(cells).size != cells.size
        or np.unique(vertices).size != vertices.size
        or (cell_owners.size and np.any((cell_owners < 0) | (cell_owners >= part_count)))
        or (
            vertex_owners.size
            and np.any((vertex_owners < 0) | (vertex_owners >= part_count))
        )
    ):
        raise ValueError("Owner-local FE entity ownership arrays are malformed.")
    cell_owner_by_id = {
        int(identifier): int(owner)
        for identifier, owner in zip(cells, cell_owners, strict=True)
    }
    vertex_owner_by_id = {
        int(identifier): int(owner)
        for identifier, owner in zip(vertices, vertex_owners, strict=True)
    }
    local_cell_ids = np.concatenate(
        tuple(np.asarray(block.global_ids, dtype=np.int64) for block in mesh.blocks)
    )
    local_vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    if not set(local_cell_ids.tolist()).issubset(cell_owner_by_id) or not set(
        local_vertex_ids.tolist()
    ).issubset(vertex_owner_by_id):
        raise ValueError("Local FE mesh rows lack explicit owner-directory entries.")
    if dof_map.global_dof_count > np.iinfo(np.int32).max:
        raise ValueError("Local FE DOF rows exceed supported route indices.")

    entity_vertices: list[tuple[tuple[int, ...], ...]] = [
        tuple((vertex,) for vertex in range(mesh.coordinates.shape[0]))
    ]
    for incidence in mesh.topology.incidences:
        relation = incidence.relation
        valid = np.asarray(relation.valid, dtype=np.bool_)
        lower = np.asarray(relation.source_indices, dtype=np.int64)[valid]
        upper = np.asarray(relation.target_indices, dtype=np.int64)[valid]
        rows = [
            set() for _ in range(mesh.topology.entity_sets[len(entity_vertices)].count)
        ]
        for source, target in zip(lower, upper, strict=True):
            rows[int(target)].update(entity_vertices[-1][int(source)])
        entity_vertices.append(tuple(tuple(sorted(row)) for row in rows))
    entity_lookups = tuple(
        {row: index for index, row in enumerate(level)} for level in entity_vertices
    )
    entity_ids = tuple(
        np.asarray(entity_set.entity_ids, dtype=np.int64)
        for entity_set in mesh.topology.entity_sets
    )
    if len(entity_ids) != mesh.topological_dimension + 1:
        raise ValueError("Owner-local FE topology lacks complete entity sets.")
    entity_vertex_ids = tuple(
        {
            int(entity_ids[dimension][row]): tuple(
                sorted(int(local_vertex_ids[vertex]) for vertex in support)
            )
            for row, support in enumerate(level)
        }
        for dimension, level in enumerate(entity_vertices)
    )
    grouped_rows: dict[tuple[int, int], set[int]] = {}
    orientation_actions: list[tuple[int, int, dict[str, Any]]] = []
    from .._reference_cell import reference_cell_topology

    for block_index, (block, element, routes, transforms) in enumerate(
        zip(
            mesh.blocks,
            elements,
            dof_map.cell_dofs,
            dof_map.cell_transforms,
            strict=True,
        )
    ):
        block_ids = np.asarray(block.global_ids, dtype=np.int64)
        block_vertices = np.asarray(block.vertices, dtype=np.int64).reshape(
            (block.cell_count, block.arity)
        )
        route_array = np.asarray(routes, dtype=np.int64)
        transform_array = np.asarray(transforms)
        if (
            route_array.shape != (block.cell_count, element.local_dof_count)
            or transform_array.shape
            != (block.cell_count, element.local_dof_count, element.local_dof_count)
            or not np.all(np.isfinite(transform_array))
        ):
            raise ValueError("FE DOF routes or orientation actions are malformed.")
        orientation_actions.extend(
            (
                int(cell_id),
                block_index,
                array_tree_fingerprint(transform_array[row]),
            )
            for row, cell_id in enumerate(block_ids)
        )
        if element.form_basis is not None and not _all_orientation_actions_full_rank(
            transform_array, element.local_dof_count
        ):
            raise ValueError("Form FE orientation action is singular.")
        match dof_map.association:
            case "vertex":
                if element.local_dof_count != block_vertices.shape[1]:
                    raise ValueError("Vertex FE rows do not match the cell vertices.")
                for cell_row, cell_vertices in enumerate(block_vertices):
                    for local_vertex, local_dofs in enumerate(element.entity_dofs[0]):
                        if len(local_dofs) != 1:
                            raise ValueError(
                                "H1 vertex identities require one nodal moment."
                            )
                        global_vertex = int(local_vertex_ids[cell_vertices[local_vertex]])
                        grouped_rows.setdefault((0, global_vertex), set()).add(
                            int(route_array[cell_row, local_dofs[0]])
                        )
            case "cell":
                cell_dofs = element.entity_dofs[mesh.topological_dimension][0]
                if len(cell_dofs) != element.local_dof_count:
                    raise ValueError("DG cell rows do not cover every basis moment.")
                for cell_row, cell_id in enumerate(block_ids):
                    grouped_rows.setdefault(
                        (mesh.topological_dimension, int(cell_id)), set()
                    ).update(
                        int(route_array[cell_row, local_dof]) for local_dof in cell_dofs
                    )
            case "entity" | "form_entity" | "edge":
                local_entities = (
                    element.form_basis.entity_vertices
                    if element.form_basis is not None
                    else reference_cell_topology(element.cell_kind).entities
                )
                if len(local_entities) != len(element.entity_dofs):
                    raise ValueError(
                        "Element entity moments do not match reference topology."
                    )
                for cell_row, cell_vertices in enumerate(block_vertices):
                    for dimension, faces in enumerate(local_entities):
                        if dimension >= len(entity_ids) or len(faces) != len(
                            element.entity_dofs[dimension]
                        ):
                            raise ValueError(
                                "Element entity moment rows are inconsistent."
                            )
                        for face, local_dofs in zip(
                            faces, element.entity_dofs[dimension], strict=True
                        ):
                            if not local_dofs:
                                continue
                            local_support = tuple(
                                sorted(
                                    int(cell_vertices[local_vertex])
                                    for local_vertex in face
                                )
                            )
                            try:
                                entity_row = entity_lookups[dimension][local_support]
                            except KeyError as error:
                                raise ValueError(
                                    "FE entity is absent from canonical topology."
                                ) from error
                            entity_id = int(entity_ids[dimension][entity_row])
                            grouped_rows.setdefault((dimension, entity_id), set()).update(
                                int(route_array[cell_row, local_dof])
                                for local_dof in local_dofs
                            )
            case other:
                raise NotImplementedError(
                    f"Owner-local FE identities do not support {other!r} association."
                )

    dof_keys = np.full((dof_map.global_dof_count, 3), -1, dtype=np.int64)
    owners = np.empty((dof_map.global_dof_count,), dtype=np.int32)
    for (dimension, entity_id), rows in grouped_rows.items():
        if dimension == mesh.topological_dimension and dof_map.association != "vertex":
            try:
                owner = cell_owner_by_id[entity_id]
            except KeyError as error:
                raise ValueError("FE cell DOF lacks an explicit cell owner.") from error
        else:
            support = entity_vertex_ids[dimension].get(entity_id)
            if not support:
                raise ValueError("FE entity identity has no canonical vertex support.")
            try:
                owner = vertex_owner_by_id[support[0]]
            except KeyError as error:
                raise ValueError("FE entity lacks an explicit vertex owner.") from error
        for moment, row in enumerate(sorted(rows)):
            if not 0 <= row < dof_map.global_dof_count or dof_keys[row, 0] >= 0:
                raise ValueError("FE DOF row has multiple semantic identities.")
            dof_keys[row] = (dimension, entity_id, moment)
            owners[row] = owner
    if np.any(dof_keys < 0):
        raise ValueError("Canonical FE DOF identity map left an unmapped row.")
    if np.unique(dof_keys, axis=0).shape[0] != dof_keys.shape[0]:
        raise ValueError("Canonical FE DOF keys are not unique.")
    identity_id = canonical_fingerprint(
        {
            "kind": "finite-element-dof-identity",
            "field_layout": field_layout_id,
            "topology": topology_id,
            "key_semantics": "entity-dimension-global-id-canonical-basis-moment",
            "elements": [element.element_id for element in elements],
            "form_bases": [
                None if element.form_basis is None else element.form_basis.basis_id
                for element in elements
            ],
            "association": dof_map.association,
        }
    )
    orientation_action_id = canonical_fingerprint(
        {
            "kind": "finite-element-dof-orientation-actions",
            "dof_map": dof_map.dof_map_id,
            "actions": orientation_actions,
        }
    )
    return FiniteElementDofIdentityPlan(
        dof_keys,
        owners,
        field_layout_id=field_layout_id,
        identity_id=identity_id,
        orientation_action_id=orientation_action_id,
        distribution_id=distribution_id,
        topology_id=topology_id,
        geometry_id=geometry_id,
        dof_map_id=dof_map.dof_map_id,
        local_rank=local_rank,
        part_count=part_count,
        cell_ids=cells,
        cell_owner_ranks=cell_owners,
        vertex_ids=vertices,
        vertex_owner_ranks=vertex_owners,
    )


def _periodic_finite_element_dof_identity_plan(
    discretization: FiniteElementDiscretization,
    field_index: int,
    /,
    *,
    field_layout_id: str,
    distribution_id: str,
    topology_id: str,
    geometry_id: str,
    local_rank: int,
    part_count: int,
    cell_ids: ArrayLike,
    cell_owner_ranks: ArrayLike,
    vertex_ids: ArrayLike,
    vertex_owner_ranks: ArrayLike,
    coordinate_spec: object | None,
) -> FiniteElementDofIdentityPlan:
    from ...meshing._periodic import periodic_entity_orbit_map
    from .._cell_geometry import CellGeometrySpec
    from ._de_rham import (
        _periodic_entity_coordinate_maps,
        FiniteElementDeRhamComplex,
    )
    from ._generic import _topology_vertex_sets

    mesh = discretization.mesh
    periodic = mesh.periodic_topology
    if periodic is None:
        raise ValueError("Periodic quotient FE identity requires PeriodicMeshTopology.")
    dof_map = discretization.dof_maps[field_index]
    elements = discretization.elements[field_index]
    if not all(element.form_basis is not None for element in elements):
        raise ValueError("Periodic quotient FE identities require canonical form bases.")
    basis = elements[0].form_basis
    if basis is None or any(
        element.form_basis is None or element.form_basis.basis_id != basis.basis_id
        for element in elements
    ):
        raise ValueError("Periodic quotient field requires one compatible form basis.")
    coordinate = (
        CellGeometrySpec.affine(mesh) if coordinate_spec is None else coordinate_spec
    )
    if not isinstance(coordinate, CellGeometrySpec):
        raise TypeError("coordinate_spec must be CellGeometrySpec for periodic FE.")
    complex_ = FiniteElementDeRhamComplex(
        mesh,
        family=basis.family,
        order=basis.order,
        twist=basis.twist,
        coordinate_spec=coordinate,
        coefficient_dtype=discretization.coefficient_dtype,
    )
    degree = int(basis.form_degree)
    complex_elements = complex_.discretization.elements[degree]
    if tuple(value.element_id for value in complex_elements) != tuple(
        value.element_id for value in elements
    ):
        raise ValueError("Periodic de Rham preparation changed the accepted form basis.")
    lift, collapse, orbit_map_ids, _ = _periodic_entity_coordinate_maps(complex_, degree)
    cells = np.asarray(cell_ids)
    cell_owners = np.asarray(cell_owner_ranks)
    vertices = np.asarray(vertex_ids)
    vertex_owners = np.asarray(vertex_owner_ranks)
    if (
        cells.dtype.kind not in "iu"
        or cells.ndim != 1
        or (cells.size and np.any(cells < 0))
        or (
            cells.dtype.kind == "u"
            and cells.size
            and int(np.max(cells)) > np.iinfo(np.int64).max
        )
        or cell_owners.shape != cells.shape
        or vertices.dtype.kind not in "iu"
        or vertices.ndim != 1
        or (vertices.size and np.any(vertices < 0))
        or (
            vertices.dtype.kind == "u"
            and vertices.size
            and int(np.max(vertices)) > np.iinfo(np.int64).max
        )
        or not np.issubdtype(cell_owners.dtype, np.integer)
        or not np.issubdtype(vertex_owners.dtype, np.integer)
        or vertex_owners.shape != vertices.shape
        or np.unique(cells).size != cells.size
        or np.unique(vertices).size != vertices.size
        or (cell_owners.size and np.any((cell_owners < 0) | (cell_owners >= part_count)))
        or (
            vertex_owners.size
            and np.any((vertex_owners < 0) | (vertex_owners >= part_count))
        )
    ):
        raise ValueError("Periodic FE owner directories are malformed.")
    cell_owner_by_id = {
        int(identifier): int(owner)
        for identifier, owner in zip(cells, cell_owners, strict=True)
    }
    vertex_owner_by_id = {
        int(identifier): int(owner)
        for identifier, owner in zip(vertices, vertex_owners, strict=True)
    }
    local_cell_ids = {
        int(value)
        for block in mesh.blocks
        for value in np.asarray(block.global_ids, dtype=np.int64)
    }
    local_vertex_ids = set(np.asarray(mesh.vertex_global_ids, dtype=np.int64).tolist())
    if not local_cell_ids.issubset(cell_owner_by_id) or not local_vertex_ids.issubset(
        vertex_owner_by_id
    ):
        raise ValueError("Periodic local FE rows lack explicit owner entries.")

    vertex_sets = _topology_vertex_sets(mesh)
    entity_lookups = tuple(
        {tuple(sorted(row)): index for index, row in enumerate(level)}
        for level in vertex_sets
    )
    orbit_maps = tuple(
        periodic_entity_orbit_map(mesh, dimension)
        for dimension in range(mesh.topological_dimension + 1)
    )
    quotient_ids = tuple(
        np.asarray(orbit.quotient_entity_ids, dtype=np.int64) for orbit in orbit_maps
    )
    quotient_widths = [
        np.full((identifiers.size,), -1, dtype=np.int64) for identifiers in quotient_ids
    ]
    lifted_to_quotient = tuple(
        np.asarray(orbit.lifted_to_quotient, dtype=np.int64) for orbit in orbit_maps
    )
    for block_index, (block, element, routes, transforms) in enumerate(
        zip(
            mesh.blocks,
            elements,
            dof_map.cell_dofs,
            dof_map.cell_transforms,
            strict=True,
        )
    ):
        basis_ = element.form_basis
        if basis_ is None:
            raise ValueError("Periodic FE element lost its form basis.")
        block_vertices = np.asarray(block.vertices, dtype=np.int64).reshape(
            (block.cell_count, block.arity)
        )
        route_array = np.asarray(routes, dtype=np.int64)
        transform_array = np.asarray(transforms)
        if (
            route_array.shape != (block.cell_count, element.local_dof_count)
            or transform_array.shape
            != (block.cell_count, element.local_dof_count, element.local_dof_count)
            or not np.all(np.isfinite(transform_array))
        ):
            raise ValueError(
                "Periodic FE local routes or orientation actions are invalid."
            )
        if not _all_orientation_actions_full_rank(
            transform_array, element.local_dof_count
        ):
            raise ValueError("Periodic FE full form orientation action is singular.")
        for cell_row, cell_vertices in enumerate(block_vertices):
            for dimension, (faces, dof_groups) in enumerate(
                zip(basis_.entity_vertices, element.entity_dofs, strict=True)
            ):
                for face, local_dofs in zip(faces, dof_groups, strict=True):
                    if not local_dofs:
                        continue
                    local_support = tuple(
                        sorted(int(cell_vertices[local_vertex]) for local_vertex in face)
                    )
                    try:
                        lifted_row = entity_lookups[dimension][local_support]
                    except KeyError as error:
                        raise ValueError(
                            "Periodic form entity is absent from lifted topology."
                        ) from error
                    quotient_row = int(lifted_to_quotient[dimension][lifted_row])
                    width = len(local_dofs)
                    previous = quotient_widths[dimension][quotient_row]
                    if previous not in (-1, width):
                        raise ValueError(
                            "Periodic images have different FE moment-space widths."
                        )
                    quotient_widths[dimension][quotient_row] = width
    quotient_topology = periodic.quotient
    quotient_vertex_sets: list[tuple[tuple[int, ...], ...]] = [
        tuple((row,) for row in range(quotient_topology.entity_sets[0].count))
    ]
    for incidence in quotient_topology.incidences:
        relation = incidence.relation
        valid = np.asarray(relation.valid, dtype=np.bool_)
        lower = np.asarray(relation.source_indices, dtype=np.int64)[valid]
        upper = np.asarray(relation.target_indices, dtype=np.int64)[valid]
        rows = [
            set()
            for _ in range(quotient_topology.entity_sets[len(quotient_vertex_sets)].count)
        ]
        for source, target in zip(lower, upper, strict=True):
            rows[int(target)].update(quotient_vertex_sets[-1][int(source)])
        quotient_vertex_sets.append(tuple(tuple(sorted(row)) for row in rows))
    quotient_vertex_ids = np.asarray(
        quotient_topology.entity_sets[0].entity_ids, dtype=np.int64
    )
    quotient_vertex_owner: dict[int, int] = {}
    for lifted_row, quotient_row in enumerate(lifted_to_quotient[0]):
        lifted_id = int(np.asarray(mesh.vertex_global_ids, dtype=np.int64)[lifted_row])
        quotient_id = int(quotient_ids[0][int(quotient_row)])
        owner = vertex_owner_by_id.get(lifted_id)
        if owner is None:
            continue
        previous = quotient_vertex_owner.get(quotient_id)
        if previous is not None and previous != owner:
            raise ValueError(
                "Periodic copies of one quotient vertex have different FE owners."
            )
        quotient_vertex_owner[quotient_id] = owner
    if len(quotient_vertex_ids) != len(quotient_ids[0]):
        raise ValueError("Periodic quotient vertex IDs disagree with orbit data.")
    for quotient_id in quotient_vertex_ids.tolist():
        if int(quotient_id) not in quotient_vertex_owner:
            raise ValueError(
                "Periodic quotient vertex lacks a local owner-directory row."
            )
    for level in quotient_widths:
        level[level < 0] = 0

    row_count = int(lift.source.size)
    if row_count != sum(int(np.sum(level)) for level in quotient_widths):
        raise ValueError("Periodic quotient moment rows differ from the exact FE lift.")
    keys = np.empty((row_count, 3), dtype=np.int64)
    owners = np.empty((row_count,), dtype=np.int32)
    offset = 0
    quotient_entity_owner_maps: list[dict[int, int]] = []
    for dimension, (ids, widths, supports) in enumerate(
        zip(quotient_ids, quotient_widths, quotient_vertex_sets, strict=True)
    ):
        owner_by_entity: dict[int, int] = {}
        for quotient_row, support_rows in enumerate(supports):
            if widths[quotient_row] == 0:
                continue
            support_ids = sorted(int(quotient_vertex_ids[row]) for row in support_rows)
            if not support_ids:
                raise ValueError("Periodic quotient entity has no vertex support.")
            owner_by_entity[int(ids[quotient_row])] = quotient_vertex_owner[
                support_ids[0]
            ]
        quotient_entity_owner_maps.append(owner_by_entity)
        for quotient_row, (entity_id, width) in enumerate(zip(ids, widths, strict=True)):
            count = int(width)
            if count == 0:
                continue
            keys[offset : offset + count, 0] = dimension
            keys[offset : offset + count, 1] = int(entity_id)
            keys[offset : offset + count, 2] = np.arange(count, dtype=np.int64)
            owners[offset : offset + count] = owner_by_entity[int(entity_id)]
            offset += count
    if offset != row_count or np.unique(keys, axis=0).shape[0] != row_count:
        raise ValueError("Periodic quotient FE keys are incomplete or ambiguous.")
    identity_id = canonical_fingerprint(
        {
            "kind": "finite-element-dof-identity",
            "field_layout": field_layout_id,
            "topology": topology_id,
            "key_semantics": "entity-dimension-global-id-canonical-basis-moment",
            "element": basis.basis_id,
            "form_basis": basis.basis_id,
            "periodic_quotient": True,
        }
    )
    cell_actions = tuple(
        (
            int(cell_id),
            block_index,
            array_tree_fingerprint(np.asarray(transform)),
        )
        for block_index, (block, transforms) in enumerate(
            zip(mesh.blocks, dof_map.cell_transforms, strict=True)
        )
        for cell_id, transform in zip(
            np.asarray(block.global_ids, dtype=np.int64),
            np.asarray(transforms),
            strict=True,
        )
    )
    orientation_action_id = canonical_fingerprint(
        {
            "kind": "finite-element-periodic-dof-orientation-actions",
            "dof_map": dof_map.dof_map_id,
            "lift": lift.operator_id,
            "collapse": collapse.operator_id,
            "orbit_maps": orbit_map_ids,
            "cell_actions": cell_actions,
        }
    )
    return FiniteElementDofIdentityPlan(
        keys,
        owners,
        field_layout_id=field_layout_id,
        identity_id=identity_id,
        orientation_action_id=orientation_action_id,
        distribution_id=distribution_id,
        topology_id=topology_id,
        geometry_id=geometry_id,
        dof_map_id=dof_map.dof_map_id,
        local_rank=local_rank,
        part_count=part_count,
        cell_ids=cells,
        cell_owner_ranks=cell_owners,
        vertex_ids=vertices,
        vertex_owner_ranks=vertex_owners,
    )


class PartitionedFiniteElementDofMap(StrictModule, NonTrainableState):
    """Owned/halo view of one FE coordinate map with stable global IDs."""

    dof_map: FiniteElementDofMap
    global_ids: Array
    owned_mask: Array
    halo_mask: Array
    multiplicity: Array
    partition_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        dof_map: FiniteElementDofMap,
        global_ids: ArrayLike,
        owned_mask: ArrayLike,
        /,
        *,
        multiplicity: ArrayLike | None = None,
        partition_id: str | None = None,
    ) -> None:
        identifiers = np.asarray(global_ids, dtype=np.int64)
        owned = np.asarray(owned_mask, dtype=np.bool_)
        if (
            identifiers.shape != (dof_map.global_dof_count,)
            or owned.shape != identifiers.shape
        ):
            raise ValueError("Distributed DOF IDs and ownership must match global DOFs.")
        if np.any(identifiers < 0) or np.unique(identifiers).size != identifiers.size:
            raise ValueError(
                "Distributed DOF global IDs must be unique and non-negative."
            )
        weights = (
            np.ones(identifiers.shape, dtype=np.float64)
            if multiplicity is None
            else np.asarray(multiplicity, dtype=np.float64)
        )
        if (
            weights.shape != identifiers.shape
            or np.any(~np.isfinite(weights))
            or np.any(weights <= 0.0)
        ):
            raise ValueError("DOF multiplicity must be positive and finite.")
        identifier = (
            canonical_fingerprint(
                {
                    "kind": "partitioned-finite-element-dof-map",
                    "dof_map": dof_map.dof_map_id,
                    "global_ids": array_tree_fingerprint(identifiers),
                    "owned": array_tree_fingerprint(owned),
                    "multiplicity": array_tree_fingerprint(weights),
                }
            )
            if partition_id is None
            else str(partition_id)
        )
        if not identifier:
            raise ValueError("partition_id must be non-empty.")
        self.dof_map = dof_map
        self.global_ids = jnp.asarray(identifiers)
        self.owned_mask = jnp.asarray(owned)
        self.halo_mask = jnp.asarray(~owned)
        self.multiplicity = jnp.asarray(weights)
        self.partition_id = identifier

    def global_inner(self, left: ArrayLike, right: ArrayLike, /) -> Array:
        """Return this partition's exactly-once contribution to the global pairing."""

        left_ = jnp.asarray(left)
        right_ = jnp.asarray(right)
        if left_.shape != right_.shape or left_.shape[0] != self.dof_map.global_dof_count:
            raise ValueError("Distributed inner-product arrays have invalid shape.")
        owned = self.owned_mask.reshape(self.owned_mask.shape + (1,) * (left_.ndim - 1))
        return jnp.sum(jnp.where(owned, jnp.conj(left_) * right_, 0.0))

    def replica_inner(self, left: ArrayLike, right: ArrayLike, /) -> Array:
        """Return a multiplicity-weighted contribution from every local replica."""

        left_ = jnp.asarray(left)
        right_ = jnp.asarray(right)
        if left_.shape != right_.shape or left_.shape[0] != self.dof_map.global_dof_count:
            raise ValueError("Distributed inner-product arrays have invalid shape.")
        weights = self.multiplicity.reshape(
            self.multiplicity.shape + (1,) * (left_.ndim - 1)
        )
        return jnp.sum(jnp.conj(left_) * right_ / weights)

    def pullback_global(
        self,
        local_dual: ArrayLike,
        /,
        *,
        halo_plan: FiniteElementHaloPlan | None = None,
    ) -> Array:
        """Sum replica duals, when supplied, then retain each global DOF once."""

        value = jnp.asarray(local_dual)
        if value.shape[0] != self.dof_map.global_dof_count:
            raise ValueError("Distributed dual array has invalid shape.")
        if halo_plan is not None:
            if not isinstance(halo_plan, FiniteElementHaloPlan):
                raise TypeError("halo_plan must be FiniteElementHaloPlan or None.")
            value = halo_plan.sum_contributions(value)
        owned = self.owned_mask.reshape(self.owned_mask.shape + (1,) * (value.ndim - 1))
        return jnp.where(owned, value, jnp.zeros((), dtype=value.dtype))


class FiniteElementHaloPlan(StrictModule, NonTrainableState):
    """Replica routes with fixed-order update, sum, average, and pullbacks."""

    replica_groups: Array
    valid: Array
    owner_columns: Array
    replica_count: int = eqx.field(static=True)
    reduction_semantics: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        replica_groups: ArrayLike,
        /,
        *,
        valid: ArrayLike | None = None,
        owner_columns: ArrayLike | None = None,
    ) -> None:
        groups = np.asarray(replica_groups, dtype=np.int32)
        if groups.ndim != 2 or groups.shape[0] == 0 or groups.shape[1] < 2:
            raise ValueError("replica_groups must have shape (groups, width >= 2).")
        valid_ = (
            np.ones(groups.shape, dtype=np.bool_)
            if valid is None
            else np.asarray(valid, dtype=np.bool_)
        )
        if (
            valid_.shape != groups.shape
            or np.any(groups[valid_] < 0)
            or np.any(np.sum(valid_, axis=1) < 2)
        ):
            raise ValueError("Halo routes or validity mask are invalid.")
        active = groups[valid_]
        if np.unique(active).size != active.size:
            raise ValueError("A replica index may occur in only one halo group.")
        owners = (
            np.argmax(valid_, axis=1).astype(np.int32)
            if owner_columns is None
            else np.asarray(owner_columns, dtype=np.int32)
        )
        if (
            owners.shape != (groups.shape[0],)
            or np.any(owners < 0)
            or np.any(owners >= groups.shape[1])
            or np.any(~valid_[np.arange(groups.shape[0]), owners])
        ):
            raise ValueError("Every halo group requires one valid owner column.")
        groups = np.where(valid_, groups, -1)
        self.replica_groups = jnp.asarray(groups)
        self.valid = jnp.asarray(valid_)
        self.owner_columns = jnp.asarray(owners)
        self.replica_count = int(np.max(active)) + 1
        self.reduction_semantics = "replica-columns-left-to-right"
        self.plan_id = canonical_fingerprint(
            {
                "kind": "finite-element-halo-plan",
                "groups": array_tree_fingerprint(groups),
                "valid": array_tree_fingerprint(valid_),
                "owners": array_tree_fingerprint(owners),
                "reduction": self.reduction_semantics,
            }
        )

    def _validate_values(self, values: ArrayLike, /) -> Array:
        value = jnp.asarray(values)
        if value.ndim == 0 or value.shape[0] < self.replica_count:
            raise ValueError("Halo values do not contain every planned replica.")
        return value

    def _ordered_total(self, value: Array, /) -> Array:
        safe = jnp.where(self.valid, self.replica_groups, 0)
        total = jnp.zeros(
            (self.replica_groups.shape[0],) + value.shape[1:],
            dtype=value.dtype,
        )
        for column in range(self.replica_groups.shape[1]):
            mask = self.valid[:, column].reshape(
                self.valid[:, column].shape + (1,) * (value.ndim - 1)
            )
            total = total + jnp.where(mask, value[safe[:, column]], 0.0)
        return total

    def _replace_group_values(self, value: Array, group_values: Array, /) -> Array:
        sentinel = value.shape[0]
        result = value
        for column in range(self.replica_groups.shape[1]):
            indices = jnp.where(
                self.valid[:, column], self.replica_groups[:, column], sentinel
            )
            result = result.at[indices].set(group_values, mode="drop")
        return result

    def sum_contributions(self, values: ArrayLike, /) -> Array:
        value = self._validate_values(values)
        return self._replace_group_values(value, self._ordered_total(value))

    def average_replicas(self, values: ArrayLike, /) -> Array:
        value = self._validate_values(values)
        count = jnp.sum(self.valid, axis=1).reshape(
            (self.valid.shape[0],) + (1,) * (value.ndim - 1)
        )
        return self._replace_group_values(value, self._ordered_total(value) / count)

    def update_replicas(
        self, values: ArrayLike, owner_column: int | None = None, /
    ) -> Array:
        value = self._validate_values(values)
        safe = jnp.where(self.valid, self.replica_groups, 0)
        owners = self.owner_columns
        if owner_column is not None:
            owner = int(owner_column)
            if owner < 0 or owner >= self.replica_groups.shape[1]:
                raise ValueError("owner_column is out of bounds.")
            owners = jnp.full(owners.shape, owner, dtype=owners.dtype)
            owners = eqx.error_if(
                owners,
                ~jnp.all(self.valid[:, owner]),
                "owner_column must be valid for every halo group.",
            )
        owner_values = value[safe[jnp.arange(safe.shape[0]), owners]]
        return self._replace_group_values(value, owner_values)

    def update_pullback(
        self, cotangent: ArrayLike, owner_column: int | None = None, /
    ) -> Array:
        """Apply the raw dual pullback of owner-to-replica halo update."""

        value = self._validate_values(cotangent)
        safe = jnp.where(self.valid, self.replica_groups, 0)
        owners = self.owner_columns
        if owner_column is not None:
            owner = int(owner_column)
            if owner < 0 or owner >= self.replica_groups.shape[1]:
                raise ValueError("owner_column is out of bounds.")
            owners = jnp.full(owners.shape, owner, dtype=owners.dtype)
            owners = eqx.error_if(
                owners,
                ~jnp.all(self.valid[:, owner]),
                "owner_column must be valid for every halo group.",
            )
        total = self._ordered_total(value)
        sentinel = value.shape[0]
        result = value
        zeros = jnp.zeros(
            (self.replica_groups.shape[0],) + value.shape[1:], dtype=value.dtype
        )
        for column in range(self.replica_groups.shape[1]):
            indices = jnp.where(
                self.valid[:, column], self.replica_groups[:, column], sentinel
            )
            result = result.at[indices].set(zeros, mode="drop")
        owner_indices = safe[jnp.arange(safe.shape[0]), owners]
        return result.at[owner_indices].add(total)

    def sum_pullback(self, cotangent: ArrayLike, /) -> Array:
        return self.sum_contributions(cotangent)

    def average_pullback(self, cotangent: ArrayLike, /) -> Array:
        return self.average_replicas(cotangent)


class DistributedFiniteElementConstraint(StrictModule, NonTrainableState):
    constraint: ConstraintMap
    partition_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        constraint: ConstraintMap,
        partition: PartitionedFiniteElementDofMap,
        /,
    ) -> None:
        if constraint.full_space.size != partition.dof_map.global_dof_count:
            raise ValueError("Constraint and distributed DOF dimensions do not match.")
        self.constraint = constraint
        self.partition_id = partition.partition_id


class FiniteElementPartitionCostEvidence(StrictModule, NonTrainableState):
    cell_costs: Array
    part_costs: Array
    imbalance_ratio: Array
    edge_cut: Array
    evidence_id: str = eqx.field(static=True)


class CostAwareFiniteElementPartition(StrictModule, NonTrainableState):
    partition: CellPartition
    evidence: FiniteElementPartitionCostEvidence
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        partition: CellPartition,
        evidence: FiniteElementPartitionCostEvidence,
        /,
    ) -> None:
        if not isinstance(partition, CellPartition) or not isinstance(
            evidence, FiniteElementPartitionCostEvidence
        ):
            raise TypeError("Cost-aware partition requires partition and evidence.")
        self.partition = partition
        self.evidence = evidence
        self.plan_id = canonical_fingerprint(
            {
                "kind": "cost-aware-finite-element-partition",
                "partition": partition.partition_id,
                "evidence": evidence.evidence_id,
            }
        )


def partition_cells_cost_aware(
    discretization: FiniteElementDiscretization,
    part_count: int,
    /,
    *,
    physics_weight: float = 1.0,
    cut_penalty: float = 0.25,
) -> CostAwareFiniteElementPartition:
    """Greedily balance shape/order work while preferring adjacent ownership."""
    if not isinstance(discretization, FiniteElementDiscretization):
        raise TypeError("discretization must be FiniteElementDiscretization.")
    parts = int(part_count)
    cell_count = sum(block.cell_count for block in discretization.mesh.blocks)
    if parts <= 0 or parts > cell_count:
        raise ValueError("part_count must lie between one and the cell count.")
    weight = float(physics_weight)
    penalty = float(cut_penalty)
    if (
        not np.isfinite(weight)
        or weight <= 0.0
        or not np.isfinite(penalty)
        or penalty < 0.0
    ):
        raise ValueError("Partition physics weight and cut penalty are invalid.")
    costs = []
    for block_index, block in enumerate(discretization.mesh.blocks):
        local_width = max(
            element.local_dof_count
            for elements in discretization.elements
            for element in (elements[block_index],)
        )
        degree = max(elements[block_index].degree for elements in discretization.elements)
        shape_factor = {
            "triangle": 1.0,
            "quadrilateral": 0.8,
            "tetrahedron": 1.5,
            "hexahedron": 1.0,
            "prism": 1.35,
            "pyramid": 1.6,
        }.get(block.cell_kind, 1.0)
        cost = weight * shape_factor * local_width * max(degree + 1, 1)
        costs.extend((cost,) * block.cell_count)
    costs_array = np.asarray(costs, dtype=np.float64)
    domain = discretization.interior_facet_domain
    left_cells = np.asarray(domain.owner_cells, dtype=np.int32)
    right_cells = np.asarray(domain.neighbor_cells, dtype=np.int32)
    adjacency = CellAdjacency(np.stack((left_cells, right_cells), axis=1), cell_count)
    offsets = np.asarray(adjacency.offsets)
    neighbors = np.asarray(adjacency.neighbors)
    owner = np.full((cell_count,), -1, dtype=np.int32)
    part_costs = np.zeros((parts,), dtype=np.float64)
    order = np.argsort(-costs_array, kind="stable")
    for part, cell in enumerate(order[:parts]):
        owner[cell] = part
        part_costs[part] += costs_array[cell]
    for cell in order[parts:]:
        adjacent = owner[neighbors[offsets[cell] : offsets[cell + 1]]]
        adjacent = adjacent[adjacent >= 0]
        locality = np.bincount(adjacent, minlength=parts)
        cut = adjacent.size - locality
        scores = (
            part_costs
            + costs_array[cell]
            + penalty * costs_array[cell] * (cut - locality)
        )
        selected = int(np.argmin(scores))
        owner[cell] = selected
        part_costs[selected] += costs_array[cell]
    partition = CellPartition(owner, parts)
    edge_cut = np.count_nonzero(owner[left_cells] != owner[right_cells])
    mean_cost = np.mean(part_costs)
    imbalance = np.max(part_costs) / mean_cost if mean_cost > 0.0 else 1.0
    evidence_id = canonical_fingerprint(
        {
            "kind": "finite-element-partition-cost-evidence",
            "cell_costs": array_tree_fingerprint(costs_array),
            "part_costs": array_tree_fingerprint(part_costs),
            "edge_cut": int(edge_cut),
            "imbalance": float(imbalance),
        }
    )
    evidence = FiniteElementPartitionCostEvidence(
        jnp.asarray(costs_array),
        jnp.asarray(part_costs),
        jnp.asarray(imbalance),
        jnp.asarray(edge_cut, dtype=jnp.int32),
        evidence_id,
    )
    return CostAwareFiniteElementPartition(partition, evidence)


class FiniteElementPartitionWorksetPlan(StrictModule, NonTrainableState):
    """Compiler-facing owned/halo cell worksets and dependency completions.

    Worksets are fixed-capacity ``(parts, capacity)`` tables padded with -1,
    where each capacity is the largest per-part owned or halo count.
    """

    owned_cells: Array
    owned_valid: Array
    halo_cells: Array
    halo_valid: Array
    dependencies: Array
    completions: Array
    partition_id: str = eqx.field(static=True)
    completion_ids: tuple[str, ...] = eqx.field(static=True)
    dependency_ids: tuple[tuple[str, ...], ...] = eqx.field(static=True)
    part_count: int = eqx.field(static=True)
    cell_count: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        partition: CellPartition,
        owned_cells: ArrayLike,
        owned_valid: ArrayLike,
        halo_cells: ArrayLike,
        halo_valid: ArrayLike,
        dependencies: ArrayLike,
        completions: ArrayLike,
        /,
    ) -> None:
        owned = np.asarray(owned_cells, dtype=np.int32)
        owned_valid_ = np.asarray(owned_valid, dtype=np.bool_)
        halo = np.asarray(halo_cells, dtype=np.int32)
        halo_valid_ = np.asarray(halo_valid, dtype=np.bool_)
        dependency = np.asarray(dependencies, dtype=np.bool_)
        completion = np.asarray(completions, dtype=np.bool_)
        cell_count = np.asarray(partition.cell_owner).size
        parts = partition.part_count
        if (
            owned.ndim != 2
            or owned.shape[0] != parts
            or owned_valid_.shape != owned.shape
            or halo.ndim != 2
            or halo.shape[0] != parts
            or halo_valid_.shape != halo.shape
            or dependency.shape != (parts, parts)
            or completion.shape != dependency.shape
            or not np.array_equal(completion, dependency.T)
            or np.any(np.diag(dependency))
        ):
            raise ValueError("Partition workset/dependency arrays are incompatible.")
        if (
            np.any(owned[owned_valid_] < 0)
            or np.any(owned[owned_valid_] >= cell_count)
            or np.any(halo[halo_valid_] < 0)
            or np.any(halo[halo_valid_] >= cell_count)
            or np.any(owned[~owned_valid_] != -1)
            or np.any(halo[~halo_valid_] != -1)
        ):
            raise ValueError("Partition workset routes or sentinels are invalid.")
        owners = np.asarray(partition.cell_owner)
        owned_parts = np.nonzero(owned_valid_)[0]
        halo_parts = np.nonzero(halo_valid_)[0]
        local_owned = owned[owned_valid_]
        local_halo = halo[halo_valid_]
        halo_keys = _workset_keys(halo, halo_valid_, cell_count)
        if (
            np.any(owners[local_owned] != owned_parts)
            or np.any(owners[local_halo] == halo_parts)
            or np.unique(halo_keys).size != halo_keys.size
        ):
            raise ValueError("Owned/halo workset membership is inconsistent.")
        required = np.zeros((parts, parts), dtype=np.bool_)
        required[halo_parts, owners[local_halo]] = True
        if not np.array_equal(required, dependency):
            raise ValueError("Halo worksets and dependency data disagree.")
        if not np.array_equal(np.sort(local_owned), np.arange(cell_count)):
            raise ValueError("Every cell must occur in exactly one owned workset.")
        completion_ids = tuple(
            canonical_fingerprint(
                {
                    "kind": "finite-element-partition-completion",
                    "partition": partition.partition_id,
                    "producer": part,
                }
            )
            for part in range(partition.part_count)
        )
        dependency_ids = tuple(
            tuple(
                completion_ids[producer]
                for producer in range(partition.part_count)
                if dependency[consumer, producer]
            )
            for consumer in range(partition.part_count)
        )
        self.owned_cells = jnp.asarray(owned)
        self.owned_valid = jnp.asarray(owned_valid_)
        self.halo_cells = jnp.asarray(halo)
        self.halo_valid = jnp.asarray(halo_valid_)
        self.dependencies = jnp.asarray(dependency)
        self.completions = jnp.asarray(completion)
        self.partition_id = partition.partition_id
        self.completion_ids = completion_ids
        self.dependency_ids = dependency_ids
        self.part_count = partition.part_count
        self.cell_count = cell_count
        self.plan_id = canonical_fingerprint(
            {
                "kind": "finite-element-partition-worksets",
                "partition": partition.partition_id,
                "owned": array_tree_fingerprint(owned),
                "owned_valid": array_tree_fingerprint(owned_valid_),
                "halo": array_tree_fingerprint(halo),
                "halo_valid": array_tree_fingerprint(halo_valid_),
                "dependencies": array_tree_fingerprint(dependency),
                "completions": array_tree_fingerprint(completion),
                "completion_ids": list(completion_ids),
            }
        )

    def gather_owned(self, part: int, cell_values: ArrayLike, /) -> tuple[Array, Array]:
        index = int(part)
        values = jnp.asarray(cell_values)
        if index < 0 or index >= self.part_count or values.shape[0] != self.cell_count:
            raise ValueError("Owned workset partition or cell values are invalid.")
        valid = self.owned_valid[index]
        safe = jnp.where(valid, self.owned_cells[index], 0)
        mask = valid.reshape(valid.shape + (1,) * (values.ndim - 1))
        return jnp.where(mask, values[safe], 0.0), valid

    def gather_halo(self, part: int, cell_values: ArrayLike, /) -> tuple[Array, Array]:
        index = int(part)
        values = jnp.asarray(cell_values)
        if index < 0 or index >= self.part_count or values.shape[0] != self.cell_count:
            raise ValueError("Halo workset partition or cell values are invalid.")
        valid = self.halo_valid[index]
        safe = jnp.where(valid, self.halo_cells[index], 0)
        mask = valid.reshape(valid.shape + (1,) * (values.ndim - 1))
        return jnp.where(mask, values[safe], 0.0), valid


def _workset_keys(cells: ArrayLike, valid: ArrayLike, cell_count: int, /) -> np.ndarray:
    """Encode valid ``(part, cell)`` workset entries as unique integer keys."""
    table = np.asarray(cells, dtype=np.int64)
    mask = np.asarray(valid, dtype=np.bool_)
    return np.nonzero(mask)[0] * cell_count + table[mask]


def finite_element_partition_workset_plan(
    partition: CellPartition,
    facet_cells: ArrayLike,
    /,
    *,
    cell_global_ids: ArrayLike | None = None,
) -> FiniteElementPartitionWorksetPlan:
    if not isinstance(partition, CellPartition):
        raise TypeError("partition must be CellPartition.")
    owner = np.asarray(partition.cell_owner)
    facets = np.asarray(facet_cells, dtype=np.int32)
    cell_count = owner.size
    identifiers = (
        np.arange(cell_count, dtype=np.int64)
        if cell_global_ids is None
        else np.asarray(cell_global_ids, dtype=np.int64)
    )
    if (
        facets.ndim != 2
        or facets.shape[1] != 2
        or np.any(facets < 0)
        or np.any(facets >= cell_count)
        or np.any(facets[:, 0] == facets[:, 1])
        or identifiers.shape != (cell_count,)
        or np.any(identifiers < 0)
        or np.unique(identifiers).size != cell_count
    ):
        raise ValueError("Facet adjacency or cell global IDs are invalid.")
    halo = CellPartitionHalo(
        partition,
        CellAdjacency(facets, cell_count),
        layers=1,
        cell_global_ids=identifiers,
    )
    owned = padded_part_table(halo.owned_offsets, halo.owned_cells)
    halo_table = padded_part_table(halo.halo_offsets, halo.halo_cells)
    return FiniteElementPartitionWorksetPlan(
        partition,
        owned,
        owned >= 0,
        halo_table,
        halo_table >= 0,
        halo.dependencies,
        halo.dependencies.T,
    )


class FiniteElementFacetOwnershipPlan(StrictModule, NonTrainableState):
    """Deterministic exactly-once ownership for conforming interior facets."""

    facet_cells: Array
    facet_global_ids: Array
    facet_owner: Array
    evaluation_mask: Array
    reduction_order: Array
    partition_id: str = eqx.field(static=True)
    part_count: int = eqx.field(static=True)
    cell_count: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        partition: CellPartition,
        facet_cells: ArrayLike,
        /,
        *,
        cell_global_ids: ArrayLike | None = None,
        facet_global_ids: ArrayLike | None = None,
    ) -> None:
        owner = np.asarray(partition.cell_owner)
        facets = np.asarray(facet_cells, dtype=np.int32)
        cell_ids = (
            np.arange(owner.size, dtype=np.int64)
            if cell_global_ids is None
            else np.asarray(cell_global_ids, dtype=np.int64)
        )
        facet_ids = (
            np.arange(facets.shape[0], dtype=np.int64)
            if facet_global_ids is None and facets.ndim == 2
            else np.asarray(facet_global_ids, dtype=np.int64)
        )
        if (
            facets.ndim != 2
            or facets.shape[1] != 2
            or np.any(facets < 0)
            or np.any(facets >= owner.size)
            or np.any(facets[:, 0] == facets[:, 1])
            or cell_ids.shape != owner.shape
            or np.any(cell_ids < 0)
            or np.unique(cell_ids).size != cell_ids.size
            or facet_ids.shape != (facets.shape[0],)
            or np.any(facet_ids < 0)
            or np.unique(facet_ids).size != facet_ids.size
        ):
            raise ValueError("Conforming facet ownership inputs are invalid.")
        canonical_side = np.argmin(cell_ids[facets], axis=1)
        chosen_cells = facets[np.arange(facets.shape[0]), canonical_side]
        facet_owner_ = owner[chosen_cells]
        evaluation = np.arange(partition.part_count)[:, None] == facet_owner_[None, :]
        if np.any(np.sum(evaluation, axis=0) != 1):
            raise ValueError("Every conforming facet must have exactly one evaluator.")
        order = np.argsort(facet_ids, kind="stable").astype(np.int32)
        self.facet_cells = jnp.asarray(facets)
        self.facet_global_ids = jnp.asarray(facet_ids)
        self.facet_owner = jnp.asarray(facet_owner_)
        self.evaluation_mask = jnp.asarray(evaluation)
        self.reduction_order = jnp.asarray(order)
        self.partition_id = partition.partition_id
        self.part_count = partition.part_count
        self.cell_count = owner.size
        self.plan_id = canonical_fingerprint(
            {
                "kind": "finite-element-facet-ownership",
                "partition": partition.partition_id,
                "facets": array_tree_fingerprint(facets),
                "facet_ids": array_tree_fingerprint(facet_ids),
                "owners": array_tree_fingerprint(facet_owner_),
                "order": array_tree_fingerprint(order),
            }
        )

    def owned_by(self, part: int, /) -> Array:
        index = int(part)
        if index < 0 or index >= self.part_count:
            raise ValueError("Facet partition is out of bounds.")
        return self.evaluation_mask[index]

    def route_equal_opposite(self, facet_values: ArrayLike, /) -> Array:
        values = jnp.asarray(facet_values)
        if values.ndim == 0 or values.shape[0] != self.facet_cells.shape[0]:
            raise ValueError("Facet values do not match the ownership plan.")
        result = jnp.zeros(
            (self.cell_count,) + values.shape[1:],
            dtype=values.dtype,
        )
        if self.facet_cells.shape[0] == 0:
            # No interior facets: indexing the empty ownership arrays cannot be traced.
            return result

        def route(offset: Array, current: Array) -> Array:
            facet = self.reduction_order[offset]
            left = self.facet_cells[facet, 0]
            right = self.facet_cells[facet, 1]
            current = current.at[left].add(values[facet])
            return current.at[right].add(-values[facet])

        return jax.lax.fori_loop(0, self.facet_cells.shape[0], route, result)

    def route_partition(self, part: int, facet_values: ArrayLike, /) -> Array:
        values = jnp.asarray(facet_values)
        mask = self.owned_by(part).reshape(
            self.owned_by(part).shape + (1,) * (values.ndim - 1)
        )
        return self.route_equal_opposite(jnp.where(mask, values, 0.0))


class FiniteElementDistributedPhasePlan(StrictModule, NonTrainableState):
    """Owned-local, halo, and exactly-once interface execution phases."""

    partition: CellPartition
    worksets: FiniteElementPartitionWorksetPlan
    facet_ownership: FiniteElementFacetOwnershipPlan
    phase_names: tuple[str, ...] = eqx.field(static=True)
    phase_ids: tuple[str, ...] = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    mesh_id: str = eqx.field(static=True)

    def __init__(
        self,
        discretization: FiniteElementDiscretization,
        partition: CellPartition,
        /,
        *,
        worksets: FiniteElementPartitionWorksetPlan | None = None,
    ) -> None:
        if not isinstance(discretization, FiniteElementDiscretization) or not isinstance(
            partition, CellPartition
        ):
            raise TypeError("Distributed phases require FE discretization and partition.")
        if partition.cell_owner.size != sum(
            block.cell_count for block in discretization.mesh.blocks
        ):
            raise ValueError("Partition ownership must cover the exact FE cell count.")
        domain = discretization.interior_facet_domain
        facets = np.stack(
            (
                np.asarray(domain.owner_cells, dtype=np.int32),
                np.asarray(domain.neighbor_cells, dtype=np.int32),
            ),
            axis=-1,
        )
        required_worksets = finite_element_partition_workset_plan(
            partition,
            facets,
            cell_global_ids=np.concatenate(
                tuple(
                    np.asarray(block.global_ids) for block in discretization.mesh.blocks
                )
            ),
        )
        if worksets is None:
            worksets = required_worksets
        else:
            if (
                not isinstance(worksets, FiniteElementPartitionWorksetPlan)
                or worksets.partition_id != partition.partition_id
            ):
                raise ValueError("Supplied FE worksets must match the partition.")
            cell_count = partition.cell_owner.size
            if not np.all(
                np.isin(
                    _workset_keys(
                        required_worksets.halo_cells,
                        required_worksets.halo_valid,
                        cell_count,
                    ),
                    _workset_keys(worksets.halo_cells, worksets.halo_valid, cell_count),
                )
            ):
                raise ValueError("Supplied FE halos omit an adjacent remote cell.")
        facet_entity_set = discretization.mesh.entity_set(
            discretization.mesh.topological_dimension - 1
        )
        if facet_entity_set.entity_set_id != domain.entity_set_id:
            raise ValueError(
                "Interior facet domain does not match the mesh facet entity set."
            )
        facet_global_ids = np.asarray(facet_entity_set.entity_ids, dtype=np.int64)[
            np.asarray(domain.entity_indices, dtype=np.int64)
        ]
        ownership = FiniteElementFacetOwnershipPlan(
            partition,
            facets,
            cell_global_ids=np.concatenate(
                tuple(
                    np.asarray(block.global_ids) for block in discretization.mesh.blocks
                )
            ),
            facet_global_ids=facet_global_ids,
        )
        names = (
            "owned-local",
            "halo-update",
            "interface",
            "contribution-sum",
        )
        phase_ids = tuple(
            canonical_fingerprint(
                {
                    "kind": "finite-element-distributed-phase",
                    "name": name,
                    "partition": partition.partition_id,
                    "worksets": worksets.plan_id,
                }
            )
            for name in names
        )
        self.partition = partition
        self.mesh_id = discretization.mesh.mesh_id
        self.worksets = worksets
        self.facet_ownership = ownership
        self.phase_names = names
        self.phase_ids = phase_ids
        self.plan_id = canonical_fingerprint(
            {
                "kind": "finite-element-distributed-phase-plan",
                "mesh": discretization.mesh.mesh_id,
                "geometry": array_tree_fingerprint(
                    discretization.default_runtime.coordinates
                ),
                "partition": partition.partition_id,
                "worksets": worksets.plan_id,
                "facet_ownership": ownership.plan_id,
                "phases": phase_ids,
            }
        )

    def local_contribution(self, part: int, cell_values: ArrayLike, /) -> Array:
        values, valid = self.worksets.gather_owned(part, cell_values)
        mask = valid.reshape(valid.shape + (1,) * (values.ndim - 1))
        return jnp.sum(jnp.where(mask, values, 0.0), axis=0)

    def interface_mask(self, part: int, /) -> Array:
        return self.facet_ownership.owned_by(part)


def lower_distributed_finite_element_phases(
    discretization: FiniteElementDiscretization,
    partition: CellPartition | CostAwareFiniteElementPartition,
    /,
) -> FiniteElementDistributedPhasePlan:
    selected = (
        partition.partition
        if isinstance(partition, CostAwareFiniteElementPartition)
        else partition
    )
    return FiniteElementDistributedPhasePlan(discretization, selected)


class DistributedFiniteElementMortarPlan(StrictModule, NonTrainableState):
    """Exactly-once distributed ownership layered over serial mortar patches."""

    ownership: FiniteElementFacetOwnershipPlan
    mortars: tuple[FiniteElementMortarPlan, ...]
    facet_indices: Array
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        ownership: FiniteElementFacetOwnershipPlan,
        mortars: tuple[FiniteElementMortarPlan, ...],
        facet_indices: ArrayLike,
        /,
    ) -> None:
        mortar_plans = tuple(mortars)
        indices = np.asarray(facet_indices, dtype=np.int32)
        if (
            not mortar_plans
            or any(not isinstance(plan, FiniteElementMortarPlan) for plan in mortar_plans)
            or indices.shape != (len(mortar_plans),)
            or np.any(indices < 0)
            or np.any(indices >= ownership.facet_cells.shape[0])
            or np.unique(indices).size != indices.size
            or len({plan.plan_id for plan in mortar_plans}) != len(mortar_plans)
        ):
            raise ValueError("Distributed mortar composition is incomplete or ambiguous.")
        self.ownership = ownership
        self.mortars = mortar_plans
        self.facet_indices = jnp.asarray(indices)
        self.plan_id = canonical_fingerprint(
            {
                "kind": "distributed-finite-element-mortar",
                "ownership": ownership.plan_id,
                "mortars": [plan.plan_id for plan in mortar_plans],
                "facets": array_tree_fingerprint(indices),
            }
        )

    def evaluated_by(self, part: int, /) -> Array:
        return self.ownership.owned_by(part)[self.facet_indices]

    def conservative_flux_contributions(
        self,
        fluxes: tuple[ArrayLike, ...],
        /,
        *,
        part: int | None = None,
    ) -> tuple[tuple[Array, Array], ...]:
        if len(fluxes) != len(self.mortars):
            raise ValueError("Distributed mortar fluxes do not match serial patches.")
        active = (
            jnp.ones((len(self.mortars),), dtype=jnp.bool_)
            if part is None
            else self.evaluated_by(part)
        )
        contributions = []
        for index, (mortar, flux) in enumerate(zip(self.mortars, fluxes, strict=True)):
            left, right = mortar.conservative_flux_contributions(flux)
            contributions.append(
                (
                    jnp.where(active[index], left, 0.0),
                    jnp.where(active[index], right, 0.0),
                )
            )
        return tuple(contributions)

    def conservation_residuals(
        self,
        fluxes: tuple[ArrayLike, ...],
        /,
        *,
        part: int | None = None,
    ) -> tuple[Array, ...]:
        return tuple(
            jnp.sum(left, axis=0) + jnp.sum(right, axis=0)
            for left, right in self.conservative_flux_contributions(fluxes, part=part)
        )


def distributed_finite_element_mortar_plan(
    ownership: FiniteElementFacetOwnershipPlan,
    mortars: tuple[FiniteElementMortarPlan, ...],
    facet_indices: ArrayLike,
    /,
) -> DistributedFiniteElementMortarPlan:
    return DistributedFiniteElementMortarPlan(ownership, mortars, facet_indices)


class JaxCollectiveBackend(StrictModule, NonTrainableState):
    """Real JAX named-axis collective reduction for pmap/shard-map execution."""

    axis_name: str = eqx.field(static=True)

    def __init__(self, axis_name: str, /) -> None:
        name = str(axis_name)
        if not name:
            raise ValueError("axis_name must be non-empty.")
        self.axis_name = name

    def sum(self, value: ArrayLike, /) -> Array:
        return jax.lax.psum(jnp.asarray(value), self.axis_name)

    def mean(self, value: ArrayLike, /) -> Array:
        return jax.lax.pmean(jnp.asarray(value), self.axis_name)


class DistributedFiniteElementOperator(StrictModule, NonTrainableState):
    """Local FE action followed by a real named-axis contribution sum."""

    local_operator: AbstractLinearOperator
    collective: JaxCollectiveBackend
    operator_id: str = eqx.field(static=True)

    def __init__(
        self,
        local_operator: AbstractLinearOperator,
        collective: JaxCollectiveBackend,
        /,
    ) -> None:
        if not isinstance(local_operator, AbstractLinearOperator) or not isinstance(
            collective, JaxCollectiveBackend
        ):
            raise TypeError(
                "Distributed operator requires local operator and JAX collective."
            )
        self.local_operator = local_operator
        self.collective = collective
        self.operator_id = canonical_fingerprint(
            {
                "kind": "distributed-finite-element-operator",
                "local_operator": local_operator.operator_id,
                "axis_name": collective.axis_name,
            }
        )

    def mv(self, value: ArrayLike, /) -> Array:
        return self.collective.sum(self.local_operator.mv(value))


class FiniteElementHPPartitionPlan(StrictModule, NonTrainableState):
    """Inherited hp cell ownership, adaptive halos, and mortar dependencies."""

    cell_owner_by_slot: Array
    partition: CellPartition
    worksets: FiniteElementPartitionWorksetPlan
    interface_owner_part: Array
    mortar_dependencies: Array
    epoch_id: str = eqx.field(static=True)
    topology_id: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        epoch: FiniteElementHPEpoch,
        cell_owner_by_slot: ArrayLike,
        part_count: int,
        /,
    ) -> None:
        owners = np.asarray(cell_owner_by_slot, dtype=np.int32)
        active = np.asarray(epoch.topology.active)
        parts = int(part_count)
        if (
            owners.shape != (epoch.topology.capacity,)
            or parts <= 0
            or np.any(owners[active] < 0)
            or np.any(owners[active] >= parts)
            or np.any(owners[~active] != -1)
        ):
            raise ValueError("Adaptive hp ownership or inactive sentinels are invalid.")
        active_slots = np.asarray(epoch.active_cell_slots, dtype=np.int32)
        active_owners = owners[active_slots]
        partition = CellPartition(active_owners, parts)
        slot_to_cell = np.full((epoch.topology.capacity,), -1, dtype=np.int32)
        slot_to_cell[active_slots] = np.arange(active_slots.size, dtype=np.int32)
        valid = np.asarray(epoch.interfaces.valid)
        interface_owners = np.asarray(epoch.interfaces.owner_slots)[valid]
        interface_neighbors = np.asarray(epoch.interfaces.neighbor_slots)[valid]
        interior = interface_neighbors >= 0
        facets = np.stack(
            (
                slot_to_cell[interface_owners[interior]],
                slot_to_cell[interface_neighbors[interior]],
            ),
            axis=1,
        )
        worksets = finite_element_partition_workset_plan(
            partition,
            facets,
            cell_global_ids=np.asarray(epoch.topology.cell_global_ids)[active_slots],
        )
        interface_owner_part = owners[interface_owners]
        paired_parts = np.where(
            interior,
            owners[np.maximum(interface_neighbors, 0)],
            interface_owner_part,
        )
        interface_owner_part = np.minimum(interface_owner_part, paired_parts)
        dependencies = np.zeros((parts, parts), dtype=np.bool_)
        left = owners[interface_owners[interior]]
        right = owners[interface_neighbors[interior]]
        crossing = left != right
        dependencies[left[crossing], right[crossing]] = True
        dependencies[right[crossing], left[crossing]] = True
        self.cell_owner_by_slot = jnp.asarray(owners)
        self.partition = partition
        self.worksets = worksets
        self.interface_owner_part = jnp.asarray(interface_owner_part)
        self.mortar_dependencies = jnp.asarray(dependencies)
        self.epoch_id = epoch.epoch_id
        self.topology_id = epoch.topology.topology_id
        self.plan_id = canonical_fingerprint(
            {
                "kind": "finite-element-hp-partition",
                "epoch": epoch.epoch_id,
                "topology": epoch.topology.topology_id,
                "owners": array_tree_fingerprint(owners),
                "worksets": worksets.plan_id,
                "interface_owner_part": array_tree_fingerprint(interface_owner_part),
                "mortar_dependencies": array_tree_fingerprint(dependencies),
            }
        )


def inherit_finite_element_hp_ownership(
    source: FiniteElementHPPartitionPlan,
    target: FiniteElementHPEpoch,
    lineage: FiniteElementHPLineage,
    /,
) -> FiniteElementHPPartitionPlan:
    """Inherit child ownership and require coarsening siblings to share one owner."""

    if (
        lineage.source_topology_id != source.topology_id
        or lineage.target_topology_id != target.topology.topology_id
        or lineage.source_capacity != source.cell_owner_by_slot.shape[0]
        or lineage.target_capacity != target.topology.capacity
    ):
        raise ValueError(
            "hp ownership lineage does not match source and target topologies."
        )
    source_owners = np.asarray(source.cell_owner_by_slot)
    valid = np.asarray(lineage.valid, dtype=np.bool_)
    source_slots = np.asarray(lineage.source_slots, dtype=np.int64)[valid]
    target_slots = np.asarray(lineage.target_slots, dtype=np.int64)[valid]
    unowned = source_owners[source_slots] < 0
    inherited, distinct = inherit_cell_owners(
        source_owners,
        source_slots[~unowned],
        target_slots[~unowned],
        target.topology.capacity,
    )
    reads_unowned = np.zeros((target.topology.capacity,), dtype=np.bool_)
    reads_unowned[target_slots[unowned]] = True
    active = np.asarray(target.topology.active, dtype=np.bool_)
    if np.any(active & ((distinct != 1) | reads_unowned)):
        raise ValueError(
            "Every active hp target cell must inherit exactly one valid owner."
        )
    return FiniteElementHPPartitionPlan(
        target,
        np.where(active, inherited, -1),
        source.partition.part_count,
    )


__all__ = [
    "CostAwareFiniteElementPartition",
    "DistributedFiniteElementConstraint",
    "DistributedFiniteElementMortarPlan",
    "DistributedFiniteElementOperator",
    "FiniteElementDistributedPhasePlan",
    "FiniteElementFacetOwnershipPlan",
    "FiniteElementHaloPlan",
    "FiniteElementHPPartitionPlan",
    "FiniteElementPartitionCostEvidence",
    "FiniteElementPartitionWorksetPlan",
    "JaxCollectiveBackend",
    "PartitionedFiniteElementDofMap",
    "distributed_finite_element_mortar_plan",
    "inherit_finite_element_hp_ownership",
    "lower_distributed_finite_element_phases",
    "finite_element_partition_workset_plan",
    "partition_cells_cost_aware",
]
