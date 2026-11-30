#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import assert_never, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._polynomial._orthogonal import legendre_rule_data
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...linalg import determinant_small_linear, SmallLinearSolvePlan
from ...sparse import RowRelation, SparseLinearMap
from ...typing import checked, parse
from .._cell_mesh import CellBlock, CellMesh
from ._generic import (
    FiniteElementDiscretization,
    FiniteElementFieldSpec,
    FiniteElementPlan,
    IntegrationDomain,
)
from ._high_order import ReferenceNodalFamily
from ._hp import (
    finite_element_hp_workset_plan,
    FiniteElementHPCellKind,
    FiniteElementHPLineage,
    FiniteElementHPTopology,
    FiniteElementHPTransferPlan,
    FiniteElementHPWorksetPlan,
)
from ._reference import FiniteElementSpec


_HP_RELATIONS = {"conforming": 0, "mortar": 1, "exterior": 2, "periodic": 3}
_HP_LINEAGE_RELATIONS = {"unchanged": 0, "refinement": 1, "coarsening": 2}
_QUAD_FACETS = ((0, 1), (1, 2), (2, 3), (3, 0))
_HEX_FACETS = (
    (0, 3, 2, 1),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (1, 2, 6, 5),
    (2, 3, 7, 6),
    (3, 0, 4, 7),
)


def _host_integer(value: object, name: str, /) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer.")
    return int(value)


def _cell_facets(cell_kind: str, /) -> tuple[tuple[int, ...], ...]:
    if cell_kind == "quadrilateral":
        return _QUAD_FACETS
    if cell_kind == "hexahedron":
        return _HEX_FACETS
    raise ValueError("Adaptive hp facets require quadrilateral or hexahedron cells.")


def _corner_points(dimension: int, /) -> np.ndarray:
    if dimension == 2:
        return np.asarray(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
    if dimension == 3:
        return np.asarray(
            (
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (1.0, 1.0, 0.0),
                (0.0, 1.0, 0.0),
                (0.0, 0.0, 1.0),
                (1.0, 0.0, 1.0),
                (1.0, 1.0, 1.0),
                (0.0, 1.0, 1.0),
            )
        )
    raise ValueError("Tensor hp geometry requires dimension two or three.")


def _multilinear_map(vertices: np.ndarray, points: np.ndarray, /) -> np.ndarray:
    dimension = points.shape[1]
    corners = _corner_points(dimension)
    factors = np.where(
        corners[None, :, :] == 0.0,
        1.0 - points[:, None, :],
        points[:, None, :],
    )
    basis = np.prod(factors, axis=-1)
    return basis @ vertices


def _child_bounds(
    lower: np.ndarray,
    upper: np.ndarray,
    child_ordinal: int,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    midpoint = 0.5 * (lower + upper)
    bits = np.asarray(
        tuple((child_ordinal >> axis) & 1 for axis in range(lower.size)),
        dtype=np.bool_,
    )
    return np.where(bits, midpoint, lower), np.where(bits, upper, midpoint)


class FiniteElementHPGeometry(StrictModule, NonTrainableState):
    """Fixed-capacity cell geometry and root-reference boxes for one hp forest."""

    cell_vertices: Array
    reference_lower: Array
    reference_upper: Array
    allocated: Array
    topology_id: str = eqx.field(static=True)
    cell_kind: str = eqx.field(static=True)
    capacity: int = eqx.field(static=True)
    dimension: int = eqx.field(static=True)
    geometry_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        topology: FiniteElementHPTopology,
        cell_vertices: ArrayLike,
        reference_lower: ArrayLike,
        reference_upper: ArrayLike,
        /,
    ) -> None:
        vertices = np.asarray(cell_vertices)
        lower = np.asarray(reference_lower)
        upper = np.asarray(reference_upper)
        allocated = np.asarray(topology.allocated)
        vertex_count = 2**topology.dimension
        if topology.dimension == 2:
            vertex_count = 4
        if (
            vertices.shape[:2] != (topology.capacity, vertex_count)
            or vertices.ndim != 3
            or vertices.shape[2] < topology.dimension
            or lower.shape != (topology.capacity, topology.dimension)
            or upper.shape != lower.shape
            or not np.issubdtype(vertices.dtype, np.inexact)
            or np.any(~np.isfinite(vertices[allocated]))
            or np.any(lower[allocated] < 0.0)
            or np.any(upper[allocated] > 1.0)
            or np.any(lower[allocated] >= upper[allocated])
            or np.any(vertices[~allocated] != 0.0)
            or np.any(lower[~allocated] != 0.0)
            or np.any(upper[~allocated] != 0.0)
        ):
            raise ValueError("hp geometry arrays or inactive padding are invalid.")
        self.cell_vertices = jnp.asarray(vertices)
        self.reference_lower = jnp.asarray(lower)
        self.reference_upper = jnp.asarray(upper)
        self.allocated = topology.allocated
        self.topology_id = topology.topology_id
        self.cell_kind = topology.cell_kind
        self.capacity = topology.capacity
        self.dimension = topology.dimension
        self.geometry_id = canonical_fingerprint(
            {
                "kind": "finite-element-hp-geometry",
                "topology": topology.plan_id,
                "vertices": array_tree_fingerprint(vertices),
                "lower": array_tree_fingerprint(lower),
                "upper": array_tree_fingerprint(upper),
            }
        )


class FiniteElementHPGeometryEvidence(StrictModule, NonTrainableState):
    child_coverage_error: Array
    interface_coordinate_error: Array
    minimum_measure: Array
    tolerance: float = eqx.field(static=True)
    child_coverage_passed: bool = eqx.field(static=True)
    interfaces_watertight: bool = eqx.field(static=True)
    positive_measures: bool = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)

    def __init__(
        self,
        child_coverage_error: ArrayLike,
        interface_coordinate_error: ArrayLike,
        minimum_measure: ArrayLike,
        tolerance: float,
        /,
    ) -> None:
        coverage = np.asarray(child_coverage_error)
        interface = np.asarray(interface_coordinate_error)
        measure = np.asarray(minimum_measure)
        tolerance_ = float(tolerance)
        if (
            coverage.shape != ()
            or interface.shape != ()
            or measure.shape != ()
            or tolerance_ <= 0.0
            or not np.all(np.isfinite((coverage, interface, measure)))
        ):
            raise ValueError("hp geometry evidence values are invalid.")
        self.child_coverage_error = jnp.asarray(coverage)
        self.interface_coordinate_error = jnp.asarray(interface)
        self.minimum_measure = jnp.asarray(measure)
        self.tolerance = tolerance_
        self.child_coverage_passed = bool(coverage <= tolerance_)
        self.interfaces_watertight = bool(interface <= tolerance_)
        self.positive_measures = bool(measure > 0.0)
        self.evidence_id = canonical_fingerprint(
            {
                "kind": "finite-element-hp-geometry-evidence",
                "coverage": float(coverage),
                "interface": float(interface),
                "measure": float(measure),
                "tolerance": tolerance_,
            }
        )

    @property
    def passed(self) -> bool:
        return (
            self.child_coverage_passed
            and self.interfaces_watertight
            and self.positive_measures
        )


class FiniteElementHPInterfacePlan(StrictModule, NonTrainableState):
    """Canonical conforming, mortar, exterior, and periodic leaf-facet overlay."""

    owner_slots: Array
    neighbor_slots: Array
    owner_local_facets: Array
    neighbor_local_facets: Array
    relation_codes: Array
    child_indices: Array
    child_counts: Array
    owner_orientations: Array
    neighbor_orientations: Array
    valid: Array
    interface_ids: tuple[str, ...] = eqx.field(static=True)
    topology_id: str = eqx.field(static=True)
    capacity: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        topology: FiniteElementHPTopology,
        owner_slots: ArrayLike,
        neighbor_slots: ArrayLike,
        owner_local_facets: ArrayLike,
        neighbor_local_facets: ArrayLike,
        relations: Sequence[Literal["conforming", "mortar", "exterior", "periodic"]],
        /,
        *,
        child_indices: ArrayLike | None = None,
        child_counts: ArrayLike | None = None,
        owner_orientations: ArrayLike | None = None,
        neighbor_orientations: ArrayLike | None = None,
        valid: ArrayLike | None = None,
    ) -> None:
        owners = np.asarray(owner_slots, dtype=np.int32)
        neighbors = np.asarray(neighbor_slots, dtype=np.int32)
        owner_facets = np.asarray(owner_local_facets, dtype=np.int32)
        neighbor_facets = np.asarray(neighbor_local_facets, dtype=np.int32)
        relation_names = tuple(str(value) for value in relations)
        valid_ = (
            np.ones(owners.shape, dtype=np.bool_)
            if valid is None
            else np.asarray(valid, dtype=np.bool_)
        )
        count = owners.size
        children = (
            np.zeros((count,), dtype=np.int32)
            if child_indices is None
            else np.asarray(child_indices, dtype=np.int32)
        )
        child_count = (
            np.ones((count,), dtype=np.int32)
            if child_counts is None
            else np.asarray(child_counts, dtype=np.int32)
        )
        owner_orientation = (
            np.zeros((count,), dtype=np.int8)
            if owner_orientations is None
            else np.asarray(owner_orientations, dtype=np.int8)
        )
        neighbor_orientation = (
            np.zeros((count,), dtype=np.int8)
            if neighbor_orientations is None
            else np.asarray(neighbor_orientations, dtype=np.int8)
        )
        arrays = (
            neighbors,
            owner_facets,
            neighbor_facets,
            children,
            child_count,
            owner_orientation,
            neighbor_orientation,
            valid_,
        )
        if (
            owners.ndim != 1
            or any(value.shape != owners.shape for value in arrays)
            or len(relation_names) != count
            or any(value not in _HP_RELATIONS for value in relation_names)
        ):
            raise ValueError("hp interface routes have incompatible shapes or relations.")
        codes = np.asarray(
            [_HP_RELATIONS[value] for value in relation_names], dtype=np.int8
        )
        active = np.asarray(topology.active)
        exterior = codes == _HP_RELATIONS["exterior"]
        if (
            np.any(owners[valid_] < 0)
            or np.any(owners[valid_] >= topology.capacity)
            or np.any(~active[owners[valid_]])
            or np.any(neighbors[valid_ & ~exterior] < 0)
            or np.any(neighbors[valid_ & ~exterior] >= topology.capacity)
            or np.any(neighbors[valid_ & exterior] != -1)
            or np.any(owner_facets[valid_] < 0)
            or np.any(neighbor_facets[valid_ & ~exterior] < 0)
            or np.any(child_count[valid_] < 1)
            or np.any(children[valid_] < 0)
            or np.any(children[valid_] >= child_count[valid_])
        ):
            raise ValueError(
                "hp interface ownership, facets, or child routes are invalid."
            )
        identifiers = tuple(
            canonical_fingerprint(
                {
                    "kind": "finite-element-hp-interface",
                    "topology": topology.topology_id,
                    "owner_tree": [
                        int(np.asarray(topology.root_cell_ids)[owner]),
                        int(np.asarray(topology.path_codes)[owner]),
                    ],
                    "neighbor_tree": None
                    if neighbor < 0
                    else [
                        int(np.asarray(topology.root_cell_ids)[neighbor]),
                        int(np.asarray(topology.path_codes)[neighbor]),
                    ],
                    "owner_facet": int(owner_facet),
                    "neighbor_facet": int(neighbor_facet),
                    "relation": relation,
                    "child": int(child),
                    "child_count": int(children_),
                }
            )
            if active_
            else ""
            for owner, neighbor, owner_facet, neighbor_facet, relation, child, children_, active_ in zip(
                owners,
                neighbors,
                owner_facets,
                neighbor_facets,
                relation_names,
                children,
                child_count,
                valid_,
                strict=True,
            )
        )
        active_ids = tuple(value for value in identifiers if value)
        if len(set(active_ids)) != len(active_ids):
            raise ValueError("hp interfaces require unique stable identities.")
        self.owner_slots = jnp.asarray(np.where(valid_, owners, -1))
        self.neighbor_slots = jnp.asarray(np.where(valid_, neighbors, -1))
        self.owner_local_facets = jnp.asarray(np.where(valid_, owner_facets, -1))
        self.neighbor_local_facets = jnp.asarray(np.where(valid_, neighbor_facets, -1))
        self.relation_codes = jnp.asarray(codes)
        self.child_indices = jnp.asarray(np.where(valid_, children, 0))
        self.child_counts = jnp.asarray(np.where(valid_, child_count, 1))
        self.owner_orientations = jnp.asarray(owner_orientation)
        self.neighbor_orientations = jnp.asarray(neighbor_orientation)
        self.valid = jnp.asarray(valid_)
        self.interface_ids = identifiers
        self.topology_id = topology.topology_id
        self.capacity = count
        self.plan_id = canonical_fingerprint(
            {
                "kind": "finite-element-hp-interfaces",
                "topology": topology.plan_id,
                "owners": array_tree_fingerprint(owners),
                "neighbors": array_tree_fingerprint(neighbors),
                "owner_facets": array_tree_fingerprint(owner_facets),
                "neighbor_facets": array_tree_fingerprint(neighbor_facets),
                "relations": list(relation_names),
                "children": array_tree_fingerprint(children),
                "child_count": array_tree_fingerprint(child_count),
                "valid": array_tree_fingerprint(valid_),
            }
        )

    def relation_mask(self, relation: str, /) -> Array:
        if relation not in _HP_RELATIONS:
            raise ValueError("Unknown hp interface relation.")
        return self.valid & (self.relation_codes == _HP_RELATIONS[relation])


class FiniteElementHPEpoch(StrictModule, NonTrainableState):
    """Immutable prepared mesh/discretization/interface snapshot for one hp epoch."""

    mesh: CellMesh
    topology: FiniteElementHPTopology
    geometry: FiniteElementHPGeometry
    worksets: FiniteElementHPWorksetPlan
    interfaces: FiniteElementHPInterfacePlan
    active_cell_slots: Array
    discretization: FiniteElementDiscretization | None
    constraints: tuple[tuple[str, object], ...]
    epoch_id: str = eqx.field(static=True)

    def __init__(
        self,
        mesh: CellMesh,
        topology: FiniteElementHPTopology,
        geometry: FiniteElementHPGeometry,
        interfaces: FiniteElementHPInterfacePlan,
        /,
        *,
        worksets: FiniteElementHPWorksetPlan | None = None,
        discretization: FiniteElementDiscretization | None = None,
        constraints: Sequence[tuple[str, object]] = (),
    ) -> None:
        if (
            not isinstance(mesh, CellMesh)
            or not isinstance(topology, FiniteElementHPTopology)
            or not isinstance(geometry, FiniteElementHPGeometry)
            or not isinstance(interfaces, FiniteElementHPInterfacePlan)
            or geometry.topology_id != topology.topology_id
            or interfaces.topology_id != topology.topology_id
        ):
            raise ValueError("hp epoch mesh, topology, geometry, or interfaces disagree.")
        selected = (
            finite_element_hp_workset_plan(topology) if worksets is None else worksets
        )
        if selected.topology_id != topology.topology_id:
            raise ValueError("hp epoch worksets belong to a different topology.")
        if discretization is not None and not isinstance(
            discretization, FiniteElementDiscretization
        ):
            raise TypeError("discretization must be FiniteElementDiscretization or None.")
        constraints_ = tuple(sorted((str(name), value) for name, value in constraints))
        if any(not name for name, _ in constraints_):
            raise ValueError("hp epoch constraint names must be non-empty.")
        slot_by_global_id = {
            int(value): slot
            for slot, value in enumerate(np.asarray(topology.cell_global_ids))
            if bool(np.asarray(topology.active)[slot])
        }
        mesh_global_ids = np.concatenate(
            tuple(np.asarray(block.global_ids, dtype=np.int64) for block in mesh.blocks)
        )
        if set(mesh_global_ids.tolist()) != set(slot_by_global_id):
            raise ValueError("hp epoch active mesh and topology cell IDs disagree.")
        active_slots = np.asarray(
            [slot_by_global_id[int(value)] for value in mesh_global_ids],
            dtype=np.int32,
        )
        self.mesh = mesh
        self.topology = topology
        self.geometry = geometry
        self.worksets = selected
        self.interfaces = interfaces
        self.active_cell_slots = jnp.asarray(active_slots)
        self.discretization = discretization
        self.constraints = constraints_
        self.epoch_id = canonical_fingerprint(
            {
                "kind": "finite-element-hp-epoch",
                "mesh": mesh.mesh_id,
                "topology": topology.plan_id,
                "geometry": geometry.geometry_id,
                "worksets": selected.plan_id,
                "interfaces": interfaces.plan_id,
                "active_cell_slots": array_tree_fingerprint(active_slots),
                "discretization": None
                if discretization is None
                else discretization.prepared_id,
                "constraints": [name for name, _ in constraints_],
            }
        )


class FiniteElementHPTransaction(StrictModule, NonTrainableState):
    """Rollback-safe promotion between fully prepared hp epochs."""

    accepted: FiniteElementHPEpoch
    candidate: FiniteElementHPEpoch
    lineage: FiniteElementHPLineage
    p_transfers: tuple[FiniteElementHPTransferPlan, ...]
    h_transfers: tuple[FiniteElementHPTransferPlan, ...]
    state_payload: object
    temporal_payload: object
    robustness_payload: object
    observer_payload: object
    conservation_error: Array
    admissible: Array
    geometry_valid: Array
    conservation_tolerance: float = eqx.field(static=True)
    diagnostics: tuple[str, ...] = eqx.field(static=True)
    transaction_id: str = eqx.field(static=True)

    def __init__(
        self,
        accepted: FiniteElementHPEpoch,
        candidate: FiniteElementHPEpoch,
        lineage: FiniteElementHPLineage,
        /,
        *,
        p_transfers: Sequence[FiniteElementHPTransferPlan] = (),
        h_transfers: Sequence[FiniteElementHPTransferPlan] = (),
        diagnostics: Sequence[str] = (),
        state_payload: object = (),
        temporal_payload: object = (),
        robustness_payload: object = (),
        observer_payload: object = (),
        conservation_error: ArrayLike = 0.0,
        admissible: ArrayLike = True,
        geometry_valid: ArrayLike = True,
        conservation_tolerance: float = 1.0e-10,
    ) -> None:
        if (
            not isinstance(accepted, FiniteElementHPEpoch)
            or not isinstance(candidate, FiniteElementHPEpoch)
            or not isinstance(lineage, FiniteElementHPLineage)
        ):
            raise TypeError("hp transaction requires prepared epochs and one lineage.")
        source = accepted.topology
        target = candidate.topology
        if (
            source.capacity != target.capacity
            or lineage.source_topology_id != source.topology_id
            or lineage.target_topology_id != target.topology_id
        ):
            raise ValueError("hp transaction epoch and lineage identities disagree.")
        p_transfers_ = tuple(p_transfers)
        h_transfers_ = tuple(h_transfers)
        if any(
            not isinstance(value, FiniteElementHPTransferPlan)
            for value in p_transfers_ + h_transfers_
        ):
            raise TypeError("hp transaction transfers have invalid types.")
        if any(value.transfer_kind != "p" for value in p_transfers_) or any(
            value.transfer_kind not in ("h-refinement", "h-coarsening")
            for value in h_transfers_
        ):
            raise ValueError("hp transaction transfer roles are inconsistent.")
        for transfer in p_transfers_ + h_transfers_:
            if (
                transfer.source_topology_id != source.topology_id
                or transfer.target_topology_id != target.topology_id
                or transfer.source_plan_id != source.plan_id
                or transfer.target_plan_id != target.plan_id
            ):
                raise ValueError("hp transaction transfer identities disagree.")
        diagnostics_ = tuple(str(value) for value in diagnostics)
        conservation = jnp.asarray(conservation_error)
        admissible_ = jnp.asarray(admissible, dtype=jnp.bool_)
        geometry_valid_ = jnp.asarray(geometry_valid, dtype=jnp.bool_)
        tolerance = float(conservation_tolerance)
        if (
            conservation.shape != ()
            or admissible_.shape != ()
            or geometry_valid_.shape != ()
            or not np.isfinite(tolerance)
            or tolerance < 0.0
        ):
            raise ValueError("hp transaction acceptance evidence is invalid.")
        self.accepted = accepted
        self.candidate = candidate
        self.lineage = lineage
        self.p_transfers = p_transfers_
        self.h_transfers = h_transfers_
        self.diagnostics = diagnostics_
        self.state_payload = state_payload
        self.temporal_payload = temporal_payload
        self.robustness_payload = robustness_payload
        self.observer_payload = observer_payload
        self.conservation_error = conservation
        self.admissible = admissible_
        self.geometry_valid = geometry_valid_
        self.conservation_tolerance = tolerance
        self.transaction_id = canonical_fingerprint(
            {
                "kind": "finite-element-hp-transaction",
                "accepted": accepted.epoch_id,
                "candidate": candidate.epoch_id,
                "lineage": lineage.lineage_id,
                "p_transfers": [value.transfer_id for value in p_transfers_],
                "h_transfers": [value.transfer_id for value in h_transfers_],
                "diagnostics": list(diagnostics_),
                "state_payload": array_tree_fingerprint(state_payload),
                "temporal_payload": array_tree_fingerprint(temporal_payload),
                "robustness_payload": array_tree_fingerprint(robustness_payload),
                "observer_payload": array_tree_fingerprint(observer_payload),
                "conservation_tolerance": tolerance,
            }
        )

    def rollback(self, /) -> FiniteElementHPEpoch:
        return self.accepted

    def promote(self, candidate_accepted: bool, /) -> FiniteElementHPEpoch:
        if not isinstance(candidate_accepted, (bool, np.bool_)):
            raise TypeError("hp candidate promotion is one explicit host decision.")
        evidence_accepted = bool(
            np.asarray(self.admissible)
            & np.asarray(self.geometry_valid)
            & (
                abs(float(np.asarray(self.conservation_error)))
                <= self.conservation_tolerance
            )
        )
        return (
            self.candidate
            if bool(candidate_accepted) and evidence_accepted
            else self.accepted
        )


class FiniteElementHPRefinementResult(StrictModule, NonTrainableState):
    topology: FiniteElementHPTopology
    geometry: FiniteElementHPGeometry
    lineage: FiniteElementHPLineage
    requested_slots: Array
    closure_slots: Array
    result_id: str = eqx.field(static=True)

    def __init__(
        self,
        topology: FiniteElementHPTopology,
        geometry: FiniteElementHPGeometry,
        lineage: FiniteElementHPLineage,
        requested_slots: ArrayLike,
        closure_slots: ArrayLike,
        /,
    ) -> None:
        requested = jnp.asarray(requested_slots, dtype=jnp.int32)
        closure = jnp.asarray(closure_slots, dtype=jnp.int32)
        self.topology = topology
        self.geometry = geometry
        self.lineage = lineage
        self.requested_slots = requested
        self.closure_slots = closure
        self.result_id = canonical_fingerprint(
            {
                "kind": "finite-element-hp-refinement-result",
                "topology": topology.plan_id,
                "geometry": geometry.geometry_id,
                "lineage": lineage.lineage_id,
                "requested": array_tree_fingerprint(np.asarray(requested)),
                "closure": array_tree_fingerprint(np.asarray(closure)),
            }
        )


def initial_finite_element_hp_topology(
    mesh: CellMesh,
    degree: int | tuple[int, ...],
    capacity: int,
    /,
) -> tuple[FiniteElementHPTopology, FiniteElementHPGeometry]:
    if not isinstance(mesh, CellMesh) or len(mesh.blocks) == 0:
        raise TypeError("Initial hp topology requires a non-empty CellMesh.")
    kinds = {block.cell_kind for block in mesh.blocks}
    if len(kinds) != 1:
        raise ValueError(
            "Initial hp topology requires only quadrilateral or hexahedron blocks."
        )
    kind = parse(next(iter(kinds)), FiniteElementHPCellKind, "cell_kind")
    match kind:
        case "quadrilateral":
            dimension = 2
        case "hexahedron":
            dimension = 3
        case _:
            assert_never(kind)
    degrees = (
        (int(degree),) * dimension
        if isinstance(degree, (int, np.integer))
        else tuple(degree)
    )
    cell_vertices = np.concatenate(
        tuple(np.asarray(block.vertices, dtype=np.int32) for block in mesh.blocks), axis=0
    )
    global_ids = np.concatenate(
        tuple(np.asarray(block.global_ids, dtype=np.int64) for block in mesh.blocks),
        axis=0,
    )
    count = global_ids.size
    capacity_ = int(capacity)
    if len(degrees) != dimension or min(degrees) < 1 or capacity_ < count:
        raise ValueError("Initial hp degree or capacity is invalid.")
    identifiers = np.full((capacity_,), -1, dtype=np.int64)
    identifiers[:count] = global_ids
    allocated = np.zeros((capacity_,), dtype=np.bool_)
    allocated[:count] = True
    active = allocated.copy()
    cell_degrees = np.zeros((capacity_, dimension), dtype=np.int32)
    cell_degrees[:count] = degrees
    topology = FiniteElementHPTopology(
        kind,
        mesh.topology_id,
        identifiers,
        allocated,
        active,
        cell_degrees,
    )
    vertex_count = 4 if dimension == 2 else 8
    geometry_vertices = np.zeros(
        (capacity_, vertex_count, mesh.coordinates.shape[1]), dtype=mesh.coordinates.dtype
    )
    geometry_vertices[:count] = np.asarray(mesh.coordinates)[cell_vertices]
    lower = np.zeros((capacity_, dimension), dtype=np.float64)
    upper = np.zeros((capacity_, dimension), dtype=np.float64)
    upper[:count] = 1.0
    return topology, FiniteElementHPGeometry(topology, geometry_vertices, lower, upper)


def refine_tensor_hp_cells(
    topology: FiniteElementHPTopology,
    geometry: FiniteElementHPGeometry,
    marked_cell_ids: ArrayLike,
    /,
    *,
    coordinate_evaluator: Callable[[int, np.ndarray], np.ndarray] | None = None,
    target_degrees: ArrayLike | None = None,
) -> FiniteElementHPRefinementResult:
    if geometry.topology_id != topology.topology_id:
        raise ValueError("hp refinement topology and geometry identities disagree.")
    marked_ids = np.asarray(marked_cell_ids, dtype=np.int64)
    identifiers = np.array(topology.cell_global_ids, dtype=np.int64, copy=True)
    allocated = np.array(topology.allocated, dtype=np.bool_, copy=True)
    active = np.array(topology.active, dtype=np.bool_, copy=True)
    degrees = np.array(topology.cell_degrees, dtype=np.int32, copy=True)
    roots = np.array(topology.root_cell_ids, dtype=np.int64, copy=True)
    paths = np.array(topology.path_codes, dtype=np.int64, copy=True)
    levels = np.array(topology.levels, dtype=np.int32, copy=True)
    parents = np.array(topology.parent_slots, dtype=np.int32, copy=True)
    children = np.array(topology.child_slots, dtype=np.int32, copy=True)
    child_valid = np.array(topology.child_valid, dtype=np.bool_, copy=True)
    vertices = np.array(geometry.cell_vertices, copy=True)
    lower = np.array(geometry.reference_lower, copy=True)
    upper = np.array(geometry.reference_upper, copy=True)
    active_slots = np.flatnonzero(active)
    slot_by_id = {int(identifiers[slot]): int(slot) for slot in active_slots}
    unknown = set(marked_ids.tolist()) - set(slot_by_id)
    if marked_ids.ndim != 1 or np.unique(marked_ids).size != marked_ids.size or unknown:
        raise ValueError(f"Marked hp cell IDs are invalid: {sorted(unknown)!r}.")
    requested = np.asarray(
        sorted(
            (slot_by_id[int(value)] for value in marked_ids),
            key=lambda slot: (
                _host_integer(roots[_host_integer(slot, "cell slot")], "root cell ID"),
                _host_integer(paths[_host_integer(slot, "cell slot")], "path code"),
            ),
        ),
        dtype=np.int32,
    )
    required = requested.size * topology.child_capacity
    free = np.flatnonzero(~allocated)
    if free.size < required:
        raise ValueError("hp refinement exceeds the fixed cell capacity.")
    requested_degrees = (
        None if target_degrees is None else np.asarray(target_degrees, dtype=np.int32)
    )
    if requested_degrees is not None and requested_degrees.shape != (
        requested.size,
        topology.dimension,
    ):
        raise ValueError("target_degrees must contain one tuple per marked cell.")
    next_global = int(np.max(identifiers[allocated], initial=-1)) + 1
    relation_source = []
    relation_target = []
    relation_names = []
    unchanged = [slot for slot in active_slots if slot not in set(requested.tolist())]
    for slot in unchanged:
        relation_source.append(int(slot))
        relation_target.append(int(slot))
        relation_names.append("unchanged")
    free_cursor = 0
    corners = _corner_points(topology.dimension)
    for marked_index, parent_value in enumerate(requested.tolist()):
        parent = int(parent_value)
        active[parent] = False
        parent_degree = degrees[parent].copy()
        degrees[parent] = 0
        for ordinal in range(topology.child_capacity):
            child = int(free[free_cursor])
            free_cursor += 1
            child_lower, child_upper = _child_bounds(
                lower[parent], upper[parent], ordinal
            )
            local_points = child_lower + corners * (child_upper - child_lower)
            if coordinate_evaluator is None:
                parent_points = (local_points - lower[parent]) / (
                    upper[parent] - lower[parent]
                )
                child_vertices = _multilinear_map(vertices[parent], parent_points)
            else:
                child_vertices = np.asarray(coordinate_evaluator(parent, local_points))
            if child_vertices.shape != vertices[child].shape or np.any(
                ~np.isfinite(child_vertices)
            ):
                raise ValueError("coordinate_evaluator returned invalid child vertices.")
            identifiers[child] = next_global
            next_global += 1
            allocated[child] = True
            active[child] = True
            degrees[child] = (
                parent_degree
                if requested_degrees is None
                else requested_degrees[marked_index]
            )
            roots[child] = roots[parent]
            paths[child] = paths[parent] * topology.child_capacity + ordinal + 1
            levels[child] = levels[parent] + 1
            parents[child] = parent
            children[parent, ordinal] = child
            child_valid[parent, ordinal] = True
            vertices[child] = child_vertices
            lower[child] = child_lower
            upper[child] = child_upper
            relation_source.append(parent)
            relation_target.append(child)
            relation_names.append("refinement")
    new_topology = FiniteElementHPTopology(
        topology.cell_kind,
        canonical_fingerprint(
            {
                "kind": "finite-element-hp-refined-topology",
                "source": topology.plan_id,
                "marked": marked_ids.tolist(),
            }
        ),
        identifiers,
        allocated,
        active,
        degrees,
        root_cell_ids=roots,
        path_codes=paths,
        levels=levels,
        parent_slots=parents,
        child_slots=children,
        child_valid=child_valid,
    )
    new_geometry = FiniteElementHPGeometry(new_topology, vertices, lower, upper)
    if finite_element_hp_balance_error(new_topology, new_geometry) > 1:
        raise ValueError(
            "hp refinement violates 2:1 balance; close marked IDs before refinement."
        )
    lineage = FiniteElementHPLineage(
        topology.topology_id,
        new_topology.topology_id,
        topology.capacity,
        new_topology.capacity,
        np.asarray(relation_source, dtype=np.int32),
        np.asarray(relation_target, dtype=np.int32),
        # ty: ignore[invalid-argument-type]
        tuple(relation_names),
    )
    return FiniteElementHPRefinementResult(
        new_topology,
        new_geometry,
        lineage,
        requested,
        np.empty((0,), dtype=np.int32),
    )


def coarsen_tensor_hp_cells(
    topology: FiniteElementHPTopology,
    geometry: FiniteElementHPGeometry,
    parent_cell_ids: ArrayLike,
    /,
) -> FiniteElementHPRefinementResult:
    if geometry.topology_id != topology.topology_id:
        raise ValueError("hp coarsening topology and geometry identities disagree.")
    parent_ids = np.asarray(parent_cell_ids, dtype=np.int64)
    identifiers = np.array(topology.cell_global_ids, dtype=np.int64, copy=True)
    allocated = np.array(topology.allocated, dtype=np.bool_, copy=True)
    active = np.array(topology.active, dtype=np.bool_, copy=True)
    degrees = np.array(topology.cell_degrees, dtype=np.int32, copy=True)
    roots = np.array(topology.root_cell_ids, dtype=np.int64, copy=True)
    paths = np.array(topology.path_codes, dtype=np.int64, copy=True)
    levels = np.array(topology.levels, dtype=np.int32, copy=True)
    parents = np.array(topology.parent_slots, dtype=np.int32, copy=True)
    children = np.array(topology.child_slots, dtype=np.int32, copy=True)
    child_valid = np.array(topology.child_valid, dtype=np.bool_, copy=True)
    slot_by_id = {int(identifiers[slot]): int(slot) for slot in np.flatnonzero(allocated)}
    unknown = set(parent_ids.tolist()) - set(slot_by_id)
    if parent_ids.ndim != 1 or np.unique(parent_ids).size != parent_ids.size or unknown:
        raise ValueError(f"Coarsening parent IDs are invalid: {sorted(unknown)!r}.")
    selected = np.asarray(
        sorted(
            (slot_by_id[int(value)] for value in parent_ids),
            key=lambda slot: (
                _host_integer(roots[_host_integer(slot, "cell slot")], "root cell ID"),
                _host_integer(paths[_host_integer(slot, "cell slot")], "path code"),
            ),
        ),
        dtype=np.int32,
    )
    relation_source = []
    relation_target = []
    relation_names = []
    selected_children: set[int] = set()
    for parent_value in selected.tolist():
        parent = int(parent_value)
        local_children = children[parent, child_valid[parent]]
        if (
            local_children.size != topology.child_capacity
            or active[parent]
            or np.any(~active[local_children])
            or np.any(np.any(child_valid[local_children], axis=1))
        ):
            raise ValueError(
                "Coarsening requires one complete active leaf sibling family."
            )
        parent_degree = np.min(degrees[local_children], axis=0)
        active[parent] = True
        degrees[parent] = parent_degree
        for child in local_children:
            child = int(child)
            selected_children.add(child)
            active[child] = False
            degrees[child] = 0
            relation_source.append(child)
            relation_target.append(parent)
            relation_names.append("coarsening")
    for slot in np.flatnonzero(np.asarray(topology.active)):
        if int(slot) not in selected_children:
            relation_source.append(int(slot))
            relation_target.append(int(slot))
            relation_names.append("unchanged")
    new_topology = FiniteElementHPTopology(
        topology.cell_kind,
        canonical_fingerprint(
            {
                "kind": "finite-element-hp-coarsened-topology",
                "source": topology.plan_id,
                "parents": parent_ids.tolist(),
            }
        ),
        identifiers,
        allocated,
        active,
        degrees,
        root_cell_ids=roots,
        path_codes=paths,
        levels=levels,
        parent_slots=parents,
        child_slots=children,
        child_valid=child_valid,
    )
    new_geometry = FiniteElementHPGeometry(
        new_topology,
        geometry.cell_vertices,
        geometry.reference_lower,
        geometry.reference_upper,
    )
    if finite_element_hp_balance_error(new_topology, new_geometry) > 1:
        raise ValueError("hp coarsening would violate the 2:1 face-balance rule.")
    lineage = FiniteElementHPLineage(
        topology.topology_id,
        new_topology.topology_id,
        topology.capacity,
        new_topology.capacity,
        np.asarray(relation_source, dtype=np.int32),
        np.asarray(relation_target, dtype=np.int32),
        # ty: ignore[invalid-argument-type]
        tuple(relation_names),
    )
    return FiniteElementHPRefinementResult(
        new_topology,
        new_geometry,
        lineage,
        selected,
        np.empty((0,), dtype=np.int32),
    )


def _forest_lattice(
    topology: FiniteElementHPTopology,
    geometry: FiniteElementHPGeometry,
    /,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Exact integer root-lattice boxes and welded root-corner IDs for every slot.

    Refinement halves each reference axis at most once per level, so every box
    coordinate is an exact dyadic multiple of ``2**-depth``. Root corners inherit
    their bitwise-identical source-mesh coordinates, so exact equality welds the
    conforming root mesh without tolerance.
    """

    if geometry.topology_id != topology.topology_id:
        raise ValueError("hp lattice topology and geometry disagree.")
    allocated = np.asarray(topology.allocated)
    depth = int(np.max(np.asarray(topology.levels)[allocated]))
    if topology.dimension * depth > 62:
        raise ValueError("hp forest depth exceeds the exact integer lattice.")
    lower = np.ldexp(np.asarray(geometry.reference_lower, dtype=np.float64), depth)
    upper = np.ldexp(np.asarray(geometry.reference_upper, dtype=np.float64), depth)
    if np.any(lower != np.floor(lower)) or np.any(upper != np.floor(upper)):
        raise ValueError("hp reference boxes must be dyadic at the forest depth.")
    root_slots = np.flatnonzero(allocated & (np.asarray(topology.parent_slots) < 0))
    root_ids = np.asarray(topology.root_cell_ids)[root_slots]
    root_corners = np.asarray(geometry.cell_vertices)[root_slots]
    _, welded = np.unique(
        root_corners.reshape((-1, root_corners.shape[2])),
        axis=0,
        return_inverse=True,
    )
    welded = welded.reshape(root_corners.shape[:2]).astype(np.int64)
    ordered = np.sort(welded, axis=1)
    if np.any(ordered[:, 1:] == ordered[:, :-1]):
        raise ValueError("hp root cells must have distinct corner vertices.")
    order = np.argsort(root_ids)
    root_row = order[
        np.minimum(
            np.searchsorted(root_ids[order], np.asarray(topology.root_cell_ids)),
            root_ids.size - 1,
        )
    ]
    corner_ids = np.where(allocated[:, None], welded[root_row], -1)
    return depth, lower.astype(np.int64), upper.astype(np.int64), corner_ids


def _lattice_vertex_keys(
    points: np.ndarray,
    corner_ids: np.ndarray,
    size: int,
    /,
) -> np.ndarray:
    """Root-independent exact keys of lattice points.

    A point is keyed by its sorted nonzero multilinear weight numerators over the
    welded root corners. Points on shared root faces, edges, or corners involve
    only the shared corners, so every root containing them produces one key.
    """

    corners = _corner_points(points.shape[-1]).astype(np.bool_)
    weights = np.prod(
        np.where(corners, points[..., None, :], size - points[..., None, :]),
        axis=-1,
    )
    identifiers = np.where(weights != 0, corner_ids, np.iinfo(np.int64).max)
    order = np.argsort(identifiers, axis=-1, kind="stable")
    return np.concatenate(
        (
            np.take_along_axis(identifiers, order, axis=-1),
            np.take_along_axis(weights, order, axis=-1),
        ),
        axis=-1,
    )


def hp_active_cell_mesh(
    topology: FiniteElementHPTopology,
    geometry: FiniteElementHPGeometry,
    /,
    *,
    numeric_version: str = "hp-active",
) -> tuple[CellMesh, tuple[tuple[int, ...], ...], Array]:
    """Weld active leaves by exact lattice keys in canonical tree order."""

    if geometry.topology_id != topology.topology_id:
        raise ValueError("hp active mesh topology and geometry disagree.")
    depth, lower, upper, corner_ids = _forest_lattice(topology, geometry)
    active = np.flatnonzero(np.asarray(topology.active))
    ordered = active[
        np.lexsort(
            (
                np.asarray(topology.path_codes)[active],
                np.asarray(topology.root_cell_ids)[active],
            )
        )
    ]
    corners = _corner_points(topology.dimension).astype(np.int64)
    points = (
        lower[ordered][:, None, :]
        + corners[None, :, :] * (upper[ordered] - lower[ordered])[:, None, :]
    )
    keys = _lattice_vertex_keys(points, corner_ids[ordered][:, None, :], 1 << depth)
    _, first, inverse = np.unique(
        keys.reshape((-1, keys.shape[-1])),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    rank = np.empty(first.shape, dtype=np.int64)
    rank[np.argsort(first, kind="stable")] = np.arange(first.size)
    cells = rank[inverse.reshape((-1,))].reshape(points.shape[:2]).astype(np.int32)
    vertices = np.asarray(geometry.cell_vertices)[ordered]
    coordinates = vertices.reshape((-1, vertices.shape[2]))[np.sort(first)]
    degree_rows, degree_index = np.unique(
        np.asarray(topology.cell_degrees)[ordered], axis=0, return_inverse=True
    )
    degree_index = degree_index.reshape((-1,))
    identifiers = np.asarray(topology.cell_global_ids)[ordered]
    degrees = tuple(tuple(int(value) for value in row) for row in degree_rows)
    members = tuple(
        np.flatnonzero(degree_index == index) for index in range(len(degrees))
    )
    blocks = tuple(
        CellBlock(
            f"hp-{topology.cell_kind}-{'x'.join(str(value) for value in degree)}",
            topology.cell_kind,
            cells[member],
            global_ids=identifiers[member].astype(np.int64),
        )
        for degree, member in zip(degrees, members, strict=True)
    )
    mesh = CellMesh(coordinates, blocks, numeric_version=numeric_version)
    slot_routes = np.concatenate(tuple(ordered[member] for member in members))
    return mesh, degrees, jnp.asarray(slot_routes.astype(np.int32))


def _facet_vertices(
    topology: FiniteElementHPTopology,
    geometry: FiniteElementHPGeometry,
    slot: int,
    local_facet: int,
    /,
) -> np.ndarray:
    indices = _cell_facets(topology.cell_kind)[local_facet]
    return np.asarray(geometry.cell_vertices)[slot, np.asarray(indices)]


def _facet_contains(coarse: np.ndarray, fine: np.ndarray, tolerance: float, /) -> bool:
    if coarse.shape[1] == 2:
        start = coarse[0]
        tangent = coarse[-1] - start
        denominator = float(np.dot(tangent, tangent))
        if denominator <= tolerance**2:
            return False
        parameters = (fine - start) @ tangent / denominator
        residual = fine - (start + parameters[:, None] * tangent)
        return bool(
            np.max(np.linalg.norm(residual, axis=1), initial=0.0) <= tolerance
            and np.min(parameters, initial=0.0) >= -tolerance
            and np.max(parameters, initial=1.0) <= 1.0 + tolerance
        )
    origin = coarse[0]
    first = coarse[1] - origin
    second = coarse[-1] - origin
    basis = np.stack((first, second), axis=1)
    if np.linalg.matrix_rank(basis, tol=tolerance) < 2:
        return False
    parameters, _, _, _ = np.linalg.lstsq(basis, (fine - origin).T, rcond=None)
    reconstructed = origin + (basis @ parameters).T
    return bool(
        np.max(np.linalg.norm(reconstructed - fine, axis=1), initial=0.0) <= tolerance
        and np.min(parameters, initial=0.0) >= -tolerance
        and np.max(parameters, initial=1.0) <= 1.0 + tolerance
    )


def _row_join(table: np.ndarray, queries: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
    """Return every ``(table_index, query_index)`` pair of identical integer rows."""

    _, inverse = np.unique(
        np.concatenate((table, queries), axis=0), axis=0, return_inverse=True
    )
    inverse = inverse.reshape((-1,))
    table_ids = inverse[: table.shape[0]]
    query_ids = inverse[table.shape[0] :]
    order = np.argsort(table_ids, kind="stable")
    ordered = table_ids[order]
    left = np.searchsorted(ordered, query_ids, side="left")
    counts = np.searchsorted(ordered, query_ids, side="right") - left
    query_index = np.repeat(np.arange(query_ids.size), counts)
    offsets = np.arange(query_index.size) - np.repeat(np.cumsum(counts) - counts, counts)
    return order[np.repeat(left, counts) + offsets], query_index


def _forest_facet_rows(
    topology: FiniteElementHPTopology,
    geometry: FiniteElementHPGeometry,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Canonical plane keys and in-plane lattice rectangles of every active facet.

    Row layout: ``(on_root_face, root, axis, plane, face_ids[4], u0, u1, v0, v1)``.
    Facets inside one root use that root's lattice; facets on a root face use a
    frame fixed by welded corner IDs (origin at the smallest ID, first axis toward
    its smaller-ID neighbor), which both roots sharing the face agree on.
    Facets are enumerated slot-major in ascending active-slot order.
    """

    depth, lower, upper, corner_ids = _forest_lattice(topology, geometry)
    size = 1 << depth
    active = np.flatnonzero(np.asarray(topology.active))
    low, high = lower[active], upper[active]
    roots = np.asarray(topology.root_cell_ids)[active]
    corners = _corner_points(topology.dimension).astype(np.int64)
    facet_count = len(_cell_facets(topology.cell_kind))
    rows = np.full((facet_count, active.size, 12), -1, dtype=np.int64)
    rows[:, :, 10:12] = 0
    for local_facet in range(facet_count):
        axis, side, tangents = _tensor_facet_axis_side(topology.cell_kind, local_facet)
        plane = high[:, axis] if side else low[:, axis]
        on_face = plane == (size if side else 0)
        face = np.flatnonzero(corners[:, axis] == side)
        face_ids = corner_ids[active][:, face]
        face_bits = corners[face][:, list(tangents)]
        origin_bits = face_bits[np.argmin(face_ids, axis=1)]
        axes = np.broadcast_to(np.asarray(tangents), (active.size, len(tangents)))
        if len(tangents) == 2:
            by_bits = np.empty((2, 2), dtype=np.int64)
            by_bits[face_bits[:, 0], face_bits[:, 1]] = np.arange(face.size)
            row_index = np.arange(active.size)
            first = face_ids[row_index, by_bits[1 - origin_bits[:, 0], origin_bits[:, 1]]]
            second = face_ids[
                row_index, by_bits[origin_bits[:, 0], 1 - origin_bits[:, 1]]
            ]
            swap = (on_face & (second < first))[:, None]
            axes = np.where(swap, axes[:, ::-1], axes)
            origin_bits = np.where(swap, origin_bits[:, ::-1], origin_bits)
        for frame_axis in range(len(tangents)):
            chosen = axes[:, frame_axis : frame_axis + 1]
            start = np.take_along_axis(low, chosen, axis=1)[:, 0]
            stop = np.take_along_axis(high, chosen, axis=1)[:, 0]
            flip = on_face & (origin_bits[:, frame_axis] == 1)
            rows[local_facet, :, 8 + 2 * frame_axis] = np.where(flip, size - stop, start)
            rows[local_facet, :, 9 + 2 * frame_axis] = np.where(flip, size - start, stop)
        rows[local_facet, :, 0] = on_face
        rows[local_facet, :, 1] = np.where(on_face, -1, roots)
        rows[local_facet, :, 2] = np.where(on_face, -1, axis)
        rows[local_facet, :, 3] = np.where(on_face, -1, plane)
        rows[local_facet, :, 4 : 4 + face.size] = np.where(
            on_face[:, None], np.sort(face_ids, axis=1), -1
        )
    slots = np.repeat(active, facet_count)
    local = np.tile(np.arange(facet_count), active.size)
    return slots, local, np.swapaxes(rows, 0, 1).reshape((-1, 12))


def _forest_facet_adjacency(
    rows: np.ndarray,
    slots: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Return conforming facet pairs and strict ``(coarse, fine)`` containments.

    Leaf facets on one side of a plane are disjoint dyadic rectangles, so a
    strictly larger facet containing a finer one is the aligned rectangle of one
    of the finitely many facet size classes; each class costs one sorted row join.
    """

    _, inverse, counts = np.unique(rows, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape((-1,))
    paired = np.flatnonzero(counts[inverse] == 2)
    conforming = paired[np.argsort(inverse[paired], kind="stable")].reshape((-1, 2))
    conforming = conforming[slots[conforming[:, 0]] != slots[conforming[:, 1]]]
    width = rows[:, 9] - rows[:, 8]
    height = rows[:, 11] - rows[:, 10]
    contained = [np.empty((0, 2), dtype=np.int64)]
    for class_width, class_height in np.unique(np.stack((width, height), axis=1), axis=0):
        fine = np.flatnonzero(
            (width <= class_width)
            & (height <= class_height)
            & ((width < class_width) | (height < class_height))
        )
        if fine.size == 0:
            continue
        coarse = np.flatnonzero((width == class_width) & (height == class_height))
        queries = rows[fine].copy()
        queries[:, 8] -= queries[:, 8] % class_width
        queries[:, 9] = queries[:, 8] + class_width
        if class_height:
            queries[:, 10] -= queries[:, 10] % class_height
            queries[:, 11] = queries[:, 10] + class_height
        table_index, query_index = _row_join(rows[coarse], queries)
        contained.append(np.stack((coarse[table_index], fine[query_index]), axis=1))
    containment = np.concatenate(contained, axis=0)
    containment = containment[slots[containment[:, 0]] != slots[containment[:, 1]]]
    return conforming, containment


def finite_element_hp_balance_error(
    topology: FiniteElementHPTopology,
    geometry: FiniteElementHPGeometry,
    /,
) -> int:
    """Return the largest refinement-level jump across adjacent leaf facets."""

    slots, _, rows = _forest_facet_rows(topology, geometry)
    conforming, containment = _forest_facet_adjacency(rows, slots)
    pairs = np.concatenate((conforming, containment), axis=0)
    levels = np.asarray(topology.levels).astype(np.int64)
    jumps = np.abs(levels[slots[pairs[:, 0]]] - levels[slots[pairs[:, 1]]])
    return int(np.max(jumps, initial=0))


def finite_element_hp_interface_plan(
    topology: FiniteElementHPTopology,
    geometry: FiniteElementHPGeometry,
    /,
) -> FiniteElementHPInterfacePlan:
    """Build a canonical leaf-facet overlay, including one-to-many mortar patches."""

    if geometry.topology_id != topology.topology_id:
        raise ValueError("hp interface topology and geometry disagree.")
    roots = np.asarray(topology.root_cell_ids)
    paths = np.asarray(topology.path_codes)
    slots, local, facet_rows = _forest_facet_rows(topology, geometry)
    conforming, containment = _forest_facet_adjacency(facet_rows, slots)
    used = np.zeros(slots.shape, dtype=np.bool_)
    rows: list[tuple[int, int, int, int, str, int, int]] = []
    for left, right in conforming:
        if (roots[slots[right]], paths[slots[right]]) < (
            roots[slots[left]],
            paths[slots[left]],
        ):
            left, right = right, left
        rows.append(
            (
                int(slots[left]),
                int(slots[right]),
                int(local[left]),
                int(local[right]),
                "conforming",
                0,
                1,
            )
        )
    used[conforming.reshape((-1,))] = True
    containment = containment[~used[containment[:, 0]] & ~used[containment[:, 1]]]
    expected = 2 if topology.dimension == 2 else 4
    coarse_facets, coarse_group, child_totals = np.unique(
        containment[:, 0], return_inverse=True, return_counts=True
    )
    coarse_group = coarse_group.reshape((-1,))
    for group, coarse in enumerate(coarse_facets):
        if child_totals[group] != expected:
            continue
        children = containment[coarse_group == group, 1]
        children = children[
            np.lexsort((local[children], paths[slots[children]], roots[slots[children]]))
        ]
        for child, fine in enumerate(children):
            rows.append(
                (
                    int(slots[coarse]),
                    int(slots[fine]),
                    int(local[coarse]),
                    int(local[fine]),
                    "mortar",
                    child,
                    expected,
                )
            )
        used[children] = True
        used[coarse] = True
    for index in np.flatnonzero(~used):
        rows.append((int(slots[index]), -1, int(local[index]), -1, "exterior", 0, 1))
    rows.sort(
        key=lambda row: (
            int(roots[row[0]]),
            int(paths[row[0]]),
            row[2],
            row[4],
            row[5],
        )
    )
    return FiniteElementHPInterfacePlan(
        topology,
        np.asarray([row[0] for row in rows], dtype=np.int32),
        np.asarray([row[1] for row in rows], dtype=np.int32),
        np.asarray([row[2] for row in rows], dtype=np.int32),
        np.asarray([row[3] for row in rows], dtype=np.int32),
        # ty: ignore[invalid-argument-type]
        tuple(row[4] for row in rows),
        child_indices=np.asarray([row[5] for row in rows], dtype=np.int32),
        child_counts=np.asarray([row[6] for row in rows], dtype=np.int32),
    )


def balanced_hp_refinement_ids(
    topology: FiniteElementHPTopology,
    interfaces: FiniteElementHPInterfacePlan,
    marked_cell_ids: ArrayLike,
    /,
) -> tuple[Array, Array]:
    """Close a requested refinement set under the deterministic 2:1 face rule."""

    identifiers = np.asarray(topology.cell_global_ids, dtype=np.int64)
    levels = np.asarray(topology.levels, dtype=np.int32)
    active = np.asarray(topology.active, dtype=np.bool_)
    roots = np.asarray(topology.root_cell_ids, dtype=np.int64)
    paths = np.asarray(topology.path_codes, dtype=np.int64)
    slot_by_id = {int(identifiers[slot]): int(slot) for slot in np.flatnonzero(active)}
    marked = np.asarray(marked_cell_ids, dtype=np.int64)
    unknown = set(marked.tolist()) - set(slot_by_id)
    if marked.ndim != 1 or np.unique(marked).size != marked.size or unknown:
        raise ValueError(f"Marked refinement IDs are invalid: {sorted(unknown)!r}.")
    requested = {slot_by_id[int(value)] for value in marked}
    closure = set(requested)
    changed = True
    owners = np.asarray(interfaces.owner_slots, dtype=np.int32)
    neighbors = np.asarray(interfaces.neighbor_slots, dtype=np.int32)
    valid = np.asarray(interfaces.valid, dtype=np.bool_)
    while changed:
        changed = False
        for owner_value, neighbor_value in zip(
            owners[valid].tolist(), neighbors[valid].tolist(), strict=True
        ):
            owner = int(owner_value)
            neighbor = int(neighbor_value)
            if neighbor < 0:
                continue
            owner_target = levels[owner] + (1 if owner in closure else 0)
            neighbor_target = levels[neighbor] + (1 if neighbor in closure else 0)
            if owner_target > neighbor_target + 1 and neighbor not in closure:
                closure.add(neighbor)
                changed = True
            if neighbor_target > owner_target + 1 and owner not in closure:
                closure.add(owner)
                changed = True
    np.asarray(
        sorted(
            requested,
            key=lambda slot: (
                _host_integer(roots[_host_integer(slot, "cell slot")], "root cell ID"),
                _host_integer(paths[_host_integer(slot, "cell slot")], "path code"),
            ),
        ),
        dtype=np.int32,
    )
    added_slots = np.asarray(
        sorted(
            closure - requested,
            key=lambda slot: (
                _host_integer(roots[_host_integer(slot, "cell slot")], "root cell ID"),
                _host_integer(paths[_host_integer(slot, "cell slot")], "path code"),
            ),
        ),
        dtype=np.int32,
    )
    all_ids = identifiers[
        np.asarray(
            sorted(
                closure,
                key=lambda slot: (
                    _host_integer(
                        roots[_host_integer(slot, "cell slot")], "root cell ID"
                    ),
                    _host_integer(paths[_host_integer(slot, "cell slot")], "path code"),
                ),
            ),
            dtype=np.int32,
        )
    ]
    return jnp.asarray(all_ids), jnp.asarray(added_slots)


def certify_finite_element_hp_geometry(
    topology: FiniteElementHPTopology,
    geometry: FiniteElementHPGeometry,
    interfaces: FiniteElementHPInterfacePlan,
    /,
    *,
    tolerance: float = 1.0e-10,
) -> FiniteElementHPGeometryEvidence:
    vertices = np.asarray(geometry.cell_vertices)
    active = np.asarray(topology.active)
    child_valid = np.asarray(topology.child_valid)
    children = np.asarray(topology.child_slots)
    coverage_error = 0.0
    for parent in np.flatnonzero(np.any(child_valid, axis=1)):
        local_children = children[parent, child_valid[parent]]
        if local_children.size != topology.child_capacity:
            continue
        parent_lower = np.min(vertices[parent], axis=0)
        parent_upper = np.max(vertices[parent], axis=0)
        child_lower = np.min(vertices[local_children], axis=(0, 1))
        child_upper = np.max(vertices[local_children], axis=(0, 1))
        coverage_error = max(
            coverage_error,
            float(np.max(np.abs(parent_lower - child_lower), initial=0.0)),
            float(np.max(np.abs(parent_upper - child_upper), initial=0.0)),
        )
    interface_error = 0.0
    for row in np.flatnonzero(np.asarray(interfaces.valid)):
        neighbor = int(np.asarray(interfaces.neighbor_slots)[row])
        if neighbor < 0:
            continue
        owner = int(np.asarray(interfaces.owner_slots)[row])
        owner_points = _facet_vertices(
            topology,
            geometry,
            owner,
            int(np.asarray(interfaces.owner_local_facets)[row]),
        )
        neighbor_points = _facet_vertices(
            topology,
            geometry,
            neighbor,
            int(np.asarray(interfaces.neighbor_local_facets)[row]),
        )
        relation = int(np.asarray(interfaces.relation_codes)[row])
        if relation == _HP_RELATIONS["conforming"]:
            first = np.asarray(sorted(tuple(point) for point in owner_points))
            second = np.asarray(sorted(tuple(point) for point in neighbor_points))
            interface_error = max(
                interface_error,
                float(np.max(np.abs(first - second), initial=0.0)),
            )
        elif relation == _HP_RELATIONS["mortar"] and not _facet_contains(
            owner_points, neighbor_points, tolerance
        ):
            interface_error = np.inf
    measures = []
    for slot in np.flatnonzero(active):
        cell = vertices[slot]
        if topology.dimension == 2:
            x = cell[:, 0]
            y = cell[:, 1]
            measures.append(
                0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
            )
        else:
            first = cell[1] - cell[0]
            second = cell[3] - cell[0]
            third = cell[4] - cell[0]
            measures.append(abs(float(np.linalg.det(np.stack((first, second, third))))))
    return FiniteElementHPGeometryEvidence(
        coverage_error,
        interface_error,
        min(measures, default=0.0),
        tolerance,
    )


class FiniteElementHPTraceConstraintPlan(StrictModule, NonTrainableState):
    """One sparse master-trace parameterization of broken cell coordinates.

    ``prolongation`` maps reduced (independent) coordinates to every broken
    coordinate: independent DOFs copy their own reduced column and each hanging
    DOF interpolates master DOFs through one local trace row.
    """

    prolongation: SparseLinearMap
    full_dof_count: int = eqx.field(static=True)
    reduced_dof_count: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        row_columns: ArrayLike,
        row_weights: ArrayLike,
        row_valid: ArrayLike,
        /,
        *,
        reduced_dof_count: int,
    ) -> None:
        columns = np.asarray(row_columns)
        weights = np.asarray(row_weights)
        valid = np.asarray(row_valid)
        reduced = int(reduced_dof_count)
        if (
            columns.ndim != 2
            or not np.issubdtype(columns.dtype, np.integer)
            or valid.dtype != np.bool_
            or weights.shape != columns.shape
            or valid.shape != columns.shape
            or not np.issubdtype(weights.dtype, np.inexact)
            or reduced <= 0
            or columns.shape[0] < reduced
            or np.any(~np.isfinite(weights[valid]))
            or np.any(columns[valid] < 0)
            or np.any(columns[valid] >= reduced)
            or np.any(~np.any(valid & (weights != 0.0), axis=1))
        ):
            raise ValueError("hp trace prolongation rows are invalid.")
        safe_columns = np.where(valid, columns, 0).astype(np.int32)
        safe_weights = np.where(valid, weights, 0.0)
        plan_id = canonical_fingerprint(
            {
                "kind": "finite-element-hp-trace-constraint",
                "reduced_dof_count": reduced,
                "row_columns": array_tree_fingerprint(safe_columns),
                "row_weights": array_tree_fingerprint(safe_weights),
                "row_valid": array_tree_fingerprint(valid),
            }
        )
        self.prolongation = SparseLinearMap(
            RowRelation(safe_columns, source_size=reduced, valid=valid),
            jnp.asarray(safe_weights),
            operator_id=plan_id,
        )
        self.full_dof_count = columns.shape[0]
        self.reduced_dof_count = reduced
        self.plan_id = plan_id

    @property
    def row_columns(self) -> Array:
        return self.prolongation.relation.source_indices

    @property
    def row_weights(self) -> Array:
        return self.prolongation.coefficients

    @property
    def row_valid(self) -> Array:
        return self.prolongation.relation.valid

    def expand(self, reduced: ArrayLike, /) -> Array:
        value = jnp.asarray(reduced)
        if value.ndim == 0 or value.shape[0] != self.reduced_dof_count:
            raise ValueError("Reduced trace values have incompatible shape.")
        return self.prolongation.mv(value)

    def affine_lift(self, reduced_lift: ArrayLike, /) -> Array:
        """Expand nonzero master/Dirichlet data through every hanging trace route."""

        return self.expand(reduced_lift)

    def pullback_raw(self, full_dual: ArrayLike, /) -> Array:
        value = jnp.asarray(full_dual)
        if value.ndim == 0 or value.shape[0] != self.full_dof_count:
            raise ValueError("Full trace dual has incompatible shape.")
        return self.prolongation.transpose_mv(value)


def _accumulate_trace_term(
    terms: dict[int, float | complex],
    master: int,
    weight: float | complex,
    /,
) -> None:
    total = terms.get(master, 0.0) + weight
    if total == 0.0:
        terms.pop(master, None)
    else:
        terms[master] = total


def _initial_trace_terms(
    slaves: np.ndarray,
    masters: np.ndarray,
    weights: np.ndarray,
    nonzero: np.ndarray,
    /,
) -> tuple[dict[int, dict[int, float | complex]], dict[int, dict[int, float | complex]]]:
    slave_list = slaves.tolist()
    slave_set = set(slave_list)
    is_complex = np.iscomplexobj(weights)
    resolved: dict[int, dict[int, float | complex]] = {}
    pending: dict[int, dict[int, float | complex]] = {}
    for slave_val, row_masters, row_weights, row_nz in zip(
        slave_list, masters, weights, nonzero, strict=True
    ):
        terms: dict[int, float | complex] = {}
        for master_val, weight_val in zip(
            row_masters[row_nz].tolist(), row_weights[row_nz].tolist(), strict=True
        ):
            term_weight: float | complex = (
                complex(weight_val) if is_complex else float(weight_val)
            )
            _accumulate_trace_term(terms, int(master_val), term_weight)
        if not terms:
            raise ValueError("hp trace slave rows must have at least one nonzero weight.")
        if slave_val in terms:
            raise ValueError(
                "hp trace constraints contain a cyclic or self-referential dependency."
            )
        if any(master in slave_set for master in terms):
            pending[slave_val] = terms
        else:
            resolved[slave_val] = terms
    return resolved, pending


def _substitute_resolved_masters(
    terms: dict[int, float | complex],
    resolved: dict[int, dict[int, float | complex]],
    /,
) -> dict[int, float | complex]:
    expanded: dict[int, float | complex] = {}
    for master_val, outer_weight in terms.items():
        inner = resolved.get(master_val)
        if inner is None:
            _accumulate_trace_term(expanded, master_val, outer_weight)
        else:
            for independent_master, inner_weight in inner.items():
                _accumulate_trace_term(
                    expanded, independent_master, outer_weight * inner_weight
                )
    if not expanded:
        raise ValueError("hp trace slave rows must have at least one nonzero weight.")
    return expanded


def _pack_resolved_trace_rows(
    full_count: int,
    independent: np.ndarray,
    column_by_dof: np.ndarray,
    slaves: np.ndarray,
    resolved: dict[int, dict[int, float | complex]],
    weight_dtype: np.dtype[np.inexact],
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ordered_rows: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    width = 1
    for slave_val in slaves.tolist():
        entries: list[tuple[int, float | complex]] = []
        for master_val, weight_val in resolved[slave_val].items():
            if np.asarray(weight_val, dtype=weight_dtype).item() != 0:
                entries.append((int(column_by_dof[master_val]), weight_val))
        if not entries:
            raise ValueError("hp trace slave rows must have at least one nonzero weight.")
        entries.sort(key=lambda item: item[0])
        width = max(width, len(entries))
        ordered_rows[slave_val] = (
            np.asarray([item[0] for item in entries], dtype=np.int32),
            np.asarray([item[1] for item in entries], dtype=weight_dtype),
        )
    columns = np.zeros((full_count, width), dtype=np.int32)
    row_weights = np.zeros((full_count, width), dtype=weight_dtype)
    valid = np.zeros((full_count, width), dtype=np.bool_)
    columns[independent, 0] = column_by_dof[independent]
    row_weights[independent, 0] = 1.0
    valid[independent, 0] = True
    for slave_val, (row_cols, row_w) in ordered_rows.items():
        count = row_cols.size
        columns[slave_val, :count] = row_cols
        row_weights[slave_val, :count] = row_w
        valid[slave_val, :count] = True
    return columns, row_weights, valid


def _validate_trace_chain_inputs(
    full_dof_count: int,
    slaves: np.ndarray,
    masters: np.ndarray,
    weights: np.ndarray,
    /,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    full_count = _host_integer(full_dof_count, "full_dof_count")
    slaves_ = np.asarray(slaves, dtype=np.int32)
    masters_ = np.asarray(masters, dtype=np.int32)
    weights_ = np.asarray(weights)
    if (
        full_count <= 0
        or slaves_.ndim != 1
        or masters_.ndim != 2
        or masters_.shape[1] == 0
        or weights_.shape != masters_.shape
        or not np.issubdtype(weights_.dtype, np.inexact)
        or masters_.shape[0] != slaves_.size
    ):
        raise ValueError("hp trace slave, master, or interpolation routes are invalid.")
    if (
        np.unique(slaves_).size != slaves_.size
        or np.any((slaves_ < 0) | (slaves_ >= full_count))
        or np.any((masters_ < 0) | (masters_ >= full_count))
        or np.any(~np.isfinite(weights_))
    ):
        raise ValueError("hp trace slave, master, or interpolation routes are invalid.")
    nonzero = weights_ != 0.0
    if np.any(~np.any(nonzero, axis=1)):
        raise ValueError("hp trace slave rows must have at least one nonzero weight.")
    return full_count, slaves_, masters_, weights_, nonzero


def _has_duplicate_row_masters(masters: np.ndarray, nonzero: np.ndarray, /) -> bool:
    for row_masters, row_nz in zip(masters, nonzero, strict=True):
        active = row_masters[row_nz]
        if active.size > 1 and np.unique(active).size != active.size:
            return True
    return False


def _resolve_transitive_trace_chains(
    full_dof_count: int,
    slaves: np.ndarray,
    masters: np.ndarray,
    weights: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Validate and resolve flat or transitive slave-to-master trace rows."""
    full_count, slaves_, masters_, weights_, nonzero = _validate_trace_chain_inputs(
        full_dof_count, slaves, masters, weights
    )
    independent = np.setdiff1d(np.arange(full_count, dtype=np.int32), slaves_)
    column_by_dof = np.full((full_count,), -1, dtype=np.int32)
    column_by_dof[independent] = np.arange(independent.size, dtype=np.int32)
    if not np.any(
        column_by_dof[masters_[nonzero]] < 0
    ) and not _has_duplicate_row_masters(masters_, nonzero):
        width = masters_.shape[1]
        columns = np.zeros((full_count, width), dtype=np.int32)
        row_weights = np.zeros((full_count, width), dtype=weights_.dtype)
        valid = np.zeros((full_count, width), dtype=np.bool_)
        columns[independent, 0] = column_by_dof[independent]
        row_weights[independent, 0] = 1.0
        valid[independent, 0] = True
        columns[slaves_] = np.where(nonzero, column_by_dof[masters_], 0)
        row_weights[slaves_] = np.where(nonzero, weights_, 0.0)
        valid[slaves_] = nonzero
        return columns, row_weights, valid, independent.size
    resolved, pending = _initial_trace_terms(slaves_, masters_, weights_, nonzero)
    for _ in range(slaves_.size):
        if not pending:
            break
        ready = [
            slave_val
            for slave_val, terms in pending.items()
            if pending.keys().isdisjoint(terms)
        ]
        if not ready:
            break
        for slave_val in ready:
            resolved[slave_val] = _substitute_resolved_masters(
                pending.pop(slave_val), resolved
            )
    if pending:
        raise ValueError(
            "hp trace constraints contain a cyclic or self-referential dependency."
        )
    columns, row_weights, valid = _pack_resolved_trace_rows(
        full_count, independent, column_by_dof, slaves_, resolved, weights_.dtype
    )
    return columns, row_weights, valid, independent.size


def finite_element_hp_trace_constraint_plan(
    full_dof_count: int,
    slave_dofs: ArrayLike,
    master_dofs: ArrayLike,
    interpolation: ArrayLike,
    /,
) -> FiniteElementHPTraceConstraintPlan:
    """Build one sparse master-trace prolongation from slave interpolation rows.

    Acyclic transitive slave-to-slave constraint chains are resolved onto
    independent DOFs; zero-weight master entries are inert, and cyclic or
    self-referential dependencies are rejected.
    """
    columns, row_weights, valid, reduced_dof_count = _resolve_transitive_trace_chains(
        full_dof_count,
        np.asarray(slave_dofs, dtype=np.int32),
        np.asarray(master_dofs, dtype=np.int32),
        np.asarray(interpolation),
    )
    return FiniteElementHPTraceConstraintPlan(
        columns, row_weights, valid, reduced_dof_count=reduced_dof_count
    )


def tensor_trace_interpolation(
    master_nodes: ArrayLike,
    evaluation_points: ArrayLike,
    /,
) -> Array:
    """Tabulate a tensor Lagrange master trace at arbitrary child/side points."""

    nodes = np.asarray(master_nodes)
    points = np.asarray(evaluation_points)
    if (
        nodes.ndim != 2
        or points.ndim != 2
        or nodes.shape[1] != points.shape[1]
        or nodes.shape[0] == 0
    ):
        raise ValueError("Tensor trace nodes and evaluation points are incompatible.")
    axes = tuple(np.unique(nodes[:, axis]) for axis in range(nodes.shape[1]))
    shape = tuple(values.size for values in axes)
    if int(np.prod(shape, dtype=np.int64)) != nodes.shape[0]:
        raise ValueError("Master trace nodes must form one complete tensor grid.")
    indices = np.stack(
        tuple(
            np.searchsorted(axis_values, nodes[:, axis]).astype(np.int32)
            for axis, axis_values in enumerate(axes)
        ),
        axis=1,
    )
    lexicographic = np.ravel_multi_index(indices.T, shape)
    if np.unique(lexicographic).size != nodes.shape[0]:
        raise ValueError("Master trace tensor nodes are duplicated.")
    values_by_axis = []
    for axis_values, coordinates in zip(axes, points.T, strict=True):
        differences = axis_values[:, None] - axis_values[None, :]
        np.fill_diagonal(differences, 1.0)
        barycentric = 1.0 / np.prod(differences, axis=1)
        delta = coordinates[:, None] - axis_values[None, :]
        exact = np.isclose(delta, 0.0, rtol=0.0, atol=32.0 * np.finfo(np.float64).eps)
        safe = np.where(exact, 1.0, delta)
        raw = barycentric[None, :] / safe
        denominator = np.sum(raw, axis=1, keepdims=True)
        values = raw / np.where(
            np.abs(denominator) > np.finfo(np.float64).tiny, denominator, 1.0
        )
        for row in np.flatnonzero(np.any(exact, axis=1)):
            values[row] = 0.0
            values[row, int(np.argmax(exact[row]))] = 1.0
        values_by_axis.append(values)
    tensor_values = np.ones((points.shape[0],) + shape, dtype=np.float64)
    for axis, values in enumerate(values_by_axis):
        reshape = (
            (points.shape[0],)
            + (1,) * axis
            + (shape[axis],)
            + (1,) * (len(shape) - axis - 1)
        )
        tensor_values *= values.reshape(reshape)
    canonical = tensor_values.reshape((points.shape[0], -1))
    return jnp.asarray(canonical[:, lexicographic])


def _epoch_slot_elements(
    epoch: FiniteElementHPEpoch,
    field_index: int,
    /,
) -> dict[int, tuple[FiniteElementSpec, int]]:
    if epoch.discretization is None:
        raise ValueError("hp transfer construction requires prepared epochs.")
    result = {}
    offset = 0
    for block, element in zip(
        epoch.discretization.mesh.blocks,
        epoch.discretization.elements[field_index],
        strict=True,
    ):
        for local_cell in range(block.cell_count):
            slot = int(np.asarray(epoch.active_cell_slots)[offset + local_cell])
            result[slot] = (element, element.local_dof_count)
        offset += block.cell_count
    return result


def _hp_concrete_element(
    cell_kind: FiniteElementHPCellKind,
    degrees: tuple[int, ...],
    continuity: str,
    /,
) -> FiniteElementSpec:
    """Rebuild one canonical concrete tensor field without inferring p offsets."""
    element = ReferenceNodalFamily(cell_kind, degrees).finite_element()
    if continuity == "conforming":
        return element
    if continuity != "discontinuous":
        raise ValueError("HP adaptation supports only H1 and L2 tensor fields.")
    entities: list[tuple[tuple[int, ...], ...]] = [
        tuple(() for _ in level) for level in element.entity_dofs
    ]
    entities[-1] = (tuple(range(element.local_dof_count)),)
    return FiniteElementSpec(
        "DiscontinuousTensorProductLagrange",
        element.cell_kind,
        element.degree,
        element.reference_nodes,
        tuple(entities),
        value_spec=element.value_spec,
        continuity="discontinuous",
        representation=element.representation,
        tabulator=element.tabulate,
        tabulator_id=f"discontinuous:{element.element_id}",
    )


def _prepare_hp_transition_epoch(
    source: FiniteElementHPEpoch,
    topology: FiniteElementHPTopology,
    geometry: FiniteElementHPGeometry,
    lineage: FiniteElementHPLineage,
    mesh: CellMesh,
    /,
) -> FiniteElementHPEpoch:
    """Carry concrete field elements along h routes and rebuild execution owners."""
    interfaces = finite_element_hp_interface_plan(topology, geometry)
    if source.discretization is None:
        return FiniteElementHPEpoch(mesh, topology, geometry, interfaces)
    source_fields = source.discretization
    valid = np.asarray(lineage.valid, dtype=np.bool_)
    source_routes = np.asarray(lineage.source_slots, dtype=np.int32)[valid]
    target_routes = np.asarray(lineage.target_slots, dtype=np.int32)[valid]
    target_ids = np.asarray(topology.cell_global_ids, dtype=np.int64)
    slots_by_id = {
        int(identifier): slot
        for slot, identifier in enumerate(target_ids)
        if bool(np.asarray(topology.active)[slot])
    }
    incoming: dict[int, list[int]] = {}
    for left, right in zip(source_routes, target_routes, strict=True):
        incoming.setdefault(int(right), []).append(int(left))
    if set(incoming) != set(slots_by_id.values()):
        raise ValueError("HP lineage does not cover every active target cell.")
    element_cache: dict[tuple[tuple[int, ...], str], FiniteElementSpec] = {}

    def concrete(degrees: tuple[int, ...], continuity: str) -> FiniteElementSpec:
        key = (degrees, continuity)
        if key not in element_cache:
            element_cache[key] = _hp_concrete_element(
                topology.cell_kind, degrees, continuity
            )
        return element_cache[key]

    field_degrees = []
    field_continuity = []
    for index, elements in enumerate(source_fields.elements):
        continuities = {element.continuity for element in elements}
        if len(continuities) != 1:
            raise ValueError("HP field has inconsistent continuity.")
        continuity = next(iter(continuities))
        by_slot = _epoch_slot_elements(source, index)
        element_degrees: dict[str, tuple[int, ...]] = {}
        source_degrees = {}
        for slot, (element, _) in by_slot.items():
            if element.element_id not in element_degrees:
                degrees = tuple(
                    int(np.unique(np.asarray(element.reference_nodes)[:, axis]).size - 1)
                    for axis in range(topology.dimension)
                )
                if concrete(degrees, continuity).element_id != element.element_id:
                    raise ValueError(
                        "HP adaptation requires canonical concrete tensor fields."
                    )
                element_degrees[element.element_id] = degrees
            degrees = element_degrees[element.element_id]
            source_degrees[slot] = degrees
        degrees_by_target = {}
        for target, sources in incoming.items():
            try:
                values = [source_degrees[slot] for slot in sources]
            except KeyError as error:
                raise ValueError("HP lineage names an inactive source cell.") from error
            degrees_by_target[target] = tuple(
                min(value[axis] for value in values) for axis in range(topology.dimension)
            )
        field_degrees.append(degrees_by_target)
        field_continuity.append(continuity)
    blocks = []
    for block in mesh.blocks:
        groups: dict[tuple[tuple[int, ...], ...], list[int]] = {}
        for row, identifier in enumerate(np.asarray(block.global_ids)):
            slot = slots_by_id[int(identifier)]
            signature = tuple(degrees[slot] for degrees in field_degrees)
            groups.setdefault(signature, []).append(row)
        for group_index, signature in enumerate(sorted(groups)):
            rows = np.asarray(groups[signature], dtype=np.int32)
            name = (
                block.name if len(groups) == 1 else f"{block.name}-fields-{group_index}"
            )
            blocks.append(
                CellBlock(
                    name,
                    block.cell_kind,
                    np.asarray(block.vertices)[rows],
                    vertex_valid=np.asarray(block.vertex_valid)[rows],
                    global_ids=np.asarray(block.global_ids)[rows],
                )
            )
    if len(blocks) != len(mesh.blocks):
        mesh = CellMesh(
            mesh.coordinates,
            tuple(blocks),
            vertex_global_ids=mesh.vertex_global_ids,
            numeric_version=mesh.numeric_version,
        )
    fields = []
    for index, (field, dofs) in enumerate(
        zip(source_fields.field_spaces, source_fields.dof_maps, strict=True)
    ):
        elements = {}
        for block in mesh.blocks:
            slot = slots_by_id[int(np.asarray(block.global_ids)[0])]
            elements[block.name] = concrete(
                field_degrees[index][slot], field_continuity[index]
            )
        fields.append(
            FiniteElementFieldSpec(
                field.name, elements, component_shape=dofs.component_shape
            )
        )
    discretization = FiniteElementPlan(mesh, tuple(fields)).prepare()
    active_slots = np.asarray(
        [
            slots_by_id[int(identifier)]
            for block in mesh.blocks
            for identifier in block.global_ids
        ],
        dtype=np.int32,
    )
    constraints = tuple(
        (
            field.name,
            _hp_trace_constraint_for_field(
                topology, interfaces, discretization, active_slots, index
            ),
        )
        for index, field in enumerate(source_fields.field_spaces)
        if field_continuity[index] == "conforming"
    )
    return FiniteElementHPEpoch(
        mesh,
        topology,
        geometry,
        interfaces,
        discretization=discretization,
        constraints=constraints,
    )


def _tensor_gauss_rule(
    points_per_axis: int,
    dimension: int,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Tensor Gauss-Legendre points and weights on the unit reference box."""

    rule = legendre_rule_data(points_per_axis, "gauss")
    nodes = 0.5 * (np.asarray(rule.nodes, dtype=np.float64) + 1.0)
    weights = 0.5 * np.asarray(rule.weights, dtype=np.float64)
    node_grids = np.meshgrid(*((nodes,) * dimension), indexing="ij")
    weight_grids = np.meshgrid(*((weights,) * dimension), indexing="ij")
    points = np.stack(tuple(grid.reshape((-1,)) for grid in node_grids), axis=1)
    products = np.prod(
        np.stack(tuple(grid.reshape((-1,)) for grid in weight_grids), axis=1), axis=1
    )
    return points, products


def _multilinear_measure_density(
    vertices: np.ndarray, points: np.ndarray, /
) -> np.ndarray:
    """Return sqrt(det(J^T J)) of multilinear cells ``(R, 2^d, s)`` at points ``(Q, d)``."""

    dimension = points.shape[1]
    corners = _corner_points(dimension)
    factors = np.where(
        corners[None, :, :] == 0.0,
        1.0 - points[:, None, :],
        points[:, None, :],
    )
    signs = np.where(corners == 0.0, -1.0, 1.0)
    derivatives = np.stack(
        tuple(
            signs[None, :, axis] * np.prod(np.delete(factors, axis, axis=2), axis=2)
            for axis in range(dimension)
        ),
        axis=-1,
    )
    jacobian = np.asarray(ein.contract("rcs,qca->rqsa", vertices, derivatives))
    gram = np.asarray(ein.contract("rqsa,rqsb->rqab", jacobian, jacobian))
    determinant = np.asarray(
        determinant_small_linear(SmallLinearSolvePlan(dimension), gram)
    )
    # The Gram determinant is nonnegative; only rounding can push it below zero.
    return np.sqrt(np.maximum(determinant, 0.0))


def _first_owner_rows(
    inside: np.ndarray,
    group: np.ndarray,
    group_count: int,
    counts: np.ndarray,
    /,
) -> np.ndarray:
    """Assign every target node to the first route of its group that contains it."""

    order = np.lexsort((np.arange(group.size), group))
    ordered_group = group[order]
    cumulative = np.cumsum(inside[order], axis=0, dtype=np.int64)
    first_row = np.searchsorted(ordered_group, ordered_group, side="left")
    base = np.where(
        (first_row > 0)[:, None],
        cumulative[np.maximum(first_row - 1, 0)],
        0,
    )
    owned = np.zeros_like(inside)
    owned[order] = inside[order] & (cumulative - base == 1)
    covered = np.zeros((group_count, inside.shape[1]), dtype=np.bool_)
    np.logical_or.at(covered, group, inside)
    required = np.arange(inside.shape[1])[None, :] < counts[:, None]
    if np.any(required & ~covered):
        raise ValueError("hp coarsening children do not cover every parent node.")
    return owned


def finite_element_hp_transfer_plan(
    source: FiniteElementHPEpoch,
    target: FiniteElementHPEpoch,
    lineage: FiniteElementHPLineage,
    field_name: str,
    transfer_kind: Literal["p", "h-refinement", "h-coarsening"],
    /,
) -> FiniteElementHPTransferPlan:
    """Build padded nodal-interpolation and local L2-projection routes for one field.

    Refinement and p routes integrate over their target cell; coarsening routes
    integrate over each source child, so child target-mass contributions sum to
    the parent mass. Cell measures follow each integration cell's multilinear
    geometry. A coarsened parent node is interpolated from the first child in
    canonical tree order that contains it.
    """

    match transfer_kind:
        case "p":
            relation_code = _HP_LINEAGE_RELATIONS["unchanged"]
        case "h-refinement":
            relation_code = _HP_LINEAGE_RELATIONS["refinement"]
        case "h-coarsening":
            relation_code = _HP_LINEAGE_RELATIONS["coarsening"]
        case _:
            raise ValueError(f"Unknown hp transfer kind {transfer_kind!r}.")
    if source.discretization is None or target.discretization is None:
        raise ValueError("hp transfer construction requires prepared discretizations.")
    source_index = source.discretization._field_index(field_name)
    target_index = target.discretization._field_index(field_name)
    source_elements = _epoch_slot_elements(source, source_index)
    target_elements = _epoch_slot_elements(target, target_index)
    selected = np.asarray(lineage.valid) & (
        np.asarray(lineage.relation_codes) == relation_code
    )
    if not np.any(selected):
        raise ValueError(f"No lineage routes support transfer kind {transfer_kind!r}.")
    source_slots = np.asarray(lineage.source_slots)[selected]
    target_slots = np.asarray(lineage.target_slots)[selected]
    route_source = tuple(source_elements[int(slot)][0] for slot in source_slots)
    route_target = tuple(target_elements[int(slot)][0] for slot in target_slots)
    source_count = np.asarray(
        tuple(element.local_dof_count for element in route_source), dtype=np.int32
    )
    target_count = np.asarray(
        tuple(element.local_dof_count for element in route_target), dtype=np.int32
    )
    source_lower = np.asarray(source.geometry.reference_lower)[source_slots]
    source_upper = np.asarray(source.geometry.reference_upper)[source_slots]
    target_lower = np.asarray(target.geometry.reference_lower)[target_slots]
    target_upper = np.asarray(target.geometry.reference_upper)[target_slots]
    coarsening = transfer_kind == "h-coarsening"
    integration = source if coarsening else target
    integration_slots = source_slots if coarsening else target_slots
    integration_lower = source_lower if coarsening else target_lower
    integration_upper = source_upper if coarsening else target_upper
    dimension = source_lower.shape[1]
    maximum_degree = max(
        int(np.unique(np.asarray(element.reference_nodes)[:, axis]).size) - 1
        for element in route_source + route_target
        for axis in range(dimension)
    )
    points, weights = _tensor_gauss_rule(maximum_degree + 1 + dimension // 2, dimension)
    measure = weights[None, :] * _multilinear_measure_density(
        np.asarray(integration.geometry.cell_vertices)[integration_slots], points
    )
    root_points = (
        integration_lower[:, None, :]
        + points[None, :, :] * (integration_upper - integration_lower)[:, None, :]
    )
    source_points = (root_points - source_lower[:, None, :]) / (
        source_upper - source_lower
    )[:, None, :]
    target_points = (root_points - target_lower[:, None, :]) / (
        target_upper - target_lower
    )[:, None, :]
    source_width = int(np.max(source_count))
    target_width = int(np.max(target_count))
    routes = source_slots.size
    matrices = np.zeros((routes, target_width, source_width), dtype=np.float64)
    inside = np.zeros((routes, target_width), dtype=np.bool_)
    source_basis = np.zeros((routes, points.shape[0], source_width), dtype=np.float64)
    target_basis = np.zeros((routes, points.shape[0], target_width), dtype=np.float64)
    tolerance = 64.0 * np.finfo(np.float64).eps
    # Host preparation over heterogeneous route elements; every tabulation is
    # vectorized over its nodes or quadrature points.
    for route, (source_element, target_element) in enumerate(
        zip(route_source, route_target, strict=True)
    ):
        source_nodes = np.asarray(source_element.reference_nodes)
        target_nodes = np.asarray(target_element.reference_nodes)
        nodes_in_source = (
            target_lower[route]
            + target_nodes * (target_upper[route] - target_lower[route])
            - source_lower[route]
        ) / (source_upper[route] - source_lower[route])
        count_s, count_t = source_count[route], target_count[route]
        matrices[route, :count_t, :count_s] = np.asarray(
            tensor_trace_interpolation(source_nodes, nodes_in_source)
        )
        inside[route, :count_t] = np.all(
            (nodes_in_source >= -tolerance) & (nodes_in_source <= 1.0 + tolerance),
            axis=1,
        )
        source_basis[route, :, :count_s] = np.asarray(
            tensor_trace_interpolation(source_nodes, source_points[route])
        )
        target_basis[route, :, :count_t] = np.asarray(
            tensor_trace_interpolation(target_nodes, target_points[route])
        )
    if coarsening:
        groups, group = np.unique(target_slots, return_inverse=True)
        group_count = np.zeros(groups.shape, dtype=np.int32)
        group_count[group] = target_count
        owned = _first_owner_rows(inside, group, groups.size, group_count)
        matrices = np.where(owned[:, :, None], matrices, 0.0)
    elif not np.all(inside[np.arange(target_width)[None, :] < target_count[:, None]]):
        raise ValueError("hp refinement target nodes must lie inside their source cell.")
    mass = np.asarray(
        ein.contract("rqi,rq,rqj->rij", target_basis, measure, target_basis)
    )
    coupling = np.asarray(
        ein.contract("rqi,rq,rqj->rij", target_basis, measure, source_basis)
    )
    return FiniteElementHPTransferPlan(
        source.topology.topology_id,
        target.topology.topology_id,
        transfer_kind,
        source.topology.capacity,
        target.topology.capacity,
        source_slots,
        target_slots,
        source_count,
        target_count,
        matrices,
        source_plan_id=source.topology.plan_id,
        target_plan_id=target.topology.plan_id,
        pairing_adjoint=np.swapaxes(matrices, 1, 2),
        l2_mass=mass,
        l2_coupling=coupling,
    )


class FiniteElementHPStateTransferPolicy(StrictModule, NonTrainableState):
    """Declared transfer/recompute/invalidate policy for one accepted-state entry."""

    name: str = eqx.field(static=True)
    role: str = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(self, name: str, role: str, /) -> None:
        name_ = str(name)
        role_ = str(role)
        if not name_ or role_ not in (
            "primal",
            "l2-projection",
            "raw-dual",
            "pairing-adjoint",
            "recompute",
            "invalidate",
            "discard",
        ):
            raise ValueError("Unknown hp state-transfer policy.")
        self.name = name_
        self.role = role_
        self.policy_id = canonical_fingerprint(
            {"kind": "finite-element-hp-state-transfer", "name": name_, "role": role_}
        )

    def apply(
        self,
        transfer: FiniteElementHPTransferPlan,
        values: ArrayLike,
        /,
    ) -> Array | None:
        match self.role:
            case "primal":
                return transfer.apply_primal(values)
            case "l2-projection":
                return transfer.apply_l2_projection(values)
            case "raw-dual":
                return transfer.pullback_raw(values)
            case "pairing-adjoint":
                return transfer.apply_pairing_adjoint(values)
            case "invalidate" | "discard":
                return None
            case "recompute":
                raise ValueError(
                    "Recompute policies require an explicit recomputation callback."
                )
            case _:
                raise ValueError(f"Unknown hp state-transfer role {self.role!r}.")


class FiniteElementHPResidualJumpLedger(StrictModule):
    """Exactly-once cell residual and interface jump evidence."""

    cell_residual: Array
    cell_measure: Array
    facet_jump: Array
    facet_measure: Array
    estimate: FiniteElementHPErrorEstimate | None
    topology_id: str = eqx.field(static=True)
    interface_plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        topology: FiniteElementHPTopology,
        interfaces: FiniteElementHPInterfacePlan,
        cell_residual: ArrayLike,
        cell_measure: ArrayLike,
        facet_jump: ArrayLike,
        facet_measure: ArrayLike,
        /,
    ) -> None:
        residual = jnp.asarray(cell_residual)
        cells = jnp.asarray(cell_measure)
        jumps = jnp.asarray(facet_jump)
        facets = jnp.asarray(facet_measure)
        if (
            residual.shape != (topology.capacity,)
            or cells.shape != residual.shape
            or jumps.shape != (interfaces.capacity,)
            or facets.shape != jumps.shape
        ):
            raise ValueError("hp residual/jump ledger arrays have incompatible shapes.")
        valid_cells = topology.active
        valid_facets = interfaces.valid
        contributions = jnp.where(valid_cells, cells * residual**2, 0.0)
        facet_contributions = jnp.where(valid_facets, facets * jumps**2, 0.0)
        owner = jnp.maximum(interfaces.owner_slots, 0)
        neighbor = jnp.maximum(interfaces.neighbor_slots, 0)
        contributions = contributions.at[owner].add(0.5 * facet_contributions)
        has_neighbor = valid_facets & (interfaces.neighbor_slots >= 0)
        contributions = contributions.at[neighbor].add(
            jnp.where(has_neighbor, 0.5 * facet_contributions, 0.0)
        )
        self.cell_residual = residual
        self.cell_measure = cells
        self.facet_jump = jumps
        self.facet_measure = facets
        self.estimate = FiniteElementHPErrorEstimate(
            topology,
            jnp.sqrt(jnp.maximum(contributions, 0.0)),
            estimator_id="hp-residual-jump",
        )
        self.topology_id = topology.topology_id
        self.interface_plan_id = interfaces.plan_id


class FiniteElementHPErrorEstimate(StrictModule):
    cell_tree_ids: Array
    cell_indicators: Array
    smoothness: Array
    valid: Array
    global_estimate: Array
    topology_id: str = eqx.field(static=True)
    estimator_id: str = eqx.field(static=True)

    def __init__(
        self,
        topology: FiniteElementHPTopology,
        cell_indicators: ArrayLike,
        /,
        *,
        smoothness: ArrayLike | None = None,
        estimator_id: str = "hp-error-estimate",
    ) -> None:
        indicators = jnp.asarray(cell_indicators)
        smooth = (
            jnp.zeros((topology.capacity, topology.dimension), dtype=indicators.dtype)
            if smoothness is None
            else jnp.asarray(smoothness)
        )
        if indicators.shape != (topology.capacity,) or smooth.shape != (
            topology.capacity,
            topology.dimension,
        ):
            raise ValueError("hp error indicators or smoothness have invalid shapes.")
        identifier = str(estimator_id)
        if not identifier:
            raise ValueError("estimator_id must be non-empty.")
        valid = topology.active
        self.cell_tree_ids = topology.stable_tree_ids()
        self.cell_indicators = jnp.where(valid, indicators, 0.0)
        self.smoothness = jnp.where(valid[:, None], smooth, 0.0)
        self.valid = valid
        self.global_estimate = jnp.linalg.norm(self.cell_indicators)
        self.topology_id = topology.topology_id
        self.estimator_id = identifier


def tensor_modal_decay_estimate(
    values: ArrayLike,
    orders: tuple[int, ...],
    /,
    *,
    nodes_by_axis: Sequence[ArrayLike] | None = None,
) -> Array:
    """Return one modal tail-energy ratio per tensor axis."""

    data = np.asarray(values)
    shape = tuple(int(value) + 1 for value in orders)
    if data.shape[: len(shape)] != shape or min(orders) < 1:
        raise ValueError("Tensor modal values and orders have incompatible shapes.")
    axes = (
        tuple(
            np.asarray(legendre_rule_data(order + 1, "lobatto").nodes) for order in orders
        )
        if nodes_by_axis is None
        else tuple(np.asarray(value) for value in nodes_by_axis)
    )
    if len(axes) != len(orders) or any(
        nodes.shape != (order + 1,) for nodes, order in zip(axes, orders, strict=True)
    ):
        raise ValueError("nodes_by_axis must match the tensor orders.")
    coefficients = data
    for axis, order in enumerate(orders):
        nodes = axes[axis]
        vandermonde = np.polynomial.legendre.legvander(nodes, order)
        coefficients = np.moveaxis(coefficients, axis, 0)
        flat = coefficients.reshape((order + 1, -1))
        flat = np.linalg.solve(vandermonde, flat)
        coefficients = np.moveaxis(flat.reshape(coefficients.shape), 0, axis)
    total = np.sum(np.abs(coefficients) ** 2)
    ratios = []
    for axis, order in enumerate(orders):
        tail = np.take(coefficients, indices=order, axis=axis)
        ratios.append(
            float(np.sum(np.abs(tail) ** 2) / max(total, np.finfo(np.float64).tiny))
        )
    return jnp.asarray(ratios)


class FiniteElementHPDecision(StrictModule, NonTrainableState):
    target_degrees: Array
    refine: Array
    coarsen: Array
    requested_refine: Array
    balance_added: Array
    coarsen_history: Array
    topology_id: str = eqx.field(static=True)
    decision_id: str = eqx.field(static=True)

    def __init__(
        self,
        topology: FiniteElementHPTopology,
        target_degrees: ArrayLike,
        refine: ArrayLike,
        coarsen: ArrayLike,
        /,
        *,
        requested_refine: ArrayLike | None = None,
        balance_added: ArrayLike | None = None,
        coarsen_history: ArrayLike | None = None,
    ) -> None:
        degrees = np.asarray(target_degrees, dtype=np.int32)
        refine_ = np.asarray(refine, dtype=np.bool_)
        coarsen_ = np.asarray(coarsen, dtype=np.bool_)
        requested = (
            refine_.copy()
            if requested_refine is None
            else np.asarray(requested_refine, dtype=np.bool_)
        )
        added = (
            refine_ & ~requested
            if balance_added is None
            else np.asarray(balance_added, dtype=np.bool_)
        )
        shape = (topology.capacity,)
        history = (
            np.zeros(shape, dtype=np.int32)
            if coarsen_history is None
            else np.asarray(coarsen_history, dtype=np.int32)
        )
        if (
            degrees.shape != (topology.capacity, topology.dimension)
            or any(
                value.shape != shape
                for value in (refine_, coarsen_, requested, added, history)
            )
            or np.any(history < 0)
            or np.any(refine_ & coarsen_)
            or np.any((refine_ | coarsen_) & ~np.asarray(topology.active))
            or np.any(degrees[np.asarray(topology.active)] < 1)
            or np.any(degrees[~np.asarray(topology.active)] != 0)
        ):
            raise ValueError("hp decision degrees, masks, or active cells are invalid.")
        self.target_degrees = jnp.asarray(degrees)
        self.refine = jnp.asarray(refine_)
        self.coarsen = jnp.asarray(coarsen_)
        self.requested_refine = jnp.asarray(requested)
        self.balance_added = jnp.asarray(added)
        self.coarsen_history = jnp.asarray(history)
        self.topology_id = topology.topology_id
        self.decision_id = canonical_fingerprint(
            {
                "kind": "finite-element-hp-decision",
                "topology": topology.plan_id,
                "degrees": array_tree_fingerprint(degrees),
                "refine": array_tree_fingerprint(refine_),
                "coarsen": array_tree_fingerprint(coarsen_),
                "requested": array_tree_fingerprint(requested),
                "balance_added": array_tree_fingerprint(added),
                "coarsen_history": array_tree_fingerprint(history),
            }
        )


def finite_element_hp_decision(
    topology: FiniteElementHPTopology,
    estimate: FiniteElementHPErrorEstimate,
    /,
    *,
    refine_fraction: float = 0.3,
    coarsen_fraction: float = 0.05,
    smoothness_threshold: float = 1.0e-4,
    minimum_degree: int = 1,
    maximum_degree: int = 12,
    maximum_level: int = 20,
    maximum_active_cells: int | None = None,
    maximum_estimated_dofs: int | None = None,
    coarsen_history: ArrayLike | None = None,
    coarsen_epochs: int = 2,
) -> FiniteElementHPDecision:
    if estimate.topology_id != topology.topology_id:
        raise ValueError("hp estimate belongs to a different topology.")
    active = np.asarray(topology.active)
    indicators = np.asarray(estimate.cell_indicators)
    smoothness = np.asarray(estimate.smoothness)
    degrees = np.asarray(topology.cell_degrees).copy()
    refine = np.zeros((topology.capacity,), dtype=np.bool_)
    coarsen = np.zeros_like(refine)
    history = (
        np.zeros((topology.capacity,), dtype=np.int32)
        if coarsen_history is None
        else np.asarray(coarsen_history, dtype=np.int32).copy()
    )
    if history.shape != (topology.capacity,) or int(coarsen_epochs) < 1:
        raise ValueError("hp coarsening history or epoch threshold is invalid.")
    if np.any(active):
        maximum = float(np.max(indicators[active], initial=0.0))
        if maximum > 0.0:
            high = indicators >= float(refine_fraction) * maximum
            low = indicators <= float(coarsen_fraction) * maximum
            history = np.where(active & low, history + 1, 0).astype(np.int32)
            for slot in np.flatnonzero(active & high):
                axis = int(np.argmin(smoothness[slot]))
                if (
                    smoothness[slot, axis] <= smoothness_threshold
                    and degrees[slot, axis] < maximum_degree
                ):
                    degrees[slot, axis] += 1
                elif int(np.asarray(topology.levels)[slot]) < maximum_level:
                    refine[slot] = True
            for slot in np.flatnonzero(active & low & (history >= coarsen_epochs)):
                if np.any(degrees[slot] > minimum_degree):
                    axis = int(np.argmax(degrees[slot]))
                    degrees[slot, axis] -= 1
                elif int(np.asarray(topology.parent_slots)[slot]) >= 0:
                    coarsen[slot] = True
        else:
            history = np.where(active, history, 0).astype(np.int32)
    stable_ids = np.asarray(topology.stable_tree_ids())
    refinement_order = sorted(
        np.flatnonzero(refine).tolist(),
        key=lambda slot: (
            -float(indicators[slot]),
            int(stable_ids[slot, 0]),
            int(stable_ids[slot, 1]),
        ),
    )
    if maximum_active_cells is not None:
        budget = int(maximum_active_cells)
        if budget < np.count_nonzero(active):
            raise ValueError("maximum_active_cells is below the accepted active count.")
        allowed = (budget - np.count_nonzero(active)) // (topology.child_capacity - 1)
        for slot in refinement_order[allowed:]:
            refine[slot] = False
    if maximum_estimated_dofs is not None:
        budget = int(maximum_estimated_dofs)

        def estimated_dofs() -> int:
            local = np.prod(degrees[active] + 1, axis=1)
            extra = sum(
                (topology.child_capacity - 1)
                * int(np.prod(degrees[slot] + 1, dtype=np.int64))
                for slot in np.flatnonzero(refine)
            )
            return int(np.sum(local)) + extra

        for slot in reversed(refinement_order):
            if estimated_dofs() <= budget:
                break
            refine[slot] = False
        p_changed = [
            slot
            for slot in np.flatnonzero(active)
            if np.any(degrees[slot] > np.asarray(topology.cell_degrees)[slot])
        ]
        for slot in sorted(
            p_changed,
            key=lambda value: (
                float(indicators[value]),
                int(stable_ids[value, 0]),
                int(stable_ids[value, 1]),
            ),
        ):
            if estimated_dofs() <= budget:
                break
            degrees[slot] = np.asarray(topology.cell_degrees)[slot]
        if estimated_dofs() > budget:
            raise ValueError("maximum_estimated_dofs cannot fit the accepted topology.")
    return FiniteElementHPDecision(
        topology,
        degrees,
        refine,
        coarsen,
        coarsen_history=history,
    )


def close_finite_element_hp_decision(
    topology: FiniteElementHPTopology,
    interfaces: FiniteElementHPInterfacePlan,
    decision: FiniteElementHPDecision,
    /,
) -> FiniteElementHPDecision:
    """Add deterministic 2:1 closure cells to one requested hp decision."""

    if decision.topology_id != topology.topology_id:
        raise ValueError("hp decision belongs to a different topology.")
    identifiers = np.asarray(topology.cell_global_ids)
    requested_slots = np.flatnonzero(np.asarray(decision.refine))
    requested_ids = identifiers[requested_slots]
    closed_ids, added_slots = balanced_hp_refinement_ids(
        topology,
        interfaces,
        requested_ids,
    )
    slot_by_id = {
        int(identifiers[slot]): int(slot)
        for slot in np.flatnonzero(np.asarray(topology.active))
    }
    refine = np.zeros((topology.capacity,), dtype=np.bool_)
    refine[[slot_by_id[int(value)] for value in np.asarray(closed_ids)]] = True
    added = np.zeros_like(refine)
    added[np.asarray(added_slots, dtype=np.int32)] = True
    requested = np.zeros_like(refine)
    requested[requested_slots] = True
    return FiniteElementHPDecision(
        topology,
        decision.target_degrees,
        refine,
        decision.coarsen,
        requested_refine=requested,
        balance_added=added,
        coarsen_history=decision.coarsen_history,
    )


def _tensor_facet_axis_side(
    cell_kind: str,
    local_facet: int,
    /,
) -> tuple[int, int, tuple[int, ...]]:
    if cell_kind == "quadrilateral":
        values = (
            (1, 0, (0,)),
            (0, 1, (1,)),
            (1, 1, (0,)),
            (0, 0, (1,)),
        )
    elif cell_kind == "hexahedron":
        values = (
            (2, 0, (0, 1)),
            (2, 1, (0, 1)),
            (1, 0, (0, 2)),
            (0, 1, (1, 2)),
            (1, 1, (0, 2)),
            (0, 0, (1, 2)),
        )
    else:
        raise ValueError("Tensor trace constraints require quad/hex cells.")
    index = int(local_facet)
    if index < 0 or index >= len(values):
        raise ValueError("local_facet is out of range.")
    return values[index]


def _record_slave_constraint_row(
    slave_rows: dict[int, tuple[np.ndarray, np.ndarray, tuple[int, int, int]]],
    slave: int,
    masters: np.ndarray,
    weights: np.ndarray,
    owner_level: int,
    is_mortar: bool,
    /,
    *,
    tolerance: float = 1.0e-12,
) -> None:
    """Record one nonzero-filtered slave row, checking consistency across interfaces."""
    nonzero = weights != 0.0
    filtered_masters = masters[nonzero]
    filtered_weights = weights[nonzero]
    if filtered_masters.size == 0:
        raise ValueError("hp trace slave rows must have at least one nonzero weight.")
    order = np.argsort(filtered_masters, kind="stable")
    cand_masters = filtered_masters[order].copy()
    cand_weights = filtered_weights[order].copy()
    cand_rank = (owner_level, 0 if is_mortar else 1, cand_masters.size)
    existing = slave_rows.get(slave)
    if existing is None:
        slave_rows[slave] = (cand_masters, cand_weights, cand_rank)
        return
    prev_masters, prev_weights, prev_rank = existing
    if np.array_equal(prev_masters, cand_masters):
        if float(np.max(np.abs(prev_weights - cand_weights))) > tolerance:
            raise ValueError(f"Inconsistent hp trace constraints for slave DOF {slave}.")
        if cand_rank < prev_rank:
            slave_rows[slave] = (cand_masters, cand_weights, cand_rank)
        return
    if cand_rank < prev_rank:
        slave_rows[slave] = (cand_masters, cand_weights, cand_rank)
    elif cand_rank == prev_rank:
        raise ValueError(f"Conflicting hp trace master sets for slave DOF {slave}.")


def _field_slot_trace_data(
    discretization: FiniteElementDiscretization,
    active_cell_slots: np.ndarray,
    field_index: int,
    /,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    dof_map = discretization.dof_maps[field_index]
    is_vertex_assoc = dof_map.association == "vertex"
    slot_data: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    offset = 0
    for block, cell_dofs, element in zip(
        discretization.mesh.blocks,
        dof_map.cell_dofs,
        discretization.elements[field_index],
        strict=True,
    ):
        nodes = np.asarray(element.reference_nodes)
        if is_vertex_assoc:
            nodes = nodes[[entity[0] for entity in element.entity_dofs[0]]]
        for local_cell in range(block.cell_count):
            slot = int(active_cell_slots[offset + local_cell])
            slot_data[slot] = (np.asarray(cell_dofs[local_cell], dtype=np.int32), nodes)
        offset += block.cell_count
    return slot_data


def _hp_trace_constraint_for_field(
    topology: FiniteElementHPTopology,
    interfaces: FiniteElementHPInterfacePlan,
    discretization: FiniteElementDiscretization,
    active_cell_slots: np.ndarray,
    field_index: int,
    /,
) -> FiniteElementHPTraceConstraintPlan:
    slot_data = _field_slot_trace_data(discretization, active_cell_slots, field_index)
    slave_rows: dict[int, tuple[np.ndarray, np.ndarray, tuple[int, int, int]]] = {}
    levels = np.asarray(topology.levels, dtype=np.int32)
    valid = np.asarray(interfaces.valid)
    relation_codes = np.asarray(interfaces.relation_codes)
    owner_slots = np.asarray(interfaces.owner_slots)
    neighbor_slots = np.asarray(interfaces.neighbor_slots)
    owner_facets = np.asarray(interfaces.owner_local_facets)
    neighbor_facets = np.asarray(interfaces.neighbor_local_facets)
    child_indices = np.asarray(interfaces.child_indices)
    child_counts = np.asarray(interfaces.child_counts)
    for row in np.flatnonzero(valid):
        neighbor_slot = int(neighbor_slots[row])
        if neighbor_slot < 0:
            continue
        owner_slot = int(owner_slots[row])
        owner_dofs, owner_nodes = slot_data[owner_slot]
        neighbor_dofs, neighbor_nodes = slot_data[neighbor_slot]
        owner_axis, owner_side, owner_tangent = _tensor_facet_axis_side(
            topology.cell_kind, int(owner_facets[row])
        )
        neighbor_axis, neighbor_side, neighbor_tangent = _tensor_facet_axis_side(
            topology.cell_kind, int(neighbor_facets[row])
        )
        owner_trace = np.flatnonzero(
            np.isclose(owner_nodes[:, owner_axis], float(owner_side))
        )
        neighbor_trace = np.flatnonzero(
            np.isclose(neighbor_nodes[:, neighbor_axis], float(neighbor_side))
        )
        is_mortar = bool(relation_codes[row] == _HP_RELATIONS["mortar"])
        if (
            owner_trace.size > neighbor_trace.size
            and relation_codes[row] == _HP_RELATIONS["conforming"]
        ):
            owner_slot, neighbor_slot = neighbor_slot, owner_slot
            owner_dofs, neighbor_dofs = neighbor_dofs, owner_dofs
            owner_nodes, neighbor_nodes = neighbor_nodes, owner_nodes
            owner_trace, neighbor_trace = neighbor_trace, owner_trace
            owner_tangent, neighbor_tangent = neighbor_tangent, owner_tangent
        master_global = owner_dofs[owner_trace]
        slave_global = neighbor_dofs[neighbor_trace]
        master_nodes = owner_nodes[owner_trace][:, owner_tangent]
        evaluation = neighbor_nodes[neighbor_trace][:, neighbor_tangent]
        if is_mortar:
            child = int(child_indices[row])
            child_count = int(child_counts[row])
            if topology.dimension == 2:
                evaluation = (evaluation + child) / child_count
            else:
                width = int(round(child_count**0.5))
                child_coords = np.asarray(
                    (child % width, child // width), dtype=np.float64
                )
                evaluation = (evaluation + child_coords) / width
        interpolation = np.asarray(tensor_trace_interpolation(master_nodes, evaluation))
        hanging = ~np.isin(slave_global, master_global)
        owner_level = int(levels[owner_slot])
        for local_row in np.flatnonzero(hanging):
            _record_slave_constraint_row(
                slave_rows,
                int(slave_global[local_row]),
                master_global,
                interpolation[local_row],
                owner_level,
                is_mortar,
            )
    full_count = discretization.dof_maps[field_index].global_dof_count
    if not slave_rows:
        return finite_element_hp_trace_constraint_plan(
            full_count,
            np.empty((0,), dtype=np.int32),
            np.empty((0, 1), dtype=np.int32),
            np.empty((0, 1), dtype=np.float64),
        )
    max_width = max(row_masters.size for row_masters, _, _ in slave_rows.values())
    slaves = np.asarray(sorted(slave_rows), dtype=np.int32)
    masters = np.empty((slaves.size, max_width), dtype=np.int32)
    weights = np.zeros((slaves.size, max_width), dtype=np.float64)
    for row, slave in enumerate(slaves):
        local_masters, local_weights, _ = slave_rows[int(slave)]
        masters[row] = local_masters[0]
        masters[row, : local_masters.size] = local_masters
        weights[row, : local_weights.size] = local_weights
    return finite_element_hp_trace_constraint_plan(full_count, slaves, masters, weights)


def prepare_finite_element_hp_epoch(
    topology: FiniteElementHPTopology,
    geometry: FiniteElementHPGeometry,
    field_name: str,
    /,
    *,
    conformity: Literal["H1", "L2"] = "H1",
    component_shape: Sequence[int] = (),
) -> FiniteElementHPEpoch:
    """Prepare degree-bucket elements and one compiler-ready hp epoch."""

    if conformity not in ("H1", "L2"):
        raise ValueError("Adaptive tensor hp fields currently require H1 or L2.")
    mesh, degree_tuples, _ = hp_active_cell_mesh(topology, geometry)
    elements = {}
    for block, degree in zip(mesh.blocks, degree_tuples, strict=True):
        element = ReferenceNodalFamily(topology.cell_kind, degree).finite_element()
        if conformity == "L2":
            entities: list[tuple[tuple[int, ...], ...]] = [
                tuple(() for _ in dimension_entities)
                for dimension_entities in element.entity_dofs
            ]
            entities[-1] = (tuple(range(element.local_dof_count)),)
            element = FiniteElementSpec(
                "DiscontinuousTensorProductLagrange",
                element.cell_kind,
                element.degree,
                element.reference_nodes,
                tuple(entities),
                value_spec=element.value_spec,
                continuity="discontinuous",
                representation=element.representation,
                tabulator=element.tabulate,
                tabulator_id=f"discontinuous:{element.element_id}",
            )
        elements[block.name] = element
    field = FiniteElementFieldSpec(
        field_name,
        elements,
        component_shape=component_shape,
    )
    discretization = FiniteElementPlan(mesh, field).prepare()
    interfaces = finite_element_hp_interface_plan(topology, geometry)
    constraints = ()
    if conformity == "H1":
        slot_by_global_id = {
            int(value): slot
            for slot, value in enumerate(np.asarray(topology.cell_global_ids))
            if bool(np.asarray(topology.active)[slot])
        }
        mesh_global_ids = np.concatenate(
            tuple(np.asarray(block.global_ids, dtype=np.int64) for block in mesh.blocks)
        )
        active_slots = np.asarray(
            [slot_by_global_id[int(value)] for value in mesh_global_ids],
            dtype=np.int32,
        )
        trace_plan = _hp_trace_constraint_for_field(
            topology,
            interfaces,
            discretization,
            active_slots,
            0,
        )
        constraints = ((field_name, trace_plan),)
    return FiniteElementHPEpoch(
        mesh,
        topology,
        geometry,
        interfaces,
        discretization=discretization,
        constraints=constraints,
    )


def prepare_multi_field_finite_element_hp_epoch(
    topology: FiniteElementHPTopology,
    geometry: FiniteElementHPGeometry,
    fields: Mapping[
        str,
        tuple[Literal["H1", "L2"], Sequence[int], Sequence[int]],
    ],
    /,
) -> FiniteElementHPEpoch:
    """Prepare one hp epoch with independent fieldwise p offsets and components."""

    if not fields:
        raise ValueError("Multi-field hp epochs require at least one field.")
    mesh, degree_tuples, _ = hp_active_cell_mesh(topology, geometry)
    field_specs = []
    for field_name, (conformity, component_shape, degree_offset) in fields.items():
        offsets = tuple(degree_offset)
        if conformity not in ("H1", "L2") or len(offsets) != topology.dimension:
            raise ValueError("Multi-field hp conformity or degree offsets are invalid.")
        elements = {}
        for block, degree in zip(mesh.blocks, degree_tuples, strict=True):
            field_degree = tuple(
                max(1, value + offset)
                for value, offset in zip(degree, offsets, strict=True)
            )
            element = ReferenceNodalFamily(
                topology.cell_kind, field_degree
            ).finite_element()
            if conformity == "L2":
                entities: list[tuple[tuple[int, ...], ...]] = [
                    tuple(() for _ in dimension_entities)
                    for dimension_entities in element.entity_dofs
                ]
                entities[-1] = (tuple(range(element.local_dof_count)),)
                element = FiniteElementSpec(
                    "DiscontinuousTensorProductLagrange",
                    element.cell_kind,
                    element.degree,
                    element.reference_nodes,
                    tuple(entities),
                    value_spec=element.value_spec,
                    continuity="discontinuous",
                    representation=element.representation,
                    tabulator=element.tabulate,
                    tabulator_id=f"discontinuous:{element.element_id}",
                )
            elements[block.name] = element
        field_specs.append(
            FiniteElementFieldSpec(
                field_name,
                elements,
                component_shape=component_shape,
            )
        )
    discretization = FiniteElementPlan(mesh, tuple(field_specs)).prepare()
    interfaces = finite_element_hp_interface_plan(topology, geometry)
    slot_by_global_id = {
        int(value): slot
        for slot, value in enumerate(np.asarray(topology.cell_global_ids))
        if bool(np.asarray(topology.active)[slot])
    }
    mesh_global_ids = np.concatenate(
        tuple(np.asarray(block.global_ids, dtype=np.int64) for block in mesh.blocks)
    )
    active_slots = np.asarray(
        [slot_by_global_id[int(value)] for value in mesh_global_ids],
        dtype=np.int32,
    )
    constraints = []
    for field_index, (field_name, (conformity, _, _)) in enumerate(fields.items()):
        if conformity == "H1":
            constraints.append(
                (
                    field_name,
                    _hp_trace_constraint_for_field(
                        topology,
                        interfaces,
                        discretization,
                        active_slots,
                        field_index,
                    ),
                )
            )
    return FiniteElementHPEpoch(
        mesh,
        topology,
        geometry,
        interfaces,
        discretization=discretization,
        constraints=constraints,
    )


def finite_element_hp_domains(
    epoch: FiniteElementHPEpoch,
    /,
) -> tuple[IntegrationDomain, IntegrationDomain]:
    """Build compiler-facing interior and exterior domains from the hp overlay."""

    if epoch.discretization is None:
        raise ValueError("hp domains require one prepared finite-element discretization.")
    slot_to_cell = np.full((epoch.topology.capacity,), -1, dtype=np.int32)
    active_slots = np.asarray(epoch.active_cell_slots, dtype=np.int32)
    slot_to_cell[active_slots] = np.arange(active_slots.size, dtype=np.int32)
    valid = np.asarray(epoch.interfaces.valid)
    relations = np.asarray(epoch.interfaces.relation_codes)
    owners = np.asarray(epoch.interfaces.owner_slots)
    neighbors = np.asarray(epoch.interfaces.neighbor_slots)
    owner_facets = np.asarray(epoch.interfaces.owner_local_facets)
    neighbor_facets = np.asarray(epoch.interfaces.neighbor_local_facets)
    exterior_mask = valid & (relations == _HP_RELATIONS["exterior"])
    interior_mask = valid & ~exterior_mask
    interior_rows = np.flatnonzero(interior_mask)
    exterior_rows = np.flatnonzero(exterior_mask)
    support_id = epoch.discretization.support.support_id
    interior_entity_set = canonical_fingerprint(
        {
            "kind": "finite-element-hp-interior-entities",
            "epoch": epoch.epoch_id,
            "rows": interior_rows.tolist(),
        }
    )
    exterior_entity_set = canonical_fingerprint(
        {
            "kind": "finite-element-hp-exterior-entities",
            "epoch": epoch.epoch_id,
            "rows": exterior_rows.tolist(),
        }
    )
    interior = IntegrationDomain(
        "interior_facet",
        interior_rows,
        support_id,
        interior_entity_set,
        owner_cells=slot_to_cell[owners[interior_rows]],
        neighbor_cells=slot_to_cell[neighbors[interior_rows]],
        owner_local_entities=owner_facets[interior_rows],
        neighbor_local_entities=neighbor_facets[interior_rows],
        periodic_face_mask=relations[interior_rows] == _HP_RELATIONS["periodic"],
    )
    exterior = IntegrationDomain(
        "exterior_facet",
        exterior_rows,
        support_id,
        exterior_entity_set,
        owner_cells=slot_to_cell[owners[exterior_rows]],
        neighbor_cells=np.full((exterior_rows.size,), -1, dtype=np.int32),
        owner_local_entities=owner_facets[exterior_rows],
        neighbor_local_entities=np.full((exterior_rows.size,), -1, dtype=np.int32),
    )
    return interior, exterior


__all__ = [
    "FiniteElementHPEpoch",
    "FiniteElementHPDecision",
    "FiniteElementHPErrorEstimate",
    "FiniteElementHPResidualJumpLedger",
    "FiniteElementHPGeometry",
    "FiniteElementHPGeometryEvidence",
    "FiniteElementHPInterfacePlan",
    "FiniteElementHPTraceConstraintPlan",
    "FiniteElementHPRefinementResult",
    "FiniteElementHPStateTransferPolicy",
    "FiniteElementHPTransaction",
    "balanced_hp_refinement_ids",
    "certify_finite_element_hp_geometry",
    "coarsen_tensor_hp_cells",
    "close_finite_element_hp_decision",
    "finite_element_hp_decision",
    "finite_element_hp_domains",
    "finite_element_hp_trace_constraint_plan",
    "finite_element_hp_balance_error",
    "finite_element_hp_transfer_plan",
    "finite_element_hp_interface_plan",
    "hp_active_cell_mesh",
    "initial_finite_element_hp_topology",
    "prepare_finite_element_hp_epoch",
    "prepare_multi_field_finite_element_hp_epoch",
    "refine_tensor_hp_cells",
    "tensor_modal_decay_estimate",
    "tensor_trace_interpolation",
]
