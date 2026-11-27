#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Immutable biquintic multipatch topology and linear G1 gluing plans.

The supported G1 construction is the parametric-C1 specialization of geometric
G1: corresponding traces agree and the two outward cross-boundary derivatives
sum to zero.  This is deliberately narrower than general polynomial gluing data;
extraordinary vertices are classified but fail closed for G1 basis preparation.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from enum import Enum, IntEnum
from fractions import Fraction
from functools import lru_cache
from typing import assert_never, final, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import Tracer
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._interpolation import bspline_jet_stencil, TensorBSplineJetPlan
from ..._interpolation._bspline_extraction import (
    _bernstein_linear_combination,
    _bernstein_product,
    _interval_curve_stack,
    _interval_tensor_stack,
    _tensor_bernstein_linear_combination,
    _tensor_bernstein_product,
)
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...discretization._exact_algebraic_geometry import ExactScalar
from ...ein import contract
from ...linalg import (
    DenseLinearOperator,
    DenseLU,
    FactorizationPolicy,
    factorize,
    LinearSolvePolicy,
    LinearSolveStatus,
    LinearSubspace,
    LinearSystem,
    RankPolicy,
    RHSLayout,
    SmallLinearSolvePlan,
    solve,
    solve_small_linear,
)
from ...sparse import EdgeRelation, SparseLinearMap
from ...typing import checked, parse
from ..brep._certified_approximation import (
    CertifiedApproximationEvidence,
    CertifiedApproximationPolicy,
    CertifiedApproximationStatus,
)
from ..brep._patches import BSplineSurfacePatch


_BIQUINTIC_DEGREE = 5
_CONTROL_COUNT = _BIQUINTIC_DEGREE + 1
_CONTROL_COUNT_PER_PATCH = _CONTROL_COUNT**2
_OPEN_BIQUINTIC_KNOTS = (0.0,) * _CONTROL_COUNT + (1.0,) * _CONTROL_COUNT
_EXACT_BIQUINTIC_KNOTS: tuple[Fraction, ...] = (Fraction(0),) * _CONTROL_COUNT + (
    Fraction(1),
) * _CONTROL_COUNT
_EXACT_UNIT_WEIGHTS: tuple[tuple[Fraction, ...], ...] = tuple(
    tuple(Fraction(1) for _ in range(_CONTROL_COUNT)) for _ in range(_CONTROL_COUNT)
)
_FLOAT64_EPS = float(np.finfo(np.float64).eps)
_FLOAT64_TINY = float(np.finfo(np.float64).smallest_subnormal)
_SMALL_PLAN_2 = SmallLinearSolvePlan(2)

type ExtraordinaryCornerContinuity = Literal["G1", "G2"]


class PatchEdge(IntEnum):
    """Counter-clockwise local half-edges of a tensor-product patch."""

    V_MIN = 0
    U_MAX = 1
    V_MAX = 2
    U_MIN = 3


class PatchVertexKind(str, Enum):
    """Quad-mesh vertex class used by the supported gluing path."""

    REGULAR_INTERIOR = "regular_interior"
    REGULAR_BOUNDARY = "regular_boundary"
    REGULAR_CORNER = "regular_corner"
    EXTRAORDINARY_INTERIOR = "extraordinary_interior"
    EXTRAORDINARY_BOUNDARY = "extraordinary_boundary"


class G1PatchStatus(str, Enum):
    """Preparation status without an unqualified G1-support claim."""

    SUPPORTED = "supported_parametric_c1"
    NO_SHARED_EDGES_UNSUPPORTED = "no_shared_edges_unsupported"
    EXTRAORDINARY_INTERIOR_UNSUPPORTED = "extraordinary_interior_unsupported"
    EXTRAORDINARY_BOUNDARY_UNSUPPORTED = "extraordinary_boundary_unsupported"
    EXTRAORDINARY_MIXED_UNSUPPORTED = "extraordinary_mixed_unsupported"
    MALFORMED_TOPOLOGY = "malformed_topology"


class GluingContinuity(str, Enum):
    """Linear trace order assembled for every shared patch edge."""

    G0 = "g0"
    G1 = "g1_parametric_c1"


class PatchTopologyError(ValueError):
    """Malformed half-edge input rejected before any numerical preparation."""

    def __init__(self, message: str, /) -> None:
        message_ = str(message)
        if not message_:
            raise ValueError("Patch topology errors require a message.")
        self.status = G1PatchStatus.MALFORMED_TOPOLOGY
        super().__init__(message_)


class UnsupportedG1TopologyError(ValueError):
    """A classified topology outside the supported regular G1 path."""

    def __init__(
        self,
        status: G1PatchStatus,
        unsupported_vertex_labels: Sequence[str],
        /,
    ) -> None:
        if status is G1PatchStatus.SUPPORTED:
            raise ValueError("A supported topology cannot raise an unsupported error.")
        self.status = status
        self.unsupported_vertex_labels = tuple(unsupported_vertex_labels)
        labels = ", ".join(self.unsupported_vertex_labels) or "none"
        super().__init__(
            f"G1 basis preparation status is {status.value}; classified vertices: {labels}."
        )


def _nonempty_labels(values: Sequence[str], name: str, /) -> tuple[str, ...]:
    labels = tuple(str(value) for value in values)
    if not labels or any(not label for label in labels):
        raise PatchTopologyError(f"{name} must contain non-empty labels.")
    if len(set(labels)) != len(labels):
        raise PatchTopologyError(f"{name} must be unique.")
    return labels


def _patch_status(
    kinds: tuple[PatchVertexKind, ...],
    shared_edge_count: int,
    /,
) -> G1PatchStatus:
    interior = any(kind is PatchVertexKind.EXTRAORDINARY_INTERIOR for kind in kinds)
    boundary = any(kind is PatchVertexKind.EXTRAORDINARY_BOUNDARY for kind in kinds)
    if interior and boundary:
        return G1PatchStatus.EXTRAORDINARY_MIXED_UNSUPPORTED
    if interior:
        return G1PatchStatus.EXTRAORDINARY_INTERIOR_UNSUPPORTED
    if boundary:
        return G1PatchStatus.EXTRAORDINARY_BOUNDARY_UNSUPPORTED
    if shared_edge_count == 0:
        return G1PatchStatus.NO_SHARED_EDGES_UNSUPPORTED
    return G1PatchStatus.SUPPORTED


class PreparedHalfEdgePatchTopology(StrictModule, NonTrainableState):
    """Canonical immutable half-edge topology for oriented quadrilateral patches.

    ``patch_vertices`` uses the tensor order ``(canonical, canonical, canonical, canonical)``. Patch and
    vertex labels are canonicalized lexicographically. Local half-edges traverse
    the patch boundary counter-clockwise; every shared edge must therefore occur
    once in each direction. ``halfedge_orientation`` is +1 when a half-edge runs
    from the lexicographically smaller endpoint to the larger endpoint and -1
    otherwise.
    """

    patch_labels: tuple[str, ...] = eqx.field(static=True)
    vertex_labels: tuple[str, ...] = eqx.field(static=True)
    patch_vertices: Array
    halfedge_patch_indices: Array
    halfedge_local_edges: Array
    halfedge_origin_vertices: Array
    halfedge_destination_vertices: Array
    halfedge_twins: Array
    halfedge_canonical_edges: Array
    halfedge_orientation: Array
    canonical_edges: Array
    shared_halfedges: Array
    boundary_halfedges: Array
    vertex_valence: Array
    vertex_kinds: tuple[PatchVertexKind, ...] = eqx.field(static=True)
    unsupported_vertex_labels: tuple[str, ...] = eqx.field(static=True)
    status: G1PatchStatus = eqx.field(static=True)
    topology_id: str = eqx.field(static=True)

    def __init__(
        self,
        patch_labels: Sequence[str],
        patch_vertices: Sequence[Sequence[str]],
        /,
    ) -> None:
        labels = _nonempty_labels(patch_labels, "patch_labels")
        corners = tuple(
            tuple(str(vertex) for vertex in patch) for patch in patch_vertices
        )
        if len(corners) != len(labels):
            raise PatchTopologyError(
                "patch_vertices must contain one four-corner record per patch."
            )
        if any(len(patch) != 4 for patch in corners):
            raise PatchTopologyError(
                "Each patch must provide vertices in (canonical, canonical, canonical, canonical) order."
            )
        if any(any(not vertex for vertex in patch) for patch in corners):
            raise PatchTopologyError("Patch vertex labels must be non-empty.")
        if any(len(set(patch)) != 4 for patch in corners):
            raise PatchTopologyError("A patch must contain four distinct vertices.")

        records = tuple(
            sorted(zip(labels, corners, strict=True), key=lambda item: item[0])
        )
        canonical_patch_labels = tuple(label for label, _ in records)
        canonical_corners = tuple(patch for _, patch in records)
        vertex_labels = tuple(
            sorted({vertex for patch in canonical_corners for vertex in patch})
        )
        vertex_index = {label: index for index, label in enumerate(vertex_labels)}
        patch_vertex_indices = np.asarray(
            [[vertex_index[vertex] for vertex in patch] for patch in canonical_corners],
            dtype=np.int32,
        )

        patch_count = len(canonical_patch_labels)
        halfedge_count = 4 * patch_count
        halfedge_patch = np.repeat(np.arange(patch_count, dtype=np.int32), 4)
        halfedge_local = np.tile(np.arange(4, dtype=np.int32), patch_count)
        origin = np.empty((halfedge_count,), dtype=np.int32)
        destination = np.empty((halfedge_count,), dtype=np.int32)
        for patch_index, vertices in enumerate(patch_vertex_indices):
            start = 4 * patch_index
            origin[start : start + 4] = vertices
            destination[start : start + 4] = vertices[
                np.asarray((1, 2, 3, 0), dtype=np.int32)
            ]

        edge_routes: dict[tuple[int, int], list[int]] = {}
        for halfedge in range(halfedge_count):
            endpoints = (int(origin[halfedge]), int(destination[halfedge]))
            key = (min(endpoints), max(endpoints))
            edge_routes.setdefault(key, []).append(halfedge)
        if any(len(routes) > 2 for routes in edge_routes.values()):
            raise PatchTopologyError(
                "An undirected patch edge may belong to at most two patches."
            )

        edge_keys = tuple(sorted(edge_routes))
        edge_index = {key: index for index, key in enumerate(edge_keys)}
        twins = np.full((halfedge_count,), -1, dtype=np.int32)
        canonical_edge = np.empty((halfedge_count,), dtype=np.int32)
        orientation = np.empty((halfedge_count,), dtype=np.int32)
        shared: list[tuple[int, int]] = []
        boundary: list[int] = []
        for key in edge_keys:
            routes = edge_routes[key]
            for halfedge in routes:
                canonical_edge[halfedge] = edge_index[key]
                orientation[halfedge] = 1 if int(origin[halfedge]) == key[0] else -1
            if len(routes) == 1:
                boundary.append(routes[0])
                continue
            left, right = routes
            if not (
                origin[left] == destination[right] and destination[left] == origin[right]
            ):
                raise PatchTopologyError(
                    "Shared half-edges must have opposite patch-boundary orientations."
                )
            twins[left], twins[right] = right, left
            ordered = tuple(
                sorted(
                    (left, right),
                    key=lambda value: (
                        canonical_patch_labels[int(halfedge_patch[value])],
                        int(halfedge_local[value]),
                    ),
                )
            )
            shared.append((ordered[0], ordered[1]))
        shared.sort(key=lambda pair: int(canonical_edge[pair[0]]))
        boundary.sort(key=lambda value: int(canonical_edge[value]))

        boundary_degree = np.zeros((len(vertex_labels),), dtype=np.int32)
        for halfedge in boundary:
            boundary_degree[int(origin[halfedge])] += 1
            boundary_degree[int(destination[halfedge])] += 1
        if np.any((boundary_degree != 0) & (boundary_degree != 2)):
            raise PatchTopologyError(
                "A manifold quad boundary must meet each boundary vertex in two edges."
            )

        vertex_patch_sets = [set() for _ in vertex_labels]
        for patch_index, vertices in enumerate(patch_vertex_indices):
            for vertex in vertices:
                vertex_patch_sets[int(vertex)].add(patch_index)
        valence = np.asarray(
            [len(incident) for incident in vertex_patch_sets], dtype=np.int32
        )
        kinds: list[PatchVertexKind] = []
        for vertex in range(len(vertex_labels)):
            if boundary_degree[vertex] == 0:
                kind = (
                    PatchVertexKind.REGULAR_INTERIOR
                    if valence[vertex] == 4
                    else PatchVertexKind.EXTRAORDINARY_INTERIOR
                )
            elif valence[vertex] == 1:
                kind = PatchVertexKind.REGULAR_CORNER
            elif valence[vertex] == 2:
                kind = PatchVertexKind.REGULAR_BOUNDARY
            else:
                kind = PatchVertexKind.EXTRAORDINARY_BOUNDARY
            kinds.append(kind)
        vertex_kinds = tuple(kinds)
        unsupported = tuple(
            vertex_labels[index]
            for index, kind in enumerate(vertex_kinds)
            if kind
            in (
                PatchVertexKind.EXTRAORDINARY_INTERIOR,
                PatchVertexKind.EXTRAORDINARY_BOUNDARY,
            )
        )
        status = _patch_status(vertex_kinds, len(shared))

        canonical_edges = np.asarray(edge_keys, dtype=np.int32).reshape((-1, 2))
        shared_array = np.asarray(shared, dtype=np.int32).reshape((-1, 2))
        boundary_array = np.asarray(boundary, dtype=np.int32)
        topology_id = canonical_fingerprint(
            {
                "kind": "prepared-biquintic-halfedge-topology",
                "patch_labels": canonical_patch_labels,
                "vertex_labels": vertex_labels,
                "patch_vertices": array_tree_fingerprint(patch_vertex_indices),
                "halfedge_twins": array_tree_fingerprint(twins),
                "canonical_edges": array_tree_fingerprint(canonical_edges),
                "shared_halfedges": array_tree_fingerprint(shared_array),
                "vertex_kinds": tuple(kind.value for kind in vertex_kinds),
                "status": status.value,
            }
        )

        self.patch_labels = canonical_patch_labels
        self.vertex_labels = vertex_labels
        self.patch_vertices = jnp.asarray(patch_vertex_indices)
        self.halfedge_patch_indices = jnp.asarray(halfedge_patch)
        self.halfedge_local_edges = jnp.asarray(halfedge_local)
        self.halfedge_origin_vertices = jnp.asarray(origin)
        self.halfedge_destination_vertices = jnp.asarray(destination)
        self.halfedge_twins = jnp.asarray(twins)
        self.halfedge_canonical_edges = jnp.asarray(canonical_edge)
        self.halfedge_orientation = jnp.asarray(orientation)
        self.canonical_edges = jnp.asarray(canonical_edges)
        self.shared_halfedges = jnp.asarray(shared_array)
        self.boundary_halfedges = jnp.asarray(boundary_array)
        self.vertex_valence = jnp.asarray(valence)
        self.vertex_kinds = vertex_kinds
        self.unsupported_vertex_labels = unsupported
        self.status = status
        self.topology_id = topology_id

    @property
    def patch_count(self) -> int:
        return len(self.patch_labels)

    @property
    def vertex_count(self) -> int:
        return len(self.vertex_labels)

    @property
    def halfedge_count(self) -> int:
        return 4 * self.patch_count

    @property
    def shared_edge_count(self) -> int:
        return self.shared_halfedges.shape[0]

    def vertex_kind(self, label: str, /) -> PatchVertexKind:
        label_ = str(label)
        if label_ not in self.vertex_labels:
            raise KeyError(f"Unknown patch vertex {label_!r}.")
        return self.vertex_kinds[self.vertex_labels.index(label_)]

    def halfedge_index(self, patch_label: str, edge: PatchEdge, /) -> int:
        label = str(patch_label)
        if label not in self.patch_labels:
            raise KeyError(f"Unknown patch {label!r}.")
        if not isinstance(edge, PatchEdge):
            raise TypeError("edge must be a PatchEdge.")
        return 4 * self.patch_labels.index(label) + int(edge)


def _edge_control_routes(
    patch_index: int,
    edge: PatchEdge,
    orientation: int,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    local = np.arange(_CONTROL_COUNT, dtype=np.int32)
    reverse = local[::-1]
    if edge is PatchEdge.V_MIN:
        u, v = local, np.zeros_like(local)
        inner_u, inner_v = local, np.ones_like(local)
    elif edge is PatchEdge.U_MAX:
        u, v = np.full_like(local, _BIQUINTIC_DEGREE), local
        inner_u, inner_v = np.full_like(local, _BIQUINTIC_DEGREE - 1), local
    elif edge is PatchEdge.V_MAX:
        u, v = reverse, np.full_like(local, _BIQUINTIC_DEGREE)
        inner_u, inner_v = reverse, np.full_like(local, _BIQUINTIC_DEGREE - 1)
    else:
        u, v = np.zeros_like(local), reverse
        inner_u, inner_v = np.ones_like(local), reverse
    boundary = patch_index * _CONTROL_COUNT_PER_PATCH + u * _CONTROL_COUNT + v
    interior = patch_index * _CONTROL_COUNT_PER_PATCH + inner_u * _CONTROL_COUNT + inner_v
    if orientation == -1:
        boundary = boundary[::-1]
        interior = interior[::-1]
    return boundary, interior


def _constraint_status(
    topology: PreparedHalfEdgePatchTopology,
    continuity: GluingContinuity,
    /,
) -> G1PatchStatus:
    if topology.shared_edge_count == 0:
        return G1PatchStatus.NO_SHARED_EDGES_UNSUPPORTED
    if continuity is GluingContinuity.G0:
        return G1PatchStatus.SUPPORTED
    return topology.status


def _assemble_constraint_routes(
    topology: PreparedHalfEdgePatchTopology,
    continuity: GluingContinuity,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    rows_per_seam = _CONTROL_COUNT * (2 if continuity is GluingContinuity.G1 else 1)
    source: list[int] = []
    target: list[int] = []
    values: list[float] = []
    halfedge_patch = np.asarray(topology.halfedge_patch_indices)
    halfedge_edge = np.asarray(topology.halfedge_local_edges)
    halfedge_orientation = np.asarray(topology.halfedge_orientation)
    for seam_index, pair in enumerate(np.asarray(topology.shared_halfedges)):
        routes: list[tuple[np.ndarray, np.ndarray]] = []
        for halfedge in pair:
            routes.append(
                _edge_control_routes(
                    int(halfedge_patch[halfedge]),
                    PatchEdge(int(halfedge_edge[halfedge])),
                    int(halfedge_orientation[halfedge]),
                )
            )
        (left_boundary, left_interior), (right_boundary, right_interior) = routes
        for control in range(_CONTROL_COUNT):
            row = seam_index * rows_per_seam + control
            source.extend((int(left_boundary[control]), int(right_boundary[control])))
            target.extend((row, row))
            values.extend((1.0, -1.0))
        if continuity is GluingContinuity.G1:
            for control in range(_CONTROL_COUNT):
                row = seam_index * rows_per_seam + _CONTROL_COUNT + control
                source.extend(
                    (
                        int(left_boundary[control]),
                        int(left_interior[control]),
                        int(right_boundary[control]),
                        int(right_interior[control]),
                    )
                )
                target.extend((row, row, row, row))
                values.extend(
                    (
                        float(_BIQUINTIC_DEGREE),
                        float(-_BIQUINTIC_DEGREE),
                        float(_BIQUINTIC_DEGREE),
                        float(-_BIQUINTIC_DEGREE),
                    )
                )
    row_count = rows_per_seam * topology.shared_edge_count
    return (
        np.asarray(source, dtype=np.int32),
        np.asarray(target, dtype=np.int32),
        np.asarray(values, dtype=np.float64),
        row_count,
    )


def _coefficient_value(
    coefficients: ArrayLike,
    topology: PreparedHalfEdgePatchTopology,
    /,
) -> Array:
    value = jnp.asarray(coefficients)
    expected = (topology.patch_count, _CONTROL_COUNT, _CONTROL_COUNT)
    if value.ndim < 3 or tuple(value.shape[:3]) != expected:
        raise ValueError(f"Biquintic coefficients must begin with shape {expected}.")
    if not jnp.issubdtype(value.dtype, jnp.inexact):
        value = value.astype(jnp.float64)
    return value


class BiquinticGluingConstraints(StrictModule, NonTrainableState):
    """Canonical sparse G0 or parametric-C1/G1 coefficient constraints."""

    topology: PreparedHalfEdgePatchTopology
    operator: SparseLinearMap
    continuity: GluingContinuity = eqx.field(static=True)
    status: G1PatchStatus = eqx.field(static=True)
    rows_per_seam: int = eqx.field(static=True)
    constraint_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        topology: PreparedHalfEdgePatchTopology,
        continuity: GluingContinuity = GluingContinuity.G1,
        /,
    ) -> None:
        if not isinstance(continuity, GluingContinuity):
            raise TypeError("continuity must be a GluingContinuity.")
        source, target, values, row_count = _assemble_constraint_routes(
            topology, continuity
        )
        relation = EdgeRelation(
            jnp.asarray(source),
            jnp.asarray(target),
            source_size=topology.patch_count * _CONTROL_COUNT_PER_PATCH,
            target_size=row_count,
        )
        coefficient_values = jnp.asarray(values)
        status = _constraint_status(topology, continuity)
        rows_per_seam = _CONTROL_COUNT * (2 if continuity is GluingContinuity.G1 else 1)
        identifier = canonical_fingerprint(
            {
                "kind": "biquintic-linear-gluing-constraints",
                "topology": topology.topology_id,
                "continuity": continuity.value,
                "source_indices": array_tree_fingerprint(source),
                "target_indices": array_tree_fingerprint(target),
                "values": array_tree_fingerprint(coefficient_values),
                "row_count": row_count,
                "status": status.value,
            }
        )
        operator = SparseLinearMap(
            relation,
            coefficient_values,
            operator_id=identifier,
        )
        self.topology = topology
        self.operator = operator
        self.continuity = continuity
        self.status = status
        self.rows_per_seam = rows_per_seam
        self.constraint_id = identifier

    @property
    def coefficient_count(self) -> int:
        return self.topology.patch_count * _CONTROL_COUNT_PER_PATCH

    @property
    def constraint_count(self) -> int:
        return self.operator.output_size

    def residual(self, coefficients: ArrayLike, /) -> Array:
        value = _coefficient_value(coefficients, self.topology)
        payload = tuple(value.shape[3:])
        flattened = value.reshape((self.coefficient_count, *payload))
        return self.operator.mv(flattened)

    def seam_evidence(
        self,
        coefficients: ArrayLike,
        parameters: ArrayLike,
        /,
        *,
        tolerance: float = 1.0e-7,
    ) -> "SeamContinuityEvidence":
        return _seam_evidence(self, coefficients, parameters, tolerance=tolerance)


class ProjectedBiquinticCoefficients(StrictModule):
    """Orthogonal coefficient projection with explicit algebraic residuals."""

    coefficients: Array
    residual_before: Array
    residual_after: Array
    correction_norm: Array
    finite: Array
    basis_id: str = eqx.field(static=True)


class BiquinticGluingBasis(StrictModule, NonTrainableState):
    """Phydrax-linalg right-nullspace basis of one supported gluing operator."""

    constraints: BiquinticGluingConstraints
    subspace: LinearSubspace
    nullspace_residual: Array
    rank: int = eqx.field(static=True)
    nullity: int = eqx.field(static=True)
    relative_rank_tolerance: float = eqx.field(static=True)
    basis_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        constraints: BiquinticGluingConstraints,
        /,
        *,
        relative_rank_tolerance: float = 1.0e-7,
    ) -> None:
        tolerance = float(relative_rank_tolerance)
        if not math.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("relative_rank_tolerance must be finite and non-negative.")
        if constraints.status is not G1PatchStatus.SUPPORTED:
            raise UnsupportedG1TopologyError(
                constraints.status,
                constraints.topology.unsupported_vertex_labels,
            )
        decomposition = factorize(
            constraints.operator,
            FactorizationPolicy(
                "svd",
                rank=RankPolicy(relative_cutoff=tolerance),
            ),
        )
        subspace = decomposition.right_nullspace()
        rank = int(np.asarray(decomposition.rank()))
        nullity = int(np.asarray(subspace.dimension))
        residual = constraints.operator.mv(subspace.basis)
        residual_norm = jnp.max(jnp.abs(residual))
        identifier = canonical_fingerprint(
            {
                "kind": "biquintic-gluing-nullspace-basis",
                "constraints": constraints.constraint_id,
                "relative_rank_tolerance": tolerance,
                "rank": rank,
                "nullity": nullity,
            }
        )
        self.constraints = constraints
        self.subspace = subspace
        self.nullspace_residual = residual_norm
        self.rank = rank
        self.nullity = nullity
        self.relative_rank_tolerance = tolerance
        self.basis_id = identifier

    @property
    def active_basis(self) -> Array:
        return self.subspace.basis[:, : self.nullity]

    def reconstruct(self, free_coefficients: ArrayLike, /) -> Array:
        coordinates = jnp.asarray(free_coefficients)
        if coordinates.ndim < 1 or coordinates.shape[0] != self.nullity:
            raise ValueError(f"Free coefficients must begin with nullity {self.nullity}.")
        if not jnp.issubdtype(coordinates.dtype, jnp.inexact):
            coordinates = coordinates.astype(self.active_basis.dtype)
        flattened = contract(
            "dn,n...->d...",
            self.active_basis.astype(coordinates.dtype),
            coordinates,
            backend="jax",
        )
        payload = tuple(coordinates.shape[1:])
        shape = (
            self.constraints.topology.patch_count,
            _CONTROL_COUNT,
            _CONTROL_COUNT,
            *payload,
        )
        return flattened.reshape(shape)

    def coordinates(self, coefficients: ArrayLike, /) -> Array:
        value = _coefficient_value(coefficients, self.constraints.topology)
        payload = tuple(value.shape[3:])
        flattened = value.reshape((self.constraints.coefficient_count, *payload))
        basis = self.active_basis.astype(flattened.dtype)
        return contract(
            "dn,d...->n...",
            jnp.conj(basis),
            flattened,
            backend="jax",
        )

    def project(self, coefficients: ArrayLike, /) -> ProjectedBiquinticCoefficients:
        value = _coefficient_value(coefficients, self.constraints.topology)
        projected = self.reconstruct(self.coordinates(value))
        residual_before = self.constraints.residual(value)
        residual_after = self.constraints.residual(projected)
        correction = projected - value
        correction_norm = jnp.sqrt(jnp.sum(jnp.abs(correction) ** 2))
        finite = (
            jnp.all(jnp.isfinite(projected))
            & jnp.all(jnp.isfinite(residual_before))
            & jnp.all(jnp.isfinite(residual_after))
        )
        return ProjectedBiquinticCoefficients(
            coefficients=projected,
            residual_before=residual_before,
            residual_after=residual_after,
            correction_norm=correction_norm,
            finite=finite,
            basis_id=self.basis_id,
        )


class SeamContinuityEvidence(StrictModule, NonTrainableState):
    """Sampled seam evidence; it is numerical evidence, not certification.

    ``preparation_status`` reports whether the selected construction path is
    supported. The ``g0_geometry_accepted`` and ``g1_geometry_accepted`` fields
    are separate physical-geometry checks over the supplied samples.
    """

    parameters: Array
    algebraic_residual: Array
    value_residual: Array
    tangent_residual: Array
    transverse_residual: Array
    maximum_value_residual: Array
    maximum_first_derivative_residual: Array
    finite: Array
    g0_geometry_accepted: Array
    g1_geometry_accepted: Array
    preparation_status: G1PatchStatus = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    constraint_id: str = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)

    @property
    def path_supported(self) -> bool:
        return self.preparation_status is G1PatchStatus.SUPPORTED


def _edge_jet(
    coefficients: Array,
    edge: PatchEdge,
    orientation: int,
    parameters: Array,
    /,
) -> tuple[Array, Array, Array]:
    halfedge_parameter = parameters if orientation == 1 else 1.0 - parameters
    zero = jnp.asarray(0.0, dtype=parameters.dtype)
    one = jnp.asarray(1.0, dtype=parameters.dtype)
    if edge is PatchEdge.V_MIN:
        u, v = halfedge_parameter, zero
    elif edge is PatchEdge.U_MAX:
        u, v = one, halfedge_parameter
    elif edge is PatchEdge.V_MAX:
        u, v = 1.0 - halfedge_parameter, one
    else:
        u, v = zero, 1.0 - halfedge_parameter
    knots = jnp.asarray(_OPEN_BIQUINTIC_KNOTS, dtype=parameters.dtype)
    stencils = tuple(
        bspline_jet_stencil(
            knots,
            coordinate,
            degree=_BIQUINTIC_DEGREE,
            maximum_order=1,
        )
        for coordinate in (u, v)
    )
    plan = TensorBSplineJetPlan(stencils, maximum_order=1)
    value = plan.value(coefficients)
    gradient = plan.gradient(coefficients)
    du, dv = gradient[..., 0], gradient[..., 1]
    if edge is PatchEdge.V_MIN:
        halfedge_tangent, outward = du, -dv
    elif edge is PatchEdge.U_MAX:
        halfedge_tangent, outward = dv, du
    elif edge is PatchEdge.V_MAX:
        halfedge_tangent, outward = -du, dv
    else:
        halfedge_tangent, outward = -dv, -du
    return value, float(orientation) * halfedge_tangent, outward


def _seam_evidence(
    constraints: BiquinticGluingConstraints,
    coefficients: ArrayLike,
    parameters: ArrayLike,
    /,
    *,
    tolerance: float,
) -> SeamContinuityEvidence:
    if constraints.topology.shared_edge_count == 0:
        raise UnsupportedG1TopologyError(
            G1PatchStatus.NO_SHARED_EDGES_UNSUPPORTED,
            (),
        )
    value = _coefficient_value(coefficients, constraints.topology)
    if value.ndim != 4 or value.shape[-1] < 1:
        raise ValueError(
            "Seam geometry coefficients must have shape (patches, 6, 6, dimension)."
        )
    if jnp.issubdtype(value.dtype, jnp.complexfloating):
        raise TypeError("Seam geometry coefficients must be real-valued.")
    sample_host = np.asarray(parameters, dtype=np.float64)
    if sample_host.ndim != 1 or sample_host.size == 0:
        raise ValueError("Seam parameters must be one non-empty rank-one array.")
    if not np.all(np.isfinite(sample_host)) or np.any(
        (sample_host < 0.0) | (sample_host > 1.0)
    ):
        raise ValueError("Seam parameters must be finite and lie in [0, 1].")
    tolerance_ = float(tolerance)
    if not math.isfinite(tolerance_) or tolerance_ < 0.0:
        raise ValueError("Seam tolerance must be finite and non-negative.")
    samples = jnp.asarray(sample_host, dtype=value.dtype)

    topology = constraints.topology
    patch_indices = np.asarray(topology.halfedge_patch_indices)
    local_edges = np.asarray(topology.halfedge_local_edges)
    orientations = np.asarray(topology.halfedge_orientation)
    value_residuals: list[Array] = []
    tangent_residuals: list[Array] = []
    transverse_residuals: list[Array] = []
    for pair in np.asarray(topology.shared_halfedges):
        jets: list[tuple[Array, Array, Array]] = []
        for halfedge in pair:
            patch_index = int(patch_indices[halfedge])
            jets.append(
                _edge_jet(
                    value[patch_index],
                    PatchEdge(int(local_edges[halfedge])),
                    int(orientations[halfedge]),
                    samples,
                )
            )
        (
            (left_value, left_tangent, left_outward),
            (
                right_value,
                right_tangent,
                right_outward,
            ),
        ) = jets
        value_residuals.append(left_value - right_value)
        tangent_residuals.append(left_tangent - right_tangent)
        transverse_residuals.append(left_outward + right_outward)
    value_residual = jnp.stack(value_residuals)
    tangent_residual = jnp.stack(tangent_residuals)
    transverse_residual = jnp.stack(transverse_residuals)
    maximum_value = jnp.max(jnp.abs(value_residual))
    maximum_first = jnp.maximum(
        jnp.max(jnp.abs(tangent_residual)),
        jnp.max(jnp.abs(transverse_residual)),
    )
    algebraic = constraints.residual(value)
    finite = (
        jnp.all(jnp.isfinite(value_residual))
        & jnp.all(jnp.isfinite(tangent_residual))
        & jnp.all(jnp.isfinite(transverse_residual))
        & jnp.all(jnp.isfinite(algebraic))
    )
    g0_accepted = finite & (maximum_value <= tolerance_)
    g1_accepted = g0_accepted & (maximum_first <= tolerance_)
    evidence_id = canonical_fingerprint(
        {
            "kind": "sampled-biquintic-seam-evidence",
            "constraint": constraints.constraint_id,
            "parameters": array_tree_fingerprint(sample_host),
            "tolerance": tolerance_,
            "claim": "sampled-numerical-evidence-not-certification",
        }
    )
    return SeamContinuityEvidence(
        parameters=samples,
        algebraic_residual=algebraic,
        value_residual=value_residual,
        tangent_residual=tangent_residual,
        transverse_residual=transverse_residual,
        maximum_value_residual=maximum_value,
        maximum_first_derivative_residual=maximum_first,
        finite=finite,
        g0_geometry_accepted=g0_accepted,
        g1_geometry_accepted=g1_accepted,
        preparation_status=constraints.status,
        tolerance=tolerance_,
        constraint_id=constraints.constraint_id,
        evidence_id=evidence_id,
    )


def biquintic_patches_from_coefficients(
    coefficients: ArrayLike, /
) -> tuple[BSplineSurfacePatch, ...]:
    """Convert ``(patch_count, 6, 6, 3)`` Bezier controls into B-spline patches.

    Concrete inputs retain exact rational source banks. Traced JAX inputs omit
    the control-point exact bank so forward- and reverse-mode differentiation
    passes cleanly through the returned patches.
    """
    raw = jnp.asarray(coefficients)
    if jnp.issubdtype(raw.dtype, jnp.complexfloating):
        raise TypeError("Biquintic patch coefficients must be real-valued.")
    controls = raw.astype(jnp.float64)
    if (
        controls.ndim != 4
        or controls.shape[0] < 1
        or tuple(controls.shape[1:]) != (_CONTROL_COUNT, _CONTROL_COUNT, 3)
    ):
        raise ValueError(
            "Biquintic patch coefficients must have shape (patch_count >= 1, 6, 6, 3)."
        )
    traced = isinstance(controls, Tracer)
    weights = jnp.ones((_CONTROL_COUNT, _CONTROL_COUNT), dtype=jnp.float64)
    knots = jnp.asarray(_OPEN_BIQUINTIC_KNOTS, dtype=jnp.float64)
    if traced:
        return tuple(
            BSplineSurfacePatch(
                controls[index],
                weights,
                knots,
                knots,
                _BIQUINTIC_DEGREE,
                _BIQUINTIC_DEGREE,
                exact_control_points=None,
                exact_weights=_EXACT_UNIT_WEIGHTS,
                exact_u_knots=_EXACT_BIQUINTIC_KNOTS,
                exact_v_knots=_EXACT_BIQUINTIC_KNOTS,
            )
            for index in range(controls.shape[0])
        )
    host_controls = np.asarray(controls, dtype=np.float64)
    if not np.all(np.isfinite(host_controls)):
        raise ValueError("Biquintic patch coefficients must be finite.")
    patches: list[BSplineSurfacePatch] = []
    for index in range(controls.shape[0]):
        exact_cp = tuple(
            tuple(
                tuple(Fraction.from_float(float(coord)) for coord in point)
                for point in row
            )
            for row in host_controls[index]
        )
        patches.append(
            BSplineSurfacePatch(
                controls[index],
                weights,
                knots,
                knots,
                _BIQUINTIC_DEGREE,
                _BIQUINTIC_DEGREE,
                exact_control_points=exact_cp,
                exact_weights=_EXACT_UNIT_WEIGHTS,
                exact_u_knots=_EXACT_BIQUINTIC_KNOTS,
                exact_v_knots=_EXACT_BIQUINTIC_KNOTS,
            )
        )
    return tuple(patches)


@lru_cache(maxsize=32)
def _bernstein_elevation_matrix(from_degree: int, to_degree: int, /) -> np.ndarray:
    matrix = np.zeros((to_degree + 1, from_degree + 1), dtype=np.float64)
    delta = to_degree - from_degree
    for row in range(to_degree + 1):
        start = max(0, row - delta)
        stop = min(from_degree, row)
        denom = math.comb(to_degree, row)
        for col in range(start, stop + 1):
            matrix[row, col] = (
                math.comb(from_degree, col) * math.comb(delta, row - col) / denom
            )
    return matrix


@lru_cache(maxsize=16)
def _bernstein_split_half_matrices(degree: int, /) -> tuple[np.ndarray, np.ndarray]:
    left = np.zeros((degree + 1, degree + 1), dtype=np.float64)
    right = np.zeros((degree + 1, degree + 1), dtype=np.float64)
    for row in range(degree + 1):
        scale = 0.5**row
        for col in range(row + 1):
            left[row, col] = math.comb(row, col) * scale
    for row in range(degree + 1):
        remaining = degree - row
        scale = 0.5**remaining
        for offset in range(remaining + 1):
            right[row, row + offset] = math.comb(remaining, offset) * scale
    return left, right


@lru_cache(maxsize=16)
def _bernstein_derivative_matrix(degree: int, /) -> np.ndarray:
    if degree == 0:
        return np.zeros((1, 1), dtype=np.float64)
    matrix = np.zeros((degree, degree + 1), dtype=np.float64)
    for row in range(degree):
        matrix[row, row] = -float(degree)
        matrix[row, row + 1] = float(degree)
    return matrix


@lru_cache(maxsize=32)
def _bernstein_product_tensor(left_degree: int, right_degree: int, /) -> np.ndarray:
    total = left_degree + right_degree
    tensor = np.zeros((total + 1, left_degree + 1, right_degree + 1), dtype=np.float64)
    for i in range(left_degree + 1):
        for j in range(right_degree + 1):
            tensor[i + j, i, j] = (
                math.comb(left_degree, i)
                * math.comb(right_degree, j)
                / math.comb(total, i + j)
            )
    return tensor


@lru_cache(maxsize=16)
def _bernstein_gram_matrix(degree: int, /) -> np.ndarray:
    gram = np.zeros((degree + 1, degree + 1), dtype=np.float64)
    factor = 2 * degree + 1
    for i in range(degree + 1):
        for j in range(degree + 1):
            gram[i, j] = (
                math.comb(degree, i)
                * math.comb(degree, j)
                / (factor * math.comb(2 * degree, i + j))
            )
    return gram


@lru_cache(maxsize=1)
def _biquintic_thin_plate_energy_matrix() -> np.ndarray:
    d1 = _bernstein_derivative_matrix(_BIQUINTIC_DEGREE)
    d2 = _bernstein_derivative_matrix(_BIQUINTIC_DEGREE - 1) @ d1
    g5 = _bernstein_gram_matrix(_BIQUINTIC_DEGREE)
    g4 = _bernstein_gram_matrix(_BIQUINTIC_DEGREE - 1)
    g3 = _bernstein_gram_matrix(_BIQUINTIC_DEGREE - 2)
    h_uu = np.kron(d2.T @ g3 @ d2, g5)
    h_uv = np.kron(d1.T @ g4 @ d1, d1.T @ g4 @ d1)
    h_vv = np.kron(g5, d2.T @ g3 @ d2)
    return h_uu + 2.0 * h_uv + h_vv


def _bernstein_basis_values(degree: int, parameter: float, /) -> np.ndarray:
    return np.asarray(
        [
            math.comb(degree, index)
            * (parameter**index)
            * ((1.0 - parameter) ** (degree - index))
            for index in range(degree + 1)
        ],
        dtype=np.float64,
    )


def _validate_curve_bank(
    values: ArrayLike,
    name: str,
    /,
    *,
    min_degree: int,
    max_degree: int,
) -> Array:
    raw = jnp.asarray(values)
    if jnp.issubdtype(raw.dtype, jnp.complexfloating):
        raise TypeError(f"{name} must be real-valued.")
    array = raw.astype(jnp.float64)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"{name} must have shape (side_count, control_count, 3).")
    if array.shape[0] < 3:
        raise ValueError(f"{name} must describe at least 3 boundary sides.")
    degree = array.shape[1] - 1
    if degree < min_degree or degree > max_degree:
        raise ValueError(
            f"{name} Bezier degree must lie in [{min_degree}, {max_degree}]; "
            f"got {degree}."
        )
    if not isinstance(array, Tracer):
        if not np.all(np.isfinite(np.asarray(array, dtype=np.float64))):
            raise ValueError(f"{name} must be finite.")
    return array


@final
class ExtraordinaryCornerBoundary(StrictModule):
    """N-sided closed boundary loop and prescribed outward cross-tangents (N >= 3).

    Side ``k`` runs counter-clockwise (when viewed from the outward normal) from
    outer corner ``P_k = B_k(0) = B_{k-1}(1)`` to ``P_{k+1} = B_k(1)``.
    Splitting each side at midpoint ``M_k = B_k(0.5)`` yields ``N`` quad sectors
    meeting at a central valence-``N`` extraordinary vertex ``C``.
    """

    boundary_curves: Array
    cross_derivatives: Array
    second_cross_derivatives: Array | None
    side_count: int = eqx.field(static=True)
    boundary_degree: int = eqx.field(static=True)
    cross_derivative_degree: int = eqx.field(static=True)

    def __init__(
        self,
        boundary_curves: ArrayLike,
        cross_derivatives: ArrayLike,
        /,
        *,
        second_cross_derivatives: ArrayLike | None = None,
    ) -> None:
        curves = _validate_curve_bank(
            boundary_curves,
            "boundary_curves",
            min_degree=1,
            max_degree=_BIQUINTIC_DEGREE,
        )
        tangents = _validate_curve_bank(
            cross_derivatives,
            "cross_derivatives",
            min_degree=0,
            max_degree=_BIQUINTIC_DEGREE,
        )
        if tangents.shape[0] != curves.shape[0]:
            raise ValueError(
                "boundary_curves and cross_derivatives must have the same side count."
            )
        second: Array | None
        if second_cross_derivatives is None:
            second = None
        else:
            second = _validate_curve_bank(
                second_cross_derivatives,
                "second_cross_derivatives",
                min_degree=0,
                max_degree=_BIQUINTIC_DEGREE,
            )
            if second.shape[0] != curves.shape[0]:
                raise ValueError(
                    "second_cross_derivatives must match boundary_curves side count."
                )
        if not isinstance(curves, Tracer):
            host_curves = np.asarray(curves, dtype=np.float64)
            scale = max(1.0, float(np.max(np.abs(host_curves))))
            closure_tol = 1.0e-7 * scale
            starts = host_curves[:, 0, :]
            prev_ends = np.roll(host_curves[:, -1, :], shift=1, axis=0)
            closure_gap = float(np.max(np.linalg.norm(starts - prev_ends, axis=-1)))
            if closure_gap > closure_tol:
                raise ValueError(
                    "boundary_curves must form a closed loop; "
                    f"maximum corner gap is {closure_gap:.3e}."
                )
        self.boundary_curves = curves
        self.cross_derivatives = tangents
        self.second_cross_derivatives = second
        self.side_count = curves.shape[0]
        self.boundary_degree = curves.shape[1] - 1
        self.cross_derivative_degree = tangents.shape[1] - 1

    @property
    def corners(self) -> Array:
        """Outer corner positions ``P_k = B_k(0)`` of shape ``(N, 3)``."""
        return self.boundary_curves[:, 0, :]

    @property
    def midpoints(self) -> Array:
        """Side midpoint positions ``M_k = B_k(0.5)`` of shape ``(N, 3)``."""
        weights = jnp.asarray(
            _bernstein_basis_values(self.boundary_degree, 0.5), dtype=jnp.float64
        )
        return contract("j,njc->nc", weights, self.boundary_curves, backend="jax")


@final
class ExtraordinaryCornerSeamEvidence(StrictModule, NonTrainableState):
    """Per-seam and per-sector continuous certification bounds for an N-sided cap."""

    spoke_position_gap_bounds: tuple[float, ...] = eqx.field(static=True)
    boundary_position_gap_bounds: tuple[float, ...] = eqx.field(static=True)
    spoke_g1_angle_bounds: tuple[float, ...] = eqx.field(static=True)
    boundary_g1_angle_bounds: tuple[float, ...] = eqx.field(static=True)
    sector_jacobian_lower_bounds: tuple[float, ...] = eqx.field(static=True)
    central_g2_curvature_mismatch: float = eqx.field(static=True)
    spoke_g2_curvature_mismatch: float = eqx.field(static=True)
    position_gap_bound: float = eqx.field(static=True)
    g1_angle_bound: float = eqx.field(static=True)
    minimum_jacobian_lower_bound: float = eqx.field(static=True)
    regularity_certified: bool = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)
    outer_g2_curvature_mismatch: float | None = eqx.field(static=True, default=None)


@final
class ExtraordinaryCornerCapResult(StrictModule):
    """Synthesized N-sector biquintic extraordinary corner cap and certification."""

    patches: tuple[BSplineSurfacePatch, ...]
    coefficients: Array
    central_point: Array
    central_normal: Array
    position_gap_bound: float = eqx.field(static=True)
    g1_angle_bound: float = eqx.field(static=True)
    minimum_jacobian_lower_bound: float = eqx.field(static=True)
    evidence: CertifiedApproximationEvidence
    seam_evidence: ExtraordinaryCornerSeamEvidence
    continuity: ExtraordinaryCornerContinuity = eqx.field(static=True)
    side_count: int = eqx.field(static=True)
    cap_id: str = eqx.field(static=True)

    @property
    def regularity_certified(self) -> bool:
        return self.evidence.regularity_certified

    @property
    def curvature_bound(self) -> float | None:
        return self.evidence.curvature_bound


def _reduce_degree_6_to_5(controls: Array, /) -> Array:
    """Hermite-exact reduction from degree 6 to degree 5 preserving 0,1,2 jets at ends."""
    d0 = controls[:, 0, :]
    d1 = (6.0 * controls[:, 1, :] - d0) / 5.0
    d2 = (6.0 * controls[:, 2, :] - 2.0 * d1) / 4.0
    d5 = controls[:, 6, :]
    d4 = (6.0 * controls[:, 5, :] - d5) / 5.0
    d3 = (6.0 * controls[:, 4, :] - 2.0 * d4) / 4.0
    return jnp.stack((d0, d1, d2, d3, d4, d5), axis=1)


def _require_small_solve_success(
    value: Array, successful: Array, context: str, /
) -> Array:
    if not isinstance(successful, Tracer) and not bool(
        np.all(np.asarray(successful, dtype=np.bool_))
    ):
        raise ValueError(f"{context} linear solve failed due to singular geometry.")
    return value


def _require_linear_solve_success(value: Array, status: Array, context: str, /) -> Array:
    if not isinstance(status, Tracer):
        status_arr = np.asarray(status)
        bad = status_arr != int(LinearSolveStatus.SUCCESS)
        if bool(np.any(bad)):
            first_bad = int(status_arr[bad].reshape((-1,))[0])
            raise ValueError(f"{context} linear solve failed with status {first_bad}.")
    return value


def _safe_unit_vectors(vectors: Array, /) -> tuple[Array, Array]:
    sq = jnp.sum(vectors * vectors, axis=-1, keepdims=True)
    positive = sq > 1.0e-60
    safe_norms = jnp.sqrt(jnp.where(positive, sq, 1.0))
    unit = jnp.where(positive, vectors / safe_norms, 0.0)
    return unit, jnp.where(positive, safe_norms, 0.0)


def _refine_quintic_cross_normal_alignment(
    w_controls: Array,
    edge_deriv: Array,
    target_cross: Array,
    /,
) -> Array:
    """Align degree-5 interior controls ``(w_2, w_3)`` to the target tangent plane.

    When ``w_controls`` already satisfies ``w(t) . N(t) = 0`` identically (the
    exact case for all boundary/cross degrees <= 4 or orthogonal corners), the
    minimizer leaves ``w_controls`` unchanged.
    """
    nodes, weights = np.polynomial.legendre.leggauss(7)
    ts = 0.5 * (nodes + 1.0)
    ws = 0.5 * weights
    deg_b = edge_deriv.shape[1] - 1
    deg_t = target_cross.shape[1] - 1
    basis_5 = jnp.asarray(
        np.stack([_bernstein_basis_values(5, float(t)) for t in ts], axis=0),
        dtype=jnp.float64,
    )
    basis_b = jnp.asarray(
        np.stack([_bernstein_basis_values(deg_b, float(t)) for t in ts], axis=0),
        dtype=jnp.float64,
    )
    basis_t = jnp.asarray(
        np.stack([_bernstein_basis_values(deg_t, float(t)) for t in ts], axis=0),
        dtype=jnp.float64,
    )
    qw = jnp.asarray(ws, dtype=jnp.float64)
    eb = contract("qj,njc->nqc", basis_b, edge_deriv, backend="jax")
    tc = contract("qj,njc->nqc", basis_t, target_cross, backend="jax")
    normals = jnp.cross(tc, eb)
    unit_n, _ = _safe_unit_vectors(normals)

    w_eval = contract("qj,njc->nqc", basis_5, w_controls, backend="jax")
    residual = jnp.sum(w_eval * unit_n, axis=-1)
    phi = basis_5[:, 2:4]
    n2 = unit_n[:, 2, :]
    n3 = unit_n[:, 4, :]
    c2 = phi[:, 0:1] * jnp.sum(unit_n * n2[:, None, :], axis=-1, keepdims=True)
    c3 = phi[:, 1:2] * jnp.sum(unit_n * n3[:, None, :], axis=-1, keepdims=True)
    design = jnp.concatenate((c2, c3), axis=-1)
    lhs = contract("q,nqa,nqb->nab", qw, design, design, backend="jax")
    lhs = lhs + 1.0e-14 * jnp.eye(2, dtype=jnp.float64)[None, :, :]
    rhs = -contract("q,nqa,nq->na", qw, design, residual, backend="jax")
    solve_res = solve_small_linear(_SMALL_PLAN_2, lhs, rhs)
    delta = _require_small_solve_success(
        solve_res.value, solve_res.successful, "Outer cross-normal refinement"
    )
    w_updated = w_controls.at[:, 2, :].add(delta[:, 0:1] * n2)
    return w_updated.at[:, 3, :].add(delta[:, 1:2] * n3)


def _solve_corner_gluing_scalars(
    boundary_curves: Array,
    cross_derivatives: Array,
    bp: Array,
    bpp: Array,
    tp: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Solve linear ``a_k`` and quadratic ``b_k`` G1 outer gluing scalars."""
    bp_prev_end = jnp.roll(bp[:, -1, :], shift=1, axis=0)
    t_prev_end = jnp.roll(cross_derivatives[:, -1, :], shift=1, axis=0)
    tp_prev_end = jnp.roll(tp[:, -1, :], shift=1, axis=0)
    bpp_prev_end = jnp.roll(bpp[:, -1, :], shift=1, axis=0)
    w_v = 0.5 * bp_prev_end
    w_u = -0.5 * bp[:, 0, :]

    m_plus = jnp.stack((t_prev_end, w_v), axis=-1)
    res_plus = solve_small_linear(
        _SMALL_PLAN_2,
        contract("nci,ncj->nij", m_plus, m_plus, backend="jax"),
        contract("nci,nc->ni", m_plus, w_u, backend="jax"),
    )
    ab_plus_prev = _require_small_solve_success(
        res_plus.value, res_plus.successful, "Outer corner plus gluing"
    )
    a_plus_1 = jnp.roll(ab_plus_prev[:, 0], shift=-1, axis=0)
    b_plus_1 = jnp.roll(ab_plus_prev[:, 1], shift=-1, axis=0)

    m_minus = jnp.stack((cross_derivatives[:, 0, :], w_u), axis=-1)
    res_minus = solve_small_linear(
        _SMALL_PLAN_2,
        contract("nci,ncj->nij", m_minus, m_minus, backend="jax"),
        contract("nci,nc->ni", m_minus, w_v, backend="jax"),
    )
    ab_minus = _require_small_solve_success(
        res_minus.value, res_minus.successful, "Outer corner minus gluing"
    )
    a_minus_1, b_minus_1 = ab_minus[:, 0], ab_minus[:, 1]

    if not isinstance(boundary_curves, Tracer) and not isinstance(
        cross_derivatives, Tracer
    ):
        if np.any(np.asarray(a_plus_1, dtype=np.float64) <= 0.0) or np.any(
            np.asarray(a_minus_1, dtype=np.float64) <= 0.0
        ):
            raise ValueError(
                "Outer corner tangent orientation is incompatible with "
                "cross_derivatives: cross_derivatives must point outward from a "
                "counter-clockwise boundary loop."
            )

    lam = 0.5 * (a_minus_1 + a_plus_1)
    ap_prime_prev = jnp.roll(a_plus_1 - lam, shift=1, axis=0)
    am_prime = a_minus_1 - lam
    a_plus_1_prev = jnp.roll(a_plus_1, shift=1, axis=0)
    b_plus_1_prev = jnp.roll(b_plus_1, shift=1, axis=0)

    r_plus = (
        ap_prime_prev[:, None] * t_prev_end
        + 0.5 * a_plus_1_prev[:, None] * tp_prev_end
        + 0.25 * b_plus_1_prev[:, None] * bpp_prev_end
    )
    r_minus = (
        am_prime[:, None] * cross_derivatives[:, 0, :]
        - 0.5 * a_minus_1[:, None] * tp[:, 0, :]
        + 0.25 * b_minus_1[:, None] * bpp[:, 0, :]
    )
    m_tw = jnp.stack((w_v, -w_u), axis=-1)
    res_tw = solve_small_linear(
        _SMALL_PLAN_2,
        contract("nci,ncj->nij", m_tw, m_tw, backend="jax"),
        contract("nci,nc->ni", m_tw, r_minus - r_plus, backend="jax"),
    )
    sol_tw = _require_small_solve_success(
        res_tw.value, res_tw.successful, "Outer corner twist compatibility"
    )
    bp_prime_1 = jnp.roll(sol_tw[:, 0], shift=-1, axis=0)
    bm_prime_1 = sol_tw[:, 1]

    m1 = b_minus_1 - 0.5 * bm_prime_1
    p1 = b_plus_1 - 0.5 * bp_prime_1
    beta = 0.5 * (p1 - m1)
    a_m_c = jnp.stack((lam, a_minus_1), axis=1)
    a_p_c = jnp.stack((lam, a_plus_1), axis=1)
    b_m_c = jnp.stack((-beta, m1, b_minus_1), axis=1)
    b_p_c = jnp.stack((beta, p1, b_plus_1), axis=1)
    return a_m_c, a_p_c, b_m_c, b_p_c


def _solve_dual_corner_gluing_scalars(
    cross_derivatives: Array,
    bp: Array,
    bpp: Array,
    tp: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Solve quadratic ``a_k`` (deg 2) and linear ``b_k`` (deg 1) G1 outer gluing scalars.

    For degree-5 boundaries (``deg_b == 5``) with ``deg_t <= 3``, both ``a(t)*T(t)`` and
    ``b(t)*B'(t)`` stay exact degree <= 5 without degree-6 reduction, yielding exact
    algebraic G1 outer seams while preserving midpoint C1 spoke and outer corner twist.
    """
    bp_prev_end = jnp.roll(bp[:, -1, :], shift=1, axis=0)
    t_prev_end = jnp.roll(cross_derivatives[:, -1, :], shift=1, axis=0)
    tp_prev_end = jnp.roll(tp[:, -1, :], shift=1, axis=0)
    bpp_prev_end = jnp.roll(bpp[:, -1, :], shift=1, axis=0)
    w_v = 0.5 * bp_prev_end
    w_u = -0.5 * bp[:, 0, :]

    m_plus = jnp.stack((t_prev_end, w_v), axis=-1)
    res_plus = solve_small_linear(
        _SMALL_PLAN_2,
        contract("nci,ncj->nij", m_plus, m_plus, backend="jax"),
        contract("nci,nc->ni", m_plus, w_u, backend="jax"),
    )
    ab_plus_prev = _require_small_solve_success(
        res_plus.value, res_plus.successful, "Outer corner plus gluing"
    )
    a_plus_1 = jnp.roll(ab_plus_prev[:, 0], shift=-1, axis=0)
    b_plus_1 = jnp.roll(ab_plus_prev[:, 1], shift=-1, axis=0)

    m_minus = jnp.stack((cross_derivatives[:, 0, :], w_u), axis=-1)
    res_minus = solve_small_linear(
        _SMALL_PLAN_2,
        contract("nci,ncj->nij", m_minus, m_minus, backend="jax"),
        contract("nci,nc->ni", m_minus, w_v, backend="jax"),
    )
    ab_minus = _require_small_solve_success(
        res_minus.value, res_minus.successful, "Outer corner minus gluing"
    )
    a_minus_1, b_minus_1 = ab_minus[:, 0], ab_minus[:, 1]

    beta = 0.5 * (b_plus_1 - b_minus_1)
    bm_prime_1 = 0.5 * (b_minus_1 + b_plus_1)
    bp_prime_prev = jnp.roll(bm_prime_1, shift=1, axis=0)
    a_plus_1_prev = jnp.roll(a_plus_1, shift=1, axis=0)
    b_plus_1_prev = jnp.roll(b_plus_1, shift=1, axis=0)

    r_plus_known = (
        0.5 * a_plus_1_prev[:, None] * tp_prev_end
        + bp_prime_prev[:, None] * w_v
        + 0.25 * b_plus_1_prev[:, None] * bpp_prev_end
    )
    r_minus_known = (
        -0.5 * a_minus_1[:, None] * tp[:, 0, :]
        + bm_prime_1[:, None] * w_u
        + 0.25 * b_minus_1[:, None] * bpp[:, 0, :]
    )
    m_tw = jnp.stack((t_prev_end, -cross_derivatives[:, 0, :]), axis=-1)
    res_tw = solve_small_linear(
        _SMALL_PLAN_2,
        contract("nci,ncj->nij", m_tw, m_tw, backend="jax"),
        contract("nci,nc->ni", m_tw, r_minus_known - r_plus_known, backend="jax"),
    )
    sol_tw = _require_small_solve_success(
        res_tw.value, res_tw.successful, "Dual outer corner twist compatibility"
    )
    ap_prime_1 = jnp.roll(sol_tw[:, 0], shift=-1, axis=0)
    am_prime_1 = sol_tw[:, 1]

    am_mid = a_minus_1 - 0.5 * am_prime_1
    ap_mid = a_plus_1 - 0.5 * ap_prime_1
    lam = 0.5 * (am_mid + ap_mid)
    a_m_c = jnp.stack((lam, am_mid, a_minus_1), axis=1)
    a_p_c = jnp.stack((lam, ap_mid, a_plus_1), axis=1)
    b_m_c = jnp.stack((-beta, b_minus_1), axis=1)
    b_p_c = jnp.stack((beta, b_plus_1), axis=1)
    return a_m_c, a_p_c, b_m_c, b_p_c


def _project_ribbon_term_to_quintic(term: Array, degree: int, /) -> tuple[Array, bool]:
    if degree <= _BIQUINTIC_DEGREE:
        elev = jnp.asarray(_bernstein_elevation_matrix(degree, _BIQUINTIC_DEGREE))
        return contract("ij,njc->nic", elev, term, backend="jax"), False
    return _reduce_degree_6_to_5(term), True


def _solve_outer_boundary_ribbons(
    boundary_curves: Array,
    cross_derivatives: Array,
    /,
    *,
    allow_dual_gluing: bool = True,
) -> tuple[
    Array, Array, Array, Array, Array, Array, Array, Array, Array, Array, Array, Array
]:
    """Compute half-edge degree-5 positions and G1-compatible cross ribbons."""
    side_count = boundary_curves.shape[0]
    deg_b = boundary_curves.shape[1] - 1
    deg_t = cross_derivatives.shape[1] - 1

    l_b, r_b = _bernstein_split_half_matrices(deg_b)
    l_t, r_t = _bernstein_split_half_matrices(deg_t)
    e_b5 = jnp.asarray(_bernstein_elevation_matrix(deg_b, _BIQUINTIC_DEGREE))
    d_b_mat = _bernstein_derivative_matrix(deg_b)
    d_b = jnp.asarray(d_b_mat)
    d_t = jnp.asarray(_bernstein_derivative_matrix(deg_t))
    d2_b = (
        jnp.asarray(_bernstein_derivative_matrix(deg_b - 1) @ d_b_mat)
        if deg_b >= 2
        else jnp.zeros((1, deg_b + 1), dtype=jnp.float64)
    )

    b_minus_raw = contract(
        "ij,njc->nic", jnp.asarray(l_b), boundary_curves, backend="jax"
    )[:, ::-1, :]
    b_plus_raw = contract("ij,njc->nic", jnp.asarray(r_b), boundary_curves, backend="jax")
    b_minus = contract("ij,njc->nic", e_b5, b_minus_raw, backend="jax")
    b_plus = contract("ij,njc->nic", e_b5, b_plus_raw, backend="jax")

    t_minus_raw = contract(
        "ij,njc->nic", jnp.asarray(l_t), cross_derivatives, backend="jax"
    )[:, ::-1, :]
    t_plus_raw = contract(
        "ij,njc->nic", jnp.asarray(r_t), cross_derivatives, backend="jax"
    )

    bp = contract("ij,njc->nic", d_b, boundary_curves, backend="jax")
    bpp = (
        contract("ij,njc->nic", d2_b, boundary_curves, backend="jax")
        if deg_b >= 2
        else jnp.zeros((side_count, 1, 3), dtype=jnp.float64)
    )
    tp = (
        contract("ij,njc->nic", d_t, cross_derivatives, backend="jax")
        if deg_t >= 1
        else jnp.zeros((side_count, 1, 3), dtype=jnp.float64)
    )

    a_m_c, a_p_c, b_m_c, b_p_c = _solve_corner_gluing_scalars(
        boundary_curves, cross_derivatives, bp, bpp, tp
    )
    p_1_t = jnp.asarray(_bernstein_product_tensor(1, deg_t))
    p_2_b = jnp.asarray(_bernstein_product_tensor(2, deg_b - 1))

    at_m5, deg6_a = _project_ribbon_term_to_quintic(
        contract("kij,ni,njc->nkc", p_1_t, a_m_c, t_minus_raw, backend="jax"),
        1 + deg_t,
    )
    at_p5, _ = _project_ribbon_term_to_quintic(
        contract("kij,ni,njc->nkc", p_1_t, a_p_c, t_plus_raw, backend="jax"),
        1 + deg_t,
    )
    bm_deriv = contract("ij,njc->nic", d_b, b_minus_raw, backend="jax")
    bp_deriv = contract("ij,njc->nic", d_b, b_plus_raw, backend="jax")
    bb_m5, deg6_b = _project_ribbon_term_to_quintic(
        contract("kij,ni,njc->nkc", p_2_b, b_m_c, bm_deriv, backend="jax"),
        2 + deg_b - 1,
    )
    bb_p5, _ = _project_ribbon_term_to_quintic(
        contract("kij,ni,njc->nkc", p_2_b, b_p_c, bp_deriv, backend="jax"),
        2 + deg_b - 1,
    )

    w_minus = at_m5 + bb_m5
    w_plus = at_p5 + bb_p5
    if deg6_a or deg6_b:
        w_minus = _refine_quintic_cross_normal_alignment(w_minus, bm_deriv, t_minus_raw)
        w_plus = _refine_quintic_cross_normal_alignment(w_plus, bp_deriv, t_plus_raw)
    if allow_dual_gluing and deg_b == _BIQUINTIC_DEGREE and deg_t <= 3:
        a_m_d, a_p_d, b_m_d, b_p_d = _solve_dual_corner_gluing_scalars(
            cross_derivatives, bp, bpp, tp
        )
        p_2_t = jnp.asarray(_bernstein_product_tensor(2, deg_t))
        p_1_b = jnp.asarray(_bernstein_product_tensor(1, deg_b - 1))
        at_md5, _ = _project_ribbon_term_to_quintic(
            contract("kij,ni,njc->nkc", p_2_t, a_m_d, t_minus_raw, backend="jax"),
            2 + deg_t,
        )
        at_pd5, _ = _project_ribbon_term_to_quintic(
            contract("kij,ni,njc->nkc", p_2_t, a_p_d, t_plus_raw, backend="jax"),
            2 + deg_t,
        )
        bb_md5, _ = _project_ribbon_term_to_quintic(
            contract("kij,ni,njc->nkc", p_1_b, b_m_d, bm_deriv, backend="jax"),
            1 + deg_b - 1,
        )
        bb_pd5, _ = _project_ribbon_term_to_quintic(
            contract("kij,ni,njc->nkc", p_1_b, b_p_d, bp_deriv, backend="jax"),
            1 + deg_b - 1,
        )
        w_minus_d = at_md5 + bb_md5
        w_plus_d = at_pd5 + bb_pd5
        use_dual = jnp.all(a_m_d > 1.0e-6) & jnp.all(a_p_d > 1.0e-6)
        e12 = jnp.asarray(_bernstein_elevation_matrix(1, 2))
        a_m_p2 = contract("ij,nj->ni", e12, a_m_c, backend="jax")
        a_p_p2 = contract("ij,nj->ni", e12, a_p_c, backend="jax")
        b_m_d2 = contract("ij,nj->ni", e12, b_m_d, backend="jax")
        b_p_d2 = contract("ij,nj->ni", e12, b_p_d, backend="jax")
        w_minus = jnp.where(use_dual, w_minus_d, w_minus)
        w_plus = jnp.where(use_dual, w_plus_d, w_plus)
        a_m_c = jnp.where(use_dual, a_m_d, a_m_p2)
        a_p_c = jnp.where(use_dual, a_p_d, a_p_p2)
        b_m_c = jnp.where(use_dual, b_m_d2, b_m_c)
        b_p_c = jnp.where(use_dual, b_p_d2, b_p_c)
    return (
        b_minus,
        b_plus,
        w_minus,
        w_plus,
        a_m_c,
        a_p_c,
        b_m_c,
        b_p_c,
        b_minus_raw,
        b_plus_raw,
        t_minus_raw,
        t_plus_raw,
    )


@lru_cache(maxsize=32)
def _extraordinary_cap_basis(
    side_count: int,
    continuity: ExtraordinaryCornerContinuity,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact G1 spoke + C2 center affine basis ``A`` and SPD energy ``H_total``.

    Free vector variables (``n_free = 6 + 6 * N``):
    - ``0``: central point ``C``
    - ``1, 2``: central tangent plane generators ``u_1, u_2``
    - ``3, 4, 5``: central 2-jet quadratic coefficients ``h_xx, h_xy, h_yy``
    - ``6 + 2k, 6 + 2k + 1``: antisymmetric spoke offsets ``delta_{k,2}, delta_{k,3}``
    - ``6 + 2N + 4k + 0..3``: sector interior controls ``(2,2),(2,3),(3,2),(3,3)``
    """
    n_free = 6 + 6 * side_count
    c_n = 2.0 * math.cos(2.0 * math.pi / side_count)
    mu = -2.0 * c_n / (2.0 + c_n)
    angles = tuple(2.0 * math.pi * k / side_count for k in range(side_count))
    cx = tuple(math.cos(angle) for angle in angles)
    cy = tuple(math.sin(angle) for angle in angles)

    q_basis = np.zeros((side_count, 5, n_free), dtype=np.float64)
    for k in range(side_count):
        q_basis[k, 0, 0] = 1.0
        q_basis[k, 1, 0] = 1.0
        q_basis[k, 1, 1] = 0.25 * cx[k]
        q_basis[k, 1, 2] = 0.25 * cy[k]
        q_basis[k, 2, 0] = 1.0
        q_basis[k, 2, 1] = 0.5 * cx[k]
        q_basis[k, 2, 2] = 0.5 * cy[k]
        q_basis[k, 2, 3] = (cx[k] ** 2) / 12.0
        q_basis[k, 2, 4] = (2.0 * cx[k] * cy[k]) / 12.0
        q_basis[k, 2, 5] = (cy[k] ** 2) / 12.0

    e45 = _bernstein_elevation_matrix(4, _BIQUINTIC_DEGREE)
    r_basis = contract("ij,njf->nif", e45, q_basis)
    v_basis = 4.0 * (q_basis[:, 1:, :] - q_basis[:, :-1, :])

    basis = np.zeros(
        (side_count, _CONTROL_COUNT, _CONTROL_COUNT, n_free), dtype=np.float64
    )
    for k in range(side_count):
        kp1 = (k + 1) % side_count
        basis[k, 0, :5, :] = r_basis[k, :5, :]
        basis[kp1, :5, 0, :] = r_basis[k, :5, :]

    for k in range(side_count):
        km1 = (k - 1) % side_count
        kp1 = (k + 1) % side_count
        basis[k, 1, 1, :] = basis[k, 1, 0, :] + basis[k, 0, 1, :] - basis[k, 0, 0, :]
        basis[k, 1, 1, 1] += (mu / 25.0) * (cx[km1] + cx[k])
        basis[k, 1, 1, 2] += (mu / 25.0) * (cy[km1] + cy[k])
        basis[k, 1, 1, 3] += (cx[km1] * cx[k]) / 25.0
        basis[k, 1, 1, 4] += (cx[km1] * cy[k] + cy[km1] * cx[k]) / 25.0
        basis[k, 1, 1, 5] += (cy[km1] * cy[k]) / 25.0

        d2_idx = 6 + 2 * k
        d3_idx = 6 + 2 * k + 1
        basis[k, 1, 2, :] = r_basis[k, 2, :] + (3.0 / 100.0) * c_n * v_basis[k, 2, :]
        basis[k, 1, 2, d2_idx] += 1.0
        basis[kp1, 2, 1, :] = r_basis[k, 2, :] + (3.0 / 100.0) * c_n * v_basis[k, 2, :]
        basis[kp1, 2, 1, d2_idx] -= 1.0

        basis[k, 1, 3, :] = r_basis[k, 3, :] + (1.0 / 100.0) * c_n * v_basis[k, 3, :]
        basis[k, 1, 3, d3_idx] += 1.0
        basis[kp1, 3, 1, :] = r_basis[k, 3, :] + (1.0 / 100.0) * c_n * v_basis[k, 3, :]
        basis[kp1, 3, 1, d3_idx] -= 1.0

        base = 6 + 2 * side_count + 4 * k
        basis[k, 2, 2, base + 0] = 1.0
        basis[k, 2, 3, base + 1] = 1.0
        basis[k, 3, 2, base + 2] = 1.0
        basis[k, 3, 3, base + 3] = 1.0

    h_patch = _biquintic_thin_plate_energy_matrix()
    total_controls = side_count * _CONTROL_COUNT_PER_PATCH
    h_global = np.zeros((total_controls, total_controls), dtype=np.float64)
    for k in range(side_count):
        start = k * _CONTROL_COUNT_PER_PATCH
        stop = start + _CONTROL_COUNT_PER_PATCH
        h_global[start:stop, start:stop] = h_patch

    match continuity:
        case "G1":
            pass
        case "G2":
            h_global = h_global + 16.0 * _spoke_g2_energy_matrix(side_count, c_n, mu)
        case unreachable:
            assert_never(unreachable)

    basis_flat = basis.reshape((total_controls, n_free))
    system_matrix = basis_flat.T @ h_global @ basis_flat
    rhs_operator = -(basis_flat.T @ h_global)
    glue_scalars = np.asarray((c_n, mu), dtype=np.float64)
    return basis, system_matrix, rhs_operator, e45, glue_scalars


def _spoke_g2_energy_matrix(side_count: int, c_n: float, mu: float, /) -> np.ndarray:
    """Quadratic L2 energy of the linearized G2 curvature jump along all N spokes."""
    total_controls = side_count * _CONTROL_COUNT_PER_PATCH
    h_g2 = np.zeros((total_controls, total_controls), dtype=np.float64)
    nodes, weights = np.polynomial.legendre.leggauss(8)
    ts = 0.5 * (nodes + 1.0)
    ws = 0.5 * weights
    for k in range(side_count):
        kp1 = (k + 1) % side_count
        off_l = k * _CONTROL_COUNT_PER_PATCH
        off_r = kp1 * _CONTROL_COUNT_PER_PATCH
        for t_raw, weight in zip(ts, ws, strict=True):
            t = float(t_raw)
            gamma = c_n * (1.0 - t) ** 2
            b5 = _bernstein_basis_values(5, t)
            b4 = _bernstein_basis_values(4, t)
            b3 = _bernstein_basis_values(3, t)
            row = np.zeros((total_controls,), dtype=np.float64)
            # + S_{kp1, vv}(t, 0) - S_{k, uu}(0, t)
            for idx in range(6):
                c = 20.0 * b5[idx]
                row[off_r + idx * 6 + 2] += c
                row[off_r + idx * 6 + 1] -= 2.0 * c
                row[off_r + idx * 6 + 0] += c
                row[off_l + 2 * 6 + idx] -= c
                row[off_l + 1 * 6 + idx] += 2.0 * c
                row[off_l + 0 * 6 + idx] -= c
            # + 2 * gamma * S_{k, uv}(0, t)
            for idx in range(5):
                c = 50.0 * gamma * b4[idx]
                row[off_l + 1 * 6 + (idx + 1)] += c
                row[off_l + 1 * 6 + idx] -= c
                row[off_l + 0 * 6 + (idx + 1)] -= c
                row[off_l + 0 * 6 + idx] += c
            # - gamma^2 * R''_k(t)
            for idx in range(4):
                c = -20.0 * (gamma**2) * b3[idx]
                row[off_l + 0 * 6 + (idx + 2)] += c
                row[off_l + 0 * 6 + (idx + 1)] -= 2.0 * c
                row[off_l + 0 * 6 + idx] += c
            # - 2 * mu * gamma * (S_{k, u}(0, t) + R'_k(t))
            for idx in range(6):
                c = -10.0 * mu * gamma * b5[idx]
                row[off_l + 1 * 6 + idx] += c
                row[off_l + 0 * 6 + idx] -= c
            for idx in range(5):
                c = -10.0 * mu * gamma * b4[idx]
                row[off_l + 0 * 6 + (idx + 1)] += c
                row[off_l + 0 * 6 + idx] -= c
            h_g2 += float(weight) * np.outer(row, row)
    return h_g2


def _assemble_cap_particular_controls(
    b_minus: Array,
    b_plus: Array,
    w_minus: Array,
    w_plus: Array,
    e45: np.ndarray,
    c_n: float,
    /,
) -> Array:
    """Assemble the particular biquintic control net ``P0`` carrying boundary data."""
    side_count = b_minus.shape[0]
    b_plus_prev = jnp.roll(b_plus, shift=1, axis=0)
    w_plus_prev = jnp.roll(w_plus, shift=1, axis=0)
    p0 = jnp.zeros((side_count, _CONTROL_COUNT, _CONTROL_COUNT, 3), dtype=jnp.float64)
    # Outer edges u=1 (i=5, side k-1) and v=1 (j=5, side k)
    p0 = p0.at[:, 5, :, :].set(b_plus_prev)
    p0 = p0.at[:, :, 5, :].set(b_minus)
    # Outer cross-derivative rows u=1 (i=4) and v=1 (j=4)
    p0 = p0.at[:, 4, :, :].set(b_plus_prev - w_plus_prev / 5.0)
    p0 = p0.at[:, :, 4, :].set(b_minus - w_minus / 5.0)
    p44_u = b_plus_prev[:, 4, :] - w_plus_prev[:, 4, :] / 5.0
    p44_v = b_minus[:, 4, :] - w_minus[:, 4, :] / 5.0
    p0 = p0.at[:, 4, 4, :].set(0.5 * (p44_u + p44_v))

    # Quartic spoke boundary terms q_{k, 3} and q_{k, 4}
    m_k = b_minus[:, 0, :]
    w_mid = 0.5 * (w_minus[:, 0, :] + w_plus[:, 0, :])
    q0 = jnp.zeros((side_count, 5, 3), dtype=jnp.float64)
    q0 = q0.at[:, 3, :].set(m_k - 0.25 * w_mid)
    q0 = q0.at[:, 4, :].set(m_k)

    r0 = contract("ij,njc->nic", jnp.asarray(e45), q0, backend="jax")
    v0 = 4.0 * (q0[:, 1:, :] - q0[:, :-1, :])
    r0_prev = jnp.roll(r0, shift=1, axis=0)
    v0_prev = jnp.roll(v0, shift=1, axis=0)

    # Spokes: sector k has (0, 0..4) = r0[k, :5]; sector k has (0..4, 0) = r0[k-1, :5]
    p0 = p0.at[:, 0, :5, :].set(r0[:, :5, :])
    p0 = p0.at[:, :5, 0, :].set(r0_prev[:, :5, :])

    # Spoke interior averages: (1, 2), (2, 1), (1, 3), (3, 1)
    avg2 = r0[:, 2, :] + (3.0 / 100.0) * c_n * v0[:, 2, :]
    avg2_prev = r0_prev[:, 2, :] + (3.0 / 100.0) * c_n * v0_prev[:, 2, :]
    avg3 = r0[:, 3, :] + (1.0 / 100.0) * c_n * v0[:, 3, :]
    avg3_prev = r0_prev[:, 3, :] + (1.0 / 100.0) * c_n * v0_prev[:, 3, :]
    p0 = p0.at[:, 1, 2, :].set(avg2)
    p0 = p0.at[:, 2, 1, :].set(avg2_prev)
    p0 = p0.at[:, 1, 3, :].set(avg3)
    p0 = p0.at[:, 3, 1, :].set(avg3_prev)
    return p0


@lru_cache(maxsize=16)
def _outer_g2_energy_operators(
    side_count: int, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Static Gauss-Legendre L2 operators for outer-boundary S_{vv}(u,1) and S_{uu}(1,v)."""
    total_controls = side_count * _CONTROL_COUNT_PER_PATCH
    nodes, weights = np.polynomial.legendre.leggauss(8)
    ts = 0.5 * (nodes + 1.0)
    ws = 0.5 * weights
    b5 = np.stack([_bernstein_basis_values(5, float(t)) for t in ts], axis=0)  # (8, 6)
    n_q = ts.shape[0]
    row_minus = np.zeros((side_count, n_q, total_controls), dtype=np.float64)
    row_plus = np.zeros((side_count, n_q, total_controls), dtype=np.float64)
    for k in range(side_count):
        kp1 = (k + 1) % side_count
        off_m = k * _CONTROL_COUNT_PER_PATCH
        off_p = kp1 * _CONTROL_COUNT_PER_PATCH
        for q_i in range(n_q):
            for idx in range(6):
                c = 20.0 * float(b5[q_i, idx])
                # S_{k, vv}(u, 1) = 20 * sum_i B_i^5(u) (P_{k,i,5} - 2*P_{k,i,4} + P_{k,i,3})
                row_minus[k, q_i, off_m + idx * 6 + 5] += c
                row_minus[k, q_i, off_m + idx * 6 + 4] -= 2.0 * c
                row_minus[k, q_i, off_m + idx * 6 + 3] += c
                # S_{kp1, uu}(1, v) = 20 * sum_j B_j^5(v) (P_{kp1,5,j} - 2*P_{kp1,4,j} + P_{kp1,3,j})
                row_plus[k, q_i, off_p + 5 * 6 + idx] += c
                row_plus[k, q_i, off_p + 4 * 6 + idx] -= 2.0 * c
                row_plus[k, q_i, off_p + 3 * 6 + idx] += c
    h_outer = contract("q,nqa,nqb->ab", ws, row_minus, row_minus)
    h_outer = h_outer + contract("q,nqa,nqb->ab", ws, row_plus, row_plus)
    return ts, ws, h_outer, np.stack((row_minus, row_plus), axis=0)


def _outer_g2_fairing_contribution(
    basis: np.ndarray,
    p0: Array,
    second_cross_derivatives: Array,
    a_m_c: Array,
    a_p_c: Array,
    b_m_c: Array,
    b_p_c: Array,
    b_minus_raw: Array,
    b_plus_raw: Array,
    t_minus_raw: Array,
    t_plus_raw: Array,
    /,
    *,
    weight: float = 16.0,
) -> tuple[np.ndarray, Array]:
    """Assemble exact outer-boundary G2 energy ``weight * (A^T H_outer A)`` and RHS.

    Matches the full G2 reparameterization formula
    ``Q(t) = a(t)^2 K(t) + 2 a(t) b(t) T'(t) + b(t)^2 B''(t)``
    in L2 via 8-point Gauss-Legendre quadrature jointly inside the SPD fairing solve.
    """
    side_count = b_minus_raw.shape[0]
    n_free = basis.shape[-1]
    basis_flat = basis.reshape((side_count * _CONTROL_COUNT_PER_PATCH, n_free))
    ts, ws, h_outer, rows_mp = _outer_g2_energy_operators(side_count)
    deg_k = second_cross_derivatives.shape[1] - 1
    deg_t = t_minus_raw.shape[1] - 1
    deg_b = b_minus_raw.shape[1] - 1

    l_k, r_k = _bernstein_split_half_matrices(deg_k)
    k_minus_raw = contract(
        "ij,njc->nic", jnp.asarray(l_k), second_cross_derivatives, backend="jax"
    )[:, ::-1, :]
    k_plus_raw = contract(
        "ij,njc->nic", jnp.asarray(r_k), second_cross_derivatives, backend="jax"
    )
    dt_mat = jnp.asarray(_bernstein_derivative_matrix(deg_t))
    tm_d = (
        contract("ij,njc->nic", dt_mat, t_minus_raw, backend="jax")
        if deg_t >= 1
        else jnp.zeros((side_count, 1, 3), dtype=jnp.float64)
    )
    tp_d = (
        contract("ij,njc->nic", dt_mat, t_plus_raw, backend="jax")
        if deg_t >= 1
        else jnp.zeros((side_count, 1, 3), dtype=jnp.float64)
    )
    d2_b_mat = (
        _bernstein_derivative_matrix(deg_b - 1) @ _bernstein_derivative_matrix(deg_b)
        if deg_b >= 2
        else np.zeros((1, deg_b + 1), dtype=np.float64)
    )
    bm_dd = (
        contract("ij,njc->nic", jnp.asarray(d2_b_mat), b_minus_raw, backend="jax")
        if deg_b >= 2
        else jnp.zeros((side_count, 1, 3), dtype=jnp.float64)
    )
    bp_dd = (
        contract("ij,njc->nic", jnp.asarray(d2_b_mat), b_plus_raw, backend="jax")
        if deg_b >= 2
        else jnp.zeros((side_count, 1, 3), dtype=jnp.float64)
    )

    def eval_bank(bank: Array) -> Array:
        deg = bank.shape[1] - 1
        b_mat = jnp.asarray(
            np.stack([_bernstein_basis_values(deg, float(t)) for t in ts], axis=0),
            dtype=jnp.float64,
        )
        return contract("qj,nj...->nq...", b_mat, bank, backend="jax")

    a_m_q = eval_bank(a_m_c)
    a_p_q = eval_bank(a_p_c)
    b_m_q = eval_bank(b_m_c)
    b_p_q = eval_bank(b_p_c)
    q_minus = (
        (a_m_q**2)[:, :, None] * eval_bank(k_minus_raw)
        + (2.0 * a_m_q * b_m_q)[:, :, None] * eval_bank(tm_d)
        + (b_m_q**2)[:, :, None] * eval_bank(bm_dd)
    )
    q_plus = (
        (a_p_q**2)[:, :, None] * eval_bank(k_plus_raw)
        + (2.0 * a_p_q * b_p_q)[:, :, None] * eval_bank(tp_d)
        + (b_p_q**2)[:, :, None] * eval_bank(bp_dd)
    )

    p0_flat = p0.reshape((-1, 3))
    r_m = jnp.asarray(rows_mp[0], dtype=jnp.float64)
    r_p = jnp.asarray(rows_mp[1], dtype=jnp.float64)
    res_m = q_minus - contract("nqa,ac->nqc", r_m, p0_flat, backend="jax")
    res_p = q_plus - contract("nqa,ac->nqc", r_p, p0_flat, backend="jax")
    qw = jnp.asarray(ws, dtype=jnp.float64)
    grad_p = contract("q,nqa,nqc->ac", qw, r_m, res_m, backend="jax") + contract(
        "q,nqa,nqc->ac", qw, r_p, res_p, backend="jax"
    )
    delta_sys = weight * (basis_flat.T @ h_outer @ basis_flat)
    delta_rhs = weight * (jnp.asarray(basis_flat.T, dtype=jnp.float64) @ grad_p)
    return delta_sys, delta_rhs


def _solve_cap_free_variables(
    system_matrix: np.ndarray,
    rhs_operator: np.ndarray,
    p0: Array,
    *,
    central_point: Array | None,
    central_normal: Array | None,
    extra_rhs: Array | None = None,
) -> tuple[Array, Array, Array, Array]:
    """Solve the SPD fairing system using ``phydrax.linalg.solve``."""
    n_free = system_matrix.shape[0]
    p0_flat = p0.reshape((-1, 3))
    rhs_full = jnp.asarray(rhs_operator) @ p0_flat  # (n_free, 3)
    if extra_rhs is not None:
        rhs_full = rhs_full + extra_rhs

    if central_point is not None:
        m_sub = jnp.asarray(system_matrix[1:, 1:], dtype=jnp.float64)
        rhs_sub = (
            rhs_full[1:, :]
            - jnp.asarray(system_matrix[1:, 0:1], dtype=jnp.float64)
            @ central_point[None, :]
        )
        u1_idx, u2_idx = 0, 1
    else:
        m_sub = jnp.asarray(system_matrix, dtype=jnp.float64)
        rhs_sub = rhs_full
        u1_idx, u2_idx = 1, 2

    sub_size = m_sub.shape[0]
    policy = LinearSolvePolicy(DenseLU())
    operator = DenseLinearOperator(m_sub)
    system = LinearSystem(operator)

    if central_normal is None:
        res_unc = solve(system, rhs_sub, policy=policy, rhs_layout=RHSLayout((3,)))
        solved = _require_linear_solve_success(
            res_unc.value, res_unc.status, "Extraordinary cap fairing"
        )
    else:
        n_hat, _ = _safe_unit_vectors(central_normal)
        e_u = jnp.zeros((sub_size, 2), dtype=jnp.float64)
        e_u = e_u.at[u1_idx, 0].set(1.0)
        e_u = e_u.at[u2_idx, 1].set(1.0)
        combined_rhs = jnp.concatenate((rhs_sub, e_u), axis=1)  # (sub_size, 5)
        res_comb = solve(system, combined_rhs, policy=policy, rhs_layout=RHSLayout((5,)))
        combined_sol = _require_linear_solve_success(
            res_comb.value, res_comb.status, "Extraordinary cap constrained fairing"
        )
        x_unc = combined_sol[:, :3]
        g_cols = combined_sol[:, 3:]  # (sub_size, 2)
        schur = jnp.stack(
            (
                jnp.stack((g_cols[u1_idx, 0], g_cols[u1_idx, 1])),
                jnp.stack((g_cols[u2_idx, 0], g_cols[u2_idx, 1])),
            )
        )
        violation = jnp.stack(
            (jnp.dot(x_unc[u1_idx], n_hat), jnp.dot(x_unc[u2_idx], n_hat))
        )
        res_mult = solve_small_linear(_SMALL_PLAN_2, schur, violation)
        multipliers = _require_small_solve_success(
            res_mult.value, res_mult.successful, "Extraordinary cap normal multiplier"
        )
        solved = x_unc - (g_cols @ multipliers)[:, None] * n_hat[None, :]

    if central_point is not None:
        x_full = jnp.concatenate((central_point[None, :], solved), axis=0)
    else:
        x_full = solved

    if x_full.shape != (n_free, 3):
        raise RuntimeError(
            "Extraordinary cap solve returned unexpected free-variable shape."
        )

    center = x_full[0]
    u1, u2 = x_full[1], x_full[2]
    normal_raw = jnp.cross(u1, u2)
    computed_normal, normal_norm_vec = _safe_unit_vectors(normal_raw)
    normal_norm = normal_norm_vec[0]
    return x_full, center, computed_normal, normal_norm


# --- Outward-rounded binary64 interval & exact Bernstein certification ---


def _iv_sub(
    a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    return np.nextafter(a_lo - b_hi, -np.inf), np.nextafter(a_hi - b_lo, np.inf)


def _iv_mul(
    a_lo: np.ndarray | float,
    a_hi: np.ndarray | float,
    b_lo: np.ndarray | float,
    b_hi: np.ndarray | float,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    p1 = np.asarray(a_lo, dtype=np.float64) * np.asarray(b_lo, dtype=np.float64)
    p2 = np.asarray(a_lo, dtype=np.float64) * np.asarray(b_hi, dtype=np.float64)
    p3 = np.asarray(a_hi, dtype=np.float64) * np.asarray(b_lo, dtype=np.float64)
    p4 = np.asarray(a_hi, dtype=np.float64) * np.asarray(b_hi, dtype=np.float64)
    lo = np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))
    hi = np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))
    return np.nextafter(lo, -np.inf), np.nextafter(hi, np.inf)


def _iv_sum(
    lo_arr: np.ndarray, hi_arr: np.ndarray, axis: int, /
) -> tuple[np.ndarray, np.ndarray]:
    count = lo_arr.shape[axis]
    sum_lo = np.sum(lo_arr, axis=axis)
    sum_hi = np.sum(hi_arr, axis=axis)
    if count <= 1:
        return np.asarray(sum_lo, dtype=np.float64), np.asarray(sum_hi, dtype=np.float64)
    mag = np.sum(np.maximum(np.abs(lo_arr), np.abs(hi_arr)), axis=axis)
    error = (2.0 * count * _FLOAT64_EPS) * mag + count * _FLOAT64_TINY
    return (
        np.nextafter(sum_lo - error, -np.inf),
        np.nextafter(sum_hi + error, np.inf),
    )


def _iv_vector_norm_upper(lo: np.ndarray, hi: np.ndarray, /) -> np.ndarray:
    mag = np.maximum(np.abs(lo), np.abs(hi))
    sq0 = np.nextafter(mag[..., 0] * mag[..., 0], np.inf)
    sq1 = np.nextafter(mag[..., 1] * mag[..., 1], np.inf)
    sq2 = np.nextafter(mag[..., 2] * mag[..., 2], np.inf)
    sum_sq = np.nextafter(np.nextafter(sq0 + sq1, np.inf) + sq2, np.inf)
    return np.nextafter(np.sqrt(sum_sq), np.inf)


@lru_cache(maxsize=64)
def _binomial_weight_bounds(
    left_degree: int, right_degree: int, /
) -> tuple[np.ndarray, np.ndarray]:
    total = left_degree + right_degree
    w_lo = np.zeros((total + 1, left_degree + 1, right_degree + 1), dtype=np.float64)
    w_hi = np.zeros((total + 1, left_degree + 1, right_degree + 1), dtype=np.float64)
    for i in range(left_degree + 1):
        for j in range(right_degree + 1):
            num = math.comb(left_degree, i) * math.comb(right_degree, j)
            den = math.comb(total, i + j)
            val = num / den
            exact_ratio = Fraction(num, den)
            rep = Fraction.from_float(val)
            w_lo[i + j, i, j] = (
                math.nextafter(val, -math.inf) if rep > exact_ratio else val
            )
            w_hi[i + j, i, j] = (
                math.nextafter(val, math.inf) if rep < exact_ratio else val
            )
    return w_lo, w_hi


def _iv_split_half_axis0(
    lo: np.ndarray, hi: np.ndarray, /
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    degree = lo.shape[0] - 1
    left_lo, left_hi = [lo[0]], [hi[0]]
    right_lo, right_hi = [lo[-1]], [hi[-1]]
    cur_lo, cur_hi = lo, hi
    for _ in range(degree):
        cur_lo = np.nextafter(0.5 * (cur_lo[:-1] + cur_lo[1:]), -np.inf)
        cur_hi = np.nextafter(0.5 * (cur_hi[:-1] + cur_hi[1:]), np.inf)
        left_lo.append(cur_lo[0])
        left_hi.append(cur_hi[0])
        right_lo.append(cur_lo[-1])
        right_hi.append(cur_hi[-1])
    return (
        (np.stack(left_lo, axis=0), np.stack(left_hi, axis=0)),
        (np.stack(right_lo[::-1], axis=0), np.stack(right_hi[::-1], axis=0)),
    )


def _iv_elevate_1d(
    lo: np.ndarray, hi: np.ndarray, to_degree: int, /
) -> tuple[np.ndarray, np.ndarray]:
    from_degree = lo.shape[0] - 1
    if from_degree == to_degree:
        return lo, hi
    delta = to_degree - from_degree
    out_lo = np.empty((to_degree + 1, *lo.shape[1:]), dtype=np.float64)
    out_hi = np.empty((to_degree + 1, *lo.shape[1:]), dtype=np.float64)
    for row in range(to_degree + 1):
        start = max(0, row - delta)
        stop = min(from_degree, row)
        denom = math.comb(to_degree, row)
        terms_lo: list[np.ndarray] = []
        terms_hi: list[np.ndarray] = []
        for col in range(start, stop + 1):
            num = math.comb(from_degree, col) * math.comb(delta, row - col)
            val = num / denom
            ratio = Fraction(num, denom)
            rep = Fraction.from_float(val)
            w_l = math.nextafter(val, -math.inf) if rep > ratio else val
            w_h = math.nextafter(val, math.inf) if rep < ratio else val
            tl, th = _iv_mul(w_l, w_h, lo[col], hi[col])
            terms_lo.append(tl)
            terms_hi.append(th)
        out_lo[row], out_hi[row] = _iv_sum(
            np.stack(terms_lo, axis=0), np.stack(terms_hi, axis=0), 0
        )
    return out_lo, out_hi


def _iv_bernstein_product_1d(
    a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    d1 = a_lo.shape[0] - 1
    d2 = b_lo.shape[0] - 1
    total = d1 + d2
    w_lo, w_hi = _binomial_weight_bounds(d1, d2)
    out_lo = np.empty((total + 1, *a_lo.shape[1:]), dtype=np.float64)
    out_hi = np.empty((total + 1, *a_lo.shape[1:]), dtype=np.float64)
    for k in range(total + 1):
        i_start = max(0, k - d2)
        i_stop = min(d1, k)
        terms_lo: list[np.ndarray] = []
        terms_hi: list[np.ndarray] = []
        for i in range(i_start, i_stop + 1):
            j = k - i
            pl, ph = _iv_mul(a_lo[i], a_hi[i], b_lo[j], b_hi[j])
            wl, wh = _iv_mul(float(w_lo[k, i, j]), float(w_hi[k, i, j]), pl, ph)
            terms_lo.append(wl)
            terms_hi.append(wh)
        out_lo[k], out_hi[k] = _iv_sum(
            np.stack(terms_lo, axis=0), np.stack(terms_hi, axis=0), 0
        )
    return out_lo, out_hi


def _iv_bernstein_cross_1d(
    a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    comps_lo: list[np.ndarray] = []
    comps_hi: list[np.ndarray] = []
    for c1, c2 in ((1, 2), (2, 0), (0, 1)):
        p1_lo, p1_hi = _iv_bernstein_product_1d(
            a_lo[..., c1], a_hi[..., c1], b_lo[..., c2], b_hi[..., c2]
        )
        p2_lo, p2_hi = _iv_bernstein_product_1d(
            a_lo[..., c2], a_hi[..., c2], b_lo[..., c1], b_hi[..., c1]
        )
        dl, dh = _iv_sub(p1_lo, p1_hi, p2_lo, p2_hi)
        comps_lo.append(dl)
        comps_hi.append(dh)
    return np.stack(comps_lo, axis=-1), np.stack(comps_hi, axis=-1)


def _iv_bernstein_dot_1d(
    a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    terms_lo: list[np.ndarray] = []
    terms_hi: list[np.ndarray] = []
    for comp in range(3):
        pl, ph = _iv_bernstein_product_1d(
            a_lo[..., comp], a_hi[..., comp], b_lo[..., comp], b_hi[..., comp]
        )
        terms_lo.append(pl)
        terms_hi.append(ph)
    return _iv_sum(np.stack(terms_lo, axis=0), np.stack(terms_hi, axis=0), 0)


def _iv_bernstein_cross_2d(
    u_lo: np.ndarray, u_hi: np.ndarray, v_lo: np.ndarray, v_hi: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    du1, dv1 = u_lo.shape[0] - 1, u_lo.shape[1] - 1
    du2, dv2 = v_lo.shape[0] - 1, v_lo.shape[1] - 1
    du, dv = du1 + du2, dv1 + dv2
    wu_lo, wu_hi = _binomial_weight_bounds(du1, du2)
    wv_lo, wv_hi = _binomial_weight_bounds(dv1, dv2)

    def scalar_prod(
        a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, /
    ) -> tuple[np.ndarray, np.ndarray]:
        pl, ph = _iv_mul(
            a_lo[:, :, None, None],
            a_hi[:, :, None, None],
            b_lo[None, None, :, :],
            b_hi[None, None, :, :],
        )
        out_lo = np.empty((du + 1, dv + 1), dtype=np.float64)
        out_hi = np.empty((du + 1, dv + 1), dtype=np.float64)
        for ku in range(du + 1):
            i1s = np.arange(max(0, ku - du2), min(du1, ku) + 1)
            i2s = ku - i1s
            ml, mh = _iv_mul(
                wu_lo[ku, i1s, i2s][:, None, None],
                wu_hi[ku, i1s, i2s][:, None, None],
                pl[i1s, :, i2s, :],
                ph[i1s, :, i2s, :],
            )
            sl, sh = _iv_sum(ml, mh, 0)
            for kv in range(dv + 1):
                j1s = np.arange(max(0, kv - dv2), min(dv1, kv) + 1)
                j2s = kv - j1s
                ml2, mh2 = _iv_mul(
                    wv_lo[kv, j1s, j2s],
                    wv_hi[kv, j1s, j2s],
                    sl[j1s, j2s],
                    sh[j1s, j2s],
                )
                out_lo[ku, kv], out_hi[ku, kv] = _iv_sum(ml2, mh2, 0)
        return out_lo, out_hi

    comps_lo: list[np.ndarray] = []
    comps_hi: list[np.ndarray] = []
    for c1, c2 in ((1, 2), (2, 0), (0, 1)):
        p1_lo, p1_hi = scalar_prod(
            u_lo[..., c1], u_hi[..., c1], v_lo[..., c2], v_hi[..., c2]
        )
        p2_lo, p2_hi = scalar_prod(
            u_lo[..., c2], u_hi[..., c2], v_lo[..., c1], v_hi[..., c1]
        )
        dl, dh = _iv_sub(p1_lo, p1_hi, p2_lo, p2_hi)
        comps_lo.append(dl)
        comps_hi.append(dh)
    return np.stack(comps_lo, axis=-1), np.stack(comps_hi, axis=-1)


def _exact_surface_jacobian_net(patch: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
    exact_u = tuple(
        tuple(
            tuple(
                Fraction(5)
                * (
                    Fraction.from_float(float(patch[i + 1, j, comp]))
                    - Fraction.from_float(float(patch[i, j, comp]))
                )
                for j in range(_CONTROL_COUNT)
            )
            for i in range(_BIQUINTIC_DEGREE)
        )
        for comp in range(3)
    )
    exact_v = tuple(
        tuple(
            tuple(
                Fraction(5)
                * (
                    Fraction.from_float(float(patch[i, j + 1, comp]))
                    - Fraction.from_float(float(patch[i, j, comp]))
                )
                for j in range(_BIQUINTIC_DEGREE)
            )
            for i in range(_CONTROL_COUNT)
        )
        for comp in range(3)
    )
    nets: list[tuple[tuple[ExactScalar, ...], ...]] = []
    for c1, c2 in ((1, 2), (2, 0), (0, 1)):
        nets.append(
            _tensor_bernstein_linear_combination(
                (
                    (Fraction(1), _tensor_bernstein_product(exact_u[c1], exact_v[c2])),
                    (Fraction(-1), _tensor_bernstein_product(exact_u[c2], exact_v[c1])),
                )
            )
        )
    return _interval_tensor_stack(nets)


def _certify_jacobian_lower_bound_2d(
    patch: np.ndarray,
    /,
    *,
    exact_rational: bool,
    max_splits: int = 64,
) -> float:
    """Continuous lower bound on ``inf_{(u,v) in [0,1]^2} ||S_u x S_v||_2``."""
    if not np.all(np.isfinite(patch)):
        return 0.0
    if exact_rational:
        c_lo, c_hi = _exact_surface_jacobian_net(patch)
    else:
        su_lo, su_hi = _iv_sub(patch[1:, :], patch[1:, :], patch[:-1, :], patch[:-1, :])
        u_lo, u_hi = _iv_mul(5.0, 5.0, su_lo, su_hi)
        sv_lo, sv_hi = _iv_sub(patch[:, 1:], patch[:, 1:], patch[:, :-1], patch[:, :-1])
        v_lo, v_hi = _iv_mul(5.0, 5.0, sv_lo, sv_hi)
        c_lo, c_hi = _iv_bernstein_cross_2d(u_lo, u_hi, v_lo, v_hi)
    if not (np.all(np.isfinite(c_lo)) and np.all(np.isfinite(c_hi))):
        return 0.0

    def box_bounds(blo: np.ndarray, bhi: np.ndarray, /) -> tuple[float, float]:
        mid = 0.5 * (blo + bhi)
        corners = np.stack((mid[0, 0], mid[0, -1], mid[-1, 0], mid[-1, -1]), axis=0)
        ub = float(np.min(np.linalg.norm(corners, axis=-1)))
        mean_v = np.mean(mid, axis=(0, 1))
        lb = 0.0
        n_hi = float(_iv_vector_norm_upper(mean_v, mean_v))
        if n_hi > 0.0:
            direction = (mean_v / n_hi) * (1.0 - 4.0 * _FLOAT64_EPS)
            if float(_iv_vector_norm_upper(direction, direction)) > 1.0:
                direction = direction * (1.0 - 8.0 * _FLOAT64_EPS)
            prod_lo = np.nextafter(
                np.where(direction >= 0.0, direction * blo, direction * bhi), -np.inf
            )
            dot_lo, _ = _iv_sum(prod_lo, prod_lo, -1)
            lb = max(lb, float(np.min(dot_lo)))
        for comp in range(3):
            lb = max(lb, float(np.min(blo[..., comp])), float(-np.max(bhi[..., comp])))
        return lb, ub

    lb0, best_ub = box_bounds(c_lo, c_hi)
    heap: list[tuple[float, int, np.ndarray, np.ndarray]] = [(lb0, 0, c_lo, c_hi)]
    counter = 1
    for _ in range(max_splits):
        lb, _, blo, bhi = heap[0]
        if best_ub > 0.0 and lb >= 0.98 * best_ub:
            break
        heapq.heappop(heap)
        (l_lo, l_hi), (r_lo, r_hi) = _iv_split_half_axis0(blo, bhi)
        for slo, shi in ((l_lo, l_hi), (r_lo, r_hi)):
            (a_lo, a_hi), (b_lo, b_hi) = _iv_split_half_axis0(
                np.swapaxes(slo, 0, 1), np.swapaxes(shi, 0, 1)
            )
            for qlo, qhi in (
                (np.swapaxes(a_lo, 0, 1), np.swapaxes(a_hi, 0, 1)),
                (np.swapaxes(b_lo, 0, 1), np.swapaxes(b_hi, 0, 1)),
            ):
                qlb, qub = box_bounds(qlo, qhi)
                best_ub = min(best_ub, qub)
                heapq.heappush(heap, (qlb, counter, qlo, qhi))
                counter += 1
    return max(0.0, float(heap[0][0]))


def _iv_vector_norm_lower_1d(cl: np.ndarray, ch: np.ndarray, /) -> float:
    """Certified lower bound on ``inf_{t in [0,1]} ||C(t)||_2`` from Bernstein hull."""
    if not (np.all(np.isfinite(cl)) and np.all(np.isfinite(ch))):
        return 0.0
    mid = 0.5 * (cl + ch)
    mean_v = np.mean(mid, axis=0)
    lb = 0.0
    n_hi = float(_iv_vector_norm_upper(mean_v, mean_v))
    if math.isfinite(n_hi) and n_hi > 0.0:
        direction = (mean_v / n_hi) * (1.0 - 4.0 * _FLOAT64_EPS)
        if float(_iv_vector_norm_upper(direction, direction)) > 1.0:
            direction = direction * (1.0 - 8.0 * _FLOAT64_EPS)
        if float(_iv_vector_norm_upper(direction, direction)) <= 1.0:
            prod_lo = np.nextafter(
                np.where(direction >= 0.0, direction * cl, direction * ch), -np.inf
            )
            dot_lo, _ = _iv_sum(prod_lo, prod_lo, -1)
            dot_min = float(np.min(dot_lo))
            if math.isfinite(dot_min):
                lb = max(lb, dot_min)
    for comp in range(3):
        c_lo = float(np.min(cl[:, comp]))
        c_hi = float(-np.max(ch[:, comp]))
        if math.isfinite(c_lo):
            lb = max(lb, c_lo)
        if math.isfinite(c_hi):
            lb = max(lb, c_hi)
    return max(0.0, lb)


def _interval_atan2_upper(l_c: float, u_c: float, l_d: float, /) -> float:
    """Rigorous upper bound on ``sup atan2(c, d)`` over ``c in [l_c, u_c], d >= l_d``.

    Since ``d/dd atan2(c, d) = -c/(c^2+d^2) <= 0``, the supremum is attained at ``d = l_d``.
    Since ``d/dc atan2(c, l_d) = l_d/(c^2+l_d^2)`` has the sign of ``l_d``:
    - for ``l_d > 0`` it is increasing in ``c`` -> attained at ``u_c``;
    - for ``l_d < 0`` it is decreasing in ``c`` -> attained at ``l_c`` (or ``pi`` if ``l_c == 0``);
    - for ``l_d == 0`` it is ``pi`` if ``l_c == 0`` else ``pi/2``.
    """
    if not (math.isfinite(l_c) and math.isfinite(u_c) and math.isfinite(l_d)):
        return math.pi
    if l_d > 0.0:
        if u_c <= 0.0:
            return 0.0
        return min(math.pi, math.nextafter(math.atan2(u_c, l_d), math.inf))
    if l_d == 0.0:
        if l_c <= 0.0:
            return math.pi
        return min(math.pi, math.nextafter(0.5 * math.pi, math.inf))
    if l_c <= 0.0:
        return math.pi
    return min(math.pi, math.nextafter(math.atan2(l_c, l_d), math.inf))


def _certify_g1_angle_bound_1d(
    c_lo: np.ndarray,
    c_hi: np.ndarray,
    d_lo: np.ndarray,
    d_hi: np.ndarray,
    /,
    *,
    max_splits: int = 64,
) -> float:
    """Continuous upper bound on ``sup_{t in [0,1]} atan2(||C(t)||_2, D(t))``."""
    if not (
        np.all(np.isfinite(c_lo))
        and np.all(np.isfinite(c_hi))
        and np.all(np.isfinite(d_lo))
        and np.all(np.isfinite(d_hi))
    ):
        return math.pi

    def segment_bounds(
        cl: np.ndarray, ch: np.ndarray, dl: np.ndarray, dh: np.ndarray, /
    ) -> tuple[float, float]:
        u_c = float(np.max(_iv_vector_norm_upper(cl, ch)))
        l_c = _iv_vector_norm_lower_1d(cl, ch)
        l_d = float(np.min(dl))
        ub = _interval_atan2_upper(l_c, u_c, l_d)
        cm = 0.5 * (cl + ch)
        dm = 0.5 * (dl + dh)
        lb0 = math.atan2(float(np.linalg.norm(cm[0])), float(dm[0]))
        lb1 = math.atan2(float(np.linalg.norm(cm[-1])), float(dm[-1]))
        lb = max(lb0, lb1) if (math.isfinite(lb0) and math.isfinite(lb1)) else 0.0
        return ub, lb

    ub0, best_lb = segment_bounds(c_lo, c_hi, d_lo, d_hi)
    heap: list[tuple[float, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = [
        (-ub0, 0, c_lo, c_hi, d_lo, d_hi)
    ]
    counter = 1
    for _ in range(max_splits):
        neg_ub, _, cl, ch, dl, dh = heap[0]
        ub = -neg_ub
        if ub <= max(1.0e-13, 1.02 * best_lb):
            break
        heapq.heappop(heap)
        (cl1, ch1), (cl2, ch2) = _iv_split_half_axis0(cl, ch)
        (dl1, dh1), (dl2, dh2) = _iv_split_half_axis0(dl, dh)
        for scl, sch, sdl, sdh in ((cl1, ch1, dl1, dh1), (cl2, ch2, dl2, dh2)):
            sub_ub, sub_lb = segment_bounds(scl, sch, sdl, sdh)
            best_lb = max(best_lb, sub_lb)
            heapq.heappush(heap, (-sub_ub, counter, scl, sch, sdl, sdh))
            counter += 1
    return max(0.0, -heap[0][0])


def _exact_diff_curve(
    high: np.ndarray, low: np.ndarray, scale: int, /
) -> tuple[tuple[ExactScalar, ...], ...]:
    factor = Fraction(scale)
    return tuple(
        tuple(
            factor
            * (
                Fraction.from_float(float(high[idx, comp]))
                - Fraction.from_float(float(low[idx, comp]))
            )
            for idx in range(high.shape[0])
        )
        for comp in range(3)
    )


def _exact_cross_from_components(
    left: tuple[tuple[ExactScalar, ...], ...],
    right: tuple[tuple[ExactScalar, ...], ...],
    /,
) -> tuple[tuple[ExactScalar, ...], ...]:
    return tuple(
        _bernstein_linear_combination(
            (
                (Fraction(1), _bernstein_product(left[c1], right[c2])),
                (Fraction(-1), _bernstein_product(left[c2], right[c1])),
            )
        )
        for c1, c2 in ((1, 2), (2, 0), (0, 1))
    )


def _certify_spoke_normal_pair(
    left_patch: np.ndarray,
    right_patch: np.ndarray,
    /,
    *,
    exact_rational: bool,
) -> float:
    """Bound ``sup_{t in [0,1]} angle(N_L(t), N_R(t))`` along internal spoke ``k``."""
    if exact_rational:
        nl_exact = _exact_cross_from_components(
            _exact_diff_curve(left_patch[1, :, :], left_patch[0, :, :], 5),
            _exact_diff_curve(left_patch[0, 1:, :], left_patch[0, :-1, :], 5),
        )
        nr_exact = _exact_cross_from_components(
            _exact_diff_curve(right_patch[1:, 0, :], right_patch[:-1, 0, :], 5),
            _exact_diff_curve(right_patch[:, 1, :], right_patch[:, 0, :], 5),
        )
        cross_exact = _exact_cross_from_components(nl_exact, nr_exact)
        dot_exact = _bernstein_linear_combination(
            tuple(
                (Fraction(1), _bernstein_product(nl_exact[c], nr_exact[c]))
                for c in range(3)
            )
        )
        c_lo, c_hi = _interval_curve_stack(cross_exact)
        d_lo_2d, d_hi_2d = _interval_curve_stack((dot_exact,))
        return _certify_g1_angle_bound_1d(c_lo, c_hi, d_lo_2d[:, 0], d_hi_2d[:, 0])
    lu_lo, lu_hi = _iv_mul(
        5.0,
        5.0,
        *_iv_sub(
            left_patch[1, :, :],
            left_patch[1, :, :],
            left_patch[0, :, :],
            left_patch[0, :, :],
        ),
    )
    lv_lo, lv_hi = _iv_mul(
        5.0,
        5.0,
        *_iv_sub(
            left_patch[0, 1:, :],
            left_patch[0, 1:, :],
            left_patch[0, :-1, :],
            left_patch[0, :-1, :],
        ),
    )
    ru_lo, ru_hi = _iv_mul(
        5.0,
        5.0,
        *_iv_sub(
            right_patch[1:, 0, :],
            right_patch[1:, 0, :],
            right_patch[:-1, 0, :],
            right_patch[:-1, 0, :],
        ),
    )
    rv_lo, rv_hi = _iv_mul(
        5.0,
        5.0,
        *_iv_sub(
            right_patch[:, 1, :],
            right_patch[:, 1, :],
            right_patch[:, 0, :],
            right_patch[:, 0, :],
        ),
    )
    nl_lo, nl_hi = _iv_bernstein_cross_1d(lu_lo, lu_hi, lv_lo, lv_hi)
    nr_lo, nr_hi = _iv_bernstein_cross_1d(ru_lo, ru_hi, rv_lo, rv_hi)
    return _certify_seam_normal_interval_pair(nl_lo, nl_hi, nr_lo, nr_hi)


def _certify_seam_normal_interval_pair(
    nl_lo: np.ndarray,
    nl_hi: np.ndarray,
    nr_lo: np.ndarray,
    nr_hi: np.ndarray,
    /,
) -> float:
    c_lo, c_hi = _iv_bernstein_cross_1d(nl_lo, nl_hi, nr_lo, nr_hi)
    d_lo, d_hi = _iv_bernstein_dot_1d(nl_lo, nl_hi, nr_lo, nr_hi)
    return _certify_g1_angle_bound_1d(c_lo, c_hi, d_lo, d_hi)


def _certify_outer_side_bounds(
    left_patch: np.ndarray,
    right_patch: np.ndarray,
    boundary_curve: np.ndarray,
    cross_derivative: np.ndarray,
    /,
) -> tuple[float, float, float, float]:
    """Return ``(pos_minus, pos_plus, ang_minus, ang_plus)`` for one outer side."""
    deg_b = boundary_curve.shape[0] - 1
    (b_first_lo, b_first_hi), (b_second_lo, b_second_hi) = _iv_split_half_axis0(
        boundary_curve, boundary_curve
    )
    b_minus_lo, b_minus_hi = _iv_elevate_1d(
        b_first_lo[::-1], b_first_hi[::-1], _BIQUINTIC_DEGREE
    )
    b_plus_lo, b_plus_hi = _iv_elevate_1d(b_second_lo, b_second_hi, _BIQUINTIC_DEGREE)
    gm_lo, gm_hi = _iv_sub(
        left_patch[:, 5, :], left_patch[:, 5, :], b_minus_lo, b_minus_hi
    )
    gp_lo, gp_hi = _iv_sub(
        right_patch[5, :, :], right_patch[5, :, :], b_plus_lo, b_plus_hi
    )
    pos_minus = float(np.max(_iv_vector_norm_upper(gm_lo, gm_hi)))
    pos_plus = float(np.max(_iv_vector_norm_upper(gp_lo, gp_hi)))

    (t_first_lo, t_first_hi), (t_second_lo, t_second_hi) = _iv_split_half_axis0(
        cross_derivative, cross_derivative
    )
    t_minus_lo, t_minus_hi = t_first_lo[::-1], t_first_hi[::-1]
    t_plus_lo, t_plus_hi = t_second_lo, t_second_hi

    b_rev_lo, b_rev_hi = b_first_lo[::-1], b_first_hi[::-1]
    bm_d_lo, bm_d_hi = _iv_mul(
        float(deg_b),
        float(deg_b),
        *_iv_sub(b_rev_lo[1:], b_rev_hi[1:], b_rev_lo[:-1], b_rev_hi[:-1]),
    )
    su_m_lo, su_m_hi = _iv_mul(
        5.0,
        5.0,
        *_iv_sub(
            left_patch[1:, 5, :],
            left_patch[1:, 5, :],
            left_patch[:-1, 5, :],
            left_patch[:-1, 5, :],
        ),
    )
    sv_m_lo, sv_m_hi = _iv_mul(
        5.0,
        5.0,
        *_iv_sub(
            left_patch[:, 5, :],
            left_patch[:, 5, :],
            left_patch[:, 4, :],
            left_patch[:, 4, :],
        ),
    )
    ns_m_lo, ns_m_hi = _iv_bernstein_cross_1d(su_m_lo, su_m_hi, sv_m_lo, sv_m_hi)
    nt_m_lo, nt_m_hi = _iv_bernstein_cross_1d(bm_d_lo, bm_d_hi, t_minus_lo, t_minus_hi)
    ang_minus = _certify_seam_normal_interval_pair(ns_m_lo, ns_m_hi, nt_m_lo, nt_m_hi)

    bp_d_lo, bp_d_hi = _iv_mul(
        float(deg_b),
        float(deg_b),
        *_iv_sub(b_second_lo[1:], b_second_hi[1:], b_second_lo[:-1], b_second_hi[:-1]),
    )
    su_p_lo, su_p_hi = _iv_mul(
        5.0,
        5.0,
        *_iv_sub(
            right_patch[5, :, :],
            right_patch[5, :, :],
            right_patch[4, :, :],
            right_patch[4, :, :],
        ),
    )
    sv_p_lo, sv_p_hi = _iv_mul(
        5.0,
        5.0,
        *_iv_sub(
            right_patch[5, 1:, :],
            right_patch[5, 1:, :],
            right_patch[5, :-1, :],
            right_patch[5, :-1, :],
        ),
    )
    ns_p_lo, ns_p_hi = _iv_bernstein_cross_1d(su_p_lo, su_p_hi, sv_p_lo, sv_p_hi)
    nt_p_lo, nt_p_hi = _iv_bernstein_cross_1d(t_plus_lo, t_plus_hi, bp_d_lo, bp_d_hi)
    ang_plus = _certify_seam_normal_interval_pair(ns_p_lo, ns_p_hi, nt_p_lo, nt_p_hi)
    return pos_minus, pos_plus, ang_minus, ang_plus


type _ScalarIv = tuple[float, float]
type _DualIv = tuple[float, float, float, float]
type _Vec3Iv = tuple[_ScalarIv, _ScalarIv, _ScalarIv]
type _Vec3Dual = tuple[_DualIv, _DualIv, _DualIv]
type _Mat2Iv = tuple[_ScalarIv, _ScalarIv, _ScalarIv, _ScalarIv]
type _Mat2Dual = tuple[_DualIv, _DualIv, _DualIv, _DualIv]
type _CurveIv = tuple[np.ndarray, np.ndarray]


def _siv_add(a: _ScalarIv, b: _ScalarIv, /) -> _ScalarIv:
    return math.nextafter(a[0] + b[0], -math.inf), math.nextafter(a[1] + b[1], math.inf)


def _siv_sub(a: _ScalarIv, b: _ScalarIv, /) -> _ScalarIv:
    return math.nextafter(a[0] - b[1], -math.inf), math.nextafter(a[1] - b[0], math.inf)


def _siv_mul(a: _ScalarIv, b: _ScalarIv, /) -> _ScalarIv:
    p1 = a[0] * b[0]
    p2 = a[0] * b[1]
    p3 = a[1] * b[0]
    p4 = a[1] * b[1]
    return (
        math.nextafter(min(p1, p2, p3, p4), -math.inf),
        math.nextafter(max(p1, p2, p3, p4), math.inf),
    )


def _siv_div(a: _ScalarIv, b: _ScalarIv, /) -> _ScalarIv | None:
    if not (
        math.isfinite(a[0])
        and math.isfinite(a[1])
        and math.isfinite(b[0])
        and math.isfinite(b[1])
    ):
        return None
    if b[0] <= 0.0 <= b[1]:
        return None
    q1 = a[0] / b[0]
    q2 = a[0] / b[1]
    q3 = a[1] / b[0]
    q4 = a[1] / b[1]
    return (
        math.nextafter(min(q1, q2, q3, q4), -math.inf),
        math.nextafter(max(q1, q2, q3, q4), math.inf),
    )


def _siv_sqrt(a: _ScalarIv, /) -> _ScalarIv | None:
    if not (math.isfinite(a[0]) and math.isfinite(a[1])) or a[0] <= 0.0:
        return None
    return (
        max(0.0, math.nextafter(math.sqrt(a[0]), -math.inf)),
        math.nextafter(math.sqrt(a[1]), math.inf),
    )


def _div_add(a: _DualIv, b: _DualIv, /) -> _DualIv:
    vl, vh = _siv_add((a[0], a[1]), (b[0], b[1]))
    dl, dh = _siv_add((a[2], a[3]), (b[2], b[3]))
    return vl, vh, dl, dh


def _div_sub(a: _DualIv, b: _DualIv, /) -> _DualIv:
    vl, vh = _siv_sub((a[0], a[1]), (b[0], b[1]))
    dl, dh = _siv_sub((a[2], a[3]), (b[2], b[3]))
    return vl, vh, dl, dh


def _div_mul(a: _DualIv, b: _DualIv, /) -> _DualIv:
    av = (a[0], a[1])
    ad = (a[2], a[3])
    bv = (b[0], b[1])
    bd = (b[2], b[3])
    vl, vh = _siv_mul(av, bv)
    dl, dh = _siv_add(_siv_mul(ad, bv), _siv_mul(av, bd))
    return vl, vh, dl, dh


def _div_div(a: _DualIv, b: _DualIv, /) -> _DualIv | None:
    av = (a[0], a[1])
    ad = (a[2], a[3])
    bv = (b[0], b[1])
    bd = (b[2], b[3])
    q = _siv_div(av, bv)
    if q is None:
        return None
    num = _siv_sub(_siv_mul(ad, bv), _siv_mul(av, bd))
    b2 = _siv_mul(bv, bv)
    dq = _siv_div(num, b2)
    if dq is None:
        return None
    return q[0], q[1], dq[0], dq[1]


def _div_sqrt(a: _DualIv, /) -> _DualIv | None:
    s = _siv_sqrt((a[0], a[1]))
    if s is None:
        return None
    denom = _siv_mul((2.0, 2.0), s)
    ds = _siv_div((a[2], a[3]), denom)
    if ds is None:
        return None
    return s[0], s[1], ds[0], ds[1]


def _vec3_dot_siv(a: _Vec3Iv, b: _Vec3Iv, /) -> _ScalarIv:
    return _siv_add(
        _siv_add(_siv_mul(a[0], b[0]), _siv_mul(a[1], b[1])), _siv_mul(a[2], b[2])
    )


def _vec3_cross_siv(a: _Vec3Iv, b: _Vec3Iv, /) -> _Vec3Iv:
    return (
        _siv_sub(_siv_mul(a[1], b[2]), _siv_mul(a[2], b[1])),
        _siv_sub(_siv_mul(a[2], b[0]), _siv_mul(a[0], b[2])),
        _siv_sub(_siv_mul(a[0], b[1]), _siv_mul(a[1], b[0])),
    )


def _vec3_unit_siv(a: _Vec3Iv, /) -> _Vec3Iv | None:
    n = _siv_sqrt(_vec3_dot_siv(a, a))
    if n is None:
        return None
    c0 = _siv_div(a[0], n)
    c1 = _siv_div(a[1], n)
    c2 = _siv_div(a[2], n)
    if c0 is None or c1 is None or c2 is None:
        return None
    return c0, c1, c2


def _vec3_dot_div(a: _Vec3Dual, b: _Vec3Dual, /) -> _DualIv:
    return _div_add(
        _div_add(_div_mul(a[0], b[0]), _div_mul(a[1], b[1])), _div_mul(a[2], b[2])
    )


def _vec3_cross_div(a: _Vec3Dual, b: _Vec3Dual, /) -> _Vec3Dual:
    return (
        _div_sub(_div_mul(a[1], b[2]), _div_mul(a[2], b[1])),
        _div_sub(_div_mul(a[2], b[0]), _div_mul(a[0], b[2])),
        _div_sub(_div_mul(a[0], b[1]), _div_mul(a[1], b[0])),
    )


def _vec3_unit_div(a: _Vec3Dual, /) -> _Vec3Dual | None:
    n = _div_sqrt(_vec3_dot_div(a, a))
    if n is None:
        return None
    c0 = _div_div(a[0], n)
    c1 = _div_div(a[1], n)
    c2 = _div_div(a[2], n)
    if c0 is None or c1 is None or c2 is None:
        return None
    return c0, c1, c2


def _shape_operator_siv(
    du: _Vec3Iv,
    dv: _Vec3Iv,
    duu: _Vec3Iv,
    duv: _Vec3Iv,
    dvv: _Vec3Iv,
    t1: _Vec3Iv,
    t2: _Vec3Iv,
    normal: _Vec3Iv,
    /,
) -> _Mat2Iv | None:
    """Outward-rounded interval enclosure of 2x2 shape operator ``J^{-T} II J^{-1}``."""
    j00 = _vec3_dot_siv(t1, du)
    j01 = _vec3_dot_siv(t1, dv)
    j10 = _vec3_dot_siv(t2, du)
    j11 = _vec3_dot_siv(t2, dv)
    det = _siv_sub(_siv_mul(j00, j11), _siv_mul(j01, j10))
    if det[0] <= 0.0 <= det[1] or not (math.isfinite(det[0]) and math.isfinite(det[1])):
        return None
    if max(abs(det[0]), abs(det[1])) <= 1.0e-30:
        return None
    # Also require surface normal ||du x dv|| strictly positive (catch degenerate sector)
    n_self_sq = _vec3_dot_siv(_vec3_cross_siv(du, dv), _vec3_cross_siv(du, dv))
    if not math.isfinite(n_self_sq[0]) or n_self_sq[0] <= 1.0e-60:
        return None
    l_sf = _vec3_dot_siv(normal, duu)
    m_sf = _vec3_dot_siv(normal, duv)
    k_sf = _vec3_dot_siv(normal, dvv)
    # Adj(J) = [[j11, -j01], [-j10, j00]], so J^{-1} = Adj(J) / det.
    # Let A = Adj(J)^T II Adj(J), then W = A / det^2.
    neg_j01 = (-j01[1], -j01[0])
    neg_j10 = (-j10[1], -j10[0])
    # First column of Adj(J): (j11, -j10); second column: (-j01, j00)
    b00 = _siv_add(_siv_mul(l_sf, j11), _siv_mul(m_sf, neg_j10))
    b10 = _siv_add(_siv_mul(m_sf, j11), _siv_mul(k_sf, neg_j10))
    b01 = _siv_add(_siv_mul(l_sf, neg_j01), _siv_mul(m_sf, j00))
    b11 = _siv_add(_siv_mul(m_sf, neg_j01), _siv_mul(k_sf, j00))
    a00 = _siv_add(_siv_mul(j11, b00), _siv_mul(neg_j10, b10))
    a01 = _siv_add(_siv_mul(j11, b01), _siv_mul(neg_j10, b11))
    a10 = _siv_add(_siv_mul(neg_j01, b00), _siv_mul(j00, b10))
    a11 = _siv_add(_siv_mul(neg_j01, b01), _siv_mul(j00, b11))
    det2 = _siv_mul(det, det)
    w00 = _siv_div(a00, det2)
    w01 = _siv_div(a01, det2)
    w10 = _siv_div(a10, det2)
    w11 = _siv_div(a11, det2)
    if w00 is None or w01 is None or w10 is None or w11 is None:
        return None
    return w00, w01, w10, w11


def _shape_operator_div(
    du: _Vec3Dual,
    dv: _Vec3Dual,
    duu: _Vec3Dual,
    duv: _Vec3Dual,
    dvv: _Vec3Dual,
    t1: _Vec3Dual,
    t2: _Vec3Dual,
    normal: _Vec3Dual,
    /,
) -> _Mat2Dual | None:
    """Dual-interval enclosure of shape operator ``(W, dW/ds)`` over ``s in [0, 1]``."""
    j00 = _vec3_dot_div(t1, du)
    j01 = _vec3_dot_div(t1, dv)
    j10 = _vec3_dot_div(t2, du)
    j11 = _vec3_dot_div(t2, dv)
    det = _div_sub(_div_mul(j00, j11), _div_mul(j01, j10))
    if det[0] <= 0.0 <= det[1] or not (math.isfinite(det[0]) and math.isfinite(det[1])):
        return None
    n_self = _vec3_cross_div(du, dv)
    n_self_sq = _vec3_dot_div(n_self, n_self)
    if not math.isfinite(n_self_sq[0]) or n_self_sq[0] <= 1.0e-60:
        return None
    l_sf = _vec3_dot_div(normal, duu)
    m_sf = _vec3_dot_div(normal, duv)
    k_sf = _vec3_dot_div(normal, dvv)
    neg_j01 = (-j01[1], -j01[0], -j01[3], -j01[2])
    neg_j10 = (-j10[1], -j10[0], -j10[3], -j10[2])
    b00 = _div_add(_div_mul(l_sf, j11), _div_mul(m_sf, neg_j10))
    b10 = _div_add(_div_mul(m_sf, j11), _div_mul(k_sf, neg_j10))
    b01 = _div_add(_div_mul(l_sf, neg_j01), _div_mul(m_sf, j00))
    b11 = _div_add(_div_mul(m_sf, neg_j01), _div_mul(k_sf, j00))
    a00 = _div_add(_div_mul(j11, b00), _div_mul(neg_j10, b10))
    a01 = _div_add(_div_mul(j11, b01), _div_mul(neg_j10, b11))
    a10 = _div_add(_div_mul(neg_j01, b00), _div_mul(j00, b10))
    a11 = _div_add(_div_mul(neg_j01, b01), _div_mul(j00, b11))
    det2 = _div_mul(det, det)
    w00 = _div_div(a00, det2)
    w01 = _div_div(a01, det2)
    w10 = _div_div(a10, det2)
    w11 = _div_div(a11, det2)
    if w00 is None or w01 is None or w10 is None or w11 is None:
        return None
    return w00, w01, w10, w11


def _mat2_frob_bounds(mat: _Mat2Iv, /) -> tuple[float, float]:
    """Outward-rounded lower and upper bounds on Frobenius norm of a 2x2 interval matrix."""
    sum_lo = 0.0
    sum_hi = 0.0
    for lo, hi in mat:
        if not (math.isfinite(lo) and math.isfinite(hi)):
            return 0.0, float("inf")
        min_abs = 0.0 if lo <= 0.0 <= hi else min(abs(lo), abs(hi))
        max_abs = max(abs(lo), abs(hi))
        sum_lo = math.nextafter(
            sum_lo + math.nextafter(min_abs * min_abs, -math.inf), -math.inf
        )
        sum_hi = math.nextafter(
            sum_hi + math.nextafter(max_abs * max_abs, math.inf), math.inf
        )
    lb = 0.0 if sum_lo <= 0.0 else max(0.0, math.nextafter(math.sqrt(sum_lo), -math.inf))
    ub = math.nextafter(math.sqrt(max(0.0, sum_hi)), math.inf)
    return lb, ub


def _iv_eval_mid_1d(lo: np.ndarray, hi: np.ndarray, /) -> _Vec3Iv:
    """Outward-rounded de Casteljau evaluation of 1D Bernstein interval curve at s = 0.5."""
    cur_lo = lo
    cur_hi = hi
    for _ in range(lo.shape[0] - 1):
        cur_lo = np.nextafter(0.5 * (cur_lo[:-1] + cur_lo[1:]), -np.inf)
        cur_hi = np.nextafter(0.5 * (cur_hi[:-1] + cur_hi[1:]), np.inf)
    return (
        (float(cur_lo[0, 0]), float(cur_hi[0, 0])),
        (float(cur_lo[0, 1]), float(cur_hi[0, 1])),
        (float(cur_lo[0, 2]), float(cur_hi[0, 2])),
    )


def _iv_curve_to_dual_box(lo: np.ndarray, hi: np.ndarray, /) -> _Vec3Dual:
    """Bernstein convex-hull value and first-derivative interval enclosure on s in [0, 1]."""
    deg = lo.shape[0] - 1
    v_lo = np.min(lo, axis=0)
    v_hi = np.max(hi, axis=0)
    if deg == 0:
        d_lo = np.zeros((3,), dtype=np.float64)
        d_hi = np.zeros((3,), dtype=np.float64)
    else:
        diff_lo, diff_hi = _iv_sub(lo[1:], hi[1:], lo[:-1], hi[:-1])
        scaled_lo, scaled_hi = _iv_mul(float(deg), float(deg), diff_lo, diff_hi)
        d_lo = np.min(scaled_lo, axis=0)
        d_hi = np.max(scaled_hi, axis=0)
    return (
        (float(v_lo[0]), float(v_hi[0]), float(d_lo[0]), float(d_hi[0])),
        (float(v_lo[1]), float(v_hi[1]), float(d_lo[1]), float(d_hi[1])),
        (float(v_lo[2]), float(v_hi[2]), float(d_lo[2]), float(d_hi[2])),
    )


def _iv_bernstein_deriv_1d(lo: np.ndarray, hi: np.ndarray, /) -> _CurveIv:
    deg = lo.shape[0] - 1
    if deg == 0:
        z = np.zeros((1, *lo.shape[1:]), dtype=np.float64)
        return z, z
    dl, dh = _iv_sub(lo[1:], hi[1:], lo[:-1], hi[:-1])
    return _iv_mul(float(deg), float(deg), dl, dh)


def _biquintic_edge_jet_curves(
    patch: np.ndarray, edge: Literal["u0", "v0", "v1", "u1"], /
) -> tuple[_CurveIv, _CurveIv, _CurveIv, _CurveIv, _CurveIv]:
    """Exact outward-rounded 1D Bernstein interval jet ``(Su, Sv, Suu, Suv, Svv)`` on a patch edge."""

    def diff1(high: np.ndarray, low: np.ndarray, scale: float) -> _CurveIv:
        dl, dh = _iv_sub(high, high, low, low)
        return _iv_mul(scale, scale, dl, dh)

    def diff2(a: np.ndarray, b: np.ndarray, c: np.ndarray, scale: float) -> _CurveIv:
        t1_lo, t1_hi = _iv_sub(a, a, b, b)
        t2_lo, t2_hi = _iv_sub(b, b, c, c)
        d_lo, d_hi = _iv_sub(t1_lo, t1_hi, t2_lo, t2_hi)
        return _iv_mul(scale, scale, d_lo, d_hi)

    def diff_uv(
        p11: np.ndarray, p10: np.ndarray, p01: np.ndarray, p00: np.ndarray
    ) -> _CurveIv:
        a_lo, a_hi = _iv_sub(p11, p11, p10, p10)
        b_lo, b_hi = _iv_sub(p01, p01, p00, p00)
        d_lo, d_hi = _iv_sub(a_lo, a_hi, b_lo, b_hi)
        return _iv_mul(25.0, 25.0, d_lo, d_hi)

    match edge:
        case "u0":
            return (
                diff1(patch[1, :], patch[0, :], 5.0),
                diff1(patch[0, 1:], patch[0, :-1], 5.0),
                diff2(patch[2, :], patch[1, :], patch[0, :], 20.0),
                diff_uv(patch[1, 1:], patch[1, :-1], patch[0, 1:], patch[0, :-1]),
                diff2(patch[0, 2:], patch[0, 1:-1], patch[0, :-2], 20.0),
            )
        case "v0":
            return (
                diff1(patch[1:, 0], patch[:-1, 0], 5.0),
                diff1(patch[:, 1], patch[:, 0], 5.0),
                diff2(patch[2:, 0], patch[1:-1, 0], patch[:-2, 0], 20.0),
                diff_uv(patch[1:, 1], patch[1:, 0], patch[:-1, 1], patch[:-1, 0]),
                diff2(patch[:, 2], patch[:, 1], patch[:, 0], 20.0),
            )
        case "v1":
            return (
                diff1(patch[1:, 5], patch[:-1, 5], 5.0),
                diff1(patch[:, 5], patch[:, 4], 5.0),
                diff2(patch[2:, 5], patch[1:-1, 5], patch[:-2, 5], 20.0),
                diff_uv(patch[1:, 5], patch[1:, 4], patch[:-1, 5], patch[:-1, 4]),
                diff2(patch[:, 5], patch[:, 4], patch[:, 3], 20.0),
            )
        case "u1":
            return (
                diff1(patch[5, :], patch[4, :], 5.0),
                diff1(patch[5, 1:], patch[5, :-1], 5.0),
                diff2(patch[5, :], patch[4, :], patch[3, :], 20.0),
                diff_uv(patch[5, 1:], patch[5, :-1], patch[4, 1:], patch[4, :-1]),
                diff2(patch[5, 2:], patch[5, 1:-1], patch[5, :-2], 20.0),
            )
        case unreachable:
            assert_never(unreachable)


def _certify_seam_g2_mismatch_1d(
    left_jet: tuple[_CurveIv, _CurveIv, _CurveIv, _CurveIv, _CurveIv],
    right_jet: tuple[_CurveIv, _CurveIv, _CurveIv, _CurveIv, _CurveIv],
    *,
    tangent_axis: Literal["u", "v"],
    max_splits: int = 64,
) -> float:
    """Continuous whole-domain upper bound on ``sup_{t in [0,1]} ||W_L(t) - W_R(t)||_F``.

    Uses outward-rounded dual-interval Mean Value Form over adaptive Bernstein
    bisections. Any degenerate normal/Jacobian or non-finite entry yields ``inf``.
    """
    for lo, hi in (*left_jet, *right_jet):
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            return float("inf")

    def segment_bounds(
        lj: tuple[_CurveIv, _CurveIv, _CurveIv, _CurveIv, _CurveIv],
        rj: tuple[_CurveIv, _CurveIv, _CurveIv, _CurveIv, _CurveIv],
    ) -> tuple[float, float]:
        # Midpoint s = 0.5 exact interval evaluation (gives tight cancellation & lower bound)
        lm = tuple(_iv_eval_mid_1d(lo, hi) for lo, hi in lj)
        rm = tuple(_iv_eval_mid_1d(lo, hi) for lo, hi in rj)
        nl_m = _vec3_unit_siv(_vec3_cross_siv(lm[0], lm[1]))
        t1_m = _vec3_unit_siv(lm[0] if tangent_axis == "u" else lm[1])
        if nl_m is None or t1_m is None:
            return float("inf"), float("inf")
        t2_m = _vec3_cross_siv(nl_m, t1_m)
        wl_m = _shape_operator_siv(lm[0], lm[1], lm[2], lm[3], lm[4], t1_m, t2_m, nl_m)
        wr_m = _shape_operator_siv(rm[0], rm[1], rm[2], rm[3], rm[4], t1_m, t2_m, nl_m)
        if wl_m is None or wr_m is None:
            return float("inf"), float("inf")
        mid_diff: _Mat2Iv = (
            _siv_sub(wl_m[0], wr_m[0]),
            _siv_sub(wl_m[1], wr_m[1]),
            _siv_sub(wl_m[2], wr_m[2]),
            _siv_sub(wl_m[3], wr_m[3]),
        )
        lb, _ = _mat2_frob_bounds(mid_diff)

        # Dual-interval Mean Value Form on s in [0, 1] with midpoint 0.5 and radius 0.5
        ld = tuple(_iv_curve_to_dual_box(lo, hi) for lo, hi in lj)
        rd = tuple(_iv_curve_to_dual_box(lo, hi) for lo, hi in rj)
        nl_d = _vec3_unit_div(_vec3_cross_div(ld[0], ld[1]))
        t1_d = _vec3_unit_div(ld[0] if tangent_axis == "u" else ld[1])
        if nl_d is None or t1_d is None:
            return float("inf"), lb
        t2_d = _vec3_cross_div(nl_d, t1_d)
        wl_d = _shape_operator_div(ld[0], ld[1], ld[2], ld[3], ld[4], t1_d, t2_d, nl_d)
        wr_d = _shape_operator_div(rd[0], rd[1], rd[2], rd[3], rd[4], t1_d, t2_d, nl_d)
        if wl_d is None or wr_d is None:
            return float("inf"), lb
        combined: list[_ScalarIv] = []
        for idx in range(4):
            diff_d = _div_sub(wl_d[idx], wr_d[idx])
            rad = math.nextafter(0.5 * max(abs(diff_d[2]), abs(diff_d[3])), math.inf)
            mvf_lo = math.nextafter(mid_diff[idx][0] - rad, -math.inf)
            mvf_hi = math.nextafter(mid_diff[idx][1] + rad, math.inf)
            c_lo = max(diff_d[0], mvf_lo)
            c_hi = min(diff_d[1], mvf_hi)
            if c_lo > c_hi:
                c_lo, c_hi = min(diff_d[0], mvf_lo), max(diff_d[1], mvf_hi)
            combined.append((c_lo, c_hi))
        _, ub = _mat2_frob_bounds((combined[0], combined[1], combined[2], combined[3]))
        return ub, lb

    ub0, best_lb = segment_bounds(left_jet, right_jet)
    if not math.isfinite(best_lb):
        return float("inf")
    heap: list[
        tuple[
            float,
            int,
            tuple[_CurveIv, _CurveIv, _CurveIv, _CurveIv, _CurveIv],
            tuple[_CurveIv, _CurveIv, _CurveIv, _CurveIv, _CurveIv],
        ]
    ] = [(-ub0, 0, left_jet, right_jet)]
    counter = 1
    for _ in range(max_splits):
        neg_ub, _, lj, rj = heap[0]
        ub = -neg_ub
        if math.isfinite(ub) and ub <= max(1.0e-10, 1.02 * best_lb):
            break
        heapq.heappop(heap)
        l_splits = tuple(_iv_split_half_axis0(lo, hi) for lo, hi in lj)
        r_splits = tuple(_iv_split_half_axis0(lo, hi) for lo, hi in rj)
        for side in (0, 1):
            sub_l = (
                l_splits[0][side],
                l_splits[1][side],
                l_splits[2][side],
                l_splits[3][side],
                l_splits[4][side],
            )
            sub_r = (
                r_splits[0][side],
                r_splits[1][side],
                r_splits[2][side],
                r_splits[3][side],
                r_splits[4][side],
            )
            sub_ub, sub_lb = segment_bounds(sub_l, sub_r)
            if not math.isfinite(sub_lb):
                return float("inf")
            best_lb = max(best_lb, sub_lb)
            heapq.heappush(heap, (-sub_ub, counter, sub_l, sub_r))
            counter += 1
    worst = -heap[0][0]
    return float("inf") if not math.isfinite(worst) else max(0.0, worst)


def _central_g2_mismatch_certified(coefficients: np.ndarray, /) -> float:
    """Outward-rounded shape-operator mismatch across all sectors at central vertex (0,0)."""
    if not np.all(np.isfinite(coefficients)):
        return float("inf")
    side_count = coefficients.shape[0]

    def pt_jet_at_origin(
        patch: np.ndarray, /
    ) -> tuple[_Vec3Iv, _Vec3Iv, _Vec3Iv, _Vec3Iv, _Vec3Iv]:
        u0 = _biquintic_edge_jet_curves(patch, "u0")
        return (
            (
                (float(u0[0][0][0, 0]), float(u0[0][1][0, 0])),
                (float(u0[0][0][0, 1]), float(u0[0][1][0, 1])),
                (float(u0[0][0][0, 2]), float(u0[0][1][0, 2])),
            ),
            (
                (float(u0[1][0][0, 0]), float(u0[1][1][0, 0])),
                (float(u0[1][0][0, 1]), float(u0[1][1][0, 1])),
                (float(u0[1][0][0, 2]), float(u0[1][1][0, 2])),
            ),
            (
                (float(u0[2][0][0, 0]), float(u0[2][1][0, 0])),
                (float(u0[2][0][0, 1]), float(u0[2][1][0, 1])),
                (float(u0[2][0][0, 2]), float(u0[2][1][0, 2])),
            ),
            (
                (float(u0[3][0][0, 0]), float(u0[3][1][0, 0])),
                (float(u0[3][0][0, 1]), float(u0[3][1][0, 1])),
                (float(u0[3][0][0, 2]), float(u0[3][1][0, 2])),
            ),
            (
                (float(u0[4][0][0, 0]), float(u0[4][1][0, 0])),
                (float(u0[4][0][0, 1]), float(u0[4][1][0, 1])),
                (float(u0[4][0][0, 2]), float(u0[4][1][0, 2])),
            ),
        )

    j0 = pt_jet_at_origin(coefficients[0])
    normal_c = _vec3_unit_siv(_vec3_cross_siv(j0[0], j0[1]))
    t1_c = _vec3_unit_siv(j0[0])
    if normal_c is None or t1_c is None:
        return float("inf")
    t2_c = _vec3_cross_siv(normal_c, t1_c)

    center_forms: list[_Mat2Iv] = []
    for k in range(side_count):
        jk = j0 if k == 0 else pt_jet_at_origin(coefficients[k])
        form = _shape_operator_siv(
            jk[0], jk[1], jk[2], jk[3], jk[4], t1_c, t2_c, normal_c
        )
        if form is None:
            return float("inf")
        center_forms.append(form)

    central_mismatch = 0.0
    for k in range(side_count):
        for other in range(k + 1, side_count):
            diff_mat: _Mat2Iv = (
                _siv_sub(center_forms[k][0], center_forms[other][0]),
                _siv_sub(center_forms[k][1], center_forms[other][1]),
                _siv_sub(center_forms[k][2], center_forms[other][2]),
                _siv_sub(center_forms[k][3], center_forms[other][3]),
            )
            _, ub = _mat2_frob_bounds(diff_mat)
            if not math.isfinite(ub):
                return float("inf")
            central_mismatch = max(central_mismatch, ub)
    return central_mismatch


def _central_and_spoke_g2_mismatch(coefficients: np.ndarray, /) -> tuple[float, float]:
    """Continuous whole-domain G2 curvature mismatch at center and along all N spokes."""
    central_mismatch = _central_g2_mismatch_certified(coefficients)
    if not math.isfinite(central_mismatch):
        return float("inf"), float("inf")
    side_count = coefficients.shape[0]
    spoke_mismatch = 0.0
    for k in range(side_count):
        kp1 = (k + 1) % side_count
        l_jet = _biquintic_edge_jet_curves(coefficients[k], "u0")
        r_jet = _biquintic_edge_jet_curves(coefficients[kp1], "v0")
        ub = _certify_seam_g2_mismatch_1d(l_jet, r_jet, tangent_axis="v")
        if not math.isfinite(ub):
            return central_mismatch, float("inf")
        spoke_mismatch = max(spoke_mismatch, ub)
    return central_mismatch, spoke_mismatch


def _certify_outer_boundary_g2_mismatch(
    coefficients: np.ndarray,
    boundary_curves: np.ndarray,
    cross_derivatives: np.ndarray,
    second_cross_derivatives: np.ndarray,
    /,
) -> float:
    """Continuous whole-domain G2 curvature mismatch along all 2N outer half-edges."""
    if not (
        np.all(np.isfinite(coefficients))
        and np.all(np.isfinite(boundary_curves))
        and np.all(np.isfinite(cross_derivatives))
        and np.all(np.isfinite(second_cross_derivatives))
    ):
        return float("inf")
    side_count = coefficients.shape[0]
    outer_mismatch = 0.0
    for k in range(side_count):
        kp1 = (k + 1) % side_count
        (b_first_lo, b_first_hi), (b_second_lo, b_second_hi) = _iv_split_half_axis0(
            boundary_curves[k], boundary_curves[k]
        )
        (t_first_lo, t_first_hi), (t_second_lo, t_second_hi) = _iv_split_half_axis0(
            cross_derivatives[k], cross_derivatives[k]
        )
        (k_first_lo, k_first_hi), (k_second_lo, k_second_hi) = _iv_split_half_axis0(
            second_cross_derivatives[k], second_cross_derivatives[k]
        )
        # Left half on sector k at v = 1, u in [0, 1] (reversed first half)
        bm_lo, bm_hi = b_first_lo[::-1], b_first_hi[::-1]
        tm_lo, tm_hi = t_first_lo[::-1], t_first_hi[::-1]
        km_lo, km_hi = k_first_lo[::-1], k_first_hi[::-1]
        bm_d = _iv_bernstein_deriv_1d(bm_lo, bm_hi)
        bm_dd = _iv_bernstein_deriv_1d(*bm_d)
        tm_d = _iv_bernstein_deriv_1d(tm_lo, tm_hi)
        l_minus = _biquintic_edge_jet_curves(coefficients[k], "v1")
        r_minus = (bm_d, (tm_lo, tm_hi), bm_dd, tm_d, (km_lo, km_hi))
        ub_m = _certify_seam_g2_mismatch_1d(l_minus, r_minus, tangent_axis="u")
        if not math.isfinite(ub_m):
            return float("inf")
        outer_mismatch = max(outer_mismatch, ub_m)

        # Right half on sector kp1 at u = 1, v in [0, 1] (second half)
        bp_d = _iv_bernstein_deriv_1d(b_second_lo, b_second_hi)
        bp_dd = _iv_bernstein_deriv_1d(*bp_d)
        tp_d = _iv_bernstein_deriv_1d(t_second_lo, t_second_hi)
        l_plus = _biquintic_edge_jet_curves(coefficients[kp1], "u1")
        r_plus = (
            (t_second_lo, t_second_hi),
            bp_d,
            (k_second_lo, k_second_hi),
            tp_d,
            bp_dd,
        )
        ub_p = _certify_seam_g2_mismatch_1d(l_plus, r_plus, tangent_axis="v")
        if not math.isfinite(ub_p):
            return float("inf")
        outer_mismatch = max(outer_mismatch, ub_p)
    return outer_mismatch


def _certify_extraordinary_cap(
    coefficients: np.ndarray,
    boundary_curves: np.ndarray,
    cross_derivatives: np.ndarray,
    *,
    second_cross_derivatives: np.ndarray | None = None,
    continuity: ExtraordinaryCornerContinuity,
    exact_rational: bool,
    policy: CertifiedApproximationPolicy,
    target_revision: str,
) -> tuple[ExtraordinaryCornerSeamEvidence, CertifiedApproximationEvidence]:
    """Compute continuous whole-domain G0, G1, Jacobian, and G2 evidence."""
    side_count = coefficients.shape[0]
    spoke_pos_gaps: list[float] = []
    boundary_pos_gaps: list[float] = []
    spoke_angles: list[float] = []
    boundary_angles: list[float] = []
    jacobian_lbs: list[float] = []

    for k in range(side_count):
        kp1 = (k + 1) % side_count
        d_lo, d_hi = _iv_sub(
            coefficients[k, 0, :, :],
            coefficients[k, 0, :, :],
            coefficients[kp1, :, 0, :],
            coefficients[kp1, :, 0, :],
        )
        spoke_pos_gaps.append(float(np.max(_iv_vector_norm_upper(d_lo, d_hi))))
        spoke_angles.append(
            _certify_spoke_normal_pair(
                coefficients[k], coefficients[kp1], exact_rational=exact_rational
            )
        )
        pos_m, pos_p, ang_m, ang_p = _certify_outer_side_bounds(
            coefficients[k],
            coefficients[kp1],
            boundary_curves[k],
            cross_derivatives[k],
        )
        boundary_pos_gaps.extend((pos_m, pos_p))
        boundary_angles.extend((ang_m, ang_p))
        jacobian_lbs.append(
            _certify_jacobian_lower_bound_2d(
                coefficients[k], exact_rational=exact_rational
            )
        )

    central_g2, spoke_g2 = _central_and_spoke_g2_mismatch(coefficients)
    outer_g2: float | None = (
        _certify_outer_boundary_g2_mismatch(
            coefficients, boundary_curves, cross_derivatives, second_cross_derivatives
        )
        if second_cross_derivatives is not None
        else None
    )
    position_gap_bound = max((*spoke_pos_gaps, *boundary_pos_gaps))
    g1_angle_bound = max((*spoke_angles, *boundary_angles))
    minimum_jac_lb = min(jacobian_lbs)
    regularity_certified = minimum_jac_lb > 0.0

    seam_id = canonical_fingerprint(
        {
            "kind": "extraordinary-corner-seam-evidence",
            "target_revision": target_revision,
            "spoke_position_gap_bounds": tuple(spoke_pos_gaps),
            "boundary_position_gap_bounds": tuple(boundary_pos_gaps),
            "spoke_g1_angle_bounds": tuple(spoke_angles),
            "boundary_g1_angle_bounds": tuple(boundary_angles),
            "sector_jacobian_lower_bounds": tuple(jacobian_lbs),
            "central_g2_curvature_mismatch": central_g2,
            "spoke_g2_curvature_mismatch": spoke_g2,
            "outer_g2_curvature_mismatch": outer_g2,
            "exact_rational": exact_rational,
        }
    )
    seam_evidence = ExtraordinaryCornerSeamEvidence(
        spoke_position_gap_bounds=tuple(spoke_pos_gaps),
        boundary_position_gap_bounds=tuple(boundary_pos_gaps),
        spoke_g1_angle_bounds=tuple(spoke_angles),
        boundary_g1_angle_bounds=tuple(boundary_angles),
        sector_jacobian_lower_bounds=tuple(jacobian_lbs),
        central_g2_curvature_mismatch=central_g2,
        spoke_g2_curvature_mismatch=spoke_g2,
        position_gap_bound=position_gap_bound,
        g1_angle_bound=g1_angle_bound,
        minimum_jacobian_lower_bound=minimum_jac_lb,
        regularity_certified=regularity_certified,
        evidence_id=seam_id,
        outer_g2_curvature_mismatch=outer_g2,
    )
    evidence = _build_cap_approximation_evidence(
        continuity=continuity,
        policy=policy,
        target_revision=target_revision,
        position_gap_bound=position_gap_bound,
        g1_angle_bound=g1_angle_bound,
        minimum_jac_lb=minimum_jac_lb,
        regularity_certified=regularity_certified,
        central_g2=central_g2,
        spoke_g2=spoke_g2,
        outer_g2=outer_g2,
    )
    return seam_evidence, evidence


def _build_cap_approximation_evidence(
    *,
    continuity: ExtraordinaryCornerContinuity,
    policy: CertifiedApproximationPolicy,
    target_revision: str,
    position_gap_bound: float,
    g1_angle_bound: float,
    minimum_jac_lb: float,
    regularity_certified: bool,
    central_g2: float,
    spoke_g2: float,
    outer_g2: float | None = None,
) -> CertifiedApproximationEvidence:
    curvature_bound: float | None
    match continuity:
        case "G1":
            curvature_bound = None
        case "G2":
            all_g2 = (
                (central_g2, spoke_g2)
                if outer_g2 is None
                else (
                    central_g2,
                    spoke_g2,
                    outer_g2,
                )
            )
            curvature_bound = (
                max(all_g2) if all(math.isfinite(val) for val in all_g2) else None
            )
        case unreachable:
            assert_never(unreachable)

    reasons: list[str] = []
    if policy.max_degree < _BIQUINTIC_DEGREE:
        reasons.append(
            f"biquintic degree {_BIQUINTIC_DEGREE} exceeds policy.max_degree "
            f"{policy.max_degree}"
        )
    if policy.require_regularity_proof and not regularity_certified:
        reasons.append("continuous Jacobian lower bound is not strictly positive")
    if position_gap_bound > policy.position_tolerance:
        reasons.append(
            f"position bound {position_gap_bound:.3e} exceeds "
            f"{policy.position_tolerance:.3e}"
        )
    if g1_angle_bound > policy.angular_tolerance:
        reasons.append(
            f"G1 angular bound {g1_angle_bound:.3e} exceeds "
            f"{policy.angular_tolerance:.3e}"
        )
    if policy.required_continuity == "G2":
        if curvature_bound is None:
            reasons.append("G2 continuity requested without finite certified G2 bound")
        elif (
            policy.curvature_tolerance is not None
            and curvature_bound > policy.curvature_tolerance
        ):
            reasons.append(
                f"G2 curvature bound {curvature_bound:.3e} exceeds "
                f"{policy.curvature_tolerance:.3e}"
            )

    status: CertifiedApproximationStatus = "certified" if not reasons else "unresolved"
    return CertifiedApproximationEvidence(
        status=status,
        operation="extraordinary_corner_cap",
        source_revisions=(),
        target_revision=target_revision,
        policy_id=policy.policy_id,
        position_bound=position_gap_bound,
        angular_bound=g1_angle_bound,
        curvature_bound=curvature_bound,
        minimum_jacobian_lower_bound=minimum_jac_lb,
        regularity_certified=regularity_certified,
        non_self_intersection_certified=False,
        differentiable_fixed_topology=True,
        reason="; ".join(reasons),
    )


def _parse_optional_vector3(value: ArrayLike | None, name: str, /) -> Array | None:
    if value is None:
        return None
    raw = jnp.asarray(value)
    if jnp.issubdtype(raw.dtype, jnp.complexfloating):
        raise TypeError(f"{name} must be real-valued.")
    vector = raw.astype(jnp.float64)
    if vector.shape != (3,):
        raise ValueError(f"{name} must have shape (3,).")
    if not isinstance(vector, Tracer):
        host = np.asarray(vector, dtype=np.float64)
        if not np.all(np.isfinite(host)):
            raise ValueError(f"{name} must be finite.")
    return vector


def _resolve_corner_boundary(
    boundary_curves: ExtraordinaryCornerBoundary | ArrayLike,
    cross_derivatives: ArrayLike | None,
    second_cross_derivatives: ArrayLike | None,
    /,
) -> ExtraordinaryCornerBoundary:
    if isinstance(boundary_curves, ExtraordinaryCornerBoundary):
        if cross_derivatives is not None or second_cross_derivatives is not None:
            raise ValueError(
                "Pass cross_derivatives and second_cross_derivatives either via "
                "ExtraordinaryCornerBoundary or directly, not both."
            )
        return boundary_curves
    if cross_derivatives is None:
        raise TypeError("cross_derivatives is required when boundary_curves is an array.")
    return ExtraordinaryCornerBoundary(
        boundary_curves,
        cross_derivatives,
        second_cross_derivatives=second_cross_derivatives,
    )


def _traced_corner_cap_result(
    *,
    patches: tuple[BSplineSurfacePatch, ...],
    coefficients: Array,
    central_point: Array,
    central_normal: Array,
    continuity: ExtraordinaryCornerContinuity,
    side_count: int,
    policy: CertifiedApproximationPolicy,
) -> ExtraordinaryCornerCapResult:
    zeros_n = (0.0,) * side_count
    zeros_2n = (0.0,) * (2 * side_count)
    seam_evidence = ExtraordinaryCornerSeamEvidence(
        spoke_position_gap_bounds=zeros_n,
        boundary_position_gap_bounds=zeros_2n,
        spoke_g1_angle_bounds=zeros_n,
        boundary_g1_angle_bounds=zeros_2n,
        sector_jacobian_lower_bounds=zeros_n,
        central_g2_curvature_mismatch=0.0,
        spoke_g2_curvature_mismatch=0.0,
        position_gap_bound=0.0,
        g1_angle_bound=0.0,
        minimum_jacobian_lower_bound=0.0,
        regularity_certified=False,
        evidence_id="traced",
    )
    evidence = CertifiedApproximationEvidence(
        status="unresolved",
        operation="extraordinary_corner_cap",
        source_revisions=(),
        target_revision="",
        policy_id=policy.policy_id,
        position_bound=0.0,
        angular_bound=0.0,
        curvature_bound=None,
        minimum_jacobian_lower_bound=0.0,
        regularity_certified=False,
        non_self_intersection_certified=False,
        differentiable_fixed_topology=True,
        reason="Host certification bounds are unavailable for traced JAX inputs.",
    )
    return ExtraordinaryCornerCapResult(
        patches=patches,
        coefficients=coefficients,
        central_point=central_point,
        central_normal=central_normal,
        position_gap_bound=0.0,
        g1_angle_bound=0.0,
        minimum_jacobian_lower_bound=0.0,
        evidence=evidence,
        seam_evidence=seam_evidence,
        continuity=continuity,
        side_count=side_count,
        cap_id="traced",
    )


def synthesize_extraordinary_corner_cap(
    boundary_curves: ExtraordinaryCornerBoundary | ArrayLike,
    cross_derivatives: ArrayLike | None = None,
    /,
    *,
    continuity: ExtraordinaryCornerContinuity = "G1",
    central_point: ArrayLike | None = None,
    central_normal: ArrayLike | None = None,
    exact_rational: bool = False,
    second_cross_derivatives: ArrayLike | None = None,
    policy: CertifiedApproximationPolicy | None = None,
) -> ExtraordinaryCornerCapResult:
    """Synthesize an N-sector biquintic G1/G2 extraordinary corner cap (N >= 3).

    Splits each boundary side ``B_k(s)`` at ``s = 0.5`` into ``N`` biquintic
    quad sectors meeting at a shared valence-``N`` central vertex ``C`` with
    quadratic gluing ``gamma(t) = 2 cos(2*pi/N) (1 - t)^2``, exact C2 vertex
    curvature compatibility, and thin-plate fairing solved via ``phydrax.linalg``.
    Returns ``N`` ``BSplineSurfacePatch`` objects along with continuous whole-domain
    Bernstein/interval G0, G1, and Jacobian regularity certificates.
    """
    parsed_continuity = parse(continuity, ExtraordinaryCornerContinuity, "continuity")
    if not isinstance(exact_rational, bool):
        raise TypeError("exact_rational must be a boolean.")
    if policy is not None and not isinstance(policy, CertifiedApproximationPolicy):
        raise TypeError("policy must be a CertifiedApproximationPolicy or None.")

    boundary = _resolve_corner_boundary(
        boundary_curves, cross_derivatives, second_cross_derivatives
    )
    center_opt = _parse_optional_vector3(central_point, "central_point")
    normal_opt = _parse_optional_vector3(central_normal, "central_normal")
    if normal_opt is not None and not isinstance(normal_opt, Tracer):
        if float(np.linalg.norm(np.asarray(normal_opt, dtype=np.float64))) <= 0.0:
            raise ValueError("central_normal must be nonzero.")

    traced = any(
        isinstance(leaf, Tracer)
        for leaf in (
            boundary.boundary_curves,
            boundary.cross_derivatives,
            boundary.second_cross_derivatives,
            center_opt,
            normal_opt,
        )
        if leaf is not None
    )
    if exact_rational and traced:
        raise ValueError("exact_rational=True requires concrete boundary inputs.")

    (
        b_minus,
        b_plus,
        w_minus,
        w_plus,
        a_m_c,
        a_p_c,
        b_m_c,
        b_p_c,
        b_minus_raw,
        b_plus_raw,
        t_minus_raw,
        t_plus_raw,
    ) = _solve_outer_boundary_ribbons(
        boundary.boundary_curves, boundary.cross_derivatives
    )
    basis, system_matrix, rhs_operator, e45, glue_scalars = _extraordinary_cap_basis(
        boundary.side_count, parsed_continuity
    )
    p0 = _assemble_cap_particular_controls(
        b_minus, b_plus, w_minus, w_plus, e45, float(glue_scalars[0])
    )
    effective_sys = system_matrix
    extra_rhs: Array | None = None
    if parsed_continuity == "G2" and boundary.second_cross_derivatives is not None:
        delta_sys, delta_rhs = _outer_g2_fairing_contribution(
            basis,
            p0,
            boundary.second_cross_derivatives,
            a_m_c,
            a_p_c,
            b_m_c,
            b_p_c,
            b_minus_raw,
            b_plus_raw,
            t_minus_raw,
            t_plus_raw,
        )
        effective_sys = system_matrix + delta_sys
        extra_rhs = delta_rhs
    x_free, computed_center, computed_normal, _ = _solve_cap_free_variables(
        effective_sys,
        rhs_operator,
        p0,
        central_point=center_opt,
        central_normal=normal_opt,
        extra_rhs=extra_rhs,
    )
    coefficients = p0 + contract(
        "nijf,fc->nijc", jnp.asarray(basis, dtype=jnp.float64), x_free, backend="jax"
    )

    patches = biquintic_patches_from_coefficients(coefficients)
    effective_policy = (
        policy
        if policy is not None
        else CertifiedApproximationPolicy(required_continuity=parsed_continuity)
    )
    if traced:
        return _traced_corner_cap_result(
            patches=patches,
            coefficients=coefficients,
            central_point=computed_center,
            central_normal=computed_normal,
            continuity=parsed_continuity,
            side_count=boundary.side_count,
            policy=effective_policy,
        )

    host_coeffs = np.asarray(coefficients, dtype=np.float64)
    host_curves = np.asarray(boundary.boundary_curves, dtype=np.float64)
    host_tangents = np.asarray(boundary.cross_derivatives, dtype=np.float64)
    host_second = (
        None
        if boundary.second_cross_derivatives is None
        else np.asarray(boundary.second_cross_derivatives, dtype=np.float64)
    )
    cap_id = canonical_fingerprint(
        {
            "kind": "extraordinary-corner-cap",
            "side_count": boundary.side_count,
            "continuity": parsed_continuity,
            "coefficients": array_tree_fingerprint(host_coeffs),
        }
    )
    seam_evidence, evidence = _certify_extraordinary_cap(
        host_coeffs,
        host_curves,
        host_tangents,
        second_cross_derivatives=host_second,
        continuity=parsed_continuity,
        exact_rational=exact_rational,
        policy=effective_policy,
        target_revision=cap_id,
    )
    return ExtraordinaryCornerCapResult(
        patches=patches,
        coefficients=coefficients,
        central_point=computed_center,
        central_normal=computed_normal,
        position_gap_bound=seam_evidence.position_gap_bound,
        g1_angle_bound=seam_evidence.g1_angle_bound,
        minimum_jacobian_lower_bound=seam_evidence.minimum_jacobian_lower_bound,
        evidence=evidence,
        seam_evidence=seam_evidence,
        continuity=parsed_continuity,
        side_count=boundary.side_count,
        cap_id=cap_id,
    )


def _synthesize_spherical_octant_cap(
    boundary_curves: ArrayLike,
    cross_derivatives: ArrayLike,
    sphere_center: ArrayLike,
    sphere_radius: float,
    central_normal: ArrayLike,
    /,
    *,
    policy: CertifiedApproximationPolicy | None = None,
) -> ExtraordinaryCornerCapResult:
    """Synthesize a 3-sector biquintic G1 cap fitted to an exact sphere within the G1 gluing subspace."""
    boundary = _resolve_corner_boundary(boundary_curves, cross_derivatives, None)
    if boundary.side_count != 3:
        raise ValueError("Spherical octant corner cap requires exactly 3 boundary sides.")
    c_sph = np.asarray(sphere_center, dtype=np.float64).reshape((3,))
    n_oct = np.asarray(central_normal, dtype=np.float64).reshape((3,))
    n_oct = n_oct / float(np.linalg.norm(n_oct))
    center_pt = c_sph + float(sphere_radius) * n_oct
    center_opt = jnp.asarray(center_pt, dtype=jnp.float64)
    normal_opt = jnp.asarray(n_oct, dtype=jnp.float64)

    (
        b_minus,
        b_plus,
        w_minus,
        w_plus,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
    ) = _solve_outer_boundary_ribbons(
        boundary.boundary_curves,
        boundary.cross_derivatives,
        allow_dual_gluing=False,
    )
    basis, system_matrix, rhs_operator, e45, glue_scalars = _extraordinary_cap_basis(
        3, "G1"
    )
    p0 = _assemble_cap_particular_controls(
        b_minus, b_plus, w_minus, w_plus, e45, float(glue_scalars[0])
    )
    x_free, computed_center, computed_normal, _ = _solve_cap_free_variables(
        system_matrix,
        rhs_operator,
        p0,
        central_point=center_opt,
        central_normal=normal_opt,
    )
    # Fit unconstrained G1 interior DOFs to the exact sphere via Gauss-Newton!
    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(7)
    ts_gl = 0.5 * (gl_nodes + 1.0)
    ws_gl = 0.5 * gl_weights
    b5_grid = np.stack(
        [_bernstein_basis_values(5, float(t)) for t in ts_gl], axis=0
    )  # (7, 6)
    n_free = basis.shape[3]
    # Basis evaluation matrix E_eval: (3, 7, 7, n_free)
    e_eval = contract("ai,bj,nijf->nabf", b5_grid, b5_grid, basis)
    p0_np = np.asarray(p0, dtype=np.float64)
    p0_eval = contract("ai,bj,nijc->nabc", b5_grid, b5_grid, p0_np)
    w_2d = (ws_gl[:, None] * ws_gl[None, :]).reshape((-1,))
    w_all = np.tile(w_2d, 3)  # (3*49,)
    e_flat = e_eval.reshape((-1, n_free))
    p0_flat_eval = p0_eval.reshape((-1, 3))
    fair_scale = 1.0e-7
    h_fit = (e_flat.T * w_all[None, :]) @ e_flat + fair_scale * system_matrix
    x_cur = np.asarray(x_free, dtype=np.float64)
    for _ in range(8):
        pts_cur = p0_flat_eval + e_flat @ x_cur
        rel = pts_cur - c_sph[None, :]
        norms = np.linalg.norm(rel, axis=-1, keepdims=True)
        norms = np.where(norms > 1.0e-15, norms, 1.0)
        targets = c_sph[None, :] + float(sphere_radius) * (rel / norms)
        rhs_fit = (e_flat.T * w_all[None, :]) @ (targets - p0_flat_eval)
        x_next_j, computed_center, computed_normal, _ = _solve_cap_free_variables(
            h_fit,
            fair_scale * rhs_operator,
            p0,
            central_point=center_opt,
            central_normal=normal_opt,
            extra_rhs=jnp.asarray(rhs_fit, dtype=jnp.float64),
        )
        x_next = np.asarray(x_next_j, dtype=np.float64)
        if float(np.max(np.abs(x_next - x_cur))) <= 1.0e-13:
            x_cur = x_next
            break
        x_cur = x_next

    x_final = jnp.asarray(x_cur, dtype=jnp.float64)
    coefficients = p0 + contract(
        "nijf,fc->nijc", jnp.asarray(basis, dtype=jnp.float64), x_final, backend="jax"
    )
    patches = biquintic_patches_from_coefficients(coefficients)
    effective_policy = (
        policy
        if policy is not None
        else CertifiedApproximationPolicy(required_continuity="G1")
    )
    host_coeffs = np.asarray(coefficients, dtype=np.float64)
    host_curves = np.asarray(boundary.boundary_curves, dtype=np.float64)
    host_tangents = np.asarray(boundary.cross_derivatives, dtype=np.float64)
    cap_id = canonical_fingerprint(
        {
            "kind": "extraordinary-corner-cap",
            "side_count": 3,
            "continuity": "G1",
            "coefficients": array_tree_fingerprint(host_coeffs),
        }
    )
    seam_evidence, evidence = _certify_extraordinary_cap(
        host_coeffs,
        host_curves,
        host_tangents,
        second_cross_derivatives=None,
        continuity="G1",
        exact_rational=False,
        policy=effective_policy,
        target_revision=cap_id,
    )
    return ExtraordinaryCornerCapResult(
        patches=patches,
        coefficients=coefficients,
        central_point=computed_center,
        central_normal=computed_normal,
        position_gap_bound=seam_evidence.position_gap_bound,
        g1_angle_bound=seam_evidence.g1_angle_bound,
        minimum_jacobian_lower_bound=seam_evidence.minimum_jacobian_lower_bound,
        evidence=evidence,
        seam_evidence=seam_evidence,
        continuity="G1",
        side_count=3,
        cap_id=cap_id,
    )


__all__ = [
    "BiquinticGluingBasis",
    "BiquinticGluingConstraints",
    "ExtraordinaryCornerBoundary",
    "ExtraordinaryCornerCapResult",
    "ExtraordinaryCornerContinuity",
    "ExtraordinaryCornerSeamEvidence",
    "G1PatchStatus",
    "GluingContinuity",
    "PatchEdge",
    "PatchTopologyError",
    "PatchVertexKind",
    "PreparedHalfEdgePatchTopology",
    "ProjectedBiquinticCoefficients",
    "SeamContinuityEvidence",
    "UnsupportedG1TopologyError",
    "biquintic_patches_from_coefficients",
    "synthesize_extraordinary_corner_cap",
]
