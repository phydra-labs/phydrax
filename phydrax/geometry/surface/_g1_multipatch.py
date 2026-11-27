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
        value = value.astype("float64")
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
    norms = jnp.linalg.norm(normals, axis=-1, keepdims=True)
    unit_n = normals / jnp.maximum(norms, 1.0e-30)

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
    delta = solve_small_linear(_SMALL_PLAN_2, lhs, rhs).value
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
    ab_plus_prev = solve_small_linear(
        _SMALL_PLAN_2,
        contract("nci,ncj->nij", m_plus, m_plus, backend="jax"),
        contract("nci,nc->ni", m_plus, w_u, backend="jax"),
    ).value
    a_plus_1 = jnp.roll(ab_plus_prev[:, 0], shift=-1, axis=0)
    b_plus_1 = jnp.roll(ab_plus_prev[:, 1], shift=-1, axis=0)

    m_minus = jnp.stack((cross_derivatives[:, 0, :], w_u), axis=-1)
    ab_minus = solve_small_linear(
        _SMALL_PLAN_2,
        contract("nci,ncj->nij", m_minus, m_minus, backend="jax"),
        contract("nci,nc->ni", m_minus, w_v, backend="jax"),
    ).value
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
    sol_tw = solve_small_linear(
        _SMALL_PLAN_2,
        contract("nci,ncj->nij", m_tw, m_tw, backend="jax"),
        contract("nci,nc->ni", m_tw, r_minus - r_plus, backend="jax"),
    ).value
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


def _project_ribbon_term_to_quintic(term: Array, degree: int, /) -> tuple[Array, bool]:
    if degree <= _BIQUINTIC_DEGREE:
        elev = jnp.asarray(_bernstein_elevation_matrix(degree, _BIQUINTIC_DEGREE))
        return contract("ij,njc->nic", elev, term, backend="jax"), False
    return _reduce_degree_6_to_5(term), True


def _solve_outer_boundary_ribbons(
    boundary_curves: Array,
    cross_derivatives: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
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
    return b_minus, b_plus, w_minus, w_plus, a_m_c, a_p_c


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
    r_basis = np.einsum("ij,njf->nif", e45, q_basis)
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


def _solve_cap_free_variables(
    system_matrix: np.ndarray,
    rhs_operator: np.ndarray,
    p0: Array,
    *,
    central_point: Array | None,
    central_normal: Array | None,
) -> tuple[Array, Array, Array, Array]:
    """Solve the SPD fairing system using ``phydrax.linalg.solve``."""
    n_free = system_matrix.shape[0]
    p0_flat = p0.reshape((-1, 3))
    rhs_full = jnp.asarray(rhs_operator) @ p0_flat  # (n_free, 3)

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
        solved = solve(system, rhs_sub, policy=policy, rhs_layout=RHSLayout((3,))).value
    else:
        n_norm = jnp.linalg.norm(central_normal)
        n_hat = central_normal / n_norm
        e_u = jnp.zeros((sub_size, 2), dtype=jnp.float64)
        e_u = e_u.at[u1_idx, 0].set(1.0)
        e_u = e_u.at[u2_idx, 1].set(1.0)
        combined_rhs = jnp.concatenate((rhs_sub, e_u), axis=1)  # (sub_size, 5)
        combined_sol = solve(
            system, combined_rhs, policy=policy, rhs_layout=RHSLayout((5,))
        ).value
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
        multipliers = solve_small_linear(_SMALL_PLAN_2, schur, violation).value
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
    normal_norm = jnp.linalg.norm(normal_raw)
    computed_normal = normal_raw / jnp.maximum(normal_norm, 1.0e-30)
    return x_full, center, computed_normal, normal_norm


def _apply_second_cross_derivative_refinement(
    coefficients: Array,
    second_cross_derivatives: Array,
    a_m_c: Array,
    a_p_c: Array,
    /,
) -> Array:
    """Adjust free interior controls ``(2,3), (3,2), (3,3)`` to match outer ``K_k(s)``."""
    deg_k = second_cross_derivatives.shape[1] - 1
    l_k, r_k = _bernstein_split_half_matrices(deg_k)
    k_first = contract(
        "ij,njc->nic", jnp.asarray(l_k), second_cross_derivatives, backend="jax"
    )
    k_minus_raw = k_first[:, ::-1, :]
    k_plus_raw = contract(
        "ij,njc->nic", jnp.asarray(r_k), second_cross_derivatives, backend="jax"
    )
    # Match S_{k, vv}(u, 1) = 20*(P_{k,i,5} - 2*P_{k,i,4} + P_{k,i,3}) at i=2,3
    # and S_{k, uu}(1, v) = 20*(P_{k,5,j} - 2*P_{k,4,j} + P_{k,3,j}) at j=2,3.
    # Evaluate target a(t)^2 * K(t) at Greville abscissae t = 2/5, 3/5.
    target_v2 = _eval_scaled_second_cross(a_m_c, k_minus_raw, 0.4)
    target_v3 = _eval_scaled_second_cross(a_m_c, k_minus_raw, 0.6)
    target_u2 = _eval_scaled_second_cross(
        jnp.roll(a_p_c, shift=1, axis=0), jnp.roll(k_plus_raw, shift=1, axis=0), 0.4
    )
    target_u3 = _eval_scaled_second_cross(
        jnp.roll(a_p_c, shift=1, axis=0), jnp.roll(k_plus_raw, shift=1, axis=0), 0.6
    )
    p23 = 2.0 * coefficients[:, 2, 4, :] - coefficients[:, 2, 5, :] + target_v2 / 20.0
    p32 = 2.0 * coefficients[:, 4, 2, :] - coefficients[:, 5, 2, :] + target_u2 / 20.0
    p33_v = 2.0 * coefficients[:, 3, 4, :] - coefficients[:, 3, 5, :] + target_v3 / 20.0
    p33_u = 2.0 * coefficients[:, 4, 3, :] - coefficients[:, 5, 3, :] + target_u3 / 20.0
    updated = coefficients.at[:, 2, 3, :].set(p23)
    updated = updated.at[:, 3, 2, :].set(p32)
    return updated.at[:, 3, 3, :].set(0.5 * (p33_v + p33_u))


def _eval_scaled_second_cross(a_lin: Array, k_raw: Array, parameter: float, /) -> Array:
    deg_k = k_raw.shape[1] - 1
    a_val = (1.0 - parameter) * a_lin[:, 0] + parameter * a_lin[:, 1]
    basis = jnp.asarray(_bernstein_basis_values(deg_k, parameter), dtype=jnp.float64)
    k_val = contract("j,njc->nc", basis, k_raw, backend="jax")
    return (a_val**2)[:, None] * k_val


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
    if exact_rational:
        c_lo, c_hi = _exact_surface_jacobian_net(patch)
    else:
        su_lo, su_hi = _iv_sub(patch[1:, :], patch[1:, :], patch[:-1, :], patch[:-1, :])
        u_lo, u_hi = _iv_mul(5.0, 5.0, su_lo, su_hi)
        sv_lo, sv_hi = _iv_sub(patch[:, 1:], patch[:, 1:], patch[:, :-1], patch[:, :-1])
        v_lo, v_hi = _iv_mul(5.0, 5.0, sv_lo, sv_hi)
        c_lo, c_hi = _iv_bernstein_cross_2d(u_lo, u_hi, v_lo, v_hi)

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

    def segment_bounds(
        cl: np.ndarray, ch: np.ndarray, dl: np.ndarray, dh: np.ndarray, /
    ) -> tuple[float, float]:
        u_c = float(np.max(_iv_vector_norm_upper(cl, ch)))
        l_d = float(np.min(dl))
        if u_c == 0.0 and l_d == 0.0:
            ub = math.pi
        else:
            ub = min(math.pi, math.nextafter(math.atan2(u_c, l_d), math.inf))
        cm = 0.5 * (cl + ch)
        dm = 0.5 * (dl + dh)
        lb = max(
            math.atan2(float(np.linalg.norm(cm[0])), float(dm[0])),
            math.atan2(float(np.linalg.norm(cm[-1])), float(dm[-1])),
        )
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


def _eval_biquintic_jet_host(
    patch: np.ndarray, u: float, v: float, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bu = _bernstein_basis_values(5, u)
    bv = _bernstein_basis_values(5, v)
    b4u = _bernstein_basis_values(4, u)
    b4v = _bernstein_basis_values(4, v)
    b3u = _bernstein_basis_values(3, u)
    b3v = _bernstein_basis_values(3, v)
    du = 5.0 * np.einsum("i,j,ijc->c", b4u, bv, patch[1:, :] - patch[:-1, :])
    dv = 5.0 * np.einsum("i,j,ijc->c", bu, b4v, patch[:, 1:] - patch[:, :-1])
    duu = 20.0 * np.einsum(
        "i,j,ijc->c", b3u, bv, patch[2:, :] - 2.0 * patch[1:-1, :] + patch[:-2, :]
    )
    dvv = 20.0 * np.einsum(
        "i,j,ijc->c", bu, b3v, patch[:, 2:] - 2.0 * patch[:, 1:-1] + patch[:, :-2]
    )
    duv = 25.0 * np.einsum(
        "i,j,ijc->c",
        b4u,
        b4v,
        patch[1:, 1:] - patch[1:, :-1] - patch[:-1, 1:] + patch[:-1, :-1],
    )
    return du, dv, duu, duv, dvv


def _shape_operator_in_frame(
    du: np.ndarray,
    dv: np.ndarray,
    duu: np.ndarray,
    duv: np.ndarray,
    dvv: np.ndarray,
    t1: np.ndarray,
    t2: np.ndarray,
    normal: np.ndarray,
    /,
) -> np.ndarray:
    jac = np.asarray(
        [[np.dot(t1, du), np.dot(t1, dv)], [np.dot(t2, du), np.dot(t2, dv)]],
        dtype=np.float64,
    )
    second_form = np.asarray(
        [
            [np.dot(normal, duu), np.dot(normal, duv)],
            [np.dot(normal, duv), np.dot(normal, dvv)],
        ],
        dtype=np.float64,
    )
    det = float(jac[0, 0] * jac[1, 1] - jac[0, 1] * jac[1, 0])
    if abs(det) <= 1.0e-30:
        return np.full((2, 2), np.nan, dtype=np.float64)
    # Solve J^T Y = II then J^T Z = Y^T without explicit matrix inversion.
    y = np.linalg.solve(jac.T, second_form)
    return np.linalg.solve(jac.T, y.T).T


def _central_and_spoke_g2_mismatch(coefficients: np.ndarray, /) -> tuple[float, float]:
    side_count = coefficients.shape[0]
    du0, dv0, _, _, _ = _eval_biquintic_jet_host(coefficients[0], 0.0, 0.0)
    n0 = np.cross(du0, dv0)
    n0_norm = float(np.linalg.norm(n0))
    du0_norm = float(np.linalg.norm(du0))
    if n0_norm <= 1.0e-30 or du0_norm <= 1.0e-30:
        return float("inf"), float("inf")
    normal_c = n0 / n0_norm
    t1_c = du0 / du0_norm
    t2_c = np.cross(normal_c, t1_c)
    center_forms = [
        _shape_operator_in_frame(
            *_eval_biquintic_jet_host(coefficients[k], 0.0, 0.0), t1_c, t2_c, normal_c
        )
        for k in range(side_count)
    ]
    central_mismatch = 0.0
    for k in range(side_count):
        for other in range(k + 1, side_count):
            diff = float(np.linalg.norm(center_forms[k] - center_forms[other]))
            central_mismatch = max(central_mismatch, diff)

    spoke_mismatch = 0.0
    for k in range(side_count):
        kp1 = (k + 1) % side_count
        for t in (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0):
            l_jet = _eval_biquintic_jet_host(coefficients[k], 0.0, t)
            r_jet = _eval_biquintic_jet_host(coefficients[kp1], t, 0.0)
            nl = np.cross(l_jet[0], l_jet[1])
            nl_norm = float(np.linalg.norm(nl))
            tang_norm = float(np.linalg.norm(l_jet[1]))
            if nl_norm <= 1.0e-30 or tang_norm <= 1.0e-30:
                return central_mismatch, float("inf")
            n_unit = nl / nl_norm
            t1 = l_jet[1] / tang_norm
            t2 = np.cross(n_unit, t1)
            form_l = _shape_operator_in_frame(*l_jet, t1, t2, n_unit)
            form_r = _shape_operator_in_frame(*r_jet, t1, t2, n_unit)
            spoke_mismatch = max(spoke_mismatch, float(np.linalg.norm(form_l - form_r)))
    return central_mismatch, spoke_mismatch


def _certify_extraordinary_cap(
    coefficients: np.ndarray,
    boundary_curves: np.ndarray,
    cross_derivatives: np.ndarray,
    *,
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
) -> CertifiedApproximationEvidence:
    curvature_bound: float | None
    match continuity:
        case "G1":
            curvature_bound = None
        case "G2":
            curvature_bound = (
                max(central_g2, spoke_g2)
                if math.isfinite(central_g2) and math.isfinite(spoke_g2)
                else None
            )
        case unreachable:
            assert_never(unreachable)

    reasons: list[str] = []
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
    if (
        policy.required_continuity == "G2"
        and policy.curvature_tolerance is not None
        and (curvature_bound is None or curvature_bound > policy.curvature_tolerance)
    ):
        reasons.append("G2 curvature bound exceeds curvature_tolerance")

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

    b_minus, b_plus, w_minus, w_plus, a_m_c, a_p_c = _solve_outer_boundary_ribbons(
        boundary.boundary_curves, boundary.cross_derivatives
    )
    basis, system_matrix, rhs_operator, e45, glue_scalars = _extraordinary_cap_basis(
        boundary.side_count, parsed_continuity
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
    coefficients = p0 + contract(
        "nijf,fc->nijc", jnp.asarray(basis, dtype=jnp.float64), x_free, backend="jax"
    )
    if parsed_continuity == "G2" and boundary.second_cross_derivatives is not None:
        coefficients = _apply_second_cross_derivative_refinement(
            coefficients, boundary.second_cross_derivatives, a_m_c, a_p_c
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
