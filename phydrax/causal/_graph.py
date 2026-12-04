#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import enum
import heapq
import itertools
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from typing import TypeAlias

import equinox as eqx

from .._fingerprint import canonical_fingerprint
from .._host_table_cache import host_table_cache, logical_table_bytes
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ._core import CausalSchema, VariableObservability


DirectedEdge: TypeAlias = tuple[str, str]
SymmetricEdge: TypeAlias = tuple[str, str]


class EndpointMark(enum.StrEnum):
    TAIL = "tail"
    ARROW = "arrow"
    CIRCLE = "circle"


class GraphValidationStatus(enum.StrEnum):
    VERIFIED = "verified"
    LOCALLY_VALID = "locally_valid"
    RESOURCE_EXHAUSTED = "resource_exhausted"


class SeparationStatus(enum.StrEnum):
    SEPARATED = "separated"
    CONNECTED = "connected"
    RESOURCE_EXHAUSTED = "resource_exhausted"


class SeparationResult(StrictModule, NonTrainableState):
    status: SeparationStatus = eqx.field(static=True)
    left: tuple[str, ...] = eqx.field(static=True)
    right: tuple[str, ...] = eqx.field(static=True)
    conditioned: tuple[str, ...] = eqx.field(static=True)
    active_path: tuple[str, ...] = eqx.field(static=True)
    explored_paths: int = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    @property
    def separated(self) -> bool:
        return self.status is SeparationStatus.SEPARATED


class CausalDAG(StrictModule, NonTrainableState):
    """Canonical directed acyclic causal structure."""

    schema: CausalSchema = eqx.field(static=True)
    directed_edges: tuple[DirectedEdge, ...] = eqx.field(static=True)
    topological_order: tuple[str, ...] = eqx.field(static=True)
    graph_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        schema: CausalSchema,
        directed_edges: Iterable[DirectedEdge],
    ) -> None:
        canonical = _canonical_directed(schema, directed_edges)
        order = _topological_order(schema.names, canonical)
        object.__setattr__(self, "schema", schema)
        object.__setattr__(self, "directed_edges", canonical)
        object.__setattr__(self, "topological_order", order)
        object.__setattr__(
            self,
            "graph_id",
            canonical_fingerprint(
                {
                    "kind": "dag",
                    "schema_id": schema.schema_id,
                    "directed_edges": canonical,
                }
            ),
        )

    def parents(self, node: str, /) -> tuple[str, ...]:
        self.schema.index(node)
        return tuple(source for source, target in self.directed_edges if target == node)

    def children(self, node: str, /) -> tuple[str, ...]:
        self.schema.index(node)
        return tuple(target for source, target in self.directed_edges if source == node)


class CausalADMG(StrictModule, NonTrainableState):
    """Observed-variable acyclic directed mixed graph."""

    schema: CausalSchema = eqx.field(static=True)
    directed_edges: tuple[DirectedEdge, ...] = eqx.field(static=True)
    bidirected_edges: tuple[SymmetricEdge, ...] = eqx.field(static=True)
    topological_order: tuple[str, ...] = eqx.field(static=True)
    graph_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        schema: CausalSchema,
        directed_edges: Iterable[DirectedEdge],
        bidirected_edges: Iterable[SymmetricEdge] = (),
    ) -> None:
        latent = [
            variable.name
            for variable in schema.variables
            if variable.observability is VariableObservability.LATENT
        ]
        if latent:
            raise ValueError(
                "CausalADMG is a latent projection over observed variables; "
                f"explicit latent nodes are not allowed: {latent}."
            )
        canonical_directed = _canonical_directed(schema, directed_edges)
        canonical_bidirected = _canonical_symmetric(schema, bidirected_edges)
        order = _topological_order(schema.names, canonical_directed)
        object.__setattr__(self, "schema", schema)
        object.__setattr__(self, "directed_edges", canonical_directed)
        object.__setattr__(self, "bidirected_edges", canonical_bidirected)
        object.__setattr__(self, "topological_order", order)
        object.__setattr__(
            self,
            "graph_id",
            canonical_fingerprint(
                {
                    "kind": "admg",
                    "schema_id": schema.schema_id,
                    "directed_edges": canonical_directed,
                    "bidirected_edges": canonical_bidirected,
                }
            ),
        )

    def parents(self, node: str, /) -> tuple[str, ...]:
        self.schema.index(node)
        return tuple(source for source, target in self.directed_edges if target == node)


class CausalMAG(StrictModule, NonTrainableState):
    """Locally validated ancestral mixed graph for latent/selection semantics."""

    schema: CausalSchema = eqx.field(static=True)
    directed_edges: tuple[DirectedEdge, ...] = eqx.field(static=True)
    bidirected_edges: tuple[SymmetricEdge, ...] = eqx.field(static=True)
    undirected_edges: tuple[SymmetricEdge, ...] = eqx.field(static=True)
    validation_status: GraphValidationStatus = eqx.field(static=True)
    graph_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        schema: CausalSchema,
        directed_edges: Iterable[DirectedEdge],
        bidirected_edges: Iterable[SymmetricEdge] = (),
        undirected_edges: Iterable[SymmetricEdge] = (),
        verify_maximality: bool = True,
        maximum_conditioning_subsets: int = 65_536,
    ) -> None:
        directed = _canonical_directed(schema, directed_edges)
        bidirected = _canonical_symmetric(schema, bidirected_edges)
        undirected = _canonical_symmetric(schema, undirected_edges)
        _topological_order(schema.names, directed)
        _validate_single_mixed_edge(schema.names, directed, bidirected, undirected)
        graph = _mixed_graph_view(schema.names, directed, bidirected, undirected)
        ancestors = graph.ancestors
        for left, right in bidirected:
            if left in ancestors[right] or right in ancestors[left]:
                raise ValueError(
                    "MAG bidirected endpoints cannot be ancestors of each other."
                )
        undirected_nodes = {node for edge in undirected for node in edge}
        if undirected_nodes:
            directed_targets = {target for _, target in directed}
            bidirected_nodes = {node for edge in bidirected for node in edge}
            for node in undirected_nodes:
                if node in directed_targets:
                    raise ValueError(
                        "A MAG node incident to an undirected edge cannot have parents."
                    )
                if node in bidirected_nodes:
                    raise ValueError(
                        "A MAG node incident to an undirected edge cannot have spouses."
                    )
        status = GraphValidationStatus.LOCALLY_VALID
        if verify_maximality:
            complete, maximal = _verify_maximality(
                graph,
                schema=schema,
                maximum_subsets=int(maximum_conditioning_subsets),
            )
            if not complete:
                status = GraphValidationStatus.RESOURCE_EXHAUSTED
            elif not maximal:
                raise ValueError("The supplied ancestral graph is not maximal.")
            else:
                status = GraphValidationStatus.VERIFIED
        object.__setattr__(self, "schema", schema)
        object.__setattr__(self, "directed_edges", directed)
        object.__setattr__(self, "bidirected_edges", bidirected)
        object.__setattr__(self, "undirected_edges", undirected)
        object.__setattr__(self, "validation_status", status)
        object.__setattr__(
            self,
            "graph_id",
            canonical_fingerprint(
                {
                    "kind": "mag",
                    "schema_id": schema.schema_id,
                    "directed_edges": directed,
                    "bidirected_edges": bidirected,
                    "undirected_edges": undirected,
                }
            ),
        )


class CausalPDAG(StrictModule, NonTrainableState):
    """Partially directed graph without a completed-equivalence-class claim."""

    schema: CausalSchema = eqx.field(static=True)
    directed_edges: tuple[DirectedEdge, ...] = eqx.field(static=True)
    undirected_edges: tuple[SymmetricEdge, ...] = eqx.field(static=True)
    graph_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        schema: CausalSchema,
        directed_edges: Iterable[DirectedEdge] = (),
        undirected_edges: Iterable[SymmetricEdge] = (),
    ) -> None:
        directed = _canonical_directed(schema, directed_edges)
        undirected = _canonical_symmetric(schema, undirected_edges)
        _topological_order(schema.names, directed)
        _validate_single_mixed_edge(schema.names, directed, (), undirected)
        object.__setattr__(self, "schema", schema)
        object.__setattr__(self, "directed_edges", directed)
        object.__setattr__(self, "undirected_edges", undirected)
        object.__setattr__(
            self,
            "graph_id",
            canonical_fingerprint(
                {
                    "kind": "pdag",
                    "schema_id": schema.schema_id,
                    "directed_edges": directed,
                    "undirected_edges": undirected,
                }
            ),
        )


class CausalCPDAG(StrictModule, NonTrainableState):
    """Completed partially directed graph representing a DAG equivalence class."""

    schema: CausalSchema = eqx.field(static=True)
    directed_edges: tuple[DirectedEdge, ...] = eqx.field(static=True)
    undirected_edges: tuple[SymmetricEdge, ...] = eqx.field(static=True)
    extensions: tuple[CausalDAG, ...] = eqx.field(static=True)
    graph_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        schema: CausalSchema,
        directed_edges: Iterable[DirectedEdge] = (),
        undirected_edges: Iterable[SymmetricEdge] = (),
        maximum_extensions: int = 65_536,
    ) -> None:
        pdag = CausalPDAG(
            schema=schema,
            directed_edges=directed_edges,
            undirected_edges=undirected_edges,
        )
        extensions, complete = _consistent_extensions(
            pdag,
            maximum_extensions=int(maximum_extensions),
        )
        if not complete:
            raise ValueError("CPDAG completion exceeded maximum_extensions.")
        if not extensions:
            raise ValueError("The supplied PDAG has no consistent DAG extension.")
        completed_directed, completed_undirected = _complete_from_extensions(extensions)
        if (
            completed_directed != pdag.directed_edges
            or completed_undirected != pdag.undirected_edges
        ):
            raise ValueError("The supplied graph is a PDAG but not a completed PDAG.")
        object.__setattr__(self, "schema", schema)
        object.__setattr__(self, "directed_edges", pdag.directed_edges)
        object.__setattr__(self, "undirected_edges", pdag.undirected_edges)
        object.__setattr__(self, "extensions", extensions)
        object.__setattr__(
            self,
            "graph_id",
            canonical_fingerprint(
                {
                    "kind": "cpdag",
                    "schema_id": schema.schema_id,
                    "directed_edges": pdag.directed_edges,
                    "undirected_edges": pdag.undirected_edges,
                }
            ),
        )


class CausalPAG(StrictModule, NonTrainableState):
    """Locally valid partial ancestral graph with explicit endpoint marks."""

    schema: CausalSchema = eqx.field(static=True)
    endpoint_edges: tuple[tuple[str, EndpointMark, str, EndpointMark], ...] = eqx.field(
        static=True
    )
    provenance_id: str = eqx.field(static=True)
    graph_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        schema: CausalSchema,
        endpoint_edges: Iterable[tuple[str, EndpointMark | str, str, EndpointMark | str]],
        provenance_id: str,
    ) -> None:
        provenance = str(provenance_id).strip()
        if not provenance:
            raise ValueError("PAG construction requires validation/discovery provenance.")
        index = {name: position for position, name in enumerate(schema.names)}
        canonical: list[tuple[str, EndpointMark, str, EndpointMark]] = []
        seen: set[tuple[str, str]] = set()
        for raw_left, raw_left_mark, raw_right, raw_right_mark in endpoint_edges:
            if raw_left not in index or raw_right not in index:
                raise ValueError("PAG endpoint references an unknown schema variable.")
            if raw_left == raw_right:
                raise ValueError("PAG self-edges are invalid.")
            left_mark = EndpointMark(raw_left_mark)
            right_mark = EndpointMark(raw_right_mark)
            if index[raw_left] < index[raw_right]:
                edge = (raw_left, left_mark, raw_right, right_mark)
            else:
                edge = (raw_right, right_mark, raw_left, left_mark)
            pair = (edge[0], edge[2])
            if pair in seen:
                raise ValueError("PAG has more than one endpoint edge for a node pair.")
            seen.add(pair)
            canonical.append(edge)
        canonical_tuple = tuple(
            sorted(canonical, key=lambda edge: (index[edge[0]], index[edge[2]]))
        )
        definite_directed = tuple(
            (left, right)
            if left_mark is EndpointMark.TAIL and right_mark is EndpointMark.ARROW
            else (right, left)
            for left, left_mark, right, right_mark in canonical_tuple
            if {left_mark, right_mark} == {EndpointMark.TAIL, EndpointMark.ARROW}
        )
        _topological_order(schema.names, definite_directed)
        object.__setattr__(self, "schema", schema)
        object.__setattr__(self, "endpoint_edges", canonical_tuple)
        object.__setattr__(self, "provenance_id", provenance)
        object.__setattr__(
            self,
            "graph_id",
            canonical_fingerprint(
                {
                    "kind": "pag",
                    "schema_id": schema.schema_id,
                    "endpoint_edges": [
                        (left, left_mark.value, right, right_mark.value)
                        for left, left_mark, right, right_mark in canonical_tuple
                    ],
                }
            ),
        )


class _MixedGraphView:
    def __init__(
        self,
        *,
        names: tuple[str, ...],
        directed: tuple[DirectedEdge, ...],
        bidirected: tuple[SymmetricEdge, ...],
        undirected: tuple[SymmetricEdge, ...],
    ) -> None:
        self.names = names
        self.directed = directed
        self.bidirected = bidirected
        self.undirected = undirected
        name_to_index = {name: position for position, name in enumerate(names)}
        self.name_to_index = name_to_index
        skeleton_set = _skeleton(
            directed,
            bidirected,
            undirected,
            names,
            name_to_index=name_to_index,
        )
        self.skeleton: frozenset[SymmetricEdge] = frozenset(skeleton_set)
        adjacency: dict[str, set[str]] = {name: set() for name in names}
        for first, second in skeleton_set:
            adjacency[first].add(second)
            adjacency[second].add(first)
        self.sorted_adjacency: dict[str, tuple[str, ...]] = {
            name: tuple(sorted(neighbors, reverse=True))
            for name, neighbors in adjacency.items()
        }
        edge_marks: dict[tuple[str, str], EndpointMark] = {}
        for left, right in undirected:
            edge_marks[(left, right)] = EndpointMark.TAIL
            edge_marks[(right, left)] = EndpointMark.TAIL
        for left, right in bidirected:
            edge_marks[(left, right)] = EndpointMark.ARROW
            edge_marks[(right, left)] = EndpointMark.ARROW
        for source, target in directed:
            edge_marks[(target, source)] = EndpointMark.TAIL
        for source, target in directed:
            edge_marks[(source, target)] = EndpointMark.ARROW
        self.edge_marks = edge_marks
        self.ancestors: dict[str, frozenset[str]] = {
            node: frozenset(anc) for node, anc in _ancestor_map(names, directed).items()
        }


def _mixed_graph_view_bytes(view: _MixedGraphView, /) -> int:
    return (
        logical_table_bytes(view.names)
        + logical_table_bytes(view.directed)
        + logical_table_bytes(view.bidirected)
        + logical_table_bytes(view.undirected)
        + sum(
            logical_table_bytes(neighbors) for neighbors in view.sorted_adjacency.values()
        )
        + sum(
            sum(logical_table_bytes(item) for item in anc)
            for anc in view.ancestors.values()
        )
    )


@host_table_cache(
    max_entries=256,
    max_bytes=4 * 1024 * 1024,
    weight=_mixed_graph_view_bytes,
)
def _mixed_graph_view(
    names: tuple[str, ...],
    directed: tuple[DirectedEdge, ...],
    bidirected: tuple[SymmetricEdge, ...],
    undirected: tuple[SymmetricEdge, ...],
    /,
) -> _MixedGraphView:
    return _MixedGraphView(
        names=names,
        directed=directed,
        bidirected=bidirected,
        undirected=undirected,
    )


def ancestors(
    graph: CausalDAG | CausalADMG | CausalMAG,
    nodes: Iterable[str],
    /,
) -> tuple[str, ...]:
    requested = _canonical_nodes(graph.schema, nodes)
    mapping = _mixed_graph_view(
        graph.schema.names, graph.directed_edges, (), ()
    ).ancestors
    result = set(requested)
    for node in requested:
        result.update(mapping[node])
    return tuple(name for name in graph.schema.names if name in result)


def descendants(
    graph: CausalDAG | CausalADMG | CausalMAG,
    nodes: Iterable[str],
    /,
) -> tuple[str, ...]:
    requested = _canonical_nodes(graph.schema, nodes)
    result = set(requested)
    queue = deque(requested)
    children = _children_map(graph.schema.names, graph.directed_edges)
    while queue:
        node = queue.popleft()
        for child in children[node]:
            if child not in result:
                result.add(child)
                queue.append(child)
    return tuple(name for name in graph.schema.names if name in result)


def d_separated(
    graph: CausalDAG,
    left: Iterable[str],
    right: Iterable[str],
    conditioned: Iterable[str] = (),
    *,
    maximum_paths: int = 100_000,
) -> SeparationResult:
    return _separation(
        _mixed_graph_view(graph.schema.names, graph.directed_edges, (), ()),
        schema=graph.schema,
        left=left,
        right=right,
        conditioned=conditioned,
        maximum_paths=maximum_paths,
    )


def m_separated(
    graph: CausalADMG | CausalMAG,
    left: Iterable[str],
    right: Iterable[str],
    conditioned: Iterable[str] = (),
    *,
    maximum_paths: int = 100_000,
) -> SeparationResult:
    return _separation(
        _mixed_graph_view(
            graph.schema.names,
            graph.directed_edges,
            graph.bidirected_edges,
            graph.undirected_edges if isinstance(graph, CausalMAG) else (),
        ),
        schema=graph.schema,
        left=left,
        right=right,
        conditioned=conditioned,
        maximum_paths=maximum_paths,
    )


def latent_project(
    graph: CausalDAG,
    observed: Iterable[str] | None = None,
) -> CausalADMG:
    """Project explicit latent vertices from a DAG into an observed ADMG."""
    observed_names = (
        tuple(
            variable.name
            for variable in graph.schema.variables
            if variable.observability is not VariableObservability.LATENT
        )
        if observed is None
        else _canonical_nodes(graph.schema, observed)
    )
    if not observed_names:
        raise ValueError("Latent projection requires observed vertices.")
    observed_set = set(observed_names)
    variables = tuple(graph.schema.variable(name) for name in observed_names)
    projected_schema = CausalSchema(variables)
    children = _children_map(graph.schema.names, graph.directed_edges)
    directed: set[DirectedEdge] = set()
    for source in observed_names:
        queue = deque(children[source])
        visited: set[str] = set()
        while queue:
            node = queue.popleft()
            if node in visited:
                continue
            visited.add(node)
            if node in observed_set:
                if node != source:
                    directed.add((source, node))
                continue
            queue.extend(children[node])
    bidirected: set[SymmetricEdge] = set()
    latent_names = set(graph.schema.names) - observed_set
    index = {name: position for position, name in enumerate(observed_names)}
    for latent in latent_names:
        reachable: set[str] = set()
        queue = deque(children[latent])
        visited: set[str] = set()
        while queue:
            node = queue.popleft()
            if node in visited:
                continue
            visited.add(node)
            if node in observed_set:
                reachable.add(node)
                continue
            queue.extend(children[node])
        for left, right in itertools.combinations(
            sorted(reachable, key=lambda name: index[name]), 2
        ):
            bidirected.add((left, right))
    return CausalADMG(
        schema=projected_schema,
        directed_edges=directed,
        bidirected_edges=bidirected,
    )


def intervene_graph(
    graph: CausalDAG | CausalADMG,
    targets: Iterable[str],
) -> CausalDAG | CausalADMG:
    """Return perfect-intervention graph surgery for atomic/external regimes."""
    canonical_targets = set(_canonical_nodes(graph.schema, targets))
    directed = tuple(
        edge for edge in graph.directed_edges if edge[1] not in canonical_targets
    )
    if isinstance(graph, CausalDAG):
        return CausalDAG(schema=graph.schema, directed_edges=directed)
    bidirected = tuple(
        edge
        for edge in graph.bidirected_edges
        if edge[0] not in canonical_targets and edge[1] not in canonical_targets
    )
    return CausalADMG(
        schema=graph.schema,
        directed_edges=directed,
        bidirected_edges=bidirected,
    )


def verified_cpdag(
    graph: CausalPDAG,
    *,
    maximum_extensions: int = 65_536,
) -> CausalCPDAG | None:
    """Return a completed equivalence-class graph or ``None`` without repair."""
    extensions, complete = _consistent_extensions(
        graph,
        maximum_extensions=maximum_extensions,
    )
    if not complete or not extensions:
        return None
    directed, undirected = _complete_from_extensions(extensions)
    if directed != graph.directed_edges or undirected != graph.undirected_edges:
        return None
    return CausalCPDAG(
        schema=graph.schema,
        directed_edges=directed,
        undirected_edges=undirected,
        maximum_extensions=maximum_extensions,
    )


def complete_dag_equivalence_class(
    graph: CausalDAG,
    *,
    maximum_extensions: int = 65_536,
) -> CausalCPDAG:
    index = {name: position for position, name in enumerate(graph.schema.names)}
    skeleton = _skeleton(
        graph.directed_edges, (), (), graph.schema.names, name_to_index=index
    )
    v_structures = _v_structures(graph.schema.names, graph.directed_edges)
    directed: set[DirectedEdge] = set()
    for left, collider, right in v_structures:
        directed.add((left, collider))
        directed.add((right, collider))
    directed_pairs = {
        _canonical_pair_indexed(left, right, index) for left, right in directed
    }
    undirected = {edge for edge in skeleton if edge not in directed_pairs}
    # Constructor computes all consistent extensions and exact completion.
    candidate = CausalPDAG(
        schema=graph.schema,
        directed_edges=directed,
        undirected_edges=undirected,
    )
    extensions, complete = _consistent_extensions(
        candidate,
        maximum_extensions=maximum_extensions,
    )
    if not complete:
        raise ValueError("DAG equivalence completion exceeded maximum_extensions.")
    completed_directed, completed_undirected = _complete_from_extensions(extensions)
    return CausalCPDAG(
        schema=graph.schema,
        directed_edges=completed_directed,
        undirected_edges=completed_undirected,
        maximum_extensions=maximum_extensions,
    )


def _canonical_directed(
    schema: CausalSchema,
    edges: Iterable[DirectedEdge],
) -> tuple[DirectedEdge, ...]:
    index = {name: position for position, name in enumerate(schema.names)}
    canonical: set[DirectedEdge] = set()
    for source, target in edges:
        if source not in index or target not in index:
            raise ValueError("Directed edge references an unknown schema variable.")
        if source == target:
            raise ValueError("Causal self-edges are invalid.")
        if (target, source) in canonical:
            raise ValueError("Opposing directed edges are invalid in an acyclic graph.")
        canonical.add((source, target))
    return tuple(sorted(canonical, key=lambda edge: (index[edge[0]], index[edge[1]])))


def _canonical_pair_indexed(
    left: str, right: str, index: Mapping[str, int]
) -> SymmetricEdge:
    return (left, right) if index[left] < index[right] else (right, left)


def _canonical_pair(left: str, right: str, names: Sequence[str]) -> SymmetricEdge:
    index = {name: position for position, name in enumerate(names)}
    return _canonical_pair_indexed(left, right, index)


def _canonical_symmetric(
    schema: CausalSchema,
    edges: Iterable[SymmetricEdge],
) -> tuple[SymmetricEdge, ...]:
    index = {name: position for position, name in enumerate(schema.names)}
    canonical: set[SymmetricEdge] = set()
    for left, right in edges:
        if left not in index or right not in index:
            raise ValueError("Mixed edge references an unknown schema variable.")
        if left == right:
            raise ValueError("Causal self-edges are invalid.")
        canonical.add((left, right) if index[left] < index[right] else (right, left))
    return tuple(sorted(canonical, key=lambda edge: (index[edge[0]], index[edge[1]])))


def _canonical_nodes_indexed(
    name_to_index: Mapping[str, int],
    nodes: Iterable[str],
) -> tuple[str, ...]:
    requested = set(nodes)
    unknown = [name for name in requested if name not in name_to_index]
    if unknown:
        raise ValueError(f"Unknown causal variables: {sorted(unknown)}.")
    if len(requested) <= 1:
        return tuple(requested)
    return tuple(sorted(requested, key=name_to_index.__getitem__))


def _canonical_nodes(schema: CausalSchema, nodes: Iterable[str]) -> tuple[str, ...]:
    requested = set(nodes)
    unknown = requested - set(schema.names)
    if unknown:
        raise ValueError(f"Unknown causal variables: {sorted(unknown)}.")
    return tuple(name for name in schema.names if name in requested)


def _validate_single_mixed_edge(
    names: Sequence[str],
    directed: Sequence[DirectedEdge],
    bidirected: Sequence[SymmetricEdge],
    undirected: Sequence[SymmetricEdge],
) -> None:
    index = {name: position for position, name in enumerate(names)}
    directed_pairs = {
        _canonical_pair_indexed(left, right, index) for left, right in directed
    }
    bidirected_set = set(bidirected)
    undirected_set = set(undirected)
    if (
        directed_pairs & bidirected_set
        or directed_pairs & undirected_set
        or bidirected_set & undirected_set
    ):
        raise ValueError("This graph kind permits only one edge type per node pair.")


def _topological_order(
    names: Sequence[str],
    directed: Sequence[DirectedEdge],
) -> tuple[str, ...]:
    index = {name: position for position, name in enumerate(names)}
    n_nodes = len(names)
    indegree = [0] * n_nodes
    children: list[list[int]] = [[] for _ in range(n_nodes)]
    for source, target in directed:
        target_idx = index[target]
        indegree[target_idx] += 1
        children[index[source]].append(target_idx)
    heap = [pos for pos in range(n_nodes) if indegree[pos] == 0]
    order: list[str] = []
    while heap:
        node_idx = heapq.heappop(heap)
        order.append(names[node_idx])
        for child_idx in children[node_idx]:
            indegree[child_idx] -= 1
            if indegree[child_idx] == 0:
                heapq.heappush(heap, child_idx)
    if len(order) != n_nodes:
        raise ValueError("Directed causal edges must be acyclic.")
    return tuple(order)


def _children_map(
    names: Sequence[str],
    directed: Sequence[DirectedEdge],
) -> dict[str, tuple[str, ...]]:
    index = {name: position for position, name in enumerate(names)}
    result: dict[str, list[str]] = {name: [] for name in names}
    for source, target in directed:
        result[source].append(target)
    return {
        name: tuple(sorted(children, key=lambda child: index[child]))
        for name, children in result.items()
    }


def _ancestor_map(
    names: Sequence[str],
    directed: Sequence[DirectedEdge],
) -> dict[str, set[str]]:
    parents: dict[str, set[str]] = {name: set() for name in names}
    for source, target in directed:
        parents[target].add(source)
    result: dict[str, set[str]] = {name: set() for name in names}
    for name in names:
        queue = deque(parents[name])
        while queue:
            parent = queue.popleft()
            if parent in result[name]:
                continue
            result[name].add(parent)
            queue.extend(parents[parent])
    return result


def _skeleton(
    directed: Sequence[DirectedEdge],
    bidirected: Sequence[SymmetricEdge],
    undirected: Sequence[SymmetricEdge],
    names: Sequence[str] | None = None,
    *,
    name_to_index: Mapping[str, int] | None = None,
) -> set[SymmetricEdge]:
    if name_to_index is None:
        if names is None:
            names = tuple(dict.fromkeys(node for edge in directed for node in edge))
            names += tuple(
                node for edge in bidirected for node in edge if node not in names
            )
            names += tuple(
                node for edge in undirected for node in edge if node not in names
            )
        index: Mapping[str, int] = {name: position for position, name in enumerate(names)}
    else:
        index = name_to_index
    result = {_canonical_pair_indexed(left, right, index) for left, right in directed}
    result.update(
        _canonical_pair_indexed(left, right, index) for left, right in bidirected
    )
    result.update(
        _canonical_pair_indexed(left, right, index) for left, right in undirected
    )
    return result


def _edge_mark_at(graph: _MixedGraphView, previous: str, node: str) -> EndpointMark:
    mark = graph.edge_marks.get((previous, node))
    if mark is None:
        raise ValueError("Path contains a nonexistent edge.")
    return mark


def _separation(
    graph: _MixedGraphView,
    *,
    schema: CausalSchema,
    left: Iterable[str],
    right: Iterable[str],
    conditioned: Iterable[str],
    maximum_paths: int,
) -> SeparationResult:
    name_to_index = (
        graph.name_to_index
        if graph.names == schema.names
        else {name: position for position, name in enumerate(schema.names)}
    )
    canonical_left = _canonical_nodes_indexed(name_to_index, left)
    canonical_right = _canonical_nodes_indexed(name_to_index, right)
    canonical_conditioned = _canonical_nodes_indexed(name_to_index, conditioned)
    if not canonical_left or not canonical_right:
        raise ValueError("Separation queries need non-empty left and right sets.")
    left_set = set(canonical_left)
    right_set = set(canonical_right)
    conditioned_set = set(canonical_conditioned)
    if left_set & right_set:
        raise ValueError("Separation query endpoints must be disjoint.")
    if (left_set | right_set) & conditioned_set:
        raise ValueError("Conditioned variables cannot be separation endpoints.")
    if maximum_paths < 1:
        raise ValueError("maximum_paths must be positive.")
    sorted_adjacency = graph.sorted_adjacency
    edge_marks = graph.edge_marks
    ancestors_of_conditioned = set(canonical_conditioned)
    ancestor_map = graph.ancestors
    for node in canonical_conditioned:
        ancestors_of_conditioned.update(ancestor_map[node])
    explored = 0
    for source in canonical_left:
        stack: list[tuple[str, tuple[str, ...], frozenset[str]]] = [
            (source, (source,), frozenset((source,)))
        ]
        while stack:
            node, path, path_set = stack.pop()
            if node in right_set:
                payload = {
                    "status": SeparationStatus.CONNECTED.value,
                    "left": canonical_left,
                    "right": canonical_right,
                    "conditioned": canonical_conditioned,
                    "active_path": path,
                    "explored_paths": explored,
                }
                return SeparationResult(
                    status=SeparationStatus.CONNECTED,
                    left=canonical_left,
                    right=canonical_right,
                    conditioned=canonical_conditioned,
                    active_path=path,
                    explored_paths=explored,
                    result_id=canonical_fingerprint(payload),
                )
            has_previous = len(path) >= 2
            prev_is_arrow = (
                edge_marks[(path[-2], node)] is EndpointMark.ARROW
                if has_previous
                else False
            )
            node_is_conditioned = node in conditioned_set
            node_in_anc_conditioned = node in ancestors_of_conditioned
            for neighbor in sorted_adjacency[node]:
                if neighbor in path_set:
                    continue
                explored += 1
                if explored > maximum_paths:
                    payload = {
                        "status": SeparationStatus.RESOURCE_EXHAUSTED.value,
                        "left": canonical_left,
                        "right": canonical_right,
                        "conditioned": canonical_conditioned,
                        "active_path": (),
                        "explored_paths": explored,
                    }
                    return SeparationResult(
                        status=SeparationStatus.RESOURCE_EXHAUSTED,
                        left=canonical_left,
                        right=canonical_right,
                        conditioned=canonical_conditioned,
                        active_path=(),
                        explored_paths=explored,
                        result_id=canonical_fingerprint(payload),
                    )
                if has_previous:
                    collider = (
                        prev_is_arrow
                        and edge_marks[(neighbor, node)] is EndpointMark.ARROW
                    )
                    if collider:
                        if not node_in_anc_conditioned:
                            continue
                    elif node_is_conditioned:
                        continue
                stack.append((neighbor, path + (neighbor,), path_set | {neighbor}))
    payload = {
        "status": SeparationStatus.SEPARATED.value,
        "left": canonical_left,
        "right": canonical_right,
        "conditioned": canonical_conditioned,
        "active_path": (),
        "explored_paths": explored,
    }
    return SeparationResult(
        status=SeparationStatus.SEPARATED,
        left=canonical_left,
        right=canonical_right,
        conditioned=canonical_conditioned,
        active_path=(),
        explored_paths=explored,
        result_id=canonical_fingerprint(payload),
    )


def _verify_maximality(
    graph: _MixedGraphView,
    *,
    schema: CausalSchema,
    maximum_subsets: int,
) -> tuple[bool, bool]:
    skeleton = graph.skeleton
    name_to_index = graph.name_to_index
    tested = 0
    for left_index, left in enumerate(graph.names):
        for right in graph.names[left_index + 1 :]:
            if _canonical_pair_indexed(left, right, name_to_index) in skeleton:
                continue
            candidates = [node for node in graph.names if node != left and node != right]
            found = False
            for size in range(len(candidates) + 1):
                for conditioned in itertools.combinations(candidates, size):
                    tested += 1
                    if tested > maximum_subsets:
                        return False, False
                    result = _separation(
                        graph,
                        schema=schema,
                        left=(left,),
                        right=(right,),
                        conditioned=conditioned,
                        maximum_paths=maximum_subsets,
                    )
                    if result.status is SeparationStatus.RESOURCE_EXHAUSTED:
                        return False, False
                    if result.status is SeparationStatus.SEPARATED:
                        found = True
                        break
                if found:
                    break
            if not found:
                return True, False
    return True, True


def _v_structures(
    names: Sequence[str],
    directed: Sequence[DirectedEdge],
) -> set[tuple[str, str, str]]:
    index = {name: position for position, name in enumerate(names)}
    parents: dict[str, list[str]] = {name: [] for name in names}
    skeleton = _skeleton(directed, (), (), names, name_to_index=index)
    for source, target in directed:
        parents[target].append(source)
    result: set[tuple[str, str, str]] = set()
    for collider, incoming in parents.items():
        for left, right in itertools.combinations(
            sorted(incoming, key=index.__getitem__), 2
        ):
            if _canonical_pair_indexed(left, right, index) not in skeleton:
                result.add((left, collider, right))
    return result


def _is_acyclic(names: Sequence[str], directed: Sequence[DirectedEdge]) -> bool:
    indegree = {name: 0 for name in names}
    children = {name: [] for name in names}
    for source, target in directed:
        if source == target or source not in indegree or target not in indegree:
            return False
        indegree[target] += 1
        children[source].append(target)
    queue = deque(name for name in names if indegree[name] == 0)
    visited = 0
    while queue:
        node = queue.popleft()
        visited += 1
        for child in children[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    return visited == len(names)


def _consistent_extensions(
    graph: CausalPDAG,
    *,
    maximum_extensions: int,
) -> tuple[tuple[CausalDAG, ...], bool]:
    if maximum_extensions < 1:
        raise ValueError("maximum_extensions must be positive.")
    reference_colliders = _v_structures(graph.schema.names, graph.directed_edges)
    extensions: list[CausalDAG] = []
    attempted = 0
    for orientations in itertools.product((0, 1), repeat=len(graph.undirected_edges)):
        attempted += 1
        if attempted > maximum_extensions:
            return tuple(extensions), False
        directed = list(graph.directed_edges)
        for orientation, (left, right) in zip(
            orientations,
            graph.undirected_edges,
            strict=True,
        ):
            directed.append((left, right) if orientation == 0 else (right, left))
        canonical_directed = tuple(directed)
        if not _is_acyclic(graph.schema.names, canonical_directed):
            continue
        try_graph = CausalDAG(schema=graph.schema, directed_edges=canonical_directed)
        if (
            _v_structures(graph.schema.names, try_graph.directed_edges)
            == reference_colliders
        ):
            extensions.append(try_graph)
    return tuple(extensions), True


def _complete_from_extensions(
    extensions: Sequence[CausalDAG],
) -> tuple[tuple[DirectedEdge, ...], tuple[SymmetricEdge, ...]]:
    if not extensions:
        raise ValueError("At least one DAG extension is required.")
    schema = extensions[0].schema
    index = {name: position for position, name in enumerate(schema.names)}
    skeleton = _skeleton(
        extensions[0].directed_edges, (), (), schema.names, name_to_index=index
    )
    extension_edges = [frozenset(graph.directed_edges) for graph in extensions]
    directed: set[DirectedEdge] = set()
    undirected: set[SymmetricEdge] = set()
    for left, right in skeleton:
        orientations = {
            (left, right) if (left, right) in edge_set else (right, left)
            for edge_set in extension_edges
        }
        if len(orientations) == 1:
            directed.add(next(iter(orientations)))
        else:
            undirected.add((left, right))
    return (
        tuple(sorted(directed, key=lambda edge: (index[edge[0]], index[edge[1]]))),
        tuple(sorted(undirected, key=lambda edge: (index[edge[0]], index[edge[1]]))),
    )


__all__ = [
    "CausalADMG",
    "CausalCPDAG",
    "CausalDAG",
    "CausalMAG",
    "CausalPAG",
    "CausalPDAG",
    "EndpointMark",
    "GraphValidationStatus",
    "SeparationResult",
    "SeparationStatus",
    "ancestors",
    "complete_dag_equivalence_class",
    "d_separated",
    "descendants",
    "intervene_graph",
    "latent_project",
    "m_separated",
    "verified_cpdag",
]
