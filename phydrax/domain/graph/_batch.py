#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from collections.abc import Iterator, Mapping

import phydrax.axes as cx
from phydrax.typing import PyTree

from ..._frozendict import frozendict
from ..._strict import StrictModule
from ...graph._ir import GraphIR
from .._structure import _validate_reserved_axes, Points, SampleLayout
from ._components import GraphComponentKind


GRAPH_ENTITY_INDEX_KEY = "__phydrax_graph_entity_index__"
GRAPH_GRAPH_INDEX_KEY = "__phydrax_graph_index__"


class GraphBatch(StrictModule, Mapping[str, PyTree[cx.AxisArray]]):  # ty: ignore[incompatible-method-override]
    """A sampled graph-domain batch with topology and named graph axes.

    `GraphBatch` mirrors `PointBatch` for finite graph supports while carrying the
    `GraphIR` topology required by graph operators and message-passing models. The
    selected graph entity axis is still represented as a normal Phydrax sampling
    axis in `structure`, so ordinary `DomainFunction` evaluation, broadcasting,
    and reductions can operate on node/edge/global fields. Additional reserved
    fields carry entity, graph, dataset, and trajectory indices for constraints
    that need to align sampled predictions with fixed graph data.
    """

    points: Points
    structure: SampleLayout
    graph: GraphIR
    graph_label: str
    component_kind: GraphComponentKind

    def __init__(
        self,
        *,
        points: Points | Mapping[str, PyTree[cx.AxisArray]],
        structure: SampleLayout,
        graph: GraphIR,
        graph_label: str,
        component_kind: GraphComponentKind,
    ) -> None:
        if structure.axis_names is None:
            raise ValueError(
                "GraphBatch requires a canonicalized SampleLayout (axis_names set)."
            )
        _validate_reserved_axes(
            frozendict(points), allowed_axes=frozenset(structure.axis_names)
        )
        self.points = frozendict(points)
        self.structure = structure
        self.graph = graph
        self.graph_label = str(graph_label)
        self.component_kind = component_kind

    def __getitem__(self, key: str) -> PyTree[cx.AxisArray]:
        return self.points[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.points)

    def __len__(self) -> int:
        return len(self.points)


__all__ = [
    "GRAPH_ENTITY_INDEX_KEY",
    "GRAPH_GRAPH_INDEX_KEY",
    "GraphBatch",
]
