#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Issue wall association rows from proved exact root-chart containment."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, cast, TYPE_CHECKING

import numpy as np

from ..discretization import CellGeometrySpec, CellMesh
from ..discretization._cell_geometry_transition_types import _geometry_map_expressions
from ..discretization._coordinate_enclosure import evaluate_expression
from ..discretization._exact_algebraic_geometry import (
    coefficient_rounding_error,
    ExactScalar,
)
from ..discretization._reference_cell import reference_cell_topology
from ..geometry._domain_boundary import MeshingDomainBoundarySource
from ..geometry._meshing_domain import MeshingDomain, PatchCurveUse, PatchPoleUse
from ..geometry._rational import fraction_endpoint
from ..geometry._source_boundary_records import (
    SourceBoundaryChartWitness,
    SourceBoundaryQuery,
)
from ..geometry.brep._projection import NativeBRepProjection
from ..linalg._hermitian_spectral import fraction_sqrt_interval
from ._association import (
    AssociationPropagationPolicy,
    GeometryAssociation,
    GeometryAssociationKind,
    GeometryAssociationProvenance,
    GeometrySourceEntityRole,
    source_boundary_association_piece_rows,
    SourceBoundaryTargetPieceRow,
)
from ._layer_curving_records import _barycentric_3d, _prepare_barycentric_solver_3d
from ._topology_edit import entity_keys


if TYPE_CHECKING:
    from ..geometry._surface_source_support import SurfaceSourceCharts
    from ._layer_wall_source_replay import _WallAuthority, _WallChartRow
    from .providers._native_sources import NativeLayerCoreSource

type _RegionSides = tuple[str | None, str | None]
type _Representative = tuple[np.ndarray, Fraction]
type _VertexClass = tuple[int, int, object, int | None]
type _EdgeClass = tuple[
    int,
    int,
    Fraction | None,
    Fraction | None,
    tuple[ExactScalar, ExactScalar] | None,
    int | None,
]
type _FaceBankEntry = tuple[
    int,
    int,
    int,
    int,
    tuple[int, ...],
    tuple[tuple[Fraction, ...], ...],
    tuple[tuple[Fraction, ...], ...],
]

_ROLES = (
    GeometrySourceEntityRole.VERTEX,
    GeometrySourceEntityRole.EDGE,
    GeometrySourceEntityRole.FACET,
)


def _class_residuals(
    domain: MeshingDomain,
    points: Sequence[_Representative],
    classes: Sequence[tuple[int, int]],
    query_cache: dict[tuple[int, int], SourceBoundaryQuery],
    resolution: int,
    projection: NativeBRepProjection | None,
    /,
) -> np.ndarray:
    """Evaluate certified distance bounds only on already selected source strata."""
    from ..geometry.brep._projection_contracts import BRepProjectionStatus
    from .providers._native_surface import _domain_curve_source_query

    result = np.empty((len(points),), dtype=np.float64)
    rounded_points = np.asarray([value[0] for value in points], dtype=np.float64)
    groups: dict[tuple[int, int], list[int]] = {}
    for row, (dimension, source_row) in enumerate(classes):
        groups.setdefault((dimension, source_row), []).append(row)
    curve_scope_ids = (
        {
            key: int(identifier)
            for key, identifier in zip(
                domain.scope_entity_key_banks[1], domain.scope_entity_ids(1), strict=True
            )
        }
        if projection is None and any(dimension == 1 for dimension, _ in groups)
        else {}
    )
    for (dimension, source_row), rows in groups.items():
        if projection is not None:
            projected = projection.project(
                rounded_points[rows],
                np.full(len(rows), dimension, dtype=np.int8),
                np.full(
                    len(rows),
                    domain.source_indices[dimension][source_row],
                    dtype=np.int64,
                ),
                occurrence_paths=(
                    tuple(domain.source_occurrences[dimension][source_row]),
                )
                * len(rows),
            )
            upper = np.asarray(projected.residuals, dtype=np.float64)
            status = np.asarray(projected.status, dtype=np.int8)
            if (
                upper.shape != (len(rows),)
                or not np.all(np.isfinite(upper))
                or not np.all(
                    np.isin(
                        status, (BRepProjectionStatus.UNIQUE, BRepProjectionStatus.SEAM)
                    )
                )
            ):
                raise ValueError(
                    "Wall strata lack a resolved class-bound source projection."
                )
            result[rows] = [
                fraction_endpoint(
                    Fraction.from_float(float(value)) + points[row][1], upper=True
                )
                for row, value in zip(rows, upper, strict=True)
            ]
            continue
        key = (dimension, source_row)
        query = query_cache.get(key)
        if query is None:
            if dimension == 1:
                source_key = (
                    domain.entity_id(1, source_row),
                    tuple(domain.source_occurrences[1][source_row]),
                )
                scope_id = curve_scope_ids.get(source_key)
                if scope_id is None:
                    raise ValueError(
                        "A source curve has no occurrence-qualified scope identity."
                    )
                query = _domain_curve_source_query(
                    domain, np.asarray([scope_id], dtype=np.int64)
                )
            elif dimension == 2:
                query = MeshingDomainBoundarySource(
                    domain, (source_row,), resolution=resolution
                )
            else:
                raise ValueError(
                    "A new wall entity must belong to a source curve or patch."
                )
            query_cache[key] = query
        distance = query.boundary_distance(rounded_points[rows])
        upper = np.asarray(distance.upper, dtype=np.float64)
        if (
            distance.semantics != "certified"
            or upper.shape != (len(rows),)
            or not np.all(np.isfinite(upper))
        ):
            raise ValueError(
                "Wall strata require certified class-bound source distances."
            )
        result[rows] = [
            fraction_endpoint(
                Fraction.from_float(float(value)) + points[row][1], upper=True
            )
            for row, value in zip(rows, upper, strict=True)
        ]
    return result


def _require_sides(
    side: _RegionSides, possibilities: Iterable[_RegionSides], /
) -> _RegionSides:
    if side != (None, None) and not any(
        all(value is None or value == allowed[index] for index, value in enumerate(side))
        for allowed in possibilities
    ):
        raise ValueError("Authored wall metadata changes its source material sides.")
    return side


def _merge_sides(first: _RegionSides, second: _RegionSides, /) -> _RegionSides:
    result: list[str | None] = []
    for left, right in zip(first, second, strict=True):
        if left is not None and right is not None and left != right:
            raise ValueError("Wall source rows have conflicting material-side metadata.")
        result.append(left if left is not None else right)
    return result[0], result[1]


def _canonical_cycle(values: tuple[int, ...], /) -> tuple[int, ...]:
    start = values.index(min(values))
    return values[start:] + values[:start]


@dataclass(slots=True)
class _WallRecordContext:
    """Prepared lookup tables and geometric helpers shared across wall strata."""

    source: NativeLayerCoreSource
    mesh: CellMesh
    witness: SourceBoundaryChartWitness
    wall: _WallAuthority
    charts: SurfaceSourceCharts
    parent: GeometryAssociation
    domain: MeshingDomain
    root: CellMesh
    policy: AssociationPropagationPolicy | None
    query_cache: dict[tuple[int, int], SourceBoundaryQuery]
    root_ids: np.ndarray
    root_cells: dict[int, tuple[int, ...]]
    root_edges: dict[frozenset[int], int]
    parent_rows: dict[int, int]
    parent_parameters: np.ndarray
    parent_residuals: np.ndarray
    curve_rows: dict[int, tuple[GeometryAssociation, int]]
    root_face_rows: dict[int, tuple[GeometryAssociation, int]]
    geometry_maps: Any
    cell_kinds: dict[int, str]
    witness_rows: dict[tuple[int, int], list[int]]
    chart_rows_by_id: dict[int, int]
    curve_vertex_sides: dict[tuple[int, int], _RegionSides]
    curve_vertex_possibilities: dict[tuple[int, int], set[_RegionSides]]

    def reference_position(
        self, cell_id: int, local_face: int, positions: tuple[int, ...], /
    ) -> tuple[Fraction, Fraction, Fraction]:
        topology = reference_cell_topology(self.cell_kinds[int(cell_id)])
        slots = topology.entities[2][int(local_face)]
        chosen = tuple(slots[position] for position in positions)
        coordinates = tuple(
            sum(
                (Fraction(float(topology.vertices[slot][axis])) for slot in chosen),
                Fraction(0),
            )
            / len(chosen)
            for axis in range(3)
        )
        return coordinates[0], coordinates[1], coordinates[2]

    def representative(
        self, cell_id: int, local_face: int, positions: tuple[int, ...], /
    ) -> _Representative:
        reference = self.reference_position(cell_id, local_face, positions)
        exact = tuple(
            evaluate_expression(expression, reference)
            for expression in self.geometry_maps.expressions(int(cell_id))
        )
        rounded = np.asarray([float(value) for value in exact], dtype=np.float64)
        if not np.all(np.isfinite(rounded)):
            raise ValueError("Wall target representative is not finite.")
        error = fraction_sqrt_interval(
            sum(
                (
                    coefficient_rounding_error(value, float(shadow)) ** 2
                    for value, shadow in zip(exact, rounded, strict=True)
                ),
                Fraction(0),
            )
        )[1]
        return rounded, error

    def source_uv(
        self,
        cell_id: int,
        face_id: int,
        reference: tuple[Fraction, Fraction, Fraction],
        /,
    ) -> tuple[ExactScalar, ExactScalar]:
        values: set[tuple[ExactScalar, ExactScalar]] = set()
        for index in self.witness_rows.get((int(cell_id), int(face_id)), ()):
            target = cast(
                tuple[tuple[Fraction, Fraction, Fraction], ...],
                self.witness.target_reference_chart(index),
            )
            weights = _barycentric_3d(
                reference, target, solver=_prepare_barycentric_solver_3d(target)
            )
            if any(value < 0 for value in weights):
                continue
            source_chart = self.witness.source_parameter_chart(index)
            values.add(
                (
                    sum((weights[i] * source_chart[i][0] for i in range(3)), Fraction(0)),
                    sum((weights[i] * source_chart[i][1] for i in range(3)), Fraction(0)),
                )
            )
        if len(values) != 1:
            raise ValueError(
                "A wall representative lacks one exact source-chart parameter."
            )
        return next(iter(values))

    def contains(self, upper: tuple[Any, ...], lower: tuple[Any, ...], /) -> bool:
        upper_dim, upper_row = upper[:2]
        lower_dim, lower_row = lower[:2]
        if upper_dim == lower_dim:
            return bool(upper_row == lower_row)
        if upper_dim == 1 and lower_dim == 0:
            curve = self.domain.curves[upper_row]
            return lower_row in (curve.start, curve.end)
        if upper_dim != 2:
            return False
        uses = tuple(use for loop in self.domain.patches[upper_row].loops for use in loop)
        if lower_dim == 1:
            return any(
                isinstance(use, PatchCurveUse) and use.curve == lower_row for use in uses
            )
        if lower_dim == 0:
            return any(
                (isinstance(use, PatchPoleUse) and use.corner == lower_row)
                or (
                    isinstance(use, PatchCurveUse)
                    and lower_row
                    in (
                        self.domain.curves[use.curve].start,
                        self.domain.curves[use.curve].end,
                    )
                )
                for use in uses
            )
        return False

    def patch_region_sides(self, patch: int, /) -> _RegionSides:
        result: list[str | None] = [None, None]
        for region_row, region in enumerate(self.domain.regions):
            for region_patch, orientation in region.boundary:
                if region_patch == patch:
                    slot = 0 if orientation > 0 else 1
                    identifier = self.domain.entity_id(3, region_row)
                    if result[slot] not in (None, identifier):
                        raise ValueError(
                            "A source patch has conflicting material-side incidence."
                        )
                    result[slot] = identifier
        return result[0], result[1]

    def root_face_side(self, root_cell: int, patch: int, /) -> _RegionSides:
        source_row = self.root_face_rows.get(int(root_cell))
        if source_row is None:
            raise ValueError("An authored wall face lacks its source association.")
        table, row = source_row
        if (
            table.source_entity_ids[row] != self.domain.entity_id(2, patch)
            or table.source_occurrence_paths[row]
            != tuple(self.domain.source_occurrences[2][patch])
            or table.source_roles[row] is not GeometrySourceEntityRole.FACET
        ):
            raise ValueError("Authored wall face changes its source patch occurrence.")
        return _require_sides(
            table.source_region_sides[row], (self.patch_region_sides(patch),)
        )

    def curve_side_possibilities(
        self, root_edge: int, curve: int, /
    ) -> set[_RegionSides]:
        return {
            self.patch_region_sides(
                int(
                    self.charts.root_patches[
                        self.chart_rows_by_id[int(binding.root_cell_id)]
                    ]
                )
            )
            for binding in self.wall.curve_bindings.get(int(root_edge), ())
            if int(binding.curve_row) == int(curve)
        }

    def curve_sides(self, root_edge: int, curve: int, /) -> _RegionSides:
        source_row = self.curve_rows.get(int(root_edge))
        if source_row is None:
            raise ValueError("An authored wall curve lacks its source association.")
        table, row = source_row
        if (
            table.source_entity_ids[row] != self.domain.entity_id(1, curve)
            or table.source_occurrence_paths[row]
            != tuple(self.domain.source_occurrences[1][curve])
            or table.source_roles[row] is not GeometrySourceEntityRole.EDGE
        ):
            raise ValueError("Authored wall curve changes its source occurrence.")
        possible = self.curve_side_possibilities(root_edge, curve)
        return _require_sides(table.source_region_sides[row], possible)

    def root_curve(
        self,
        root_vertices: tuple[int, ...],
        first_weights: tuple[Fraction, ...],
        second_weights: tuple[Fraction, ...] | None = None,
        /,
    ) -> tuple[int, Fraction, Fraction | None, int] | None:
        candidates: set[tuple[int, Fraction, Fraction | None, int]] = set()
        for index in range(len(root_vertices)):
            positions = (index, (index + 1) % len(root_vertices))
            if any(
                first_weights[other] != 0
                or (second_weights is not None and second_weights[other] != 0)
                for other in range(len(root_vertices))
                if other not in positions
            ):
                continue
            edge_id = self.root_edges.get(
                frozenset(root_vertices[position] for position in positions)
            )
            if edge_id is None:
                continue
            uses = self.wall.curve_bindings.get(edge_id, ())
            if not uses:
                continue
            canonical = self.wall.edge_vertices[edge_id]
            slots = tuple(root_vertices.index(int(vertex)) for vertex in canonical)
            for use in uses:
                first = sum(
                    (first_weights[slots[i]] * use.parameters[i] for i in range(2)),
                    Fraction(0),
                )
                last = (
                    None
                    if second_weights is None
                    else sum(
                        (second_weights[slots[i]] * use.parameters[i] for i in range(2)),
                        Fraction(0),
                    )
                )
                candidates.add((int(use.curve_row), first, last, int(edge_id)))
        if len(candidates) > 1:
            raise ValueError(
                "Exact wall curve uses disagree on source occurrence or parameter."
            )
        return next(iter(candidates)) if candidates else None

    def root_support(
        self,
        root_cell: int,
        root_vertices: tuple[int, ...],
        weights: tuple[Fraction, ...],
        /,
    ) -> tuple[int, int]:
        nonzero = {index for index, value in enumerate(weights) if value != 0}
        if len(nonzero) == 1:
            return 0, int(self.root_ids[root_vertices[next(iter(nonzero))]])
        edges = {
            self.root_edges[
                frozenset(
                    (
                        root_vertices[index],
                        root_vertices[(index + 1) % len(root_vertices)],
                    )
                )
            ]
            for index in range(len(root_vertices))
            if nonzero <= {index, (index + 1) % len(root_vertices)}
            and frozenset(
                (root_vertices[index], root_vertices[(index + 1) % len(root_vertices)])
            )
            in self.root_edges
        }
        if len(edges) > 1:
            raise ValueError("A target wall vertex has ambiguous authored edge support.")
        return (1, next(iter(edges))) if edges else (2, int(root_cell))

    def root_edge_support(
        self,
        root_cell: int,
        root_vertices: tuple[int, ...],
        first: tuple[Fraction, ...],
        last: tuple[Fraction, ...],
        /,
    ) -> tuple[int, int]:
        nonzero = {index for index, value in enumerate(first) if value != 0}
        nonzero.update(index for index, value in enumerate(last) if value != 0)
        edges = {
            self.root_edges[
                frozenset(
                    (
                        root_vertices[index],
                        root_vertices[(index + 1) % len(root_vertices)],
                    )
                )
            ]
            for index in range(len(root_vertices))
            if nonzero <= {index, (index + 1) % len(root_vertices)}
            and frozenset(
                (root_vertices[index], root_vertices[(index + 1) % len(root_vertices)])
            )
            in self.root_edges
        }
        if len(edges) > 1:
            raise ValueError("A target wall edge has ambiguous authored support.")
        return (1, next(iter(edges))) if edges else (2, int(root_cell))


def _build_wall_record_context(
    source: NativeLayerCoreSource,
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    witness: SourceBoundaryChartWitness,
    wall: _WallAuthority,
    /,
) -> _WallRecordContext:
    charts, parent = wall.charts, wall.parent
    domain, root = charts.domain, charts.mesh
    root_ids = np.asarray(root.vertex_global_ids, dtype=np.int64)
    root_cells = {
        int(identifier): tuple(int(value) for value in vertices)
        for block in root.blocks
        for identifier, vertices in zip(block.global_ids, block.vertices, strict=True)
    }
    root_edges = {
        frozenset(int(value) for value in vertices): int(identifier)
        for identifier, vertices in wall.edge_vertices.items()
    }
    parent_rows = {
        int(identifier): row for row, identifier in enumerate(parent.target_global_ids)
    }
    curve_tables = tuple(
        item
        for item in charts.associations
        if item.association_kind is GeometryAssociationKind.CURVE
        and item.target_entity_set_id == root.entity_set(1).entity_set_id
    )
    curve_rows: dict[int, tuple[GeometryAssociation, int]] = {}
    for table in curve_tables:
        if not isinstance(table, GeometryAssociation):
            raise TypeError(
                "Surface source charts require canonical GeometryAssociation values."
            )
        for row, identifier in enumerate(table.target_global_ids):
            if int(identifier) in curve_rows:
                raise ValueError("Root wall curve edge has duplicate source rows.")
            curve_rows[int(identifier)] = (table, row)
    face_tables = tuple(
        item
        for item in charts.associations
        if item.target_entity_set_id == root.entity_set(2).entity_set_id
    )
    root_face_rows: dict[int, tuple[GeometryAssociation, int]] = {}
    for table in face_tables:
        if not isinstance(table, GeometryAssociation):
            raise TypeError(
                "Surface source charts require canonical GeometryAssociation values."
            )
        for row, identifier in enumerate(table.target_global_ids):
            if int(identifier) in root_face_rows:
                raise ValueError("Root wall face has duplicate source rows.")
            root_face_rows[int(identifier)] = (table, row)
    elements, routes, _ = geometry.resolve(mesh)
    geometry_maps = _geometry_map_expressions(mesh, geometry, (elements, routes))
    cell_kinds = {
        int(identifier): block.cell_kind
        for block in mesh.blocks
        for identifier in block.global_ids
    }
    witness_rows: dict[tuple[int, int], list[int]] = {}
    for index, (cell, face) in enumerate(
        zip(witness.cell_global_ids, witness.entity_global_ids, strict=True)
    ):
        witness_rows.setdefault((int(cell), int(face)), []).append(index)
    chart_rows_by_id = {
        int(identifier): row for row, identifier in enumerate(charts.cell_global_ids)
    }
    policy = source.source_wall_association_policy
    if policy is None and source.reference_source is not None:
        policy = source.reference_source.source_wall_association_policy
    ctx = _WallRecordContext(
        source=source,
        mesh=mesh,
        witness=witness,
        wall=wall,
        charts=charts,
        parent=parent,
        domain=domain,
        root=root,
        policy=policy,
        query_cache={},
        root_ids=root_ids,
        root_cells=root_cells,
        root_edges=root_edges,
        parent_rows=parent_rows,
        parent_parameters=np.asarray(parent.parameters, dtype=np.float64),
        parent_residuals=np.asarray(parent.residuals, dtype=np.float64),
        curve_rows=curve_rows,
        root_face_rows=root_face_rows,
        geometry_maps=geometry_maps,
        cell_kinds=cell_kinds,
        witness_rows=witness_rows,
        chart_rows_by_id=chart_rows_by_id,
        curve_vertex_sides={},
        curve_vertex_possibilities={},
    )
    for edge_id, bindings in wall.curve_bindings.items():
        for binding in bindings:
            side = ctx.curve_sides(edge_id, binding.curve_row)
            for vertex, parameter in zip(
                wall.edge_vertices[edge_id], binding.parameters, strict=True
            ):
                if parameter in (0, 1):
                    continue
                key = (int(root_ids[int(vertex)]), int(binding.curve_row))
                possible = ctx.curve_side_possibilities(edge_id, binding.curve_row)
                previous = ctx.curve_vertex_possibilities.get(key)
                ctx.curve_vertex_possibilities[key] = (
                    possible if previous is None else previous & possible
                )
                ctx.curve_vertex_sides[key] = _merge_sides(
                    ctx.curve_vertex_sides.get(key, (None, None)), side
                )
                _require_sides(
                    ctx.curve_vertex_sides[key], ctx.curve_vertex_possibilities[key]
                )
    return ctx


def _collect_vertex_and_face_rows(
    ctx: _WallRecordContext, rows: tuple[_WallChartRow, ...], /
) -> tuple[
    dict[int, _VertexClass],
    dict[int, _RegionSides],
    dict[int, tuple[int, int]],
    dict[int, tuple[int, int, int]],
    dict[int, tuple[int, tuple[str, ...]]],
    dict[int, list[_FaceBankEntry]],
]:
    vertices: dict[int, _VertexClass] = {}
    vertex_sides: dict[int, _RegionSides] = {}
    vertex_possibilities: dict[int, set[_RegionSides]] = {}
    vertex_support: dict[int, tuple[int, int]] = {}
    vertex_representatives: dict[int, tuple[int, int, int]] = {}
    face_values: dict[int, tuple[int, tuple[str, ...]]] = {}
    face_row_bank: dict[int, list[_FaceBankEntry]] = {}
    for (
        cell_id,
        face_id,
        local_face,
        root_cell,
        chart_row,
        target_ids,
        barycentric,
        uv,
        _diagonal,
    ) in rows:
        patch = int(ctx.charts.root_patches[chart_row])
        path = tuple(ctx.domain.source_occurrences[2][patch])
        face_key = (patch, path)
        previous_face = face_values.setdefault(int(face_id), face_key)
        if previous_face != face_key:
            raise ValueError("A wall face has conflicting authored source occurrences.")
        face_row_bank.setdefault(int(face_id), []).append(
            (cell_id, local_face, root_cell, chart_row, target_ids, barycentric, uv)
        )
        root_vertices = ctx.root_cells[int(root_cell)]
        for slot, (identifier, weights, parameter_uv) in enumerate(
            zip(target_ids, barycentric, uv, strict=True)
        ):
            vid = int(identifier)
            representative_key = (int(cell_id), int(local_face), slot)
            previous_rep = vertex_representatives.get(vid)
            if previous_rep is None or representative_key < previous_rep:
                vertex_representatives[vid] = representative_key
            unit = [index for index, weight in enumerate(weights) if weight == 1]
            original = (
                int(ctx.root_ids[root_vertices[unit[0]]]) if len(unit) == 1 else None
            )
            support = ctx.root_support(root_cell, root_vertices, weights)
            previous_support = vertex_support.get(vid)
            if previous_support is None or support[0] < previous_support[0]:
                vertex_support[vid] = support
            elif support[0] == previous_support[0] and support != previous_support:
                raise ValueError("A target wall vertex has conflicting authored support.")
            if original is not None:
                dimension, source_row, exact_parameter = ctx.wall.vertex_classes[original]
                candidate_side = ctx.parent.source_region_sides[ctx.parent_rows[original]]
                candidate_possible = (
                    ctx.curve_vertex_possibilities.get((original, source_row), set())
                    if dimension == 1
                    else {ctx.patch_region_sides(patch)}
                )
                if dimension == 1:
                    candidate_side = _merge_sides(
                        candidate_side,
                        ctx.curve_vertex_sides.get((original, source_row), (None, None)),
                    )
            else:
                curve = ctx.root_curve(root_vertices, weights)
                if curve is None:
                    dimension, source_row, exact_parameter = 2, patch, tuple(parameter_uv)
                    candidate_side = ctx.root_face_side(root_cell, patch)
                    candidate_possible = {ctx.patch_region_sides(patch)}
                else:
                    dimension, source_row, exact_parameter = 1, curve[0], curve[1]
                    candidate_side = ctx.curve_sides(curve[3], curve[0])
                    candidate_possible = ctx.curve_side_possibilities(curve[3], curve[0])
            candidate: _VertexClass = (
                int(dimension),
                int(source_row),
                exact_parameter,
                original,
            )
            old = vertices.get(vid)
            if old is None:
                vertices[vid] = candidate
                vertex_sides[vid] = candidate_side
                vertex_possibilities[vid] = candidate_possible
            elif candidate[0] < old[0]:
                if not ctx.contains(old, candidate):
                    raise ValueError(
                        "A wall vertex source class is outside its incident source closure."
                    )
                vertices[vid] = candidate
                vertex_sides[vid] = candidate_side
                vertex_possibilities[vid] = candidate_possible
            elif candidate[0] == old[0]:
                if candidate[:3] != old[:3]:
                    raise ValueError(
                        "A target wall vertex has conflicting exact source classes or parameters."
                    )
                vertex_sides[vid] = _merge_sides(vertex_sides[vid], candidate_side)
                if candidate[0] != 0:
                    vertex_possibilities[vid] &= candidate_possible
                    _require_sides(vertex_sides[vid], vertex_possibilities[vid])
                if old[3] is not None and original is not None and old[3] != original:
                    raise ValueError(
                        "A target wall vertex welds distinct authored source vertices."
                    )
                if old[3] is None and original is not None:
                    vertices[vid] = candidate
            elif not ctx.contains(candidate, old):
                raise ValueError(
                    "A wall vertex source class is outside its incident source closure."
                )
    return (
        vertices,
        vertex_sides,
        vertex_support,
        vertex_representatives,
        face_values,
        face_row_bank,
    )


def _build_vertex_records(
    ctx: _WallRecordContext,
    vertices: dict[int, _VertexClass],
    vertex_sides: dict[int, _RegionSides],
    vertex_support: dict[int, tuple[int, int]],
    vertex_representatives: dict[int, tuple[int, int, int]],
    /,
) -> list[GeometryAssociation]:
    if not vertices:
        raise ValueError("No target vertices retain the authored wall.")
    ids = np.asarray(sorted(vertices), dtype=np.int64)
    selected = [vertices[int(identifier)] for identifier in ids]
    numeric = np.full((len(ids), 2), np.nan, dtype=np.float64)
    residuals = np.empty(len(ids), dtype=np.float64)
    source_roles: list[GeometrySourceEntityRole | None] = []
    region_sides: list[_RegionSides] = []
    intervals: list[tuple[Fraction, Fraction] | None] = []
    parameter_points: list[Fraction | None] = []
    orientations = np.zeros(len(ids), dtype=np.int8)
    parent_orientations = np.asarray(ctx.parent.orientations, dtype=np.int8)
    fresh: list[int] = []
    for row, (dimension, source_row, parameter, original) in enumerate(selected):
        if original is not None:
            parent_row = ctx.parent_rows[original]
            numeric[row] = ctx.parent_parameters[parent_row]
            residuals[row] = ctx.parent_residuals[parent_row]
            source_roles.append(ctx.parent.source_roles[parent_row])
            region_sides.append(ctx.parent.source_region_sides[parent_row])
            intervals.append(ctx.parent.source_parameter_intervals[parent_row])
            parameter_points.append(ctx.parent.source_parameter_points[parent_row])
            orientations[row] = parent_orientations[parent_row]
        else:
            if dimension == 1:
                curve_parameter = cast(Fraction, parameter)
                numeric[row, 0] = float(
                    ctx.domain.curve_native_parameter(source_row, curve_parameter)
                    if ctx.parent.association_kind is GeometryAssociationKind.BREP
                    else curve_parameter
                )
            elif dimension == 2:
                numeric[row] = tuple(
                    float(value) for value in cast(tuple[Fraction, ...], parameter)
                )
            else:
                raise ValueError("A created wall vertex lacks original corner ancestry.")
            source_roles.append(_ROLES[dimension])
            region_sides.append(vertex_sides[int(ids[row])])
            intervals.append(None)
            parameter_points.append(None)
            fresh.append(row)
    if fresh:
        fresh_points = [
            ctx.representative(cell, face, (slot,))
            for row in fresh
            for cell, face, slot in (vertex_representatives[int(ids[row])],)
        ]
        distances = _class_residuals(
            ctx.domain,
            fresh_points,
            [(selected[row][0], selected[row][1]) for row in fresh],
            ctx.query_cache,
            ctx.charts.boundary_source.resolution,
            ctx.wall.projection,
        )
        residuals[np.asarray(fresh, dtype=np.int64)] = distances
    if (
        ctx.policy is not None
        and ctx.policy.maximum_residual is not None
        and np.any(residuals > ctx.policy.maximum_residual)
    ):
        raise ValueError("Wall source residual exceeds its authored association policy.")
    records = [
        GeometryAssociation(
            ctx.parent.association_kind,
            ctx.parent.source_id,
            ctx.parent.source_revision,
            ctx.mesh.entity_set(0).entity_set_id,
            ids,
            tuple(
                ctx.domain.entity_id(dimension, source_row)
                for dimension, source_row, _, _ in selected
            ),
            residuals,
            resolved=np.ones(len(ids), dtype=np.bool_),
            ambiguous=np.zeros(len(ids), dtype=np.bool_),
            exact=ctx.parent.exact and bool(np.all(residuals == 0)),
            source_dimensions=np.asarray([item[0] for item in selected], dtype=np.int8),
            source_indices=np.asarray(
                [ctx.domain.source_indices[item[0]][item[1]] for item in selected],
                dtype=np.int64,
            ),
            source_roles=tuple(source_roles),
            source_occurrence_paths=tuple(
                tuple(ctx.domain.source_occurrences[item[0]][item[1]])
                for item in selected
            ),
            source_region_sides=tuple(region_sides),
            source_parameter_intervals=tuple(intervals),
            source_parameter_points=tuple(parameter_points),
            parameters=numeric,
            orientations=orientations,
            parent_dimensions=np.asarray(
                [vertex_support[int(identifier)][0] for identifier in ids], dtype=np.int8
            ),
            parent_ids=np.asarray(
                [vertex_support[int(identifier)][1] for identifier in ids], dtype=np.int64
            ),
            parent_association_id=ctx.parent.association_id,
            provenance=GeometryAssociationProvenance.LINEAGE,
        )
    ]
    point_rows = [row for row, item in enumerate(selected) if item[0] == 1]
    if point_rows:
        if any(not isinstance(selected[row][2], Fraction) for row in point_rows):
            raise ValueError(
                "Wall curve vertices require exact normalized source parameters."
            )
        records.append(
            GeometryAssociation(
                GeometryAssociationKind.CURVE,
                ctx.parent.source_id,
                ctx.parent.source_revision,
                ctx.mesh.entity_set(0).entity_set_id,
                ids[point_rows],
                tuple(ctx.domain.entity_id(1, selected[row][1]) for row in point_rows),
                residuals[point_rows],
                exact=False,
                source_dimensions=np.ones(len(point_rows), dtype=np.int8),
                source_indices=np.asarray(
                    [
                        ctx.domain.source_indices[1][selected[row][1]]
                        for row in point_rows
                    ],
                    dtype=np.int64,
                ),
                source_roles=(GeometrySourceEntityRole.EDGE,) * len(point_rows),
                source_occurrence_paths=tuple(
                    tuple(ctx.domain.source_occurrences[1][selected[row][1]])
                    for row in point_rows
                ),
                source_region_sides=tuple(
                    vertex_sides[int(ids[row])] for row in point_rows
                ),
                source_parameter_points=tuple(
                    cast(Fraction, selected[row][2]) for row in point_rows
                ),
                parameters=np.asarray(
                    [
                        (float(cast(Fraction, selected[row][2])), np.nan)
                        for row in point_rows
                    ]
                ),
                orientations=np.zeros(len(point_rows), dtype=np.int8),
                parent_dimensions=np.asarray(
                    [vertex_support[int(ids[row])][0] for row in point_rows],
                    dtype=np.int8,
                ),
                parent_ids=np.asarray(
                    [vertex_support[int(ids[row])][1] for row in point_rows],
                    dtype=np.int64,
                ),
                provenance=GeometryAssociationProvenance.CLASSIFICATION,
            )
        )
    return records


def _collect_edge_rows(
    ctx: _WallRecordContext, rows: tuple[_WallChartRow, ...], /
) -> tuple[
    dict[int, _EdgeClass],
    dict[int, _RegionSides],
    dict[int, tuple[int, int, int, int]],
    dict[int, tuple[int, int]],
]:
    target_edges = {
        tuple(int(value) for value in key if value >= 0): int(identifier)
        for key, identifier in zip(
            entity_keys(ctx.mesh, 1), ctx.mesh.entity_set(1).entity_ids, strict=True
        )
    }
    edge_values: dict[int, _EdgeClass] = {}
    edge_side_values: dict[int, _RegionSides] = {}
    edge_possibilities: dict[int, set[_RegionSides]] = {}
    edge_representatives: dict[int, tuple[int, int, int, int]] = {}
    edge_support: dict[int, tuple[int, int]] = {}
    for (
        cell_id,
        face_id,
        local_face,
        root_cell,
        chart_row,
        target_ids,
        barycentric,
        _uv,
        _diagonal,
    ) in rows:
        patch = int(ctx.charts.root_patches[chart_row])
        root_vertices = ctx.root_cells[int(root_cell)]
        for slot in range(len(target_ids)):
            other = (slot + 1) % len(target_ids)
            first, last = int(target_ids[slot]), int(target_ids[other])
            key = tuple(sorted((first, last)))
            edge_id = target_edges.get(key)
            if edge_id is None:
                raise ValueError(
                    "A target wall face edge has no canonical mesh identity."
                )
            representative_key = (int(cell_id), int(local_face), slot, other)
            if (
                edge_id not in edge_representatives
                or representative_key < edge_representatives[edge_id]
            ):
                edge_representatives[edge_id] = representative_key
            weights0, weights1 = barycentric[slot], barycentric[other]
            if first != key[0]:
                weights0, weights1 = weights1, weights0
            support = ctx.root_edge_support(root_cell, root_vertices, weights0, weights1)
            previous_support = edge_support.get(edge_id)
            if previous_support is None or support[0] < previous_support[0]:
                edge_support[edge_id] = support
            elif support[0] == previous_support[0] and support != previous_support:
                raise ValueError("A target wall edge has conflicting authored support.")
            curve = ctx.root_curve(root_vertices, weights0, weights1)
            midpoint = ctx.source_uv(
                cell_id,
                face_id,
                ctx.reference_position(cell_id, local_face, (slot, other)),
            )
            if curve is None:
                candidate: _EdgeClass = (2, patch, None, None, midpoint, None)
                candidate_side = ctx.root_face_side(root_cell, patch)
                candidate_possible = {ctx.patch_region_sides(patch)}
            else:
                curve_row, t0, t1, old_edge = curve
                if t0 == t1:
                    raise ValueError("A target source-curve edge has zero exact extent.")
                candidate = (1, curve_row, t0, t1, None, old_edge)
                candidate_side = ctx.curve_sides(old_edge, curve_row)
                candidate_possible = ctx.curve_side_possibilities(old_edge, curve_row)
            old = edge_values.get(edge_id)
            if old is None:
                edge_values[edge_id] = candidate
                edge_side_values[edge_id] = candidate_side
                edge_possibilities[edge_id] = candidate_possible
            elif candidate[0] < old[0]:
                if not ctx.contains(old, candidate):
                    raise ValueError(
                        "A wall edge source class is outside its incident source closure."
                    )
                edge_values[edge_id] = candidate
                edge_side_values[edge_id] = candidate_side
                edge_possibilities[edge_id] = candidate_possible
            elif candidate[0] == old[0] and candidate[:5] != old[:5]:
                raise ValueError(
                    "A target wall edge has conflicting authored source classes."
                )
            elif candidate[0] == old[0]:
                edge_side_values[edge_id] = _merge_sides(
                    edge_side_values[edge_id], candidate_side
                )
                edge_possibilities[edge_id] &= candidate_possible
                _require_sides(edge_side_values[edge_id], edge_possibilities[edge_id])
            elif candidate[0] > old[0] and not ctx.contains(candidate, old):
                raise ValueError(
                    "A wall edge source class is outside its incident source closure."
                )
    return edge_values, edge_side_values, edge_representatives, edge_support


def _build_edge_records(
    ctx: _WallRecordContext,
    edge_values: dict[int, _EdgeClass],
    edge_side_values: dict[int, _RegionSides],
    edge_representatives: dict[int, tuple[int, int, int, int]],
    edge_support: dict[int, tuple[int, int]],
    /,
) -> list[GeometryAssociation]:
    records: list[GeometryAssociation] = []
    for source_dimension in (1, 2):
        selected_edges = [
            (identifier, value)
            for identifier, value in sorted(edge_values.items())
            if value[0] == source_dimension
        ]
        if not selected_edges:
            continue
        edge_ids = np.asarray([item[0] for item in selected_edges], dtype=np.int64)
        edge_classes = [(item[1][0], item[1][1]) for item in selected_edges]
        edge_points = [
            ctx.representative(cell, face, (first, last))
            for identifier, _ in selected_edges
            for cell, face, first, last in (edge_representatives[identifier],)
        ]
        edge_residuals = _class_residuals(
            ctx.domain,
            edge_points,
            edge_classes,
            ctx.query_cache,
            ctx.charts.boundary_source.resolution,
            ctx.wall.projection,
        )
        if (
            ctx.policy is not None
            and ctx.policy.maximum_residual is not None
            and np.any(edge_residuals > ctx.policy.maximum_residual)
        ):
            raise ValueError(
                "Wall edge residual exceeds its authored association policy."
            )
        signs: list[int] = []
        edge_intervals: list[tuple[Fraction, Fraction] | None] = []
        edge_sides: list[_RegionSides] = []
        edge_parameters: list[tuple[float, float]] = []
        for edge_id, (
            source_dim,
            source_row,
            first,
            last,
            midpoint,
            _old_edge,
        ) in selected_edges:
            if source_dim == 1:
                edge_sides.append(edge_side_values[edge_id])
                first_f = cast(Fraction, first)
                last_f = cast(Fraction, last)
                edge_intervals.append((min(first_f, last_f), max(first_f, last_f)))
                owner_patch, owner_loop, owner_position = (
                    int(v) for v in ctx.domain.curve_owners[source_row]
                )
                owner = ctx.domain.patches[owner_patch].loops[owner_loop][owner_position]
                gauge = (
                    (1 if owner.last > owner.first else -1)
                    if ctx.parent.association_kind is GeometryAssociationKind.BREP
                    else 1
                )
                signs.append((1 if last_f > first_f else -1) * gauge)
                edge_parameters.append((np.nan, np.nan))
            else:
                edge_sides.append(edge_side_values[edge_id])
                edge_intervals.append(None)
                signs.append(0)
                midpoint_pair = cast(tuple[ExactScalar, ExactScalar], midpoint)
                edge_parameters.append((float(midpoint_pair[0]), float(midpoint_pair[1])))
        records.append(
            GeometryAssociation(
                GeometryAssociationKind.CURVE
                if source_dimension == 1
                else ctx.parent.association_kind,
                ctx.parent.source_id,
                ctx.parent.source_revision,
                ctx.mesh.entity_set(1).entity_set_id,
                edge_ids,
                tuple(ctx.domain.entity_id(dim, row) for dim, row in edge_classes),
                edge_residuals,
                exact=False,
                source_dimensions=np.asarray(
                    [item[0] for item in edge_classes], dtype=np.int8
                ),
                source_indices=np.asarray(
                    [ctx.domain.source_indices[dim][row] for dim, row in edge_classes],
                    dtype=np.int64,
                ),
                source_roles=tuple(_ROLES[dim] for dim, _ in edge_classes),
                source_occurrence_paths=tuple(
                    tuple(ctx.domain.source_occurrences[dim][row])
                    for dim, row in edge_classes
                ),
                source_region_sides=tuple(edge_sides),
                source_parameter_intervals=tuple(edge_intervals),
                parameters=np.asarray(edge_parameters, dtype=np.float64),
                orientations=np.asarray(signs, dtype=np.int8),
                parent_dimensions=np.asarray(
                    [edge_support[int(identifier)][0] for identifier in edge_ids],
                    dtype=np.int8,
                ),
                parent_ids=np.asarray(
                    [edge_support[int(identifier)][1] for identifier in edge_ids],
                    dtype=np.int64,
                ),
                provenance=GeometryAssociationProvenance.CLASSIFICATION,
            )
        )
    return records


def _build_face_record(
    ctx: _WallRecordContext,
    face_values: dict[int, tuple[int, tuple[str, ...]]],
    face_row_bank: dict[int, list[_FaceBankEntry]],
    /,
) -> GeometryAssociation:
    face_ids = np.asarray(sorted(face_values), dtype=np.int64)
    face_classes = [(2, face_values[int(identifier)][0]) for identifier in face_ids]
    witness_pieces = source_boundary_association_piece_rows(ctx.witness)
    face_support: list[SourceBoundaryTargetPieceRow] = []
    face_parents: list[int] = []
    face_sides: list[_RegionSides] = []
    face_parameters: list[tuple[float, float]] = []
    face_orientations: list[int] = []
    face_points: list[_Representative] = []
    for identifier in face_ids:
        fid = int(identifier)
        entries = face_row_bank[fid]
        first = entries[0]
        parent_faces = {int(entry[2]) for entry in entries}
        if len(parent_faces) != 1:
            raise ValueError("A target wall face has conflicting authored face support.")
        face_parents.append(next(iter(parent_faces)))
        target_ids = first[4]
        patch = face_values[fid][0]
        support_key = (
            fid,
            ctx.domain.entity_id(2, patch),
            tuple(ctx.domain.source_occurrences[2][patch]),
        )
        if support_key not in witness_pieces:
            raise ValueError(
                "A wall face lacks its occurrence-qualified exact target support."
            )
        face_support.append(witness_pieces[support_key])
        side: _RegionSides = (None, None)
        for entry in entries:
            side = _merge_sides(side, ctx.root_face_side(int(entry[2]), patch))
        face_sides.append(side)
        center = ctx.reference_position(first[0], first[1], tuple(range(len(target_ids))))
        uv = ctx.source_uv(first[0], fid, center)
        face_parameters.append((float(uv[0]), float(uv[1])))
        face_points.append(
            ctx.representative(first[0], first[1], tuple(range(len(target_ids))))
        )
        direction = tuple(int(value) for value in target_ids)
        sign = (
            1
            if _canonical_cycle(direction) <= _canonical_cycle(tuple(reversed(direction)))
            else -1
        )
        orientations = {
            int(ctx.witness.orientations[index]) * sign
            for index in ctx.witness_rows.get((int(first[0]), fid), ())
        }
        if len(orientations) != 1:
            raise ValueError("Target wall face charts disagree on source orientation.")
        face_orientations.append(next(iter(orientations)))
    face_residuals = _class_residuals(
        ctx.domain,
        face_points,
        face_classes,
        ctx.query_cache,
        ctx.charts.boundary_source.resolution,
        ctx.wall.projection,
    )
    if (
        ctx.policy is not None
        and ctx.policy.maximum_residual is not None
        and np.any(face_residuals > ctx.policy.maximum_residual)
    ):
        raise ValueError("Wall face residual exceeds its authored association policy.")
    return GeometryAssociation(
        ctx.parent.association_kind,
        ctx.parent.source_id,
        ctx.parent.source_revision,
        ctx.mesh.entity_set(2).entity_set_id,
        face_ids,
        tuple(ctx.domain.entity_id(dim, row) for dim, row in face_classes),
        face_residuals,
        exact=False,
        source_dimensions=np.full(len(face_ids), 2, dtype=np.int8),
        source_indices=np.asarray(
            [ctx.domain.source_indices[2][row] for _, row in face_classes],
            dtype=np.int64,
        ),
        source_roles=(GeometrySourceEntityRole.FACET,) * len(face_ids),
        source_occurrence_paths=tuple(
            tuple(ctx.domain.source_occurrences[2][row]) for _, row in face_classes
        ),
        target_reference_pieces=tuple(face_support),
        source_boundary_witness_id=ctx.witness.witness_id,
        source_region_sides=tuple(face_sides),
        parameters=np.asarray(face_parameters, dtype=np.float64),
        orientations=np.asarray(face_orientations, dtype=np.int8),
        parent_dimensions=np.full(len(face_ids), 2, dtype=np.int8),
        parent_ids=np.asarray(face_parents, dtype=np.int64),
        provenance=GeometryAssociationProvenance.CLASSIFICATION,
    )


def wall_records(
    source: NativeLayerCoreSource,
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    witness: SourceBoundaryChartWitness,
    wall: _WallAuthority,
    rows: tuple[_WallChartRow, ...],
    /,
) -> tuple[GeometryAssociation, ...]:
    """Rebuild all wall vertices, edges and faces from exact chart restrictions."""
    if source.reference_source is not None:
        raise ValueError(
            "Mapped wall replay requires class-bound physical-source distance authority."
        )
    ctx = _build_wall_record_context(source, mesh, geometry, witness, wall)
    (
        vertices,
        vertex_sides,
        vertex_support,
        vertex_representatives,
        face_values,
        face_row_bank,
    ) = _collect_vertex_and_face_rows(ctx, rows)
    records = _build_vertex_records(
        ctx, vertices, vertex_sides, vertex_support, vertex_representatives
    )
    edge_values, edge_side_values, edge_representatives, edge_support = (
        _collect_edge_rows(ctx, rows)
    )
    records.extend(
        _build_edge_records(
            ctx, edge_values, edge_side_values, edge_representatives, edge_support
        )
    )
    records.append(_build_face_record(ctx, face_values, face_row_bank))
    return tuple(records)
