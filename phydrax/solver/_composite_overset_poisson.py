#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Serial P1 Poisson on an exact, priority-owned overset partition.

The symmetric Nitsche terms use a cut-dependent, explicitly certified penalty.
For each original cell K, let A_K be its owned area and S_K the sum of the
lengths of its physical and inter-part atomic edges divided by A_K.  On an
edge e set gamma_e = 4 sum(S_K), over its incident cells.  Since gradients of
P1 functions are constant on K, Cauchy--Schwarz gives

    sum_e ||{d_n v}||²_e / gamma_e <= (1/4) sum_K A_K |grad v_K|².

The average is one-sided on a physical boundary. Consequently Young's
inequality bounds the two consistency terms by one half of the volume energy
plus one half of the penalty energy. Thus the bilinear form is coercive in
half the sum of those energies, independently of cut-cell size. No ghost
penalty, overlap volume, or artificial boundary data is introduced.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy.typing import NDArray

from ..discretization.fem import FiniteElementDiscretization
from ..geometry._overset_interfaces import AtomicEdge, partition_overset_interfaces
from ..geometry._overset_partition import _subtract, CellArea, OversetPartition
from ..geometry._planar_primitives import (
    area2,
    box_overlap_pairs,
    cross,
    interiors_separated,
    oriented_polygon,
    Point,
    Polygon,
    polygon_boxes,
)
from ..linalg import (
    ArraySpace,
    DifferentiationPolicy,
    LinearSolvePolicy,
    LinearSystem,
    solve,
    SparseLU,
    TolerancePolicy,
)
from ..linalg._results import LinearSolveResult
from ..sparse import EdgeRelation, SparseCoordinateOperator


@dataclass(frozen=True)
class CompositeOversetPoissonResult:
    partition: OversetPartition
    interfaces: tuple[AtomicEdge, ...]
    discretizations: Mapping[str, FiniteElementDiscretization]
    coefficients_by_name: Mapping[str, Array]
    source_area_by_name: Mapping[str, float]
    physical_flux_by_name: Mapping[str, float]
    interface_flux_by_name: Mapping[str, float]
    raw_gradient_flux_by_name: Mapping[str, float]
    physical_boundary_fluxes: tuple[tuple[AtomicEdge, float], ...]
    source_content: float
    boundary_flux: float
    linear_residual: float
    normalized_residual: float
    flux_defect: float
    solve_result: LinearSolveResult


def _values(
    function: Callable[[Array], Array], points: NDArray[np.float64]
) -> NDArray[np.float64]:
    values = np.asarray(function(jnp.asarray(points)), dtype=np.float64)
    if values.shape == ():
        values = np.full(len(points), values)
    if values.shape != (len(points),) or not np.all(np.isfinite(values)):
        raise ValueError("Poisson data must return finite scalar values at each point.")
    return values


def _point_in_closed_triangle(point: Point, triangle: Polygon, /) -> bool:
    return (
        cross(triangle[0], triangle[1], point) >= 0
        and cross(triangle[1], triangle[2], point) >= 0
        and cross(triangle[2], triangle[0], point) >= 0
    )


def _require_partition_geometry(
    partition: OversetPartition,
    interfaces: tuple[AtomicEdge, ...],
    cell_triangles: Mapping[tuple[str, int], Polygon],
    part_cell_counts: Mapping[str, int],
    /,
) -> None:
    """Verify that the cut partition and interfaces bind the exact FE triangle geometry."""
    if not partition.cells:
        raise ValueError("Overset partition lacks per-cell area accounting.")
    partition_part_index: dict[str, int] = {}
    seen_cells: dict[str, set[int]] = {name: set() for name in part_cell_counts}
    cell_records: dict[tuple[str, int], CellArea] = {}
    for record in partition.cells:
        key = (record.part_name, record.cell_index)
        if key not in cell_triangles:
            raise ValueError("Partition cell does not match the supplied FE spaces.")
        previous_priority = partition_part_index.setdefault(
            record.part_name, record.part_index
        )
        if previous_priority != record.part_index or key in cell_records:
            raise ValueError("Partition cell accounting is duplicated or inconsistent.")
        seen_cells[record.part_name].add(record.cell_index)
        cell_records[key] = record
        triangle = cell_triangles[key]
        if area2(triangle) != 2 * record.source_area:
            raise ValueError(
                "Partition source-cell geometry does not match the supplied FE spaces."
            )
    if set(partition_part_index) != set(part_cell_counts) or any(
        seen_cells[name] != set(range(count)) for name, count in part_cell_counts.items()
    ):
        raise ValueError(
            "Partition cell inventory does not match the supplied FE spaces."
        )
    piece_area_by_cell: dict[tuple[str, int], Fraction] = {}
    for piece in partition.pieces:
        key = (piece.part_name, piece.cell_index)
        if key not in cell_records:
            raise ValueError("Partition cell does not match the supplied FE spaces.")
        if piece.part_index != partition_part_index[piece.part_name]:
            raise ValueError(
                "Partition piece priority disagrees with per-cell accounting."
            )
        triangle = cell_triangles[key]
        if area2(piece.vertices) != 2 * piece.area or any(
            not _point_in_closed_triangle(vertex, triangle) for vertex in piece.vertices
        ):
            raise ValueError(
                "Partition cut polygon does not lie inside its FE source triangle."
            )
        piece_area_by_cell[key] = piece_area_by_cell.get(key, Fraction(0)) + piece.area
    for key, record in cell_records.items():
        if piece_area_by_cell.get(key, Fraction(0)) != record.owned_area:
            raise ValueError(
                "Partition piece areas disagree with the declared owned cell area."
            )
    # Higher-priority FE triangles cannot overlap lower-priority owned pieces, and
    # a non-cavity fully covered cell must remain covered by higher-priority cells.
    ordered_keys = tuple(cell_records)
    ordered_triangles = [cell_triangles[key] for key in ordered_keys]
    ordered_priorities = [cell_records[key].part_index for key in ordered_keys]
    triangle_boxes = polygon_boxes(ordered_triangles)
    piece_polygons = [piece.vertices for piece in partition.pieces]
    piece_boxes = polygon_boxes(piece_polygons)
    for piece_row, tri_row in box_overlap_pairs(
        len(piece_polygons),
        len(ordered_triangles),
        piece_boxes,
        triangle_boxes,
        self_pairs=False,
    ):
        piece_obj = partition.pieces[int(piece_row)]
        if ordered_priorities[int(tri_row)] >= piece_obj.part_index:
            continue
        if not interiors_separated(piece_obj.vertices, ordered_triangles[int(tri_row)]):
            raise ValueError(
                "Partition pieces overlap a higher-priority FE triangle; "
                "recompute the partition for the current FE geometry."
            )
    covered_rows = [
        row
        for row, key in enumerate(ordered_keys)
        if cell_records[key].cavity_area == 0 and cell_records[key].owned_area == 0
    ]
    if covered_rows:
        higher_by_row: dict[int, list[Polygon]] = {row: [] for row in covered_rows}
        covered_boxes = polygon_boxes([ordered_triangles[row] for row in covered_rows])
        for local_row, tri_row in box_overlap_pairs(
            len(covered_rows),
            len(ordered_triangles),
            covered_boxes,
            triangle_boxes,
            self_pairs=False,
        ):
            target_row = covered_rows[int(local_row)]
            if ordered_priorities[int(tri_row)] < ordered_priorities[target_row]:
                higher_by_row[target_row].append(ordered_triangles[int(tri_row)])
        for target_row in covered_rows:
            remainder: tuple[Polygon, ...] = (ordered_triangles[target_row],)
            for obstacle in higher_by_row[target_row]:
                remainder = tuple(
                    sub for polygon in remainder for sub in _subtract(polygon, obstacle)
                )
                if not remainder:
                    break
            if remainder:
                raise ValueError(
                    "Partition marks a cell fully covered, but the supplied FE "
                    "triangle is not covered by higher-priority parts."
                )
    for edge in interfaces:
        if edge.kind not in ("physical_boundary", "inter_part"):
            continue
        for owner in edge.owners:
            key = (owner.part_name, owner.cell_index)
            if key not in cell_triangles:
                raise ValueError("Interface owner does not match the supplied FE spaces.")
            triangle = cell_triangles[key]
            if not _point_in_closed_triangle(
                edge.start, triangle
            ) or not _point_in_closed_triangle(edge.end, triangle):
                raise ValueError(
                    "Interface edge does not lie inside its FE source triangle."
                )


type _CellAddress = tuple[str, int]
type _AffinePoissonCell = tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    tuple[int, int, int],
]
type _PoissonEntries = dict[tuple[int, int], float | np.float64]


class _CompositePoissonCells(NamedTuple):
    cells: dict[_CellAddress, _AffinePoissonCell]
    triangles: dict[_CellAddress, Polygon]
    part_counts: dict[str, int]
    block_gradients: dict[str, list[NDArray[np.float64]]]
    offsets: dict[str, int]
    size: int


def _prepare_composite_poisson_cells(
    discretizations: Mapping[str, FiniteElementDiscretization], field_name: str, /
) -> _CompositePoissonCells:
    """Bind affine FE geometry and global DOF offsets before using a cut partition."""
    cells: dict[_CellAddress, _AffinePoissonCell] = {}
    cell_triangles: dict[tuple[str, int], Polygon] = {}
    part_cell_counts: dict[str, int] = {}
    block_gradients_by_part: dict[str, list[NDArray[np.float64]]] = {}
    offsets = {}
    size = 0
    for name, disc in discretizations.items():
        if len(disc.dof_maps) != 1:
            raise ValueError("Composite Poisson requires one scalar P1 field per part.")
        index = disc._field_index(field_name)
        dm = disc.dof_maps[index]
        if dm.association != "vertex" or dm.component_shape:
            raise ValueError("Composite Poisson requires scalar vertex P1 DOFs.")
        offsets[name] = size
        size += dm.global_dof_count
        coordinates = np.asarray(disc.default_runtime.coordinates, dtype=np.float64)
        cell_index = 0
        geometries = disc.evaluate_geometry(field_name, disc.default_runtime.coordinates)
        part_gradients: list[NDArray[np.float64]] = []
        for block, dofs, coordinate_dofs, geometry in zip(
            disc.mesh.blocks, dm.cell_dofs, disc.coordinate_dofs, geometries, strict=True
        ):
            vertices = np.asarray(block.vertices, dtype=np.int64)
            dofs = np.asarray(dofs, dtype=np.int64)
            coordinate_dofs = np.asarray(coordinate_dofs, dtype=np.int64)
            physical_gradients = np.asarray(geometry.physical_gradients, dtype=np.float64)
            if (
                vertices.ndim != 2
                or vertices.shape[1] != 3
                or dofs.shape != vertices.shape
                or coordinate_dofs.shape != vertices.shape
            ):
                raise ValueError(
                    "Composite Poisson requires affine triangular P1 cells and coordinates."
                )
            block_points = coordinates[coordinate_dofs]
            jacs = np.stack(
                (
                    block_points[:, 1, :] - block_points[:, 0, :],
                    block_points[:, 2, :] - block_points[:, 0, :],
                ),
                axis=-1,
            )
            dets = jacs[:, 0, 0] * jacs[:, 1, 1] - jacs[:, 0, 1] * jacs[:, 1, 0]
            if (
                not np.all(np.isfinite(jacs))
                or not np.all(np.isfinite(dets))
                or np.any(dets == 0.0)
            ):
                raise ValueError("Degenerate triangular cell.")
            block_gradients = physical_gradients[:, 0, :, :]
            part_gradients.append(block_gradients)
            global_dofs = offsets[name] + dofs
            for local_index in range(block.cell_count):
                points = block_points[local_index]
                row_dofs = global_dofs[local_index]
                cells[name, cell_index] = (
                    points[0],
                    jacs[local_index],
                    block_gradients[local_index],
                    (int(row_dofs[0]), int(row_dofs[1]), int(row_dofs[2])),
                )
                cell_triangles[name, cell_index] = oriented_polygon(
                    tuple(
                        (Fraction.from_float(float(x)), Fraction.from_float(float(y)))
                        for x, y in points
                    )
                )
                cell_index += 1
        part_cell_counts[name] = cell_index
        block_gradients_by_part[name] = part_gradients
    return _CompositePoissonCells(
        cells, cell_triangles, part_cell_counts, block_gradients_by_part, offsets, size
    )


def _assemble_poisson_volume(
    discretizations: Mapping[str, FiniteElementDiscretization],
    field_name: str,
    areas: Mapping[_CellAddress, float],
    geometry: _CompositePoissonCells,
    route: Mapping[int, int],
    entries: _PoissonEntries,
    /,
) -> None:
    # The exact owned area scales each original P1 cell tensor.  Route those
    # tensors through the prepared FE dof transformations and sparse assembly.
    for name, disc in discretizations.items():
        tensors = []
        cell_index = 0
        for block, block_gradients in zip(
            disc.mesh.blocks, geometry.block_gradients[name], strict=True
        ):
            block_areas = np.asarray(
                [areas.get((name, cell_index + i), 0.0) for i in range(block.cell_count)],
                dtype=np.float64,
            )
            gram = block_gradients @ np.swapaxes(block_gradients, -1, -2)
            block_tensors = np.where(
                block_areas[:, None, None] != 0.0,
                block_areas[:, None, None] * gram,
                0.0,
            )
            cell_index += block.cell_count
            tensors.append(block_tensors)
        volume = disc.assemble_cell_operator(
            field_name, tensors, operator_id=f"composite-poisson-volume-{name}"
        )
        if not isinstance(volume.relation, EdgeRelation):
            raise RuntimeError(
                "Composite Poisson volume assembly requires an edge relation."
            )
        sources = np.asarray(volume.relation.source_indices, dtype=np.int64)
        targets = np.asarray(volume.relation.target_indices, dtype=np.int64)
        coefficients = np.asarray(volume.coefficients, dtype=np.float64)
        nonzero = coefficients != 0.0
        part_offset = geometry.offsets[name]
        for target, source_dof, value in zip(
            targets[nonzero].tolist(),
            sources[nonzero].tolist(),
            coefficients[nonzero].tolist(),
            strict=True,
        ):
            key = (route[part_offset + target], route[part_offset + source_dof])
            entries[key] = entries.get(key, 0.0) + value


def _solve_poisson_partition(
    entries: _PoissonEntries,
    rhs: NDArray[np.float64],
    tolerance: float,
    /,
) -> tuple[NDArray[np.float64], float, LinearSolveResult]:
    """Solve the active system and independently check its physical residual."""
    ordered = sorted(entries)
    rows = np.asarray([p[0] for p in ordered], dtype=np.int32)
    columns = np.asarray([p[1] for p in ordered], dtype=np.int32)
    values = jnp.asarray([entries[p] for p in ordered])
    space = ArraySpace((len(rhs),), dtype=values.dtype)
    operator = SparseCoordinateOperator(
        EdgeRelation(columns, rows, source_size=len(rhs), target_size=len(rhs)),
        values,
        source=space,
        target=space,
    )
    result = solve(
        LinearSystem(operator),
        jnp.asarray(rhs, dtype=values.dtype),
        policy=LinearSolvePolicy(
            SparseLU(),
            tolerance=TolerancePolicy(relative=0, absolute=tolerance),
            differentiation=DifferentiationPolicy("none"),
        ),
    )
    if not bool(jnp.all(result.successful)):
        raise RuntimeError("Composite Poisson sparse solve failed.")
    solution = np.asarray(result.value, dtype=np.float64)
    residual = float(
        np.max(np.abs(np.asarray(operator.mv(result.value)) - rhs), initial=0.0)
    )
    if (
        not np.all(np.isfinite(solution))
        or not np.isfinite(residual)
        or residual > tolerance
    ):
        raise RuntimeError("Composite Poisson sparse residual exceeds tolerance.")
    return solution, residual, result


def _bind_poisson_partition(
    partition: OversetPartition,
    geometry: _CompositePoissonCells,
    names: tuple[str, ...],
    interfaces: tuple[AtomicEdge, ...] | None,
    /,
) -> tuple[
    dict[_CellAddress, float],
    NDArray[np.int64],
    dict[int, int],
    tuple[AtomicEdge, ...],
    dict[_CellAddress, float],
]:
    """Bind the exact cut partition before using its reduced DOFs or penalties."""
    areas: dict[_CellAddress, float] = {}
    active_dofs: set[int] = set()
    for piece in partition.pieces:
        key = (piece.part_name, piece.cell_index)
        if key not in geometry.cells:
            raise ValueError("Partition cell does not match the supplied FE spaces.")
        areas[key] = areas.get(key, 0.0) + float(piece.area)
        active_dofs.update(int(x) for x in geometry.cells[key][3])
    if any(piece.part_name not in names for piece in partition.pieces):
        raise ValueError("Partition contains an unknown part.")
    active = np.asarray(sorted(active_dofs), dtype=np.int64)
    route = {int(dof): i for i, dof in enumerate(active)}
    if interfaces is None:
        interfaces = partition_overset_interfaces(partition)
    _require_partition_geometry(
        partition, interfaces, geometry.triangles, geometry.part_counts
    )
    perimeter = {key: 0.0 for key in areas}
    for edge in interfaces:
        if edge.kind in ("physical_boundary", "inter_part"):
            length = np.sqrt(float(edge.length_squared))
            for owner in edge.owners:
                perimeter[owner.part_name, owner.cell_index] += length
    ratios = {key: perimeter[key] / area for key, area in areas.items()}
    return areas, active, route, interfaces, ratios


def solve_composite_poisson(
    partition: OversetPartition,
    discretizations: Mapping[str, FiniteElementDiscretization],
    field_name: str,
    boundary_values: Callable[[Array], Array],
    /,
    *,
    solve_tolerance: float,
    source: Callable[[Array], Array] | None = None,
    interfaces: tuple[AtomicEdge, ...] | None = None,
) -> CompositeOversetPoissonResult:
    """Solve one coupled system; ``source=None`` denotes a unit source.

    Data callbacks receive an (n, 2) array of physical coordinates. Three-point
    triangle and two-point edge Gaussian quadrature are used for data; geometry,
    P1 stiffness, and polynomial interface products are integrated exactly.
    Zero-support DOFs are eliminated and returned as zero, not regularized.
    The equation is -Δu=f. Boundary and interface fluxes are outward
    Nitsche numerical fluxes, ∂ₙu−gamma(u−g) on the physical boundary;
    hence source content plus physical flux vanishes in the discrete balance.
    ``raw_gradient_flux_by_name`` separately reports the uncorrected ∂ₙu.
    """
    tolerance = float(solve_tolerance)
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("solve_tolerance must be positive and finite.")
    if not callable(boundary_values) or (source is not None and not callable(source)):
        raise TypeError("Poisson boundary and source data must be callable.")
    if not discretizations or not partition.pieces:
        raise ValueError("A nonempty partition and discretizations are required.")
    names = tuple(discretizations)
    geometry = _prepare_composite_poisson_cells(discretizations, field_name)
    cells = geometry.cells
    areas, active, route, interfaces, ratios = _bind_poisson_partition(
        partition, geometry, names, interfaces
    )
    entries: _PoissonEntries = {}
    rhs = np.zeros(len(active))
    source_by_name = {name: 0.0 for name in names}

    def add_matrix(indices: list[int], matrix: NDArray[np.float64]) -> None:
        for i, row in enumerate(indices):
            for j, column in enumerate(indices):
                key = (route[int(row)], route[int(column)])
                entries[key] = entries.get(key, 0.0) + matrix[i, j]

    _assemble_poisson_volume(discretizations, field_name, areas, geometry, route, entries)

    def basis(key: tuple[str, int], points: NDArray[np.float64]) -> NDArray[np.float64]:
        origin, jac, _, _ = cells[key]
        uv = np.linalg.solve(jac, (points - origin).T).T
        return np.column_stack((1.0 - uv.sum(axis=1), uv))

    for piece in partition.pieces:
        key = (piece.part_name, piece.cell_index)
        _, _, _, dofs = cells[key]
        vertices = np.asarray(piece.vertices, dtype=np.float64)
        for i in range(1, len(vertices) - 1):
            triangle = vertices[[0, i, i + 1]]
            a, b = triangle[1] - triangle[0], triangle[2] - triangle[0]
            area = abs(a[0] * b[1] - a[1] * b[0]) / 2
            points = (triangle.sum(axis=0) + 3 * triangle) / 6
            values = np.ones(3) if source is None else _values(source, points)
            weights = area / 3 * values
            rhs[[route[int(d)] for d in dofs]] += weights @ basis(key, points)
            source_by_name[piece.part_name] += float(weights.sum())
    edge_data = []
    t = np.asarray((0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3)))
    for edge in interfaces:
        if edge.kind not in ("physical_boundary", "inter_part"):
            continue
        length = np.sqrt(float(edge.length_squared))
        start = np.asarray(edge.start, dtype=np.float64)
        end = np.asarray(edge.end, dtype=np.float64)
        points = start[None, :] * (1 - t[:, None]) + end[None, :] * t[:, None]
        normal = np.asarray(edge.normal, dtype=np.float64) / length
        gamma = 4 * sum(ratios[o.part_name, o.cell_index] for o in edge.owners)
        first = edge.owners[0]
        normal *= first.orientation
        jumps, derivatives, indices = [], [], []
        for k, owner in enumerate(edge.owners):
            key = (owner.part_name, owner.cell_index)
            _, _, gradients, dofs = cells[key]
            jumps.append((1 if k == 0 else -1) * basis(key, points))
            derivatives.append(
                (gradients @ normal) * (1 if len(edge.owners) == 1 else 0.5)
            )
            indices.extend(dofs)
        jump = np.concatenate(jumps, axis=1)
        derivative = np.concatenate(derivatives)
        weight = length / 2
        matrix = np.zeros((len(indices), len(indices)))
        for row in jump:
            matrix += weight * (
                -np.outer(row, derivative)
                - np.outer(derivative, row)
                + gamma * np.outer(row, row)
            )
        add_matrix(indices, matrix)
        if edge.kind == "physical_boundary":
            data = _values(boundary_values, points)
            rhs[[route[int(d)] for d in indices]] += weight * (
                (gamma * jump - derivative).T @ data
            )
            edge_data.append(
                (
                    first.part_name,
                    np.asarray(indices),
                    jump,
                    derivative,
                    gamma,
                    data,
                    weight,
                    edge,
                )
            )
        else:
            edge_data.append(
                (
                    None,
                    np.asarray(indices),
                    jump,
                    derivative,
                    gamma,
                    (first.part_name, edge.owners[1].part_name),
                    weight,
                    edge,
                )
            )
    if not any(edge[0] is not None for edge in edge_data):
        raise ValueError("Composite Poisson requires a physical Dirichlet boundary.")
    solution, residual, result = _solve_poisson_partition(entries, rhs, tolerance)
    full = np.zeros(geometry.size)
    full[active] = solution
    coefficients = {
        name: jax.device_put(
            jnp.asarray(
                full[
                    geometry.offsets[name] : geometry.offsets[name]
                    + disc.dof_maps[disc._field_index(field_name)].global_dof_count
                ],
                dtype=disc.coefficient_dtype,
            ),
            disc.default_runtime.coordinates.device,
        )
        for name, disc in discretizations.items()
    }
    fluxes = {name: 0.0 for name in names}
    interface_fluxes = {name: 0.0 for name in names}
    raw_fluxes = {name: 0.0 for name in names}
    boundary_fluxes: list[tuple[AtomicEdge, float]] = []
    for name, indices, jump, derivative, gamma, data, weight, edge in edge_data:
        u = full[indices]
        if name is None:
            value = float(weight * np.sum(derivative @ u - gamma * (jump @ u)))
            interface_fluxes[data[0]] += value
            interface_fluxes[data[1]] -= value
        else:
            raw_fluxes[name] += float(2 * weight * (derivative @ u))
            value = float(weight * np.sum(derivative @ u - gamma * (jump @ u - data)))
            fluxes[name] += value
            boundary_fluxes.append((edge, value))
    total_source = sum(source_by_name.values())
    total_flux = sum(fluxes.values())
    return CompositeOversetPoissonResult(
        partition,
        interfaces,
        discretizations,
        coefficients,
        source_by_name,
        fluxes,
        interface_fluxes,
        raw_fluxes,
        tuple(boundary_fluxes),
        total_source,
        total_flux,
        residual,
        residual / max(1.0, float(np.max(np.abs(rhs), initial=0.0))),
        abs(total_source + total_flux),
        result,
    )
