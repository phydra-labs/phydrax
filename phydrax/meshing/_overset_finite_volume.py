#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Owner-local conservative FV overset preparation over a composite local layout."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from fractions import Fraction
from itertools import product
from typing import Any, NamedTuple

import jax
import numpy as np

from .._execution_runtime import ExecutionGroup
from ..discretization._cell_complex import (
    PolygonalConnectivity,
    PolyhedralConnectivity,
    TetrahedralConnectivity,
)
from ..discretization._cell_geometry_source_validity import _sign
from ..discretization._cell_locator import CellInverseRefusal, CellLocationRefusalError
from ..discretization._cell_mesh import CellBlock, CellMesh
from ..discretization._mapped_locator import (
    prepare_owner_local_mapped_cell_locator,
    PreparedMappedCellLocator,
)
from ..discretization._periodic_cell import PeriodicCell
from ..discretization._view_support import (
    owner_local_union_mesh,
    OwnerLocalCellGeometry,
    OwnerLocalCompositeCellGeometry,
    OwnerLocalRemoteGhostCells,
)
from ..discretization.finite_volume._unstructured import (
    _owner_local_periodic_vertex_frames,
    UnstructuredFiniteVolumeDiscretization,
    UnstructuredFiniteVolumePlan,
)
from ..discretization.finite_volume._unstructured_overset import UnstructuredOversetPlan
from ..geometry._supermesh import (
    CommonRefinementCoverage,
    CommonRefinementPolicy,
    CommonRefinementStatus,
    prepare_common_refinement,
)
from ._distribution import (
    _owner_exchange_message_banks,
    _owner_group_allgather,
    _owner_group_fail_with_reasons,
)
from ._overset import (
    _relative_image,
    _to_source,
    OversetCellStatus,
    OversetConnectivity,
    OversetPartSpec,
)
from ._overset_exchange import _periodic_donor_image_frame, _periodic_donor_images


class OwnerLocalFiniteVolumeOverset(NamedTuple):
    """Composite local layout, its lowered FV geometry, and the overlap plan."""

    composite: OwnerLocalCompositeCellGeometry
    geometry: UnstructuredFiniteVolumeDiscretization
    overset: UnstructuredOversetPlan


def _encode_rows(rows: Sequence[Mapping[str, Any]], /) -> np.ndarray:
    encoded = bytearray()
    for row in rows:
        raw = json.dumps(row, sort_keys=True, separators=(",", ":")).encode("ascii")
        encoded.extend(len(raw).to_bytes(8, byteorder="big", signed=False))
        encoded.extend(raw)
    if not encoded:
        return np.zeros((0, 1), dtype=np.uint8)
    return np.frombuffer(bytes(encoded), dtype=np.uint8).reshape((-1, 1)).copy()


def _decode_rows(bank: np.ndarray, /) -> list[dict[str, Any]]:
    raw = np.asarray(bank, dtype=np.uint8).reshape(-1).tobytes()
    rows: list[dict[str, Any]] = []
    cursor = 0
    while cursor < len(raw):
        if cursor + 8 > len(raw):
            raise ValueError("Owner-local FV overset message is truncated.")
        size = int.from_bytes(raw[cursor : cursor + 8], "big", signed=False)
        cursor += 8
        if size == 0 or cursor + size > len(raw):
            raise ValueError("Owner-local FV overset message has an invalid length.")
        row = json.loads(raw[cursor : cursor + size])
        cursor += size
        if not isinstance(row, dict):
            raise TypeError("Owner-local FV overset message rows must be objects.")
        rows.append(row)
    return rows


def _bits(values: np.ndarray, /) -> list[int]:
    return [int(value) for value in np.asarray(values, dtype=np.float64).view(np.uint64)]


def _from_bits(values: Sequence[int], /) -> np.ndarray:
    return np.asarray(values, dtype=np.uint64).view(np.float64)


def _cell_corners(view: OwnerLocalCellGeometry, /) -> dict[int, tuple[str, np.ndarray]]:
    """Lifted corner coordinates of every resident cell, keyed by stable cell ID."""
    mesh = view.reconstruct_local_geometry()[0]
    if mesh is None:
        return {}
    coordinates = np.asarray(mesh.coordinates, dtype=np.float64)
    corners: dict[int, tuple[str, np.ndarray]] = {}
    for block in mesh.blocks:
        if not isinstance(block, CellBlock):
            raise TypeError("Owner-local FV overset requires homogeneous cell blocks.")
        rows = np.asarray(block.vertices, dtype=np.int64)
        for cell_id, row in zip(
            np.asarray(block.global_ids, dtype=np.int64).tolist(), rows, strict=True
        ):
            corners[int(cell_id)] = (block.cell_kind, coordinates[row])
    return corners


def _fringe_submesh(view: OwnerLocalCellGeometry, cell_ids: np.ndarray, /) -> CellMesh:
    """Compact carrier of the selected receptor cells with their own vertex rows."""
    mesh = view.reconstruct_local_geometry()[0]
    if mesh is None:
        raise ValueError("Fringe receptor cells lack their owner-local carrier.")
    return _cell_submesh(mesh, cell_ids)


def _cell_submesh(mesh: CellMesh, cell_ids: np.ndarray, /) -> CellMesh:
    """Compact submesh of the selected cells with their own vertex rows."""
    wanted = set(int(value) for value in cell_ids.tolist())
    coordinates = np.asarray(mesh.coordinates, dtype=np.float64)
    vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    selected_blocks: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    used_rows: set[int] = set()
    for block in mesh.blocks:
        if not isinstance(block, CellBlock):
            raise TypeError("Owner-local FV overset requires homogeneous cell blocks.")
        block_ids = np.asarray(block.global_ids, dtype=np.int64)
        mask = np.asarray([int(value) in wanted for value in block_ids], dtype=np.bool_)
        if not np.any(mask):
            continue
        rows = np.asarray(block.vertices, dtype=np.int64)[mask]
        used_rows.update(int(value) for value in rows.reshape(-1))
        selected_blocks.append((block.name, block.cell_kind, rows, block_ids[mask]))
    order = np.asarray(sorted(used_rows), dtype=np.int64)
    remap = {int(row): index for index, row in enumerate(order.tolist())}
    blocks = tuple(
        CellBlock(
            name,
            kind,
            np.vectorize(remap.__getitem__, otypes=[np.int64])(rows),
            global_ids=ids,
        )
        for name, kind, rows, ids in selected_blocks
    )
    return CellMesh(coordinates[order], blocks, vertex_global_ids=vertex_ids[order])


def _unique_receptor_faces(
    geometry: UnstructuredFiniteVolumeDiscretization,
    route_receptor_cells: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Select one explicitly oriented, partition-independent face per receptor.

    Full-dimensional cells use the exact sign of outward first-coordinate area.
    Embedded triangles use their native directed edge incidence ordered by
    quotient endpoint identities. In either case opposite incidences cannot
    both select a face; the quotient face key resolves remaining choices.
    """
    receptor_cells = np.asarray(route_receptor_cells, dtype=np.int32)
    neighbor_cells = np.asarray(geometry.neighbor_cells, dtype=np.int32)
    owner_cells = np.asarray(geometry.owner_cells, dtype=np.int32)
    connectivity = geometry.connectivity
    if isinstance(connectivity, PolygonalConnectivity):
        vertices_by_face = np.asarray(connectivity.edges, dtype=np.int64)
    elif isinstance(connectivity, TetrahedralConnectivity):
        vertices_by_face = np.asarray(connectivity.faces, dtype=np.int64)
    elif isinstance(connectivity, PolyhedralConnectivity):
        offsets = np.asarray(connectivity.face_vertex_offsets, dtype=np.int64)
        values = np.asarray(connectivity.face_vertex_values, dtype=np.int64)
        vertices_by_face = tuple(
            values[offsets[i] : offsets[i + 1]] for i in range(offsets.size - 1)
        )
    else:
        raise TypeError("Owner-local FV receptor faces require native face topology.")
    vertex_ids = np.asarray(geometry.vertex_global_ids, dtype=np.int64)
    points = np.asarray(geometry.vertices)
    exact_points = [
        tuple(Fraction.from_float(float(value)) for value in point) for point in points
    ]
    missing_periodic_rows: set[int] = set()
    if geometry.owner_local_view is not None:
        view = geometry.owner_local_view
        parts = (
            view.parts if isinstance(view, OwnerLocalCompositeCellGeometry) else (view,)
        )
        vertex_rows = {int(identifier): row for row, identifier in enumerate(vertex_ids)}
        for part in parts:
            if part.exact_vertex_coordinates is None:
                if part.periodic_topology_id is not None:
                    missing_periodic_rows.update(
                        vertex_rows[int(identifier)]
                        for identifier in np.asarray(part.vertex_ids, dtype=np.int64)
                    )
                continue
            for identifier, point in zip(
                np.asarray(part.vertex_ids, dtype=np.int64),
                part.exact_vertex_coordinates,
                strict=True,
            ):
                exact_points[vertex_rows[int(identifier)]] = tuple(point)
    frames = (
        None
        if geometry.owner_local_view is None
        else _owner_local_periodic_vertex_frames(geometry.owner_local_view, vertex_ids)
    )
    topology_ids = (
        np.arange(owner_cells.size, dtype=np.int64)
        if geometry.face_topology_ids is None
        else np.asarray(geometry.face_topology_ids, dtype=np.int64)
    )
    neighbor_topology_ids = (
        topology_ids
        if geometry.neighbor_face_topology_ids is None
        else np.asarray(geometry.neighbor_face_topology_ids, dtype=np.int64)
    )
    owner_signs = np.asarray(geometry.owner_signs, dtype=np.int32)

    def owner_area_sign(face: int, /) -> int:
        rows = vertices_by_face[int(topology_ids[face])]
        if isinstance(connectivity, PolygonalConnectivity) and points.shape[1] == 3:
            # Embedded triangles use their oriented edge boundary, rather than
            # a global ambient direction that may be normal to the surface.
            # Quotient endpoint order is unchanged by a common lattice shift.
            endpoints: list[tuple[int, tuple[int, ...]]]
            if frames is None or np.all(frames.parts[rows] < 0):
                endpoints = [(int(vertex_ids[row]), ()) for row in rows]
            else:
                if np.any(frames.parts[rows] != frames.parts[rows[0]]):
                    raise ValueError("A receptor edge mixes periodic vertex frames.")
                endpoints = []
                for row in rows:
                    winding = frames.windings[int(row)]
                    if winding is None:
                        raise ValueError(
                            "A periodic receptor edge lacks vertex windings."
                        )
                    endpoints.append(
                        (int(frames.roots[row]), tuple(int(value) for value in winding))
                    )
            direction = (endpoints[0] < endpoints[1]) - (endpoints[0] > endpoints[1])
            if direction == 0:
                raise ValueError(
                    "A receptor edge has indistinguishable quotient endpoints."
                )
            return int(owner_signs[face]) * direction
        if any(int(row) in missing_periodic_rows for row in rows):
            raise ValueError("Periodic receptor faces require exact source vertices.")
        vertices = [exact_points[int(row)] for row in rows]
        if isinstance(connectivity, PolygonalConnectivity):
            if len(vertices[0]) != 2:
                raise ValueError(
                    "Polygonal receptor faces require 2D or embedded 3D cells."
                )
            component = vertices[1][1] - vertices[0][1]
        else:
            component = sum(
                (
                    first[1] * second[2] - first[2] * second[1]
                    for first, second in zip(
                        vertices, vertices[1:] + vertices[:1], strict=True
                    )
                ),
                Fraction(0),
            )
        return int(owner_signs[face]) * _sign(component)

    def face_key(face: int, is_owner: bool, /) -> tuple[Any, ...]:
        topology = topology_ids[face] if is_owner else neighbor_topology_ids[face]
        rows = np.asarray(vertices_by_face[int(topology)], dtype=np.int64)
        if frames is None or np.all(frames.parts[rows] < 0):
            return tuple(sorted(int(vertex_ids[row]) for row in rows))
        if np.any(frames.parts[rows] != frames.parts[rows[0]]):
            raise ValueError("A receptor face mixes periodic vertex frames.")
        windings: list[np.ndarray] = []
        for row in rows:
            winding = frames.windings[int(row)]
            if winding is None:
                raise ValueError("A periodic receptor face lacks vertex windings.")
            windings.append(winding)
        return min(
            tuple(
                sorted(
                    (
                        int(frames.roots[row]),
                        tuple(int(value) for value in winding - anchor),
                    )
                    for row, winding in zip(rows, windings, strict=True)
                )
            )
            for anchor in windings
        )

    faces_by_cell: dict[int, list[tuple[int, bool]]] = {}
    for face, (owner, neighbor) in enumerate(
        zip(owner_cells, neighbor_cells, strict=True)
    ):
        faces_by_cell.setdefault(int(owner), []).append((face, True))
        if neighbor >= 0:
            faces_by_cell.setdefault(int(neighbor), []).append((face, False))
    route_face_ids = np.full(receptor_cells.shape, -1, dtype=np.int32)
    orientation = np.empty(receptor_cells.shape, dtype=np.int8)
    sign_by_face: dict[int, int] = {}
    for route, cell in enumerate(receptor_cells.tolist()):
        candidates = []
        for face, is_owner in faces_by_cell.get(cell, ()):
            if face not in sign_by_face:
                sign_by_face[face] = owner_area_sign(face)
            side = 1 if is_owner else -1
            if side * sign_by_face[face] > 0:
                candidates.append((face_key(face, is_owner), face, side))
        if not candidates:
            raise ValueError(
                "Owner-local FV receptor cell has no canonically positive "
                "face incidence; a closed consistently oriented cell is required."
            )
        candidates.sort(key=lambda item: item[0])
        if len(candidates) > 1 and candidates[0][0] == candidates[1][0]:
            raise ValueError(
                "Owner-local FV receptor face quotient identity is ambiguous."
            )
        _, route_face_ids[route], orientation[route] = candidates[0]
    if np.unique(route_face_ids).size != route_face_ids.size:
        raise ValueError("Owner-local FV receptor routes do not identify distinct faces.")
    face_points = np.asarray(geometry.face_quadrature_points)[route_face_ids]
    area_vectors = np.asarray(geometry.area_vectors)[route_face_ids]
    face_measures = np.asarray(geometry.face_quadrature_weights)[route_face_ids]
    if geometry.periodic_face_translations is not None:
        # A receptor on the neighbor side of a periodic seam sees the face at its
        # own lattice image.
        translations = np.asarray(geometry.periodic_face_translations)[route_face_ids]
        face_points = (
            face_points
            + np.where(orientation[:, None] < 0.0, translations, 0.0)[:, None, :]
        )
    normals = np.broadcast_to(
        orientation[:, None, None]
        * (area_vectors / np.asarray(geometry.face_measures)[route_face_ids, None])[
            :, None, :
        ],
        face_points.shape,
    )
    return route_face_ids, face_points, normals, face_measures, orientation


def _periodic_lattice(view: OwnerLocalCellGeometry, /) -> PeriodicCell | None:
    """The authored periodic lattice of a periodic owner-local view, if any."""
    from ._periodic import PeriodicPointOrbits
    from .providers._native_periodic import NativePeriodicSource

    source = view.source_value
    if (
        view.periodic_lift_matrix is None
        or not isinstance(source, NativePeriodicSource)
        or not isinstance(source.domain, PeriodicPointOrbits)
    ):
        return None
    if source.domain.cell.cell_id != view.periodic_lift_id:
        raise ValueError("Periodic donor view does not bind its source lattice.")
    return source.domain.cell


def _transformed_fringe_submesh(
    fringe_mesh: CellMesh,
    donor_spec: OversetPartSpec,
    receptor_spec: OversetPartSpec,
    /,
) -> CellMesh:
    """Place fringe receptor cells into the donor part's physical coordinate frame."""
    if donor_spec.image_rotation is None and receptor_spec.image_rotation is None:
        return fringe_mesh
    coordinates = np.asarray(fringe_mesh.coordinates, dtype=np.float64)
    rotation, _ = _relative_image(donor_spec, receptor_spec, coordinates.shape[1])
    transformed = _to_source(coordinates, donor_spec, receptor_spec)
    if float(np.linalg.det(rotation)) >= 0.0:
        return CellMesh(
            transformed,
            fringe_mesh.blocks,
            vertex_global_ids=fringe_mesh.vertex_global_ids,
        )
    # Reflections invert cell orientation; reverse winding to preserve positive measure.
    flipped_blocks: list[CellBlock] = []
    for block in fringe_mesh.blocks:
        if not isinstance(block, CellBlock):
            raise TypeError("Owner-local FV overset requires homogeneous blocks.")
        verts = np.asarray(block.vertices, dtype=np.int64).copy()
        if fringe_mesh.topological_dimension == 2:
            verts = verts[:, ::-1]
        elif block.cell_kind == "tetrahedron":
            verts[:, [0, 1]] = verts[:, [1, 0]]
        else:
            raise ValueError(
                "Improper orthogonal image maps are unsupported for non-simplicial 3D FV overlap."
            )
        flipped_blocks.append(
            CellBlock(
                block.name,
                block.cell_kind,
                verts,
                global_ids=block.global_ids,
            )
        )
    return CellMesh(
        transformed,
        tuple(flipped_blocks),
        vertex_global_ids=fringe_mesh.vertex_global_ids,
    )


def _periodic_image_overlap(
    donor_mesh: CellMesh,
    fringe_mesh: CellMesh,
    lattice: PeriodicCell | None,
    /,
) -> tuple[dict[int, list[tuple[int, float]]], str, set[int]]:
    """Physical overlap of fringe cells with resident donor lifts over all images.

    Each fringe cell is translated by every lattice image that can meet the
    donor carrier's lifted extent; overlaps are summed per receptor cell and
    donor cell, and every fringe cell must be covered exactly once.
    """
    vectors = (
        np.zeros((0, fringe_mesh.ambient_dimension), dtype=np.float64)
        if lattice is None
        else np.asarray(lattice.vectors, dtype=np.float64)
    )
    shifts: list[tuple[int, ...]] = [tuple(0 for _ in range(vectors.shape[0]))]
    if lattice is not None:
        donor_fractional = np.asarray(
            lattice.fractional(np.asarray(donor_mesh.coordinates)), dtype=np.float64
        )
        fringe_fractional = np.asarray(
            lattice.fractional(np.asarray(fringe_mesh.coordinates)), dtype=np.float64
        )
        ranges = [
            range(
                int(np.floor(low - high_f)),
                int(np.ceil(high - low_f)) + 1,
            )
            for low, high, low_f, high_f in zip(
                donor_fractional.min(axis=0),
                donor_fractional.max(axis=0),
                fringe_fractional.min(axis=0),
                fringe_fractional.max(axis=0),
                strict=True,
            )
        ]
        shifts = [tuple(int(value) for value in shift) for shift in product(*ranges)]
    coordinates = np.asarray(fringe_mesh.coordinates, dtype=np.float64)
    # Image copies are a local scratch mesh: sequential identities keep the
    # common-refinement CSR grouped in row order.
    image_coordinates: list[np.ndarray] = []
    image_blocks: list[CellBlock] = []
    receptor_of_copy: dict[int, int] = {}
    base = 0
    next_cell = 0
    for shift in shifts:
        translation = np.asarray(shift, dtype=np.float64) @ vectors
        image_coordinates.append(coordinates + translation)
        for block in fringe_mesh.blocks:
            if not isinstance(block, CellBlock):
                raise TypeError("Owner-local FV overset requires homogeneous blocks.")
            receptor_ids = np.asarray(block.global_ids, dtype=np.int64)
            copy_ids = np.arange(next_cell, next_cell + receptor_ids.size, dtype=np.int64)
            next_cell += receptor_ids.size
            receptor_of_copy.update(
                zip(copy_ids.tolist(), receptor_ids.tolist(), strict=True)
            )
            image_blocks.append(
                CellBlock(
                    f"{block.name}/image-{'_'.join(str(value) for value in shift)}",
                    block.cell_kind,
                    np.asarray(block.vertices, dtype=np.int64) + base,
                    global_ids=copy_ids,
                )
            )
        base += coordinates.shape[0]
    images = CellMesh(
        np.concatenate(image_coordinates, axis=0),
        tuple(image_blocks),
        vertex_global_ids=np.arange(base, dtype=np.int64),
    )
    policy = CommonRefinementPolicy(coverage=CommonRefinementCoverage.PARTIAL)
    refinement = prepare_common_refinement(donor_mesh, images, policy=policy)
    if refinement.status is not CommonRefinementStatus.SUCCESS:
        return {}, refinement.status.name, set()
    source_ids = np.asarray(refinement.source_cell_global_ids, dtype=np.int64)
    target_ids = np.asarray(refinement.target_cell_global_ids, dtype=np.int64)
    target_offsets = np.asarray(refinement.target_offsets, dtype=np.int64)
    source_routes = np.asarray(refinement.source_cells, dtype=np.int64)
    volumes = np.asarray(refinement.volumes, dtype=np.float64)
    target_measures = np.asarray(refinement.target_measures, dtype=np.float64)
    covered: dict[int, float] = {}
    measure_of: dict[int, float] = {}
    by_receptor: dict[int, dict[int, float]] = {}
    for target_row, copy_id in enumerate(target_ids.tolist()):
        receptor_id = receptor_of_copy[int(copy_id)]
        measure_of[receptor_id] = float(target_measures[target_row])
        start, stop = (
            int(value) for value in target_offsets[target_row : target_row + 2]
        )
        for source_row, volume in zip(
            source_routes[start:stop].tolist(), volumes[start:stop].tolist(), strict=True
        ):
            donor_id = int(source_ids[source_row])
            row = by_receptor.setdefault(receptor_id, {})
            row[donor_id] = row.get(donor_id, 0.0) + float(volume)
            covered[receptor_id] = covered.get(receptor_id, 0.0) + float(volume)
    diameter_of: dict[int, float] = {}
    for block in fringe_mesh.blocks:
        if not isinstance(block, CellBlock):
            raise TypeError("Owner-local FV overset requires homogeneous blocks.")
        block_verts = np.asarray(block.vertices, dtype=np.int64)
        for cell_id, row_verts in zip(
            np.asarray(block.global_ids, dtype=np.int64).tolist(),
            block_verts,
            strict=True,
        ):
            pts = coordinates[row_verts]
            extent = np.max(pts, axis=0) - np.min(pts, axis=0)
            diameter_of[int(cell_id)] = float(np.linalg.norm(extent))
    dimension = fringe_mesh.topological_dimension
    eps = float(np.finfo(np.float64).eps)
    uncovered: set[int] = set()
    for receptor_id in diameter_of:
        measure = measure_of.get(receptor_id)
        if measure is None:
            uncovered.add(receptor_id)
            continue
        diameter = diameter_of[receptor_id]
        tolerance = policy.coverage_tolerance * measure + 64.0 * eps * (
            diameter**dimension
        )
        defect = covered.get(receptor_id, 0.0) - measure
        if defect > tolerance:
            return {}, "double coverage", set()
        if not by_receptor.get(receptor_id) or -defect > tolerance:
            uncovered.add(receptor_id)
    routes = {
        receptor_id: sorted(row.items()) for receptor_id, row in by_receptor.items()
    }
    return routes, "gap" if uncovered else "covered", uncovered


def _serve_request_lattice_translation(
    point: np.ndarray | None,
    images: np.ndarray | None,
    cell_corners: np.ndarray,
    request_row: int,
    cell_id: int,
    block_name: str,
    block_locations: dict[str, tuple[np.ndarray, dict[int, list[CellInverseRefusal]]]],
    local_rows_tuple: tuple[int, ...],
    start: int,
    stop: int,
    /,
) -> np.ndarray:
    """Preserve typed inverse refusals and pick the first certified donor lattice image."""
    if point is None or images is None:
        # Frontier requests carry no requester point; overlap is evaluated
        # over every lattice image, so the owner's own lift suffices.
        translation = np.zeros((cell_corners.shape[1],), dtype=np.float64)
    else:
        candidate_cells, refusals_by_point = block_locations[block_name]
        local_row_set = set(local_rows_tuple)
        request_refusals = [
            refusal
            for image_row in range(start, stop)
            for refusal in refusals_by_point.get(image_row, ())
            if refusal.cell in local_row_set
        ]
        if request_refusals or not bool(np.all(np.isfinite(images))):
            # Every lattice image is one query of this request row.
            raise CellLocationRefusalError(
                f"Donor cell {cell_id} of block {block_name!r} has an undecided "
                "inverse map at its requester's point; refusal points index "
                "this owner's donor-cell requests and cells the block's local "
                "cells.",
                tuple(
                    sorted(
                        (
                            CellInverseRefusal(
                                request_row,
                                refusal.cell,
                                refusal.reason,
                                refusal.lower,
                                refusal.upper,
                                refusal.witness,
                            )
                            for refusal in request_refusals
                        ),
                        key=lambda refusal: (refusal.point, refusal.cell),
                    )
                ),
            )
        request_candidates = candidate_cells[start:stop]
        if len(local_rows_tuple) == 1:
            found = np.flatnonzero(
                np.any(request_candidates == local_rows_tuple[0], axis=1)
            )
        else:
            found = np.flatnonzero(
                np.any(np.isin(request_candidates, local_rows_tuple), axis=1)
            )
        if found.size == 0:
            raise ValueError(
                "A requested donor cell does not contain its requester's point in "
                "any lattice image."
            )
        translation = images[int(found[0])] - point[0]
    return translation


def _serve_requests(
    donor_view: OwnerLocalCellGeometry,
    donor_status: Mapping[int, int],
    corners: Mapping[int, tuple[str, np.ndarray]],
    requests: Sequence[Mapping[str, Any]],
    rank: int,
    /,
) -> list[dict[str, Any]]:
    """Place requested owned donor cells into each requester's lifted frame."""
    owned = {
        int(identifier)
        for identifier, is_owned in zip(
            np.asarray(donor_view.cell_ids, dtype=np.int64).tolist(),
            np.asarray(donor_view.owned, dtype=np.bool_).tolist(),
            strict=True,
        )
        if is_owned
    }
    graph_ids = np.asarray(donor_view.owned_cell_ids, dtype=np.int64)
    graph_row = {int(value): row for row, value in enumerate(graph_ids.tolist())}
    offsets = np.asarray(donor_view.cell_neighbor_offsets, dtype=np.int64)
    neighbor_ids = np.asarray(donor_view.cell_neighbor_ids, dtype=np.int64)
    neighbor_owners = np.asarray(donor_view.cell_neighbor_owner_ranks, dtype=np.int32)
    cell_block_info: dict[int, tuple[str, Any, list[int]]] = {}
    block_cell_counts: dict[str, int] = {}
    for block in donor_view.blocks:
        block_ids = np.asarray(block.cell_ids, dtype=np.int64)
        block_cell_counts[block.name] = block_ids.size
        for local_row, identifier in enumerate(block_ids.tolist()):
            key = int(identifier)
            existing = cell_block_info.get(key)
            if existing is None:
                cell_block_info[key] = (block.name, block, [local_row])
            elif existing[0] == block.name:
                existing[2].append(local_row)

    frame_cache: dict[
        tuple[str, int], tuple[PeriodicCell, np.ndarray, np.ndarray, float] | None
    ] = {}
    prepared_requests: list[
        tuple[
            int,
            int,
            str,
            np.ndarray,
            str,
            tuple[int, ...],
            tuple[PeriodicCell, np.ndarray, np.ndarray, float] | None,
            np.ndarray | None,
            np.ndarray | None,
            int,
            int,
        ]
    ] = []
    block_masks: dict[str, np.ndarray] = {}
    block_image_chunks: dict[str, list[np.ndarray]] = {}
    block_image_totals: dict[str, int] = {}
    first_validation_error: ValueError | None = None

    for request_row, request in enumerate(requests):
        cell_id = int(request["cell"])
        if cell_id not in owned or cell_id not in corners:
            first_validation_error = ValueError(
                "A donor-cell request reached a rank that does not own it."
            )
            break
        block_entry = cell_block_info.get(cell_id)
        if block_entry is None:
            first_validation_error = ValueError(
                "A donor-cell request reached a rank that does not own it."
            )
            break
        kind, cell_corners = corners[cell_id]
        block_name, block, local_rows = block_entry
        frame_key = (block_name, cell_id)
        if frame_key not in frame_cache:
            mask = np.zeros((block_cell_counts[block_name],), dtype=np.bool_)
            mask[local_rows] = True
            frame_cache[frame_key] = _periodic_donor_image_frame(donor_view, block, mask)
        frame = frame_cache[frame_key]
        if request["point"] is None:
            point: np.ndarray | None = None
            images: np.ndarray | None = None
            start, stop = 0, 0
        else:
            point = _from_bits(request["point"])[None, :]
            images = _periodic_donor_images(frame, point)
            union_mask = block_masks.get(block_name)
            if union_mask is None:
                union_mask = np.zeros((block_cell_counts[block_name],), dtype=np.bool_)
                block_masks[block_name] = union_mask
                block_image_chunks[block_name] = []
                block_image_totals[block_name] = 0
            union_mask[local_rows] = True
            start = block_image_totals[block_name]
            stop = start + images.shape[0]
            block_image_chunks[block_name].append(images)
            block_image_totals[block_name] = stop
        prepared_requests.append(
            (
                request_row,
                cell_id,
                kind,
                cell_corners,
                block_name,
                tuple(local_rows),
                frame,
                point,
                images,
                start,
                stop,
            )
        )

    locators: dict[str, PreparedMappedCellLocator] = {}
    block_locations: dict[
        str, tuple[np.ndarray, dict[int, list[CellInverseRefusal]]]
    ] = {}
    for block_name, chunks in block_image_chunks.items():
        locator = locators.get(block_name)
        if locator is None:
            locator = prepare_owner_local_mapped_cell_locator(donor_view, block_name)
            locators[block_name] = locator
        location = locator.locate(
            np.concatenate(chunks, axis=0), cell_mask=block_masks[block_name]
        )
        refusals_by_point: dict[int, list[CellInverseRefusal]] = {}
        for refusal in location.inverse_refusals:
            refusals_by_point.setdefault(refusal.point, []).append(refusal)
        block_locations[block_name] = (
            np.asarray(location.candidate_cells, dtype=np.int32),
            refusals_by_point,
        )

    replies: list[dict[str, Any]] = []
    for (
        request_row,
        cell_id,
        kind,
        cell_corners,
        block_name,
        local_rows_tuple,
        frame,
        point,
        images,
        start,
        stop,
    ) in prepared_requests:
        translation = _serve_request_lattice_translation(
            point,
            images,
            cell_corners,
            request_row,
            cell_id,
            block_name,
            block_locations,
            local_rows_tuple,
            start,
            stop,
        )
        shift = (
            []
            if frame is None
            else [
                int(value)
                for value in np.rint(
                    translation @ np.asarray(frame[0].inverse_vectors, dtype=np.float64)
                ).tolist()
            ]
        )
        neighbors = []
        row = graph_row.get(cell_id)
        if row is not None:
            for neighbor, owner in zip(
                neighbor_ids[offsets[row] : offsets[row + 1]].tolist(),
                neighbor_owners[offsets[row] : offsets[row + 1]].tolist(),
                strict=True,
            ):
                neighbor_corners = corners.get(int(neighbor))
                if neighbor_corners is None:
                    raise ValueError(
                        "A donor owner lacks the resident face neighbor of its cell."
                    )
                neighbors.append(
                    {
                        "cell": int(neighbor),
                        "owner": int(owner),
                        "point": _bits(
                            np.mean(neighbor_corners[1], axis=0) - translation
                        ),
                    }
                )
        replies.append(
            {
                "cell": cell_id,
                "owner": rank,
                "kind": kind,
                "translation": _bits(translation),
                "shift": shift,
                "corners": _bits((cell_corners - translation).reshape(-1)),
                "status": int(donor_status[cell_id]),
                "neighbors": neighbors,
            }
        )
    if first_validation_error is not None:
        raise first_validation_error
    return replies


def _admit_owner_local_fv_views(
    connectivity: OversetConnectivity,
    views: Mapping[str, OwnerLocalCellGeometry],
    donor_name: str,
    receptor_name: str,
    execution_group: ExecutionGroup,
    rank: int,
    axis_name: str,
    /,
) -> tuple[OwnerLocalCellGeometry, OwnerLocalCellGeometry]:
    """Collectively require the exact rank-local views that supplied blanking."""
    local_view_error: str | None = None
    local_view_type_error: TypeError | None = None
    donor_view: OwnerLocalCellGeometry | None = None
    receptor_view: OwnerLocalCellGeometry | None = None
    try:
        if not connectivity.owner_local:
            raise ValueError(
                "Owner-local FV overset requires owner-local overset connectivity."
            )
        if connectivity.assembly.local_rank != rank:
            raise ValueError(
                "Connectivity owner-local rank differs from the execution-group rank."
            )
        if set(views) != {donor_name, receptor_name} or donor_name == receptor_name:
            raise ValueError(
                "Owner-local FV overset requires exactly its donor and receptor."
            )
        donor_candidate = views[donor_name]
        receptor_candidate = views[receptor_name]
        if not isinstance(donor_candidate, OwnerLocalCellGeometry) or not isinstance(
            receptor_candidate, OwnerLocalCellGeometry
        ):
            raise TypeError(
                "Owner-local FV overset parts require OwnerLocalCellGeometry."
            )
        donor_view = donor_candidate
        receptor_view = receptor_candidate
        registered_parts = {part.name: part for part in connectivity.assembly.parts}
        for name, view in ((donor_name, donor_view), (receptor_name, receptor_view)):
            if name not in registered_parts:
                raise ValueError(
                    f"Owner-local FV overset part {name!r} is not registered in connectivity."
                )
            registered_part = registered_parts[name]
            registered_view = registered_part.carrier
            if not isinstance(registered_view, OwnerLocalCellGeometry):
                raise TypeError(
                    f"Connectivity part {name!r} does not carry OwnerLocalCellGeometry."
                )
            blanking = connectivity.blanking_of(name)
            if (
                view.part_name != name
                or view.owner_rank != rank
                or view.part_id != registered_part.part_id
                or view.part_id != blanking.part_id
                or view.local_view_id != registered_view.local_view_id
                or view.source_mesh_id != registered_view.source_mesh_id
                or view.source_topology_id != registered_view.source_topology_id
                or view.source_geometry_id != registered_view.source_geometry_id
                or view.local_geometry_id != registered_view.local_geometry_id
                or view.distribution_id != registered_view.distribution_id
                or not np.array_equal(
                    np.asarray(view.cell_ids, dtype=np.int64),
                    np.asarray(blanking.cell_ids, dtype=np.int64),
                )
            ):
                raise ValueError(
                    f"Supplied local view for part {name!r} does not match the "
                    "connectivity revision that supplied its blanking."
                )
    except TypeError as error:
        local_view_type_error = error
        local_view_error = f"{type(error).__name__}: {error}"
    except Exception as error:
        local_view_error = f"{type(error).__name__}: {error}"
    try:
        _owner_group_fail_with_reasons(
            local_view_error, execution_group, f"{axis_name}_views"
        )
    except ValueError:
        if local_view_type_error is not None:
            raise local_view_type_error
        raise
    if donor_view is None or receptor_view is None:
        raise ValueError("Owner-local FV overset views failed collective validation.")
    return donor_view, receptor_view


def _seed_donor_halo_from_winners(
    connectivity: OversetConnectivity,
    donor_name: str,
    receptor_name: str,
    donor_spec: OversetPartSpec,
    receptor_spec: OversetPartSpec,
    donor_resident: set[int],
    fringe_ids: np.ndarray,
    receptor_mesh: CellMesh | None,
    /,
) -> tuple[dict[int, tuple[int | None, np.ndarray | None]], int]:
    """Seed remote cells from native donor winners of owned fringe vertices."""
    evidence = connectivity.receptors_of(receptor_name)
    donor_index = connectivity.part_index(donor_name)
    winners = {
        int(vertex): int(cell)
        for vertex, found, part, cell in zip(
            np.asarray(evidence.receptor_ids, dtype=np.int64).tolist(),
            np.asarray(evidence.found, dtype=np.bool_).tolist(),
            np.asarray(evidence.donor_parts, dtype=np.int32).tolist(),
            np.asarray(evidence.donor_cells, dtype=np.int64).tolist(),
            strict=True,
        )
        if found and part == donor_index
    }
    pending: dict[int, tuple[int | None, np.ndarray | None]] = {}
    if fringe_ids.size and receptor_mesh is not None:
        vertex_ids = np.asarray(receptor_mesh.vertex_global_ids, dtype=np.int64)
        coordinates = np.asarray(receptor_mesh.coordinates, dtype=np.float64)
        fringe_set = set(fringe_ids.tolist())
        for block in receptor_mesh.blocks:
            if not isinstance(block, CellBlock):
                raise TypeError("Owner-local FV overset requires homogeneous blocks.")
            block_vertices = np.asarray(block.vertices, dtype=np.int64)
            for cell_id, cell_row in zip(
                np.asarray(block.global_ids, dtype=np.int64).tolist(),
                range(block_vertices.shape[0]),
                strict=True,
            ):
                if cell_id not in fringe_set:
                    continue
                for row in block_vertices[cell_row].tolist():
                    winner = winners.get(int(vertex_ids[row]))
                    if winner is None or winner in donor_resident:
                        continue
                    pending.setdefault(
                        winner,
                        (
                            None,
                            _to_source(
                                coordinates[row][None, :], donor_spec, receptor_spec
                            )[0],
                        ),
                    )
    return pending, len(winners)


def _exchange_donor_halo_round(
    donor_view: OwnerLocalCellGeometry,
    donor_status: dict[int, int],
    donor_corners: dict[int, tuple[str, np.ndarray]],
    requests: dict[int, tuple[int | None, np.ndarray | None]],
    donor_resident: set[int],
    ghost_rows: dict[int, dict[str, Any]],
    probed: dict[int, list[dict[str, Any]]],
    members: tuple[int, ...],
    rank: int,
    execution_group: ExecutionGroup,
    axis_name: str,
    expansion_round: int,
    /,
) -> None:
    """Resolve and exchange the round's remote requests, retaining typed refusals."""
    request_ids = np.asarray(sorted(requests), dtype=np.int64)
    unknown = np.asarray(
        [
            identifier
            for identifier in request_ids.tolist()
            if requests[identifier][0] is None
        ],
        dtype=np.int64,
    )
    resolved = donor_view.resolve_owner_ranks(
        unknown,
        execution_group,
        directory_kind="mesh-cells",
        axis_name=f"{axis_name}_owners_{expansion_round}",
    )
    owner_by_id = {
        int(identifier): int(owner)
        for identifier, owner in zip(
            unknown.tolist(), np.asarray(resolved).tolist(), strict=True
        )
    }
    outgoing: list[list[dict[str, Any]]] = [[] for _ in members]
    for identifier in request_ids.tolist():
        known_owner, point = requests[identifier]
        owner = owner_by_id[identifier] if known_owner is None else known_owner
        if owner == rank:
            raise ValueError("A non-resident donor cell is owned by its requester.")
        outgoing[owner].append(
            {"cell": identifier, "point": None if point is None else _bits(point)}
        )
    incoming = _owner_exchange_message_banks(
        tuple(_encode_rows(rows) for rows in outgoing),
        rank,
        execution_group,
        f"{axis_name}_requests_{expansion_round}",
    )
    local_error = None
    local_refusal: CellLocationRefusalError | None = None
    replies_by_requester: list[list[dict[str, Any]]] = [[] for _ in members]
    try:
        for requester, bank in incoming.items():
            try:
                replies_by_requester[requester] = _serve_requests(
                    donor_view,
                    donor_status,
                    donor_corners,
                    _decode_rows(bank),
                    rank,
                )
            except CellLocationRefusalError as refusal:
                raise CellLocationRefusalError(
                    f"Requests from owner {requester}: {refusal}",
                    refusal.inverse_refusals,
                ) from refusal
    except CellLocationRefusalError as refusal:
        local_refusal = refusal
        local_error = f"{type(refusal).__name__}: {refusal}"
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    try:
        _owner_group_fail_with_reasons(
            local_error, execution_group, f"{axis_name}_serve_{expansion_round}"
        )
    except ValueError as failure:
        # Every owner refuses; the owner holding the undecided inverse
        # maps keeps their typed evidence.
        if local_refusal is None:
            raise
        raise CellLocationRefusalError(
            str(failure), local_refusal.inverse_refusals
        ) from local_refusal
    returned = _owner_exchange_message_banks(
        tuple(_encode_rows(rows) for rows in replies_by_requester),
        rank,
        execution_group,
        f"{axis_name}_replies_{expansion_round}",
    )
    for bank in returned.values():
        for reply in _decode_rows(bank):
            identifier = int(reply["cell"])
            if identifier in donor_resident:
                probed[identifier] = list(reply["neighbors"])
                continue
            previous = ghost_rows.get(identifier)
            if previous is not None and previous["translation"] != reply["translation"]:
                raise ValueError("One donor cell is required under two lattice images.")
            ghost_rows[identifier] = reply


def _expand_fv_donor_overlap(
    donor_view: OwnerLocalCellGeometry,
    receptor_view: OwnerLocalCellGeometry,
    donor_spec: OversetPartSpec,
    receptor_spec: OversetPartSpec,
    donor_status: dict[int, int],
    donor_corners: dict[int, tuple[str, np.ndarray]],
    donor_resident: set[int],
    donor_name: str,
    fringe_ids: np.ndarray,
    pending: dict[int, tuple[int | None, np.ndarray | None]],
    winner_count: int,
    members: tuple[int, ...],
    rank: int,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> tuple[dict[int, list[tuple[int, float]]], dict[int, dict[str, Any]]]:
    """Prove fringe coverage, expanding halo rings only after a collective miss."""
    donor_graph_row = {
        int(identifier): row
        for row, identifier in enumerate(
            np.asarray(donor_view.owned_cell_ids, dtype=np.int64).tolist()
        )
    }
    donor_neighbor_offsets = np.asarray(donor_view.cell_neighbor_offsets, dtype=np.int64)
    donor_neighbor_ids = np.asarray(donor_view.cell_neighbor_ids, dtype=np.int64)
    donor_neighbor_owners = np.asarray(
        donor_view.cell_neighbor_owner_ranks, dtype=np.int32
    )
    donor_owner_of = {
        int(identifier): int(owner)
        for identifier, owner in zip(
            np.asarray(donor_view.cell_ids, dtype=np.int64).tolist(),
            np.asarray(donor_view.cell_owner_ranks, dtype=np.int32).tolist(),
            strict=True,
        )
    }
    ghost_rows: dict[int, dict[str, Any]] = {}
    # Face neighbors of resident halo cells, obtained from their owners.
    probed: dict[int, list[dict[str, Any]]] = {}

    def frontier_requests(
        overlap_routes: Mapping[int, Sequence[tuple[int, float]]],
        uncovered: set[int],
        /,
    ) -> dict[int, tuple[int | None, np.ndarray | None]]:
        """Face neighbors of donor cells meeting uncovered fringe cells."""
        requests: dict[int, tuple[int | None, np.ndarray | None]] = {}
        frontier = sorted(
            {
                donor_id
                for receptor_id in uncovered
                for donor_id, _ in overlap_routes.get(receptor_id, ())
            }
        )
        for donor_id in frontier:
            neighbors: list[tuple[int, int, np.ndarray | None]] = []
            if donor_id in ghost_rows:
                rows = ghost_rows[donor_id]["neighbors"]
            elif donor_id in probed:
                rows = probed[donor_id]
            elif donor_id in donor_graph_row:
                row = donor_graph_row[donor_id]
                rows = []
                neighbors.extend(
                    (int(neighbor), int(owner), None)
                    for neighbor, owner in zip(
                        donor_neighbor_ids[
                            donor_neighbor_offsets[row] : donor_neighbor_offsets[row + 1]
                        ].tolist(),
                        donor_neighbor_owners[
                            donor_neighbor_offsets[row] : donor_neighbor_offsets[row + 1]
                        ].tolist(),
                        strict=True,
                    )
                )
            else:
                # A resident halo cell: its owner reports its face neighbors.
                requests.setdefault(donor_id, (donor_owner_of[donor_id], None))
                continue
            neighbors.extend(
                (int(item["cell"]), int(item["owner"]), _from_bits(item["point"]))
                for item in rows
            )
            for neighbor, owner, point in neighbors:
                if neighbor in donor_resident or neighbor in ghost_rows:
                    continue
                requests.setdefault(neighbor, (owner, point))
        return requests

    expansion_round = 0
    while True:
        ghosts = _ghost_cells(donor_name, ghost_rows)
        overlap_routes: dict[int, list[tuple[int, float]]] = {}
        uncovered: set[int] = set()
        requests: dict[int, tuple[int | None, np.ndarray | None]] = {}
        coverage_status = "covered"
        local_error = None
        try:
            if fringe_ids.size:
                union = owner_local_union_mesh(((donor_name, donor_view),), ghosts)
                # Blanked donor cells are not physical donors.
                live_donors = np.asarray(
                    [
                        identifier
                        for identifier in sorted(donor_resident.union(ghost_rows))
                        if (
                            int(ghost_rows[identifier]["status"])
                            if identifier in ghost_rows
                            else donor_status[identifier]
                        )
                        != int(OversetCellStatus.HOLE)
                    ],
                    dtype=np.int64,
                )
                if union is None or live_donors.size == 0:
                    covered = False
                    coverage_status = "no donor carrier"
                else:
                    overlap_routes, coverage_status, uncovered = _periodic_image_overlap(
                        _cell_submesh(union, live_donors),
                        _transformed_fringe_submesh(
                            _fringe_submesh(receptor_view, fringe_ids),
                            donor_spec,
                            receptor_spec,
                        ),
                        _periodic_lattice(donor_view),
                    )
                    covered = coverage_status == "covered"
            else:
                covered = True
            if not covered:
                requests = {
                    **frontier_requests(overlap_routes, uncovered),
                    **pending,
                }
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
            covered = False
        _owner_group_fail_with_reasons(
            local_error, execution_group, f"{axis_name}_coverage_{expansion_round}"
        )
        pending = {}
        flags = np.asarray(
            _owner_group_allgather(
                np.asarray((int(covered), len(requests)), dtype=np.int64),
                execution_group,
                f"{axis_name}_round_{expansion_round}",
            ),
            dtype=np.int64,
        ).reshape((len(members), 2))
        if np.all(flags[:, 0] == 1):
            break
        if not np.any(flags[:, 1]):
            _owner_group_fail_with_reasons(
                "Owner-local FV overlap cannot cover its fringe receptors: no owner "
                "holds a further donor cell "
                f"(round {expansion_round}, {fringe_ids.size} fringe cells, "
                f"{len(donor_resident)} resident and {len(ghost_rows)} remote donor "
                f"cells, {winner_count} native winners, coverage {coverage_status})."
                if not covered
                else None,
                execution_group,
                f"{axis_name}_exhausted_{expansion_round}",
            )
            raise RuntimeError("Owner-local FV donor halo expansion stalled.")
        _exchange_donor_halo_round(
            donor_view,
            donor_status,
            donor_corners,
            requests,
            donor_resident,
            ghost_rows,
            probed,
            members,
            rank,
            execution_group,
            axis_name,
            expansion_round,
        )
        expansion_round += 1
    return overlap_routes, ghost_rows


def _build_owner_local_fv_overlap_plan(
    geometry: UnstructuredFiniteVolumeDiscretization,
    connectivity: OversetConnectivity,
    ghost_rows: dict[int, dict[str, Any]],
    donor_resident: set[int],
    donor_status: dict[int, int],
    receptor_cells: np.ndarray,
    receptor_status: dict[int, int],
    fringe_ids: np.ndarray,
    overlap_routes: dict[int, list[tuple[int, float]]],
    /,
) -> UnstructuredOversetPlan:
    """Bind overlap routes and signed receptor faces to the prepared composite layout."""
    row_by_id = {
        int(identifier): row
        for row, identifier in enumerate(
            np.asarray(geometry.cell_global_ids, dtype=np.int64).tolist()
        )
    }
    ghost_status = {
        identifier: int(reply["status"]) for identifier, reply in ghost_rows.items()
    }
    donor_ids = set(donor_resident).union(ghost_rows)
    receptor_ids = set(receptor_cells.tolist())
    count = geometry.cell_count
    donor_fringe = np.zeros((count,), dtype=np.bool_)
    donor_part = np.zeros((count,), dtype=np.bool_)
    receptor_hole = np.zeros((count,), dtype=np.bool_)
    receptor_fringe = np.zeros((count,), dtype=np.bool_)
    for identifier, row in row_by_id.items():
        if identifier in donor_ids:
            status = ghost_status.get(identifier, donor_status.get(identifier))
            if status is None:
                raise ValueError("Native blanking omits a composite donor cell.")
            donor_part[row] = True
            receptor_hole[row] = status == int(OversetCellStatus.HOLE)
            donor_fringe[row] = status == int(OversetCellStatus.FRINGE)
        elif identifier in receptor_ids:
            status = receptor_status[identifier]
            receptor_hole[row] = status == int(OversetCellStatus.HOLE)
            receptor_fringe[row] = status == int(OversetCellStatus.FRINGE)
    expected_fringe = [int(value) for value in fringe_ids.tolist()]
    if sorted(overlap_routes) != expected_fringe or any(
        not overlap_routes[receptor_id] for receptor_id in expected_fringe
    ):
        raise ValueError(
            "Owner-local FV overlap did not produce a nonempty route for every owned fringe cell."
        )
    route_cells: list[int] = []
    offsets = [0]
    donors: list[int] = []
    measures: list[float] = []
    route_receptor_cells: list[int] = []
    for receptor_id in sorted(overlap_routes):
        receptor_row = row_by_id[receptor_id]
        route_cells.append(receptor_row)
        for donor_id, volume in overlap_routes[receptor_id]:
            donors.append(row_by_id[donor_id])
            measures.append(volume)
            route_receptor_cells.append(receptor_row)
        offsets.append(len(donors))
    face_ids = face_points = face_normals = face_measures = face_cells = None
    face_orientations = None
    route_faces = None
    if route_cells:
        # One distinct certified face per routed receptor cell; every overlap
        # route of that cell supplies its weighted donor trace to that face.
        face_cells = np.asarray(route_cells, dtype=np.int32)
        face_ids, face_points, face_normals, face_measures, face_orientations = (
            _unique_receptor_faces(geometry, face_cells)
        )
        face_of_cell = {int(cell): face for face, cell in enumerate(route_cells)}
        route_faces = np.asarray(
            [face_of_cell[int(cell)] for cell in route_receptor_cells], dtype=np.int32
        )
    return UnstructuredOversetPlan(
        geometry,
        geometry,
        np.asarray(route_cells, dtype=np.int32),
        np.asarray(offsets, dtype=np.int32),
        np.asarray(donors, dtype=np.int32),
        np.asarray(measures, dtype=np.float64),
        native_connectivity_id=connectivity.connectivity_id,
        # Donor and receptor share one compiled layout: every non-hole row is
        # active on both sides, and only donor-part rows are eligible donors.
        donor_active_mask=~receptor_hole,
        donor_hole_mask=receptor_hole,
        donor_fringe_mask=donor_fringe,
        donor_eligible_mask=donor_part & ~receptor_hole,
        receptor_active_mask=~receptor_hole,
        receptor_hole_mask=receptor_hole,
        receptor_fringe_mask=receptor_fringe,
        receptor_face_ids=face_ids,
        receptor_face_points=face_points,
        receptor_face_normals=face_normals,
        receptor_face_measures=face_measures,
        receptor_face_cells=face_cells,
        receptor_face_orientations=face_orientations,
        receptor_route_faces=route_faces,
    )


def prepare_owner_local_finite_volume_overset(
    connectivity: OversetConnectivity,
    views: Mapping[str, OwnerLocalCellGeometry],
    donor_name: str,
    receptor_name: str,
    execution_group: ExecutionGroup,
    /,
    *,
    component_names: Sequence[str],
    field_name: str = "state",
    axis_name: str = "owner_local_fv_overset",
) -> OwnerLocalFiniteVolumeOverset:
    """Prepare one owner-local conservative FV overset coupling.

    Donor and receptor parts are compiled as one composite local layout. Each
    rank's owned fringe receptor cells must be covered by donor cells resident
    in that layout; missing coverage is closed collectively by fetching the
    native donor winners of the fringe receptor points from their owners, placed
    in this rank's lattice image, and then their face-neighbor rings, until the
    local common refinement covers every fringe cell. Expansion stops with a
    collective refusal only when a round can add no donor cell.
    """
    if not isinstance(connectivity, OversetConnectivity):
        raise TypeError("connectivity must be OversetConnectivity.")
    if not isinstance(execution_group, ExecutionGroup):
        raise TypeError("execution_group must be ExecutionGroup.")
    members = execution_group.spec.process_indices
    rank = members.index(jax.process_index())
    donor_view, receptor_view = _admit_owner_local_fv_views(
        connectivity, views, donor_name, receptor_name, execution_group, rank, axis_name
    )
    spec_by_name = {spec.part_name: spec for spec in connectivity.specs}
    donor_spec, receptor_spec = spec_by_name[donor_name], spec_by_name[receptor_name]

    def statuses(name: str, /) -> dict[int, int]:
        blanking = connectivity.blanking_of(name)
        return {
            int(identifier): int(status)
            for identifier, status in zip(
                np.asarray(blanking.cell_ids, dtype=np.int64).tolist(),
                np.asarray(blanking.cell_status, dtype=np.int32).tolist(),
                strict=True,
            )
        }

    donor_status = statuses(donor_name)
    receptor_status = statuses(receptor_name)
    receptor_cells = np.asarray(receptor_view.cell_ids, dtype=np.int64)
    receptor_owned = np.asarray(receptor_view.owned, dtype=np.bool_)
    fringe_ids = np.asarray(
        sorted(
            int(identifier)
            for identifier, owned in zip(
                receptor_cells.tolist(), receptor_owned.tolist(), strict=True
            )
            if owned and receptor_status[int(identifier)] == int(OversetCellStatus.FRINGE)
        ),
        dtype=np.int64,
    )
    donor_corners = _cell_corners(donor_view)
    donor_resident = set(np.asarray(donor_view.cell_ids, dtype=np.int64).tolist())
    receptor_mesh = receptor_view.reconstruct_local_geometry()[0]

    pending, winner_count = _seed_donor_halo_from_winners(
        connectivity,
        donor_name,
        receptor_name,
        donor_spec,
        receptor_spec,
        donor_resident,
        fringe_ids,
        receptor_mesh,
    )
    overlap_routes, ghost_rows = _expand_fv_donor_overlap(
        donor_view,
        receptor_view,
        donor_spec,
        receptor_spec,
        donor_status,
        donor_corners,
        donor_resident,
        donor_name,
        fringe_ids,
        pending,
        winner_count,
        members,
        rank,
        execution_group,
        axis_name,
    )

    ghosts = _ghost_cells(donor_name, ghost_rows)
    composite = OwnerLocalCompositeCellGeometry(
        (donor_view, receptor_view), remote_ghosts=ghosts
    )
    geometry = UnstructuredFiniteVolumePlan.from_owner_local_geometry(
        composite, field_name=field_name, component_names=component_names
    ).prepare()
    overset = _build_owner_local_fv_overlap_plan(
        geometry,
        connectivity,
        ghost_rows,
        donor_resident,
        donor_status,
        receptor_cells,
        receptor_status,
        fringe_ids,
        overlap_routes,
    )
    return OwnerLocalFiniteVolumeOverset(composite, geometry, overset)


def _ghost_cells(
    part_name: str, rows: Mapping[int, Mapping[str, Any]], /
) -> OwnerLocalRemoteGhostCells | None:
    if not rows:
        return None
    ordered = sorted(rows)
    kinds = {str(rows[identifier]["kind"]) for identifier in ordered}
    if len(kinds) != 1:
        raise ValueError("Remote donor ghost cells must share one cell kind.")
    dimension = len(rows[ordered[0]]["translation"])
    corners = np.stack(
        [
            _from_bits(rows[identifier]["corners"]).reshape((-1, dimension))
            for identifier in ordered
        ]
    )
    return OwnerLocalRemoteGhostCells(
        part_name,
        kinds.pop(),
        np.asarray(ordered, dtype=np.int64),
        np.asarray([int(rows[identifier]["owner"]) for identifier in ordered]),
        np.asarray(
            [list(rows[identifier]["shift"]) for identifier in ordered], dtype=np.int64
        ).reshape((len(ordered), -1)),
        corners,
    )


__all__ = ["OwnerLocalFiniteVolumeOverset", "prepare_owner_local_finite_volume_overset"]
