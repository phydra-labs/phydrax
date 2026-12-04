#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Vectorized cone, piece, planar-triangle, and spatial-triangle contact filters."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import chain

import numpy as np
from numpy.typing import NDArray

from ..._exact_kernels import (
    exact_kernel_parallelism,
    separation_screen,
    SeparationDecision,
)
from ..._meshcore import (
    common_denominator_rows,
    meshcore_available,
    polyhedral_contact_bank,
    polyhedral_declared_contacts,
    PolyhedralContactBank,
)
from ...discretization._cell_mesh import CellMesh
from ...discretization._coordinate_enclosure import (
    bernstein_degree,
    coefficient_endpoint,
)
from ...discretization._exact_algebraic_geometry import ExactScalar
from .._embedding_cells import EmbeddingCell
from .._exact_polyhedral_geometry import (
    exact_point_identities,
    outward_spatial_triangle_enclosures,
    Point3,
    rational_point_enclosures,
    SpatialTriangleEnclosures,
    TetrahedronEnclosures,
)
from .._planar_primitives import TriangleEnclosures
from .._stratum_subdivision import _control_indices, _controls_many, _reference_slots
from ._strata import _point3


@dataclass(frozen=True, slots=True)
class _VertexConeFilter:
    """Bounded outward Bernstein controls for whole mapped tetrahedra."""

    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    corner_indices: NDArray[np.intp]
    vertex_ids: NDArray[np.int64]
    point_ids: NDArray[np.int64]
    edge_indices: NDArray[np.intp]
    edge_points: NDArray[np.int64]
    straight_edges: NDArray[np.bool_]
    valid: NDArray[np.bool_]

    @classmethod
    def prepare(
        cls,
        cells: tuple[EmbeddingCell, ...],
        /,
        *,
        stated: NDArray[np.bool_] | None = None,
    ) -> _VertexConeFilter | None:
        if not meshcore_available():
            return None
        count = len(cells)
        lower = np.zeros((count, 10, 3), dtype=np.float64)
        upper = np.zeros_like(lower)
        corner_indices = np.zeros((count, 4), dtype=np.intp)
        vertex_ids = np.zeros((count, 4), dtype=np.int64)
        point_ids = np.zeros((count, 4), dtype=np.int64)
        edge_indices = np.zeros((count, 4, 4), dtype=np.intp)
        edge_points = np.zeros((count, 4, 4), dtype=np.int64)
        straight_edges = np.zeros((count, 4, 4), dtype=np.bool_)
        exact_points: dict[tuple[ExactScalar, ...], int] = {}
        valid = np.zeros(count, dtype=np.bool_)
        indices = _control_indices((4,), (2,))

        def endpoint(value: ExactScalar | int, scale: int, /, *, upper: bool) -> float:
            if not isinstance(value, int):
                return coefficient_endpoint(value, upper=upper)
            rounded = value / scale
            numerator, denominator = rounded.as_integer_ratio()
            difference = numerator * scale - value * denominator
            if (upper and difference < 0) or (not upper and difference > 0):
                return float(np.nextafter(rounded, np.inf if upper else -np.inf))
            return rounded

        def matches(
            values: tuple[ExactScalar | int, ...],
            scale: int,
            point: tuple[ExactScalar, ...],
            /,
        ) -> bool:
            return all(
                value * target.denominator == target.numerator * scale
                if isinstance(value, int) and isinstance(target, Fraction)
                else (Fraction(value, scale) if isinstance(value, int) else value)
                == target
                for value, target in zip(values, point, strict=True)
            )

        eligible: list[
            tuple[int, EmbeddingCell, tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]]
        ] = []
        for row, cell in enumerate(cells):
            if stated is not None and not stated[row]:
                # No pair of this cell is stated.
                continue
            if (
                cell.kind not in ("tetrahedron", "simplex:3")
                or cell.dimension != 3
                or len(cell.coordinates) != 3
                or len(cell.vertex_ids) != 4
                or len(cell.corner_images) != 4
                or len(set(cell.vertex_ids)) != 4
                or any(
                    not isinstance(expression, dict) for expression in cell.coordinates
                )
            ):
                continue
            layout = _reference_slots(cell)
            if layout is None or layout[0] != (4,):
                continue
            try:
                if any(
                    bernstein_degree(expression, "simplex", 3)[0] > 2
                    for expression in cell.coordinates
                    if isinstance(expression, dict)
                ):
                    continue
            except (ValueError, ZeroDivisionError, OverflowError):
                continue
            eligible.append((row, cell, layout))
        batch = _controls_many(
            [(cell.coordinates, (4,), (2,), 3) for _, cell, _ in eligible],
            tolerate_errors=True,
        )
        for (row, cell, layout), controls in zip(eligible, batch, strict=True):
            if controls is None:
                continue
            try:
                corners = tuple(
                    indices.index(tuple(2 * int(slot == corner[0]) for slot in range(4)))
                    for corner in layout[1]
                )
                if any(
                    not matches(
                        controls.values[indices[slot]],
                        controls.scale,
                        cell.corner_images[index],
                    )
                    for index, slot in enumerate(corners)
                ):
                    continue
                lo = np.asarray(
                    [
                        [
                            endpoint(value, controls.scale, upper=False)
                            for value in controls.values[index]
                        ]
                        for index in indices
                    ],
                    dtype=np.float64,
                )
                hi = np.asarray(
                    [
                        [
                            endpoint(value, controls.scale, upper=True)
                            for value in controls.values[index]
                        ]
                        for index in indices
                    ],
                    dtype=np.float64,
                )
                if not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi)):
                    continue
            except (ValueError, ZeroDivisionError, OverflowError):
                continue
            lower[row], upper[row] = lo, hi
            corner_indices[row] = corners
            vertex_ids[row] = cell.vertex_ids
            for index, point in enumerate(cell.corner_images):
                point_ids[row, index] = exact_points.setdefault(point, len(exact_points))
            for first in range(4):
                for second in range(first + 1, 4):
                    slots = (layout[1][first][0], layout[1][second][0])
                    middle = indices.index(tuple(int(slot in slots) for slot in range(4)))
                    point = controls[indices[middle]]
                    edge_indices[row, first, second] = middle
                    edge_indices[row, second, first] = middle
                    point_id = exact_points.setdefault(point, len(exact_points))
                    edge_points[row, first, second] = point_id
                    edge_points[row, second, first] = point_id
                    if all(
                        2 * value == left + right
                        for value, left, right in zip(
                            point,
                            cell.corner_images[first],
                            cell.corner_images[second],
                            strict=True,
                        )
                    ):
                        straight_edges[row, first, second] = True
                        straight_edges[row, second, first] = True
            valid[row] = True
        return cls(
            lower,
            upper,
            corner_indices,
            vertex_ids,
            point_ids,
            edge_indices,
            edge_points,
            straight_edges,
            valid,
        )

    def matching_corners(
        self, first: NDArray[np.intp], second: NDArray[np.intp], /
    ) -> NDArray[np.bool_]:
        """Exact vertex trace equality and no undeclared coincident corners."""
        return np.all(
            (self.vertex_ids[first, :, None] == self.vertex_ids[second, None, :])
            == (self.point_ids[first, :, None] == self.point_ids[second, None, :]),
            axis=(1, 2),
        )

    def certify(
        self, first: NDArray[np.intp], second: NDArray[np.intp], /
    ) -> NDArray[np.bool_]:
        """Prove opposite strict control cones for one-shared-vertex pairs."""
        result = np.zeros(first.shape, dtype=np.bool_)
        matches = self.vertex_ids[first, :, None] == self.vertex_ids[second, None, :]
        selected = np.flatnonzero(
            self.valid[first] & self.valid[second] & (matches.sum(axis=(1, 2)) == 1)
        )
        if not selected.size:
            return result
        left, right = first[selected], second[selected]
        flat = matches[selected].reshape(-1, 16).argmax(axis=1)
        left_corner = self.corner_indices[left, flat // 4]
        right_corner = self.corner_indices[right, flat % 4]
        all_indices = np.broadcast_to(np.arange(10), (selected.size, 10))
        left_other = all_indices[all_indices != left_corner[:, None]].reshape(-1, 9)
        right_other = all_indices[all_indices != right_corner[:, None]].reshape(-1, 9)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            first_lo = np.nextafter(
                self.lower[left[:, None], left_other]
                - self.upper[left, left_corner][:, None, :],
                -np.inf,
            )
            first_hi = np.nextafter(
                self.upper[left[:, None], left_other]
                - self.lower[left, left_corner][:, None, :],
                np.inf,
            )
            second_lo = np.nextafter(
                self.lower[right, right_corner][:, None, :]
                - self.upper[right[:, None], right_other],
                -np.inf,
            )
            second_hi = np.nextafter(
                self.upper[right, right_corner][:, None, :]
                - self.lower[right[:, None], right_other],
                np.inf,
            )
            lo = np.concatenate((first_lo, second_lo), axis=1)
            hi = np.concatenate((first_hi, second_hi), axis=1)
            points = 0.5 * lo + 0.5 * hi
            lengths = np.linalg.norm(points, axis=2)
            normals = np.mean(points / lengths[:, :, None], axis=1)
        usable = np.all(np.isfinite(normals), axis=1) & np.all(lengths > 0, axis=1)
        usable &= np.all(np.isfinite(lo), axis=(1, 2)) & np.all(
            np.isfinite(hi), axis=(1, 2)
        )
        positions = np.flatnonzero(usable)
        if not positions.size:
            return result
        count = positions.size
        decision = separation_screen(
            lo[positions].reshape(-1, 3),
            hi[positions].reshape(-1, 3),
            np.arange(count + 1, dtype=np.int64) * 18,
            np.zeros((count, 3), dtype=np.float64),
            np.zeros((count, 3), dtype=np.float64),
            np.arange(count + 1, dtype=np.int64),
            normals[positions],
        )
        result[selected[positions]] = decision == SeparationDecision.SEPARATED
        return result

    def certify_straight_edges(
        self, first: NDArray[np.intp], second: NDArray[np.intp], /
    ) -> NDArray[np.bool_]:
        """Prove opposite residual cones around an exactly matching straight edge."""
        result = np.zeros(first.shape, dtype=np.bool_)
        matches = self.vertex_ids[first, :, None] == self.vertex_ids[second, None, :]
        selected = np.flatnonzero(
            self.valid[first] & self.valid[second] & (matches.sum(axis=(1, 2)) == 2)
        )
        if not selected.size:
            return result
        left, right = first[selected], second[selected]
        flat = np.argsort(~matches[selected].reshape(-1, 16), axis=1)[:, :2]
        a, b = flat[:, 0] // 4, flat[:, 1] // 4
        c, d = flat[:, 0] % 4, flat[:, 1] % 4
        eligible = (
            self.straight_edges[left, a, b]
            & self.straight_edges[right, c, d]
            & (self.edge_points[left, a, b] == self.edge_points[right, c, d])
        )
        positions = np.flatnonzero(eligible)
        if not positions.size:
            return result
        left, right = left[positions], right[positions]
        a, b, c, d = a[positions], b[positions], c[positions], d[positions]
        left_a, left_b = self.corner_indices[left, a], self.corner_indices[left, b]
        right_a, right_b = self.corner_indices[right, c], self.corner_indices[right, d]
        left_mid = self.edge_indices[left, a, b]
        right_mid = self.edge_indices[right, c, d]
        indices = np.broadcast_to(np.arange(10), (positions.size, 10))
        left_other = indices[
            (indices != left_a[:, None])
            & (indices != left_b[:, None])
            & (indices != left_mid[:, None])
        ].reshape(-1, 7)
        right_other = indices[
            (indices != right_a[:, None])
            & (indices != right_b[:, None])
            & (indices != right_mid[:, None])
        ].reshape(-1, 7)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            edge_lo = np.nextafter(
                self.lower[left, left_b] - self.upper[left, left_a], -np.inf
            )
            edge_hi = np.nextafter(
                self.upper[left, left_b] - self.lower[left, left_a], np.inf
            )

            def residual(
                cell: NDArray[np.intp],
                other: NDArray[np.intp],
            ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
                delta_lo = np.nextafter(
                    self.lower[cell[:, None], other] - self.upper[left, left_a][:, None],
                    -np.inf,
                )
                delta_hi = np.nextafter(
                    self.upper[cell[:, None], other] - self.lower[left, left_a][:, None],
                    np.inf,
                )

                def product(
                    axis: int, component: int
                ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
                    values = np.stack(
                        (
                            edge_lo[:, None, axis] * delta_lo[:, :, component],
                            edge_lo[:, None, axis] * delta_hi[:, :, component],
                            edge_hi[:, None, axis] * delta_lo[:, :, component],
                            edge_hi[:, None, axis] * delta_hi[:, :, component],
                        )
                    )
                    return (
                        np.nextafter(np.min(values, axis=0), -np.inf),
                        np.nextafter(np.max(values, axis=0), np.inf),
                    )

                lo, hi = [], []
                for u, v in ((1, 2), (2, 0), (0, 1)):
                    p_lo, p_hi = product(u, v)
                    q_lo, q_hi = product(v, u)
                    lo.append(np.nextafter(p_lo - q_hi, -np.inf))
                    hi.append(np.nextafter(p_hi - q_lo, np.inf))
                return np.stack(lo, axis=2), np.stack(hi, axis=2)

            left_lo, left_hi = residual(left, left_other)
            right_lo, right_hi = residual(right, right_other)
            lo = np.concatenate((left_lo, -right_hi), axis=1)
            hi = np.concatenate((left_hi, -right_lo), axis=1)
            points = 0.5 * lo + 0.5 * hi
            lengths = np.linalg.norm(points, axis=2)
            rows = points / lengths[:, :, None]
            normals = np.mean(rows, axis=1)
            # Search directions only; failed guidance always falls back and
            # the outward interval test below remains authoritative.
            for _ in range(32):
                products = np.sum(rows * normals[:, None, :], axis=-1)
                worst = np.argmin(products, axis=1)
                minimum = products[np.arange(len(worst)), worst]
                active = minimum <= 0
                if not np.any(active):
                    break
                step = rows[np.arange(len(worst)), worst] - normals
                denominator = np.sum(step * step, axis=-1)
                numerator = -np.sum(normals * step, axis=-1)
                amount = np.divide(
                    numerator,
                    denominator,
                    out=np.zeros_like(numerator),
                    where=active & (denominator > 0),
                )
                normals += np.clip(amount, 0, 1)[:, None] * step
        usable = np.all(np.isfinite(lo), axis=(1, 2)) & np.all(
            np.isfinite(hi), axis=(1, 2)
        )
        usable &= np.all(np.isfinite(normals), axis=1) & np.all(lengths > 0, axis=1)
        good = np.flatnonzero(usable)
        if good.size:
            count = good.size
            decision = separation_screen(
                lo[good].reshape(-1, 3),
                hi[good].reshape(-1, 3),
                np.arange(count + 1, dtype=np.int64) * 14,
                np.zeros((count, 3), dtype=np.float64),
                np.zeros((count, 3), dtype=np.float64),
                np.arange(count + 1, dtype=np.int64),
                normals[good],
            )
            result[selected[positions[good]]] = decision == SeparationDecision.SEPARATED
        return result

    def certify_curved_edges(
        self, first: NDArray[np.intp], second: NDArray[np.intp], /
    ) -> NDArray[np.bool_]:
        """Prove opposite strict sides of the exact quadratic-edge plane."""
        result = np.zeros(first.shape, dtype=np.bool_)
        matches = self.vertex_ids[first, :, None] == self.vertex_ids[second, None, :]
        selected = np.flatnonzero(
            self.valid[first] & self.valid[second] & (matches.sum(axis=(1, 2)) == 2)
        )
        if not selected.size:
            return result
        left, right = first[selected], second[selected]
        flat = np.argsort(~matches[selected].reshape(-1, 16), axis=1)[:, :2]
        a, b = flat[:, 0] // 4, flat[:, 1] // 4
        c, d = flat[:, 0] % 4, flat[:, 1] % 4
        eligible = (
            ~self.straight_edges[left, a, b]
            & ~self.straight_edges[right, c, d]
            & (self.edge_points[left, a, b] == self.edge_points[right, c, d])
        )
        positions = np.flatnonzero(eligible)
        if not positions.size:
            return result
        left, right = left[positions], right[positions]
        a, b, c, d = a[positions], b[positions], c[positions], d[positions]
        left_a, left_b = self.corner_indices[left, a], self.corner_indices[left, b]
        right_a, right_b = self.corner_indices[right, c], self.corner_indices[right, d]
        left_mid, right_mid = (
            self.edge_indices[left, a, b],
            self.edge_indices[right, c, d],
        )
        indices = np.broadcast_to(np.arange(10), (positions.size, 10))
        left_other = indices[
            (indices != left_a[:, None])
            & (indices != left_b[:, None])
            & (indices != left_mid[:, None])
        ].reshape(-1, 7)
        right_other = indices[
            (indices != right_a[:, None])
            & (indices != right_b[:, None])
            & (indices != right_mid[:, None])
        ].reshape(-1, 7)

        with np.errstate(over="ignore", invalid="ignore"):
            origin_lo, origin_hi = self.lower[left, left_a], self.upper[left, left_a]

            def difference(
                cell: NDArray[np.intp], index: NDArray[np.intp]
            ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
                return (
                    np.nextafter(self.lower[cell, index] - origin_hi, -np.inf),
                    np.nextafter(self.upper[cell, index] - origin_lo, np.inf),
                )

            def product(
                a_lo: NDArray[np.float64],
                a_hi: NDArray[np.float64],
                b_lo: NDArray[np.float64],
                b_hi: NDArray[np.float64],
            ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
                values = np.stack((a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi))
                return np.nextafter(values.min(axis=0), -np.inf), np.nextafter(
                    values.max(axis=0), np.inf
                )

            edge_lo, edge_hi = difference(left, left_b)
            mid_lo, mid_hi = difference(left, left_mid)
            normal_lo, normal_hi = [], []
            for u, v in ((1, 2), (2, 0), (0, 1)):
                p_lo, p_hi = product(
                    edge_lo[:, u], edge_hi[:, u], mid_lo[:, v], mid_hi[:, v]
                )
                q_lo, q_hi = product(
                    edge_lo[:, v], edge_hi[:, v], mid_lo[:, u], mid_hi[:, u]
                )
                normal_lo.append(np.nextafter(p_lo - q_hi, -np.inf))
                normal_hi.append(np.nextafter(p_hi - q_lo, np.inf))
            normal_lo = np.stack(normal_lo, axis=1)
            normal_hi = np.stack(normal_hi, axis=1)

            def sides(
                cell: NDArray[np.intp], other: NDArray[np.intp]
            ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
                delta_lo = np.nextafter(
                    self.lower[cell[:, None], other] - origin_hi[:, None], -np.inf
                )
                delta_hi = np.nextafter(
                    self.upper[cell[:, None], other] - origin_lo[:, None], np.inf
                )
                terms_lo, terms_hi = product(
                    normal_lo[:, None], normal_hi[:, None], delta_lo, delta_hi
                )
                lo = np.nextafter(terms_lo[:, :, 0] + terms_lo[:, :, 1], -np.inf)
                hi = np.nextafter(terms_hi[:, :, 0] + terms_hi[:, :, 1], np.inf)
                return (
                    np.nextafter(lo + terms_lo[:, :, 2], -np.inf),
                    np.nextafter(hi + terms_hi[:, :, 2], np.inf),
                )

            left_lo, left_hi = sides(left, left_other)
            right_lo, right_hi = sides(right, right_other)
        finite = np.all(np.isfinite(left_lo) & np.isfinite(left_hi), axis=1) & np.all(
            np.isfinite(right_lo) & np.isfinite(right_hi), axis=1
        )
        separated = (np.all(left_lo > 0, axis=1) & np.all(right_hi < 0, axis=1)) | (
            np.all(left_hi < 0, axis=1) & np.all(right_lo > 0, axis=1)
        )
        result[selected[positions]] = finite & separated
        return result

    def certify_disjoint(
        self, first: NDArray[np.intp], second: NDArray[np.intp], /
    ) -> NDArray[np.bool_]:
        """Strictly separate complete Bernstein hulls of vertex-disjoint cells."""
        result = np.zeros(first.shape, dtype=np.bool_)
        matches = self.vertex_ids[first, :, None] == self.vertex_ids[second, None, :]
        selected = np.flatnonzero(
            self.valid[first] & self.valid[second] & ~np.any(matches, axis=(1, 2))
        )
        if not selected.size:
            return result
        left, right = first[selected], second[selected]
        with np.errstate(over="ignore", invalid="ignore"):
            first_center = np.mean(
                0.5 * self.lower[left] + 0.5 * self.upper[left], axis=1
            )
            second_center = np.mean(
                0.5 * self.lower[right] + 0.5 * self.upper[right], axis=1
            )
            normals = first_center - second_center
        usable = np.all(np.isfinite(normals), axis=1) & np.any(normals != 0, axis=1)
        positions = np.flatnonzero(usable)
        if not positions.size:
            return result
        count = positions.size
        offsets = np.arange(count + 1, dtype=np.int64) * 10
        decision = separation_screen(
            self.lower[left[positions]].reshape(-1, 3),
            self.upper[left[positions]].reshape(-1, 3),
            offsets,
            self.lower[right[positions]].reshape(-1, 3),
            self.upper[right[positions]].reshape(-1, 3),
            offsets,
            normals[positions],
        )
        result[selected[positions]] = decision == SeparationDecision.SEPARATED
        return result


@dataclass(frozen=True, slots=True)
class _VolumePieceFilter:
    """Contact certificates for the exact tetrahedra of straight cells in R3.

    Cells with `counts == 0` are not filtered.  Simplex cells contribute their own
    corners as their single piece, in vertex-identifier order.  `contacts` holds
    the native declared-contact proof operands of the filtered cells with
    rational corners (``None`` without the native library).
    """

    enclosures: TetrahedronEnclosures
    offsets: NDArray[np.intp]
    counts: NDArray[np.intp]
    vertex_ids: NDArray[np.int64]
    simplex: NDArray[np.bool_]
    contacts: PolyhedralContactBank | None

    @classmethod
    def prepare(
        cls,
        mesh: CellMesh,
        cells: tuple[EmbeddingCell, ...],
        simplices: list[tuple[tuple[tuple[ExactScalar, ...], ...], ...] | None],
        /,
    ) -> _VolumePieceFilter | None:
        if mesh.ambient_dimension != 3 or mesh.topological_dimension != 3:
            return None
        counts = np.zeros((len(cells),), dtype=np.intp)
        vertex_ids = np.full((len(cells), 4), -1, dtype=np.int64)
        simplex = np.zeros((len(cells),), dtype=np.bool_)
        tetrahedra: list[tuple[Point3, ...]] = []
        for index, (cell, pieces) in enumerate(zip(cells, simplices, strict=True)):
            if (
                pieces is None
                or cell.dimension != 3
                or (not cell.affine and cell.coordinates)
                or any(
                    len(piece) != 4 or any(len(point) != 3 for point in piece)
                    for piece in pieces
                )
            ):
                continue
            counts[index] = len(pieces)
            tetrahedra.extend(
                tuple(_point3(point) for point in piece) for piece in pieces
            )
            if cell.kind in ("tetrahedron", "simplex:3") and len(cell.vertex_ids) == 4:
                simplex[index] = True
                vertex_ids[index] = cell.vertex_ids
        if not tetrahedra:
            return None
        offsets = np.zeros((len(cells) + 1,), dtype=np.intp)
        np.cumsum(counts, out=offsets[1:])
        native = meshcore_available()
        corners = (
            tuple(
                _point3(point)
                for index in np.flatnonzero(counts).tolist()
                for point in cells[index].corner_images
                if len(point) == 3
            )
            if native
            else ()
        )
        rows, points = exact_point_identities(
            chain(chain.from_iterable(tetrahedra), corners)
        )
        point_ids = rows[: 4 * len(tetrahedra)].reshape((len(tetrahedra), 4))
        lower, upper = rational_point_enclosures(points)
        return cls(
            TetrahedronEnclosures.prepare(lower[point_ids], upper[point_ids], point_ids),
            offsets,
            counts,
            vertex_ids,
            simplex,
            _polyhedral_contact_bank(
                cells,
                counts,
                offsets,
                point_ids,
                rows[4 * len(tetrahedra) :],
                points,
                lower,
                upper,
            )
            if native
            else None,
        )

    def certify(
        self, first: NDArray[np.intp], second: NDArray[np.intp], /
    ) -> tuple[
        NDArray[np.bool_],
        dict[tuple[int, int], NDArray[np.bool_]],
        set[tuple[int, int]],
    ]:
        """Cell pairs with no exact finding, certified piece pairs of the others,
        and the others whose every piece contact is declared.

        A cleared pair of simplex cells has equal corner images exactly on its
        shared vertex identifiers, so its exact restriction trace holds, and its
        intersection lies in the hull of those images, every point of which lies
        in the declared shared stratum.  For the other filtered cell pairs either
        the native proof places every piece intersection in one convex piece of
        the declared stratum (the exact rational contact pass then accepts every
        piece pair), or the returned `(first pieces, second pieces)` mask marks
        piece pairs whose intersection lies in the hull of their common corners.
        """
        cleared = np.zeros(first.shape, dtype=np.bool_)
        simplex_rows = np.flatnonzero(self.simplex[first] & self.simplex[second])
        if simplex_rows.size:
            left, right = first[simplex_rows], second[simplex_rows]
            point_ids = self.enclosures.point_ids
            consistent = np.all(
                (
                    point_ids[self.offsets[left]][:, :, None]
                    == point_ids[self.offsets[right]][:, None, :]
                )
                == (
                    self.vertex_ids[left][:, :, None]
                    == self.vertex_ids[right][:, None, :]
                ),
                axis=(1, 2),
            )
            cleared[simplex_rows] = consistent & self.enclosures.common_hull_contacts(
                self.offsets[left], self.offsets[right]
            )
        general = np.flatnonzero(
            (self.counts[first] > 0)
            & (self.counts[second] > 0)
            & ~(self.simplex[first] & self.simplex[second])
        )
        certificates: dict[tuple[int, int], NDArray[np.bool_]] = {}
        if not general.size:
            return cleared, certificates, set()
        left, right = first[general], second[general]
        proved = (
            polyhedral_declared_contacts(
                self.contacts, left, right, parallelism=exact_kernel_parallelism()
            )
            if self.contacts is not None
            else np.zeros(left.shape, dtype=np.bool_)
        )
        declared = set(zip(left[proved].tolist(), right[proved].tolist(), strict=True))
        left, right = left[~proved], right[~proved]
        if not left.size:
            return cleared, certificates, declared
        left_counts, right_counts = self.counts[left], self.counts[right]
        sizes = left_counts * right_counts
        row = np.repeat(np.arange(left.size), sizes)
        local = np.arange(row.size) - np.repeat(np.cumsum(sizes) - sizes, sizes)
        certified = self.enclosures.common_hull_contacts(
            self.offsets[left][row] + local // right_counts[row],
            self.offsets[right][row] + local % right_counts[row],
        )
        for position, (block, first_index, second_index) in enumerate(
            zip(
                np.split(certified, np.cumsum(sizes)[:-1]),
                left.tolist(),
                right.tolist(),
                strict=True,
            )
        ):
            certificates[first_index, second_index] = block.reshape(
                (int(left_counts[position]), int(right_counts[position]))
            )
        return cleared, certificates, declared


def _point_integer_rows(
    points: list[Point3], /
) -> tuple[list[int], NDArray[np.bool_], int]:
    """Homogeneous integer rows ``(X, W)`` for all rational points over one scale."""
    all_rows = common_denominator_rows(points)
    if all_rows is not None:
        scaled, point_scale = all_rows
        point_integers: list[int] = []
        for offset in range(0, len(scaled), 3):
            point_integers.extend(
                (
                    scaled[offset],
                    scaled[offset + 1],
                    scaled[offset + 2],
                    point_scale,
                )
            )
        return point_integers, np.ones((len(points),), dtype=np.bool_), point_scale
    rational = np.zeros((len(points),), dtype=np.bool_)
    rational_indices: list[int] = []
    rational_points: list[Point3] = []
    for index, point in enumerate(points):
        if all(
            isinstance(value, (Fraction, int)) and not isinstance(value, bool)
            for value in point
        ):
            rational[index] = True
            rational_indices.append(index)
            rational_points.append(point)
    subset_rows = common_denominator_rows(rational_points)
    if subset_rows is None:
        raise RuntimeError(
            "Internal invariant failed: rational points failed common denominator conversion."
        )
    scaled, point_scale = subset_rows
    point_integers = [0, 0, 0, 1] * len(points)
    for position, point_index in enumerate(rational_indices):
        source = 3 * position
        target = 4 * point_index
        point_integers[target] = scaled[source]
        point_integers[target + 1] = scaled[source + 1]
        point_integers[target + 2] = scaled[source + 2]
        point_integers[target + 3] = point_scale
    return point_integers, rational, point_scale


def _polyhedral_contact_bank(
    cells: tuple[EmbeddingCell, ...],
    counts: NDArray[np.intp],
    offsets: NDArray[np.intp],
    point_ids: NDArray[np.int64],
    corner_ids: NDArray[np.int64],
    points: list[Point3],
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    /,
) -> PolyhedralContactBank:
    """Native contact operands of the filtered cells, in filter order.

    `corner_ids` are the identities of the filtered cells' three-dimensional
    corner images in order.  A cell keeps its tetrahedra only when all its
    corners are distinct rational vertices in R3 and every point it names is
    rational and binary64-bounded; points of other cells stay placeholders.
    """
    point_integers, rational, point_scale = _point_integer_rows(points)
    # Rational points with finite enclosures: the rational pass orders contact
    # vertices by their binary64 values.
    bounded = rational & np.all(np.isfinite(lower) & np.isfinite(upper), axis=1)
    tet_rows: list[NDArray[np.int64]] = []
    tet_offsets = [0]
    corner_offsets = [0]
    corner_points: list[int] = []
    corner_vertices: list[int] = []
    corner_integers: list[int] = []
    face_offsets = [0]
    cell_faces = [0]
    face_corners: list[int] = []
    scales = [1 for _ in cells]
    cursor = 0
    for index, cell in enumerate(cells):
        size = (
            sum(len(point) == 3 for point in cell.corner_images) if counts[index] else 0
        )
        own = corner_ids[cursor : cursor + size]
        cursor += size
        tets = point_ids[offsets[index] : offsets[index + 1]]
        if (
            size == 0
            or size != len(cell.corner_images)
            # The rational convex-loop decision and contact arithmetic stay
            # exact only on Fraction corners.
            or not all(
                isinstance(value, Fraction)
                for point in cell.corner_images
                for value in point
            )
            or len(cell.vertex_ids) != size
            or len(set(cell.vertex_ids)) != size
            or not bool(np.all(bounded[tets]))
            or any(
                corner < 0 or corner >= size
                for route in cell.facet_routes
                for corner in route
            )
        ):
            tet_offsets.append(tet_offsets[-1])
            corner_offsets.append(corner_offsets[-1])
            cell_faces.append(cell_faces[-1])
            continue
        tet_rows.append(tets)
        tet_offsets.append(tet_offsets[-1] + len(tets))
        own_list = own.tolist()
        corner_points.extend(own_list)
        corner_vertices.extend(cell.vertex_ids)
        for point_index in own_list:
            base = 4 * point_index
            corner_integers.extend(point_integers[base : base + 3])
        scales[index] = point_scale
        corner_offsets.append(len(corner_points))
        for route in cell.facet_routes:
            face_corners.extend(route)
            face_offsets.append(len(face_corners))
        cell_faces.append(len(face_offsets) - 1)
    return polyhedral_contact_bank(
        point_integers,
        lower,
        upper,
        np.concatenate(tet_rows) if tet_rows else np.zeros((0, 4), dtype=np.int64),
        np.asarray(tet_offsets, dtype=np.int64),
        np.asarray(corner_offsets, dtype=np.int64),
        np.asarray(corner_points, dtype=np.int64),
        np.asarray(corner_vertices, dtype=np.int64),
        corner_integers + scales,
        np.asarray(cell_faces, dtype=np.int64),
        np.asarray(face_offsets, dtype=np.int64),
        np.asarray(face_corners, dtype=np.int64),
    )


def _rational_planar_corners(
    corners: tuple[tuple[ExactScalar, ...], ...], /
) -> tuple[tuple[Fraction, Fraction], ...] | None:
    """Exact rational planar corners, or ``None`` for any other coordinate."""
    result: list[tuple[Fraction, Fraction]] = []
    for point in corners:
        if len(point) != 2:
            return None
        rational: list[Fraction] = []
        for value in point:
            if isinstance(value, Fraction):
                rational.append(value)
            elif isinstance(value, int):
                rational.append(Fraction(value))
            else:
                return None
        result.append((rational[0], rational[1]))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class _PlanarTriangleFilter:
    """Binary64 contact certificates for straight triangle cells in R2.

    Only straight rational triangles are filtered; their corners are taken in
    vertex-identifier order from the exact corner images.
    """

    enclosures: TriangleEnclosures
    filtered: NDArray[np.bool_]
    vertex_ids: NDArray[np.int64]

    @classmethod
    def prepare(
        cls, mesh: CellMesh, cells: tuple[EmbeddingCell, ...], /
    ) -> _PlanarTriangleFilter | None:
        if mesh.ambient_dimension != 2 or mesh.topological_dimension != 2:
            return None
        filtered = np.zeros((len(cells),), dtype=np.bool_)
        vertex_ids = np.full((len(cells), 3), -1, dtype=np.int64)
        triangles: list[tuple[tuple[Fraction, Fraction], ...]] = []
        for index, cell in enumerate(cells):
            corners = (
                None
                if cell.dimension != 2
                or (not cell.affine and cell.coordinates)
                or cell.kind not in ("triangle", "simplex:2")
                or len(cell.vertex_ids) != 3
                or len(cell.corner_images) != 3
                else _rational_planar_corners(cell.corner_images)
            )
            if corners is None:
                triangles.append(())
                continue
            filtered[index] = True
            vertex_ids[index] = cell.vertex_ids
            triangles.append(corners)
        if not np.any(filtered):
            return None
        return cls(TriangleEnclosures.prepare(triangles), filtered, vertex_ids)

    def certify(
        self, first: NDArray[np.intp], second: NDArray[np.intp], /
    ) -> NDArray[np.bool_]:
        """Cell pairs with no exact finding.

        A cleared pair has equal corner images exactly on its shared vertex
        identifiers, so its exact restriction trace holds, and its intersection
        lies in the hull of those images: a shared vertex or edge of both
        triangles, which is their declared shared stratum.
        """
        cleared = np.zeros(first.shape, dtype=np.bool_)
        rows = np.flatnonzero(self.filtered[first] & self.filtered[second])
        if not rows.size:
            return cleared
        left, right = first[rows], second[rows]
        point_ids = self.enclosures.point_ids
        consistent = np.all(
            (point_ids[left][:, :, None] == point_ids[right][:, None, :])
            == (self.vertex_ids[left][:, :, None] == self.vertex_ids[right][:, None, :]),
            axis=(1, 2),
        )
        cleared[rows] = consistent & self.enclosures.common_hull_contacts(left, right)
        return cleared


@dataclass(frozen=True, slots=True)
class _SpatialTriangleFilter:
    """Certify straight spatial triangle pairs with matching declared corners."""

    enclosures: SpatialTriangleEnclosures
    offsets: NDArray[np.intp]
    filtered: NDArray[np.bool_]
    vertex_ids: NDArray[np.int64]

    @classmethod
    def prepare(
        cls, mesh: CellMesh, cells: tuple[EmbeddingCell, ...], /
    ) -> _SpatialTriangleFilter | None:
        if mesh.ambient_dimension != 3 or mesh.topological_dimension != 2:
            return None
        filtered = np.zeros(len(cells), dtype=np.bool_)
        offsets = np.zeros(len(cells), dtype=np.intp)
        vertex_ids = np.full((len(cells), 3), -1, dtype=np.int64)
        triangles: list[tuple[Point3, ...]] = []
        for index, cell in enumerate(cells):
            if (
                cell.dimension != 2
                or (not cell.affine and cell.coordinates)
                or cell.kind not in ("triangle", "simplex:2")
                or len(cell.vertex_ids) != 3
                or len(cell.corner_images) != 3
                or any(len(point) != 3 for point in cell.corner_images)
            ):
                continue
            filtered[index] = True
            offsets[index] = len(triangles)
            vertex_ids[index] = cell.vertex_ids
            triangles.append(tuple(_point3(point) for point in cell.corner_images))
        if not triangles:
            return None
        return cls(
            outward_spatial_triangle_enclosures(triangles), offsets, filtered, vertex_ids
        )

    def certify(
        self, first: NDArray[np.intp], second: NDArray[np.intp], /
    ) -> NDArray[np.bool_]:
        """Clear only pairs whose exact common corners are the declared stratum."""
        cleared = np.zeros(first.shape, dtype=np.bool_)
        rows = np.flatnonzero(self.filtered[first] & self.filtered[second])
        if not rows.size:
            return cleared
        left, right = first[rows], second[rows]
        point_ids = self.enclosures.point_ids
        consistent = np.all(
            (
                point_ids[self.offsets[left]][:, :, None]
                == point_ids[self.offsets[right]][:, None, :]
            )
            == (self.vertex_ids[left][:, :, None] == self.vertex_ids[right][:, None, :]),
            axis=(1, 2),
        )
        cleared[rows] = consistent & self.enclosures.common_hull_contacts(
            self.offsets[left], self.offsets[right]
        )
        return cleared
