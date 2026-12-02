#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import threading
import weakref
from typing import final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import Tracer

from phydrax.ein import contract

from .._bvh import (
    BVHBuildPolicy,
    host_tree_arrays,
    PackedBVH,
    point_select_leaf_items,
    prepare_bvh,
)
from .._bvh_native import AffineTetrahedronLocator, native_point_queries
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._fixed_order import cross3, dot3, norm3, ordered_sum, product, root
from .._jax_config import x64_enabled
from .._meshcore import load_meshcore, MeshcoreLibrary
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..typing import Bool, checked, ConvertibleToArray, Dim, Float, Int32, Integer
from ._cell_geometry_validity import _bernstein_plan
from ._cell_locator import (
    AbstractCellLocator,
    CellLocationResult,
    CellLocationStatus,
)
from .fem._cell_map import PreparedFiniteElementCellMap


# (reference points, converged, first converged iteration, ever-valid geometry)
_NewtonCarry: TypeAlias = tuple[Array, Array, Array, Array]
# Rows (point x candidate x seed) Newton-resolved at once by a locator.
_RESOLVE_ROW_BUDGET = 1 << 14

# Host-native preparation is derived, not part of the locator's PyTree or ID.
# Cache only immutable arrays; the handle must not retain its owning locator.
_NATIVE_LOCATORS: dict[
    int,
    tuple[
        weakref.ref[PreparedSimplicialCellLocator],
        MeshcoreLibrary,
        AffineTetrahedronLocator,
    ],
] = {}
_NATIVE_LOCATORS_LOCK = threading.Lock()


@final
class SimplicialLocationPolicy(StrictModule, NonTrainableState):
    maximum_candidates: int = eqx.field(static=True)
    maximum_iterations: int = eqx.field(static=True)
    maximum_seeds: int = eqx.field(static=True)
    residual_tolerance: float = eqx.field(static=True)
    reference_tolerance: float = eqx.field(static=True)
    trust_radius: float = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        maximum_candidates: int,
        maximum_iterations: int,
        maximum_seeds: int,
        /,
        *,
        residual_tolerance: float = 1.0e-10,
        reference_tolerance: float = 1.0e-10,
        trust_radius: float = 0.5,
    ) -> None:
        capacities = (
            int(maximum_candidates),
            int(maximum_iterations),
            int(maximum_seeds),
        )
        if any(value < 1 for value in capacities):
            raise ValueError("Simplicial location capacities must be positive.")
        if residual_tolerance <= 0.0 or reference_tolerance < 0.0 or trust_radius <= 0.0:
            raise ValueError("Simplicial location tolerances are invalid.")
        self.maximum_candidates, self.maximum_iterations, self.maximum_seeds = capacities
        self.residual_tolerance = float(residual_tolerance)
        self.reference_tolerance = float(reference_tolerance)
        self.trust_radius = float(trust_radius)
        self.policy_id = canonical_fingerprint(
            {
                "kind": "simplicial-location-policy",
                "maximum_candidates": capacities[0],
                "maximum_iterations": capacities[1],
                "maximum_seeds": capacities[2],
                "residual_tolerance": self.residual_tolerance,
                "reference_tolerance": self.reference_tolerance,
                "trust_radius": self.trust_radius,
            }
        )


class SegmentPointDim(Dim):
    """Independently traversed trajectories."""


class SegmentSlotDim(Dim):
    """Fixed facet interval capacity."""


class LocatorCellDim(Dim):
    """Cells of the admitted coordinate map."""


class LocatorStarDim(Dim):
    """Prepared neighboring-cell tie capacity."""


@final
class SegmentLocationResult(StrictModule):
    __strict_contract__ = True

    start: CellLocationResult
    end: CellLocationResult
    crossed: Bool[SegmentPointDim]
    exited: Bool[SegmentPointDim]
    successful: Bool[SegmentPointDim]
    cell_ids: Integer[SegmentPointDim, SegmentSlotDim]
    intervals: Float[SegmentPointDim, SegmentSlotDim, Literal[2]]
    valid: Bool[SegmentPointDim, SegmentSlotDim]
    counts: Int32[SegmentPointDim]
    overflow: Bool[SegmentPointDim]
    tied: Bool[SegmentPointDim, SegmentSlotDim]
    locator_id: str = eqx.field(static=True)


def _certified_cell_bounds(
    cell_map: PreparedFiniteElementCellMap, coordinates: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Return boxes enclosing every mapped simplex cell of a polynomial geometry.

    The coordinate map of degree `k` (the element's declared polynomial degree,
    the contract shared with the Bernstein validity certificate) is converted to
    its simplex Bernstein form; the control points bound the image by the
    convex-hull property. The boxes are widened by a forward bound on the host
    conversion rounding.
    """
    element = cell_map.coordinate_element
    plan = _bernstein_plan("simplex", (element.degree, cell_map.reference_dimension))
    basis_values, _ = element.tabulate(plan.nodes)
    basis = np.asarray(basis_values, dtype=np.float64)
    cell_coordinates = np.asarray(coordinates, dtype=np.float64)[
        np.asarray(cell_map.coordinate_dofs)
    ]
    control = contract(
        "rm,mn,cna->cra", plan.coefficients_from_values, basis, cell_coordinates
    )
    rounding = (
        2.0
        * plan.conversion_norm
        * np.max(np.sum(np.abs(basis), axis=1))
        * (basis.shape[0] + basis.shape[1])
        * np.finfo(np.float64).eps
        * np.max(np.abs(cell_coordinates), axis=(1, 2))
    )
    # The plan owns the table-rounding error model; enclose the node-value
    # magnitudes used by its additional row-norm term.
    basis_sum = np.zeros((basis.shape[0],), dtype=np.float64)
    for column in range(basis.shape[1]):
        basis_sum = np.nextafter(basis_sum + np.abs(basis[:, column]), np.inf)
    node_magnitude = np.nextafter(
        np.max(basis_sum) * np.max(np.abs(cell_coordinates), axis=(1, 2)), np.inf
    )
    table_rounding = np.nextafter(plan.conversion_rounding_norm * node_magnitude, np.inf)
    rounding = np.nextafter(rounding + table_rounding, np.inf)
    return (
        np.nextafter(np.min(control, axis=1) - rounding[:, None], -np.inf),
        np.nextafter(np.max(control, axis=1) + rounding[:, None], np.inf),
    )


@final
class PreparedSimplicialCellLocator(AbstractCellLocator, NonTrainableState):
    """Bounded damped-Newton locator over a canonical prepared FE cell map.

    Candidate cells come from BVH item boxes that enclose each whole mapped
    cell: the Bernstein control net of the polynomial coordinate map (convex-hull
    property), not the coordinate nodes, so curved cells whose images bulge past
    their nodes are never pruned. Affine tetrahedra are inverted exactly by
    signed-volume ratios instead of Newton iterations, in one fixed schedule
    shared by the JAX and native routes, so both return identical results.
    """

    __strict_contract__ = True

    cell_map: PreparedFiniteElementCellMap
    coordinates: Array
    cells: Array
    vertex_star_cells: Int32[LocatorCellDim, LocatorStarDim]
    vertex_star_valid: Bool[LocatorCellDim, LocatorStarDim]
    centroids: Array
    bvh: PackedBVH
    policy: SimplicialLocationPolicy
    locator_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        cell_map: PreparedFiniteElementCellMap,
        coordinates: ConvertibleToArray,
        policy: SimplicialLocationPolicy,
        /,
    ) -> None:
        kind = cell_map.coordinate_element.cell_kind
        if kind not in ("interval", "triangle", "tetrahedron") and not kind.startswith(
            "simplex:"
        ):
            raise ValueError("Simplicial locator requires a simplex coordinate map.")
        values = jnp.asarray(coordinates)
        if values.shape != (cell_map.coordinate_count, cell_map.ambient_dimension):
            raise ValueError("Locator coordinates do not match the prepared cell map.")
        cells = cell_map.coordinate_dofs
        lower, upper = _certified_cell_bounds(cell_map, np.asarray(values))
        bvh = prepare_bvh(
            lower,
            upper,
            policy=BVHBuildPolicy(leaf_size=min(16, cell_map.cell_count)),
            dtype=values.dtype,
        )
        centroids = jnp.mean(values[cells], axis=1)
        if cell_map.coordinate_element.degree == 1:
            star_cells, star_valid = _vertex_star_routes(np.asarray(cells))
        else:
            star_cells = np.zeros((cell_map.cell_count, 1), dtype=np.int32)
            star_valid = np.zeros(star_cells.shape, dtype=np.bool_)
        self.cell_map = cell_map
        self.coordinates = values
        self.cells = cells
        self.vertex_star_cells = jnp.asarray(star_cells)
        self.vertex_star_valid = jnp.asarray(star_valid)
        self.centroids = centroids
        self.bvh = bvh
        self.policy = policy
        self.locator_id = canonical_fingerprint(
            {
                "kind": "prepared-simplicial-cell-locator",
                "cell_map": cell_map.cell_map_id,
                "coordinates": array_tree_fingerprint(values),
                "policy": policy.policy_id,
            }
        )
        if self._native_affine_tetrahedra(values, None):
            self._native_locator()

    @property
    def dimension(self) -> int:
        return self.cell_map.reference_dimension

    @property
    def cell_count(self) -> int:
        return self.cell_map.cell_count

    @property
    def coordinate_count(self) -> int:
        return self.cell_map.coordinate_count

    def locate(
        self,
        points: ConvertibleToArray,
        /,
        *,
        cell_mask: ConvertibleToArray | None = None,
    ) -> CellLocationResult:
        values = (
            points
            if isinstance(points, np.ndarray)
            and points.dtype == np.float64
            and self.coordinates.dtype == jnp.float64
            and x64_enabled()
            else jnp.asarray(points, dtype=self.coordinates.dtype)
        )
        if values.ndim != 2 or values.shape[1] != self.cell_map.ambient_dimension:
            raise ValueError("Locator points have incompatible ambient dimension.")
        if cell_mask is not None:
            mask = jnp.asarray(cell_mask)
            if mask.shape != (self.cell_count,) or mask.dtype != jnp.bool_:
                raise ValueError(
                    "cell_mask must be a boolean array with one entry per cell."
                )
        if self._native_affine_tetrahedra(values, cell_mask):
            return self._locate_affine_tetrahedra(values, cell_mask)
        if isinstance(values, np.ndarray):
            values = jnp.asarray(values, dtype=self.coordinates.dtype)
        point_count = values.shape[0]
        candidate_capacity = min(self.policy.maximum_candidates, self.cell_count)
        while True:
            candidates, candidate_valid, search_complete = point_select_leaf_items(
                values,
                bvh=self.bvh,
                maximum_candidates=candidate_capacity,
                tolerance=self.policy.reference_tolerance,
            )
            if isinstance(values, Tracer) or bool(np.all(np.asarray(search_complete))):
                break
            if candidate_capacity == self.cell_count:
                raise RuntimeError(
                    "Complete BVH candidate search failed at full cell capacity."
                )
            candidate_capacity = min(
                self.cell_count, max(candidate_capacity + 1, 2 * candidate_capacity)
            )
        if cell_mask is not None:
            candidate_valid = (
                candidate_valid & mask[jnp.where(candidate_valid, candidates, 0)]
            )
        if not isinstance(values, Tracer):
            # The search pads every point to the full capacity; only as many
            # columns as the most candidates any point has carry work, so the
            # valid candidates are moved first (keeping their order) and the
            # padding beyond them is dropped before Newton resolution.
            valid_counts = np.sum(np.asarray(candidate_valid), axis=1)
            width = max(1, int(np.max(valid_counts, initial=0)))
            if width < candidate_capacity:
                order = jnp.argsort(~candidate_valid, axis=1, stable=True)[:, :width]
                candidates = jnp.take_along_axis(candidates, order, axis=1)
                candidate_valid = jnp.take_along_axis(candidate_valid, order, axis=1)
                candidate_capacity = width
        # Resolution works on point x candidate (x seed) rows, so points are
        # resolved in chunks of at most _RESOLVE_ROW_BUDGET rows: the working
        # set stays bounded whatever the number of query points.
        if self._affine_tetrahedra:
            resolve = _compiled_resolve_affine_tetrahedra
            seed_count = 1
        else:
            resolve = _compiled_resolve_candidates
            seed_count = min(
                self.policy.maximum_seeds,
                1 + self.cell_map.coordinate_element.reference_nodes.shape[0],
            )
        chunk = max(1, _RESOLVE_ROW_BUDGET // (candidate_capacity * seed_count))
        parts = [
            resolve(
                self,
                values[start : start + chunk],
                candidates[start : start + chunk],
                candidate_valid[start : start + chunk],
                search_complete[start : start + chunk],
            )
            for start in range(0, point_count, chunk)
        ]
        if len(parts) == 1:
            return parts[0]
        return jax.tree.map(lambda *rows: jnp.concatenate(rows, axis=0), *parts)

    @property
    def _affine_tetrahedra(self) -> bool:
        return (
            self.cell_map.coordinate_element.degree == 1
            and self.cell_map.reference_dimension == 3
            and self.cell_map.ambient_dimension == 3
        )

    def _native_affine_tetrahedra(
        self, values: Array | np.ndarray, cell_mask: ConvertibleToArray | None, /
    ) -> bool:
        """Whether `locate` runs natively: concrete float64 affine tetrahedra."""
        return (
            self._affine_tetrahedra
            and values.dtype == jnp.float64
            and self.coordinates.dtype == jnp.float64
            and native_point_queries(
                self.coordinates, self.cells, self.bvh, values, cell_mask
            )
        )

    def _native_locator(self) -> AffineTetrahedronLocator:
        library = load_meshcore()

        def prepare() -> AffineTetrahedronLocator:
            return AffineTetrahedronLocator(
                library,
                host_tree_arrays(self.bvh),
                np.asarray(self.coordinates),
                np.asarray(self.cells),
                self.policy.reference_tolerance,
            )

        arrays = jax.tree.leaves((self.coordinates, self.cells, self.bvh))
        if any(isinstance(array, Array) and array.is_deleted() for array in arrays):
            raise RuntimeError("A native affine locator operand was deleted.")
        if not all(isinstance(array, Array) for array in arrays):
            return prepare()
        key = id(self)
        with _NATIVE_LOCATORS_LOCK:
            entry = _NATIVE_LOCATORS.get(key)
            if entry is not None and entry[0]() is self and entry[1] is library:
                return entry[2]
            prepared = prepare()
            if entry is None:
                weakref.finalize(self, _NATIVE_LOCATORS.pop, key, None)
            _NATIVE_LOCATORS[key] = (weakref.ref(self), library, prepared)
            return prepared

    def _resolve_affine_tetrahedra(
        self,
        values: Array,
        candidates: Array,
        candidate_valid: Array,
        search_complete: Array,
        /,
    ) -> CellLocationResult:
        """Affine tetrahedra by exact signed-volume ratios, lowest accepting cell.

        The schedule of `phydrax._fixed_order` and the native
        `phx_mc_affine_tet_locator_query` agree bit for bit: a candidate with a
        finite positive determinant accepts `r >= -tol`, `sum(r) <= 1 + tol`.
        Reference coordinates are exact, so located points report zero
        iterations and no seed fallback.
        """
        tolerance = self.policy.reference_tolerance
        corners = self.coordinates[self.cells[candidates]]
        origin = corners[:, :, 0]
        e1 = corners[:, :, 1] - origin
        e2 = corners[:, :, 2] - origin
        e3 = corners[:, :, 3] - origin
        c23 = cross3(e2, e3)
        c31 = cross3(e3, e1)
        c12 = cross3(e1, e2)
        determinant = dot3(e1, c23)
        geometry_valid = candidate_valid & jnp.isfinite(determinant) & (determinant > 0.0)
        offset = values[:, None, :] - origin
        reference = jnp.stack(
            (
                dot3(offset, c23) / determinant,
                dot3(offset, c31) / determinant,
                dot3(offset, c12) / determinant,
            ),
            axis=-1,
        )
        accepted = (
            geometry_valid
            & jnp.all(reference >= -tolerance, axis=-1)
            & (ordered_sum(reference) <= 1.0 + tolerance)
        )
        sentinel = self.cell_count
        order = jnp.argsort(
            jnp.where(accepted, candidates, sentinel), axis=1, stable=True
        )
        sorted_accepted = jnp.take_along_axis(accepted, order, axis=1)
        candidate_cells = jnp.where(
            sorted_accepted, jnp.take_along_axis(candidates, order, axis=1), -1
        )
        candidate_reference = jnp.where(
            sorted_accepted[..., None],
            jnp.take_along_axis(reference, order[..., None], axis=1),
            0.0,
        )
        finite = jnp.all(jnp.isfinite(values), axis=-1)
        has_accepted = sorted_accepted[:, 0] & finite
        inside = has_accepted & search_complete
        degenerate = jnp.any(candidate_valid, axis=1) & ~jnp.any(geometry_valid, axis=1)
        status = jnp.where(
            ~finite,
            int(CellLocationStatus.NONFINITE),
            jnp.where(
                ~search_complete,
                int(CellLocationStatus.CANDIDATE_SEARCH_INCOMPLETE),
                jnp.where(
                    has_accepted,
                    int(CellLocationStatus.LOCATED),
                    jnp.where(
                        degenerate,
                        int(CellLocationStatus.DEGENERATE_CELL),
                        int(CellLocationStatus.OUTSIDE),
                    ),
                ),
            ),
        ).astype(jnp.int32)
        chosen = order[:, 0]
        rows = jnp.arange(values.shape[0])
        first = e1[rows, chosen]
        second = e2[rows, chosen]
        third = e3[rows, chosen]
        selected = reference[rows, chosen]
        mapped = (
            (origin[rows, chosen] + product(first, selected[:, 0, None]))
            + product(second, selected[:, 1, None])
        ) + product(third, selected[:, 2, None])
        residual = norm3(mapped - values)
        jacobian = root((dot3(first, first) + dot3(second, second)) + dot3(third, third))
        adjugate_rows = (c23[rows, chosen], c31[rows, chosen], c12[rows, chosen])
        adjugate = root(
            (
                dot3(adjugate_rows[0], adjugate_rows[0])
                + dot3(adjugate_rows[1], adjugate_rows[1])
            )
            + dot3(adjugate_rows[2], adjugate_rows[2])
        )
        condition = product(jacobian, adjugate / determinant[rows, chosen])
        barycentric = jnp.concatenate(
            ((1.0 - ordered_sum(selected))[:, None], selected), axis=1
        )
        point_count = values.shape[0]
        return CellLocationResult(
            jnp.where(inside, candidate_cells[:, 0], -1).astype(jnp.int32),
            jnp.where(inside[:, None], selected, 0.0),
            jnp.where(inside[:, None], barycentric, 0.0),
            jnp.where(inside, residual, jnp.inf),
            jnp.where(inside, 0, self.policy.maximum_iterations).astype(jnp.int32),
            jnp.where(inside, condition, jnp.inf),
            inside,
            jnp.zeros((point_count,), dtype=jnp.bool_),
            jnp.where(
                inside, jnp.sum(sorted_accepted, axis=1, dtype=jnp.int32), 0
            ).astype(jnp.int32),
            status,
            inside & finite,
            jnp.where(inside[:, None], candidate_cells, -1).astype(jnp.int32),
            jnp.where(inside[:, None, None], candidate_reference, 0.0),
            search_complete,
            (),
            self.locator_id,
        )

    def _locate_affine_tetrahedra(
        self, values: Array | np.ndarray, cell_mask: ConvertibleToArray | None, /
    ) -> CellLocationResult:
        """Native affine location over the same tree: `_resolve_affine_tetrahedra`.

        The native search is always complete and lists every accepting cell.
        """
        located = self._native_locator().locate(
            np.asarray(values),
            cell_mask=None if cell_mask is None else np.asarray(cell_mask),
        )
        inside = located.status == int(CellLocationStatus.LOCATED)
        reference = located.reference
        barycentric = np.empty((values.shape[0], 4), dtype=np.float64)
        barycentric[:, 0] = np.where(
            inside, 1.0 - ((reference[:, 0] + reference[:, 1]) + reference[:, 2]), 0.0
        )
        # Native refusal already zeroes the reference coordinates.
        barycentric[:, 1:] = reference
        inside_array = jnp.asarray(inside)
        point_count = values.shape[0]
        return CellLocationResult(
            jnp.asarray(located.cells, dtype=jnp.int32),
            jnp.asarray(located.reference, dtype=values.dtype),
            jnp.asarray(barycentric, dtype=values.dtype),
            jnp.asarray(located.residual, dtype=values.dtype),
            jnp.asarray(
                np.where(inside, 0, self.policy.maximum_iterations), dtype=jnp.int32
            ),
            jnp.asarray(located.condition, dtype=values.dtype),
            inside_array,
            jnp.zeros((point_count,), dtype=jnp.bool_),
            jnp.asarray(located.containing, dtype=jnp.int32),
            jnp.asarray(located.status, dtype=jnp.int32),
            inside_array,
            jnp.asarray(located.candidates, dtype=jnp.int32),
            jnp.asarray(located.candidate_reference, dtype=values.dtype),
            jnp.ones((point_count,), dtype=jnp.bool_),
            (),
            self.locator_id,
        )

    def _refine_seed_references(
        self,
        reference: Array,
        cell_rows: Array,
        candidate_valid: Array,
        targets: Array,
        /,
    ) -> _NewtonCarry:
        """Run bounded Newton refinement without deciding point-location status."""
        converged = jnp.zeros((cell_rows.size,), dtype=jnp.bool_)
        first_iteration = jnp.zeros((cell_rows.size,), dtype=jnp.int32)
        ever_valid_geometry = jnp.zeros_like(converged)

        def newton_step(iteration: Array, carry: _NewtonCarry) -> _NewtonCarry:
            current_reference, current_converged, first, ever_valid = carry
            evaluation = self.cell_map.evaluate(
                self.coordinates,
                cell_rows,
                current_reference,
            )
            geometry_valid = evaluation.valid & candidate_valid
            residual = evaluation.physical_points - targets
            residual_norm = jnp.sqrt(jnp.sum(residual**2, axis=-1))
            delta = contract("qrd,qd->qr", evaluation.inverse_jacobian, residual)
            delta_norm = jnp.sqrt(jnp.sum(delta**2, axis=-1))
            scale = jnp.minimum(
                1.0,
                self.policy.trust_radius / jnp.maximum(delta_norm, 1.0e-30),
            )
            candidate_reference = current_reference - scale[:, None] * delta
            newly = (
                (~current_converged)
                & geometry_valid
                & (residual_norm <= self.policy.residual_tolerance)
            )
            first = jnp.where(newly, iteration + 1, first)
            current_converged = current_converged | newly
            current_reference = jnp.where(
                current_converged[:, None],
                current_reference,
                candidate_reference,
            )
            return (
                current_reference,
                current_converged,
                first,
                ever_valid | geometry_valid,
            )

        return jax.lax.fori_loop(
            0,
            self.policy.maximum_iterations,
            newton_step,
            (reference, converged, first_iteration, ever_valid_geometry),
        )

    def _resolve_candidates(
        self,
        values: Array,
        candidates: Array,
        candidate_valid: Array,
        search_complete: Array,
        /,
    ) -> CellLocationResult:
        """Newton-resolve every (point, candidate, seed) row and pick the cells."""
        point_count, candidate_capacity = candidates.shape
        reference_dimension = self.dimension
        centroid_seed = jnp.full(
            (reference_dimension,), 1.0 / (reference_dimension + 1), dtype=values.dtype
        )
        reference_nodes = self.cell_map.coordinate_element.reference_nodes.astype(
            values.dtype
        )
        seed_pool = jnp.concatenate((centroid_seed[None], reference_nodes), axis=0)
        seed_count = min(self.policy.maximum_seeds, seed_pool.shape[0])
        seeds = seed_pool[:seed_count]
        reference = jnp.broadcast_to(
            seeds[None, None, :, :],
            (point_count, candidate_capacity, seed_count, reference_dimension),
        )
        flat_cells = jnp.broadcast_to(
            candidates[:, :, None], (point_count, candidate_capacity, seed_count)
        ).reshape((-1,))
        flat_candidate_valid = jnp.broadcast_to(
            candidate_valid[:, :, None],
            (point_count, candidate_capacity, seed_count),
        ).reshape((-1,))
        targets = jnp.broadcast_to(
            values[:, None, None, :],
            (point_count, candidate_capacity, seed_count, values.shape[1]),
        ).reshape((-1, values.shape[1]))
        reference_flat, converged, first_iteration, ever_valid_geometry = (
            self._refine_seed_references(
                reference.reshape((-1, reference_dimension)),
                flat_cells,
                flat_candidate_valid,
                targets,
            )
        )
        evaluation = self.cell_map.evaluate(self.coordinates, flat_cells, reference_flat)
        residual_norm = jnp.sqrt(
            jnp.sum((evaluation.physical_points - targets) ** 2, axis=-1)
        )
        final_converged = (
            evaluation.valid
            & flat_candidate_valid
            & (residual_norm <= self.policy.residual_tolerance)
        )
        first_iteration = jnp.where(
            (~converged) & final_converged,
            self.policy.maximum_iterations,
            first_iteration,
        )
        converged = converged | final_converged
        ever_valid_geometry = ever_valid_geometry | (
            evaluation.valid & flat_candidate_valid
        )
        jacobian_norm = jnp.sqrt(jnp.sum(evaluation.jacobian**2, axis=(-2, -1)))
        inverse_norm = jnp.sqrt(jnp.sum(evaluation.inverse_jacobian**2, axis=(-2, -1)))
        condition = jacobian_norm * inverse_norm
        inside_reference = jnp.all(
            reference_flat >= -self.policy.reference_tolerance, axis=-1
        ) & (jnp.sum(reference_flat, axis=-1) <= 1.0 + self.policy.reference_tolerance)
        accepted = converged & evaluation.valid & flat_candidate_valid & inside_reference
        accepted = accepted.reshape((point_count, candidate_capacity, seed_count))
        reference_all = reference_flat.reshape(
            (point_count, candidate_capacity, seed_count, reference_dimension)
        )
        residual_all = residual_norm.reshape(
            (point_count, candidate_capacity, seed_count)
        )
        condition_all = condition.reshape((point_count, candidate_capacity, seed_count))
        iteration_all = first_iteration.reshape(
            (point_count, candidate_capacity, seed_count)
        )
        stable_cells = jnp.where(accepted, candidates[:, :, None], self.cell_count)
        flat_choice = jnp.argmin(stable_cells.reshape((point_count, -1)), axis=1)
        candidate_choice = flat_choice // seed_count
        seed_choice = flat_choice % seed_count
        rows = jnp.arange(point_count)
        converged_valid = converged.reshape(
            (point_count, candidate_capacity, seed_count)
        ) & (evaluation.valid & flat_candidate_valid).reshape(
            (point_count, candidate_capacity, seed_count)
        )
        has_containing_candidate = jnp.any(accepted, axis=(1, 2))
        candidate_inverse_resolved = jnp.any(converged_valid, axis=2)
        candidates_complete = search_complete & jnp.all(
            ~candidate_valid | candidate_inverse_resolved, axis=1
        )
        inside = has_containing_candidate & candidates_complete
        cell_ids = jnp.where(inside, candidates[rows, candidate_choice], -1)
        reference_result = reference_all[rows, candidate_choice, seed_choice]
        residual_result = residual_all[rows, candidate_choice, seed_choice]
        condition_result = condition_all[rows, candidate_choice, seed_choice]
        iteration_result = iteration_all[rows, candidate_choice, seed_choice]
        barycentric = jnp.concatenate(
            ((1.0 - jnp.sum(reference_result, axis=-1))[:, None], reference_result),
            axis=-1,
        )
        candidate_accepted = jnp.any(accepted, axis=2)
        candidate_seed = jnp.argmax(accepted, axis=2)
        candidate_reference = jnp.take_along_axis(
            reference_all, candidate_seed[:, :, None, None], axis=2
        )[:, :, 0, :]
        candidate_cells = jnp.where(candidate_accepted, candidates, -1)
        any_valid_geometry = jnp.any(
            ever_valid_geometry.reshape((point_count, candidate_capacity, seed_count)),
            axis=(1, 2),
        )
        has_candidates = jnp.any(candidate_valid, axis=1)
        outside_domain = (
            (~has_containing_candidate)
            & candidates_complete
            & ((~has_candidates) | jnp.any(converged_valid, axis=(1, 2)))
        )
        finite = jnp.all(jnp.isfinite(values), axis=-1)
        candidate_exhausted = ~search_complete
        degenerate = (
            (~has_containing_candidate)
            & has_candidates
            & ~any_valid_geometry
            & finite
            & search_complete
        )
        status = jnp.where(
            ~finite,
            int(CellLocationStatus.NONFINITE),
            jnp.where(
                inside,
                int(CellLocationStatus.LOCATED),
                jnp.where(
                    outside_domain,
                    int(CellLocationStatus.OUTSIDE),
                    jnp.where(
                        degenerate,
                        int(CellLocationStatus.DEGENERATE_CELL),
                        jnp.where(
                            candidate_exhausted,
                            int(CellLocationStatus.CANDIDATE_SEARCH_INCOMPLETE),
                            int(CellLocationStatus.INVERSE_MAP_EXHAUSTED),
                        ),
                    ),
                ),
            ),
        ).astype(jnp.int32)
        return CellLocationResult(
            cell_ids,
            jnp.where(inside[:, None], reference_result, 0.0),
            jnp.where(inside[:, None], barycentric, 0.0),
            jnp.where(inside, residual_result, jnp.inf),
            jnp.where(inside, iteration_result, self.policy.maximum_iterations),
            jnp.where(inside, condition_result, jnp.inf),
            inside,
            seed_choice != 0,
            jnp.sum(candidate_accepted, axis=1, dtype=jnp.int32),
            status,
            inside & finite,
            candidate_cells,
            jnp.where(candidate_accepted[:, :, None], candidate_reference, 0.0),
            candidates_complete,
            (),
            self.locator_id,
        )

    def _affine_geometry(self) -> tuple[Array, Array, Array, Array]:
        if self.cell_map.coordinate_element.degree != 1:
            raise ValueError("Exact facet traversal requires an affine cell map.")
        reference = jnp.zeros(
            (self.cell_count, self.dimension), dtype=self.coordinates.dtype
        )
        geometry = self.cell_map.evaluate(
            self.coordinates, jnp.arange(self.cell_count, dtype=jnp.int32), reference
        )
        gradients = jnp.concatenate(
            (
                -jnp.sum(geometry.inverse_jacobian, axis=1, keepdims=True),
                geometry.inverse_jacobian,
            ),
            axis=1,
        )
        return geometry.physical_points, gradients, geometry.valid, geometry.jacobian

    def affine_gradients(self) -> Array:
        """Return the single owning barycentric-gradient table, cell/local/ambient."""
        return self._affine_geometry()[1]

    def affine_barycentric(self, points: ConvertibleToArray, /) -> Array:
        """Evaluate all affine cells, with shape (point, cell, local vertex)."""
        values = jnp.asarray(points, dtype=self.coordinates.dtype)
        if values.ndim != 2 or values.shape[1] != self.cell_map.ambient_dimension:
            raise ValueError("Affine points have incompatible ambient dimension.")
        origins, gradients, _, _ = self._affine_geometry()
        coordinates = contract("pcd,cvd->pcv", values[:, None] - origins[None], gradients)
        return coordinates.at[:, :, 0].add(1.0)

    def locate_segment(
        self,
        start: ConvertibleToArray,
        end: ConvertibleToArray,
        /,
        *,
        maximum_segments: int | None = None,
    ) -> SegmentLocationResult:
        """Walk exact affine facet intervals, choosing the lowest cell on ties.

        Prepared vertex stars admit face, edge, and vertex crossings without
        allocating point-by-mesh search tables. Gaps terminate at the first
        domain exit rather than joining disconnected pieces. No uniform
        temporal subdivision or endpoint-only admission is used.
        """
        capacity = self.cell_count if maximum_segments is None else maximum_segments
        if capacity < 1:
            raise ValueError("maximum_segments must be positive.")
        first = jnp.asarray(start, dtype=self.coordinates.dtype)
        last = jnp.asarray(end, dtype=first.dtype)
        if first.shape != last.shape or first.ndim != 2:
            raise ValueError("Segment endpoints must be matching rank-two arrays.")
        if first.shape[1] != self.cell_map.ambient_dimension:
            raise ValueError("Segment endpoints have incompatible ambient dimension.")
        origins, gradients, geometry_valid, jacobians = self._affine_geometry()
        left = self.locate(first)
        right = self.locate(last)
        cell_ids, intervals, valid, tied, cursor, current = _walk_facet_intervals(
            first,
            last,
            origins,
            gradients,
            jacobians,
            geometry_valid,
            self.vertex_star_cells,
            self.vertex_star_valid,
            left.cell_ids,
            capacity,
        )
        choice, _, _ = _outgoing_affine_cell(
            first,
            last,
            origins,
            gradients,
            jacobians,
            geometry_valid,
            self.vertex_star_cells,
            self.vertex_star_valid,
            current,
            cursor,
        )
        counts = jnp.sum(valid, axis=1, dtype=jnp.int32)
        started = counts > 0
        overflow = started & (cursor < 1) & (choice >= 0)
        exited = started & (cursor < 1) & ~overflow
        finite = jnp.all(jnp.isfinite(first) & jnp.isfinite(last), axis=1)
        successful = started & finite & ~overflow
        return SegmentLocationResult(
            left,
            right,
            counts > 1,
            exited,
            successful,
            cell_ids,
            intervals,
            valid,
            counts,
            overflow,
            tied,
            self.locator_id,
        )


# One compiled Newton resolution per locator structure and chunk shape. Eager
# execution would compile and retain a fresh loop executable (with its row
# operands) on every call.
_compiled_resolve_candidates = eqx.filter_jit(
    PreparedSimplicialCellLocator._resolve_candidates
)
_compiled_resolve_affine_tetrahedra = eqx.filter_jit(
    PreparedSimplicialCellLocator._resolve_affine_tetrahedra
)


def _vertex_star_routes(cells: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
    """Prepare sorted local tie candidates; any facet crossing stays in this star."""
    incident: dict[int, set[int]] = {}
    for cell_index, vertices in enumerate(cells.tolist()):
        for vertex in vertices:
            incident.setdefault(vertex, set()).add(cell_index)
    stars = [
        sorted(set().union(*(incident[vertex] for vertex in vertices)))
        for vertices in cells.tolist()
    ]
    capacity = max(map(len, stars))
    routes = np.zeros((cells.shape[0], capacity), dtype=np.int32)
    valid = np.zeros(routes.shape, dtype=np.bool_)
    for cell_index, star in enumerate(stars):
        routes[cell_index, : len(star)] = star
        valid[cell_index, : len(star)] = True
    return routes, valid


def _affine_segment_intervals(
    barycentric: Array, slopes: Array, geometry_valid: Array, /
) -> tuple[Array, Array, Array]:
    """Intersect a line with affine barycentric half-spaces without perturbing t."""
    nonzero = slopes != 0
    roots = -barycentric / jnp.where(nonzero, slopes, 1)
    enter = jnp.maximum(0, jnp.max(jnp.where(slopes > 0, roots, -jnp.inf), axis=2))
    leave = jnp.minimum(1, jnp.min(jnp.where(slopes < 0, roots, jnp.inf), axis=2))
    tolerance = 32 * jnp.finfo(barycentric.dtype).eps
    parallel_valid = jnp.all(nonzero | (barycentric >= -tolerance), axis=2)
    finite = jnp.all(jnp.isfinite(barycentric) & jnp.isfinite(slopes), axis=2)
    valid = geometry_valid & parallel_valid & finite & (leave > enter)
    return enter, leave, valid


def _outgoing_affine_cell(
    start: Array,
    end: Array,
    origins: Array,
    gradients: Array,
    jacobians: Array,
    geometry_valid: Array,
    star_cells: Array,
    star_valid: Array,
    current: Array,
    time: Array,
    /,
) -> tuple[Array, Array, Array]:
    safe = jnp.clip(current, 0, origins.shape[0] - 1)
    candidates = star_cells[safe]
    candidate_valid = star_valid[safe] & (current[:, None] >= 0)
    local_gradients = gradients[candidates]
    barycentric = (
        contract("psd,psvd->psv", start[:, None] - origins[candidates], local_gradients)
        .at[:, :, 0]
        .add(1.0)
    )
    slopes = contract("pd,psvd->psv", end - start, local_gradients)
    if start.shape[1] != gradients.shape[1] - 1:
        local_jacobians = jacobians[candidates]
        projected_start = origins[candidates] + contract(
            "psdn,psn->psd", local_jacobians, barycentric[:, :, 1:]
        )
        projected_direction = contract("psdn,psn->psd", local_jacobians, slopes[:, :, 1:])
        tolerance = 32 * jnp.finfo(start.dtype).eps
        scale = jnp.maximum(1, jnp.max(jnp.abs(start), axis=1))
        candidate_valid = (
            candidate_valid
            & (
                jnp.max(jnp.abs(projected_start - start[:, None]), axis=2)
                <= tolerance * scale[:, None]
            )
            & (
                jnp.max(jnp.abs(projected_direction - (end - start)[:, None]), axis=2)
                <= tolerance * scale[:, None]
            )
        )
    enter, leave, intersects = _affine_segment_intervals(
        barycentric, slopes, geometry_valid[candidates] & candidate_valid
    )
    tolerance = 32 * jnp.finfo(start.dtype).eps
    outgoing = intersects & (enter <= time[:, None] + tolerance) & (leave > time[:, None])
    slot = jnp.argmin(jnp.where(outgoing, candidates, origins.shape[0]), axis=1)
    rows = jnp.arange(start.shape[0])
    found = jnp.any(outgoing, axis=1) & (time < 1)
    choice = jnp.where(found, candidates[rows, slot], -1)
    stop = jnp.where(found, leave[rows, slot], time)
    endpoint = barycentric[rows, slot] + stop[:, None] * slopes[rows, slot]
    facet_tie = jnp.sum(jnp.abs(endpoint) <= tolerance, axis=1) > 1
    tied = found & (facet_tie | (jnp.sum(outgoing, axis=1) > 1))
    return choice, stop, tied


def _walk_facet_intervals(
    start: Array,
    end: Array,
    origins: Array,
    gradients: Array,
    jacobians: Array,
    geometry_valid: Array,
    star_cells: Array,
    star_valid: Array,
    initial_cells: Array,
    capacity: int,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Bounded exact walk with deterministic lowest-index outgoing-cell ties."""
    point_count = start.shape[0]
    ids = jnp.full((point_count, capacity), -1, dtype=jnp.int32)
    intervals = jnp.zeros((point_count, capacity, 2), dtype=start.dtype)
    valid = jnp.zeros((point_count, capacity), dtype=jnp.bool_)
    tied = jnp.zeros_like(valid)
    cursor = jnp.zeros((point_count,), dtype=start.dtype)

    def advance(
        slot: int, carry: tuple[Array, Array, Array, Array, Array, Array]
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        routes, spans, active, ties, time, current = carry
        choice, stop, facet_tie = _outgoing_affine_cell(
            start,
            end,
            origins,
            gradients,
            jacobians,
            geometry_valid,
            star_cells,
            star_valid,
            current,
            time,
        )
        admitted = choice >= 0
        routes = routes.at[:, slot].set(choice)
        spans = spans.at[:, slot].set(
            jnp.stack(
                (jnp.where(admitted, time, 0), jnp.where(admitted, stop, 0)), axis=1
            )
        )
        active = active.at[:, slot].set(admitted)
        ties = ties.at[:, slot].set(facet_tie)
        return routes, spans, active, ties, stop, jnp.where(admitted, choice, current)

    return jax.lax.fori_loop(
        0, capacity, advance, (ids, intervals, valid, tied, cursor, initial_cells)
    )


__all__ = [
    "AbstractCellLocator",
    "CellLocationResult",
    "CellLocationStatus",
    "PreparedSimplicialCellLocator",
    "SegmentLocationResult",
    "SimplicialLocationPolicy",
]
