#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Finite-volume cell reconstructions as evidenced coordinate field views.

Structured grids locate points by exact index arithmetic on the prepared axis
edges; unstructured meshes locate points with an explicit inverse cell map
(`AbstractCellLocator`). Every finite-volume reconstruction is discontinuous
across faces, so the trace policy is cell-sided: a point on a face lies in
several cells and needs a bound trace side. No kernel searches for a nearest
cell; points outside every cell are `OUTSIDE_SUPPORT`.
"""

from __future__ import annotations

from math import isfinite, prod
from typing import Any, assert_never, final

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array

from phydrax.ein import contract

from ..._differentiation import (
    branch_policy_contract,
    BranchDifferentiationPolicy,
    DerivativeRegularity,
    DerivativeSurface,
)
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._interpolation import GatherStencil
from ..._model._ports import ValuePort
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...geometry._contracts import compiled_geometry_identity
from ...sparse import linear_apply, linear_transpose_apply
from ...typing import checked, parse
from .._cell_complex import PolyhedralConnectivity
from .._cell_geometry import CellGeometrySpec
from .._cell_geometry_validity import cell_geometry_id
from .._cell_locator import AbstractCellLocator, CellLocationStatus
from .._cell_mesh import CellMesh
from .._mapped_locator import (
    MappedLocationPolicy,
    prepare_owner_local_mapped_cell_locator,
    PreparedMappedCellLocator,
    PreparedMappedCellMap,
)
from .._polyhedral_locator import PreparedPolyhedralCellLocator
from .._reference_cell import reference_cell_topology
from .._simplicial_locator import (
    PreparedSimplicialCellLocator,
    SimplicialLocationPolicy,
)
from .._view_support import (
    cell_location_status,
    MappedFieldSupport,
    OwnerLocalCellGeometry,
    OwnerLocalFieldSupport,
    prepare_mapped_field_support,
    simplicial_mesh_support_geometry,
    tensor_box_support_geometry,
    verify_mesh_support_geometry,
)
from .._views import (
    AbstractFieldReconstructionKernel,
    FieldQueryEvidence,
    FieldQueryStatus,
    FieldSideBinding,
    FieldSupportCoverage,
    FieldTracePolicy,
    FieldTraceSide,
    PreparedFieldReconstruction,
)
from ._cell_polynomial import PreparedCellPolynomialReconstruction
from ._reconstruction import (
    AbstractFaceReconstructionPlan,
    PiecewiseConstantReconstruction,
)
from ._side_trace import (
    finite_volume_field_space_id,
    finite_volume_scalar_space,
    FiniteVolumeCoefficientLayout,
    mesh_cell_dimension,
    structured_axis_edges,
)
from ._structured import FiniteVolumeDiscretization
from ._triangle_fv import TriangleFiniteVolumeDiscretization
from ._triangle_polynomial import TriangleKExactReconstructionPlan
from ._triangle_reconstruction import TriangleMUSCLReconstructionPlan
from ._unstructured import UnstructuredFiniteVolumeDiscretization
from ._unstructured_weno import PreparedUnstructuredWENOZReconstruction


_SIMPLICES = ("triangle", "tetrahedron")
# WENO-Z weights and MUSCL limiters branch on max/min indicators; derivatives
# with respect to the cell averages are those of the executed branch.
_WENO_BRANCH_POLICY = BranchDifferentiationPolicy.BRANCHWISE

UnstructuredCellReconstruction = (
    PiecewiseConstantReconstruction
    | PreparedCellPolynomialReconstruction
    | PreparedUnstructuredWENOZReconstruction
    | TriangleKExactReconstructionPlan
    | TriangleMUSCLReconstructionPlan
)
_MeshDiscretization = (
    UnstructuredFiniteVolumeDiscretization | TriangleFiniteVolumeDiscretization
)


def _selection(accepted: Array, side: FieldSideBinding | None, /) -> tuple[Array, Array]:
    """Per-candidate shares: every containing cell for averages, else the first."""
    count = jnp.sum(accepted, axis=1, dtype=jnp.int32)
    if side is not None and side.side == "average":
        share = accepted / jnp.maximum(count, 1)[:, None]
    else:
        first = jnp.argmax(accepted, axis=1)
        share = (jnp.arange(accepted.shape[1])[None, :] == first[:, None]) & accepted
    return share, count


def _sided_status(status: Array, count: Array, side: FieldSideBinding | None, /) -> Array:
    """Discontinuous cell reconstructions need one side where cells meet."""
    if side is not None and side.side == "average":
        return status
    unresolved = (
        FieldQueryStatus.SIDE_REQUIRED
        if side is None
        else FieldQueryStatus.SIDE_UNRESOLVED
    )
    return jnp.where(
        (status == int(FieldQueryStatus.VALID)) & (count > 1), int(unresolved), status
    ).astype(jnp.int32)


def _masked_share(share: Array, status: Array, dtype: jnp.dtype, /) -> Array:
    valid = status == int(FieldQueryStatus.VALID)
    return jnp.where(valid[:, None], share, 0).astype(dtype)


def _require_value_order(derivative: tuple[int, ...], /) -> None:
    if any(derivative):
        raise ValueError(
            "Piecewise-constant cell averages have no coordinate derivatives."
        )


@final
class StructuredFiniteVolumeFieldReconstructionKernel(
    AbstractFieldReconstructionKernel, NonTrainableState
):
    """Piecewise-constant cell averages on a structured tensor grid.

    A point is located by index arithmetic on the prepared axis edges: along
    each axis it lies in the cells whose closed intervals contain it (within an
    absolute `tolerance` per axis), so interior faces belong to both adjacent
    cells. Face orientation is the canonical positive-axis one: the owner of an
    interior face is the lower cell along its normal axis.
    """

    edges: tuple[Array, ...]
    tolerances: Array
    cell_shape: tuple[int, ...] = eqx.field(static=True)
    _kernel_id: str = eqx.field(static=True)

    def __init__(
        self,
        edges: tuple[np.ndarray, ...],
        /,
        *,
        location_tolerance: float,
        field_space_id: str,
    ) -> None:
        axes = tuple(np.asarray(values, dtype=np.float64) for values in edges)
        if not axes or any(
            values.ndim != 1
            or values.size < 2
            or not np.all(np.isfinite(values))
            or np.any(np.diff(values) <= 0.0)
            for values in axes
        ):
            raise ValueError("Axis edges must be finite, increasing, and span a cell.")
        tolerance = float(location_tolerance)
        if not isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("location_tolerance must be finite and non-negative.")
        absolute = np.asarray(
            [tolerance * (values[-1] - values[0]) for values in axes], dtype=np.float64
        )
        if any(
            2.0 * width >= np.min(np.diff(values))
            for width, values in zip(absolute, axes, strict=True)
        ):
            raise ValueError(
                "location_tolerance must be below half the smallest cell width."
            )
        self.edges = tuple(jnp.asarray(values) for values in axes)
        self.tolerances = jnp.asarray(absolute)
        self.cell_shape = tuple(values.size - 1 for values in axes)
        self._kernel_id = canonical_fingerprint(
            {
                "kind": "structured-finite-volume-cell-average-kernel",
                "edges": [array_tree_fingerprint(values) for values in axes],
                "location_tolerance": tolerance,
                "field_space": field_space_id,
            }
        )

    @property
    def kernel_id(self) -> str:
        return self._kernel_id

    @property
    def cell_count(self) -> int:
        return prod(self.cell_shape)

    @property
    def support_coverage(self) -> FieldSupportCoverage:
        return "complete"

    def _candidates(self, points: Array, /) -> tuple[Array, Array, Array]:
        """Row-major ids of every containing cell, their validity, and inside flags."""
        finite = jnp.all(jnp.isfinite(points), axis=1)
        inside = finite
        lower_cells, upper_cells = [], []
        for axis, edges in enumerate(self.edges):
            coordinate = points[:, axis]
            tolerance = self.tolerances[axis]
            last = self.cell_shape[axis] - 1
            lower = jnp.searchsorted(edges, coordinate - tolerance, side="left") - 1
            upper = jnp.searchsorted(edges, coordinate + tolerance, side="right") - 1
            inside = (
                inside
                & (coordinate >= edges[0] - tolerance)
                & (coordinate <= edges[-1] + tolerance)
            )
            lower_cells.append(jnp.clip(lower, 0, last).astype(jnp.int32))
            upper_cells.append(jnp.clip(upper, 0, last).astype(jnp.int32))
        cells, valid = [], []
        for corner in range(1 << len(self.edges)):
            index = jnp.zeros(points.shape[:1], dtype=jnp.int32)
            corner_valid = inside
            for axis, size in enumerate(self.cell_shape):
                upper_corner = bool(corner & (1 << axis))
                if upper_corner:
                    corner_valid = corner_valid & (upper_cells[axis] > lower_cells[axis])
                axis_cell = upper_cells[axis] if upper_corner else lower_cells[axis]
                index = index * size + axis_cell
            cells.append(index)
            valid.append(corner_valid)
        return jnp.stack(cells, axis=1), jnp.stack(valid, axis=1), inside

    def locate(
        self,
        points: Array,
        derivative: tuple[int, ...],
        side: FieldSideBinding | None,
        /,
    ) -> tuple[GatherStencil, FieldQueryEvidence]:
        _require_value_order(derivative)
        cells, accepted, inside = self._candidates(points)
        if side is not None and side.cell_mask is not None:
            accepted = accepted & side.cell_mask[cells]
        share, count = _selection(accepted, side)
        finite = jnp.all(jnp.isfinite(points), axis=1)
        status = jnp.where(
            ~finite,
            int(FieldQueryStatus.NONFINITE),
            jnp.where(
                ~inside,
                int(FieldQueryStatus.OUTSIDE_SUPPORT),
                jnp.where(
                    count > 0,
                    int(FieldQueryStatus.VALID),
                    int(FieldQueryStatus.SIDE_UNRESOLVED),
                ),
            ),
        ).astype(jnp.int32)
        status = _sided_status(status, count, side)
        route = GatherStencil(
            indices=cells,
            weights=_masked_share(share, status, points.dtype),
            source_size=self.cell_count,
            valid=accepted,
        )
        conditioning = jnp.ones(points.shape[:1], dtype=points.dtype)
        return route, FieldQueryEvidence(
            status, conditioning, count, kernel_id=self.kernel_id
        )

    def apply(self, route: GatherStencil, coefficients: Array, /) -> Array:
        cells = coefficients.reshape(
            (self.cell_count, *coefficients.shape[len(self.cell_shape) :])
        )
        return linear_apply(route.relation, route.weights, cells)

    def transpose(self, route: GatherStencil, cotangent: Array, /) -> Array:
        scattered = linear_transpose_apply(route.relation, route.weights, cotangent)
        return scattered.reshape((*self.cell_shape, *cotangent.shape[1:]))

    def bind_side(
        self,
        sites: np.ndarray,
        side: FieldTraceSide,
        cell_ids: np.ndarray | None,
        /,
    ) -> tuple[np.ndarray | None, np.ndarray]:
        cells, valid, inside = (
            np.asarray(value) for value in self._candidates(jnp.asarray(sites))
        )
        if not np.all(inside):
            raise ValueError("Every trace site must lie in the finite-volume grid.")
        containing = np.where(valid, cells, -1)
        if side == "average":
            if cell_ids is not None:
                raise ValueError("Average traces combine every containing cell.")
            return None, np.full(sites.shape[0], -1, dtype=np.int32)
        if cell_ids is None:
            site_cells = _oriented_side_cells(containing, side)
        else:
            if np.any(np.all(containing != cell_ids[:, None], axis=1)):
                raise ValueError("cell_ids must name a cell containing each trace site.")
            site_cells = cell_ids.astype(np.int32)
        mask = np.zeros((self.cell_count,), dtype=np.bool_)
        mask[site_cells] = True
        if np.any(np.sum(valid & mask[cells], axis=1) != 1):
            raise ValueError(
                "The side cells do not resolve every trace site to exactly its "
                "declared cell; the side region is ambiguous."
            )
        return mask, site_cells


def _oriented_side_cells(containing: np.ndarray, side: FieldTraceSide, /) -> np.ndarray:
    """Owner/neighbor cells of face sites under positive-axis face orientation.

    A site in one cell is a boundary face site: its owner is that cell and it
    has no neighbor. A site in two cells lies on one interior face whose owner
    is the lower (smaller row-major id) cell.
    """
    present = containing >= 0
    count = np.sum(present, axis=1)
    lowest = np.min(np.where(present, containing, np.iinfo(np.int32).max), axis=1)
    highest = np.max(containing, axis=1)
    match side:
        case "owner":
            resolved = (count == 1) | (count == 2)
            cells = lowest
        case "neighbor":
            resolved = count == 2
            cells = highest
        case _:
            raise ValueError(f"Unknown trace side {side!r}.")
    if not np.all(resolved):
        raise ValueError(
            f"{side!r} traces at sites on several faces (or without a neighbor "
            "cell) require explicit cell_ids."
        )
    return cells.astype(np.int32)


@final
class _WENORoute(StrictModule):
    cells: Array
    basis: Array
    share: Array
    constant: bool = eqx.field(static=True)


@final
class _TriangleMUSCLRoute(StrictModule):
    cells: Array
    directions: Array
    share: Array
    constant: bool = eqx.field(static=True)


@final
class UnstructuredFiniteVolumeFieldReconstructionKernel(
    AbstractFieldReconstructionKernel, NonTrainableState
):
    """Located cell reconstruction on an unstructured or triangular FV mesh.

    Points are located by an explicit `AbstractCellLocator` inverse cell map.
    Inside a cell the value is the prepared reconstruction: the cell average
    (`PiecewiseConstantReconstruction`), the conservative k-exact polynomial
    (`PreparedCellPolynomialReconstruction` or `TriangleKExactReconstructionPlan`,
    linear in the averages), the WLSQ MUSCL plane
    (`TriangleMUSCLReconstructionPlan`; linear when unlimited, otherwise scaled
    by the cell's limiter factor), or the WENO-Z blended polynomial
    (`PreparedUnstructuredWENOZReconstruction`, nonlinear in the averages).
    Coordinate derivatives differentiate the cell polynomial exactly.
    """

    locator: AbstractCellLocator
    reconstruction: UnstructuredCellReconstruction
    owner_cells: Array
    neighbor_cells: Array
    _cell_count: int = eqx.field(static=True)
    _kernel_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        locator: AbstractCellLocator,
        reconstruction: UnstructuredCellReconstruction,
        discretization: _MeshDiscretization | OwnerLocalCellGeometry,
        /,
        *,
        field_space_id: str,
        block_name: str | None = None,
    ) -> None:
        if isinstance(discretization, OwnerLocalCellGeometry):
            if not isinstance(reconstruction, PiecewiseConstantReconstruction):
                raise ValueError(
                    "Owner-local finite-volume field reconstruction currently "
                    "requires PiecewiseConstantReconstruction."
                )
            if block_name is None:
                raise ValueError("Owner-local field reconstruction requires block_name.")
            block = next(
                (item for item in discretization.blocks if item.name == block_name),
                None,
            )
            if block is None:
                raise ValueError(f"Owner-local geometry has no block {block_name!r}.")
            cell_map = getattr(locator, "cell_map", None)
            if (
                cell_map is None
                or getattr(cell_map, "local_view_id", None)
                != discretization.local_view_id
                or not np.array_equal(
                    np.asarray(cell_map.cell_global_ids, dtype=np.int64),
                    np.asarray(block.cell_ids, dtype=np.int64),
                )
            ):
                raise ValueError(
                    "Owner-local locator does not cover the exact source-bound block."
                )
            owner_cells = jnp.empty((0,), dtype=jnp.int32)
            neighbor_cells = jnp.empty((0,), dtype=jnp.int32)
            cell_count = int(block.cell_ids.shape[0])
            geometry_id = discretization.local_view_id
        else:
            if not isinstance(
                discretization,
                (
                    UnstructuredFiniteVolumeDiscretization,
                    TriangleFiniteVolumeDiscretization,
                ),
            ):
                raise TypeError(
                    "discretization must be an unstructured or triangular finite-volume "
                    "discretization, or OwnerLocalCellGeometry."
                )
            if block_name is not None:
                raise ValueError(
                    "block_name applies only to owner-local field reconstruction."
                )
            owner_cells = discretization.owner_cells
            neighbor_cells = discretization.neighbor_cells
            cell_count = discretization.cell_count
            geometry_id = discretization.prepared_id
        match reconstruction:
            case (
                PiecewiseConstantReconstruction()
                | TriangleKExactReconstructionPlan()
                | TriangleMUSCLReconstructionPlan()
            ):
                reconstruction_id = reconstruction.plan_id
            case (
                PreparedCellPolynomialReconstruction()
                | PreparedUnstructuredWENOZReconstruction()
            ):
                reconstruction_id = reconstruction.prepared_id
            case _:
                raise TypeError(
                    "reconstruction must be PiecewiseConstantReconstruction, "
                    "PreparedCellPolynomialReconstruction, "
                    "PreparedUnstructuredWENOZReconstruction, "
                    "TriangleKExactReconstructionPlan, or "
                    "TriangleMUSCLReconstructionPlan."
                )
        self.locator = locator
        self.reconstruction = reconstruction
        self.owner_cells = owner_cells
        self.neighbor_cells = neighbor_cells
        self._cell_count = cell_count
        self._kernel_id = canonical_fingerprint(
            {
                "kind": "unstructured-finite-volume-field-reconstruction-kernel",
                "locator": locator.locator_id,
                "reconstruction": reconstruction_id,
                "geometry": geometry_id,
                "field_space": field_space_id,
            }
        )

    @property
    def kernel_id(self) -> str:
        return self._kernel_id

    @property
    def cell_count(self) -> int:
        return self._cell_count

    @property
    def support_coverage(self) -> FieldSupportCoverage:
        return "complete"

    def locate(
        self,
        points: Array,
        derivative: tuple[int, ...],
        side: FieldSideBinding | None,
        /,
    ) -> tuple[GatherStencil | _WENORoute | _TriangleMUSCLRoute, FieldQueryEvidence]:
        mask = None if side is None else side.cell_mask
        location = self.locator.locate(points, cell_mask=mask)
        accepted = location.candidate_cells >= 0
        cells = jnp.where(accepted, location.candidate_cells, 0)
        share, count = _selection(accepted, side)
        status = _sided_status(cell_location_status(location.status), count, side)
        share = _masked_share(share, status, points.dtype)
        evidence = FieldQueryEvidence(
            status, location.jacobian_condition, count, kernel_id=self.kernel_id
        )
        constant = float(not any(derivative))
        route: GatherStencil | _WENORoute | _TriangleMUSCLRoute
        match self.reconstruction:
            case PiecewiseConstantReconstruction():
                _require_value_order(derivative)
                route = GatherStencil(
                    indices=cells,
                    weights=share,
                    source_size=self._cell_count,
                    valid=accepted,
                )
            case PreparedCellPolynomialReconstruction() as polynomial:
                route = _stencil_route(
                    _candidate_basis(polynomial, points, derivative, cells),
                    polynomial.stencil_cells,
                    polynomial.stencil_valid,
                    polynomial.factors,
                    cells,
                    accepted,
                    share,
                    constant,
                    self._cell_count,
                )
            case PreparedUnstructuredWENOZReconstruction():
                route = _WENORoute(
                    cells,
                    _candidate_basis(
                        self.reconstruction.optimal, points, derivative, cells
                    ),
                    share,
                    not any(derivative),
                )
            case TriangleKExactReconstructionPlan() as kexact:
                prepared = kexact.prepared
                count_, width = cells.shape
                repeated = jnp.broadcast_to(points[:, None, :], (count_, width, 2))
                basis = prepared.basis_derivative(
                    cells.reshape((-1,)),
                    repeated.reshape((-1, 1, 2)),
                    (int(derivative[0]), int(derivative[1])),
                )
                route = _stencil_route(
                    basis.reshape((count_, width, basis.shape[-1])),
                    prepared.neighbor_cells,
                    prepared.valid,
                    prepared.factors,
                    cells,
                    accepted,
                    share,
                    constant,
                    self._cell_count,
                )
            case TriangleMUSCLReconstructionPlan() as muscl:
                directions = _plane_directions(
                    muscl.gradient.discretization.cell_centers.astype(points.dtype),
                    points,
                    derivative,
                    cells,
                )
                if muscl.limiter == "unlimited":
                    route = _stencil_route(
                        directions,
                        muscl.gradient.neighbor_cells,
                        muscl.gradient.valid,
                        muscl.gradient.factors,
                        cells,
                        accepted,
                        share,
                        constant,
                        self._cell_count,
                    )
                else:
                    route = _TriangleMUSCLRoute(
                        cells, directions, share, not any(derivative)
                    )
            case _:
                raise TypeError("Unknown unstructured finite-volume reconstruction.")
        return route, evidence

    def apply(
        self,
        route: GatherStencil | _WENORoute | _TriangleMUSCLRoute,
        coefficients: Array,
        /,
    ) -> Array:
        match route:
            case GatherStencil():
                # locate() binds gather stencils for linear reconstructions.
                return linear_apply(route.relation, route.weights, coefficients)
            case _WENORoute():
                if not isinstance(
                    self.reconstruction, PreparedUnstructuredWENOZReconstruction
                ):
                    raise RuntimeError(
                        "Internal invariant failed: WENO routes need WENO-Z."
                    )
                modal = self.reconstruction.coefficients(coefficients)
                values = contract("pkf,pk...f->pk...", route.basis, modal[route.cells])
                if route.constant:
                    values = values + coefficients[route.cells]
                return contract("pk,pk...->p...", route.share, values)
            case _TriangleMUSCLRoute():
                if not isinstance(self.reconstruction, TriangleMUSCLReconstructionPlan):
                    raise RuntimeError(
                        "Internal invariant failed: limited routes need triangle MUSCL."
                    )
                flat = route.cells.reshape((-1,))
                gradient = self.reconstruction.gradient.cell_gradients(coefficients, flat)
                factor = self.reconstruction.cell_limiter_factors(coefficients, flat)
                values = factor * contract(
                    "r...i,ri->r...",
                    gradient,
                    route.directions.reshape((-1, route.directions.shape[-1])),
                )
                if route.constant:
                    values = values + coefficients[flat]
                return contract(
                    "pk,pk...->p...",
                    route.share,
                    values.reshape(route.cells.shape + values.shape[1:]),
                )
            case _:
                raise TypeError("Unknown unstructured finite-volume route.")

    def transpose(
        self,
        route: GatherStencil | _WENORoute | _TriangleMUSCLRoute,
        cotangent: Array,
        /,
    ) -> Array:
        match route:
            case GatherStencil():
                return linear_transpose_apply(route.relation, route.weights, cotangent)
            case _WENORoute() | _TriangleMUSCLRoute():
                raise ValueError(
                    "WENO-Z and limited MUSCL reconstructions are nonlinear in the "
                    "cell averages and have no algebraic transpose."
                )
            case _:
                raise TypeError("Unknown unstructured finite-volume route.")

    def bind_side(
        self,
        sites: np.ndarray,
        side: FieldTraceSide,
        cell_ids: np.ndarray | None,
        /,
    ) -> tuple[np.ndarray | None, np.ndarray]:
        location = self.locator.locate(jnp.asarray(sites))
        if np.any(np.asarray(location.status) != int(CellLocationStatus.LOCATED)):
            raise ValueError("Every trace site must lie in the finite-volume mesh.")
        containing = np.asarray(location.candidate_cells)
        if side == "average":
            if cell_ids is not None:
                raise ValueError("Average traces combine every containing cell.")
            return None, np.full(sites.shape[0], -1, dtype=np.int32)
        if cell_ids is None:
            site_cells = _face_side_cells(
                containing,
                side,
                np.asarray(self.owner_cells),
                np.asarray(self.neighbor_cells),
            )
        else:
            if np.any(np.all(containing != cell_ids[:, None], axis=1)):
                raise ValueError("cell_ids must name a cell containing each trace site.")
            site_cells = cell_ids.astype(np.int32)
        mask = np.zeros((self._cell_count,), dtype=np.bool_)
        mask[site_cells] = True
        masked = self.locator.locate(jnp.asarray(sites), cell_mask=jnp.asarray(mask))
        if np.any(np.asarray(masked.candidate_count) != 1) or np.any(
            np.asarray(masked.cell_ids) != site_cells
        ):
            raise ValueError(
                "The side cells do not resolve every trace site to exactly its "
                "declared cell; the side region is ambiguous."
            )
        return mask, site_cells


def _candidate_basis(
    polynomial: PreparedCellPolynomialReconstruction,
    points: Array,
    derivative: tuple[int, ...],
    cells: Array,
    /,
) -> Array:
    """Exact basis derivatives of every candidate cell at its query point."""
    count, width = cells.shape
    repeated = jnp.broadcast_to(points[:, None, :], (count, width, points.shape[1]))
    basis = polynomial.basis_derivative(
        cells.reshape((-1,)), repeated.reshape((-1, 1, points.shape[1])), derivative
    )
    return basis.reshape((count, width, basis.shape[-1]))


def _stencil_route(
    basis: Array,
    stencil_cells: Array,
    stencil_valid: Array,
    factors: Array,
    cells: Array,
    accepted: Array,
    share: Array,
    constant: float,
    cell_count: int,
    /,
) -> GatherStencil:
    """Fixed linear route `u(x) = c u_c + sum_f B_f(x) sum_s F[c, f, s] (u_s - u_c)`."""
    valid_stencil = stencil_valid[cells]
    neighbor_weights = jnp.where(
        valid_stencil,
        contract("pkf,pkfs->pks", basis, factors[cells].astype(basis.dtype)),
        0.0,
    )
    cell_weight = constant - jnp.sum(neighbor_weights, axis=-1)
    weights = (
        jnp.concatenate((cell_weight[..., None], neighbor_weights), axis=-1)
        * share[..., None]
    )
    indices = jnp.concatenate((cells[..., None], stencil_cells[cells]), axis=-1)
    valid = jnp.concatenate(
        (accepted[..., None], valid_stencil & accepted[..., None]), axis=-1
    )
    width = indices.shape[1] * indices.shape[2]
    return GatherStencil(
        indices=indices.reshape((-1, width)),
        weights=weights.reshape((-1, width)),
        source_size=cell_count,
        valid=valid.reshape((-1, width)),
    )


def _plane_directions(
    centers: Array, points: Array, derivative: tuple[int, ...], cells: Array, /
) -> Array:
    """Directions `d` with `D^a u(x) = [a = 0] u_c + phi_c g_c . d` on a plane."""
    order = sum(derivative)
    shape = cells.shape + (points.shape[1],)
    if order == 0:
        return points[:, None, :] - centers[cells]
    if order == 1:
        axis = derivative.index(1)
        unit = jnp.zeros((points.shape[1],), dtype=points.dtype).at[axis].set(1.0)
        return jnp.broadcast_to(unit, shape)
    return jnp.zeros(shape, dtype=points.dtype)


def _face_side_cells(
    containing: np.ndarray,
    side: FieldTraceSide,
    owner_cells: np.ndarray,
    neighbor_cells: np.ndarray,
    /,
) -> np.ndarray:
    """Owner/neighbor cells of face sites from the mesh's oriented face table."""
    faces = {
        (min(int(left), int(right)), max(int(left), int(right))): (int(left), int(right))
        for left, right in zip(owner_cells, neighbor_cells, strict=True)
        if right >= 0
    }
    resolved = []
    for row in containing:
        present = sorted(int(cell) for cell in row if cell >= 0)
        if len(present) == 1 and side == "owner":
            resolved.append(present[0])
            continue
        oriented = faces.get(tuple(present)) if len(present) == 2 else None
        if oriented is None:
            raise ValueError(
                f"{side!r} traces at sites that are not on exactly one face (or "
                "without a neighbor cell) require explicit cell_ids."
            )
        match side:
            case "owner":
                resolved.append(oriented[0])
            case "neighbor":
                resolved.append(oriented[1])
            case _:
                raise ValueError(f"Unknown trace side {side!r}.")
    return np.asarray(resolved, dtype=np.int32)


def _query_mesh(discretization: _MeshDiscretization, /) -> CellMesh:
    mesh = discretization.mesh
    if mesh is None:
        raise ValueError(
            "An empty owner shard has no local mesh for coordinate field queries."
        )
    return mesh


def _default_locator(
    discretization: _MeshDiscretization,
    policy: SimplicialLocationPolicy | MappedLocationPolicy | None,
    /,
) -> AbstractCellLocator:
    from ..fem._cell_map import PreparedFiniteElementCellMap
    from ..fem._generic import FiniteElementFieldSpec, FiniteElementPlan
    from ..fem._reference import discontinuous_element

    mesh = _query_mesh(discretization)
    if isinstance(mesh.connectivity, PolyhedralConnectivity):
        if policy is not None:
            raise ValueError(
                "Polyhedral location uses exact incidence predicates, not a Newton policy."
            )
        return PreparedPolyhedralCellLocator(mesh)
    blocks = mesh.blocks
    if len(blocks) != 1:
        raise ValueError(
            "Mixed finite-volume cell blocks require an explicit complete AbstractCellLocator."
        )
    block = blocks[0]
    coordinate_spec = CellGeometrySpec.affine(mesh)
    field = FiniteElementFieldSpec(
        "cell_average", discontinuous_element(block.cell_kind, 0)
    )
    prepared = FiniteElementPlan(mesh, field, coordinate_spec=coordinate_spec).prepare()
    if block.cell_kind in _SIMPLICES:
        if policy is None:
            simplex_policy = SimplicialLocationPolicy(
                block.cell_count,
                32,
                1 + len(reference_cell_topology(block.cell_kind).vertices),
            )
        elif isinstance(policy, SimplicialLocationPolicy):
            simplex_policy = policy
        else:
            raise TypeError("Simplex meshes require SimplicialLocationPolicy.")
        cell_map = PreparedFiniteElementCellMap(prepared, 0)
        return PreparedSimplicialCellLocator(
            cell_map, prepared.default_runtime.coordinates, simplex_policy
        )
    if policy is None:
        mapped_policy = MappedLocationPolicy()
    elif isinstance(policy, MappedLocationPolicy):
        mapped_policy = policy
    else:
        raise TypeError("Mapped coordinate meshes require MappedLocationPolicy.")
    cell_map = PreparedMappedCellMap(mesh, coordinate_spec, 0)
    return PreparedMappedCellLocator(
        cell_map,
        prepared.default_runtime.coordinates,
        mapped_policy,
        source_geometry=coordinate_spec,
    )


def _checked_locator(
    discretization: _MeshDiscretization,
    locator: AbstractCellLocator,
    /,
) -> AbstractCellLocator:
    if not isinstance(locator, AbstractCellLocator):
        raise TypeError("locator must be an AbstractCellLocator or None.")
    mesh = _query_mesh(discretization)
    if (
        len(mesh.blocks) != 1
        or locator.cell_map.topology_id != mesh.topology_id
        or locator.cell_map.cell_count != discretization.cell_count
        or not np.array_equal(
            np.asarray(locator.coordinates), np.asarray(discretization.vertices)
        )
    ):
        raise ValueError("The locator does not invert this finite-volume mesh.")
    return locator


def _require_mesh(
    prepared_on: FiniteVolumeDiscretization | _MeshDiscretization,
    discretization: FiniteVolumeDiscretization | _MeshDiscretization,
    /,
) -> None:
    if (
        isinstance(discretization, FiniteVolumeDiscretization)
        or prepared_on.prepared_id != discretization.prepared_id
    ):
        raise ValueError(
            "The cell reconstruction was prepared on a different finite-volume "
            "discretization."
        )


def _cell_reconstruction(
    reconstruction: Any,
    discretization: FiniteVolumeDiscretization | _MeshDiscretization,
    /,
) -> tuple[DerivativeRegularity, int, bool]:
    """Regularity, maximum derivative order, and coefficient linearity."""
    branchwise = branch_policy_contract(
        _WENO_BRANCH_POLICY, surfaces=(DerivativeSurface.PRIMAL_STATE,)
    ).conditions
    match reconstruction:
        case PiecewiseConstantReconstruction():
            return (
                DerivativeRegularity.piecewise_polynomial(continuity=-1, degree_bound=0),
                0,
                True,
            )
        case AbstractFaceReconstructionPlan():
            raise ValueError(
                "Directional face-trace plans (MUSCL, WENO, ...) reconstruct traces at "
                "faces axis by axis and define no point reconstruction inside cells; "
                "use PiecewiseConstantReconstruction, or a cell polynomial or WENO-Z "
                "reconstruction on an unstructured mesh."
            )
        case PreparedCellPolynomialReconstruction():
            _require_mesh(reconstruction.discretization, discretization)
            degree = reconstruction.basis.degree
            return (
                DerivativeRegularity.piecewise_polynomial(
                    continuity=-1, degree_bound=degree
                ),
                degree,
                True,
            )
        case PreparedUnstructuredWENOZReconstruction():
            _require_mesh(reconstruction.discretization, discretization)
            if reconstruction.limiter != "none":
                raise ValueError(
                    "A WENO-Z trace limiter scales each trace by its own evaluation "
                    "point set and defines no point reconstruction; prepare the view "
                    "with limiter='none'."
                )
            return (
                DerivativeRegularity.piecewise_smooth(
                    continuity=-1, conditions=branchwise
                ),
                reconstruction.optimal.basis.degree,
                False,
            )
        case TriangleKExactReconstructionPlan():
            _require_mesh(reconstruction.prepared.discretization, discretization)
            return (
                DerivativeRegularity.piecewise_polynomial(continuity=-1, degree_bound=2),
                2,
                True,
            )
        case TriangleMUSCLReconstructionPlan():
            _require_mesh(reconstruction.gradient.discretization, discretization)
            if reconstruction.limiter == "unlimited":
                return (
                    DerivativeRegularity.piecewise_polynomial(
                        continuity=-1, degree_bound=1
                    ),
                    1,
                    True,
                )
            return (
                DerivativeRegularity.piecewise_smooth(
                    continuity=-1, conditions=branchwise
                ),
                1,
                False,
            )
        case _:
            raise TypeError(
                "reconstruction must be PiecewiseConstantReconstruction, "
                "PreparedCellPolynomialReconstruction, "
                "PreparedUnstructuredWENOZReconstruction, "
                "TriangleKExactReconstructionPlan, or TriangleMUSCLReconstructionPlan."
            )


def prepare_finite_volume_field_reconstruction(
    discretization: FiniteVolumeDiscretization | _MeshDiscretization,
    reconstruction: Any,
    /,
    *,
    locator: AbstractCellLocator | None = None,
    location_policy: SimplicialLocationPolicy | MappedLocationPolicy | None = None,
    location_tolerance: float = 1.0e-12,
    support_geometry: Any = None,
    value_port: ValuePort | None = None,
    support_tolerance: float = 1.0e-9,
    layout: FiniteVolumeCoefficientLayout = "state",
) -> PreparedFieldReconstruction:
    """Prepare an evidenced coordinate reconstruction of one finite-volume field.

    `reconstruction` is the explicit cell reconstruction policy:
    `PiecewiseConstantReconstruction()` (cell averages; `C^-1` degree zero, no
    coordinate derivatives), a `PreparedCellPolynomialReconstruction` or
    `TriangleKExactReconstructionPlan` (k-exact, `C^-1` piecewise degree `k`,
    exact derivatives through order `k`), a `TriangleMUSCLReconstructionPlan`
    (WLSQ plane; linear when unlimited, otherwise scaled by the cell's limiter
    factor and nonlinear), or a `PreparedUnstructuredWENOZReconstruction` with
    `limiter="none"` (nonlinear in the averages, branchwise-differentiable,
    exact coordinate derivatives through the candidate degree). Polynomial and
    WENO-Z reconstructions exist on unstructured meshes and triangle
    reconstructions on triangular meshes; directional face-trace plans refuse.

    Structured grids locate points by index arithmetic on the axis edges
    (closed intervals within `location_tolerance` of each axis extent) and
    cover the grid box. Unstructured and triangular meshes need an inverse cell
    map: single-block simplex meshes use `SimplicialLocationPolicy`; other
    standard mapped cell families use `MappedLocationPolicy` and complete
    whole-source enclosures. Mixed families require an explicit complete locator.
    Mapped-reference `DomainCoverageCertificate` binds the exact `CellGeometrySpec`
    and a complete `PreparedMappedCellLocator`; its evidence, not a sampled
    surrogate, admits that field support. Coefficients
    are cell averages with the discretization's `state_shape`; `layout="scalar"`
    reconstructs a one-component structured field from its cell coordinates
    (`finite_volume_scalar_space`) as a scalar-valued field.
    """
    from ...geometry import CompiledGeometry
    from ...geometry._domain_certification import DomainCoverageCertificate

    if not isinstance(
        discretization,
        (
            FiniteVolumeDiscretization,
            UnstructuredFiniteVolumeDiscretization,
            TriangleFiniteVolumeDiscretization,
        ),
    ):
        raise TypeError(
            "discretization must be a FiniteVolumeDiscretization, an "
            "UnstructuredFiniteVolumeDiscretization, or a "
            "TriangleFiniteVolumeDiscretization."
        )
    layout_ = parse(layout, FiniteVolumeCoefficientLayout, "layout")
    regularity, maximum_order, linear = _cell_reconstruction(
        reconstruction, discretization
    )
    field_space_id = finite_volume_field_space_id(discretization)
    match discretization:
        case FiniteVolumeDiscretization():
            if locator is not None or location_policy is not None:
                raise ValueError(
                    "Structured grids locate points by index arithmetic; locators "
                    "apply to unstructured meshes."
                )
            edges = structured_axis_edges(discretization)
            kernel = StructuredFiniteVolumeFieldReconstructionKernel(
                edges,
                location_tolerance=location_tolerance,
                field_space_id=field_space_id,
            )
            lower = np.asarray([values[0] for values in edges], dtype=np.float64)
            upper = np.asarray([values[-1] for values in edges], dtype=np.float64)
            support_id = canonical_fingerprint(
                {
                    "kind": "structured-finite-volume-support",
                    "support": discretization.support.support_id,
                    "box": array_tree_fingerprint(np.stack((lower, upper))),
                }
            )
            geometry = tensor_box_support_geometry(
                lower,
                upper,
                support_geometry,
                feature_id=f"structured-finite-volume-support:{support_id}",
                tolerance=support_tolerance,
            )
            dimension = lower.size
        case (
            UnstructuredFiniteVolumeDiscretization()
            | TriangleFiniteVolumeDiscretization()
        ):
            mesh = _query_mesh(discretization)
            mapped_support: MappedFieldSupport | None = None
            mapped_requested = isinstance(
                support_geometry, (MappedFieldSupport, DomainCoverageCertificate)
            )
            declared = (
                discretization.coordinate_spec
                if isinstance(discretization, UnstructuredFiniteVolumeDiscretization)
                else None
            )
            if declared is not None:
                if isinstance(support_geometry, MappedFieldSupport):
                    query_geometry = support_geometry.geometry
                elif isinstance(support_geometry, DomainCoverageCertificate):
                    query_geometry = support_geometry.binding.geometry
                else:
                    raise ValueError(
                        "Declared mapped FV geometry requires mapped field support or coverage."
                    )
                if cell_geometry_id(query_geometry) != cell_geometry_id(declared):
                    raise ValueError(
                        "Mapped FV field support must bind the declared coordinate geometry."
                    )
            mapped_policy: MappedLocationPolicy | None = None
            if mapped_requested:
                if location_policy is not None and not isinstance(
                    location_policy, MappedLocationPolicy
                ):
                    raise TypeError(
                        "Mapped reference coverage requires MappedLocationPolicy."
                    )
                mapped_policy = location_policy
            if mapped_requested and not isinstance(
                discretization, UnstructuredFiniteVolumeDiscretization
            ):
                raise TypeError(
                    "Mapped reference coverage requires an unstructured CellMesh finite-volume owner."
                )
            if isinstance(support_geometry, MappedFieldSupport):
                if (
                    locator is not None
                    and locator.locator_id != support_geometry.locator_id
                ):
                    raise ValueError(
                        "The mapped field support locator cannot be replaced."
                    )
                if (
                    mapped_policy is not None
                    and support_geometry.locator.policy.policy_id
                    != mapped_policy.policy_id
                ):
                    raise ValueError(
                        "Mapped field support already binds its locator policy."
                    )
                if support_geometry.mesh.mesh_id != mesh.mesh_id:
                    raise ValueError(
                        "Mapped field support must bind this finite-volume mesh."
                    )
                located = support_geometry.locator
                support_geometry.require_locator(located)
                mapped_support = support_geometry
            elif isinstance(support_geometry, DomainCoverageCertificate):
                exact_mesh = support_geometry.binding.mesh
                exact_geometry = support_geometry.binding.geometry
                if exact_mesh.mesh_id != mesh.mesh_id or len(exact_mesh.blocks) != 1:
                    raise ValueError(
                        "Mapped FV coverage must bind this complete single-block mesh."
                    )
                if locator is None:
                    mapped_cell_map = PreparedMappedCellMap(exact_mesh, exact_geometry, 0)
                    mapped_policy = (
                        MappedLocationPolicy() if mapped_policy is None else mapped_policy
                    )
                    locator = PreparedMappedCellLocator(
                        mapped_cell_map,
                        exact_geometry.resolve(exact_mesh)[2],
                        mapped_policy,
                        source_geometry=exact_geometry,
                    )
                if not isinstance(locator, PreparedMappedCellLocator):
                    raise TypeError(
                        "Mapped FV coverage requires PreparedMappedCellLocator."
                    )
                if (
                    mapped_policy is not None
                    and locator.policy.policy_id != mapped_policy.policy_id
                ):
                    raise ValueError(
                        "Mapped locator and location_policy must bind one identical policy."
                    )
                located = locator
                mapped_support = prepare_mapped_field_support(
                    exact_mesh, exact_geometry, located, support_geometry
                )
            else:
                if locator is None:
                    located = _default_locator(discretization, location_policy)
                else:
                    located = _checked_locator(discretization, locator)
                    if location_policy is not None:
                        if isinstance(located, PreparedMappedCellLocator):
                            if not isinstance(location_policy, MappedLocationPolicy):
                                raise TypeError(
                                    "PreparedMappedCellLocator requires MappedLocationPolicy."
                                )
                            if located.policy.policy_id != location_policy.policy_id:
                                raise ValueError(
                                    "Explicit mapped locator binds a different location policy."
                                )
                        elif isinstance(located, PreparedSimplicialCellLocator):
                            if not isinstance(location_policy, SimplicialLocationPolicy):
                                raise TypeError(
                                    "PreparedSimplicialCellLocator requires SimplicialLocationPolicy."
                                )
                            if located.policy.policy_id != location_policy.policy_id:
                                raise ValueError(
                                    "Explicit simplex locator binds a different location policy."
                                )
                        else:
                            raise ValueError(
                                "location_policy applies only to canonical mapped/simplex locators."
                            )
            kernel = UnstructuredFiniteVolumeFieldReconstructionKernel(
                located, reconstruction, discretization, field_space_id=field_space_id
            )
            match discretization:
                case UnstructuredFiniteVolumeDiscretization():
                    topology_id = discretization.topology_id
                    geometry_id = discretization.geometry_id
                case TriangleFiniteVolumeDiscretization():
                    topology_id = discretization.mesh.topology_id
                    geometry_id = discretization.mesh.geometry_id
                case _:
                    assert_never(discretization)
            support_id = canonical_fingerprint(
                {
                    "kind": "unstructured-finite-volume-support",
                    "topology": topology_id,
                    "geometry": geometry_id,
                }
            )
            tolerance = float(support_tolerance)
            if not isfinite(tolerance) or tolerance < 0.0:
                raise ValueError("support_tolerance must be finite and non-negative.")
            if mapped_support is not None:
                mapped_support.require_locator(located)
                geometry = mapped_support
            elif isinstance(support_geometry, CompiledGeometry):
                verify_mesh_support_geometry(
                    support_geometry, located, tolerance=tolerance
                )
                geometry = support_geometry
            elif support_geometry is None:
                geometry = simplicial_mesh_support_geometry(located, support_id)
            else:
                raise TypeError(
                    "support_geometry must be a CompiledGeometry, mapped field support, mapped coverage, or None."
                )
            support_id = canonical_fingerprint(
                {
                    "kind": "finite-volume-query-support-binding",
                    "mesh_support": support_id,
                    "authority": (
                        geometry.support_id
                        if isinstance(geometry, MappedFieldSupport)
                        else compiled_geometry_identity(geometry)
                    ),
                }
            )
            dimension = mesh_cell_dimension(discretization)
        case _:
            raise TypeError(
                "discretization must be a FiniteVolumeDiscretization or an "
                "UnstructuredFiniteVolumeDiscretization."
            )
    match layout_:
        case "state":
            components: tuple[int, ...] = (discretization.component_count,)
            coefficient_shape = discretization.state_shape
        case "scalar":
            if not isinstance(discretization, FiniteVolumeDiscretization):
                raise ValueError(
                    "Scalar cell layouts are published by structured finite-volume "
                    "grids; mesh owners reconstruct the cell-average state layout."
                )
            components = ()
            coefficient_shape = finite_volume_scalar_space(discretization).shape
        case _:
            assert_never(layout_)
    if value_port is None:
        cell_space = discretization.cell_space
        if cell_space is None:
            raise ValueError(
                "Coordinate field queries require an actual local cell field space."
            )
        port = ValuePort(
            cell_space.name,
            event_shape=components,
            component_ids=discretization.component_names,
            representation="finite-volume-field",
            space_id=field_space_id,
        )
    else:
        port = value_port
    if not isinstance(port, ValuePort):
        raise TypeError("value_port must be a ValuePort or None.")
    if port.event_shape != components:
        raise ValueError(
            "value_port event_shape must be the finite-volume component shape."
        )
    return PreparedFieldReconstruction(
        kernel,
        support_geometry=geometry,
        value_port=port,
        regularity=regularity,
        trace_policy=FieldTracePolicy("cell-sided"),
        coefficient_shape=coefficient_shape,
        physical_dimension=dimension,
        maximum_derivative_order=maximum_order,
        field_space_id=field_space_id,
        support_id=support_id,
        coefficient_linear=linear,
    )


def prepare_owner_local_finite_volume_field_reconstruction(
    view: OwnerLocalCellGeometry,
    block_name: str,
    field_name: str,
    /,
    *,
    value_port: ValuePort | None = None,
    reconstruction: PiecewiseConstantReconstruction | None = None,
) -> PreparedFieldReconstruction:
    """Prepare a cell-average field reconstruction over one exact local block.

    The reconstruction is source-bound to the accepted owner-local view and
    uses the canonical mapped or authored-polyhedral locator. Only P0 cell
    averages are accepted here; higher-order local kernels need their own
    complete stencil evidence.
    """
    if not isinstance(view, OwnerLocalCellGeometry):
        raise TypeError("view must be an OwnerLocalCellGeometry.")
    if not isinstance(block_name, str) or not block_name:
        raise ValueError("block_name must be a non-empty string.")
    if not isinstance(field_name, str) or not field_name:
        raise ValueError("field_name must be a non-empty string.")
    reconstruction_ = (
        PiecewiseConstantReconstruction() if reconstruction is None else reconstruction
    )
    if not isinstance(reconstruction_, PiecewiseConstantReconstruction):
        raise ValueError(
            "Owner-local finite-volume reconstruction requires "
            "PiecewiseConstantReconstruction."
        )
    block = next((item for item in view.blocks if item.name == block_name), None)
    if block is None:
        raise ValueError(f"Owner-local geometry has no block {block_name!r}.")
    if block.cell_ids.shape[0] == 0:
        raise ValueError(
            "An owner-local field reconstruction requires at least one local cell."
        )
    locator = (
        PreparedPolyhedralCellLocator.from_owner_local_geometry(view, block_name)
        if block.cell_kind == "polyhedron"
        else prepare_owner_local_mapped_cell_locator(view, block_name)
    )
    if value_port is not None and not isinstance(value_port, ValuePort):
        raise TypeError("value_port must be a ValuePort or None.")
    if value_port is not None and value_port.semantic_id != field_name:
        raise ValueError("value_port semantic_id must equal field_name.")
    field_space_id = (
        value_port.space_id
        if value_port is not None and value_port.space_id is not None
        else canonical_fingerprint(
            {
                "kind": "owner-local-finite-volume-field-space",
                "source": (view.source_id, view.source_revision),
                "field": field_name,
            }
        )
    )
    port = (
        ValuePort(
            field_name,
            event_shape=(),
            component_ids=(field_name,),
            representation="finite-volume-field",
            space_id=field_space_id,
        )
        if value_port is None
        else value_port
    )
    kernel = UnstructuredFiniteVolumeFieldReconstructionKernel(
        locator,
        reconstruction_,
        view,
        field_space_id=field_space_id,
        block_name=block_name,
    )
    support = OwnerLocalFieldSupport(view, locator, block_name)
    return PreparedFieldReconstruction(
        kernel,
        support_geometry=support,
        value_port=port,
        regularity=DerivativeRegularity.piecewise_polynomial(
            continuity=-1, degree_bound=0
        ),
        trace_policy=FieldTracePolicy("cell-sided"),
        coefficient_shape=(block.cell_ids.shape[0], *port.event_shape),
        physical_dimension=support.ambient_dimension,
        maximum_derivative_order=0,
        field_space_id=field_space_id,
        support_id=support.support_id,
        coefficient_linear=True,
    )


__all__ = [
    "StructuredFiniteVolumeFieldReconstructionKernel",
    "UnstructuredFiniteVolumeFieldReconstructionKernel",
    "prepare_finite_volume_field_reconstruction",
    "prepare_owner_local_finite_volume_field_reconstruction",
]
