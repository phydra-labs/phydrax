#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import product
from math import comb
from typing import cast, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._custom_root import custom_root
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...linalg import (
    ArraySpace,
    DenseLinearOperator,
    FailurePolicy,
    FunctionLinearOperator,
    OperatorProperties,
    SmallLinearSolvePlan,
    solve_small_linear,
)
from ...linalg.eigen import (
    Eigenproblem,
    self_adjoint_spectrum,
    SelfAdjointSpectrumPolicy,
)
from ...typing import checked
from ..iga._overlay import IntegrationOverlay
from ..iga._topology import PatchAtlas
from ._interface import (
    assemble_contact_interface_traction,
    ContactInterfaceKinematics,
    ContactInterfacePlan,
    evaluate_contact_interface,
)
from ._precision import ContactPrecisionPolicy
from ._proxy import ContactProxyPlan, PreparedContactProxy
from ._surface import CollisionSurfacePlan


class IGATraceProjectionEvidence(StrictModule):
    primal_pairing: Array
    transpose_pairing: Array
    transpose_residual: Array
    scale: Array
    finite: Array
    successful: Array
    projection_id: str = eqx.field(static=True)


class IGATraceProjection(StrictModule, NonTrainableState):
    """Arbitrary coefficient-to-trace map with an explicitly supplied exact transpose."""

    matrix: Array
    constant_reproduction_error: Array
    source_coefficient_count: int = eqx.field(static=True)
    trace_coefficient_count: int = eqx.field(static=True)
    projection_id: str = eqx.field(static=True)

    def __init__(
        self,
        matrix: ArrayLike,
        /,
        *,
        require_constant_reproduction: bool = True,
        constant_tolerance: float = 1.0e-12,
        projection_id: str | None = None,
    ) -> None:
        values = np.asarray(matrix, dtype=np.float64)
        tolerance = float(constant_tolerance)
        if values.ndim != 2 or 0 in values.shape:
            raise ValueError("IGA trace projection must be one nonempty matrix.")
        if np.any(~np.isfinite(values)):
            raise ValueError("IGA trace projection must be finite.")
        if not np.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("constant_tolerance must be finite and positive.")
        constant_error = np.max(np.abs(values.sum(axis=1) - 1.0), initial=0.0)
        if require_constant_reproduction and constant_error > tolerance:
            raise ValueError(
                "IGA geometric trace projection must reproduce constants exactly."
            )
        self.matrix = jnp.asarray(values)
        self.constant_reproduction_error = jnp.asarray(constant_error)
        self.source_coefficient_count = values.shape[1]
        self.trace_coefficient_count = values.shape[0]
        self.projection_id = (
            canonical_fingerprint(
                {
                    "kind": "iga-trace-projection",
                    "matrix": array_tree_fingerprint(values),
                    "constant_tolerance": tolerance.hex(),
                }
            )
            if projection_id is None
            else str(projection_id)
        )
        if not self.projection_id:
            raise ValueError("projection_id must be nonempty.")

    def apply(self, coefficients: ArrayLike, /) -> Array:
        values = jnp.asarray(coefficients)
        if values.ndim == 0 or values.shape[0] != self.source_coefficient_count:
            raise ValueError("IGA trace source has an incompatible leading dimension.")
        return ein.contract("ts,s...->t...", self.matrix.astype(values.dtype), values)

    def transpose(self, trace_dual: ArrayLike, /) -> Array:
        values = jnp.asarray(trace_dual)
        if values.ndim == 0 or values.shape[0] != self.trace_coefficient_count:
            raise ValueError("IGA trace dual has an incompatible leading dimension.")
        return ein.contract("ts,t...->s...", self.matrix.astype(values.dtype), values)

    def duality_evidence(
        self,
        coefficients: ArrayLike,
        trace_dual: ArrayLike,
        /,
    ) -> IGATraceProjectionEvidence:
        source = jnp.asarray(coefficients)
        dual = jnp.asarray(trace_dual, dtype=source.dtype)
        mapped = self.apply(source)
        pulled = self.transpose(dual)
        if mapped.shape != dual.shape or pulled.shape != source.shape:
            raise ValueError("IGA trace duality operands have incompatible shapes.")
        primal = jnp.sum(mapped * dual)
        transpose = jnp.sum(source * pulled)
        residual = primal - transpose
        scale = jnp.maximum(1.0, jnp.maximum(jnp.abs(primal), jnp.abs(transpose)))
        tolerance = jnp.finfo(source.dtype).eps * max(32, 4 * self.matrix.size)
        finite = jnp.all(jnp.isfinite(jnp.stack((primal, transpose, residual, scale))))
        successful = finite & (jnp.abs(residual) <= tolerance * scale)
        return IGATraceProjectionEvidence(
            primal,
            transpose,
            residual,
            scale,
            finite,
            successful,
            self.projection_id,
        )


class IGASweptPatchBounds(StrictModule, NonTrainableState):
    lower: Array
    upper: Array
    inflation: Array
    patch_ids: tuple[str, ...] = eqx.field(static=True)
    geometry_certificate_id: str = eqx.field(static=True)
    finite: Array
    conservative: Array
    successful: Array
    epoch_id: str = eqx.field(static=True)


class PreparedIGASplinePatchProxy(StrictModule, NonTrainableState):
    proxy: PreparedContactProxy
    patch_ids: tuple[str, ...] = eqx.field(static=True)
    geometry_certificate_id: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def positions(self, control_displacement: ArrayLike, /) -> Array:
        return self.proxy.positions(control_displacement)

    def effort_pullback(self, proxy_effort: ArrayLike, /) -> Array:
        return self.proxy.effort_pullback(proxy_effort)


class CertifiedSplinePatchProxyPlan(StrictModule, NonTrainableState):
    """Candidate-only spline proxy whose error is never promoted to geometry truth."""

    atlas: PatchAtlas
    topology: CollisionSurfacePlan
    projection: IGATraceProjection
    patch_control_indices: Array
    proxy_vertex_patch_indices: Array
    patch_approximation_error: Array
    convex_hull_certified: bool = eqx.field(static=True)
    geometry_certificate_id: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        atlas: PatchAtlas,
        topology: CollisionSurfacePlan,
        projection: IGATraceProjection,
        patch_control_indices: ArrayLike,
        proxy_vertex_patch_indices: ArrayLike,
        patch_approximation_error: ArrayLike,
        /,
        *,
        convex_hull_certified: bool,
        geometry_certificate_id: str,
    ) -> None:
        controls = np.asarray(patch_control_indices)
        vertex_patch = np.asarray(proxy_vertex_patch_indices)
        error = np.asarray(patch_approximation_error, dtype=np.float64)
        patch_count = len(atlas.topologies)
        if (
            controls.ndim != 2
            or controls.shape[0] != patch_count
            or not np.issubdtype(controls.dtype, np.integer)
        ):
            raise TypeError(
                "patch_control_indices must be one padded integer row per atlas patch."
            )
        controls = controls.astype(np.int32, copy=False)
        if np.any(controls < -1) or np.any(
            controls >= projection.source_coefficient_count
        ):
            raise ValueError("IGA proxy patch control index is invalid.")
        if np.any(np.all(controls < 0, axis=1)):
            raise ValueError(
                "Every IGA proxy patch needs at least one control coefficient."
            )
        for row in controls:
            active = row[row >= 0]
            if np.unique(active).size != active.size:
                raise ValueError(
                    "IGA proxy patch control indices must be unique per patch."
                )
        if vertex_patch.shape != (topology.vertex_count,) or not np.issubdtype(
            vertex_patch.dtype, np.integer
        ):
            raise TypeError("proxy_vertex_patch_indices must map every proxy vertex.")
        vertex_patch = vertex_patch.astype(np.int32, copy=False)
        if np.any(vertex_patch < 0) or np.any(vertex_patch >= patch_count):
            raise ValueError("IGA proxy vertex references an unknown patch.")
        if projection.trace_coefficient_count != topology.vertex_count:
            raise ValueError(
                "IGA proxy projection rows must match the collision proxy vertices."
            )
        if error.shape == ():
            error = np.full((patch_count,), float(error), dtype=np.float64)
        if (
            error.shape != (patch_count,)
            or np.any(~np.isfinite(error))
            or np.any(error < 0.0)
        ):
            raise ValueError(
                "IGA patch approximation error must be finite and nonnegative per patch."
            )
        certificate = str(geometry_certificate_id)
        if not certificate:
            raise ValueError("geometry_certificate_id must be nonempty.")
        self.atlas = atlas
        self.topology = topology
        self.projection = projection
        self.patch_control_indices = jnp.asarray(controls)
        self.proxy_vertex_patch_indices = jnp.asarray(vertex_patch)
        self.patch_approximation_error = jnp.asarray(error)
        self.convex_hull_certified = bool(convex_hull_certified)
        self.geometry_certificate_id = certificate
        self.plan_id = canonical_fingerprint(
            {
                "kind": "certified-spline-patch-proxy-plan",
                "atlas": atlas.atlas_id,
                "topology": topology.topology_id,
                "projection": projection.projection_id,
                "patch_controls": array_tree_fingerprint(controls),
                "vertex_patch": array_tree_fingerprint(vertex_patch),
                "error": array_tree_fingerprint(error),
                "convex_hull_certified": bool(convex_hull_certified),
                "geometry_certificate": certificate,
            }
        )

    @property
    def control_coefficient_count(self) -> int:
        return self.projection.source_coefficient_count

    def prepare(
        self,
        rest_control_positions: ArrayLike,
        /,
        *,
        precision: ContactPrecisionPolicy | None = None,
    ) -> PreparedIGASplinePatchProxy:
        if not self.convex_hull_certified:
            raise ValueError(
                "IGA contact proxy preparation requires a convex-hull geometry certificate."
            )
        rest = np.asarray(rest_control_positions)
        expected = (self.control_coefficient_count, self.topology.ambient_dimension)
        if rest.shape != expected or np.any(~np.isfinite(rest)):
            raise ValueError("IGA proxy rest control positions are invalid.")
        source = ArraySpace(expected, dtype=rest.dtype)
        target = ArraySpace(
            (self.topology.vertex_count, self.topology.ambient_dimension),
            dtype=rest.dtype,
        )
        matrix = self.projection.matrix

        def map_controls(value: Array) -> Array:
            return ein.contract("vc,cd->vd", matrix.astype(value.dtype), value)

        def pull_proxy(value: Array) -> Array:
            return ein.contract("vc,vd->cd", matrix.astype(value.dtype), value)

        operator = FunctionLinearOperator(
            map_controls,
            source=source,
            target=target,
            transpose_action=pull_proxy,
            closure_convert=False,
            operator_id=canonical_fingerprint(
                {
                    "kind": "iga-proxy-control-map",
                    "plan": self.plan_id,
                }
            ),
        )
        rest_proxy = np.asarray(self.projection.apply(rest))
        vertex_error = np.asarray(self.patch_approximation_error)[
            np.asarray(self.proxy_vertex_patch_indices)
        ]
        proxy = ContactProxyPlan(
            self.topology,
            vertex_error,
            certified=True,
        ).prepare(rest_proxy, operator, precision=precision)
        if not bool(proxy.evidence.successful):
            raise ValueError(
                "Certified IGA contact proxy preparation failed evidence checks."
            )
        return PreparedIGASplinePatchProxy(
            proxy,
            self.atlas.patch_ids,
            self.geometry_certificate_id,
            self.plan_id,
        )

    def swept_bounds(
        self,
        start_control_positions: ArrayLike,
        end_control_positions: ArrayLike,
        /,
        *,
        activation_distance: float = 0.0,
    ) -> IGASweptPatchBounds:
        start = jnp.asarray(start_control_positions)
        end = jnp.asarray(end_control_positions, dtype=start.dtype)
        expected = (self.control_coefficient_count, self.topology.ambient_dimension)
        if start.shape != expected or end.shape != expected:
            raise ValueError("IGA swept-bound control positions changed shape.")
        activation = float(activation_distance)
        if not np.isfinite(activation) or activation < 0.0:
            raise ValueError("activation_distance must be finite and nonnegative.")
        safe = jnp.clip(self.patch_control_indices, 0, self.control_coefficient_count - 1)
        mask = self.patch_control_indices >= 0
        start_patch = start[safe]
        end_patch = end[safe]
        lower_values = jnp.minimum(start_patch, end_patch)
        upper_values = jnp.maximum(start_patch, end_patch)
        lower = jnp.min(jnp.where(mask[..., None], lower_values, jnp.inf), axis=1)
        upper = jnp.max(jnp.where(mask[..., None], upper_values, -jnp.inf), axis=1)
        inflation = self.patch_approximation_error.astype(start.dtype) + activation
        lower = jnp.nextafter(lower - inflation[:, None], -jnp.inf)
        upper = jnp.nextafter(upper + inflation[:, None], jnp.inf)
        finite = jnp.all(jnp.isfinite(start)) & jnp.all(jnp.isfinite(end))
        conservative = jnp.asarray(self.convex_hull_certified)
        successful = finite & conservative & jnp.all(lower <= upper)
        return IGASweptPatchBounds(
            lower,
            upper,
            inflation,
            self.atlas.patch_ids,
            self.geometry_certificate_id,
            finite,
            conservative,
            successful,
            canonical_fingerprint(
                {
                    "kind": "iga-swept-patch-bounds",
                    "plan": self.plan_id,
                    "activation_distance": activation.hex(),
                    "shape": expected,
                }
            ),
        )


class IGACommonRefinementEvidence(StrictModule):
    plus_partition_error: Array
    minus_partition_error: Array
    minimum_quadrature_weight: Array
    covered_measure: Array
    finite: Array
    coverage_certified: Array
    exact_transpose: Array
    successful: Array
    overlay_id: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)


class IGAMortarResidual(StrictModule):
    plus_trace_residual: Array
    minus_trace_residual: Array
    plus_control_residual: Array
    minus_control_residual: Array
    action_reaction_residual: Array
    finite: Array
    successful: Array
    plan_id: str = eqx.field(static=True)


class IGAMortarDualityEvidence(StrictModule):
    primal_pairing: Array
    transpose_pairing: Array
    transpose_residual: Array
    scale: Array
    finite: Array
    successful: Array
    plan_id: str = eqx.field(static=True)


def _dense_trace_routes(matrix: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
    supports = tuple(np.flatnonzero(row != 0.0) for row in matrix)
    width = max((values.size for values in supports), default=0)
    if width == 0:
        raise ValueError("Every IGA mortar quadrature row needs trace support.")
    indices = np.zeros((matrix.shape[0], width), dtype=np.int32)
    weights = np.zeros((matrix.shape[0], width), dtype=np.float64)
    for row, active in enumerate(supports):
        indices[row, : active.size] = active
        weights[row, : active.size] = matrix[row, active]
    return indices, weights


def _bspline_basis_matrix(
    knots: ArrayLike,
    degree: int,
    points: np.ndarray,
    /,
) -> np.ndarray:
    knot = np.asarray(knots, dtype=np.float64)
    p = int(degree)
    if (
        knot.ndim != 1
        or p < 1
        or knot.size < 2 * (p + 1)
        or np.any(~np.isfinite(knot))
        or np.any(np.diff(knot) < 0.0)
    ):
        raise ValueError("IGA mortar knot vector/degree is invalid.")
    lower = knot[p]
    upper = knot[-p - 1]
    if not lower < upper or np.any(points < lower) or np.any(points > upper):
        raise ValueError("IGA mortar quadrature leaves the active knot domain.")
    basis = (
        (points[:, None] >= knot[:-1][None, :]) & (points[:, None] < knot[1:][None, :])
    ).astype("float64")
    endpoint = points == upper
    for order in range(1, p + 1):
        width = knot.size - order - 1
        updated = np.zeros((points.size, width), dtype=np.float64)
        for index in range(width):
            left_denominator = knot[index + order] - knot[index]
            right_denominator = knot[index + order + 1] - knot[index + 1]
            if left_denominator > 0.0:
                updated[:, index] += (
                    (points - knot[index]) / left_denominator * basis[:, index]
                )
            if right_denominator > 0.0:
                updated[:, index] += (
                    (knot[index + order + 1] - points)
                    / right_denominator
                    * basis[:, index + 1]
                )
        basis = updated
    if np.any(endpoint):
        basis[endpoint] = 0.0
        basis[endpoint, -1] = 1.0
    return basis


def _tensor_basis_matrix(
    knots: Sequence[ArrayLike],
    degrees: Sequence[int],
    points: np.ndarray,
    rational_weights: ArrayLike | None,
    /,
) -> np.ndarray:
    axes = tuple(
        _bspline_basis_matrix(knot, degree, points[:, axis])
        for axis, (knot, degree) in enumerate(zip(knots, degrees, strict=True))
    )
    result = axes[0]
    for axis in axes[1:]:
        result = (result[:, :, None] * axis[:, None, :]).reshape((points.shape[0], -1))
    if rational_weights is None:
        return result
    weights = np.asarray(rational_weights, dtype=np.float64).reshape((-1,))
    if (
        weights.shape != (result.shape[1],)
        or np.any(~np.isfinite(weights))
        or np.any(weights <= 0.0)
    ):
        raise ValueError("IGA mortar rational weights must be finite and positive.")
    numerator = result * weights[None, :]
    denominator = numerator.sum(axis=1)
    if np.any(~np.isfinite(denominator)) or np.any(denominator <= 0.0):
        raise ValueError("IGA mortar rational denominator is not positive.")
    return numerator / denominator[:, None]


def _common_quadrature(
    axis_breaks: Sequence[ArrayLike],
    quadrature_order: int,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    breaks = tuple(np.asarray(axis, dtype=np.float64) for axis in axis_breaks)
    order = int(quadrature_order)
    if order <= 0 or not breaks or len(breaks) > 2:
        raise ValueError(
            "IGA mortar supports positive-order curve or surface quadrature."
        )
    for axis in breaks:
        if (
            axis.ndim != 1
            or axis.size < 2
            or np.any(~np.isfinite(axis))
            or np.any(np.diff(axis) <= 0.0)
        ):
            raise ValueError(
                "IGA common-refinement breaks must be finite and increasing."
            )
    roots, weights = np.polynomial.legendre.leggauss(order)
    points: list[tuple[float, ...]] = []
    quadrature_weights: list[float] = []
    cells: list[int] = []
    bounds: list[tuple[tuple[float, float], ...]] = []
    cell_shape = tuple(axis.size - 1 for axis in breaks)
    for cell_multi in product(*(range(size) for size in cell_shape)):
        intervals = tuple(
            (breaks[axis][cell], breaks[axis][cell + 1])
            for axis, cell in enumerate(cell_multi)
        )
        cell_id = int(np.ravel_multi_index(cell_multi, cell_shape))
        bounds.append(intervals)
        for point_multi in product(range(order), repeat=len(breaks)):
            coordinate = []
            measure = 1.0
            for axis, root_index in enumerate(point_multi):
                lower, upper = intervals[axis]
                coordinate.append(
                    0.5 * ((upper - lower) * roots[root_index] + lower + upper)
                )
                measure *= 0.5 * (upper - lower) * weights[root_index]
            points.append(tuple(coordinate))
            quadrature_weights.append(measure)
            cells.append(cell_id)
    return (
        np.asarray(points, dtype=np.float64),
        np.asarray(quadrature_weights, dtype=np.float64),
        np.asarray(cells, dtype=np.int32),
        np.asarray(bounds, dtype=np.float64),
    )


class IGACommonRefinementMortarPlan(StrictModule, NonTrainableState):
    """Exact common-refinement quadrature between arbitrary spline trace projections."""

    overlay: IntegrationOverlay
    plus_projection: IGATraceProjection
    minus_projection: IGATraceProjection
    interface: ContactInterfacePlan
    parameter_points: Array
    cell_indices: Array
    cell_parameter_bounds: Array
    evidence: IGACommonRefinementEvidence
    plus_participant: str = eqx.field(static=True)
    minus_participant: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        overlay: IntegrationOverlay,
        plus_projection: IGATraceProjection,
        minus_projection: IGATraceProjection,
        plus_basis: ArrayLike,
        minus_basis: ArrayLike,
        parameter_points: ArrayLike,
        cell_indices: ArrayLike,
        cell_parameter_bounds: ArrayLike,
        reference_normal: ArrayLike,
        quadrature_weight: ArrayLike,
        /,
        *,
        plus_participant: str,
        minus_participant: str,
        coverage_certified: bool,
    ) -> None:
        if not isinstance(plus_projection, IGATraceProjection) or not isinstance(
            minus_projection, IGATraceProjection
        ):
            raise TypeError("IGA mortar traces require typed trace projections.")
        plus_name = str(plus_participant)
        minus_name = str(minus_participant)
        if (
            not plus_name
            or not minus_name
            or plus_name == minus_name
            or plus_name not in overlay.atlas.patch_ids
            or minus_name not in overlay.atlas.patch_ids
        ):
            raise ValueError(
                "IGA mortar participants must be distinct overlay participants."
            )
        plus = np.asarray(plus_basis, dtype=np.float64)
        minus = np.asarray(minus_basis, dtype=np.float64)
        points = np.asarray(parameter_points, dtype=np.float64)
        cells = np.asarray(cell_indices)
        bounds = np.asarray(cell_parameter_bounds, dtype=np.float64)
        normal = np.asarray(reference_normal, dtype=np.float64)
        measure = np.asarray(quadrature_weight, dtype=np.float64)
        if plus.ndim != 2 or minus.ndim != 2 or plus.shape[0] != minus.shape[0]:
            raise ValueError("IGA mortar basis evaluations must be matching matrices.")
        capacity = plus.shape[0]
        if (
            plus.shape[1] != plus_projection.trace_coefficient_count
            or minus.shape[1] != minus_projection.trace_coefficient_count
        ):
            raise ValueError("IGA mortar basis width does not match trace projection.")
        if (
            points.ndim != 2
            or points.shape[0] != capacity
            or points.shape[1] not in (1, 2)
        ):
            raise ValueError("IGA mortar parameter points require curve/surface layout.")
        if cells.shape != (capacity,) or not np.issubdtype(cells.dtype, np.integer):
            raise TypeError("IGA mortar cell indices must be one integer vector.")
        if bounds.ndim != 3 or bounds.shape[1:] != (points.shape[1], 2):
            raise ValueError("IGA mortar cell parameter bounds are invalid.")
        if np.any(cells < 0) or np.any(cells >= bounds.shape[0]):
            raise ValueError("IGA mortar quadrature references an unknown overlay cell.")
        if normal.ndim == 1:
            normal = np.broadcast_to(normal, (capacity, normal.size)).copy()
        if normal.shape[0] != capacity or normal.shape[1] not in (2, 3):
            raise ValueError("IGA mortar normals require capacity by ambient dimension.")
        if measure.shape != (capacity,):
            raise ValueError("IGA mortar quadrature weight has invalid shape.")
        if (
            np.any(~np.isfinite(plus))
            or np.any(~np.isfinite(minus))
            or np.any(~np.isfinite(points))
            or np.any(~np.isfinite(bounds))
            or np.any(~np.isfinite(normal))
            or np.any(~np.isfinite(measure))
            or np.any(measure <= 0.0)
        ):
            raise ValueError("IGA mortar quadrature data must be finite and positive.")
        plus_error = np.max(np.abs(plus.sum(axis=1) - 1.0), initial=0.0)
        minus_error = np.max(np.abs(minus.sum(axis=1) - 1.0), initial=0.0)
        tolerance = (
            256.0 * np.finfo(np.float64).eps * max(1, plus.shape[1], minus.shape[1])
        )
        if plus_error > tolerance or minus_error > tolerance:
            raise ValueError("IGA mortar basis must reproduce constants.")
        plus_indices, plus_weights = _dense_trace_routes(plus)
        minus_indices, minus_weights = _dense_trace_routes(minus)
        route_keys = np.arange(capacity, dtype=np.int64)
        interface = ContactInterfacePlan(
            plus_indices,
            plus_weights,
            minus_indices,
            minus_weights,
            normal,
            measure,
            plus_node_count=plus.shape[1],
            minus_node_count=minus.shape[1],
            route_keys=route_keys,
        )
        plan_id = canonical_fingerprint(
            {
                "kind": "iga-common-refinement-mortar-plan",
                "overlay": overlay.overlay_id,
                "plus_projection": plus_projection.projection_id,
                "minus_projection": minus_projection.projection_id,
                "plus_participant": plus_name,
                "minus_participant": minus_name,
                "plus_basis": array_tree_fingerprint(plus),
                "minus_basis": array_tree_fingerprint(minus),
                "points": array_tree_fingerprint(points),
                "cells": array_tree_fingerprint(cells),
                "bounds": array_tree_fingerprint(bounds),
                "normal": array_tree_fingerprint(normal),
                "measure": array_tree_fingerprint(measure),
                "coverage_certified": bool(coverage_certified),
            }
        )
        finite = np.isfinite(plus_error) and np.isfinite(minus_error)
        successful = finite and bool(coverage_certified)
        evidence = IGACommonRefinementEvidence(
            jnp.asarray(plus_error),
            jnp.asarray(minus_error),
            jnp.asarray(np.min(measure)),
            jnp.asarray(np.sum(measure)),
            jnp.asarray(finite),
            jnp.asarray(bool(coverage_certified)),
            jnp.asarray(True),
            jnp.asarray(successful),
            overlay.overlay_id,
            plan_id,
        )
        self.overlay = overlay
        self.plus_projection = plus_projection
        self.minus_projection = minus_projection
        self.interface = interface
        self.parameter_points = jnp.asarray(points)
        self.cell_indices = jnp.asarray(cells, dtype=jnp.int32)
        self.cell_parameter_bounds = jnp.asarray(bounds)
        self.evidence = evidence
        self.plus_participant = plus_name
        self.minus_participant = minus_name
        self.plan_id = plan_id

    @classmethod
    @checked
    def from_bspline_traces(
        cls,
        overlay: IntegrationOverlay,
        plus_projection: IGATraceProjection,
        minus_projection: IGATraceProjection,
        plus_knots: Sequence[ArrayLike],
        minus_knots: Sequence[ArrayLike],
        plus_degrees: Sequence[int],
        minus_degrees: Sequence[int],
        reference_normal: ArrayLike | Callable[[np.ndarray], ArrayLike],
        surface_jacobian: ArrayLike | Callable[[np.ndarray], ArrayLike],
        /,
        *,
        plus_participant: str,
        minus_participant: str,
        quadrature_order: int,
        plus_rational_weights: ArrayLike | None = None,
        minus_rational_weights: ArrayLike | None = None,
        coverage_certified: bool,
    ) -> IGACommonRefinementMortarPlan:
        plus_knot_values = tuple(plus_knots)
        minus_knot_values = tuple(minus_knots)
        plus_degree_values = tuple(plus_degrees)
        minus_degree_values = tuple(minus_degrees)
        dimension = len(plus_knot_values)
        if (
            dimension not in (1, 2)
            or len(plus_knot_values) != dimension
            or len(minus_knot_values) != dimension
            or len(plus_degree_values) != dimension
            or len(minus_degree_values) != dimension
        ):
            raise ValueError("IGA mortar trace dimensions must match the overlay.")
        common_breaks = []
        for plus_knot, minus_knot, plus_degree, minus_degree in zip(
            plus_knot_values,
            minus_knot_values,
            plus_degree_values,
            minus_degree_values,
            strict=True,
        ):
            plus_axis = np.asarray(plus_knot, dtype=np.float64)
            minus_axis = np.asarray(minus_knot, dtype=np.float64)
            if (
                plus_degree < 0
                or minus_degree < 0
                or plus_axis.ndim != 1
                or minus_axis.ndim != 1
                or plus_axis.size <= 2 * plus_degree
                or minus_axis.size <= 2 * minus_degree
            ):
                raise ValueError("IGA mortar knot vectors and degrees are inconsistent.")
            lower = max(plus_axis[plus_degree], minus_axis[minus_degree])
            upper = min(
                plus_axis[-plus_degree - 1],
                minus_axis[-minus_degree - 1],
            )
            if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
                raise ValueError("IGA mortar trace parameter domains do not overlap.")
            merged = np.unique(np.concatenate((plus_axis, minus_axis)))
            interior = merged[(merged > lower) & (merged < upper)]
            common_breaks.append(
                np.concatenate(
                    (
                        np.asarray((lower,)),
                        interior,
                        np.asarray((upper,)),
                    )
                )
            )
        points, reference_weight, cells, bounds = _common_quadrature(
            tuple(common_breaks),
            quadrature_order,
        )
        plus_basis = _tensor_basis_matrix(
            plus_knot_values,
            plus_degree_values,
            points,
            plus_rational_weights,
        )
        minus_basis = _tensor_basis_matrix(
            minus_knot_values,
            minus_degree_values,
            points,
            minus_rational_weights,
        )
        normal = (
            np.asarray(
                cast(Callable[[np.ndarray], ArrayLike], reference_normal)(points),
                dtype=np.float64,
            )
            if callable(reference_normal)
            else np.asarray(reference_normal, dtype=np.float64)
        )
        jacobian = (
            np.asarray(
                cast(Callable[[np.ndarray], ArrayLike], surface_jacobian)(points),
                dtype=np.float64,
            )
            if callable(surface_jacobian)
            else np.asarray(surface_jacobian, dtype=np.float64)
        )
        if jacobian.shape == ():
            jacobian = np.full((points.shape[0],), float(jacobian), dtype=np.float64)
        if (
            jacobian.shape != (points.shape[0],)
            or np.any(~np.isfinite(jacobian))
            or np.any(jacobian <= 0.0)
        ):
            raise ValueError("IGA mortar surface Jacobian must be finite and positive.")
        return cls(
            overlay,
            plus_projection,
            minus_projection,
            plus_basis,
            minus_basis,
            points,
            cells,
            bounds,
            normal,
            reference_weight * jacobian,
            plus_participant=plus_participant,
            minus_participant=minus_participant,
            coverage_certified=coverage_certified,
        )

    @property
    def capacity(self) -> int:
        return self.interface.capacity

    @property
    def ambient_dimension(self) -> int:
        return self.interface.ambient_dimension

    def evaluate(
        self,
        plus_control_positions: ArrayLike,
        minus_control_positions: ArrayLike,
        /,
    ) -> ContactInterfaceKinematics:
        if not bool(self.evidence.successful):
            raise ValueError(
                "IGA mortar evaluation requires certified common refinement."
            )
        plus_trace = self.plus_projection.apply(plus_control_positions)
        minus_trace = self.minus_projection.apply(minus_control_positions)
        return evaluate_contact_interface(self.interface, plus_trace, minus_trace)

    def assemble(self, traction: ArrayLike, /) -> IGAMortarResidual:
        if not bool(self.evidence.successful):
            raise ValueError("IGA mortar assembly requires certified common refinement.")
        residual = assemble_contact_interface_traction(self.interface, traction)
        plus_control = self.plus_projection.transpose(residual.plus_residual)
        minus_control = self.minus_projection.transpose(residual.minus_residual)
        finite = (
            residual.finite
            & jnp.all(jnp.isfinite(plus_control))
            & jnp.all(jnp.isfinite(minus_control))
        )
        return IGAMortarResidual(
            residual.plus_residual,
            residual.minus_residual,
            plus_control,
            minus_control,
            residual.action_reaction_residual,
            finite,
            finite & residual.successful,
            self.plan_id,
        )

    def duality_evidence(
        self,
        plus_control_variation: ArrayLike,
        minus_control_variation: ArrayLike,
        traction: ArrayLike,
        /,
    ) -> IGAMortarDualityEvidence:
        plus = jnp.asarray(plus_control_variation)
        minus = jnp.asarray(minus_control_variation, dtype=plus.dtype)
        traction_ = jnp.asarray(traction, dtype=plus.dtype)
        if traction_.shape != (self.capacity, self.ambient_dimension):
            raise ValueError("IGA mortar traction has invalid shape.")
        plus_trace = self.plus_projection.apply(plus)
        minus_trace = self.minus_projection.apply(minus)
        kinematic = evaluate_contact_interface(self.interface, plus_trace, minus_trace)
        primal = jnp.sum(
            kinematic.relative_displacement
            * traction_
            * self.interface.quadrature_weight[:, None].astype(traction_.dtype)
        )
        residual = self.assemble(traction_)
        transpose = jnp.sum(plus * residual.plus_control_residual) + jnp.sum(
            minus * residual.minus_control_residual
        )
        defect = primal - transpose
        scale = jnp.maximum(1.0, jnp.maximum(jnp.abs(primal), jnp.abs(transpose)))
        tolerance = jnp.finfo(plus.dtype).eps * max(
            64,
            8
            * self.capacity
            * self.ambient_dimension
            * (
                self.plus_projection.source_coefficient_count
                + self.minus_projection.source_coefficient_count
            ),
        )
        finite = jnp.all(jnp.isfinite(jnp.stack((primal, transpose, defect, scale))))
        successful = finite & (jnp.abs(defect) <= tolerance * scale)
        return IGAMortarDualityEvidence(
            primal,
            transpose,
            defect,
            scale,
            finite,
            successful,
            self.plan_id,
        )


_SYMMETRIC_SUBSPACE_PROPERTIES = OperatorProperties(
    self_adjoint=True,
    evidence={"self_adjoint": "construction"},
)


def _validate_clamped_knots(
    knots: ArrayLike, degree: int, name: str, /
) -> tuple[np.ndarray, int, np.ndarray]:
    knot = np.asarray(knots, dtype=np.float64)
    p = int(degree)
    if p < 1:
        raise ValueError(f"{name} degree must be at least 1.")
    if (
        knot.ndim != 1
        or knot.size < 2 * (p + 1)
        or np.any(~np.isfinite(knot))
        or np.any(np.diff(knot) < 0.0)
    ):
        raise ValueError(f"{name} knot vector must be finite, nondecreasing, and valid.")
    control_count = knot.size - p - 1
    lower = float(knot[p])
    upper = float(knot[control_count])
    if not lower < upper:
        raise ValueError(f"{name} active knot domain must have positive length.")
    if not (np.all(knot[: p + 1] == lower) and np.all(knot[control_count:] == upper)):
        raise ValueError(f"{name} knot vector must be clamped at both endpoints.")
    if not (knot[p] < knot[p + 1] and knot[control_count - 1] < knot[control_count]):
        raise ValueError(
            f"{name} endpoint knots must have exact multiplicity degree + 1."
        )
    interior = knot[(knot > lower) & (knot < upper)]
    if interior.size > 0 and np.any(np.unique(interior, return_counts=True)[1] > p):
        raise ValueError(f"{name} interior knot multiplicity cannot exceed degree.")
    spans = np.flatnonzero(np.diff(knot) > 0.0)
    spans = spans[(spans >= p) & (spans < control_count)]
    if spans.size == 0:
        raise ValueError(f"{name} knot vector must contain at least one active span.")
    return knot, control_count, spans.astype(np.int32)


def _boehm_bezier_extraction(knots: np.ndarray, degree: int, /) -> np.ndarray:
    """Exact linear Boehm knot-insertion operator mapping B-spline to Bezier spans."""
    current = knots.copy()
    control_count = current.size - degree - 1
    lower = float(current[degree])
    upper = float(current[control_count])
    operator = np.eye(control_count, dtype=np.float64)
    interior_values = np.unique(current[(current > lower) & (current < upper)])
    for value in interior_values:
        multiplicity = int(np.sum(current == value))
        for _ in range(degree - multiplicity):
            span = int(np.searchsorted(current, value, side="right") - 1)
            width = current.size - degree - 1
            step = np.zeros((width + 1, width), dtype=np.float64)
            for idx in range(width + 1):
                if idx <= span - degree:
                    step[idx, idx] = 1.0
                elif idx <= span:
                    denom = current[idx + degree] - current[idx]
                    alpha = (value - current[idx]) / denom
                    step[idx, idx] = alpha
                    step[idx, idx - 1] = 1.0 - alpha
                else:
                    step[idx, idx - 1] = 1.0
            operator = step @ operator
            current = np.insert(current, span + 1, value)
    span_count = interior_values.size + 1
    return np.stack(
        [
            operator[span * degree : span * degree + degree + 1, :]
            for span in range(span_count)
        ],
        axis=0,
    )


def _de_casteljau_midpoint_matrices(degree: int, /) -> tuple[np.ndarray, np.ndarray]:
    """Exact degree-p Bezier midpoint subdivision matrices (left and right halves)."""
    size = degree + 1
    left = np.zeros((size, size), dtype=np.float64)
    right = np.zeros((size, size), dtype=np.float64)
    for row in range(size):
        left_scale = 0.5**row
        for col in range(row + 1):
            left[row, col] = comb(row, col) * left_scale
        right_power = degree - row
        right_scale = 0.5**right_power
        for col in range(row, size):
            right[row, col] = comb(right_power, degree - col) * right_scale
    return left, right


@final
class NURBSSurfaceGeometry(StrictModule, NonTrainableState):
    """Direct rational NURBS surface topology, weights, and exact Bezier operators."""

    knots_u: Array
    knots_v: Array
    weights: Array
    bezier_extract_u: Array
    bezier_extract_v: Array
    subdivide_u_left: Array
    subdivide_u_right: Array
    subdivide_v_left: Array
    subdivide_v_right: Array
    degree_u: int = eqx.field(static=True)
    degree_v: int = eqx.field(static=True)
    control_shape: tuple[int, int] = eqx.field(static=True)
    u_bounds: tuple[float, float] = eqx.field(static=True)
    v_bounds: tuple[float, float] = eqx.field(static=True)
    normal_orientation: float = eqx.field(static=True)
    surface_id: str = eqx.field(static=True)

    def __init__(
        self,
        knots_u: ArrayLike,
        knots_v: ArrayLike,
        /,
        *,
        degree_u: int,
        degree_v: int,
        weights: ArrayLike | None = None,
        normal_orientation: float = 1.0,
        surface_id: str | None = None,
    ) -> None:
        ku, nu, _ = _validate_clamped_knots(knots_u, degree_u, "knots_u")
        kv, nv, _ = _validate_clamped_knots(knots_v, degree_v, "knots_v")
        pu, pv = int(degree_u), int(degree_v)
        orientation = float(normal_orientation)
        if orientation not in (-1.0, 1.0):
            raise ValueError("normal_orientation must be +1.0 or -1.0.")
        w_host = (
            np.ones((nu, nv), dtype=np.float64)
            if weights is None
            else np.asarray(weights, dtype=np.float64)
        )
        if (
            w_host.shape != (nu, nv)
            or np.any(~np.isfinite(w_host))
            or np.any(w_host <= 0.0)
        ):
            raise ValueError(
                f"NURBS weights must be strictly positive and finite with shape {(nu, nv)}."
            )
        ext_u = _boehm_bezier_extraction(ku, pu)
        ext_v = _boehm_bezier_extraction(kv, pv)
        sub_ul, sub_ur = _de_casteljau_midpoint_matrices(pu)
        sub_vl, sub_vr = _de_casteljau_midpoint_matrices(pv)
        u_bounds = (float(ku[pu]), float(ku[nu]))
        v_bounds = (float(kv[pv]), float(kv[nv]))
        identifier = (
            canonical_fingerprint(
                {
                    "kind": "nurbs-surface-geometry",
                    "degree_u": pu,
                    "degree_v": pv,
                    "knots_u": array_tree_fingerprint(ku),
                    "knots_v": array_tree_fingerprint(kv),
                    "weights": array_tree_fingerprint(w_host),
                    "normal_orientation": orientation,
                }
            )
            if surface_id is None
            else str(surface_id)
        )
        if not identifier:
            raise ValueError("surface_id must be nonempty.")
        self.knots_u = jnp.asarray(ku, dtype=jnp.float64)
        self.knots_v = jnp.asarray(kv, dtype=jnp.float64)
        self.weights = jnp.asarray(w_host, dtype=jnp.float64)
        self.bezier_extract_u = jnp.asarray(ext_u, dtype=jnp.float64)
        self.bezier_extract_v = jnp.asarray(ext_v, dtype=jnp.float64)
        self.subdivide_u_left = jnp.asarray(sub_ul, dtype=jnp.float64)
        self.subdivide_u_right = jnp.asarray(sub_ur, dtype=jnp.float64)
        self.subdivide_v_left = jnp.asarray(sub_vl, dtype=jnp.float64)
        self.subdivide_v_right = jnp.asarray(sub_vr, dtype=jnp.float64)
        self.degree_u = pu
        self.degree_v = pv
        self.control_shape = (nu, nv)
        self.u_bounds = u_bounds
        self.v_bounds = v_bounds
        self.normal_orientation = orientation
        self.surface_id = identifier

    @property
    def control_count(self) -> int:
        return self.control_shape[0] * self.control_shape[1]

    @property
    def local_control_count(self) -> int:
        return (self.degree_u + 1) * (self.degree_v + 1)

    @property
    def span_count(self) -> tuple[int, int]:
        return (self.bezier_extract_u.shape[0], self.bezier_extract_v.shape[0])


@final
class NURBSSurfaceEvaluation(StrictModule):
    """Exact point, first/second parametric derivatives, normal, and local basis."""

    point: Array
    du: Array
    dv: Array
    duu: Array
    duv: Array
    dvv: Array
    normal: Array
    area_element: Array
    basis: Array
    basis_du: Array
    basis_dv: Array
    span_u: Array
    span_v: Array
    valid: Array


def _bspline_basis_step(
    knots: Array, span: Array, order: int, parameter: Array, previous: Array, /
) -> Array:
    values: list[Array] = []
    for local in range(order + 1):
        term = jnp.zeros_like(parameter)
        if local > 0:
            left_num = parameter - knots[span - order + local]
            left_den = knots[span + local] - knots[span - order + local]
            term = term + (left_num / left_den) * previous[local - 1]
        if local < order:
            right_num = knots[span + local + 1] - parameter
            right_den = knots[span + local + 1] - knots[span - order + local + 1]
            term = term + (right_num / right_den) * previous[local]
        values.append(term)
    return jnp.stack(tuple(values), axis=0)


def _bspline_derivative_step(
    knots: Array, span: Array, order: int, previous: Array, /
) -> Array:
    values: list[Array] = []
    factor = jnp.asarray(order, dtype=previous.dtype)
    for local in range(order + 1):
        term = jnp.zeros((), dtype=previous.dtype)
        if local > 0:
            left_den = knots[span + local] - knots[span - order + local]
            term = term + factor * previous[local - 1] / left_den
        if local < order:
            right_den = knots[span + local + 1] - knots[span - order + local + 1]
            term = term - factor * previous[local] / right_den
        values.append(term)
    return jnp.stack(tuple(values), axis=0)


def _bspline_local_derivatives(
    knots: Array, degree: int, control_count: int, parameter: Array, /
) -> tuple[Array, Array, Array, Array]:
    """Exact local B-spline values and 1st/2nd derivatives on the active knot span."""
    raw_span = jnp.searchsorted(knots, parameter, side="right") - 1
    span = jax.lax.stop_gradient(
        jnp.clip(raw_span, degree, control_count - 1).astype(jnp.int32)
    )
    knots_typed = knots.astype(parameter.dtype)
    table: list[Array] = [jnp.ones((1,), dtype=parameter.dtype)]
    for order in range(1, degree + 1):
        table.append(_bspline_basis_step(knots_typed, span, order, parameter, table[-1]))
    basis = table[degree]
    first = _bspline_derivative_step(knots_typed, span, degree, table[degree - 1])
    if degree >= 2:
        prev_first = _bspline_derivative_step(
            knots_typed, span, degree - 1, table[degree - 2]
        )
        second = _bspline_derivative_step(knots_typed, span, degree, prev_first)
    else:
        second = jnp.zeros_like(basis)
    return span, basis, first, second


def _reshape_control_points(
    surface: NURBSSurfaceGeometry, control_points: ArrayLike, /
) -> Array:
    controls = jnp.asarray(control_points)
    nu, nv = surface.control_shape
    if controls.shape == (nu, nv, 3):
        return controls
    if controls.shape == (nu * nv, 3):
        return controls.reshape((nu, nv, 3))
    raise ValueError(
        f"NURBS control_points must have shape {(nu, nv, 3)} or {(nu * nv, 3)}."
    )


@checked
def evaluate_nurbs_surface(
    surface: NURBSSurfaceGeometry,
    control_points: ArrayLike,
    u: ArrayLike,
    v: ArrayLike,
    /,
    *,
    tolerance: float = 1.0e-12,
) -> NURBSSurfaceEvaluation:
    """Direct exact rational NURBS surface evaluation without triangulation."""
    controls = _reshape_control_points(surface, control_points)
    dtype = controls.dtype
    u_val = jnp.asarray(u, dtype=dtype)
    v_val = jnp.asarray(v, dtype=dtype)
    if u_val.shape != () or v_val.shape != ():
        raise ValueError("NURBS parameters u and v must be scalar.")
    span_u, nu_b, dnu_b, d2nu_b = _bspline_local_derivatives(
        surface.knots_u, surface.degree_u, surface.control_shape[0], u_val
    )
    span_v, nv_b, dnv_b, d2nv_b = _bspline_local_derivatives(
        surface.knots_v, surface.degree_v, surface.control_shape[1], v_val
    )
    i0 = span_u - surface.degree_u
    j0 = span_v - surface.degree_v
    su = surface.degree_u + 1
    sv = surface.degree_v + 1
    zero_i32 = jnp.asarray(0, dtype=jnp.int32)
    local_controls = jax.lax.dynamic_slice(controls, (i0, j0, zero_i32), (su, sv, 3))
    local_weights = jax.lax.dynamic_slice(
        surface.weights.astype(dtype), (i0, j0), (su, sv)
    )
    b00 = nu_b[:, None] * nv_b[None, :]
    b10 = dnu_b[:, None] * nv_b[None, :]
    b01 = nu_b[:, None] * dnv_b[None, :]
    b20 = d2nu_b[:, None] * nv_b[None, :]
    b11 = dnu_b[:, None] * dnv_b[None, :]
    b02 = nu_b[:, None] * d2nv_b[None, :]

    w00 = b00 * local_weights
    w10 = b10 * local_weights
    w01 = b01 * local_weights
    w20 = b20 * local_weights
    w11 = b11 * local_weights
    w02 = b02 * local_weights

    denom = jnp.sum(w00)
    denom_u = jnp.sum(w10)
    denom_v = jnp.sum(w01)
    denom_uu = jnp.sum(w20)
    denom_uv = jnp.sum(w11)
    denom_vv = jnp.sum(w02)
    safe_denom = jnp.where(denom > 0.0, denom, jnp.ones_like(denom))

    r00 = w00 / safe_denom
    r10 = (w10 - denom_u * r00) / safe_denom
    r01 = (w01 - denom_v * r00) / safe_denom

    point = ein.contract("ab,abd->d", r00, local_controls)
    du = ein.contract("ab,abd->d", r10, local_controls)
    dv = ein.contract("ab,abd->d", r01, local_controls)

    a_uu = ein.contract("ab,abd->d", w20, local_controls)
    a_uv = ein.contract("ab,abd->d", w11, local_controls)
    a_vv = ein.contract("ab,abd->d", w02, local_controls)

    duu = (a_uu - 2.0 * denom_u * du - denom_uu * point) / safe_denom
    duv = (a_uv - denom_u * dv - denom_v * du - denom_uv * point) / safe_denom
    dvv = (a_vv - 2.0 * denom_v * dv - denom_vv * point) / safe_denom

    cross = jnp.asarray(surface.normal_orientation, dtype=dtype) * jnp.cross(du, dv)
    area_sq = jnp.sum(cross * cross)
    zero_area = jnp.zeros_like(area_sq)
    pos_area = area_sq > zero_area
    area = jnp.where(
        pos_area,
        jnp.sqrt(jnp.where(pos_area, area_sq, jnp.ones_like(area_sq))),
        zero_area,
    )
    tol = jnp.asarray(tolerance, dtype=dtype)
    nondegenerate = (denom > 0.0) & (area > tol)
    normal = cross / jnp.where(nondegenerate, area, jnp.ones_like(area))
    finite = (
        jnp.all(jnp.isfinite(point))
        & jnp.all(jnp.isfinite(du))
        & jnp.all(jnp.isfinite(dv))
        & jnp.all(jnp.isfinite(duu))
        & jnp.all(jnp.isfinite(duv))
        & jnp.all(jnp.isfinite(dvv))
        & jnp.all(jnp.isfinite(normal))
    )
    return NURBSSurfaceEvaluation(
        point=point,
        du=du,
        dv=dv,
        duu=duu,
        duv=duv,
        dvv=dvv,
        normal=jnp.where(nondegenerate, normal, jnp.zeros_like(normal)),
        area_element=area,
        basis=r00,
        basis_du=r10,
        basis_dv=r01,
        span_u=span_u,
        span_v=span_v,
        valid=finite & nondegenerate,
    )


def _evaluate_nurbs_rational_basis_derivatives(
    surface: NURBSSurfaceGeometry,
    u: ArrayLike,
    v: ArrayLike,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    """Analytically compute local rational NURBS basis & 1st/2nd derivatives."""
    dtype = surface.weights.dtype
    u_val = jnp.asarray(u, dtype=dtype).reshape(())
    v_val = jnp.asarray(v, dtype=dtype).reshape(())
    span_u, nu_b, dnu_b, d2nu_b = _bspline_local_derivatives(
        surface.knots_u, surface.degree_u, surface.control_shape[0], u_val
    )
    span_v, nv_b, dnv_b, d2nv_b = _bspline_local_derivatives(
        surface.knots_v, surface.degree_v, surface.control_shape[1], v_val
    )
    i0 = span_u - surface.degree_u
    j0 = span_v - surface.degree_v
    su = surface.degree_u + 1
    sv = surface.degree_v + 1
    local_weights = jax.lax.dynamic_slice(
        surface.weights.astype(dtype), (i0, j0), (su, sv)
    )
    w00 = (nu_b[:, None] * nv_b[None, :]) * local_weights
    w10 = (dnu_b[:, None] * nv_b[None, :]) * local_weights
    w01 = (nu_b[:, None] * dnv_b[None, :]) * local_weights
    w20 = (d2nu_b[:, None] * nv_b[None, :]) * local_weights
    w11 = (dnu_b[:, None] * dnv_b[None, :]) * local_weights
    w02 = (nu_b[:, None] * d2nv_b[None, :]) * local_weights

    denom = jnp.sum(w00)
    denom_u = jnp.sum(w10)
    denom_v = jnp.sum(w01)
    denom_uu = jnp.sum(w20)
    denom_uv = jnp.sum(w11)
    denom_vv = jnp.sum(w02)
    safe_denom = jnp.where(denom > 0.0, denom, jnp.ones_like(denom))

    r00 = w00 / safe_denom
    r10 = (w10 - denom_u * r00) / safe_denom
    r01 = (w01 - denom_v * r00) / safe_denom
    r20 = (w20 - 2.0 * denom_u * r10 - denom_uu * r00) / safe_denom
    r11 = (w11 - denom_u * r01 - denom_v * r10 - denom_uv * r00) / safe_denom
    r02 = (w02 - 2.0 * denom_v * r01 - denom_vv * r00) / safe_denom
    return span_u, span_v, r00, r10, r01, r20, r11, r02


@final
class PointNURBSProjection(StrictModule):
    """Exact closest-point projection onto a rational NURBS surface."""

    uv: Array
    surface_point: Array
    normal: Array
    displacement: Array
    distance_squared: Array
    distance: Array
    gradient: Array
    boundary_clamped: Array
    iterations: Array
    converged: Array
    evaluation: NURBSSurfaceEvaluation


def _nurbs_initial_seed(
    surface: NURBSSurfaceGeometry,
    controls: Array,
    query: Array,
    samples: tuple[int, int],
    /,
) -> Array:
    nu_s, nv_s = samples
    dtype = controls.dtype
    u_grid = jnp.linspace(surface.u_bounds[0], surface.u_bounds[1], nu_s, dtype=dtype)
    v_grid = jnp.linspace(surface.v_bounds[0], surface.v_bounds[1], nv_s, dtype=dtype)
    uu, vv = jnp.meshgrid(u_grid, v_grid, indexing="ij")
    candidates = jnp.stack((uu.reshape((-1,)), vv.reshape((-1,))), axis=-1)

    def dist_sq(uv: Array) -> Array:
        point = evaluate_nurbs_surface(surface, controls, uv[0], uv[1]).point
        diff = query - point
        return jnp.sum(diff * diff)

    distances = jax.vmap(dist_sq)(candidates)
    best = jnp.argmin(distances)
    return candidates[best]


def _nurbs_projected_newton_step(
    surface: NURBSSurfaceGeometry,
    controls: Array,
    query: Array,
    lower: Array,
    upper: Array,
    solve_plan: SmallLinearSolvePlan,
    xi: Array,
    /,
) -> tuple[Array, Array, Array]:
    dtype = controls.dtype
    eye2 = jnp.eye(2, dtype=dtype)
    ev = evaluate_nurbs_surface(surface, controls, xi[0], xi[1])
    diff = query - ev.point
    phi = 0.5 * jnp.sum(diff * diff)
    grad = jnp.stack((-jnp.dot(diff, ev.du), -jnp.dot(diff, ev.dv)))
    bound_tol = jnp.asarray(1.0e-14, dtype=dtype)
    active = ((xi <= lower + bound_tol) & (grad > 0.0)) | (
        (xi >= upper - bound_tol) & (grad < 0.0)
    )
    free = ~active
    g_free = jnp.where(free, grad, jnp.zeros_like(grad))

    guu = jnp.dot(ev.du, ev.du)
    guv = jnp.dot(ev.du, ev.dv)
    gvv = jnp.dot(ev.dv, ev.dv)
    h_gn = jnp.stack((jnp.stack((guu, guv)), jnp.stack((guv, gvv))))
    h_ex = jnp.stack(
        (
            jnp.stack((guu - jnp.dot(diff, ev.duu), guv - jnp.dot(diff, ev.duv))),
            jnp.stack((guv - jnp.dot(diff, ev.duv), gvv - jnp.dot(diff, ev.dvv))),
        )
    )
    mask2 = free[:, None] & free[None, :]
    h_ex_eff = jnp.where(mask2, h_ex, eye2)
    h_gn_eff = jnp.where(mask2, h_gn, eye2)

    det_ex = h_ex_eff[0, 0] * h_ex_eff[1, 1] - h_ex_eff[0, 1] * h_ex_eff[1, 0]
    exact_pd = (
        (h_ex_eff[0, 0] > 1.0e-14)
        & (h_ex_eff[1, 1] > 1.0e-14)
        & (det_ex > 1.0e-14 * h_ex_eff[0, 0] * h_ex_eff[1, 1])
    )
    ex_res = solve_small_linear(solve_plan, h_ex_eff, g_free)
    damp = 1.0e-8 * jnp.maximum(
        h_gn_eff[0, 0] + h_gn_eff[1, 1], jnp.ones((), dtype=dtype)
    )
    gn_res = solve_small_linear(solve_plan, h_gn_eff + damp * eye2, g_free)
    use_exact = (
        exact_pd
        & ex_res.successful
        & jnp.all(jnp.isfinite(ex_res.value))
        & (jnp.dot(g_free, ex_res.value) > 0.0)
    )
    use_gn = (
        gn_res.successful
        & jnp.all(jnp.isfinite(gn_res.value))
        & (jnp.dot(g_free, gn_res.value) > 0.0)
    )
    raw_delta = jnp.where(
        use_exact, ex_res.value, jnp.where(use_gn, gn_res.value, g_free)
    )
    delta = jnp.where(free, raw_delta, jnp.zeros_like(raw_delta))

    g_norm0 = jnp.linalg.norm(g_free)
    phi_roundoff = 32.0 * jnp.finfo(dtype).eps * jnp.maximum(jnp.ones_like(phi), phi)

    def search_body(
        _: int, carry: tuple[Array, Array, Array]
    ) -> tuple[Array, Array, Array]:
        alpha, accepted_xi, accepted = carry

        def try_alpha(_: None) -> tuple[Array, Array, Array]:
            cand = jnp.clip(xi - alpha * delta, lower, upper)
            cand_ev = evaluate_nurbs_surface(surface, controls, cand[0], cand[1])
            cand_diff = query - cand_ev.point
            cand_phi = 0.5 * jnp.sum(cand_diff * cand_diff)
            cand_g = jnp.stack(
                (-jnp.dot(cand_diff, cand_ev.du), -jnp.dot(cand_diff, cand_ev.dv))
            )
            cand_active = ((cand <= lower + bound_tol) & (cand_g > 0.0)) | (
                (cand >= upper - bound_tol) & (cand_g < 0.0)
            )
            cand_gnorm = jnp.linalg.norm(
                jnp.where(cand_active, jnp.zeros_like(cand_g), cand_g)
            )
            descent = jnp.dot(grad, xi - cand)
            armijo_ok = cand_phi <= phi - 1.0e-4 * jnp.maximum(
                descent, jnp.zeros_like(descent)
            )
            polish_ok = (cand_phi <= phi + phi_roundoff) & (cand_gnorm < g_norm0)
            ok = jnp.isfinite(cand_phi) & (armijo_ok | polish_ok)
            return (
                jnp.where(ok, alpha, 0.5 * alpha),
                jnp.where(ok, cand, accepted_xi),
                ok,
            )

        return jax.lax.cond(~accepted, try_alpha, lambda _: carry, operand=None)

    _, next_xi, accepted = jax.lax.fori_loop(
        0,
        16,
        search_body,
        (jnp.ones((), dtype=dtype), xi, jnp.asarray(False, dtype=jnp.bool_)),
    )
    return next_xi, g_norm0, accepted


def _resolve_projection_seed(
    surface: NURBSSurfaceGeometry,
    controls: Array,
    query: Array,
    lower: Array,
    upper: Array,
    initial_uv: ArrayLike | None,
    initial_samples: tuple[int, int],
    /,
) -> Array:
    if initial_uv is None:
        nu_s, nv_s = int(initial_samples[0]), int(initial_samples[1])
        if nu_s < 2 or nv_s < 2:
            raise ValueError("initial_samples must be at least (2, 2).")
        return _nurbs_initial_seed(surface, controls, query, (nu_s, nv_s))
    seed = jnp.clip(jnp.asarray(initial_uv, dtype=controls.dtype), lower, upper)
    if seed.shape != (2,):
        raise ValueError("initial_uv must have shape (2,).")
    return seed


def _nurbs_tangent_solve_2x2(
    solve_plan: SmallLinearSolvePlan,
    linearize: Callable[[Array], Array],
    right_hand_side: Array,
    /,
) -> Array:
    eye2 = jnp.eye(2, dtype=right_hand_side.dtype)
    jac = jax.vmap(linearize)(eye2).T

    def solve_fwd(_: Callable[[Array], Array], right: Array) -> Array:
        res = solve_small_linear(solve_plan, jac, right)
        return jnp.where(res.successful, res.value, jnp.full_like(right, jnp.nan))

    def solve_adj(_: Callable[[Array], Array], right: Array) -> Array:
        res = solve_small_linear(solve_plan, jac.T, right)
        return jnp.where(res.successful, res.value, jnp.full_like(right, jnp.nan))

    return jax.lax.custom_linear_solve(
        linearize,
        right_hand_side,
        solve=solve_fwd,
        transpose_solve=solve_adj,
    )


@checked
def project_point_onto_nurbs(
    surface: NURBSSurfaceGeometry,
    control_points: ArrayLike,
    query_point: ArrayLike,
    /,
    *,
    initial_uv: ArrayLike | None = None,
    initial_samples: tuple[int, int] = (7, 7),
    maximum_iterations: int = 32,
    tolerance: float = 1.0e-13,
) -> PointNURBSProjection:
    """Exact closest-point projection onto a NURBS surface with exact IFT AD."""
    controls = _reshape_control_points(surface, control_points)
    dtype = controls.dtype
    query = jnp.asarray(query_point, dtype=dtype)
    if query.shape != (3,):
        raise ValueError("query_point must have shape (3,).")
    steps = int(maximum_iterations)
    tol = float(tolerance)
    if steps < 1 or not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("maximum_iterations and tolerance must be finite and positive.")
    lower = jnp.asarray((surface.u_bounds[0], surface.v_bounds[0]), dtype=dtype)
    upper = jnp.asarray((surface.u_bounds[1], surface.v_bounds[1]), dtype=dtype)
    seed = _resolve_projection_seed(
        surface, controls, query, lower, upper, initial_uv, initial_samples
    )
    solve_plan = SmallLinearSolvePlan(2)

    def kkt_residual(xi: Array) -> Array:
        ev = evaluate_nurbs_surface(surface, controls, xi[0], xi[1])
        diff = query - ev.point
        grad = jnp.stack((-jnp.dot(diff, ev.du), -jnp.dot(diff, ev.dv)))
        return xi - jnp.clip(xi - grad, lower, upper)

    def primal_solve(_: Callable[[Array], Array], guess: Array) -> tuple[Array, Array]:
        tol_arr = jnp.asarray(tol, dtype=dtype)

        def body(_: int, carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
            xi, count, done = carry

            def step(_: None) -> tuple[Array, Array, Array]:
                next_xi, gnorm, accepted = _nurbs_projected_newton_step(
                    surface, controls, query, lower, upper, solve_plan, xi
                )
                step_size = jnp.linalg.norm(next_xi - xi)
                finished = (gnorm <= tol_arr) | (~accepted) | (step_size <= 1.0e-15)
                updated = jnp.where(accepted, next_xi, xi)
                return updated, count + accepted.astype(jnp.int32), finished

            return jax.lax.cond(~done, step, lambda _: carry, operand=None)

        root_xi, iters, _ = jax.lax.fori_loop(
            0,
            steps,
            body,
            (guess, jnp.asarray(0, dtype=jnp.int32), jnp.asarray(False, dtype=jnp.bool_)),
        )
        return root_xi, iters

    uv_star, iterations = custom_root(
        kkt_residual,
        seed,
        primal_solve,
        lambda lin, rhs: _nurbs_tangent_solve_2x2(solve_plan, lin, rhs),
        has_aux=True,
    )
    ev = evaluate_nurbs_surface(surface, controls, uv_star[0], uv_star[1])
    displacement = query - ev.point
    dist_sq = jnp.sum(displacement * displacement)
    zero_d = jnp.zeros_like(dist_sq)
    pos_dist = dist_sq > zero_d
    distance = jnp.where(
        pos_dist, jnp.sqrt(jnp.where(pos_dist, dist_sq, jnp.ones_like(dist_sq))), zero_d
    )
    grad = jnp.stack((-jnp.dot(displacement, ev.du), -jnp.dot(displacement, ev.dv)))
    bound_tol = jnp.asarray(1.0e-12, dtype=dtype)
    clamped = ((uv_star <= lower + bound_tol) & (grad > 0.0)) | (
        (uv_star >= upper - bound_tol) & (grad < 0.0)
    )
    kkt_err = jnp.linalg.norm(jnp.where(clamped, jnp.zeros_like(grad), grad))
    converged = (
        ev.valid
        & jnp.all(jnp.isfinite(uv_star))
        & jnp.isfinite(dist_sq)
        & (kkt_err <= jnp.asarray(max(tol * 100.0, 1.0e-10), dtype=dtype))
    )
    return PointNURBSProjection(
        uv=uv_star,
        surface_point=ev.point,
        normal=ev.normal,
        displacement=displacement,
        distance_squared=dist_sq,
        distance=distance,
        gradient=grad,
        boundary_clamped=clamped,
        iterations=iterations,
        converged=converged,
        evaluation=ev,
    )


@final
class PointNURBSHessian(StrictModule):
    """Exact Schur-complement squared-distance Hessian and <=5D active subspace."""

    distance_squared: Array
    gradient: Array
    hessian: Array
    subspace_basis: Array
    subspace_hessian: Array
    schur_matrix: Array
    active_control_indices: Array
    valid: Array


def _active_nurbs_control_indices(
    surface: NURBSSurfaceGeometry, span_u: Array, span_v: Array, /
) -> Array:
    i0 = span_u - surface.degree_u
    j0 = span_v - surface.degree_v
    iu = i0 + jnp.arange(surface.degree_u + 1, dtype=jnp.int32)
    jv = j0 + jnp.arange(surface.degree_v + 1, dtype=jnp.int32)
    grid_u, grid_v = jnp.meshgrid(iu, jv, indexing="ij")
    return (grid_u * surface.control_shape[1] + grid_v).reshape((-1,))


@checked
def point_nurbs_distance_hessian(
    surface: NURBSSurfaceGeometry,
    control_points: ArrayLike,
    query_point: ArrayLike,
    projection: PointNURBSProjection | None = None,
    /,
) -> PointNURBSHessian:
    """Exact Schur-complement Hessian H^z = 2 (J^T J - M^T (H^xi)^{-1} M).

    Spatial DOFs are ordered as ``z = [x_p; Q_active_0; ...; Q_active_{K-1}]``
    with ``K = (degree_u + 1) * (degree_v + 1)``, giving size ``3 * (K + 1)``.
    Also returns the exact 5-dimensional Euclidean orthonormal subspace
    ``(Q_5, H_5)`` satisfying ``Q_5 @ H_5 @ Q_5.T == H^z`` identically.
    """
    controls = _reshape_control_points(surface, control_points)
    dtype = controls.dtype
    query = jnp.asarray(query_point, dtype=dtype)
    proj = (
        project_point_onto_nurbs(surface, controls, query)
        if projection is None
        else projection
    )
    ev = proj.evaluation
    diff = proj.displacement
    r_flat = ev.basis.reshape((-1,))
    ru_flat = ev.basis_du.reshape((-1,))
    rv_flat = ev.basis_dv.reshape((-1,))
    zero_scalar = jnp.zeros((1,), dtype=dtype)
    w = jnp.concatenate((jnp.ones((1,), dtype=dtype), -r_flat), axis=0)
    dw_u = jnp.concatenate((zero_scalar, -ru_flat), axis=0)
    dw_v = jnp.concatenate((zero_scalar, -rv_flat), axis=0)

    # J = w^T kron I_3 (shape (3, 3*(K+1))) and gradient d(d^2)/dz = 2 J^T e.
    n_dof = 3 * w.shape[0]
    eye3 = jnp.eye(3, dtype=dtype)
    j_mat = ein.contract("a,ij->iaj", w, eye3).reshape((3, n_dof))
    gradient = (2.0 * w[:, None] * diff[None, :]).reshape((n_dof,))

    # H^xi = d^2(0.5 ||x_p - S||^2) / dxi^2 and M = d^2(0.5 ||x_p - S||^2) / (dxi dz).
    free = ~proj.boundary_clamped
    eye2 = jnp.eye(2, dtype=dtype)
    h_xi = jnp.stack(
        (
            jnp.stack(
                (
                    jnp.dot(ev.du, ev.du) - jnp.dot(diff, ev.duu),
                    jnp.dot(ev.du, ev.dv) - jnp.dot(diff, ev.duv),
                )
            ),
            jnp.stack(
                (
                    jnp.dot(ev.du, ev.dv) - jnp.dot(diff, ev.duv),
                    jnp.dot(ev.dv, ev.dv) - jnp.dot(diff, ev.dvv),
                )
            ),
        )
    )
    h_xi_eff = jnp.where(free[:, None] & free[None, :], h_xi, eye2)
    m_u = ((-w)[:, None] * ev.du[None, :] + dw_u[:, None] * diff[None, :]).reshape(
        (n_dof,)
    )
    m_v = ((-w)[:, None] * ev.dv[None, :] + dw_v[:, None] * diff[None, :]).reshape(
        (n_dof,)
    )
    m_mat = jnp.stack((m_u, m_v), axis=0)
    m_eff = jnp.where(free[:, None], m_mat, jnp.zeros_like(m_mat))

    solve_plan = SmallLinearSolvePlan(2)
    schur_solve = solve_small_linear(solve_plan, h_xi_eff, m_eff)
    h_z = 2.0 * (j_mat.T @ j_mat - m_eff.T @ schur_solve.value)
    h_z = 0.5 * (h_z + h_z.T)

    # Exact <= 5D orthonormal subspace Q_5 = [w_hat kron e_1..3, p_1 kron e_hat, p_2 kron e_hat].
    w_norm = jnp.sqrt(jnp.dot(w, w))
    w_hat = w / w_norm
    q123 = ein.contract("a,ij->aji", w_hat, eye3).reshape((n_dof, 3))

    e_norm = jnp.linalg.norm(diff)
    eps = jnp.asarray(1.0e-14, dtype=dtype)
    e_pos = e_norm > eps
    e_hat = jnp.where(e_pos, diff / jnp.where(e_pos, e_norm, jnp.ones_like(e_norm)), 0.0)

    alpha_u = jnp.dot(dw_u, w_hat)
    u_perp = dw_u - alpha_u * w_hat
    u_perp_norm = jnp.linalg.norm(u_perp)
    u_pos = u_perp_norm > eps
    p1 = jnp.where(
        u_pos, u_perp / jnp.where(u_pos, u_perp_norm, jnp.ones_like(u_perp_norm)), 0.0
    )

    alpha_v = jnp.dot(dw_v, w_hat)
    beta_v1 = jnp.dot(dw_v, p1)
    v_perp = dw_v - alpha_v * w_hat - beta_v1 * p1
    v_perp_norm = jnp.linalg.norm(v_perp)
    v_pos = v_perp_norm > eps
    p2 = jnp.where(
        v_pos, v_perp / jnp.where(v_pos, v_perp_norm, jnp.ones_like(v_perp_norm)), 0.0
    )

    q4 = (p1[:, None] * e_hat[None, :]).reshape((n_dof, 1))
    q5 = (p2[:, None] * e_hat[None, :]).reshape((n_dof, 1))
    q_basis = jnp.concatenate((q123, q4, q5), axis=1)

    c_j = jnp.concatenate(
        (w_norm * eye3, jnp.zeros((2, 3), dtype=dtype)),
        axis=0,
    )
    c_u = jnp.concatenate(
        (
            -w_norm * ev.du + alpha_u * diff,
            jnp.stack((u_perp_norm * e_norm, jnp.zeros((), dtype=dtype))),
        ),
        axis=0,
    )
    c_v = jnp.concatenate(
        (
            -w_norm * ev.dv + alpha_v * diff,
            jnp.stack((beta_v1 * e_norm, v_perp_norm * e_norm)),
        ),
        axis=0,
    )
    c_m = jnp.stack((c_u, c_v), axis=1)
    c_m_eff = jnp.where(free[None, :], c_m, jnp.zeros_like(c_m))
    schur_5 = solve_small_linear(solve_plan, h_xi_eff, c_m_eff.T)
    h_5 = 2.0 * (c_j @ c_j.T - c_m_eff @ schur_5.value)
    h_5 = 0.5 * (h_5 + h_5.T)

    valid = (
        proj.converged
        & schur_solve.successful
        & schur_5.successful
        & jnp.all(jnp.isfinite(h_z))
        & jnp.all(jnp.isfinite(h_5))
    )
    return PointNURBSHessian(
        distance_squared=proj.distance_squared,
        gradient=gradient,
        hessian=h_z,
        subspace_basis=q_basis,
        subspace_hessian=h_5,
        schur_matrix=h_xi_eff,
        active_control_indices=_active_nurbs_control_indices(
            surface, ev.span_u, ev.span_v
        ),
        valid=valid,
    )


@final
class LowRankPSDProjection(StrictModule):
    """Positive semi-definite projection computed in a <=5D Euclidean subspace."""

    projected_subspace_hessian: Array
    projected_hessian: Array
    raw_eigenvalues: Array
    projected_eigenvalues: Array
    subspace_basis: Array
    successful: Array


def project_low_rank_psd(
    subspace_basis: ArrayLike,
    subspace_hessian: ArrayLike,
    /,
    *,
    minimum_eigenvalue: float = 0.0,
) -> LowRankPSDProjection:
    """Project a local contact Hessian onto the PSD cone inside its <=5D subspace."""
    basis = jnp.asarray(subspace_basis)
    reduced = jnp.asarray(subspace_hessian, dtype=basis.dtype)
    floor = float(minimum_eigenvalue)
    if not np.isfinite(floor) or floor < 0.0:
        raise ValueError("minimum_eigenvalue must be finite and nonnegative.")
    if (
        basis.ndim != 2
        or reduced.ndim != 2
        or reduced.shape[0] != reduced.shape[1]
        or reduced.shape[0] != basis.shape[1]
        or reduced.shape[0] == 0
        or reduced.shape[0] > 5
    ):
        raise ValueError(
            "Low-rank PSD projection requires basis (N, r) and symmetric (r, r) with 1 <= r <= 5."
        )
    sym = 0.5 * (reduced + reduced.T)
    spectrum = self_adjoint_spectrum(
        Eigenproblem(DenseLinearOperator(sym, properties=_SYMMETRIC_SUBSPACE_PROPERTIES)),
        policy=SelfAdjointSpectrumPolicy(failure=FailurePolicy("status")),
    )
    raw_vals = spectrum.eigenvalues.astype(basis.dtype)
    vecs = spectrum.eigenvectors.astype(basis.dtype)
    clipped = jnp.maximum(raw_vals, jnp.asarray(floor, dtype=basis.dtype))
    reduced_psd = ein.contract("ik,k,jk->ij", vecs, clipped, vecs)
    reduced_psd = 0.5 * (reduced_psd + reduced_psd.T)
    full_psd = basis @ reduced_psd @ basis.T
    full_psd = 0.5 * (full_psd + full_psd.T)
    successful = (
        spectrum.successful
        & jnp.all(jnp.isfinite(reduced_psd))
        & jnp.all(jnp.isfinite(full_psd))
    )
    return LowRankPSDProjection(
        projected_subspace_hessian=reduced_psd,
        projected_hessian=full_psd,
        raw_eigenvalues=raw_vals,
        projected_eigenvalues=clipped,
        subspace_basis=basis,
        successful=successful,
    )


@final
class NURBSACCDResult(StrictModule):
    """Conservative convex-hull ACCD time-of-impact certificate for point-NURBS."""

    time_of_impact: Array
    initial_lower_bound: Array
    separated: Array
    conservative: Array
    successful: Array
    surface_id: str = eqx.field(static=True)


def _extract_homogeneous_bezier_patches(
    surface: NURBSSurfaceGeometry, controls: Array, /
) -> Array:
    dtype = controls.dtype
    w = surface.weights.astype(dtype)
    hom = jnp.concatenate((controls * w[..., None], w[..., None]), axis=-1)
    patches = ein.contract(
        "sai,tbj,ijd->stabd",
        surface.bezier_extract_u.astype(dtype),
        surface.bezier_extract_v.astype(dtype),
        hom,
    )
    return patches.reshape((-1, surface.degree_u + 1, surface.degree_v + 1, 4))


def _subdivide_bezier_patches_once(
    surface: NURBSSurfaceGeometry, patches: Array, /
) -> Array:
    dtype = patches.dtype
    ul = surface.subdivide_u_left.astype(dtype)
    ur = surface.subdivide_u_right.astype(dtype)
    vl = surface.subdivide_v_left.astype(dtype)
    vr = surface.subdivide_v_right.astype(dtype)
    left_u = ein.contract("ai,bijd->bajd", ul, patches)
    right_u = ein.contract("ai,bijd->bajd", ur, patches)
    ll = ein.contract("cj,bajd->bacd", vl, left_u)
    lr = ein.contract("cj,bajd->bacd", vr, left_u)
    rl = ein.contract("cj,bajd->bacd", vl, right_u)
    rr = ein.contract("cj,bajd->bacd", vr, right_u)
    return jnp.concatenate((ll, lr, rl, rr), axis=0)


def _project_homogeneous_patches(patches: Array, /) -> Array:
    weights = patches[..., 3:4]
    return patches[..., :3] / weights


def _patch_convex_hull_lower_bound(point: Array, patch_pts: Array, /) -> Array:
    """Guaranteed lower bound on dist(point, conv(patch_pts)) via AABB + planes."""
    flat = patch_pts.reshape((patch_pts.shape[0], -1, 3))
    box_min = jnp.min(flat, axis=1)
    box_max = jnp.max(flat, axis=1)
    clamped = jnp.clip(point[None, :], box_min, box_max)
    diff_box = point[None, :] - clamped
    d_aabb = jnp.sqrt(jnp.sum(diff_box * diff_box, axis=-1))

    center = jnp.mean(flat, axis=1)
    to_point = point[None, :] - center
    to_norm = jnp.linalg.norm(to_point, axis=-1)
    eps = jnp.asarray(1.0e-14, dtype=point.dtype)
    u_cent = to_point / jnp.where(to_norm > eps, to_norm, jnp.ones_like(to_norm))[:, None]

    # Tangent cross-product direction from Bezier corner chords (unit separating normal).
    du_chord = (
        patch_pts[:, -1, 0, :]
        - patch_pts[:, 0, 0, :]
        + patch_pts[:, -1, -1, :]
        - patch_pts[:, 0, -1, :]
    )
    dv_chord = (
        patch_pts[:, 0, -1, :]
        - patch_pts[:, 0, 0, :]
        + patch_pts[:, -1, -1, :]
        - patch_pts[:, -1, 0, :]
    )
    n_raw = jnp.cross(du_chord, dv_chord)
    n_norm = jnp.linalg.norm(n_raw, axis=-1)
    u_norm = n_raw / jnp.where(n_norm > eps, n_norm, jnp.ones_like(n_norm))[:, None]

    rel = point[None, None, :] - flat
    d_cent = jnp.min(jnp.sum(rel * u_cent[:, None, :], axis=-1), axis=1)
    d_pos_n = jnp.min(jnp.sum(rel * u_norm[:, None, :], axis=-1), axis=1)
    d_neg_n = jnp.min(jnp.sum(rel * (-u_norm[:, None, :]), axis=-1), axis=1)
    d_cent = jnp.where(to_norm > eps, d_cent, jnp.zeros_like(d_cent))
    d_pos_n = jnp.where(n_norm > eps, d_pos_n, jnp.zeros_like(d_pos_n))
    d_neg_n = jnp.where(n_norm > eps, d_neg_n, jnp.zeros_like(d_neg_n))
    return jnp.maximum(
        d_aabb,
        jnp.maximum(
            jnp.zeros_like(d_aabb), jnp.maximum(d_cent, jnp.maximum(d_pos_n, d_neg_n))
        ),
    )


def _patch_interval_separated(
    p0: Array,
    p1: Array,
    q0: Array,
    q1: Array,
    min_sep: Array,
    /,
) -> Array:
    """True when convex hulls of p([0,1]) and q([0,1]) are provably separated > min_sep."""
    flat0 = q0.reshape((q0.shape[0], -1, 3))
    flat1 = q1.reshape((q1.shape[0], -1, 3))
    q_min = jnp.minimum(jnp.min(flat0, axis=1), jnp.min(flat1, axis=1))
    q_max = jnp.maximum(jnp.max(flat0, axis=1), jnp.max(flat1, axis=1))
    p_min = jnp.minimum(p0, p1)[None, :]
    p_max = jnp.maximum(p0, p1)[None, :]
    gap_vec = jnp.maximum(
        jnp.zeros_like(q_min), jnp.maximum(p_min - q_max, q_min - p_max)
    )
    aabb_sep = jnp.sqrt(jnp.sum(gap_vec * gap_vec, axis=-1)) > min_sep

    # Linear separating planes: if (x(0) - Q_k(0)).u > min_sep AND (x(1) - Q_k(1)).u > min_sep,
    # then linearity guarantees (x(t) - S(t)).u > min_sep for all t in [0, 1].
    eps = jnp.asarray(1.0e-14, dtype=p0.dtype)
    c_mid = 0.5 * (jnp.mean(flat0, axis=1) + jnp.mean(flat1, axis=1))
    p_mid = 0.5 * (p0 + p1)
    to_p = p_mid[None, :] - c_mid
    to_norm = jnp.linalg.norm(to_p, axis=-1)
    u_cent = to_p / jnp.where(to_norm > eps, to_norm, jnp.ones_like(to_norm))[:, None]

    q_mid = 0.5 * (q0 + q1)
    du_c = (
        q_mid[:, -1, 0, :] - q_mid[:, 0, 0, :] + q_mid[:, -1, -1, :] - q_mid[:, 0, -1, :]
    )
    dv_c = (
        q_mid[:, 0, -1, :] - q_mid[:, 0, 0, :] + q_mid[:, -1, -1, :] - q_mid[:, -1, 0, :]
    )
    n_raw = jnp.cross(du_c, dv_c)
    n_norm = jnp.linalg.norm(n_raw, axis=-1)
    u_norm = n_raw / jnp.where(n_norm > eps, n_norm, jnp.ones_like(n_norm))[:, None]

    rel0 = p0[None, None, :] - flat0
    rel1 = p1[None, None, :] - flat1

    def plane_sep(u: Array, valid: Array) -> Array:
        m0 = jnp.min(jnp.sum(rel0 * u[:, None, :], axis=-1), axis=1)
        m1 = jnp.min(jnp.sum(rel1 * u[:, None, :], axis=-1), axis=1)
        return valid & (m0 > min_sep) & (m1 > min_sep)

    return (
        aabb_sep
        | plane_sep(u_cent, to_norm > eps)
        | plane_sep(u_norm, n_norm > eps)
        | plane_sep(-u_norm, n_norm > eps)
    )


def _accd_time_for_patches(
    p0: Array,
    dp: Array,
    q0: Array,
    dq: Array,
    min_sep: Array,
    safety: Array,
    max_iterations: int,
    tolerance: Array,
    /,
) -> tuple[Array, Array]:
    """Conservative vectorized ACCD time-of-impact over subdivided Bezier patches."""
    dtype = p0.dtype
    p1 = p0 + dp
    q1 = q0 + dq
    separated = _patch_interval_separated(p0, p1, q0, q1, min_sep)
    rel_disp = dp[None, None, :] - dq.reshape((dq.shape[0], -1, 3))
    l_rel = jnp.max(jnp.linalg.norm(rel_disp, axis=-1), axis=1)
    d_init = _patch_convex_hull_lower_bound(p0, q0)

    def body(_: int, t_arr: Array) -> Array:
        # Advance each unseparated patch by s * (d_low(t) - min_sep) / l_rel.
        def patch_lb(ti: Array, q0i: Array, dqi: Array) -> Array:
            pt = p0 + ti * dp
            qt = q0i + ti * dqi
            return _patch_convex_hull_lower_bound(pt, qt[None, ...])[0]

        lb = jax.vmap(patch_lb)(t_arr, q0, dq)
        gap = lb - min_sep
        static_ok = l_rel <= 1.0e-15
        dt = jnp.where(
            static_ok,
            jnp.where(gap > 0.0, jnp.ones_like(t_arr), jnp.zeros_like(t_arr)),
            safety
            * jnp.maximum(gap, jnp.zeros_like(gap))
            / jnp.where(static_ok, 1.0, l_rel),
        )
        can_advance = (~separated) & (t_arr < 1.0) & (gap > tolerance) & (dt > 0.0)
        return jnp.where(
            separated,
            jnp.ones_like(t_arr),
            jnp.where(can_advance, jnp.minimum(1.0, t_arr + dt), t_arr),
        )

    t_start = jnp.where(
        separated, jnp.ones(q0.shape[0], dtype=dtype), jnp.zeros(q0.shape[0], dtype=dtype)
    )
    t_final = jax.lax.fori_loop(0, max_iterations, body, t_start)
    return t_final, d_init


@checked
def nurbs_convex_hull_accd(
    surface: NURBSSurfaceGeometry,
    start_control_points: ArrayLike,
    end_control_points: ArrayLike,
    start_point: ArrayLike,
    end_point: ArrayLike,
    /,
    *,
    minimum_separation: float = 0.0,
    safety_factor: float = 0.9,
    coarse_subdivisions: int = 2,
    fine_subdivisions: int = 2,
    max_refined_patches: int = 8,
    max_iterations: int = 64,
    tolerance: float = 1.0e-9,
) -> NURBSACCDResult:
    """Exact NURBS convex-hull ACCD without surface triangulation.

    Uses homogeneous Boehm Bezier extraction and recursive de Casteljau
    subdivision to enclose the exact rational NURBS surface inside tight
    control-net convex hulls, advancing a guaranteed collision-free time of
    impact ``t_toi in (0, 1]`` (or ``0`` if already overlapping at ``t = 0``).
    """
    q0_ctrl = _reshape_control_points(surface, start_control_points)
    dtype = q0_ctrl.dtype
    q1_ctrl = _reshape_control_points(surface, end_control_points).astype(dtype)
    p0 = jnp.asarray(start_point, dtype=dtype)
    p1 = jnp.asarray(end_point, dtype=dtype)
    if p0.shape != (3,) or p1.shape != (3,):
        raise ValueError("start_point and end_point must have shape (3,).")
    min_sep_f = float(minimum_separation)
    safety_f = float(safety_factor)
    tol_f = float(tolerance)
    coarse_d = int(coarse_subdivisions)
    fine_d = int(fine_subdivisions)
    refine_cap = int(max_refined_patches)
    iters = int(max_iterations)
    if (
        not np.isfinite(min_sep_f)
        or min_sep_f < 0.0
        or not np.isfinite(safety_f)
        or not (0.0 < safety_f < 1.0)
        or not np.isfinite(tol_f)
        or tol_f <= 0.0
        or coarse_d < 0
        or fine_d < 0
        or refine_cap < 1
        or iters < 1
    ):
        raise ValueError("Invalid NURBS convex-hull ACCD parameters.")

    hom0 = _extract_homogeneous_bezier_patches(surface, q0_ctrl)
    hom1 = _extract_homogeneous_bezier_patches(surface, q1_ctrl)
    for _ in range(coarse_d):
        hom0 = _subdivide_bezier_patches_once(surface, hom0)
        hom1 = _subdivide_bezier_patches_once(surface, hom1)

    coarse_q0 = _project_homogeneous_patches(hom0)
    coarse_q1 = _project_homogeneous_patches(hom1)
    min_sep = jnp.asarray(min_sep_f, dtype=dtype)
    safety = jnp.asarray(safety_f, dtype=dtype)
    tol = jnp.asarray(tol_f, dtype=dtype)
    dp = p1 - p0

    if fine_d > 0:
        # Select closest unseparated coarse patches for deeper de Casteljau refinement.
        coarse_sep = _patch_interval_separated(p0, p1, coarse_q0, coarse_q1, min_sep)
        score = jnp.where(
            coarse_sep,
            jnp.asarray(jnp.inf, dtype=dtype),
            _patch_convex_hull_lower_bound(
                0.5 * (p0 + p1), 0.5 * (coarse_q0 + coarse_q1)
            ),
        )
        n_coarse = coarse_q0.shape[0]
        k_ref = min(refine_cap, n_coarse)
        order = jnp.argsort(score)
        ref_idx = order[:k_ref]
        keep_idx = order[k_ref:]
        ref_h0 = hom0[ref_idx]
        ref_h1 = hom1[ref_idx]
        for _ in range(fine_d):
            ref_h0 = _subdivide_bezier_patches_once(surface, ref_h0)
            ref_h1 = _subdivide_bezier_patches_once(surface, ref_h1)
        fine_q0 = _project_homogeneous_patches(ref_h0)
        fine_q1 = _project_homogeneous_patches(ref_h1)
        if keep_idx.shape[0] > 0:
            all_q0 = jnp.concatenate((coarse_q0[keep_idx], fine_q0), axis=0)
            all_q1 = jnp.concatenate((coarse_q1[keep_idx], fine_q1), axis=0)
        else:
            all_q0 = fine_q0
            all_q1 = fine_q1
    else:
        all_q0 = coarse_q0
        all_q1 = coarse_q1

    t_patches, d_init = _accd_time_for_patches(
        p0, dp, all_q0, all_q1 - all_q0, min_sep, safety, iters, tol
    )
    t_toi = jnp.min(t_patches)
    min_initial = jnp.min(d_init)
    finite = (
        jnp.all(jnp.isfinite(q0_ctrl))
        & jnp.all(jnp.isfinite(q1_ctrl))
        & jnp.all(jnp.isfinite(p0))
        & jnp.all(jnp.isfinite(p1))
        & jnp.isfinite(t_toi)
        & jnp.isfinite(min_initial)
    )
    separated_flag = t_toi >= 1.0
    successful = finite & (t_toi >= 0.0) & (t_toi <= 1.0)
    return NURBSACCDResult(
        time_of_impact=jnp.where(successful, t_toi, jnp.zeros_like(t_toi)),
        initial_lower_bound=min_initial,
        separated=separated_flag & successful,
        conservative=jnp.asarray(True, dtype=jnp.bool_),
        successful=successful,
        surface_id=surface.surface_id,
    )


__all__ = [
    "CertifiedSplinePatchProxyPlan",
    "IGACommonRefinementEvidence",
    "IGACommonRefinementMortarPlan",
    "IGAMortarDualityEvidence",
    "IGAMortarResidual",
    "IGASweptPatchBounds",
    "IGATraceProjection",
    "IGATraceProjectionEvidence",
    "LowRankPSDProjection",
    "NURBSACCDResult",
    "NURBSSurfaceEvaluation",
    "NURBSSurfaceGeometry",
    "PointNURBSHessian",
    "PointNURBSProjection",
    "PreparedIGASplinePatchProxy",
    "evaluate_nurbs_surface",
    "nurbs_convex_hull_accd",
    "point_nurbs_distance_hessian",
    "project_low_rank_psd",
    "project_point_onto_nurbs",
]
