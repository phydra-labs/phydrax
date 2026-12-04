#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from typing import Literal, TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ...._fingerprint import canonical_fingerprint
from ...._interpolation import barycentric_basis
from ...._strict import StrictModule
from ....geometry import (
    CompiledGeometry,
    GeometryCapability,
    SignReliability,
    ZeroSetAccuracy,
)
from ....integration import (
    adaptive_triangle_callable,
    AdaptiveTrianglePlan,
    GaussLegendreRule,
    IntegrationStatus,
    reference_rule_data,
    ReferenceTriangleRule,
)
from ....operators.differential._jet import jet_terms
from ._qbx2d import _bounded_expansion_tail
from ._surface3d import SurfacePanelization3D


if TYPE_CHECKING:
    from ._helmholtz3d import HelmholtzLayerPotential3D
    from ._laplace3d import LaplaceLayerPotential3D


class QBXEvaluation3D(StrictModule):
    """Certified target-associated 3D local expansion evidence."""

    values: Array
    coefficient_quadrature_error: Array
    truncation_error: Array
    error_estimate: Array
    status: Array
    num_evaluations: Array
    accuracy_supported: Array
    clearance: Array
    association_id: str = eqx.field(static=True)
    expansion_order: int = eqx.field(static=True)


def _directional_terms(
    potential: LaplaceLayerPotential3D | HelmholtzLayerPotential3D,
    center: Array,
    source: Array,
    normal: Array,
    direction: Array,
    order: int,
) -> Array:
    def function(distance: Array) -> Array:
        target = center + distance * direction
        if potential.kind == "single":
            return potential.kernel.value(target, source)
        return potential.kernel.source_normal_derivative(target, source, normal)

    primal, terms = jet_terms(
        function,
        jnp.asarray(0.0, dtype=center.dtype),
        jnp.asarray(1.0, dtype=center.dtype),
        order=order,
    )
    return jnp.stack((primal, *terms))


def _expand(coefficients: Array, displacement: Array, order: int) -> Array:
    distance = jnp.linalg.norm(displacement)
    value = coefficients[0]
    factorial = 1.0
    for degree in range(1, order + 1):
        factorial *= degree
        value = value + coefficients[degree] * distance**degree / factorial
    return value


def _precompute_triangle_barycentric_rule(
    order: int, /
) -> tuple[Array, Array, Array, Array]:
    rule_data = reference_rule_data(ReferenceTriangleRule(GaussLegendreRule(order)))
    standard_grid = rule_data.points.reshape((order, order, 2))
    first_nodes = standard_grid[:, 0, 0]
    second_nodes = standard_grid[0, :, 1] / (1.0 - first_nodes[0])
    first_difference = first_nodes[:, None] - first_nodes[None, :]
    second_difference = second_nodes[:, None] - second_nodes[None, :]
    first_weights = jnp.reciprocal(
        jnp.prod(first_difference + jnp.eye(order, dtype=first_difference.dtype), axis=1)
    )
    second_weights = jnp.reciprocal(
        jnp.prod(
            second_difference + jnp.eye(order, dtype=second_difference.dtype), axis=1
        )
    )
    return first_nodes, first_weights, second_nodes, second_weights


def _resolve_target_associations(
    values: Array,
    panelization: SurfacePanelization3D,
    geometry: CompiledGeometry,
    panel_measures: Array,
    factor: float,
    target_side: Literal["interior", "exterior", "boundary"],
    /,
) -> tuple[Array, Array, Array, list[tuple[int, int]]]:
    distances = jnp.linalg.norm(
        values[:, None, :] - panelization.points[None, :, :], axis=-1
    )
    node_indices = jnp.argmin(distances, axis=-1)
    panel_ids = node_indices // panelization.nodes_per_panel
    radii = factor * panel_measures[panel_ids]
    candidate_normals = geometry.boundary_normal(values)
    candidate_norms = jnp.sqrt(jnp.sum(candidate_normals * candidate_normals, axis=-1))
    valid_normals = jnp.all(jnp.isfinite(candidate_normals), axis=-1) & (
        candidate_norms > 0.0
    )
    safe_norms = jnp.where(valid_normals, candidate_norms, 1.0)
    normals = jnp.where(
        valid_normals[:, None],
        candidate_normals / safe_norms[:, None],
        panelization.normals[node_indices],
    )
    if target_side == "interior":
        side_signs: tuple[float, ...] = (-1.0,)
    elif target_side == "exterior":
        side_signs = (1.0,)
    elif target_side == "boundary":
        side_signs = (-1.0, 1.0)
    else:
        raise ValueError(f"Unknown 3D QBX target_side {target_side!r}.")
    signs = jnp.asarray(side_signs, dtype=values.dtype)
    centers = (
        values[:, None, :]
        + signs[None, :, None] * radii[:, None, None] * normals[:, None, :]
    )
    signed_distances = geometry.signed_distance(centers.reshape((-1, 3))).reshape(
        (values.shape[0], len(side_signs))
    )
    center_clearances = jnp.abs(signed_distances) - radii[:, None]
    clearance_values = jnp.min(center_clearances, axis=1)
    clearance_tolerance = 64.0 * jnp.finfo(values.dtype).eps
    allowed_mask = (
        center_clearances >= -clearance_tolerance
        if target_side == "boundary"
        else center_clearances > clearance_tolerance
    )
    associations = [
        (int(node_idx), int(panel_idx))
        for node_idx, panel_idx in zip(
            np.asarray(node_indices), np.asarray(panel_ids), strict=True
        )
    ]
    return centers, clearance_values, allowed_mask, associations


def _evaluate_qbx_center(
    potential: LaplaceLayerPotential3D | HelmholtzLayerPotential3D,
    panelization: SurfacePanelization3D,
    panel_charts: Array,
    panel_vertices: Array,
    panel_inverses: Array,
    panel_densities: Array,
    barycentric_rule: tuple[Array, Array, Array, Array],
    triangle_plan: AdaptiveTrianglePlan,
    expansion_order: int,
    target: Array,
    center: Array,
    allowed: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    first_nodes, first_weights, second_nodes, second_weights = barycentric_rule

    def compute(_: None) -> tuple[Array, Array, Array, Array, Array]:
        displacement = target - center
        direction = displacement / jnp.linalg.norm(displacement)

        def integrate_one_panel(
            source_chart: Array,
            vertices: Array,
            inverse: Array,
            density_grid: Array,
        ) -> tuple[Array, Array, Array, Array]:
            def coefficient_integrand(reference: Array) -> Array:
                chart_indices = jnp.full(
                    reference.shape[:-1],
                    source_chart,
                    dtype=jnp.int32,
                )
                frame = panelization.atlas.frame(chart_indices, reference)
                local = (reference - vertices[0][None, :]) @ inverse.T
                first_basis = jax.vmap(
                    lambda value: barycentric_basis(value, first_nodes, first_weights)
                )(local[:, 0])
                second_coordinate = local[:, 1] / jnp.maximum(1.0 - local[:, 0], 1e-15)
                second_basis = jax.vmap(
                    lambda value: barycentric_basis(value, second_nodes, second_weights)
                )(second_coordinate)
                densities = ein.contract(
                    "ni,nj,ij->n",
                    first_basis,
                    second_basis,
                    density_grid,
                    backend="jax",
                )

                def one(
                    source: Array,
                    source_normal: Array,
                    jacobian: Array,
                    density: Array,
                ) -> Array:
                    return (
                        _directional_terms(
                            potential,
                            center,
                            source,
                            source_normal,
                            direction,
                            expansion_order + 1,
                        )
                        * jacobian
                        * density
                    )

                return jax.vmap(one)(
                    frame.origin,
                    frame.normal,
                    frame.jacobian,
                    densities,
                )

            estimate = adaptive_triangle_callable(
                coefficient_integrand,
                vertices[None, ...],
                triangle_plan,
            )
            error = (
                jnp.asarray(jnp.inf, dtype=target.dtype)
                if estimate.error_estimate is None
                else estimate.error_estimate
            )
            return (
                estimate.value,
                error,
                estimate.status,
                estimate.num_evaluations,
            )

        panel_values, panel_errors, panel_statuses, panel_evals = jax.vmap(
            integrate_one_panel
        )(panel_charts, panel_vertices, panel_inverses, panel_densities)
        coefficients = jnp.sum(panel_values, axis=0)
        coefficient_error = jnp.sum(panel_errors)
        status = jnp.maximum(
            jnp.asarray(int(IntegrationStatus.CONVERGED), dtype=jnp.int32),
            jnp.max(panel_statuses),
        )
        evaluation_count = jnp.sum(panel_evals, dtype=jnp.int32)
        high = _expand(coefficients, displacement, expansion_order)
        low = _expand(coefficients, displacement, max(expansion_order - 1, 0))
        extra = _expand(coefficients, displacement, expansion_order + 1)
        truncation_error = _bounded_expansion_tail(high - low, extra - high)
        return high, truncation_error, coefficient_error, status, evaluation_count

    def refuse(_: None) -> tuple[Array, Array, Array, Array, Array]:
        val_shape, trunc_shape, coeff_shape, _, _ = eqx.filter_eval_shape(compute, None)
        return (
            jnp.full(val_shape.shape, jnp.nan, dtype=val_shape.dtype),
            jnp.full(trunc_shape.shape, jnp.inf, dtype=trunc_shape.dtype),
            jnp.full(coeff_shape.shape, jnp.inf, dtype=coeff_shape.dtype),
            jnp.asarray(int(IntegrationStatus.INVALID_BOUNDS), dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        )

    return jax.lax.cond(allowed, compute, refuse, operand=None)


def evaluate_qbx_3d(
    potential: LaplaceLayerPotential3D | HelmholtzLayerPotential3D,
    targets: ArrayLike,
    /,
    *,
    target_side: Literal["interior", "exterior", "boundary"],
    order: int,
    radius_factor: float,
    triangle_plan: AdaptiveTrianglePlan,
) -> QBXEvaluation3D:
    """Evaluate a 3D Laplace field with surface coefficient quadrature."""
    values = jnp.asarray(targets, dtype=jnp.float64)
    if values.ndim != 2 or values.shape[1] != 3 or values.shape[0] == 0:
        raise ValueError("3D QBX targets must have shape (target_count, 3).")
    if not isinstance(triangle_plan, AdaptiveTrianglePlan):
        raise TypeError("triangle_plan must be an AdaptiveTrianglePlan.")
    expansion_order = int(order)
    factor = float(radius_factor)
    if expansion_order < 1 or not math.isfinite(factor) or factor <= 0.0:
        raise ValueError("3D QBX order and radius_factor must be positive and finite.")
    panelization = potential.panelization
    geometry = panelization.geometry
    if (
        geometry is None
        or not geometry.has_capability(GeometryCapability.SIGNED_DISTANCE)
        or not geometry.has_capability(GeometryCapability.BOUNDARY_NORMAL)
    ):
        raise TypeError(
            "3D QBX requires compiled signed-distance geometry and target normals."
        )
    certificate = geometry.field_certificate
    if (
        certificate.zero_set_accuracy is not ZeroSetAccuracy.EXACT
        or certificate.sign_reliability is not SignReliability.RELIABLE
        or not certificate.is_signed_distance
    ):
        raise TypeError("3D QBX requires exact signed-distance evidence.")
    panel_count = panelization.panel_count
    if panel_count == 0:
        raise ValueError("3D QBX coefficient quadrature has no panels.")
    panel_measures = jnp.sqrt(
        jnp.sum(
            panelization.weights.reshape((panel_count, panelization.nodes_per_panel)),
            axis=1,
        )
    )
    centers, clearance_values, allowed_mask, associations = _resolve_target_associations(
        values,
        panelization,
        geometry,
        panel_measures,
        factor,
        target_side,
    )
    quadrature_order = panelization.quadrature_order
    barycentric_rule = _precompute_triangle_barycentric_rule(quadrature_order)
    panel_charts = panelization.chart_indices[:: panelization.nodes_per_panel]
    panel_vertices = panelization.panel_reference_vertices
    panel_inverses = panelization.panel_reference_inverses
    panel_densities = potential.density.reshape(
        (panel_count, quadrature_order, quadrature_order)
    )
    target_count, side_count = allowed_mask.shape
    flat_targets = jnp.broadcast_to(
        values[:, None, :], (target_count, side_count, 3)
    ).reshape((-1, 3))
    flat_centers = centers.reshape((-1, 3))
    flat_allowed = allowed_mask.reshape((-1,))

    def run_center(
        item: tuple[Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array]:
        target_pt, center_pt, is_allowed = item
        return _evaluate_qbx_center(
            potential,
            panelization,
            panel_charts,
            panel_vertices,
            panel_inverses,
            panel_densities,
            barycentric_rule,
            triangle_plan,
            expansion_order,
            target_pt,
            center_pt,
            is_allowed,
        )

    (
        all_values,
        all_truncation_errors,
        all_coefficient_errors,
        all_statuses,
        all_evaluations,
    ) = jax.lax.map(run_center, (flat_targets, flat_centers, flat_allowed))
    values_ = jnp.mean(all_values.reshape((target_count, side_count)), axis=1)
    coefficient_error = jnp.max(all_coefficient_errors)
    truncation_error = jnp.max(all_truncation_errors)
    error_estimate = coefficient_error + truncation_error
    status = jnp.max(all_statuses)
    finite = jnp.all(jnp.isfinite(values_)) & jnp.isfinite(error_estimate)
    decision_dtype = jnp.real(values_).dtype
    absolute = (
        jnp.sqrt(jnp.finfo(decision_dtype).eps)
        if triangle_plan.absolute_tolerance is None
        else jnp.asarray(triangle_plan.absolute_tolerance, dtype=decision_dtype)
    )
    relative = (
        jnp.sqrt(jnp.finfo(decision_dtype).eps)
        if triangle_plan.relative_tolerance is None
        else jnp.asarray(triangle_plan.relative_tolerance, dtype=decision_dtype)
    )
    clearance_tolerance = 64.0 * jnp.finfo(values.dtype).eps
    clearance_supported = (
        jnp.all(clearance_values >= -clearance_tolerance)
        if target_side == "boundary"
        else jnp.all(clearance_values > clearance_tolerance)
    )
    accuracy_supported = (
        finite
        & (status == 0)
        & clearance_supported
        & (error_estimate <= absolute + relative * jnp.max(jnp.abs(values_)))
    )
    if triangle_plan.throw:
        values_ = eqx.error_if(
            values_, ~accuracy_supported, "3D QBX failed its contract."
        )
    return QBXEvaluation3D(
        values=values_,
        coefficient_quadrature_error=coefficient_error,
        truncation_error=truncation_error,
        error_estimate=error_estimate,
        status=status,
        num_evaluations=jnp.sum(all_evaluations, dtype=jnp.int32),
        accuracy_supported=accuracy_supported,
        clearance=clearance_values,
        association_id=canonical_fingerprint(
            {
                "kind": "qbx-target-association-3d",
                "panelization_id": panelization.panelization_id,
                "target_count": values.shape[0],
                "order": expansion_order,
                "radius_factor": factor,
                "associations": associations,
            }
        ),
        expansion_order=expansion_order,
    )


__all__ = ["QBXEvaluation3D", "evaluate_qbx_3d"]
