#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from itertools import product
from math import prod
from typing import cast, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ...linalg import SmallLinearSolvePlan, solve_small_linear
from .._tensor_entities import StructuredAxis, TensorEntityLayout
from .._tensor_index import TensorIndexLayout
from .._tensor_support import PreparedTensorGrid
from ._assignment import (
    _tensor_product_state,
    _uniform_axis_stencil,
    _uniform_spacing,
    AbstractStructuredSplatAssignment,
    SplatAssignmentCapabilities,
    SplatAssignmentState,
)
from ._structured import ParticleGridSplatPlan, PreparedParticleGridSplat


class CPDIAssignmentInput(StrictModule):
    current_edges: Array

    def __init__(self, current_edges: ArrayLike, /) -> None:
        value = jnp.asarray(current_edges)
        if value.ndim != 3 or value.shape[-1] != value.shape[-2]:
            raise ValueError("CPDI edge matrices must have shape (particles, d, d).")
        self.current_edges = value


class CPDI2AssignmentInput(StrictModule):
    corners: Array
    center: Array
    deformation_gradient: Array

    def __init__(
        self,
        corners: ArrayLike,
        center: ArrayLike,
        deformation_gradient: ArrayLike,
        /,
    ) -> None:
        corners_ = jnp.asarray(corners)
        center_ = jnp.asarray(center)
        deformation = jnp.asarray(deformation_gradient)
        if corners_.ndim != 3 or center_.ndim != 2 or deformation.ndim != 3:
            raise ValueError("CPDI2 input ranks are invalid.")
        if corners_.shape[0] != center_.shape[0] or center_.shape[1] != corners_.shape[2]:
            raise ValueError("CPDI2 corner and center dimensions differ.")
        if deformation.shape != (center_.shape[0], center_.shape[1], center_.shape[1]):
            raise ValueError("CPDI2 deformation shape changed.")
        self.corners = corners_
        self.center = center_
        self.deformation_gradient = deformation


@final
class CPDI2CellGeometry(StrictModule):
    """Exact Q1/Q4/H8 quadrature geometry and inversion diagnostics for CPDI2."""

    volume: Array
    corner_weights: Array
    corner_gradients: Array
    centroid: Array
    minimum_jacobian_determinant: Array
    condition_estimate: Array
    positive_volume: Array
    positive_jacobian: Array
    admissible: Array


def _corner_signs(dimension: int) -> Array:
    return jnp.asarray(tuple(product((-1.0, 1.0), repeat=dimension)))


def _q1_shape_values_and_gradients(
    points: Array, dimension: int, /
) -> tuple[Array, Array]:
    """Evaluate multilinear Q1 basis ``M_c(xi)`` and ``dM_c/dxi_b`` on ``[-1, 1]^d``."""
    dtype = points.dtype
    signs = _corner_signs(dimension).astype(dtype)
    corner_count = signs.shape[0]
    factors = 1.0 + points[:, None, :] * signs[None, :, :]
    values = jnp.prod(factors, axis=-1) / jnp.asarray(corner_count, dtype=dtype)
    gradient_components = []
    for axis in range(dimension):
        component = signs[None, :, axis] / jnp.asarray(corner_count, dtype=dtype)
        for other in range(dimension):
            if other != axis:
                component = component * factors[:, :, other]
        gradient_components.append(component)
    gradients = jnp.stack(tuple(gradient_components), axis=-1)
    return values, gradients


def _cofactor_and_determinant(jacobian: Array, /) -> tuple[Array, Array]:
    """Exact polynomial cofactor ``cof(J) = det(J) J^-T`` and ``det(J)`` for d=1,2,3."""
    dimension = jacobian.shape[-1]
    if dimension == 1:
        determinant = jacobian[..., 0, 0]
        cofactor = jnp.ones_like(jacobian)
        return cofactor, determinant
    if dimension == 2:
        j00 = jacobian[..., 0, 0]
        j01 = jacobian[..., 0, 1]
        j10 = jacobian[..., 1, 0]
        j11 = jacobian[..., 1, 1]
        determinant = j00 * j11 - j01 * j10
        row0 = jnp.stack((j11, -j10), axis=-1)
        row1 = jnp.stack((-j01, j00), axis=-1)
        cofactor = jnp.stack((row0, row1), axis=-2)
        return cofactor, determinant
    if dimension == 3:
        col0 = jacobian[..., :, 0]
        col1 = jacobian[..., :, 1]
        col2 = jacobian[..., :, 2]
        cof0 = jnp.cross(col1, col2)
        cof1 = jnp.cross(col2, col0)
        cof2 = jnp.cross(col0, col1)
        cofactor = jnp.stack((cof0, cof1, cof2), axis=-1)
        determinant = jnp.sum(col0 * cof0, axis=-1)
        return cofactor, determinant
    raise ValueError("CPDI2 geometry supports spatial dimensions one, two, or three.")


def cpdi2_cell_geometry(corners: ArrayLike, /) -> CPDI2CellGeometry:
    """Compute exact non-parallelogram Q1/Q4/H8 volume, weights, gradients, and checks.

    Uses 2-point tensor-product Gauss-Legendre quadrature on ``[-1, 1]^d``, which is
    algebraically exact for ``V_p = int det(J) dxi`` (degree <= 2 per axis),
    ``w_c = (1/V_p) int M_c det(J) dxi`` (degree <= 3 per axis), and
    ``g_c = (1/V_p) int cof(J) grad_xi(M_c) dxi`` (degree <= 2 per axis) on arbitrary
    distorted 1D segments, 2D quadrilaterals (Q4), and 3D hexahedra (H8).
    """
    corners_ = jnp.asarray(corners)
    if corners_.ndim != 3:
        raise ValueError("CPDI2 corners must have shape (particles, 2**d, d).")
    dimension = corners_.shape[2]
    if dimension not in (1, 2, 3) or corners_.shape[1] != 2**dimension:
        raise ValueError("CPDI2 geometry requires 1D, 2D, or 3D cells with 2**d corners.")
    dtype = corners_.dtype
    if not jnp.issubdtype(dtype, jnp.inexact):
        dtype = jnp.dtype(jnp.float64)
        corners_ = corners_.astype(dtype)
    gauss_scale = 1.0 / jnp.sqrt(jnp.asarray(3.0, dtype=dtype))
    quad_points = _corner_signs(dimension).astype(dtype) * gauss_scale
    corner_points = _corner_signs(dimension).astype(dtype)
    center_point = jnp.zeros((1, dimension), dtype=dtype)

    quad_values, quad_ref_gradients = _q1_shape_values_and_gradients(
        quad_points, dimension
    )
    _, corner_ref_gradients = _q1_shape_values_and_gradients(corner_points, dimension)
    _, center_ref_gradients = _q1_shape_values_and_gradients(center_point, dimension)

    quad_jacobian = ein.contract("pci,qcb->pqib", corners_, quad_ref_gradients)
    quad_cofactor, quad_det = _cofactor_and_determinant(quad_jacobian)

    corner_jacobian = ein.contract("pci,qcb->pqib", corners_, corner_ref_gradients)
    _, corner_det = _cofactor_and_determinant(corner_jacobian)

    center_jacobian = ein.contract("pci,cb->pib", corners_, center_ref_gradients[0])
    _, center_det = _cofactor_and_determinant(center_jacobian)

    # 2-point Gauss-Legendre on [-1, 1]^d has unit weight at every quadrature point.
    volume = jnp.sum(quad_det, axis=1)
    positive_volume = jnp.isfinite(volume) & (volume > 0.0)
    safe_volume = jnp.where(positive_volume, volume, jnp.ones_like(volume))

    raw_weights = ein.contract("pq,qc->pc", quad_det, quad_values)
    corner_weights = raw_weights / safe_volume[:, None]
    raw_gradients = ein.contract("pqib,qcb->pci", quad_cofactor, quad_ref_gradients)
    corner_gradients = raw_gradients / safe_volume[:, None, None]
    centroid = ein.contract("pc,pci->pi", corner_weights, corners_)

    all_dets = jnp.concatenate((corner_det, quad_det, center_det[:, None]), axis=1)
    minimum_det = jnp.min(all_dets, axis=1)
    positive_jacobian = jnp.isfinite(minimum_det) & (minimum_det > 0.0)

    center_inverse = solve_small_linear(
        SmallLinearSolvePlan(dimension),
        center_jacobian,
        jnp.broadcast_to(jnp.eye(dimension, dtype=dtype), center_jacobian.shape),
    )
    admissible = (
        positive_volume
        & positive_jacobian
        & center_inverse.successful
        & jnp.isfinite(center_inverse.condition_estimate)
        & jnp.all(jnp.isfinite(corner_weights) & (corner_weights > 0.0), axis=-1)
        & jnp.all(jnp.isfinite(corner_gradients), axis=(-2, -1))
        & jnp.all(jnp.isfinite(corners_), axis=(-2, -1))
    )
    return CPDI2CellGeometry(
        volume=volume,
        corner_weights=corner_weights,
        corner_gradients=corner_gradients,
        centroid=centroid,
        minimum_jacobian_determinant=minimum_det,
        condition_estimate=center_inverse.condition_estimate,
        positive_volume=positive_volume,
        positive_jacobian=positive_jacobian,
        admissible=admissible,
    )


def _resolve_splat_basis(
    splat_basis: PreparedParticleGridSplat | ParticleGridSplatPlan | PreparedTensorGrid,
    /,
) -> tuple[
    TensorEntityLayout | TensorIndexLayout,
    tuple[StructuredAxis, ...],
    tuple[tuple[float, float], ...],
]:
    if isinstance(splat_basis, PreparedParticleGridSplat):
        return (
            splat_basis.layout,
            splat_basis.plan.target.structured_axes,
            splat_basis.axis_bounds,
        )
    if isinstance(splat_basis, ParticleGridSplatPlan):
        axes = splat_basis.target.structured_axes
        layout = splat_basis.target.layout_at(splat_basis.location)
        bounds = tuple(
            (float(np.asarray(axis.bounds)[0]), float(np.asarray(axis.bounds)[1]))
            for axis in axes
        )
        return layout, axes, bounds
    if isinstance(splat_basis, PreparedTensorGrid):
        axes = splat_basis.structured_axes
        location = splat_basis.location((0,) * len(splat_basis.axis_names))
        layout = splat_basis.layout_at(location)
        bounds = tuple(
            (float(np.asarray(axis.bounds)[0]), float(np.asarray(axis.bounds)[1]))
            for axis in axes
        )
        return layout, axes, bounds
    raise TypeError(
        "splat_basis must be PreparedParticleGridSplat, ParticleGridSplatPlan, or PreparedTensorGrid."
    )


def _corner_point_state(
    layout: TensorEntityLayout | TensorIndexLayout,
    axes: tuple[StructuredAxis, ...],
    axis_bounds: tuple[tuple[float, float], ...],
    corners: Array,
    active: Array,
) -> tuple[SplatAssignmentState, int]:
    particle_count, corner_count, dimension = corners.shape
    flat = corners.reshape((particle_count * corner_count, dimension))
    flat_active = jnp.repeat(active, corner_count)
    stencils = tuple(
        _uniform_axis_stencil(
            1,
            coordinates,
            bounds,
            axis.periodic,
            flat[:, axis_index],
            flat_active,
        )
        for axis_index, (coordinates, bounds, axis) in enumerate(
            zip(layout.coordinates_by_axis, axis_bounds, axes, strict=True)
        )
    )
    state = _tensor_product_state(stencils, layout.shape, flat_active)
    route_width = state.indices.shape[1]
    return state, route_width


def _combine_corner_routes(
    point_state: SplatAssignmentState,
    route_width: int,
    corners: Array,
    center: Array,
    corner_weights: Array,
    parent_gradients: Array,
    domain_valid: Array,
    target_size: int,
) -> SplatAssignmentState:
    particle_count, corner_count, dimension = corners.shape
    route_count = corner_count * route_width
    indices = point_state.indices.reshape((particle_count, corner_count, route_width))
    point_weights = point_state.weights.reshape(
        (particle_count, corner_count, route_width)
    )
    point_valid = point_state.valid.reshape((particle_count, corner_count, route_width))
    point_offsets = point_state.route_offsets.reshape(
        (particle_count, corner_count, route_width, dimension)
    )
    corner_offsets = corners - center[:, None, :]
    offsets = point_offsets + corner_offsets[:, :, None, :]
    weights = point_weights * corner_weights[:, :, None]
    gradients = point_weights[..., None] * parent_gradients[:, :, None, :]
    valid = point_valid & domain_valid[:, None, None]
    flat_indices = indices.reshape((particle_count, route_count))
    flat_weights = weights.reshape((particle_count, route_count))
    flat_gradients = gradients.reshape((particle_count, route_count, dimension))
    flat_offsets = offsets.reshape((particle_count, route_count, dimension))
    flat_valid = valid.reshape((particle_count, route_count))

    def combine(
        source_indices: Array,
        source_weights: Array,
        source_gradients: Array,
        source_offsets: Array,
        source_valid: Array,
    ) -> tuple[Array, Array, Array, Array, Array]:
        sentinel = jnp.asarray(target_size, dtype=jnp.int32)
        safe_indices = jnp.where(source_valid, source_indices, sentinel)
        order = jnp.argsort(safe_indices, stable=True)
        sorted_indices = safe_indices[order]
        sorted_weights = source_weights[order]
        sorted_gradients = source_gradients[order]
        sorted_offsets = source_offsets[order]
        sorted_valid = source_valid[order]
        starts = sorted_valid & jnp.concatenate(
            (jnp.ones((1,), dtype=jnp.bool_), sorted_indices[1:] != sorted_indices[:-1])
        )
        groups = jnp.cumsum(starts, dtype=jnp.int32) - jnp.asarray(1, dtype=jnp.int32)
        safe_groups = jnp.maximum(groups, jnp.asarray(0, dtype=jnp.int32))
        output_weights = (
            jnp.zeros_like(sorted_weights)
            .at[safe_groups]
            .add(jnp.where(sorted_valid, sorted_weights, 0.0))
        )
        output_gradients = (
            jnp.zeros_like(sorted_gradients)
            .at[safe_groups]
            .add(jnp.where(sorted_valid[:, None], sorted_gradients, 0.0))
        )
        group_count = jnp.sum(starts, dtype=jnp.int32)
        output_valid = jnp.arange(route_count, dtype=jnp.int32) < group_count
        start_positions = jnp.nonzero(starts, size=route_count, fill_value=0)[0]
        output_indices = jnp.where(output_valid, sorted_indices[start_positions], 0)
        output_offsets = jnp.where(
            output_valid[:, None], sorted_offsets[start_positions], 0.0
        )
        return (
            output_indices,
            output_weights,
            output_gradients,
            output_offsets,
            output_valid,
        )

    indices_, weights_, gradients_, offsets_, valid_ = jax.vmap(combine)(
        flat_indices, flat_weights, flat_gradients, flat_offsets, flat_valid
    )
    captured = jnp.sum(jnp.where(valid_, weights_, 0.0), axis=1)
    first = jnp.sum(
        jnp.where(valid_[..., None], weights_[..., None] * offsets_, 0.0), axis=1
    )
    second = ein.contract(
        "pr,pri,prj->pij", jnp.where(valid_, weights_, 0.0), offsets_, offsets_
    )
    gradient_sum = jnp.sum(jnp.where(valid_[..., None], gradients_, 0.0), axis=1)
    source_in_domain = domain_valid & jnp.all(
        point_state.source_in_domain.reshape((particle_count, corner_count)), axis=1
    )
    return SplatAssignmentState(
        indices=indices_,
        weights=weights_,
        weight_gradients=gradients_,
        route_offsets=offsets_,
        valid=valid_,
        source_in_domain=source_in_domain,
        captured_fractions=captured,
        full_support=source_in_domain & jnp.isclose(captured, 1.0, atol=1.0e-10),
        first_moments=first,
        second_moments=second,
        gradient_sums=gradient_sum,
    )


class _AbstractBaseCPDIAssignment(AbstractStructuredSplatAssignment):
    maximum_extent_cells: float = eqx.field(static=True)
    maximum_condition: float = eqx.field(static=True)
    capabilities: SplatAssignmentCapabilities = eqx.field(static=True)
    assignment_id: str = eqx.field(static=True)

    def route_width(self, dimension: int, /) -> int:
        return 4 ** int(dimension)

    def validate(
        self,
        layout: TensorEntityLayout | TensorIndexLayout,
        axes: tuple[StructuredAxis, ...],
        /,
    ) -> None:
        if tuple(layout.axis_entities) != ("point",) * len(axes):
            raise ValueError("CPDI requires a nodal tensor-grid target.")
        for coordinates, axis in zip(layout.coordinates_by_axis, axes, strict=True):
            _uniform_spacing(
                coordinates,
                (
                    float(np.asarray(axis.bounds)[0]),
                    float(np.asarray(axis.bounds)[1]),
                ),
                axis.periodic,
            )

    def _spacing(
        self,
        layout: TensorEntityLayout | TensorIndexLayout,
        axes: tuple[StructuredAxis, ...],
    ) -> Array:
        return jnp.asarray(
            tuple(
                _uniform_spacing(
                    coordinates,
                    (
                        float(np.asarray(axis.bounds)[0]),
                        float(np.asarray(axis.bounds)[1]),
                    ),
                    axis.periodic,
                )
                for coordinates, axis in zip(
                    layout.coordinates_by_axis, axes, strict=True
                )
            )
        )


class AffineCPDISplatAssignment(_AbstractBaseCPDIAssignment):
    reference_edges: Array

    def __init__(
        self,
        reference_edges: ArrayLike,
        /,
        *,
        maximum_extent_cells: float = 2.0,
        maximum_condition: float = 1.0e6,
    ) -> None:
        edges = np.asarray(reference_edges, dtype=np.float64)
        if edges.ndim != 3 or edges.shape[-1] != edges.shape[-2]:
            raise ValueError("CPDI reference edges must have shape (particles, d, d).")
        self.reference_edges = jnp.asarray(edges)
        self.maximum_extent_cells = float(maximum_extent_cells)
        self.maximum_condition = float(maximum_condition)
        self.capabilities = SplatAssignmentCapabilities(
            partition_of_unity=True,
            nonnegative_weights=True,
            local_support=True,
            polynomial_reproduction_order=1,
            maximum_explicit_derivative_order=1,
            supports_nonuniform=False,
            supports_mixed_entities=False,
            apic_compatible=True,
            source_geometry_kind="CPDI",
            domain_differentiable=True,
            maximum_support_radius_cells=1.0 + self.maximum_extent_cells,
        )
        self.assignment_id = canonical_fingerprint(
            {
                "kind": "affine-cpdi-splat",
                "reference_edges": array_tree_fingerprint(edges),
                "maximum_extent_cells": self.maximum_extent_cells,
                "maximum_condition": self.maximum_condition,
            }
        )

    def validate_input(
        self, assignment_input: object, source_count: int, dimension: int, /
    ) -> None:
        if self.reference_edges.shape != (source_count, dimension, dimension):
            raise ValueError("CPDI reference edges differ from prepared particles.")
        if not isinstance(assignment_input, CPDIAssignmentInput):
            raise TypeError("CPDI requires CPDIAssignmentInput.")
        if assignment_input.current_edges.shape != self.reference_edges.shape:
            raise ValueError("CPDI current edges changed shape.")

    def update_input(
        self,
        position: Array,
        deformation_gradient: Array,
        committed_input: object,
        /,
    ) -> CPDIAssignmentInput:
        del position, committed_input
        edges = ein.contract("pij,pjk->pik", deformation_gradient, self.reference_edges)
        return CPDIAssignmentInput(edges)

    def build(
        self,
        layout: TensorEntityLayout | TensorIndexLayout,
        axes: tuple[StructuredAxis, ...],
        axis_bounds: tuple[tuple[float, float], ...],
        position: Array,
        active: Array,
        *,
        assignment_input: object = None,
    ) -> SplatAssignmentState:
        self.validate_input(assignment_input, position.shape[0], position.shape[1])
        # validate_input established the CPDIAssignmentInput type.
        edges = cast(CPDIAssignmentInput, assignment_input).current_edges
        dimension = position.shape[1]
        signs = _corner_signs(dimension).astype(position.dtype)
        corner_offsets = ein.contract("pij,cj->pci", edges, signs)
        corners = position[:, None, :] + corner_offsets
        inverse = solve_small_linear(
            SmallLinearSolvePlan(dimension),
            edges,
            jnp.broadcast_to(jnp.eye(dimension, dtype=position.dtype), edges.shape),
        )
        parent = signs / signs.shape[0]
        gradients = ein.contract("ca,pai->pci", parent, inverse.value)
        spacing = self._spacing(layout, axes).astype(position.dtype)
        extent = jnp.max(jnp.abs(corner_offsets) / spacing[None, None, :], axis=(1, 2))
        valid = (
            active
            & inverse.successful
            & (inverse.determinant > 0.0)
            & (inverse.condition_estimate <= self.maximum_condition)
            & (extent <= self.maximum_extent_cells)
        )
        point_state, width = _corner_point_state(
            layout, axes, axis_bounds, corners, active
        )
        uniform_weights = jnp.full(
            (position.shape[0], signs.shape[0]),
            1.0 / signs.shape[0],
            dtype=position.dtype,
        )
        return _combine_corner_routes(
            point_state,
            width,
            corners,
            position,
            uniform_weights,
            gradients,
            valid,
            prod(layout.shape),
        )


@final
class CPDI2SplatAssignment(_AbstractBaseCPDIAssignment):
    reference_corner_offsets: Array

    def __init__(
        self,
        reference_corner_offsets: ArrayLike,
        /,
        *,
        maximum_extent_cells: float = 2.0,
        maximum_condition: float = 1.0e6,
    ) -> None:
        offsets = np.asarray(reference_corner_offsets, dtype=np.float64)
        if (
            offsets.ndim != 3
            or offsets.shape[2] not in (1, 2, 3)
            or offsets.shape[1] != 2 ** offsets.shape[2]
        ):
            raise ValueError(
                "CPDI2 reference corners must contain all 2**d tensor corners in 1D, 2D, or 3D."
            )
        self.reference_corner_offsets = jnp.asarray(offsets)
        self.maximum_extent_cells = float(maximum_extent_cells)
        self.maximum_condition = float(maximum_condition)
        self.capabilities = SplatAssignmentCapabilities(
            partition_of_unity=True,
            nonnegative_weights=True,
            local_support=True,
            polynomial_reproduction_order=1,
            maximum_explicit_derivative_order=1,
            supports_nonuniform=False,
            supports_mixed_entities=False,
            apic_compatible=True,
            source_geometry_kind="CPDI2",
            domain_differentiable=True,
            maximum_support_radius_cells=1.0 + self.maximum_extent_cells,
        )
        self.assignment_id = canonical_fingerprint(
            {
                "kind": "cpdi2-splat",
                "reference_corner_offsets": array_tree_fingerprint(offsets),
                "maximum_extent_cells": self.maximum_extent_cells,
                "maximum_condition": self.maximum_condition,
            }
        )

    def validate_input(
        self, assignment_input: object, source_count: int, dimension: int, /
    ) -> None:
        expected = (source_count, 2**dimension, dimension)
        if self.reference_corner_offsets.shape != expected:
            raise ValueError("CPDI2 reference corners differ from prepared particles.")
        if not isinstance(assignment_input, CPDI2AssignmentInput):
            raise TypeError("CPDI2 requires CPDI2AssignmentInput.")
        if assignment_input.corners.shape != expected:
            raise ValueError("CPDI2 current corners changed shape.")

    def cell_geometry(self, corners: ArrayLike, /) -> CPDI2CellGeometry:
        """Return exact Q1/Q4/H8 quadrature weights, gradients, volume, and checks."""
        return cpdi2_cell_geometry(corners)

    def admissible_cells(
        self,
        corners: ArrayLike,
        /,
        *,
        active: ArrayLike | None = None,
    ) -> Array:
        """Return fail-closed positive-volume/positive-Jacobian admissibility per cell."""
        geometry = self.cell_geometry(corners)
        admissible = geometry.admissible & (
            geometry.condition_estimate <= self.maximum_condition
        )
        if active is None:
            return admissible
        active_ = jnp.asarray(active, dtype=jnp.bool_)
        if active_.shape != admissible.shape:
            raise ValueError("active mask must match the CPDI2 particle count.")
        return (~active_) | admissible

    def update_input(
        self,
        position: Array,
        deformation_gradient: Array,
        committed_input: object,
        /,
    ) -> CPDI2AssignmentInput:
        if committed_input is None:
            corners = position[:, None, :] + ein.contract(
                "pij,pcj->pci", deformation_gradient, self.reference_corner_offsets
            )
        else:
            # Committed CPDI2 inputs were validated by validate_input before commit.
            committed_input = cast(CPDI2AssignmentInput, committed_input)
            inverse_old = solve_small_linear(
                SmallLinearSolvePlan(position.shape[1]),
                committed_input.deformation_gradient,
                jnp.broadcast_to(
                    jnp.eye(position.shape[1], dtype=position.dtype),
                    committed_input.deformation_gradient.shape,
                ),
            )
            increment = ein.contract(
                "pij,pjk->pik", deformation_gradient, inverse_old.value
            )
            relative = committed_input.corners - committed_input.center[:, None, :]
            corners = position[:, None, :] + ein.contract(
                "pij,pcj->pci", increment, relative
            )
        return CPDI2AssignmentInput(corners, position, deformation_gradient)

    def advect_corners(
        self,
        assignment_input: CPDI2AssignmentInput,
        grid_velocity: ArrayLike,
        step_size: ArrayLike,
        splat_basis: (
            PreparedParticleGridSplat | ParticleGridSplatPlan | PreparedTensorGrid
        ),
        /,
        *,
        active: ArrayLike | None = None,
        deformation_gradient: ArrayLike | None = None,
    ) -> CPDI2AssignmentInput:
        """Advect CPDI2 corners via background grid basis: ``x_c^{n+1} = x_c^n + dt sum_I N_I(x_c^n) v_I``."""
        if not isinstance(assignment_input, CPDI2AssignmentInput):
            raise TypeError("advect_corners requires a CPDI2AssignmentInput.")
        corners = assignment_input.corners
        particle_count, corner_count, dimension = corners.shape
        if self.reference_corner_offsets.shape != (
            particle_count,
            corner_count,
            dimension,
        ):
            raise ValueError("CPDI2 assignment input does not match reference corners.")
        layout, axes, axis_bounds = _resolve_splat_basis(splat_basis)
        if tuple(layout.axis_entities) != ("point",) * len(axes):
            raise ValueError("CPDI2 requires a nodal tensor-grid target.")
        if len(axes) != dimension:
            raise ValueError("splat_basis dimension must match CPDI2 corners.")
        target_size = prod(layout.shape)
        velocity = jnp.asarray(grid_velocity, dtype=corners.dtype)
        if velocity.shape == layout.shape + (dimension,):
            flat_velocity = velocity.reshape((target_size, dimension))
        elif velocity.shape == (target_size, dimension):
            flat_velocity = velocity
        else:
            raise ValueError(
                f"grid_velocity must have shape {layout.shape + (dimension,)} or {(target_size, dimension)}."
            )
        dt = jnp.asarray(step_size, dtype=corners.dtype)
        if dt.shape != ():
            raise ValueError("step_size must be a scalar.")
        if active is None:
            active_mask = (
                splat_basis.source_active_mask
                if isinstance(splat_basis, PreparedParticleGridSplat)
                else jnp.ones((particle_count,), dtype=jnp.bool_)
            )
        else:
            active_mask = jnp.asarray(active, dtype=jnp.bool_)
            if active_mask.shape != (particle_count,):
                raise ValueError("active mask must match the CPDI2 particle count.")
        point_state, _ = _corner_point_state(
            layout, axes, axis_bounds, corners, active_mask
        )
        point_weights = jnp.where(point_state.valid, point_state.weights, 0.0)
        gathered_velocity = flat_velocity[point_state.indices]
        corner_velocity = jnp.sum(
            point_weights[..., None] * gathered_velocity, axis=1
        ).reshape((particle_count, corner_count, dimension))
        next_corners = corners + dt * jnp.where(
            active_mask[:, None, None], corner_velocity, 0.0
        )
        next_geometry = self.cell_geometry(next_corners)
        next_center = jnp.where(
            next_geometry.admissible[:, None],
            next_geometry.centroid,
            jnp.mean(next_corners, axis=1),
        )
        if deformation_gradient is not None:
            next_deformation = jnp.asarray(deformation_gradient, dtype=corners.dtype)
            if next_deformation.shape != (particle_count, dimension, dimension):
                raise ValueError(
                    "deformation_gradient must have shape (particles, d, d)."
                )
        else:
            signs = _corner_signs(dimension).astype(corners.dtype)
            parent = signs / jnp.asarray(corner_count, dtype=corners.dtype)
            previous_jacobian = ein.contract("pci,ca->pia", corners, parent)
            next_jacobian = ein.contract("pci,ca->pia", next_corners, parent)
            # Solve J_prev^T increment^T = J_next^T so increment = J_next J_prev^-1.
            solve = solve_small_linear(
                SmallLinearSolvePlan(dimension),
                previous_jacobian.swapaxes(-1, -2),
                next_jacobian.swapaxes(-1, -2),
            )
            increment = solve.value.swapaxes(-1, -2)
            updated_f = ein.contract(
                "pij,pjk->pik", increment, assignment_input.deformation_gradient
            )
            use_updated = (
                active_mask
                & solve.successful
                & jnp.all(jnp.isfinite(updated_f), axis=(-2, -1))
            )
            next_deformation = jnp.where(
                use_updated[:, None, None],
                updated_f,
                assignment_input.deformation_gradient,
            )
        return CPDI2AssignmentInput(next_corners, next_center, next_deformation)

    def build(
        self,
        layout: TensorEntityLayout | TensorIndexLayout,
        axes: tuple[StructuredAxis, ...],
        axis_bounds: tuple[tuple[float, float], ...],
        position: Array,
        active: Array,
        *,
        assignment_input: object = None,
    ) -> SplatAssignmentState:
        self.validate_input(assignment_input, position.shape[0], position.shape[1])
        # validate_input established the CPDI2AssignmentInput type.
        corners = cast(CPDI2AssignmentInput, assignment_input).corners.astype(
            position.dtype
        )
        geometry = self.cell_geometry(corners)
        spacing = self._spacing(layout, axes).astype(position.dtype)
        offsets = corners - position[:, None, :]
        extent = jnp.max(jnp.abs(offsets) / spacing[None, None, :], axis=(1, 2))
        valid = (
            active
            & geometry.admissible
            & (geometry.condition_estimate <= self.maximum_condition)
            & (extent <= self.maximum_extent_cells)
        )
        point_state, width = _corner_point_state(
            layout, axes, axis_bounds, corners, active
        )
        return _combine_corner_routes(
            point_state,
            width,
            corners,
            position,
            geometry.corner_weights,
            geometry.corner_gradients,
            valid,
            prod(layout.shape),
        )


__all__ = [
    "AffineCPDISplatAssignment",
    "CPDI2AssignmentInput",
    "CPDI2CellGeometry",
    "CPDI2SplatAssignment",
    "CPDIAssignmentInput",
    "cpdi2_cell_geometry",
]
