#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from math import comb, factorial
from numbers import Integral
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy.typing import NDArray

from ..._fingerprint import canonical_fingerprint
from .._tensor_entities import StructuredAxis, TensorEntityLayout
from .._tensor_index import TensorIndexLayout
from ._assignment import (
    _basis_and_derivative,
    _tensor_product_state,
    _uniform_axis_stencil,
    _uniform_spacing,
    AbstractStructuredSplatAssignment,
    SplatAssignmentCapabilities,
    SplatAssignmentState,
)


_MAXIMUM_DEGREE = 5


def _checked_degree(value: object, /) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("B-spline degrees must be integers.")
    degree = int(value)
    if not 0 <= degree <= _MAXIMUM_DEGREE:
        raise ValueError(
            "Tensor B-spline splatting supports degrees zero to five (orders one to six)."
        )
    return degree


class TensorBSplineSplatAssignment(AbstractStructuredSplatAssignment):
    """Uniform tensor-product cardinal B-spline assignment of degree zero to five.

    ``degree`` is one degree for every axis or a per-axis degree tuple (the
    mixed-degree tensor splines of spline-Whitney forms). Degree ``p`` is the
    centered cardinal B-spline of order ``p + 1``: ``p + 1`` routes per axis,
    support radius ``(p + 1) / 2`` cells. Degree zero is the cell box spline,
    allowed per axis only next to a positive degree.

    Weights are nonnegative and partition unity. On every positive-degree axis
    the first route moment vanishes, so gathering nodal samples reproduces
    affine fields; a degree-zero axis keeps the nearest-entity offset, so a
    tensor containing one reproduces constants only. ``weight_gradients`` are
    the classical first derivatives inside each polynomial piece. A degree-``p``
    axis basis is ``C^(p-1)`` across its knots (integers for odd ``p``,
    half-integers for even ``p``, relative to the entity spacing), see
    ``continuity_orders``: the ``k``-th position derivative of a deposit or
    gather is continuous only for ``k <= p - 1`` and the ``p``-th jumps at knots.
    No derivative beyond the first is materialized by the assignment.
    """

    degree: int | tuple[int, ...] = eqx.field(static=True)
    capabilities: SplatAssignmentCapabilities = eqx.field(static=True)
    assignment_id: str = eqx.field(static=True)

    def __init__(self, degree: int | Sequence[int], /) -> None:
        degree_: int | tuple[int, ...]
        if isinstance(degree, Integral) and not isinstance(degree, bool):
            degree_ = _checked_degree(degree)
            degrees: tuple[int, ...] = (degree_,)
        elif isinstance(degree, Sequence) and not isinstance(degree, str):
            degree_ = tuple(_checked_degree(value) for value in degree)
            degrees = degree_
        else:
            raise TypeError(
                "degree must be an integer or a sequence of per-axis integers."
            )
        if not degrees or max(degrees) == 0:
            raise ValueError(
                "Tensor B-spline splatting needs at least one positive degree."
            )
        capabilities = SplatAssignmentCapabilities(
            partition_of_unity=True,
            nonnegative_weights=True,
            local_support=True,
            polynomial_reproduction_order=1 if min(degrees) >= 1 else 0,
            maximum_explicit_derivative_order=1,
            supports_nonuniform=False,
            supports_mixed_entities=True,
            maximum_support_radius_cells=0.5 * (max(degrees) + 1),
        )
        self.degree = degree_
        self.capabilities = capabilities
        self.assignment_id = canonical_fingerprint(
            {
                "kind": "tensor-bspline-splat-assignment",
                "degree": degree_ if isinstance(degree_, int) else list(degree_),
                "capabilities": capabilities.capability_id,
            }
        )

    def _axis_degrees(self, dimension: int, /) -> tuple[int, ...]:
        if isinstance(self.degree, int):
            return (self.degree,) * dimension
        if len(self.degree) != dimension:
            raise ValueError("Per-axis B-spline degrees must match the dimension.")
        return self.degree

    def continuity_orders(self, dimension: int, /) -> tuple[int, ...]:
        """Per-axis basis continuity ``p - 1`` (``-1``: discontinuous box)."""
        dimension_ = int(dimension)
        if dimension_ <= 0:
            raise ValueError("Splat assignment dimension must be positive.")
        return tuple(degree - 1 for degree in self._axis_degrees(dimension_))

    def route_width(self, dimension: int, /) -> int:
        dimension_ = int(dimension)
        if dimension_ <= 0:
            raise ValueError("Splat assignment dimension must be positive.")
        return int(np.prod([value + 1 for value in self._axis_degrees(dimension_)]))

    def validate(
        self,
        layout: TensorEntityLayout | TensorIndexLayout,
        axes: tuple[StructuredAxis, ...],
        /,
    ) -> None:
        if len(axes) != len(layout.shape):
            raise ValueError("Assignment axes must match the target layout dimension.")
        degrees = self._axis_degrees(len(axes))
        for coordinates, axis, degree in zip(
            layout.coordinates_by_axis, axes, degrees, strict=True
        ):
            if coordinates.size < degree + 1:
                raise ValueError(
                    "B-spline target axes need at least degree plus one entities "
                    f"(degree {degree} has {coordinates.size})."
                )
            bounds = (
                float(np.asarray(axis.bounds)[0]),
                float(np.asarray(axis.bounds)[1]),
            )
            _uniform_spacing(coordinates, bounds, axis.periodic)

    def validate_input(
        self, assignment_input: object, source_count: int, dimension: int, /
    ) -> None:
        del source_count, dimension
        if assignment_input is not None:
            raise ValueError("Tensor B-spline assignment accepts no domain input.")

    def update_input(
        self,
        position: Array,
        deformation_gradient: Array,
        committed_input: object,
        /,
    ) -> object:
        del position, deformation_gradient, committed_input
        return None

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
        stencils = tuple(
            _uniform_axis_stencil(
                degree,
                coordinates,
                bounds,
                axis.periodic,
                position[:, index],
                active,
            )
            for index, (coordinates, bounds, axis, degree) in enumerate(
                zip(
                    layout.coordinates_by_axis,
                    axis_bounds,
                    axes,
                    self._axis_degrees(len(axes)),
                    strict=True,
                )
            )
        )
        return _tensor_product_state(stencils, layout.shape, active)


def _cardinal_node_values(
    degree: int, /
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Exact samples ``N_p(j)`` at the integers ``|j| < (p + 1) / 2``."""
    if degree == 0:
        # The truncated-power form is ill-defined at degree zero (0**0).
        return np.zeros((1,), dtype=np.int64), np.ones((1,), dtype=np.float64)
    reach = degree // 2
    offsets = np.arange(-reach, reach + 1, dtype=np.int64)
    half = Fraction(degree + 1, 2)
    values = tuple(
        sum(
            (-1) ** term
            * comb(degree + 1, term)
            * max(int(offset) + half - term, Fraction(0)) ** degree
            for term in range(degree + 2)
        )
        / factorial(degree)
        for offset in offsets
    )
    return offsets, np.asarray([float(value) for value in values], dtype=np.float64)


def cardinal_bspline_periodic_symbol(degree: int, count: int, /) -> NDArray[np.float64]:
    """Discrete Fourier symbol of one periodic cardinal B-spline assignment axis.

    Returns ``S[m] = sum_j N_p(j) cos(2 pi m j / count)`` for ``m`` in
    ``0..count-1`` (``numpy.fft.fftfreq`` order): the exact DFT of what
    ``TensorBSplineSplatAssignment(degree)`` deposits from a unit source on an
    entity of a periodic axis with ``count`` entities. It is real and strictly
    positive, ``S[0] = 1``; particle-mesh Ewald-type influence functions divide
    each axis structure factor by it (the discrete B-spline modulus). Tensor
    symbols are products of axis symbols. Host-side preparation constant.
    """
    degree_ = _checked_degree(degree)
    if isinstance(count, bool) or not isinstance(count, Integral):
        raise TypeError("count must be an integer.")
    count_ = int(count)
    if count_ < degree_ + 1:
        raise ValueError(
            "A periodic B-spline axis needs at least degree plus one entities."
        )
    offsets, values = _cardinal_node_values(degree_)
    modes = np.arange(count_, dtype=np.int64)
    phase = 2.0 * np.pi * np.mod(np.outer(modes, offsets), count_) / count_
    return np.cos(phase) @ values


def _checked_boundary_modified_degree(value: object, /) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("Boundary-modified B-spline degrees must be integers.")
    degree = int(value)
    if degree not in (2, 3):
        raise ValueError(
            "BoundaryModifiedBSplineBasis supports quadratic (2) and cubic (3) degrees."
        )
    return degree


def _validate_endpoint_alignment(
    coordinates: Array,
    bounds: tuple[float, float],
    spacing: float,
    name: str,
    /,
) -> None:
    values = np.asarray(coordinates, dtype=np.float64)
    tolerance = np.finfo(np.float64).eps * max(
        64.0,
        abs(spacing) * values.size,
        abs(bounds[0]),
        abs(bounds[1]),
    )
    if not (
        np.isclose(float(values[0]), bounds[0], rtol=1.0e-10, atol=tolerance)
        and np.isclose(float(values[-1]), bounds[1], rtol=1.0e-10, atol=tolerance)
    ):
        raise ValueError(
            f"{name} requires non-periodic nodal coordinates aligned with domain endpoints."
        )


def _boundary_modified_axis_stencil(
    degree: int,
    coordinates: Array,
    bounds: tuple[float, float],
    periodic: bool,
    position: Array,
    active: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Open-domain Type 1/2/3/4 boundary-modified quadratic or cubic B-spline stencil.

    On periodic axes this coincides with the standard cardinal B-spline. On
    non-periodic vertex-nodal axes, ghost-node contributions at ``-1`` and
    ``N`` are folded linearly into boundary nodes ``(0, 1)`` and
    ``(N - 1, N - 2)`` (Steffen, Kirby & Berzins 2008 Type 1/2/3/4 basis),
    preserving non-negativity, partition of unity, gradient partition of zero,
    exact linear completeness, and ``C^(p-1)`` continuity all the way to
    ``x_min`` and ``x_max`` without ghost nodes.
    """
    if periodic:
        return _uniform_axis_stencil(degree, coordinates, bounds, True, position, active)
    count = coordinates.size
    dtype = position.dtype
    spacing = (coordinates[1] - coordinates[0]).astype(dtype)
    lower, upper = bounds
    safe_position = jnp.where(active, position, coordinates[0].astype(dtype))
    source_in_domain = active & (safe_position >= lower) & (safe_position <= upper)
    normalized = jax.lax.optimization_barrier(
        (safe_position - coordinates[0].astype(dtype)) / spacing
    )
    s = jnp.where(source_in_domain, normalized, jnp.zeros((), dtype=dtype))
    max_s = jnp.asarray(count - 1, dtype=dtype)
    if degree == 2:
        base = jnp.clip(jnp.floor(s - 0.5).astype(jnp.int32), 0, count - 3)
        raw = base[:, None] + jnp.arange(3, dtype=jnp.int32)[None, :]
        local = s[:, None] - raw.astype(dtype)
        interior_w, interior_dw = _basis_and_derivative(2, local)
        zeros = jnp.zeros_like(s)
        ones = jnp.ones_like(s)
        left_w = jnp.stack((1.0 - s, s, zeros), axis=-1)
        left_dw = jnp.stack((-ones, ones, zeros), axis=-1)
        u = max_s - s
        right_w = jnp.stack((zeros, u, 1.0 - u), axis=-1)
        right_dw = jnp.stack((zeros, -ones, ones), axis=-1)
        left_mask = (s < 0.5)[:, None]
        right_mask = (s > max_s - 0.5)[:, None]
    else:
        base = jnp.clip(jnp.floor(s).astype(jnp.int32) - 1, 0, count - 4)
        raw = base[:, None] + jnp.arange(4, dtype=jnp.int32)[None, :]
        local = s[:, None] - raw.astype(dtype)
        interior_w, interior_dw = _basis_and_derivative(3, local)
        zeros = jnp.zeros_like(s)
        s2 = s * s
        s3 = s2 * s
        left_w = jnp.stack(
            (1.0 - s + s3 / 6.0, s - s3 / 3.0, s3 / 6.0, zeros),
            axis=-1,
        )
        left_dw = jnp.stack(
            (-1.0 + 0.5 * s2, 1.0 - s2, 0.5 * s2, zeros),
            axis=-1,
        )
        u = max_s - s
        u2 = u * u
        u3 = u2 * u
        right_w = jnp.stack(
            (zeros, u3 / 6.0, u - u3 / 3.0, 1.0 - u + u3 / 6.0),
            axis=-1,
        )
        right_dw = jnp.stack(
            (zeros, -0.5 * u2, -1.0 + u2, 1.0 - 0.5 * u2),
            axis=-1,
        )
        left_mask = (s < 1.0)[:, None]
        right_mask = (s > max_s - 1.0)[:, None]
    weights = jnp.where(left_mask, left_w, jnp.where(right_mask, right_w, interior_w))
    derivatives = (
        jnp.where(left_mask, left_dw, jnp.where(right_mask, right_dw, interior_dw))
        / spacing
    )
    target_coordinates = coordinates[0].astype(dtype) + raw.astype(dtype) * spacing
    offsets = target_coordinates - safe_position[:, None]
    route_valid = jnp.broadcast_to(source_in_domain[:, None], raw.shape)
    return raw, weights, derivatives, offsets, route_valid, source_in_domain


def _quadratic_bernstein_axis_stencil(
    coordinates: Array,
    bounds: tuple[float, float],
    periodic: bool,
    position: Array,
    active: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Quadratic Bernstein basis on 3-node ``[x_{2e}, x_{2e+1}, x_{2e+2}]`` cells."""
    count = coordinates.size
    dtype = position.dtype
    spacing = (coordinates[1] - coordinates[0]).astype(dtype)
    lower, upper = bounds
    safe_position = jnp.where(active, position, coordinates[0].astype(dtype))
    evaluated = (
        jnp.mod(safe_position - lower, upper - lower) + lower
        if periodic
        else safe_position
    )
    source_in_domain = active & (
        jnp.ones_like(active)
        if periodic
        else (safe_position >= lower) & (safe_position <= upper)
    )
    normalized = jax.lax.optimization_barrier(
        (evaluated - coordinates[0].astype(dtype)) / spacing
    )
    s = jnp.where(source_in_domain, normalized, jnp.zeros((), dtype=dtype))
    element_count = count // 2 if periodic else (count - 1) // 2
    element = jnp.clip(jnp.floor(0.5 * s).astype(jnp.int32), 0, element_count - 1)
    base = 2 * element
    xi = 0.5 * (s - base.astype(dtype))
    one_minus_xi = 1.0 - xi
    weights = jnp.stack(
        (one_minus_xi * one_minus_xi, 2.0 * xi * one_minus_xi, xi * xi),
        axis=-1,
    )
    derivatives = jnp.stack((-one_minus_xi, 1.0 - 2.0 * xi, xi), axis=-1) / spacing
    raw = base[:, None] + jnp.arange(3, dtype=jnp.int32)[None, :]
    target_coordinates = coordinates[0].astype(dtype) + raw.astype(dtype) * spacing
    offsets = target_coordinates - evaluated[:, None]
    indices = jnp.mod(raw, count) if periodic else raw
    route_valid = jnp.broadcast_to(source_in_domain[:, None], raw.shape)
    return indices, weights, derivatives, offsets, route_valid, source_in_domain


@final
class BoundaryModifiedBSplineBasis(AbstractStructuredSplatAssignment):
    """Open-domain Type 1/2/3/4 boundary-modified quadratic and cubic B-splines.

    Modifies basis weights and derivatives on cells adjacent to non-periodic
    domain walls so exact partition of unity, gradient partition of zero, and
    exact linear completeness ``sum_I N_I(x) x_I = x`` hold all the way to
    ``x = x_min`` and ``x = x_max`` without ghost nodes.
    """

    degree: int | tuple[int, ...] = eqx.field(static=True)
    capabilities: SplatAssignmentCapabilities = eqx.field(static=True)
    assignment_id: str = eqx.field(static=True)

    def __init__(self, degree: int | Sequence[int] = 2, /) -> None:
        degree_: int | tuple[int, ...]
        if isinstance(degree, Integral) and not isinstance(degree, bool):
            degree_ = _checked_boundary_modified_degree(degree)
            degrees: tuple[int, ...] = (degree_,)
        elif isinstance(degree, Sequence) and not isinstance(degree, str):
            degree_ = tuple(_checked_boundary_modified_degree(value) for value in degree)
            degrees = degree_
        else:
            raise TypeError(
                "degree must be an integer (2 or 3) or a sequence of per-axis degrees."
            )
        if not degrees:
            raise ValueError(
                "BoundaryModifiedBSplineBasis requires at least one axis degree."
            )
        capabilities = SplatAssignmentCapabilities(
            partition_of_unity=True,
            nonnegative_weights=True,
            local_support=True,
            polynomial_reproduction_order=1,
            maximum_explicit_derivative_order=1,
            supports_nonuniform=False,
            supports_mixed_entities=False,
            apic_compatible=True,
            maximum_support_radius_cells=0.5 * (max(degrees) + 1),
        )
        self.degree = degree_
        self.capabilities = capabilities
        self.assignment_id = canonical_fingerprint(
            {
                "kind": "boundary-modified-bspline-basis",
                "degree": degree_ if isinstance(degree_, int) else list(degree_),
                "capabilities": capabilities.capability_id,
            }
        )

    def _axis_degrees(self, dimension: int, /) -> tuple[int, ...]:
        if isinstance(self.degree, int):
            return (self.degree,) * dimension
        if len(self.degree) != dimension:
            raise ValueError(
                "Per-axis boundary-modified B-spline degrees must match the dimension."
            )
        return self.degree

    def continuity_orders(self, dimension: int, /) -> tuple[int, ...]:
        """Per-axis interior and boundary continuity order ``p - 1``."""
        dimension_ = int(dimension)
        if dimension_ <= 0:
            raise ValueError("Splat assignment dimension must be positive.")
        return tuple(degree - 1 for degree in self._axis_degrees(dimension_))

    def route_width(self, dimension: int, /) -> int:
        dimension_ = int(dimension)
        if dimension_ <= 0:
            raise ValueError("Splat assignment dimension must be positive.")
        return int(np.prod([value + 1 for value in self._axis_degrees(dimension_)]))

    def validate(
        self,
        layout: TensorEntityLayout | TensorIndexLayout,
        axes: tuple[StructuredAxis, ...],
        /,
    ) -> None:
        if len(axes) != len(layout.shape):
            raise ValueError("Assignment axes must match the target layout dimension.")
        if tuple(layout.axis_entities) != ("point",) * len(axes):
            raise ValueError(
                "BoundaryModifiedBSplineBasis requires a nodal ('point') target layout on every axis."
            )
        degrees = self._axis_degrees(len(axes))
        for coordinates, axis, degree in zip(
            layout.coordinates_by_axis, axes, degrees, strict=True
        ):
            if coordinates.size < degree + 1:
                raise ValueError(
                    "Boundary-modified B-spline axes need at least degree plus one nodes "
                    f"(degree {degree} has {coordinates.size})."
                )
            bounds = (
                float(np.asarray(axis.bounds)[0]),
                float(np.asarray(axis.bounds)[1]),
            )
            spacing = _uniform_spacing(coordinates, bounds, axis.periodic)
            if not axis.periodic:
                _validate_endpoint_alignment(
                    coordinates, bounds, spacing, "BoundaryModifiedBSplineBasis"
                )

    def validate_input(
        self, assignment_input: object, source_count: int, dimension: int, /
    ) -> None:
        del source_count, dimension
        if assignment_input is not None:
            raise ValueError(
                "BoundaryModifiedBSplineBasis accepts no domain assignment input."
            )

    def update_input(
        self,
        position: Array,
        deformation_gradient: Array,
        committed_input: object,
        /,
    ) -> object:
        del position, deformation_gradient, committed_input
        return None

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
        stencils = tuple(
            _boundary_modified_axis_stencil(
                degree,
                coordinates,
                bounds,
                axis.periodic,
                position[:, index],
                active,
            )
            for index, (coordinates, bounds, axis, degree) in enumerate(
                zip(
                    layout.coordinates_by_axis,
                    axis_bounds,
                    axes,
                    self._axis_degrees(len(axes)),
                    strict=True,
                )
            )
        )
        return _tensor_product_state(stencils, layout.shape, active)


@final
class QuadraticBernsteinBasis(AbstractStructuredSplatAssignment):
    """Quadratic Bernstein polynomial basis on uniform 3-node cells.

    Each quadratic cell spans two nodal intervals ``[x_{2e}, x_{2e+2}]`` with
    local coordinate ``xi in [0, 1]`` and weights ``((1-xi)^2, 2*xi*(1-xi), xi^2)``.
    Weights are strictly nonnegative, form an exact partition of unity with
    exact linear completeness, and interpolate crisply at element and domain
    boundaries without ghost nodes. Because the one-dimensional second moment
    ``D(xi) = 2 * xi * (1 - xi) * h^2`` vanishes at every interior element
    boundary node ``x_{2e}``, ``apic_compatible`` is ``False``.
    """

    capabilities: SplatAssignmentCapabilities = eqx.field(static=True)
    assignment_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        capabilities = SplatAssignmentCapabilities(
            partition_of_unity=True,
            nonnegative_weights=True,
            local_support=True,
            polynomial_reproduction_order=1,
            maximum_explicit_derivative_order=1,
            supports_nonuniform=False,
            supports_mixed_entities=False,
            apic_compatible=False,
            maximum_support_radius_cells=1.0,
        )
        self.capabilities = capabilities
        self.assignment_id = canonical_fingerprint(
            {
                "kind": "quadratic-bernstein-basis",
                "capabilities": capabilities.capability_id,
            }
        )

    def continuity_orders(self, dimension: int, /) -> tuple[int, ...]:
        """Per-axis inter-element continuity order (C^0)."""
        dimension_ = int(dimension)
        if dimension_ <= 0:
            raise ValueError("Splat assignment dimension must be positive.")
        return (0,) * dimension_

    def route_width(self, dimension: int, /) -> int:
        dimension_ = int(dimension)
        if dimension_ <= 0:
            raise ValueError("Splat assignment dimension must be positive.")
        return 3**dimension_

    def validate(
        self,
        layout: TensorEntityLayout | TensorIndexLayout,
        axes: tuple[StructuredAxis, ...],
        /,
    ) -> None:
        if len(axes) != len(layout.shape):
            raise ValueError("Assignment axes must match the target layout dimension.")
        if tuple(layout.axis_entities) != ("point",) * len(axes):
            raise ValueError(
                "QuadraticBernsteinBasis requires a nodal ('point') target layout on every axis."
            )
        for coordinates, axis in zip(layout.coordinates_by_axis, axes, strict=True):
            bounds = (
                float(np.asarray(axis.bounds)[0]),
                float(np.asarray(axis.bounds)[1]),
            )
            spacing = _uniform_spacing(coordinates, bounds, axis.periodic)
            if axis.periodic:
                if coordinates.size < 4 or coordinates.size % 2 != 0:
                    raise ValueError(
                        "Periodic QuadraticBernsteinBasis requires an even number of "
                        f"at least 4 nodes per axis (got {coordinates.size})."
                    )
            else:
                if coordinates.size < 3 or coordinates.size % 2 != 1:
                    raise ValueError(
                        "Non-periodic QuadraticBernsteinBasis requires an odd number of "
                        f"at least 3 nodes per axis (got {coordinates.size})."
                    )
                _validate_endpoint_alignment(
                    coordinates, bounds, spacing, "QuadraticBernsteinBasis"
                )

    def validate_input(
        self, assignment_input: object, source_count: int, dimension: int, /
    ) -> None:
        del source_count, dimension
        if assignment_input is not None:
            raise ValueError("QuadraticBernsteinBasis accepts no domain input.")

    def update_input(
        self,
        position: Array,
        deformation_gradient: Array,
        committed_input: object,
        /,
    ) -> object:
        del position, deformation_gradient, committed_input
        return None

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
        stencils = tuple(
            _quadratic_bernstein_axis_stencil(
                coordinates,
                bounds,
                axis.periodic,
                position[:, index],
                active,
            )
            for index, (coordinates, bounds, axis) in enumerate(
                zip(layout.coordinates_by_axis, axis_bounds, axes, strict=True)
            )
        )
        return _tensor_product_state(stencils, layout.shape, active)


__all__ = [
    "BoundaryModifiedBSplineBasis",
    "QuadraticBernsteinBasis",
    "TensorBSplineSplatAssignment",
    "cardinal_bspline_periodic_symbol",
]
