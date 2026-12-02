#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Sequence
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import positive_integer
from ...linalg import (
    AbstractLinearOperator,
    ArraySpace,
    DiagonalPairing,
    OperatorCapabilities,
    OperatorProperties,
)
from ...typing import checked, parse
from .._spaces import DiscreteFieldSpace
from .._tensor_support import PreparedTensorGrid
from ._certification import FDStabilityReport
from ._coefficients import StencilCoefficientPlan
from ._operators import PreparedStencilOperator
from ._request import DerivativeRequest
from ._stencil import (
    BoundaryStencilSet,
    LinearStencil,
    StencilFootprint,
    StencilRowKind,
)


SBPInteriorOrder: TypeAlias = Literal[2, 4, 6, 8]
SATConditionKind: TypeAlias = Literal["none", "dirichlet", "neumann", "robin"]
SATInterfaceFlux: TypeAlias = Literal["central", "upwind"]
SBPNormKind: TypeAlias = Literal["diagonal-closure", "periodic-uniform"]
SBPNormLayout: TypeAlias = Literal["grid", "rows"]


_NORM_BOUNDARY_WEIGHTS = {
    2: (1.0 / 2.0,),
    4: (17.0 / 48.0, 59.0 / 48.0, 43.0 / 48.0, 49.0 / 48.0),
    6: (
        13649.0 / 43200.0,
        12013.0 / 8640.0,
        2711.0 / 4320.0,
        5359.0 / 4320.0,
        7877.0 / 8640.0,
        43801.0 / 43200.0,
    ),
    8: (
        1498139.0 / 5080320.0,
        1107307.0 / 725760.0,
        20761.0 / 80640.0,
        1304999.0 / 725760.0,
        299527.0 / 725760.0,
        103097.0 / 80640.0,
        670091.0 / 725760.0,
        5127739.0 / 5080320.0,
    ),
}

_INTERIOR_FIRST_DERIVATIVE = {
    2: (-1.0 / 2.0, 0.0, 1.0 / 2.0),
    4: (1.0 / 12.0, -2.0 / 3.0, 0.0, 2.0 / 3.0, -1.0 / 12.0),
    6: (
        -1.0 / 60.0,
        3.0 / 20.0,
        -3.0 / 4.0,
        0.0,
        3.0 / 4.0,
        -3.0 / 20.0,
        1.0 / 60.0,
    ),
    8: (
        1.0 / 280.0,
        -4.0 / 105.0,
        1.0 / 5.0,
        -4.0 / 5.0,
        0.0,
        4.0 / 5.0,
        -1.0 / 5.0,
        4.0 / 105.0,
        -1.0 / 280.0,
    ),
}


class SBPFamily(StrictModule, NonTrainableState):
    """One diagonal-norm first-derivative family with verified construction data."""

    interior_order: SBPInteriorOrder = eqx.field(static=True)
    closure_order: int = eqx.field(static=True)
    boundary_width: int = eqx.field(static=True)
    norm_boundary_weights: tuple[float, ...] = eqx.field(static=True)
    family_id: str = eqx.field(static=True)

    def __init__(self, interior_order: SBPInteriorOrder, /) -> None:
        order = parse(int(interior_order), SBPInteriorOrder, "interior_order")
        norm = _NORM_BOUNDARY_WEIGHTS[order]
        self.interior_order = order
        self.closure_order = order // 2
        self.boundary_width = len(norm)
        self.norm_boundary_weights = norm
        self.family_id = canonical_fingerprint(
            {
                "kind": "diagonal-norm-sbp-family",
                "interior_order": order,
                "closure_order": order // 2,
                "norm_boundary_weights": list(norm),
            }
        )


def _sparse_sbp_identity_residual(
    indices: np.ndarray,
    weights: np.ndarray,
    valid: np.ndarray,
    norm: np.ndarray,
    boundary: np.ndarray,
    /,
) -> float:
    """Audit every supported coefficient and its transpose, including diagonals."""
    count = norm.size
    rows = np.broadcast_to(np.arange(count, dtype=np.int64)[:, None], indices.shape)[
        valid
    ]
    columns = indices[valid].astype(np.int64)
    keys = rows * count + columns
    permutation = np.argsort(keys)
    keys = keys[permutation]
    values = (norm[rows] * weights[valid])[permutation]
    reverse_keys = columns[permutation] * count + rows[permutation]
    locations = np.searchsorted(keys, reverse_keys)
    safe_locations = np.minimum(locations, keys.size - 1)
    reverse = np.where(
        (locations < keys.size) & (keys[safe_locations] == reverse_keys),
        values[safe_locations],
        0.0,
    )
    defect = values + reverse
    diagonal = rows[permutation] == columns[permutation]
    defect[diagonal] -= boundary[rows[permutation][diagonal]]
    # A missing diagonal with nonzero boundary must also fail certification.
    represented_diagonal = np.zeros(count, dtype=np.bool_)
    represented_diagonal[rows[permutation][diagonal]] = True
    return float(
        max(
            np.max(np.abs(defect)),
            np.max(np.abs(boundary[~represented_diagonal]), initial=0.0),
        )
    )


def _normalized_sbp_rows(
    family: SBPFamily,
    count: int,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    order = family.interior_order
    half_order = order // 2
    boundary_width = family.boundary_width
    minimum_count = 2 * boundary_width + 2 * half_order + 1
    if count < minimum_count:
        raise ValueError(f"SBP order {order} requires at least {minimum_count} nodes.")
    norm = np.ones((count,), dtype=np.float64)
    boundary_norm = np.asarray(family.norm_boundary_weights, dtype=np.float64)
    norm[:boundary_width] = boundary_norm
    norm[-boundary_width:] = boundary_norm[::-1]
    interior = np.asarray(_INTERIOR_FIRST_DERIVATIVE[order], dtype=np.float64)
    closure_extent = boundary_width + half_order
    closure = np.zeros((boundary_width, closure_extent), dtype=np.float64)
    for row in range(boundary_width, closure_extent):
        for column in range(max(0, row - half_order), boundary_width):
            closure[column, row] = -interior[column - row + half_order]
    closure[0, 0] = -0.5
    pairs = tuple(
        (left, right)
        for left in range(boundary_width)
        for right in range(left + 1, boundary_width)
    )
    if pairs:
        equations = []
        targets = []
        # Preserve the historical full-row dot reduction without a dense operator.
        coordinates = np.arange(count, dtype=np.float64)
        known_row = np.zeros(count, dtype=np.float64)
        for row in range(boundary_width):
            known_row[:closure_extent] = closure[row]
            for degree in range(family.closure_order + 1):
                monomial = coordinates**degree
                known = float(known_row @ monomial)
                target = norm[row] * (
                    0.0 if degree == 0 else degree * coordinates[row] ** (degree - 1)
                )
                equations.append(
                    [
                        monomial[right]
                        if row == left
                        else -monomial[left]
                        if row == right
                        else 0.0
                        for left, right in pairs
                    ]
                )
                targets.append(target - known)
        system = np.asarray(equations, dtype=np.float64)
        right_hand_side = np.asarray(targets, dtype=np.float64)
        solution, _, _, _ = np.linalg.lstsq(system, right_hand_side, rcond=None)
        residual = np.max(np.abs(system @ solution - right_hand_side))
        if residual > 5e-10:
            raise RuntimeError(
                "SBP boundary closure construction failed its constraints."
            )
        for value, (left, right) in zip(solution, pairs, strict=True):
            closure[left, right] = value
            closure[right, left] = -value
    capacity = max(closure_extent, order)
    indices = np.zeros((count, capacity), dtype=np.int32)
    weights = np.full((count, capacity), np.nan, dtype=np.float64)
    valid = np.zeros((count, capacity), dtype=np.bool_)
    maximum_width = 0
    for row in range(count):
        if row < boundary_width:
            columns = np.arange(closure_extent, dtype=np.int32)
            values = closure[row] / norm[row]
        elif row >= count - boundary_width:
            columns = np.arange(count - closure_extent, count, dtype=np.int32)
            values = -closure[count - 1 - row, ::-1] / norm[row]
        else:
            columns = np.arange(row - half_order, row + half_order + 1, dtype=np.int32)
            values = interior
        active = np.abs(values) > 5e-14
        width = np.count_nonzero(active)
        maximum_width = max(maximum_width, width)
        indices[row, :width] = columns[active]
        weights[row, :width] = values[active]
        valid[row, :width] = True
    indices = indices[:, :maximum_width].copy()
    weights = weights[:, :maximum_width].copy()
    valid = valid[:, :maximum_width].copy()
    boundary = np.zeros(count, dtype=np.float64)
    boundary[0], boundary[-1] = -1.0, 1.0
    if _sparse_sbp_identity_residual(indices, weights, valid, norm, boundary) > 5e-12:
        raise RuntimeError("Constructed SBP derivative violates its norm identity.")
    return indices, weights, valid, norm


def _normalized_periodic_sbp_rows(
    family: SBPFamily,
    count: int,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    order = family.interior_order
    half_order = order // 2
    minimum_count = 2 * half_order + 1
    if count < minimum_count:
        raise ValueError(
            f"Periodic SBP order {order} requires at least {minimum_count} nodes."
        )
    relative = np.arange(-half_order, half_order + 1, dtype=np.int32)
    coefficients = np.asarray(_INTERIOR_FIRST_DERIVATIVE[order], dtype=np.float64)
    indices = (np.arange(count, dtype=np.int32)[:, None] + relative) % count
    weights = np.broadcast_to(coefficients, indices.shape).copy()
    valid = np.ones(indices.shape, dtype=np.bool_)
    norm = np.ones(count, dtype=np.float64)
    boundary = np.zeros(count, dtype=np.float64)
    if _sparse_sbp_identity_residual(indices, weights, valid, norm, boundary) > 5e-14:
        raise RuntimeError("Periodic SBP derivative is not skew-symmetric.")
    return indices, weights, valid, norm


def _tensor_norm_weights(
    grid: PreparedTensorGrid,
    axis_index: int,
    axis_norm: Array,
    /,
) -> Array:
    entities = grid.primary_entity_layout.axis_entities
    result = jnp.ones(grid.shape)
    for index, (structured_axis, entity) in enumerate(
        zip(grid.structured_axes, entities, strict=True)
    ):
        weights = axis_norm if index == axis_index else structured_axis.measure(entity)
        reshape = [1] * len(grid.shape)
        reshape[index] = weights.size
        result = result * weights.reshape(reshape)
    return result


class SBPDerivativePlan(StrictModule, NonTrainableState):
    """Preparation contract for one tensor-axis diagonal-norm SBP derivative."""

    grid: PreparedTensorGrid
    axis: str = eqx.field(static=True)
    family: SBPFamily
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        grid: PreparedTensorGrid,
        axis: str,
        /,
        *,
        interior_order: SBPInteriorOrder = 2,
    ) -> None:
        axis_ = str(axis)
        if axis_ not in grid.axis_names:
            raise ValueError("SBP axis must belong to the prepared tensor grid.")
        axis_index = grid.axis_names.index(axis_)
        structured_axis = grid.structured_axes[axis_index]
        if structured_axis.primary_entity != "point":
            raise ValueError("SBP derivatives require a point-primary axis.")
        family = SBPFamily(interior_order)
        self.grid = grid
        self.axis = axis_
        self.family = family
        self.plan_id = canonical_fingerprint(
            {
                "kind": "sbp-derivative-plan",
                "grid": grid.prepared_id,
                "axis": axis_,
                "family": family.family_id,
                "periodic": bool(structured_axis.periodic),
            }
        )

    def prepare(self, /) -> "PreparedSBPOperator":
        return PreparedSBPOperator(self)


class CompatibleSBPSecondDerivative(AbstractLinearOperator):
    """Matrix-free compatible second derivative using the first-derivative norm."""

    source: ArraySpace  # ty: ignore[incompatible-mutable-override]
    target: ArraySpace  # ty: ignore[incompatible-mutable-override]

    first_operator: PreparedStencilOperator
    norm_weights: Array
    axis_index: int = eqx.field(static=True)
    coefficient: Array

    def __init__(
        self,
        first_derivative: "PreparedSBPOperator",
        /,
        *,
        coefficient: ArrayLike = 1.0,
    ) -> None:
        if not isinstance(first_derivative, PreparedSBPOperator):
            raise TypeError("first_derivative must be a PreparedSBPOperator.")
        coefficient_ = jnp.broadcast_to(
            jnp.asarray(coefficient, dtype=first_derivative.operator.source.dtype),
            first_derivative.grid.shape,
        )
        coefficient_ = eqx.error_if(
            coefficient_,
            jnp.any(~jnp.isfinite(coefficient_)) | jnp.any(coefficient_ <= 0.0),
            "Compatible SBP coefficient must be finite and positive.",
        )
        self.source = first_derivative.operator.source
        self.target = first_derivative.operator.target
        self.properties = OperatorProperties(evidence={})
        self.capabilities = OperatorCapabilities(
            transpose=True,
            adjoint=True,
            materialize=True,
            diagonal_assembly=False,
        )
        self.batch_shape = ()
        self.operator_id = canonical_fingerprint(
            {
                "kind": "compatible-sbp-second-derivative",
                "first_derivative": first_derivative.prepared_id,
                "coefficient_shape": list(coefficient_.shape),
            }
        )
        self.first_operator = first_derivative.operator
        self.norm_weights = first_derivative.norm_weights
        self.axis_index = first_derivative.axis_index
        self.coefficient = coefficient_

    def _boundary_flux(self, gradient: Array, /) -> Array:
        axis = self.axis_index
        flux = self.coefficient * gradient
        correction = jnp.zeros_like(flux)
        lower_index: list[slice | int] = [slice(None)] * flux.ndim
        upper_index: list[slice | int] = [slice(None)] * flux.ndim
        lower_index[axis] = 0
        upper_index[axis] = flux.shape[axis] - 1
        correction = correction.at[tuple(lower_index)].set(-flux[tuple(lower_index)])
        return correction.at[tuple(upper_index)].set(flux[tuple(upper_index)])

    def mv(self, vector: ArrayLike, /) -> Array:
        value = self.source.validate(jnp.asarray(vector))
        first = self.first_operator
        gradient = first.mv(value)
        weighted_gradient = self.norm_weights * self.coefficient * gradient
        volume = -first.transpose_mv(weighted_gradient)
        return (volume + self._boundary_flux(gradient)) / self.norm_weights

    def transpose_mv(self, vector: ArrayLike, /) -> Array:
        value = self.target.validate(jnp.asarray(vector))
        first = self.first_operator
        scaled = value / self.norm_weights
        derivative = first.mv(scaled)
        boundary = jnp.zeros_like(scaled)
        axis = self.axis_index
        lower_index: list[slice | int] = [slice(None)] * scaled.ndim
        upper_index: list[slice | int] = [slice(None)] * scaled.ndim
        lower_index[axis] = 0
        upper_index[axis] = scaled.shape[axis] - 1
        boundary = boundary.at[tuple(lower_index)].set(-scaled[tuple(lower_index)])
        boundary = boundary.at[tuple(upper_index)].set(scaled[tuple(upper_index)])
        covector = self.coefficient * (-self.norm_weights * derivative + boundary)
        return first.transpose_mv(covector)

    def adjoint_mv(self, vector: ArrayLike, /) -> Array:
        value = self.target.validate(jnp.asarray(vector))
        weighted = self.norm_weights * value
        transposed = self.transpose_mv(weighted)
        return transposed / self.norm_weights

    def _materialize(self, /) -> Array:
        if self.source.size * self.target.size > 4096**2:
            raise ValueError("SBP second-derivative materialization exceeds size budget.")
        identity = jnp.eye(self.source.size, dtype=self.source.dtype).reshape(
            (self.source.size,) + self.source.shape
        )
        columns = jax.vmap(self.mv)(identity).reshape((self.source.size, -1))
        return columns.T


class PreparedSBPOperator(StrictModule, NonTrainableState):
    """Prepared SBP first/second derivatives, norm, and algebraic evidence."""

    plan: SBPDerivativePlan
    grid: PreparedTensorGrid
    axis: str = eqx.field(static=True)
    axis_index: int = eqx.field(static=True)
    family: SBPFamily
    operator: PreparedStencilOperator
    second_derivative: CompatibleSBPSecondDerivative
    axis_norm_weights: Array
    norm_weights: Array
    boundary_diagonal: Array
    stability_report: FDStabilityReport
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(self, plan: SBPDerivativePlan, /) -> None:
        grid = plan.grid
        axis_index = grid.axis_names.index(plan.axis)
        structured_axis = grid.structured_axes[axis_index]
        nodes = np.asarray(structured_axis.point_coordinates, dtype=np.float64)
        spacing = np.diff(nodes)
        if not np.allclose(spacing, spacing[0], rtol=1e-10, atol=1e-12):
            raise ValueError("Diagonal-norm SBP derivatives require uniform spacing.")
        delta = float(spacing[0])
        periodic = bool(structured_axis.periodic)
        if periodic:
            indices, weights, valid, normalized_norm = _normalized_periodic_sbp_rows(
                plan.family, nodes.size
            )
        else:
            indices, weights, valid, normalized_norm = _normalized_sbp_rows(
                plan.family, nodes.size
            )
        weights /= delta
        axis_norm = jnp.asarray(delta * normalized_norm)
        row_plans = []
        row_kinds: list[StencilRowKind] = []
        if periodic:
            half_order = plan.family.interior_order // 2
            relative = np.arange(-half_order, half_order + 1, dtype=np.int32)
            coefficients = (
                np.asarray(_INTERIOR_FIRST_DERIVATIVE[plan.family.interior_order]) / delta
            )
            for row in range(nodes.size):
                row_plans.append(
                    StencilCoefficientPlan(
                        relative.astype("float64") * delta,
                        0.0,
                        1,
                        plan.family.interior_order,
                        weights=coefficients,
                        residual_tolerance=2e-7,
                    )
                )
                row_kinds.append("interior")
            footprint_lower = half_order
            footprint_upper = half_order
            closure_order = plan.family.interior_order
            boundary_kind = "periodic"
            boundary_diagonal = jnp.zeros((nodes.size,))
        else:
            active_rows = [indices[row, valid[row]] for row in range(nodes.size)]
            boundary_width = plan.family.boundary_width
            for row, active in enumerate(active_rows):
                row_accuracy = (
                    plan.family.closure_order
                    if row < boundary_width or row >= nodes.size - boundary_width
                    else plan.family.interior_order
                )
                row_weights = weights[row, valid[row]]
                row_plans.append(
                    StencilCoefficientPlan(
                        nodes[active],
                        nodes[row],
                        1,
                        row_accuracy,
                        weights=row_weights,
                        residual_tolerance=2e-7,
                    )
                )
                row_kinds.append(
                    "lower_closure"
                    if row < boundary_width
                    else "upper_closure"
                    if row >= nodes.size - boundary_width
                    else "interior"
                )
            footprint_lower = max(
                row - int(np.min(active)) for row, active in enumerate(active_rows)
            )
            footprint_upper = max(
                int(np.max(active)) - row for row, active in enumerate(active_rows)
            )
            closure_order = plan.family.closure_order
            boundary_kind = "one_sided"
            boundary_diagonal = jnp.zeros((nodes.size,)).at[0].set(-1.0).at[-1].set(1.0)
        request = DerivativeRequest(
            f"sbp_d_{plan.axis}_{plan.family.interior_order}",
            grid,
            plan.axis,
            derivative_order=1,
            accuracy_order=plan.family.interior_order,
            boundary=boundary_kind,
        )
        lower = [0] * len(grid.shape)
        upper = [0] * len(grid.shape)
        lower[axis_index] = footprint_lower
        upper[axis_index] = footprint_upper
        stencil = LinearStencil(
            request,
            axis_index,
            indices,
            weights,
            row_plans,
            StencilFootprint(grid.axis_names, lower, upper),
            valid=valid,
            row_kinds=row_kinds,
        )
        stencil_set = BoundaryStencilSet(
            stencil,
            kind=boundary_kind,
            interior_accuracy_order=plan.family.interior_order,
            closure_accuracy_order=closure_order,
        )
        norm = _tensor_norm_weights(grid, axis_index, axis_norm)
        base_field = grid.field_space("sbp_state")
        if not isinstance(base_field.vector_space, ArraySpace):
            raise TypeError("SBP tensor grid requires an ArraySpace field.")
        vector_space = ArraySpace(
            grid.shape,
            dtype=base_field.vector_space.dtype,
            pairing=DiagonalPairing(norm),
        )
        field = DiscreteFieldSpace(
            "sbp_state",
            base_field.support_id,
            base_field.layout,
            vector_space,
            representation=base_field.representation,
            conformity=base_field.conformity,
        )
        operator = PreparedStencilOperator(stencil_set, field, field)
        residual = _sparse_sbp_identity_residual(
            indices,
            weights,
            valid,
            delta * normalized_norm,
            np.asarray(boundary_diagonal),
        )
        prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-sbp-operator",
                "plan": plan.plan_id,
                "operator": operator.operator_id,
                "periodic": periodic,
            }
        )
        self.plan = plan
        self.grid = grid
        self.axis = plan.axis
        self.axis_index = axis_index
        self.family = plan.family
        self.operator = operator
        self.axis_norm_weights = axis_norm
        self.norm_weights = norm
        self.boundary_diagonal = boundary_diagonal
        self.stability_report = FDStabilityReport(
            "sbp_norm_identity",
            residual=residual,
            tolerance=5e-11,
            assumptions=(
                "uniform point-primary axis",
                "diagonal positive norm",
                "periodic skew derivative" if periodic else "bounded SBP closure",
            ),
            evidence="algebraic",
            subject_id=prepared_id,
        )
        self.prepared_id = prepared_id
        self.second_derivative = CompatibleSBPSecondDerivative(self)

    def identity_residual(self, /) -> Array:
        if len(self.grid.shape) != 1:
            raise ValueError(
                "Explicit SBP identity residual is a one-dimensional diagnostic."
            )
        matrix = self.operator._materialize()
        norm = jnp.diag(self.axis_norm_weights)
        return norm @ matrix + matrix.T @ norm - jnp.diag(self.boundary_diagonal)


# A degree counts as integrated exactly when its relative moment defect on the
# reference grid is below this; the first inexact degree of every declared
# family defects by more than 1e-9 there, and exact degrees by rounding only.
_NORM_EXACTNESS_TOLERANCE = 1.0e-12


def _norm_exact_degree(weights: np.ndarray, length: float, /) -> int:
    """Largest `k` with `sum_i w_i x_i^j = int_0^length x^j dx` for all `j <= k`.

    `weights` sit on the unit-spaced nodes `x_i = i`. Coordinates are scaled to
    `[0, 1]`, where the relative moment defect is scale invariant.
    """
    unit = np.arange(weights.size, dtype=np.float64) / length
    scaled = weights / length
    degree = -1
    while degree + 1 < 2 * weights.size:
        power = degree + 1
        defect = abs(float(scaled @ unit**power) * (power + 1) - 1.0)
        if defect > _NORM_EXACTNESS_TOLERANCE:
            break
        degree = power
    if degree < 0:
        raise ValueError("The SBP norm does not integrate constants exactly.")
    return degree


@final
class SBPClosureEvidence(StrictModule, NonTrainableState):
    """Declared closure accuracy and derived norm exactness of one SBP axis.

    `interior_order` and `closure_order` are the declared accuracies of the
    interior and boundary-closure derivative rows (equal on periodic axes).
    `norm_exact_degree` is the largest polynomial degree the diagonal norm
    integrates exactly, derived from the family's norm coefficients on its
    smallest admissible unit-spaced grid: interior weights are one there and the
    two closure blocks do not overlap, so exactness is a property of the
    closure coefficients alone (on fine grids the defect of the first inexact
    degree decays like a high power of the spacing and is numerically
    invisible). A periodic uniform norm integrates only constants among
    non-periodic polynomials. `minimum_weight` is the smallest physical norm
    weight on the prepared axis.
    """

    axis: str = eqx.field(static=True)
    interior_order: int = eqx.field(static=True)
    closure_order: int = eqx.field(static=True)
    norm_kind: SBPNormKind = eqx.field(static=True)
    norm_exact_degree: int = eqx.field(static=True)
    minimum_weight: float = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)

    @checked
    def __init__(self, derivative: PreparedSBPOperator, /) -> None:
        family = derivative.family
        norm_kind: SBPNormKind
        if derivative.grid.structured_axes[derivative.axis_index].periodic:
            norm_kind = "periodic-uniform"
            count = family.interior_order + 1
            _, _, _, reference = _normalized_periodic_sbp_rows(family, count)
            exact_degree = _norm_exact_degree(reference, float(count))
            closure_order = family.interior_order
        else:
            norm_kind = "diagonal-closure"
            count = 2 * family.boundary_width + family.interior_order + 1
            _, _, _, reference = _normalized_sbp_rows(family, count)
            exact_degree = _norm_exact_degree(reference, float(count - 1))
            closure_order = family.closure_order
        minimum = float(np.min(np.asarray(derivative.axis_norm_weights)))
        self.axis = derivative.axis
        self.interior_order = family.interior_order
        self.closure_order = closure_order
        self.norm_kind = norm_kind
        self.norm_exact_degree = exact_degree
        self.minimum_weight = minimum
        self.evidence_id = canonical_fingerprint(
            {
                "kind": "sbp-closure-evidence",
                "operator": derivative.prepared_id,
                "interior_order": family.interior_order,
                "closure_order": closure_order,
                "norm_kind": norm_kind,
                "norm_exact_degree": exact_degree,
                "minimum_weight": minimum,
            }
        )


@final
class SBPGridNorm(StrictModule, NonTrainableState):
    """Tensor-product diagonal SBP norm `H = H_1 (x) ... (x) H_d` of one grid.

    Declared by one prepared SBP derivative per grid axis, in grid-axis order;
    `axis_weights` are their physical one-dimensional norm diagonals, `weights`
    the grid-shaped diagonal of `H`, and `evidence` the per-axis closure
    evidence. Every `D_a (x) I` is summation-by-parts with respect to `H`.
    """

    grid_id: str = eqx.field(static=True)
    shape: tuple[int, ...] = eqx.field(static=True)
    axis_weights: tuple[Array, ...]
    weights: Array
    evidence: tuple[SBPClosureEvidence, ...]
    norm_id: str = eqx.field(static=True)

    def __init__(self, derivatives: Sequence[PreparedSBPOperator], /) -> None:
        operators = tuple(derivatives)
        if not operators or not all(
            isinstance(operator, PreparedSBPOperator) for operator in operators
        ):
            raise TypeError("derivatives must contain PreparedSBPOperator values.")
        grid = operators[0].grid
        if any(operator.grid.prepared_id != grid.prepared_id for operator in operators):
            raise ValueError("SBP norm derivatives must share one prepared grid.")
        if tuple(operator.axis_index for operator in operators) != tuple(
            range(len(grid.shape))
        ):
            raise ValueError(
                "An SBP grid norm needs one SBP derivative per grid axis, in "
                "grid-axis order."
            )
        axis_weights = tuple(
            np.asarray(operator.axis_norm_weights, dtype=np.float64)
            for operator in operators
        )
        weights = axis_weights[0]
        for factor in axis_weights[1:]:
            weights = np.multiply.outer(weights, factor)
        evidence = tuple(SBPClosureEvidence(operator) for operator in operators)
        self.grid_id = grid.prepared_id
        self.shape = grid.shape
        self.axis_weights = tuple(jnp.asarray(factor) for factor in axis_weights)
        self.weights = jnp.asarray(weights)
        self.evidence = evidence
        self.norm_id = canonical_fingerprint(
            {
                "kind": "sbp-grid-norm",
                "grid": grid.prepared_id,
                "derivatives": [operator.prepared_id for operator in operators],
            }
        )

    def pairing(
        self,
        component_shape: tuple[int, ...] = (),
        /,
        *,
        layout: SBPNormLayout = "grid",
        dtype: DTypeLike = jnp.float64,
    ) -> DiagonalPairing:
        """`H` as a diagonal Riesz pairing on nodal coefficients.

        `layout="grid"` pairs arrays of shape `grid.shape + component_shape`;
        `layout="rows"` pairs the flat node-row layout `(nodes,) +
        component_shape` of `PreparedFiniteDifferenceDiscretization.flatten`
        (row-major node order). Components are paired independently.
        """
        layout = parse(layout, SBPNormLayout, "layout")
        components = tuple(
            positive_integer(size, "component_shape") for size in component_shape
        )
        match layout:
            case "grid":
                nodal = self.weights
            case "rows":
                nodal = self.weights.reshape((-1,))
            case _:
                assert_never(layout)
        weights = jnp.broadcast_to(
            nodal.reshape(nodal.shape + (1,) * len(components)),
            nodal.shape + components,
        ).astype(dtype)
        return DiagonalPairing(
            weights,
            pairing_id=canonical_fingerprint(
                {
                    "kind": "sbp-grid-norm-pairing",
                    "norm": self.norm_id,
                    "layout": layout,
                    "components": list(components),
                    "dtype": jnp.dtype(dtype).str,
                }
            ),
        )


class SATBoundaryPlan(StrictModule, NonTrainableState):
    """Explicit SAT residual and penalty realization for one SBP axis."""

    sbp: PreparedSBPOperator
    lower_kind: SATConditionKind = eqx.field(static=True)
    upper_kind: SATConditionKind = eqx.field(static=True)
    lower_alpha: float = eqx.field(static=True)
    lower_beta: float = eqx.field(static=True)
    upper_alpha: float = eqx.field(static=True)
    upper_beta: float = eqx.field(static=True)
    lower_penalty: float = eqx.field(static=True)
    upper_penalty: float = eqx.field(static=True)
    stability_report: FDStabilityReport
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        sbp: PreparedSBPOperator,
        lower_kind: SATConditionKind,
        upper_kind: SATConditionKind,
        /,
        *,
        lower_alpha: float = 1.0,
        lower_beta: float = 1.0,
        upper_alpha: float = 1.0,
        upper_beta: float = 1.0,
        lower_penalty: float = 0.0,
        upper_penalty: float = 0.0,
        stability_report: FDStabilityReport | None = None,
    ) -> None:
        lower_kind = parse(lower_kind, SATConditionKind, "lower_kind")
        upper_kind = parse(upper_kind, SATConditionKind, "upper_kind")
        coefficients = tuple(
            float(value) for value in (lower_alpha, lower_beta, upper_alpha, upper_beta)
        )
        penalties = (float(lower_penalty), float(upper_penalty))
        if any(not np.isfinite(value) for value in coefficients + penalties):
            raise ValueError("SAT coefficients and penalties must be finite.")
        identifier = canonical_fingerprint(
            {
                "kind": "sat-boundary-plan",
                "sbp": sbp.prepared_id,
                "conditions": [lower_kind, upper_kind],
                "coefficients": list(coefficients),
                "penalties": list(penalties),
            }
        )
        self.sbp = sbp
        self.lower_kind = lower_kind
        self.upper_kind = upper_kind
        self.lower_alpha = coefficients[0]
        self.lower_beta = coefficients[1]
        self.upper_alpha = coefficients[2]
        self.upper_beta = coefficients[3]
        self.lower_penalty = penalties[0]
        self.upper_penalty = penalties[1]
        self.stability_report = (
            FDStabilityReport(
                "sat_stability",
                residual=None,
                tolerance=1e-12,
                assumptions=("user-supplied SAT penalties",),
                evidence="unknown",
                subject_id=identifier,
            )
            if stability_report is None
            else stability_report
        )
        self.plan_id = identifier

    @classmethod
    def advection_inflow(
        cls,
        sbp: PreparedSBPOperator,
        speed: float,
        /,
    ) -> "SATBoundaryPlan":
        speed_ = float(speed)
        if not np.isfinite(speed_) or speed_ == 0.0:
            raise ValueError("Advection inflow SAT requires finite nonzero speed.")
        identifier = canonical_fingerprint(
            {
                "kind": "advection-inflow-sat",
                "sbp": sbp.prepared_id,
                "speed": speed_,
            }
        )
        report = FDStabilityReport(
            "linear_advection_energy",
            residual=0.0,
            tolerance=1e-12,
            assumptions=("constant scalar speed", "homogeneous inflow data"),
            evidence="analytic",
            subject_id=identifier,
        )
        return cls(
            sbp,
            "dirichlet" if speed_ > 0.0 else "none",
            "none" if speed_ > 0.0 else "dirichlet",
            lower_penalty=-speed_ if speed_ > 0.0 else 0.0,
            upper_penalty=speed_ if speed_ < 0.0 else 0.0,
            stability_report=report,
        )

    def _residual(
        self,
        kind: SATConditionKind,
        state: Array,
        derivative: Array,
        target: ArrayLike,
        side: Literal["lower", "upper"],
        /,
    ) -> Array:
        axis = self.sbp.axis_index
        index = 0 if side == "lower" else state.shape[axis] - 1
        state_trace = jnp.take(state, index, axis=axis)
        derivative_trace = jnp.take(derivative, index, axis=axis)
        alpha = self.lower_alpha if side == "lower" else self.upper_alpha
        beta = self.lower_beta if side == "lower" else self.upper_beta
        if kind == "none":
            return jnp.zeros_like(state_trace)
        if kind == "dirichlet":
            return alpha * state_trace - jnp.asarray(target)
        if kind == "neumann":
            return beta * derivative_trace - jnp.asarray(target)
        return alpha * state_trace + beta * derivative_trace - jnp.asarray(target)

    def correction(
        self,
        state: ArrayLike,
        lower_target: ArrayLike = 0.0,
        upper_target: ArrayLike = 0.0,
        /,
    ) -> Array:
        value = self.sbp.operator.source.validate(jnp.asarray(state))
        derivative = self.sbp.operator.mv(value)
        lower_residual = self._residual(
            self.lower_kind,
            value,
            derivative,
            lower_target,
            "lower",
        )
        upper_residual = self._residual(
            self.upper_kind,
            value,
            derivative,
            upper_target,
            "upper",
        )
        correction = jnp.zeros_like(value)
        lower_index: list[slice | int] = [slice(None)] * value.ndim
        upper_index: list[slice | int] = [slice(None)] * value.ndim
        lower_index[self.sbp.axis_index] = 0
        upper_index[self.sbp.axis_index] = value.shape[self.sbp.axis_index] - 1
        correction = correction.at[tuple(lower_index)].set(
            self.lower_penalty * lower_residual
        )
        correction = correction.at[tuple(upper_index)].set(
            self.upper_penalty * upper_residual
        )
        return correction / self.sbp.norm_weights


class SATInterfacePlan(StrictModule, NonTrainableState):
    """Conforming scalar-advection SAT coupling between two SBP blocks."""

    left: PreparedSBPOperator
    right: PreparedSBPOperator
    speed: float = eqx.field(static=True)
    flux: SATInterfaceFlux = eqx.field(static=True)
    stability_report: FDStabilityReport
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        left: PreparedSBPOperator,
        right: PreparedSBPOperator,
        speed: float,
        /,
        *,
        flux: SATInterfaceFlux = "central",
    ) -> None:
        if not isinstance(left, PreparedSBPOperator) or not isinstance(
            right, PreparedSBPOperator
        ):
            raise TypeError("SAT interface requires two prepared SBP operators.")
        speed_ = float(speed)
        if not np.isfinite(speed_) or speed_ == 0.0:
            raise ValueError("SAT interface speed is invalid.")
        flux = parse(flux, SATInterfaceFlux, "flux")
        left_trace_shape = (
            left.grid.shape[: left.axis_index] + left.grid.shape[left.axis_index + 1 :]
        )
        right_trace_shape = (
            right.grid.shape[: right.axis_index]
            + right.grid.shape[right.axis_index + 1 :]
        )
        if left_trace_shape != right_trace_shape:
            raise ValueError("Conforming SAT interface trace shapes must agree.")
        identifier = canonical_fingerprint(
            {
                "kind": "sat-interface-plan",
                "left": left.prepared_id,
                "right": right.prepared_id,
                "speed": speed_,
                "flux": flux,
            }
        )
        self.left = left
        self.right = right
        self.speed = speed_
        self.flux = flux
        self.stability_report = FDStabilityReport(
            "sat_interface_energy",
            residual=0.0,
            tolerance=1e-12,
            assumptions=("conforming traces", "constant scalar advection speed"),
            evidence="analytic",
            subject_id=identifier,
        )
        self.plan_id = identifier

    def corrections(
        self,
        left_state: ArrayLike,
        right_state: ArrayLike,
        /,
    ) -> tuple[Array, Array]:
        left = self.left.operator.source.validate(jnp.asarray(left_state))
        right = self.right.operator.source.validate(jnp.asarray(right_state))
        left_trace = jnp.take(
            left,
            left.shape[self.left.axis_index] - 1,
            axis=self.left.axis_index,
        )
        right_trace = jnp.take(right, 0, axis=self.right.axis_index)
        numerical_flux = (
            0.5 * self.speed * (left_trace + right_trace)
            if self.flux == "central"
            else self.speed * left_trace
            if self.speed > 0.0
            else self.speed * right_trace
        )
        left_residual = self.speed * left_trace - numerical_flux
        right_residual = numerical_flux - self.speed * right_trace
        left_correction = jnp.zeros_like(left)
        right_correction = jnp.zeros_like(right)
        left_index: list[slice | int] = [slice(None)] * left.ndim
        right_index: list[slice | int] = [slice(None)] * right.ndim
        left_index[self.left.axis_index] = left.shape[self.left.axis_index] - 1
        right_index[self.right.axis_index] = 0
        left_correction = left_correction.at[tuple(left_index)].set(left_residual)
        right_correction = right_correction.at[tuple(right_index)].set(right_residual)
        return (
            left_correction / self.left.norm_weights,
            right_correction / self.right.norm_weights,
        )


__all__ = [
    "CompatibleSBPSecondDerivative",
    "PreparedSBPOperator",
    "SATBoundaryPlan",
    "SATConditionKind",
    "SATInterfaceFlux",
    "SATInterfacePlan",
    "SBPDerivativePlan",
    "SBPFamily",
    "SBPClosureEvidence",
    "SBPGridNorm",
    "SBPInteriorOrder",
    "SBPNormKind",
    "SBPNormLayout",
]
