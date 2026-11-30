#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import cast, Protocol, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ...discretization._cell_complex import (
    IntervalConnectivity,
    PolygonalConnectivity,
    PolyhedralConnectivity,
    TetrahedralConnectivity,
)
from ...discretization._cell_geometry import (
    PerCellRestrictedCellGeometryElement,
    ScalarCoordinateElement,
)
from ...discretization._cell_geometry_validity import cell_jacobian_inverse_and_measure
from ...discretization._cell_mesh import SimplicialConnectivity
from ...discretization._hexahedral import HexahedralConnectivity
from ...discretization._local_variational import (
    AbstractPreparedLocalDiscretization,
    LocalMetricResult,
    LocalReferenceActions,
)
from ...discretization.fem import (
    FiniteElementDiscretization,
    FiniteElementRuntimeData,
    IntegrationDomain,
)
from ...discretization.fem._boundary import tensor_local_face
from ...discretization.fem._embedded import EmbeddedQuadrature
from ...discretization.fem._high_order import SumFactorizationPlan
from ...discretization.fem._reference_operator import (
    FiniteElementFacetReference,
    PreparedFiniteElementReference,
)
from ...discretization.fem._sbp import MappedTensorMetrics
from ...linalg import DualSpace
from ...sparse import RelationAccumulation, scatter_local as _scatter_local
from ...variational import FunctionalContext, LocalFieldJet, LocalGeometry
from .._finite_element_variational import (
    _action_domain,
    _action_output_fields,
    _interval_rule,
    _reference_rule_data,
    _triangle_rule,
    BoundaryLoadAction,
    CellBilinearAction,
    CellEnergyAction,
    CellResidualAction,
    DiffusionAction,
    ExteriorFacetAction,
    FiniteElementAction,
    FiniteElementExecutionContext,
    FiniteElementForm,
    InteriorFacetAction,
    LinearElasticityKernel,
    LocalFunctionalAction,
    MassAction,
    PairwiseVolumeFluxAction,
    PreparedOperatorAction,
    SIPGFacetAction,
    SourceAction,
    TensorDiffusionAction,
)
from .._variational import VariationalCoefficient
from ._exterior_nitsche import (
    execute_exterior_nitsche_residual,
    execute_ghost_penalty_residual,
    ExteriorNitscheAction,
    GhostPenaltyFacetAction,
)
from ._ir import LocalActionIR
from ._kernels import KernelTable
from ._operators import (
    FacetJet,
    FiniteElementFacetMetricData,
    FiniteElementMetricData,
)
from ._volumetric import _SupportBoundLocalDensity, FBarHyperelasticKernel
from ._worksets import CompiledWorkset, WorksetProgram


# Mortar flux kernel: (owner, neighbor, points, weights, normal, context) -> flux or side fluxes.
_MortarFluxKernel: TypeAlias = Callable[
    [Array, Array, Array, Array, Array, FiniteElementExecutionContext],
    ArrayLike | tuple[ArrayLike, ArrayLike],
]


class _LocalEnergy(Protocol):
    def __call__(self, *coefficients: Array) -> Array: ...


# Cell functional problem: (energy, local inputs, DOF routes, DOF orientations, input index).
_CellFunctionalProblem: TypeAlias = tuple[
    _LocalEnergy,
    tuple[Array, ...],
    tuple[Array, ...],
    tuple[Array, ...],
    dict[str, int],
]

# Prepared facet side: (facet, DOF routes, DOF orientations, point permutations,
# canonical trace or None, canonical points, canonical weights, canonical normals).
_PreparedFacetSide: TypeAlias = tuple[
    FiniteElementFacetReference,
    Array,
    Array,
    Array,
    Array | None,
    Array,
    Array,
    Array,
]

# Functional evaluation: (total value, per-term values, residual or None).
_FunctionalEvaluation: TypeAlias = tuple[
    Array, tuple[Array, ...], Array | tuple[Array, ...] | None
]


def _runtime_coordinates(context: FiniteElementExecutionContext, /) -> Array:
    # FiniteElementDiscretization.validate_local_runtime admitted this runtime.
    return cast(FiniteElementRuntimeData, context.runtime).coordinates


def _evaluate_embedded_block_geometry(
    discretization: FiniteElementDiscretization,
    field_name: str,
    block_index: int,
    local_cells: Array,
    embedded_quadrature: EmbeddedQuadrature,
    coordinates: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Evaluate per-cell embedded quadrature points, gradients, weights, and basis."""
    ref_points = embedded_quadrature.reference_points.astype(coordinates.dtype)
    ref_weights = embedded_quadrature.reference_weights.astype(coordinates.dtype)
    valid = jnp.asarray(embedded_quadrature.valid, dtype=jnp.bool_)
    cell_count, q_cap, ref_dim = ref_points.shape
    flat_points = ref_points.reshape((cell_count * q_cap, ref_dim))

    coord_element = discretization.coordinate_elements[block_index]
    if isinstance(coord_element, PerCellRestrictedCellGeometryElement) or not isinstance(
        coord_element, ScalarCoordinateElement
    ):
        raise ValueError(
            "EmbeddedQuadrature execution requires a shared scalar coordinate element."
        )
    coord_val, coord_grad = coord_element.tabulate(flat_points)
    coord_val = coord_val.reshape((cell_count, q_cap, -1)).astype(coordinates.dtype)
    coord_grad = coord_grad.reshape((cell_count, q_cap, -1, ref_dim)).astype(
        coordinates.dtype
    )
    cell_coords = coordinates[discretization.coordinate_dofs[block_index][local_cells]]
    physical_points = ein.contract("cqi,cid->cqd", coord_val, cell_coords)
    jacobian = ein.contract("cqir,cid->cqdr", coord_grad, cell_coords)
    inv_j, _, measure, _, successful = cell_jacobian_inverse_and_measure(jacobian)
    bad = valid & (~successful | ~jnp.isfinite(measure) | (measure <= 0.0))
    measure = eqx.error_if(
        measure,
        jnp.any(bad),
        "Embedded quadrature requires positive finite metric determinant.",
    )
    zero = jnp.asarray(0.0, dtype=coordinates.dtype)
    safe_inv_j = jnp.where(valid[..., None, None], inv_j, zero)
    safe_measure = jnp.where(valid, measure, zero)
    physical_weights = jnp.where(valid, safe_measure * ref_weights, zero)
    coord_measure = discretization.coordinate_measure
    if coord_measure is not None:
        weighted = coord_measure.weight(
            physical_points, physical_weights, frame=coord_measure.frame
        )
        physical_weights = jnp.where(valid, weighted, zero)

    field_index = discretization._field_index(field_name)
    element = discretization.elements[field_index][block_index]
    if element.mapping != "identity" or element.value_shape:
        raise ValueError(
            "EmbeddedQuadrature currently requires identity-mapped scalar-basis elements."
        )
    raw_basis, raw_ref_grad = element.tabulate(flat_points)
    basis_values = raw_basis.reshape((cell_count, q_cap, -1)).astype(coordinates.dtype)
    ref_grad = raw_ref_grad.reshape((cell_count, q_cap, -1, ref_dim)).astype(
        coordinates.dtype
    )
    physical_gradients = ein.contract("cqir,cqrd->cqid", ref_grad, safe_inv_j)
    return physical_points, physical_gradients, physical_weights, basis_values


def _interpolate_basis(basis: Array, local: Array, /) -> Array:
    if basis.ndim == 2:
        return ein.contract("qi,ci...->cq...", basis, local)
    if basis.ndim == 3:
        return ein.contract("cqi,ci...->cq...", basis, local)
    return ein.contract("cqiv,ci->cqv", basis, local)


def _integrate_basis_test(weights: Array, values: Array, basis: Array, /) -> Array:
    if basis.ndim == 2:
        return ein.contract("cq,cq...,qi->ci...", weights, values, basis)
    if basis.ndim == 3:
        return ein.contract("cq,cq...,cqi->ci...", weights, values, basis)
    raise ValueError("Built-in terms require a scalar reference basis.")


def execute_finite_element_mortar_flux(
    workset: CompiledWorkset,
    owner_trace: ArrayLike,
    neighbor_trace: ArrayLike,
    kernel: _MortarFluxKernel,
    context: FiniteElementExecutionContext,
    /,
) -> tuple[Array, Array]:
    """Evaluate one asymmetric mortar flux and return conservative side lifts."""

    mortar = workset.mortar
    metric = workset.mortar_metric
    if mortar is None or metric is None:
        raise ValueError("Mortar execution requires reference and metric data.")
    physical_weights = mortar._physical_weights(metric)
    owner = mortar.interpolate_left(owner_trace)
    neighbor = mortar.interpolate_right(neighbor_trace)
    normal_scale = jnp.linalg.norm(metric.owner_scaled_normals, axis=-1)
    normal = metric.owner_scaled_normals / normal_scale[:, None]
    result = kernel(
        owner,
        neighbor,
        metric.physical_coordinates,
        physical_weights,
        normal,
        context,
    )
    if isinstance(result, tuple):
        owner_flux, neighbor_flux = result
        weights = physical_weights.reshape(
            physical_weights.shape + (1,) * (jnp.asarray(owner_flux).ndim - 1)
        )
        return (
            mortar.pullback_left_raw(weights * owner_flux),
            mortar.pullback_right_raw(weights * neighbor_flux),
        )
    return mortar.conservative_flux_contributions(result, metric)


def _coefficient_values(
    coefficient_: VariationalCoefficient,
    points: Array,
    context: FiniteElementExecutionContext,
    /,
    *,
    value_shape: tuple[int, ...] | None = (),
    entity_indices: ArrayLike | None = None,
    dof_indices: ArrayLike | None = None,
    dof_orientations: ArrayLike | None = None,
    basis_values: ArrayLike | None = None,
    support_id: str | None = None,
    entity_set_id: str | None = None,
    field_space_id: str | None = None,
    rule_id: str | None = None,
    side: str | None = None,
) -> Array:
    values = coefficient_.evaluate(
        points,
        context,
        entity_indices=entity_indices,
        dof_indices=dof_indices,
        basis_values=basis_values,
        dof_orientations=dof_orientations,
        support_id=support_id if coefficient_.support_id is not None else None,
        entity_set_id=(entity_set_id if coefficient_.entity_set_id is not None else None),
        field_space_id=(
            field_space_id if coefficient_.field_space_id is not None else None
        ),
        rule_id=rule_id if coefficient_.rule_id is not None else None,
        side=side if coefficient_.side != "none" else None,
    )
    point_shape = points.shape[:-1]
    if value_shape is None:
        if values.shape == ():
            return jnp.broadcast_to(values, point_shape)
        physical_dimension = points.shape[-1]
        if values.shape == (physical_dimension, physical_dimension):
            return jnp.broadcast_to(values, point_shape + values.shape)
        if values.shape[: len(point_shape)] == point_shape:
            return values
        raise ValueError(
            "Finite-element tensor coefficient must preserve point axes or return "
            f"one constant ({physical_dimension}, {physical_dimension}) matrix; "
            f"got point shape {point_shape} and coefficient shape {values.shape}."
        )
    expected = point_shape + value_shape
    if values.shape == ():
        return jnp.broadcast_to(values, expected)
    if values.shape == point_shape and value_shape:
        return jnp.broadcast_to(
            values.reshape(point_shape + (1,) * len(value_shape)),
            expected,
        )
    if values.shape != expected:
        raise ValueError(
            f"Finite-element coefficient must return shape {expected}; got {values.shape}."
        )
    return values


def _cell_metric(
    discretization: FiniteElementDiscretization,
    block_index: int,
    local_cells: Array,
    reference: PreparedFiniteElementReference,
    coordinates: Array,
    tabulation: tuple[Array, Array],
    /,
) -> FiniteElementMetricData:
    coordinate_basis, coordinate_gradients = tabulation
    coordinate_routes = discretization.coordinate_dofs[block_index][local_cells]
    cell_coordinates = coordinates[coordinate_routes]
    metric = FiniteElementMetricData(
        coordinate_basis,
        coordinate_gradients,
        cell_coordinates,
        reference.weights,
    )
    measure = discretization.coordinate_measure
    if measure is None or measure.kind == "cartesian":
        return metric
    factor = measure.factor(metric.physical_points, frame=measure.frame)
    if measure.radial_axis is None:
        raise RuntimeError("Rotational measure lost its radial identity.")
    valid = jnp.all(jnp.isfinite(cell_coordinates)) & jnp.all(
        cell_coordinates[..., measure.radial_axis] >= 0.0
    )
    factor = jnp.where(valid, factor, jnp.nan)
    return eqx.tree_at(
        lambda value: (value.weighted_measure, value.weighted_metric),
        metric,
        (
            metric.weighted_measure * factor,
            metric.weighted_metric * factor[..., None, None],
        ),
    )


def _coordinate_weights(
    discretization: FiniteElementDiscretization,
    points: Array,
    weights: Array,
    context: FiniteElementExecutionContext,
    /,
) -> Array:
    measure = discretization.coordinate_measure
    if measure is None:
        return weights
    runtime = cast(FiniteElementRuntimeData, context.runtime)
    weighted = measure.weight(points, weights, frame=runtime.coordinate_frame)
    if measure.radial_axis is not None:
        coordinates = runtime.coordinates
        valid = jnp.all(jnp.isfinite(coordinates)) & jnp.all(
            coordinates[..., measure.radial_axis] >= 0.0
        )
        weighted = jnp.where(valid, weighted, jnp.nan)
    return weighted


def _capacity_weights(
    discretization: AbstractPreparedLocalDiscretization, weights: Array, /
) -> Array:
    if isinstance(discretization, FiniteElementDiscretization):
        measure = discretization.coordinate_measure
        if measure is not None and measure.kind != "cartesian":
            valid = jnp.all(jnp.isfinite(weights) & (weights > 0.0), axis=-1)
            return jnp.where(valid[..., None], weights, jnp.nan)
    return weights


def _tensor_forward(plan: SumFactorizationPlan, local: Array, /) -> Array:
    component_shape = local.shape[2:]
    component_count = (
        int(np.prod(component_shape, dtype=np.int64)) if component_shape else 1
    )
    grid = local.reshape(
        (local.shape[0],) + plan.tabulation.nodal_shape + (component_count,)
    )
    packed = jnp.moveaxis(grid, -1, 1)
    evaluated = plan.interpolate(packed)
    unpacked = jnp.moveaxis(evaluated, 1, -1)
    return unpacked.reshape(
        (local.shape[0],) + plan.tabulation.evaluation_shape + component_shape
    )


def _tensor_transpose(
    plan: SumFactorizationPlan,
    values: Array,
    component_shape: tuple[int, ...],
    /,
) -> Array:
    component_count = (
        int(np.prod(component_shape, dtype=np.int64)) if component_shape else 1
    )
    packed = values.reshape(
        (values.shape[0],) + plan.tabulation.evaluation_shape + (component_count,)
    )
    packed = jnp.moveaxis(packed, -1, 1)
    local = plan.interpolate_transpose(packed)
    local = jnp.moveaxis(local, 1, -1)
    return local.reshape(
        (values.shape[0], int(np.prod(plan.tabulation.nodal_shape, dtype=np.int64)))
        + component_shape
    )


def _tensor_gradient(plan: SumFactorizationPlan, local: Array, /) -> Array:
    component_shape = local.shape[2:]
    component_count = (
        int(np.prod(component_shape, dtype=np.int64)) if component_shape else 1
    )
    grid = local.reshape(
        (local.shape[0],) + plan.tabulation.nodal_shape + (component_count,)
    )
    packed = jnp.moveaxis(grid, -1, 1)
    evaluated = plan.gradient(packed)
    unpacked = jnp.moveaxis(evaluated, 1, -2)
    return unpacked.reshape(
        (local.shape[0],)
        + plan.tabulation.evaluation_shape
        + component_shape
        + (plan.tabulation.dimension,)
    )


def _tensor_gradient_transpose(
    plan: SumFactorizationPlan,
    values: Array,
    component_shape: tuple[int, ...],
    /,
) -> Array:
    component_count = (
        int(np.prod(component_shape, dtype=np.int64)) if component_shape else 1
    )
    packed = values.reshape(
        (values.shape[0],)
        + plan.tabulation.evaluation_shape
        + (component_count, plan.tabulation.dimension)
    )
    packed = jnp.moveaxis(packed, -2, 1)
    local = plan.gradient_transpose(packed)
    local = jnp.moveaxis(local, 1, -1)
    return local.reshape(
        (values.shape[0], int(np.prod(plan.tabulation.nodal_shape, dtype=np.int64)))
        + component_shape
    )


def _pairwise_volume_residual(
    action: PairwiseVolumeFluxAction,
    discretization: FiniteElementDiscretization,
    local_state: Array,
    local_cells: Array,
    reference: PreparedFiniteElementReference,
    metric: FiniteElementMetricData,
    context: FiniteElementExecutionContext,
    /,
) -> Array:
    if reference.tensor_tabulation is None or reference.tensor_weights_by_axis is None:
        raise ValueError(
            "Pairwise volume flux requires collocated tensor reference data."
        )
    plan = SumFactorizationPlan(reference.tensor_tabulation)
    if plan.tabulation.nodal_shape != plan.tabulation.evaluation_shape:
        raise ValueError("Pairwise volume flux requires collocated nodal axes.")
    component_shape = local_state.shape[2:]
    nodal_shape = plan.tabulation.nodal_shape
    state_grid = local_state.reshape(
        (local_state.shape[0],) + nodal_shape + component_shape
    )
    if isinstance(context.metric_data, MappedTensorMetrics):
        points_grid = context.metric_data.coordinates[local_cells]
        cofactor_grid = context.metric_data.contravariant_cofactors[local_cells]
    else:
        points_grid = metric.physical_points.reshape(
            (local_state.shape[0],) + nodal_shape + (metric.physical_points.shape[-1],)
        )
        cofactor_grid = metric.cofactor.reshape(
            (local_state.shape[0],)
            + nodal_shape
            + (plan.tabulation.dimension, metric.physical_points.shape[-1])
        )
    coordinate_measure = discretization.coordinate_measure
    if coordinate_measure is not None:
        factor = coordinate_measure.factor(points_grid, frame=coordinate_measure.frame)
        cofactor_grid = cofactor_grid * factor[..., None, None]
    weight_grid = reference.tensor_weights_by_axis[0]
    for axis_weights in reference.tensor_weights_by_axis[1:]:
        weight_grid = jnp.multiply.outer(weight_grid, axis_weights)
    residual = jnp.zeros_like(state_grid)
    for axis in range(plan.tabulation.dimension):
        source_axis = 1 + axis
        pair_axis = plan.tabulation.dimension
        line_state = jnp.moveaxis(state_grid, source_axis, pair_axis)
        line_points = jnp.moveaxis(points_grid, source_axis, pair_axis)
        line_cofactor = jnp.moveaxis(cofactor_grid[..., axis, :], source_axis, pair_axis)
        line_weights = jnp.moveaxis(weight_grid, axis, -1)
        left = jnp.expand_dims(line_state, pair_axis + 1)
        right = jnp.expand_dims(line_state, pair_axis)
        left_points = jnp.expand_dims(line_points, pair_axis + 1)
        right_points = jnp.expand_dims(line_points, pair_axis)
        physical_flux = jnp.asarray(
            action.kernel(left, right, left_points, right_points, context)
        )
        expected = (
            left.shape[:pair_axis]
            + (
                nodal_shape[axis],
                nodal_shape[axis],
            )
            + component_shape
            + (metric.physical_points.shape[-1],)
        )
        if physical_flux.shape != expected:
            raise ValueError(
                "Pairwise volume flux must return paired values with a trailing physical-coordinate axis."
            )
        metric_pair = 0.5 * (
            jnp.expand_dims(line_cofactor, pair_axis + 1)
            + jnp.expand_dims(line_cofactor, pair_axis)
        )
        metric_pair = metric_pair.reshape(
            metric_pair.shape[:-1]
            + (1,) * len(component_shape)
            + (metric_pair.shape[-1],)
        )
        contravariant_flux = jnp.sum(metric_pair * physical_flux, axis=-1)
        derivative = plan.tabulation.gradient_factors[axis]
        derivative_shape = (
            (1,) * pair_axis + derivative.shape + (1,) * len(component_shape)
        )
        differentiated = jnp.sum(
            derivative.reshape(derivative_shape) * contravariant_flux,
            axis=pair_axis + 1,
        )
        weights_shape = (1,) + line_weights.shape + (1,) * len(component_shape)
        line_residual = 2.0 * line_weights.reshape(weights_shape) * differentiated
        residual = residual + jnp.moveaxis(line_residual, pair_axis, source_axis)
    return residual.reshape(local_state.shape)


def _cell_coefficient_values(
    coefficient_: VariationalCoefficient,
    discretization: FiniteElementDiscretization,
    block_index: int,
    workset: CompiledWorkset,
    gathers: dict[str, Array],
    physical_points: Array,
    reference_points: Array,
    context: FiniteElementExecutionContext,
    entity_indices: Array,
    /,
    *,
    value_shape: tuple[int, ...] | None = (),
) -> Array:
    dof_indices = None
    coefficient_basis = None
    coefficient_orientations = None
    field_space_id = coefficient_.field_space_id
    if coefficient_.location == "dof":
        coefficient_field = None
        for field_name in gathers:
            field_index = discretization._field_index(field_name)
            candidate_id = discretization.field_spaces[field_index].field_space_id
            if candidate_id == field_space_id:
                coefficient_field = field_name
                coefficient_element = discretization.elements[field_index][block_index]
                if workset.embedded_quadrature is not None:
                    emb_pts = workset.embedded_quadrature.reference_points
                    c_count, q_cap, r_dim = emb_pts.shape
                    coefficient_basis = coefficient_element.tabulate(
                        emb_pts.reshape((c_count * q_cap, r_dim))
                    )[0].reshape((c_count, q_cap, -1))
                else:
                    coefficient_basis = coefficient_element.tabulate(reference_points)[0]
                break
        if coefficient_field is None:
            raise ValueError(
                "DOF coefficient field is not gathered by the compiled workset."
            )
        dof_indices = gathers[coefficient_field]
        coefficient_field_index = discretization._field_index(coefficient_field)
        cell_start = sum(
            block.cell_count for block in discretization.mesh.blocks[:block_index]
        )
        local_cells = jnp.asarray(entity_indices, dtype=jnp.int32) - cell_start
        coefficient_orientations = discretization.dof_maps[
            coefficient_field_index
        ].orientations[block_index][local_cells]
    return _coefficient_values(
        coefficient_,
        physical_points,
        context,
        value_shape=value_shape,
        entity_indices=entity_indices,
        dof_indices=dof_indices,
        basis_values=coefficient_basis,
        dof_orientations=coefficient_orientations,
        support_id=workset.signature.support_id,
        entity_set_id=workset.signature.entity_set_id,
        field_space_id=field_space_id,
        rule_id=workset.signature.rule_id,
        side="none",
    )


def _workset_domain(
    action: FiniteElementAction,
    discretization: FiniteElementDiscretization,
    workset: CompiledWorkset,
    /,
) -> IntegrationDomain:
    """The action's integration domain restricted to one block workset.

    Lowering selects the workset rows from the action domain in domain order,
    so the workset's entity, owner, neighbor and local-entity routes are the
    restricted domain rows. They are substituted as arrays (no host
    conversion), so the restriction also runs inside compiled programs. The
    restriction carries no neighbor trace maps or periodic faces (facet
    executors read those from the workset); its identity fields are the
    action domain's.
    """
    domain = _action_domain(action, discretization)
    count = workset.entity_indices.shape[0]
    return eqx.tree_at(
        lambda value: (
            value.entity_indices,
            value.owner_cells,
            value.neighbor_cells,
            value.owner_local_entities,
            value.neighbor_local_entities,
            value.neighbor_trace_permutations,
            value.periodic_face_mask,
        ),
        domain,
        (
            jnp.asarray(workset.entity_indices, dtype=jnp.int32),
            jnp.asarray(workset.owner_cells, dtype=jnp.int32),
            jnp.asarray(workset.neighbor_cells, dtype=jnp.int32),
            jnp.asarray(workset.owner_local_entities, dtype=jnp.int32),
            jnp.asarray(workset.neighbor_local_entities, dtype=jnp.int32),
            jnp.empty((count, 0), dtype=jnp.int32),
            jnp.zeros((count,), dtype=jnp.bool_),
        ),
    )


def _mortar_facet_residual(
    state: Array,
    action: InteriorFacetAction,
    workset: CompiledWorkset,
    context: FiniteElementExecutionContext,
    /,
) -> Array:
    if workset.entity_indices.shape[0] != 1:
        raise ValueError("Each compiled mortar workset currently owns one patch.")
    owner_routes = dict(workset.gathers)[_action_output_fields(action)[0]][0]
    neighbor_routes = dict(workset.neighbor_gathers)[_action_output_fields(action)[0]][0]
    owner_trace = state[owner_routes]
    neighbor_trace = state[neighbor_routes]
    owner_lift, neighbor_lift = execute_finite_element_mortar_flux(
        workset,
        owner_trace,
        neighbor_trace,
        lambda plus, minus, points, weights, normal, execution_context: action.kernel(
            (plus,),
            (minus,),
            points,
            weights,
            normal,
            execution_context,
        ),
        context,
    )
    result = jnp.zeros_like(state)
    result = result.at[owner_routes].add(owner_lift)
    return result.at[neighbor_routes].add(neighbor_lift)


def _prepared_local_basis(
    reference: LocalReferenceActions, runtime: object, entity_count: int, /
) -> tuple[Array, Array]:
    identity = jnp.broadcast_to(
        jnp.eye(reference.local_width),
        (entity_count, reference.local_width, reference.local_width),
    )
    values = reference.interpolate(runtime, identity)
    gradients = reference.reference_gradient(runtime, identity)
    return values, gradients


def _prepared_local_coefficient_values(
    coefficient_: VariationalCoefficient,
    discretization: AbstractPreparedLocalDiscretization,
    workset: CompiledWorkset,
    references: dict[str, LocalReferenceActions],
    metric: LocalMetricResult,
    context: FiniteElementExecutionContext,
    /,
    *,
    value_shape: tuple[int, ...] | None = (),
) -> Array:
    gathers = dict(workset.gathers)
    dof_indices = None
    basis_values = None
    if coefficient_.location == "dof":
        coefficient_field = None
        region = workset.local_region
        # Only prepared-local worksets, whose region the caller checked, reach here.
        if not (region is not None):
            raise RuntimeError("Internal invariant failed: region is not None.")
        for field_name in region.field_names:
            binding = discretization.local_field_binding(field_name)
            if binding.field_space.field_space_id == coefficient_.field_space_id:
                coefficient_field = field_name
                break
        if coefficient_field is None:
            raise ValueError(
                "DOF coefficient field is not gathered by the local workset."
            )
        dof_indices = gathers[coefficient_field]
        basis_values = _prepared_local_basis(
            references[coefficient_field],
            context.runtime,
            dof_indices.shape[0],
        )[0]
    return _coefficient_values(
        coefficient_,
        metric.points,
        context,
        value_shape=value_shape,
        entity_indices=workset.entity_indices,
        dof_indices=dof_indices,
        basis_values=basis_values,
        support_id=workset.signature.support_id,
        entity_set_id=workset.signature.entity_set_id,
        field_space_id=coefficient_.field_space_id,
        rule_id=workset.signature.rule_id,
        side="none",
    )


def _evaluate_functional_density(
    density: Callable[
        [Mapping[str, LocalFieldJet], LocalGeometry, FunctionalContext], Array
    ],
    jets: Mapping[str, LocalFieldJet],
    geometry: LocalGeometry,
    functional_context: FunctionalContext,
    /,
    *,
    support_id: str,
    entity_set_id: str,
    rule_id: str,
) -> Array:
    if isinstance(density, _SupportBoundLocalDensity):
        return jnp.asarray(
            density.evaluate_on_support(
                jets,
                geometry,
                functional_context,
                support_id=support_id,
                entity_set_id=entity_set_id,
                rule_id=rule_id,
            )
        )
    return jnp.asarray(density(jets, geometry, functional_context))


def _execute_linear_elasticity_residual(
    kernel: LinearElasticityKernel,
    input_gradients: list[Array],
    lam_values: Array,
    mu_values: Array,
    physical_weights: Array,
    physical_gradients: Array | None,
    cell_valid: Array,
    quad_valid: Array,
    /,
) -> Array:
    if len(input_gradients) != 1:
        raise ValueError("LinearElasticityKernel expects exactly one input field.")
    if physical_gradients is None:
        raise RuntimeError(
            "LinearElasticityKernel requires evaluated physical basis gradients."
        )
    if kernel.stabilization is not None and kernel.stabilization.kind == "b_bar":
        safe_weights = jnp.where(
            cell_valid[:, None],
            physical_weights,
            jnp.ones_like(physical_weights),
        )
    else:
        safe_weights = physical_weights
    local = kernel.cell_residual_from_moduli(
        input_gradients[0],
        lam_values,
        mu_values,
        safe_weights,
        physical_gradients,
        valid=quad_valid,
    )
    return jnp.where(
        cell_valid[:, None, None],
        local,
        jnp.asarray(0.0, dtype=local.dtype),
    )


def _execute_f_bar_residual(
    kernel: FBarHyperelasticKernel,
    input_values: list[Array],
    input_gradients: list[Array],
    physical_points: Array,
    physical_weights: Array,
    basis_values: Array,
    physical_gradients: Array | None,
    context: FiniteElementExecutionContext,
    cell_valid: Array,
    /,
    *,
    entity_indices: Array,
    support_id: str,
    entity_set_id: str,
    rule_id: str,
) -> Array:
    if physical_gradients is None:
        raise RuntimeError(
            "FBarHyperelasticKernel requires evaluated physical basis gradients."
        )
    safe_weights = jnp.where(
        cell_valid[:, None],
        physical_weights,
        jnp.ones_like(physical_weights),
    )
    raw = jnp.asarray(
        kernel.evaluate_residual(
            tuple(input_values),
            tuple(input_gradients),
            physical_points,
            safe_weights,
            basis_values,
            physical_gradients,
            context,
            entity_indices=entity_indices,
            support_id=support_id,
            entity_set_id=entity_set_id,
            rule_id=rule_id,
        )
    )
    mask = cell_valid.reshape((cell_valid.shape[0],) + (1,) * (raw.ndim - 1))
    return jnp.where(mask, raw, jnp.asarray(0.0, dtype=raw.dtype))


def _prepared_local_volume_residual(
    action: FiniteElementAction,
    discretization: AbstractPreparedLocalDiscretization,
    workset: CompiledWorkset,
    state_by_field: dict[str, Array],
    context: FiniteElementExecutionContext,
    /,
) -> tuple[str, Array, Array]:
    region = workset.local_region
    if region is None:
        raise ValueError("Prepared-local volume execution requires a local region.")
    metric = region.geometry_actions.realize(context.runtime)
    references = {
        name: reference.realize_reference_actions(context.runtime)
        for name, reference in zip(
            region.field_names, region.reference_actions, strict=True
        )
    }
    output_field = _action_output_fields(action)[0]
    output_state = state_by_field[output_field]
    gathers = dict(workset.gathers)
    dofs = gathers[output_field]
    local_state = output_state[dofs]
    reference = references[output_field]
    physical_weights = metric.physical_weights
    if isinstance(action, MassAction):
        physical_weights = _capacity_weights(discretization, physical_weights)

    def weighted(values: Array, scalar_weight: Array) -> Array:
        return values * scalar_weight.reshape(
            scalar_weight.shape + (1,) * (values.ndim - scalar_weight.ndim)
        )

    if isinstance(action, TensorDiffusionAction):
        if local_state.ndim != 2:
            raise ValueError(
                "TensorDiffusionAction requires a scalar finite-element field."
            )
        coefficient_values = _prepared_local_coefficient_values(
            action.diffusivity,
            discretization,
            workset,
            references,
            metric,
            context,
            value_shape=None,
        )
        physical_gradient = metric.physical_gradient(
            reference.reference_gradient(context.runtime, local_state)
        )
        tensor = action.physical_tensor(
            coefficient_values,
            metric.physical_dimension,
            leading_shape=metric.points.shape[:-1],
        )
        physical_flux = ein.contract("cqde,cqe->cqd", tensor, physical_gradient)
        local = reference.reference_gradient_transpose(
            context.runtime,
            metric.reference_gradient_transpose(
                weighted(physical_flux, physical_weights)
            ),
        )
    elif isinstance(action, DiffusionAction):
        coefficient_values = _prepared_local_coefficient_values(
            action.diffusivity,
            discretization,
            workset,
            references,
            metric,
            context,
        )
        reference_gradient = reference.reference_gradient(context.runtime, local_state)
        physical_gradient = metric.physical_gradient(reference_gradient)
        physical_flux = weighted(
            physical_gradient,
            physical_weights * coefficient_values,
        )
        local = reference.reference_gradient_transpose(
            context.runtime,
            metric.reference_gradient_transpose(physical_flux),
        )
    elif isinstance(action, MassAction):
        coefficient_values = _prepared_local_coefficient_values(
            action.coefficient,
            discretization,
            workset,
            references,
            metric,
            context,
        )
        field_values = reference.interpolate(context.runtime, local_state)
        local = reference.interpolate_transpose(
            context.runtime,
            weighted(field_values, physical_weights * coefficient_values),
        )
    elif isinstance(action, SourceAction):
        component_shape = output_state.shape[1:]
        source_values = _prepared_local_coefficient_values(
            action.source,
            discretization,
            workset,
            references,
            metric,
            context,
            value_shape=component_shape,
        )
        local = -reference.interpolate_transpose(
            context.runtime,
            weighted(source_values, physical_weights),
        )
    elif isinstance(action, BoundaryLoadAction):
        component_shape = output_state.shape[1:]
        load_values = _prepared_local_coefficient_values(
            action.load,
            discretization,
            workset,
            references,
            metric,
            context,
            value_shape=component_shape,
        )
        local = -reference.trace_transpose(
            context.runtime,
            weighted(load_values, physical_weights),
        )
    elif isinstance(action, CellResidualAction):
        basis_values, reference_basis_gradients = _prepared_local_basis(
            reference, context.runtime, local_state.shape[0]
        )
        physical_basis_gradients = metric.physical_gradient(reference_basis_gradients)
        input_values = []
        input_gradients = []
        for input_field in action.input_fields:
            input_reference = references[input_field]
            local_input = state_by_field[input_field][gathers[input_field]]
            input_values.append(input_reference.interpolate(context.runtime, local_input))
            input_reference_gradient = input_reference.reference_gradient(
                context.runtime, local_input
            )
            input_physical_gradient = metric.physical_gradient(input_reference_gradient)
            input_gradients.append(jnp.moveaxis(input_physical_gradient, -1, 2))
        if isinstance(action.kernel, LinearElasticityKernel):
            lam_values = _prepared_local_coefficient_values(
                action.kernel.lame_lambda,
                discretization,
                workset,
                references,
                metric,
                context,
            )
            mu_values = _prepared_local_coefficient_values(
                action.kernel.shear_modulus,
                discretization,
                workset,
                references,
                metric,
                context,
            )
            cell_valid = jnp.asarray(workset.valid, dtype=jnp.bool_) & jnp.asarray(
                metric.valid, dtype=jnp.bool_
            )
            quad_valid = jnp.broadcast_to(cell_valid[:, None], physical_weights.shape)
            local = _execute_linear_elasticity_residual(
                action.kernel,
                input_gradients,
                lam_values,
                mu_values,
                physical_weights,
                physical_basis_gradients,
                cell_valid,
                quad_valid,
            )
        elif isinstance(action.kernel, FBarHyperelasticKernel):
            cell_valid = jnp.asarray(workset.valid, dtype=jnp.bool_) & jnp.asarray(
                metric.valid, dtype=jnp.bool_
            )
            local = _execute_f_bar_residual(
                action.kernel,
                input_values,
                input_gradients,
                metric.points,
                physical_weights,
                basis_values,
                physical_basis_gradients,
                context,
                cell_valid,
                entity_indices=workset.entity_indices,
                support_id=workset.signature.support_id,
                entity_set_id=workset.signature.entity_set_id,
                rule_id=workset.signature.rule_id,
            )
        else:
            local = jnp.asarray(
                action.kernel(
                    tuple(input_values),
                    tuple(input_gradients),
                    metric.points,
                    physical_weights,
                    basis_values,
                    physical_basis_gradients,
                    context,
                )
            )
        if local.shape != local_state.shape:
            raise ValueError(
                "Cell residual kernel must return one local test residual per selected entity and output-field DOF."
            )
    elif isinstance(action, CellEnergyAction):

        def energy(local_coefficients: Array) -> Array:
            values = reference.interpolate(context.runtime, local_coefficients)
            reference_gradient = reference.reference_gradient(
                context.runtime, local_coefficients
            )
            physical_gradient = jnp.moveaxis(
                metric.physical_gradient(reference_gradient), -1, 2
            )
            density = jnp.asarray(
                action.density(values, physical_gradient, metric.points, context)
            )
            if density.shape != physical_weights.shape:
                raise ValueError(
                    "Cell energy density must return one scalar per local point."
                )
            return jnp.sum(density * physical_weights)

        local = jax.grad(energy)(local_state)
    elif isinstance(action, CellBilinearAction):
        basis_values, reference_basis_gradients = _prepared_local_basis(
            reference, context.runtime, local_state.shape[0]
        )
        physical_basis_gradients = metric.physical_gradient(reference_basis_gradients)
        matrix = jnp.asarray(
            action.kernel(
                metric.points,
                physical_weights,
                basis_values,
                physical_basis_gradients,
                context,
            )
        )
        expected = (local_state.shape[0], local_state.shape[1], local_state.shape[1])
        if matrix.shape != expected:
            raise ValueError(
                "Cell bilinear kernel must return shape (entities, local_dofs, local_dofs)."
            )
        local = ein.contract("cij,cj...->ci...", matrix, local_state)
    else:
        raise TypeError("Unsupported prepared-local volume action.")
    valid = jnp.asarray(workset.valid) & jnp.asarray(metric.valid)
    local = jnp.where(
        valid.reshape((valid.shape[0],) + (1,) * (local.ndim - 1)),
        local,
        0.0,
    )
    return output_field, dofs, local


# Quadrature rows (cells times points) of one block of the blocked
# prepared-local volume residual: every per-point intermediate of a block
# (metric, Jacobian inverse, gradients, fluxes) is bounded by this many rows.
_PREPARED_LOCAL_BLOCK_POINT_ROWS = 1 << 16

# Structural actions whose per-cell residual depends only on that cell's rows.
_BLOCKED_VOLUME_ACTIONS = (
    DiffusionAction,
    TensorDiffusionAction,
    MassAction,
    SourceAction,
)


def _restricted_workset_rows(
    workset: CompiledWorkset, rows: Array, /
) -> CompiledWorkset | None:
    """``workset`` restricted to entity ``rows``; ``None`` if not restrictable.

    Restricts every entity-leading route of the workset, its local region,
    the region's finite-element geometry actions and its finite-element
    reference actions (per-cell tabulations and coefficient transforms only;
    shared tabulations stay shared). Identities, static metadata (such as the
    geometry entity count) and the region's integration domain, which volume
    execution does not read, are the parent's; the restriction only feeds
    array execution.
    """
    from ...discretization.fem._local_provider import (
        FiniteElementGeometryActions,
        FiniteElementReferenceActions,
        SourceSurfaceGeometryActions,
    )

    region = workset.local_region
    if region is None:
        return None
    geometry = region.geometry_actions
    if isinstance(geometry, FiniteElementGeometryActions):
        per_cell_geometry = geometry.coordinate_basis.ndim == 3
        geometry = eqx.tree_at(
            lambda value: (
                value.coordinate_gathers,
                value.coordinate_basis,
                value.coordinate_gradients,
                value.coordinate_hessians,
            ),
            geometry,
            (
                geometry.coordinate_gathers[rows],
                geometry.coordinate_basis[rows]
                if per_cell_geometry
                else geometry.coordinate_basis,
                geometry.coordinate_gradients[rows]
                if per_cell_geometry
                else geometry.coordinate_gradients,
                geometry.coordinate_hessians[rows]
                if per_cell_geometry and geometry.coordinate_hessians.size
                else geometry.coordinate_hessians,
            ),
        )
    elif isinstance(geometry, SourceSurfaceGeometryActions):
        geometry = eqx.tree_at(
            lambda value: (
                value.rows,
                value.cached_points,
                value.cached_jacobian,
                value.cached_inverse_jacobian,
                value.cached_measure,
                value.cache_reference,
            ),
            geometry,
            (
                geometry.rows[rows],
                geometry.cached_points[rows],
                geometry.cached_jacobian[rows],
                geometry.cached_inverse_jacobian[rows],
                geometry.cached_measure[rows],
                tuple(
                    value[rows] if index < 4 or index == 6 else value
                    for index, value in enumerate(geometry.cache_reference)
                ),
            ),
        )
    else:
        return None
    references = []
    for reference in region.reference_actions:
        if not isinstance(reference, FiniteElementReferenceActions):
            return None
        per_cell = reference.basis_values.ndim == 3
        references.append(
            eqx.tree_at(
                lambda value: (
                    value.basis_values,
                    value.basis_gradients,
                    value.basis_hessians,
                    value.coefficient_transform,
                ),
                reference,
                (
                    reference.basis_values[rows] if per_cell else reference.basis_values,
                    reference.basis_gradients[rows]
                    if per_cell
                    else reference.basis_gradients,
                    reference.basis_hessians[rows]
                    if per_cell and reference.basis_hessians.size
                    else reference.basis_hessians,
                    reference.coefficient_transform[rows]
                    if reference.coefficient_transform.size
                    else reference.coefficient_transform,
                ),
            )
        )
    region = eqx.tree_at(
        lambda value: (
            value.field_gathers,
            value.neighbor_gathers,
            value.reference_actions,
            value.geometry_actions,
            value.entity_indices,
            value.owner_cells,
            value.neighbor_cells,
            value.owner_local_entities,
            value.neighbor_local_entities,
            value.trace_permutations,
            value.valid,
        ),
        region,
        (
            tuple(route[rows] for route in region.field_gathers),
            tuple(route[rows] for route in region.neighbor_gathers),
            tuple(references),
            geometry,
            region.entity_indices[rows],
            region.owner_cells[rows],
            region.neighbor_cells[rows],
            region.owner_local_entities[rows],
            region.neighbor_local_entities[rows],
            region.trace_permutations[rows],
            region.valid[rows],
        ),
    )
    return eqx.tree_at(
        lambda value: (
            value.local_region,
            value.entity_indices,
            value.owner_cells,
            value.neighbor_cells,
            value.owner_local_entities,
            value.neighbor_local_entities,
            value.owner_permutations,
            value.neighbor_permutations,
            value.neighbor_trace_permutations,
            value.gathers,
            value.neighbor_gathers,
            value.valid,
        ),
        workset,
        (
            region,
            workset.entity_indices[rows],
            workset.owner_cells[rows],
            workset.neighbor_cells[rows],
            workset.owner_local_entities[rows],
            workset.neighbor_local_entities[rows],
            workset.owner_permutations[rows],
            workset.neighbor_permutations[rows],
            workset.neighbor_trace_permutations[rows],
            tuple((name, route[rows]) for name, route in workset.gathers),
            tuple((name, route[rows]) for name, route in workset.neighbor_gathers),
            workset.valid[rows],
        ),
    )


def _blocked_prepared_local_volume_residual(
    action: FiniteElementAction,
    discretization: AbstractPreparedLocalDiscretization,
    workset: CompiledWorkset,
    state_by_field: dict[str, Array],
    context: FiniteElementExecutionContext,
    /,
) -> tuple[str, Array, Array]:
    """Local residual rows of a prepared-local volume workset, block by block.

    Structural actions on finite-element regions run as one scan over
    power-of-two blocks of cells, so the per-point working set is bounded by
    `_PREPARED_LOCAL_BLOCK_POINT_ROWS` instead of growing with the mesh. Each
    cell's local quadrature contraction is retained (the tail block repeats
    the last cell and its rows are dropped). The caller scatters all rows
    once in their original order, preserving global accumulation ordering.
    """
    from ...discretization.fem._local_provider import (
        FiniteElementGeometryActions,
        SourceSurfaceGeometryActions,
    )

    count = int(workset.entity_indices.shape[0])
    region = workset.local_region
    if region is None or not isinstance(
        region.geometry_actions,
        (FiniteElementGeometryActions, SourceSurfaceGeometryActions),
    ):
        return _prepared_local_volume_residual(
            action, discretization, workset, state_by_field, context
        )
    point_count = int(region.geometry_actions.reference_weights.shape[0])
    block = 1 << max(
        0, (_PREPARED_LOCAL_BLOCK_POINT_ROWS // max(point_count, 1)).bit_length() - 1
    )
    if count <= block or not isinstance(action, _BLOCKED_VOLUME_ACTIONS):
        return _prepared_local_volume_residual(
            action, discretization, workset, state_by_field, context
        )
    blocks = -(-count // block)
    rows = jnp.minimum(jnp.arange(blocks * block, dtype=jnp.int32), count - 1).reshape(
        (blocks, block)
    )
    if _restricted_workset_rows(workset, rows[0]) is None:
        return _prepared_local_volume_residual(
            action, discretization, workset, state_by_field, context
        )

    def block_rows(carry: None, block_indices: Array, /) -> tuple[None, Array]:
        restricted = cast(
            CompiledWorkset, _restricted_workset_rows(workset, block_indices)
        )
        return carry, _prepared_local_volume_residual(
            action, discretization, restricted, state_by_field, context
        )[2]

    _, local = jax.lax.scan(block_rows, None, rows)
    output_field = _action_output_fields(action)[0]
    return (
        output_field,
        dict(workset.gathers)[output_field],
        local.reshape((blocks * block,) + local.shape[2:])[:count],
    )


def _prepared_local_functional_value_and_residual(
    action: LocalFunctionalAction,
    discretization: AbstractPreparedLocalDiscretization,
    workset: CompiledWorkset,
    state_by_field: dict[str, Array],
    context: FiniteElementExecutionContext,
    /,
    *,
    with_residual: bool,
) -> tuple[Array, tuple[tuple[str, Array, Array], ...]]:
    region = workset.local_region
    if region is None:
        raise ValueError("Prepared functional execution requires a local region.")
    metric = region.geometry_actions.realize(context.runtime)
    references = {
        name: reference.realize_reference_actions(context.runtime)
        for name, reference in zip(
            region.field_names,
            region.reference_actions,
            strict=True,
        )
    }
    gathers = dict(workset.gathers)
    local_inputs = tuple(
        state_by_field[field_name][gathers[field_name]]
        for field_name in action.input_fields
    )
    input_indices = {
        field_name: index for index, field_name in enumerate(action.input_fields)
    }
    active_indices = tuple(input_indices[field] for field in action.output_fields)
    semantic_to_field = action.semantic_to_field
    functional_context = FunctionalContext(
        time=context.time,
        user_args=context.user_args,
    )
    valid = jnp.asarray(workset.valid) & jnp.asarray(metric.valid)
    normal = None
    if action.term.normal:
        if metric.normals.size == 0:
            raise ValueError(
                "Prepared functional normal request requires trace geometry normals."
            )
        normal = metric.normals

    def energy(*coefficients: Array) -> Array:
        jets = {}
        for specification in action.term.fields:
            field_name = semantic_to_field[specification.field_name]
            index = input_indices[field_name]
            reference = references[field_name]
            coefficient = coefficients[index]
            value = (
                reference.interpolate(context.runtime, coefficient)
                if specification.value
                else None
            )
            gradient = None
            if specification.gradient:
                reference_gradient = reference.reference_gradient(
                    context.runtime,
                    coefficient,
                )
                gradient = metric.physical_gradient(reference_gradient)
            jets[specification.field_name] = LocalFieldJet(
                value=value,
                gradient=gradient,
            )
        density = _evaluate_functional_density(
            action.term.density,
            jets,
            LocalGeometry(
                metric.points,
                normal=normal,
                entity_indices=jnp.asarray(workset.entity_index_values),
                block_name=workset.signature.block_name,
            ),
            functional_context,
            support_id=workset.signature.support_id,
            entity_set_id=workset.signature.entity_set_id,
            rule_id=workset.signature.rule_id,
        )
        if density.shape != metric.physical_weights.shape:
            raise ValueError(
                "A prepared functional density must return one scalar per local point."
            )
        if jnp.iscomplexobj(density):
            raise TypeError("Prepared functional densities must be real.")
        weighted_density = density * metric.physical_weights
        return action.term.weight * jnp.sum(
            jnp.where(
                valid[:, None],
                weighted_density,
                jnp.zeros_like(weighted_density),
            )
        )

    if not with_residual:
        return energy(*local_inputs), ()
    value, local_gradients = jax.value_and_grad(
        energy,
        argnums=active_indices,
    )(*local_inputs)
    blocks = tuple(
        (field_name, gathers[field_name], local)
        for field_name, local in zip(
            action.output_fields,
            local_gradients,
            strict=True,
        )
    )
    return value, blocks


def _cell_functional_problem(
    discretization: FiniteElementDiscretization,
    state_by_field: dict[str, Array],
    action: LocalFunctionalAction,
    workset: CompiledWorkset,
    block_index: int,
    local_cells: Array,
    context: FiniteElementExecutionContext,
    /,
) -> _CellFunctionalProblem:
    embedded_quad = workset.embedded_quadrature
    if embedded_quad is not None:
        reference_points = None
        reference_weights = None
    elif workset.reference is not None:
        reference_points = workset.reference.volume_rule.points
        reference_weights = workset.reference.volume_rule.weights
    else:
        reference_points = workset.volume_points
        reference_weights = workset.volume_weights
        if reference_points is None or reference_weights is None:
            raise ValueError("Dense cell functional lost its prepared volume quadrature.")
    gathers = dict(workset.gathers)
    local_inputs = []
    local_dofs = []
    orientations = []
    bases = []
    gradients = []
    physical_points = None
    physical_weights = None
    for field_name in action.input_fields:
        field_index = discretization._field_index(field_name)
        dof_map = discretization.dof_maps[field_index]
        dofs = gathers[field_name]
        local = state_by_field[field_name][dofs]
        orientation = dof_map.orientations[block_index][local_cells]
        local = local * orientation.reshape(
            orientation.shape + (1,) * (local.ndim - orientation.ndim)
        )
        if embedded_quad is not None:
            points, physical_gradient, weights, basis = _evaluate_embedded_block_geometry(
                discretization,
                field_name,
                block_index,
                local_cells,
                embedded_quad,
                _runtime_coordinates(context),
            )
        else:
            if reference_points is None or reference_weights is None:
                raise RuntimeError("Missing volume reference points.")
            geometry = discretization.evaluate_block_geometry(
                field_name,
                block_index,
                _runtime_coordinates(context),
                reference_points,
                reference_weights,
            )
            basis = geometry.basis_values
            physical_gradient = geometry.physical_gradients[local_cells]
            if basis.ndim > 2:
                basis = basis[local_cells]
            points = geometry.physical_points[local_cells]
            weights = geometry.physical_weights[local_cells]
        if physical_points is None or physical_weights is None:
            physical_points = points
            physical_weights = weights
        elif (
            points.shape != physical_points.shape
            or weights.shape != physical_weights.shape
        ):
            raise ValueError(
                "Functional input fields must share one physical quadrature layout."
            )
        local_inputs.append(local)
        local_dofs.append(dofs)
        orientations.append(orientation)
        bases.append(basis)
        gradients.append(physical_gradient)
    if physical_points is None or physical_weights is None:
        raise RuntimeError("Functional action has no input fields.")
    semantic_to_field = action.semantic_to_field
    input_indices = {
        field_name: index for index, field_name in enumerate(action.input_fields)
    }
    functional_context = FunctionalContext(
        time=context.time,
        user_args=context.user_args,
    )
    valid = jnp.asarray(workset.valid)

    def energy(*coefficients: Array) -> Array:
        jets = {}
        for specification in action.term.fields:
            field_name = semantic_to_field[specification.field_name]
            index = input_indices[field_name]
            coefficient = coefficients[index]
            basis = bases[index]
            physical_gradient = gradients[index]
            if basis.ndim in (2, 3):
                value = (
                    _interpolate_basis(basis, coefficient)
                    if specification.value
                    else None
                )
                gradient = (
                    jnp.moveaxis(
                        ein.contract(
                            "cqid,ci...->cqd...",
                            physical_gradient,
                            coefficient,
                        ),
                        2,
                        -1,
                    )
                    if specification.gradient
                    else None
                )
            else:
                value = (
                    ein.contract("cqiv,ci->cqv", basis, coefficient)
                    if specification.value
                    else None
                )
                gradient = (
                    ein.contract(
                        "cqivd,ci->cqvd",
                        physical_gradient,
                        coefficient,
                    )
                    if specification.gradient
                    else None
                )
            jets[specification.field_name] = LocalFieldJet(
                value=value,
                gradient=gradient,
            )
        density = _evaluate_functional_density(
            action.term.density,
            jets,
            LocalGeometry(
                physical_points,
                entity_indices=jnp.asarray(workset.owner_cells),
                block_name=workset.signature.block_name,
            ),
            functional_context,
            support_id=workset.signature.support_id,
            entity_set_id=workset.signature.entity_set_id,
            rule_id=workset.signature.rule_id,
        )
        if density.shape != physical_weights.shape:
            raise ValueError(
                "A cell functional density must return one scalar per quadrature point."
            )
        if jnp.iscomplexobj(density):
            raise TypeError("Finite-element functional densities must be real.")
        weighted_density = density * physical_weights
        return action.term.weight * jnp.sum(
            jnp.where(
                valid[:, None],
                weighted_density,
                jnp.zeros_like(weighted_density),
            )
        )

    return (
        energy,
        tuple(local_inputs),
        tuple(local_dofs),
        tuple(orientations),
        input_indices,
    )


def _accumulate_cell_functional_residual(
    discretization: FiniteElementDiscretization,
    state_by_field: dict[str, Array],
    residual_by_field: dict[str, Array],
    action: LocalFunctionalAction,
    workset: CompiledWorkset,
    block_index: int,
    local_cells: Array,
    context: FiniteElementExecutionContext,
    accumulation: RelationAccumulation,
    /,
) -> Array:
    energy, local_inputs, local_dofs, orientations, input_indices = (
        _cell_functional_problem(
            discretization,
            state_by_field,
            action,
            workset,
            block_index,
            local_cells,
            context,
        )
    )
    active_indices = tuple(input_indices[field] for field in action.output_fields)
    value, local_gradients = jax.value_and_grad(
        energy,
        argnums=active_indices,
    )(*local_inputs)
    valid = jnp.asarray(workset.valid)
    for output_field, input_index, local in zip(
        action.output_fields,
        active_indices,
        local_gradients,
        strict=True,
    ):
        local = jnp.where(
            valid.reshape((local.shape[0],) + (1,) * (local.ndim - 1)),
            local,
            0.0,
        )
        orientation = orientations[input_index]
        local = local * orientation.reshape(
            orientation.shape + (1,) * (local.ndim - orientation.ndim)
        )
        residual_by_field[output_field] = _scatter_local(
            residual_by_field[output_field],
            local_dofs[input_index],
            local,
            accumulation,
        )
    return value


def _exterior_functional_value(
    discretization: FiniteElementDiscretization,
    state_by_field: dict[str, Array],
    action: LocalFunctionalAction,
    workset: CompiledWorkset,
    domain: IntegrationDomain,
    context: FiniteElementExecutionContext,
    /,
    *,
    residual_by_field: dict[str, Array] | None = None,
    accumulation: RelationAccumulation = "fast",
) -> Array:
    connectivity = discretization.mesh.connectivity
    if not isinstance(connectivity, PolygonalConnectivity):
        raise ValueError(
            "Exterior functional terms require a two-dimensional polygonal mesh."
        )
    block_names = tuple(block_.name for block_ in discretization.mesh.blocks)
    block_index = block_names.index(workset.signature.block_name)
    block = discretization.mesh.blocks[block_index]
    cell_offsets = np.cumsum(
        (0,) + tuple(block_.cell_count for block_ in discretization.mesh.blocks)
    )
    rule = dict(action.rules).get(block.name, _interval_rule())
    data = _reference_rule_data(rule)
    if data.cell != "interval":
        raise ValueError("Polygon exterior functionals require an interval rule.")
    facets = jnp.asarray(domain.entity_indices, dtype=jnp.int32)
    owners = jnp.asarray(domain.owner_cells, dtype=jnp.int32)
    local_owners = owners - int(cell_offsets[block_index])
    owner_local = jnp.asarray(domain.owner_local_entities, dtype=jnp.int32)
    signs = jnp.asarray(connectivity.cell_edge_signs)
    owner_sign = signs[owners, owner_local]
    edge_points = _runtime_coordinates(context)[jnp.asarray(connectivity.edges)[facets]]
    parameter = data.points[:, 0]
    physical_points = (1.0 - parameter)[None, :, None] * edge_points[
        :, None, 0, :
    ] + parameter[None, :, None] * edge_points[:, None, 1, :]
    tangent = edge_points[:, 1] - edge_points[:, 0]
    measure = jnp.sqrt(jnp.sum(tangent**2, axis=-1))
    if action.term.normal:
        normal = jnp.stack((tangent[:, 1], -tangent[:, 0]), axis=-1)
        normal = normal / measure[:, None]
        centers = jnp.mean(_runtime_coordinates(context)[block.vertices], axis=1)
        midpoint = 0.5 * (edge_points[:, 0] + edge_points[:, 1])
        outward = jnp.sum(normal * (midpoint - centers[local_owners]), axis=-1)
        normal = jnp.where((outward < 0.0)[:, None], -normal, normal)
        normal = jnp.broadcast_to(normal[:, None, :], physical_points.shape)
    else:
        normal = None
    weights = measure[:, None] * data.weights[None, :]
    weights = _coordinate_weights(discretization, physical_points, weights, context)
    valid = jnp.asarray(workset.valid)
    semantic_to_field = action.semantic_to_field
    input_indices = {
        field_name: index for index, field_name in enumerate(action.input_fields)
    }
    active_indices = tuple(input_indices[field] for field in action.output_fields)
    functional_context = FunctionalContext(
        time=context.time,
        user_args=context.user_args,
    )
    local_inputs = []
    local_dofs = []
    orientations = []
    selected_bases = []
    for field_name in action.input_fields:
        field_index = discretization._field_index(field_name)
        dof_map = discretization.dof_maps[field_index]
        dofs = dof_map.cell_dofs[block_index][local_owners]
        orientation = dof_map.orientations[block_index][local_owners]
        local = state_by_field[field_name][dofs]
        local = local * orientation.reshape(
            orientation.shape + (1,) * (local.ndim - orientation.ndim)
        )
        selected_basis = None
        for local_facet in range(block.arity):
            for side_orientation in (-1.0, 1.0):
                active = (
                    valid
                    & (owner_local == local_facet)
                    & (owner_sign * side_orientation > 0.0)
                )
                reference_points = _polygon_side_points(
                    block.cell_kind,
                    local_facet,
                    side_orientation,
                    parameter,
                )
                geometry = discretization.evaluate_block_geometry(
                    field_name,
                    block_index,
                    _runtime_coordinates(context),
                    reference_points,
                    jnp.ones_like(data.weights),
                )
                basis = geometry.basis_values
                if basis.ndim == 2:
                    basis = jnp.broadcast_to(
                        basis,
                        (owners.shape[0],) + basis.shape,
                    )
                else:
                    basis = basis[local_owners]
                if selected_basis is None:
                    selected_basis = jnp.zeros_like(basis)
                mask = active.reshape((active.shape[0],) + (1,) * (basis.ndim - 1))
                selected_basis = jnp.where(mask, basis, selected_basis)
        if selected_basis is None:
            raise RuntimeError("Exterior functional field has no facet basis.")
        local_inputs.append(local)
        local_dofs.append(dofs)
        orientations.append(orientation)
        selected_bases.append(selected_basis)

    def energy(*coefficients: Array) -> Array:
        jets = {}
        for specification in action.term.fields:
            field_name = semantic_to_field[specification.field_name]
            index = input_indices[field_name]
            basis = selected_bases[index]
            coefficient = coefficients[index]
            if basis.ndim == 3:
                value = ein.contract("eqi,ei...->eq...", basis, coefficient)
            else:
                value = ein.contract("eqiv,ei->eqv", basis, coefficient)
            jets[specification.field_name] = LocalFieldJet(value=value)
        density = _evaluate_functional_density(
            action.term.density,
            jets,
            LocalGeometry(
                physical_points,
                normal=normal,
                entity_indices=facets,
                block_name=block.name,
            ),
            functional_context,
            support_id=workset.signature.support_id,
            entity_set_id=workset.signature.entity_set_id,
            rule_id=workset.signature.rule_id,
        )
        if density.shape != weights.shape:
            raise ValueError(
                "An exterior functional density must return one scalar per quadrature point."
            )
        if jnp.iscomplexobj(density):
            raise TypeError("Finite-element functional densities must be real.")
        weighted_density = density * weights
        return action.term.weight * jnp.sum(
            jnp.where(
                valid[:, None],
                weighted_density,
                jnp.zeros_like(weighted_density),
            )
        )

    if residual_by_field is None:
        return energy(*local_inputs)
    result, local_gradients = jax.value_and_grad(
        energy,
        argnums=active_indices,
    )(*local_inputs)
    for output_field, input_index, local in zip(
        action.output_fields,
        active_indices,
        local_gradients,
        strict=True,
    ):
        orientation = orientations[input_index]
        local = local * orientation.reshape(
            orientation.shape + (1,) * (local.ndim - orientation.ndim)
        )
        residual_by_field[output_field] = _scatter_local(
            residual_by_field[output_field],
            local_dofs[input_index],
            local,
            accumulation,
        )
    return result


def _accumulate_finite_element_workset(
    form: FiniteElementForm,
    discretization: AbstractPreparedLocalDiscretization,
    workset: CompiledWorkset,
    state_by_field: dict[str, Array],
    residual_by_field: dict[str, Array],
    accumulation: RelationAccumulation,
    context: FiniteElementExecutionContext,
    block_names: tuple[str, ...],
    cell_offsets: np.ndarray,
    /,
) -> None:
    if workset.local_region is not None:
        for raw_action_index in workset.action_index_values:
            action = form.actions[raw_action_index]
            if isinstance(action, LocalFunctionalAction):
                _value, blocks = _prepared_local_functional_value_and_residual(
                    action,
                    discretization,
                    workset,
                    state_by_field,
                    context,
                    with_residual=True,
                )
            else:
                output_field, dofs, local = _blocked_prepared_local_volume_residual(
                    action,
                    discretization,
                    workset,
                    state_by_field,
                    context,
                )
                blocks = ((output_field, dofs, local),)
            for output_field, dofs, local in blocks:
                residual_by_field[output_field] = _scatter_local(
                    residual_by_field[output_field],
                    dofs,
                    local,
                    accumulation,
                )
        return
    if not isinstance(discretization, FiniteElementDiscretization):
        raise ValueError("Facet and legacy volume worksets require finite elements.")
    block_index = block_names.index(workset.signature.block_name)
    work_cells = jnp.asarray(workset.owner_cells, dtype=jnp.int32)
    local_cells = work_cells - int(cell_offsets[block_index])
    gathers = dict(workset.gathers)
    for raw_action_index in workset.action_index_values:
        action = form.actions[raw_action_index]
        if isinstance(action, LocalFunctionalAction):
            domain = (
                _action_domain(action, discretization)
                if len(discretization.mesh.blocks) == 1
                else _workset_domain(action, discretization, workset)
            )
            if domain.kind == "cell":
                _accumulate_cell_functional_residual(
                    discretization,
                    state_by_field,
                    residual_by_field,
                    action,
                    workset,
                    block_index,
                    local_cells,
                    context,
                    accumulation,
                )
            elif domain.kind == "exterior_facet":
                _exterior_functional_value(
                    discretization,
                    state_by_field,
                    action,
                    workset,
                    domain,
                    context,
                    residual_by_field=residual_by_field,
                    accumulation=accumulation,
                )
            else:
                raise ValueError("Unsupported functional integration domain.")
            continue
        output_field = _action_output_fields(action)[0]
        output_state = state_by_field[output_field]
        output_field_index = discretization._field_index(output_field)
        output_dof_map = discretization.dof_maps[output_field_index]
        output_residual = residual_by_field[output_field]
        domain = (
            _action_domain(action, discretization)
            if len(discretization.mesh.blocks) == 1
            else _workset_domain(action, discretization, workset)
        )
        if isinstance(action, PreparedOperatorAction):
            if len(discretization.mesh.blocks) != 1:
                raise ValueError(
                    "Prepared global operator actions require one mesh block."
                )
            image = action.operator.mv(output_state.reshape((-1,))).reshape(
                output_state.shape
            )
            residual_by_field[output_field] = output_residual + image
            continue
        if isinstance(action, ExteriorNitscheAction):
            residual_by_field[output_field] = (
                output_residual
                + execute_exterior_nitsche_residual(
                    discretization,
                    output_field_index,
                    output_state,
                    action,
                    workset,
                    block_index,
                    local_cells,
                    context,
                    accumulation,
                )
            )
            continue
        if isinstance(action, GhostPenaltyFacetAction):
            residual_by_field[output_field] = (
                output_residual
                + execute_ghost_penalty_residual(
                    discretization,
                    output_field_index,
                    output_state,
                    action,
                    workset,
                    context,
                    accumulation,
                )
            )
            continue
        if isinstance(action, SIPGFacetAction):
            residual_by_field[output_field] = output_residual + _sipg_facet_residual(
                discretization,
                output_field_index,
                output_state,
                action,
                domain,
                context,
                accumulation,
            )
            continue
        if isinstance(action, BoundaryLoadAction):
            load = (
                _prepared_tensor_boundary_load(
                    discretization,
                    output_field_index,
                    output_state,
                    action,
                    workset,
                    context,
                    accumulation,
                )
                if workset.reference is not None
                else _boundary_load(
                    discretization,
                    output_field_index,
                    action,
                    domain,
                    context,
                )
            )
            residual_by_field[output_field] = output_residual - load
            continue
        if isinstance(action, ExteriorFacetAction):
            facet_residual = (
                _prepared_tensor_facet_residual(
                    discretization,
                    state_by_field,
                    output_field,
                    action,
                    workset,
                    context,
                    accumulation,
                )
                if workset.reference is not None
                else _exterior_facet_residual(
                    discretization,
                    output_field_index,
                    output_state,
                    action,
                    domain,
                    context,
                    accumulation,
                )
            )
            residual_by_field[output_field] = output_residual + facet_residual
            continue
        if isinstance(action, InteriorFacetAction):
            if workset.mortar is not None:
                if action.input_field_names != (output_field,):
                    raise ValueError("Cross-field mortar facets are not yet supported.")
                facet_residual = _mortar_facet_residual(
                    output_state,
                    action,
                    workset,
                    context,
                )
            elif workset.reference is not None:
                facet_residual = _prepared_tensor_facet_residual(
                    discretization,
                    state_by_field,
                    output_field,
                    action,
                    workset,
                    context,
                    accumulation,
                )
            else:
                if action.input_field_names != (output_field,):
                    raise ValueError(
                        "Cross-field legacy facets require prepared references."
                    )
                facet_residual = _interior_facet_residual(
                    discretization,
                    output_field_index,
                    output_state,
                    action,
                    domain,
                    context,
                    accumulation,
                )
            residual_by_field[output_field] = output_residual + facet_residual
            continue
        reference = workset.reference
        embedded_quad = workset.embedded_quadrature
        if embedded_quad is not None:
            reference_points = embedded_quad.reference_points
            reference_weights = embedded_quad.reference_weights
            (
                physical_points,
                physical_gradients,
                physical_weights,
                basis_values,
            ) = _evaluate_embedded_block_geometry(
                discretization,
                output_field,
                block_index,
                local_cells,
                embedded_quad,
                _runtime_coordinates(context),
            )
            metric = None
        elif reference is None:
            reference_points = workset.volume_points
            reference_weights = workset.volume_weights
            if reference_points is None or reference_weights is None:
                raise ValueError(
                    "Dense cell workset lost its prepared volume quadrature."
                )
            output_geometry = discretization.evaluate_block_geometry(
                output_field,
                block_index,
                _runtime_coordinates(context),
                reference_points,
                reference_weights,
            )
            physical_points = output_geometry.physical_points[local_cells]
            physical_gradients = output_geometry.physical_gradients[local_cells]
            physical_weights = output_geometry.physical_weights[local_cells]
            basis_values = output_geometry.basis_values
            if basis_values.ndim > 2:
                basis_values = basis_values[local_cells]
            metric = None
        else:
            reference_points = reference.volume_rule.points
            reference_weights = reference.volume_rule.weights
            metric = _cell_metric(
                discretization,
                block_index,
                local_cells,
                reference,
                _runtime_coordinates(context),
                workset.coordinate_tabulations[0],
            )
            physical_points = metric.physical_points
            factorized_without_test_gradients = workset.signature.local_kernel in (
                "sum_factorized",
                "collocated",
            ) and isinstance(
                action,
                (
                    DiffusionAction,
                    TensorDiffusionAction,
                    MassAction,
                    SourceAction,
                    CellEnergyAction,
                    PairwiseVolumeFluxAction,
                ),
            )
            physical_gradients = (
                None
                if factorized_without_test_gradients
                else metric.physical_gradients(reference.basis_gradients)
            )
            physical_weights = metric.weighted_measure
            basis_values = reference.basis_values
        if isinstance(action, MassAction) and embedded_quad is None:
            physical_weights = _capacity_weights(discretization, physical_weights)
            if metric is not None:
                metric = eqx.tree_at(
                    lambda value: value.weighted_measure, metric, physical_weights
                )
        dofs = gathers[output_field]
        local_state = output_state[dofs]
        output_orientation = output_dof_map.orientations[block_index][local_cells]
        local_state = local_state * output_orientation.reshape(
            output_orientation.shape + (1,) * (local_state.ndim - output_orientation.ndim)
        )
        if isinstance(action, PairwiseVolumeFluxAction):
            if reference is None or metric is None:
                raise ValueError(
                    "Pairwise volume flux requires a prepared tensor reference."
                )
            local = _pairwise_volume_residual(
                action,
                discretization,
                local_state,
                local_cells,
                reference,
                metric,
                context,
            )
        elif isinstance(action, TensorDiffusionAction):
            if local_state.ndim != 2:
                raise ValueError(
                    "TensorDiffusionAction requires a scalar finite-element field."
                )
            values = _cell_coefficient_values(
                action.diffusivity,
                discretization,
                block_index,
                workset,
                gathers,
                physical_points,
                reference_points,
                context,
                work_cells,
                value_shape=None,
            )
            dimension = physical_points.shape[-1]
            tensor = action.physical_tensor(
                values,
                dimension,
                leading_shape=physical_points.shape[:-1],
            )
            if (
                workset.signature.local_kernel in ("sum_factorized", "collocated")
                and reference is not None
                and reference.tensor_tabulation is not None
                and metric is not None
            ):
                plan = SumFactorizationPlan(reference.tensor_tabulation)
                reference_gradient = _tensor_gradient(plan, local_state)
                qshape = plan.tabulation.evaluation_shape
                inverse_jacobian = metric.inverse_jacobian.reshape(
                    (local_state.shape[0],)
                    + qshape
                    + (plan.tabulation.dimension, dimension)
                )
                tensor_grid = tensor.reshape(
                    (local_state.shape[0],) + qshape + (dimension, dimension)
                )
                weighted_measure = metric.weighted_measure.reshape(
                    (local_state.shape[0],) + qshape
                )
                reference_tensor = ein.contract(
                    "...rd,...de,...se,...->...rs",
                    inverse_jacobian,
                    tensor_grid,
                    inverse_jacobian,
                    weighted_measure,
                )
                reference_flux = ein.contract(
                    "...rs,...s->...r", reference_tensor, reference_gradient
                )
                local = _tensor_gradient_transpose(plan, reference_flux, ())
            else:
                field_gradient = ein.contract(
                    "cqid,ci->cqd", physical_gradients, local_state
                )
                local = ein.contract(
                    "cq,cqid,cqde,cqe->ci",
                    physical_weights,
                    physical_gradients,
                    tensor,
                    field_gradient,
                )
        elif isinstance(action, DiffusionAction):
            values = _cell_coefficient_values(
                action.diffusivity,
                discretization,
                block_index,
                workset,
                gathers,
                physical_points,
                reference_points,
                context,
                work_cells,
            )
            if (
                workset.signature.local_kernel in ("sum_factorized", "collocated")
                and reference is not None
                and reference.tensor_tabulation is not None
                and metric is not None
            ):
                plan = SumFactorizationPlan(reference.tensor_tabulation)
                component_shape = local_state.shape[2:]
                reference_gradient = _tensor_gradient(plan, local_state)
                qshape = plan.tabulation.evaluation_shape
                weighted_metric = metric.weighted_metric.reshape(
                    (local_state.shape[0],)
                    + qshape
                    + (1,) * len(component_shape)
                    + (plan.tabulation.dimension, plan.tabulation.dimension)
                )
                flux = ein.contract(
                    "...ab,...b->...a", weighted_metric, reference_gradient
                )
                coefficient_grid = values.reshape(
                    (local_state.shape[0],) + qshape + (1,) * (len(component_shape) + 1)
                )
                local = _tensor_gradient_transpose(
                    plan,
                    coefficient_grid * flux,
                    component_shape,
                )
            else:
                field_gradient = ein.contract(
                    "cqid,ci...->cqd...",
                    physical_gradients,
                    local_state,
                )
                local = ein.contract(
                    "cq,cq,cqid,cqd...->ci...",
                    physical_weights,
                    values,
                    physical_gradients,
                    field_gradient,
                )
        elif isinstance(action, MassAction):
            if basis_values.ndim not in (2, 3):
                raise ValueError("Built-in mass terms require a scalar reference basis.")
            values = _cell_coefficient_values(
                action.coefficient,
                discretization,
                block_index,
                workset,
                gathers,
                physical_points,
                reference_points,
                context,
                work_cells,
            )
            if (
                workset.signature.local_kernel in ("sum_factorized", "collocated")
                and reference is not None
                and reference.tensor_tabulation is not None
                and metric is not None
            ):
                plan = SumFactorizationPlan(reference.tensor_tabulation)
                component_shape = local_state.shape[2:]
                qshape = plan.tabulation.evaluation_shape
                field_value = _tensor_forward(plan, local_state)
                weight = (metric.weighted_measure * values).reshape(
                    (local_state.shape[0],) + qshape + (1,) * len(component_shape)
                )
                local = _tensor_transpose(
                    plan,
                    weight * field_value,
                    component_shape,
                )
            else:
                field_value = _interpolate_basis(basis_values, local_state)
                local = _integrate_basis_test(
                    physical_weights * values,
                    field_value,
                    basis_values,
                )
        elif isinstance(action, SourceAction):
            if basis_values.ndim not in (2, 3):
                raise ValueError(
                    "Built-in source terms require a scalar reference basis."
                )
            component_shape = output_state.shape[1:]
            values = _cell_coefficient_values(
                action.source,
                discretization,
                block_index,
                workset,
                gathers,
                physical_points,
                reference_points,
                context,
                work_cells,
                value_shape=component_shape,
            )
            if (
                workset.signature.local_kernel in ("sum_factorized", "collocated")
                and reference is not None
                and reference.tensor_tabulation is not None
                and metric is not None
            ):
                plan = SumFactorizationPlan(reference.tensor_tabulation)
                qshape = plan.tabulation.evaluation_shape
                weight = metric.weighted_measure.reshape(
                    (local_state.shape[0],) + qshape + (1,) * len(component_shape)
                )
                values_grid = values.reshape(
                    (local_state.shape[0],) + qshape + component_shape
                )
                local = -_tensor_transpose(
                    plan,
                    weight * values_grid,
                    component_shape,
                )
            else:
                local = -_integrate_basis_test(
                    physical_weights,
                    values,
                    basis_values,
                )
        elif isinstance(action, CellResidualAction):
            input_values = []
            input_gradients = []
            for input_field in action.input_fields:
                input_field_index = discretization._field_index(input_field)
                input_dof_map = discretization.dof_maps[input_field_index]
                input_dofs = gathers[input_field]
                local_input = state_by_field[input_field][input_dofs]
                input_orientation = input_dof_map.orientations[block_index][local_cells]
                local_input = local_input * input_orientation.reshape(
                    input_orientation.shape
                    + (1,) * (local_input.ndim - input_orientation.ndim)
                )
                if embedded_quad is not None:
                    (
                        _,
                        input_physical_gradients,
                        _,
                        input_basis,
                    ) = _evaluate_embedded_block_geometry(
                        discretization,
                        input_field,
                        block_index,
                        local_cells,
                        embedded_quad,
                        _runtime_coordinates(context),
                    )
                else:
                    input_geometry = discretization.evaluate_block_geometry(
                        input_field,
                        block_index,
                        _runtime_coordinates(context),
                        reference_points,
                        reference_weights,
                    )
                    input_basis = input_geometry.basis_values
                    if input_basis.ndim > 2:
                        input_basis = input_basis[local_cells]
                    input_physical_gradients = input_geometry.physical_gradients[
                        local_cells
                    ]
                if input_basis.ndim in (2, 3):
                    input_values.append(_interpolate_basis(input_basis, local_input))
                    input_gradients.append(
                        ein.contract(
                            "cqid,ci...->cqd...",
                            input_physical_gradients,
                            local_input,
                        )
                    )
                else:
                    input_values.append(
                        ein.contract(
                            "cqiv,ci->cqv",
                            input_basis,
                            local_input,
                        )
                    )
                    input_gradients.append(
                        ein.contract(
                            "cqivd,ci->cqvd",
                            input_physical_gradients,
                            local_input,
                        )
                    )
            if isinstance(action.kernel, LinearElasticityKernel):
                lam_values = _cell_coefficient_values(
                    action.kernel.lame_lambda,
                    discretization,
                    block_index,
                    workset,
                    gathers,
                    physical_points,
                    reference_points,
                    context,
                    work_cells,
                )
                mu_values = _cell_coefficient_values(
                    action.kernel.shear_modulus,
                    discretization,
                    block_index,
                    workset,
                    gathers,
                    physical_points,
                    reference_points,
                    context,
                    work_cells,
                )
                workset_valid = jnp.asarray(workset.valid, dtype=jnp.bool_)
                if embedded_quad is not None:
                    emb_valid = jnp.asarray(embedded_quad.valid, dtype=jnp.bool_)
                    cell_valid = workset_valid & jnp.any(emb_valid, axis=-1)
                    quad_valid = cell_valid[:, None] & emb_valid
                else:
                    cell_valid = workset_valid
                    quad_valid = jnp.broadcast_to(
                        cell_valid[:, None], physical_weights.shape
                    )
                local = _execute_linear_elasticity_residual(
                    action.kernel,
                    input_gradients,
                    lam_values,
                    mu_values,
                    physical_weights,
                    physical_gradients,
                    cell_valid,
                    quad_valid,
                )
            elif isinstance(action.kernel, FBarHyperelasticKernel):
                workset_valid = jnp.asarray(workset.valid, dtype=jnp.bool_)
                if embedded_quad is not None:
                    cell_valid = workset_valid & jnp.any(
                        jnp.asarray(embedded_quad.valid, dtype=jnp.bool_), axis=-1
                    )
                else:
                    cell_valid = workset_valid
                local = _execute_f_bar_residual(
                    action.kernel,
                    input_values,
                    input_gradients,
                    physical_points,
                    physical_weights,
                    basis_values,
                    physical_gradients,
                    context,
                    cell_valid,
                    entity_indices=work_cells,
                    support_id=workset.signature.support_id,
                    entity_set_id=workset.signature.entity_set_id,
                    rule_id=workset.signature.rule_id,
                )
            else:
                local = jnp.asarray(
                    action.kernel(
                        tuple(input_values),
                        tuple(input_gradients),
                        physical_points,
                        physical_weights,
                        basis_values,
                        physical_gradients,
                        context,
                    )
                )
            if local.shape != local_state.shape:
                raise ValueError(
                    "Cell residual kernel must return one local test residual "
                    "per selected cell and output-field DOF."
                )
        elif isinstance(action, CellEnergyAction):
            if (
                workset.signature.local_kernel in ("sum_factorized", "collocated")
                and reference is not None
                and reference.tensor_tabulation is not None
                and metric is not None
            ):
                plan = SumFactorizationPlan(reference.tensor_tabulation)
                qshape = plan.tabulation.evaluation_shape
                component_shape = local_state.shape[2:]
                inverse_jacobian = metric.inverse_jacobian.reshape(
                    (local_state.shape[0],)
                    + qshape
                    + (1,) * len(component_shape)
                    + (
                        plan.tabulation.dimension,
                        metric.physical_points.shape[-1],
                    )
                )

                def energy(local_coefficients: Array) -> Array:
                    values_grid = _tensor_forward(plan, local_coefficients)
                    reference_gradient = _tensor_gradient(plan, local_coefficients)
                    physical_gradient = ein.contract(
                        "...r,...rd->...d",
                        reference_gradient,
                        inverse_jacobian,
                    )
                    physical_gradient = jnp.moveaxis(
                        physical_gradient,
                        -1,
                        1 + plan.tabulation.dimension,
                    )
                    values_ = values_grid.reshape(
                        (local_state.shape[0], -1) + component_shape
                    )
                    gradients_ = physical_gradient.reshape(
                        (
                            local_state.shape[0],
                            -1,
                            metric.physical_points.shape[-1],
                        )
                        + component_shape
                    )
                    density = jnp.asarray(
                        action.density(
                            values_,
                            gradients_,
                            physical_points,
                            context,
                        )
                    )
                    if density.shape != physical_weights.shape:
                        raise ValueError(
                            "Cell energy density must return one scalar per selected quadrature point."
                        )
                    return jnp.sum(density * physical_weights)

            else:

                def energy(local_coefficients: Array) -> Array:
                    if basis_values.ndim in (2, 3):
                        values_ = _interpolate_basis(basis_values, local_coefficients)
                        gradients_ = ein.contract(
                            "cqid,ci...->cqd...",
                            physical_gradients,
                            local_coefficients,
                        )
                    else:
                        values_ = ein.contract(
                            "cqiv,ci->cqv",
                            basis_values,
                            local_coefficients,
                        )
                        gradients_ = ein.contract(
                            "cqivd,ci->cqvd",
                            physical_gradients,
                            local_coefficients,
                        )
                    density = jnp.asarray(
                        action.density(
                            values_,
                            gradients_,
                            physical_points,
                            context,
                        )
                    )
                    if density.shape != physical_weights.shape:
                        raise ValueError(
                            "Cell energy density must return one scalar per selected quadrature point."
                        )
                    return jnp.sum(density * physical_weights)

            local = jax.grad(energy)(local_state)
        elif isinstance(action, CellBilinearAction):
            matrix = jnp.asarray(
                action.kernel(
                    physical_points,
                    physical_weights,
                    basis_values,
                    physical_gradients,
                    context,
                )
            )
            expected_prefix = (
                local_state.shape[0],
                local_state.shape[1],
                local_state.shape[1],
            )
            if matrix.shape != expected_prefix:
                raise ValueError(
                    "Cell bilinear kernel must return shape (cells, local_dofs, local_dofs)."
                )
            local = ein.contract(
                "cij,cj...->ci...",
                matrix,
                local_state,
            )
        else:
            raise TypeError("Unsupported finite-element term.")
        local = jnp.where(
            jnp.asarray(workset.valid).reshape(
                (local.shape[0],) + (1,) * (local.ndim - 1)
            ),
            local,
            0.0,
        )
        local = local * output_orientation.reshape(
            output_orientation.shape + (1,) * (local.ndim - output_orientation.ndim)
        )
        residual_by_field[output_field] = _scatter_local(
            output_residual,
            dofs,
            local,
            accumulation,
        )


def _full_residual(
    form: FiniteElementForm,
    discretization: AbstractPreparedLocalDiscretization,
    workset_program: WorksetProgram,
    state: Array | tuple[Array, ...],
    accumulation: RelationAccumulation,
    context: FiniteElementExecutionContext,
    /,
) -> Array | tuple[Array, ...]:
    states = state if isinstance(state, tuple) else (state,)
    if len(states) != len(form.field_names):
        raise ValueError("Finite-element state blocks must match form fields.")
    bindings = {
        name: discretization.local_field_binding(name) for name in form.field_names
    }
    state_by_field = {
        name: bindings[name].flatten(value)
        for name, value in zip(form.field_names, states, strict=True)
    }
    residual_by_field = {
        field_name: jnp.zeros_like(value) for field_name, value in state_by_field.items()
    }
    if isinstance(discretization, FiniteElementDiscretization):
        block_names = tuple(block.name for block in discretization.mesh.blocks)
        cell_offsets = np.cumsum(
            np.asarray(
                (0,) + tuple(block.cell_count for block in discretization.mesh.blocks),
                dtype=np.int32,
            )
        )
    else:
        block_names = ()
        cell_offsets = np.empty((0,), dtype=np.int32)
    for workset in workset_program.worksets:
        _accumulate_finite_element_workset(
            form,
            discretization,
            workset,
            state_by_field,
            residual_by_field,
            accumulation,
            context,
            block_names,
            cell_offsets,
        )
    residuals = tuple(
        DualSpace(
            discretization.field_spaces[discretization._field_index(name)].vector_space
        ).validate(bindings[name].unflatten(residual_by_field[name]))
        for name in form.field_names
    )
    return residuals[0] if len(residuals) == 1 else residuals


def _polygon_side_points(
    cell_kind: str,
    local_facet: int,
    orientation: float,
    parameter: Array,
    /,
) -> Array:
    local_parameter = parameter if orientation > 0.0 else 1.0 - parameter
    if cell_kind == "triangle":
        if local_facet == 0:
            return jnp.stack((local_parameter, jnp.zeros_like(local_parameter)), axis=-1)
        if local_facet == 1:
            return jnp.stack((1.0 - local_parameter, local_parameter), axis=-1)
        if local_facet == 2:
            return jnp.stack(
                (jnp.zeros_like(local_parameter), 1.0 - local_parameter), axis=-1
            )
    elif cell_kind == "quadrilateral":
        if local_facet == 0:
            return jnp.stack((local_parameter, jnp.zeros_like(local_parameter)), axis=-1)
        if local_facet == 1:
            return jnp.stack((jnp.ones_like(local_parameter), local_parameter), axis=-1)
        if local_facet == 2:
            return jnp.stack(
                (1.0 - local_parameter, jnp.ones_like(local_parameter)), axis=-1
            )
        if local_facet == 3:
            return jnp.stack(
                (jnp.zeros_like(local_parameter), 1.0 - local_parameter), axis=-1
            )
    raise ValueError("SIPG supports triangle Pk or quadrilateral Qk facets.")


def _canonicalize_facet(values: Array, permutations: Array, /) -> Array:
    return jax.vmap(
        lambda value, permutation: jnp.zeros_like(value).at[permutation].set(value)
    )(values, permutations)


def _localize_facet(values: Array, permutations: Array, /) -> Array:
    return jax.vmap(lambda value, permutation: value[permutation])(values, permutations)


def _facet_point_permutations(
    connectivity: IntervalConnectivity
    | PolygonalConnectivity
    | TetrahedralConnectivity
    | HexahedralConnectivity
    | PolyhedralConnectivity
    | SimplicialConnectivity,
    workset: CompiledWorkset,
    cells: Array,
    local_facet: int,
    facet_reference: FiniteElementFacetReference,
    /,
    *,
    neighbor: bool,
) -> Array:
    count = cells.shape[0]
    if neighbor and workset.neighbor_trace_permutations.shape[1] != 0:
        supplied = workset.neighbor_trace_permutations
        if supplied.shape[1] != facet_reference.points.shape[0]:
            raise ValueError(
                "Compiled neighbor trace permutation width does not match the rule."
            )
        if isinstance(connectivity, HexahedralConnectivity):
            routes = workset.owner_point_permutations[local_facet]
            owner_to_canonical = routes[jnp.arange(count), workset.owner_local_entities]
        else:
            identity = jnp.arange(facet_reference.points.shape[0], dtype=jnp.int32)
            owner_to_canonical = jnp.where(
                (workset.owner_permutations > 0)[:, None],
                identity[None],
                identity[::-1][None],
            )
        inverse_supplied = jax.vmap(
            lambda permutation: (
                jnp.zeros_like(permutation)
                .at[permutation]
                .set(jnp.arange(permutation.shape[0], dtype=jnp.int32))
            )
        )(supplied)
        return jnp.take_along_axis(owner_to_canonical, inverse_supplied, axis=1)
    if isinstance(connectivity, HexahedralConnectivity):
        routes = (
            workset.neighbor_point_permutations
            if neighbor
            else workset.owner_point_permutations
        )
        return routes[local_facet][:, local_facet]
    raw = workset.neighbor_permutations if neighbor else workset.owner_permutations
    if raw.ndim == 1:
        identity = jnp.arange(facet_reference.points.shape[0], dtype=jnp.int32)
        reverse = identity[::-1]
        return jnp.where((raw > 0)[:, None], identity[None], reverse[None])
    return jnp.broadcast_to(
        jnp.arange(facet_reference.points.shape[0], dtype=jnp.int32),
        (count, facet_reference.points.shape[0]),
    )


def _certified_facet_geometry(
    metrics: MappedTensorMetrics,
    reference: PreparedFiniteElementReference,
    facet: FiniteElementFacetReference,
    cells: Array,
    local_facet: int,
    /,
) -> tuple[Array, Array]:
    reference_nodes = jnp.asarray(reference.element.reference_nodes)
    dimension = reference_nodes.shape[1]
    axis, side = tensor_local_face(reference.element.cell_kind, int(local_facet))
    node_count = int(round(reference.element.local_dof_count ** (1.0 / dimension)))
    nodal_shape = (node_count,) * dimension
    reference_grid = reference_nodes.reshape(nodal_shape + (dimension,))
    face_nodes = jnp.take(
        reference_grid,
        0 if side == 0 else -1,
        axis=axis,
    ).reshape((-1, dimension))
    facet_points = jnp.asarray(facet.points)
    distances = jnp.max(
        jnp.abs(facet_points[:, None, :] - face_nodes[None, :, :]), axis=-1
    )
    permutation = jnp.argmin(distances, axis=1).astype(jnp.int32)
    physical_points = metrics.face_coordinates[axis][cells, side].reshape(
        (cells.shape[0], -1, dimension)
    )
    scaled_normal = metrics.face_scaled_normals[axis][cells, side].reshape(
        (cells.shape[0], -1, dimension)
    )
    return (
        jnp.take(physical_points, permutation, axis=1),
        jnp.take(scaled_normal, permutation, axis=1),
    )


def _prepared_facet_side(
    discretization: FiniteElementDiscretization,
    field_index: int,
    state: Array | None,
    workset: CompiledWorkset,
    cells: Array,
    local_facet: int,
    context: FiniteElementExecutionContext,
    /,
    *,
    neighbor: bool,
) -> _PreparedFacetSide:
    block_names = tuple(block.name for block in discretization.mesh.blocks)
    block_name = (
        workset.signature.neighbor_block_name
        if neighbor
        else workset.signature.block_name
    )
    if block_name is None:
        raise ValueError("Prepared neighbor facet is missing its mesh block identity.")
    block_index = block_names.index(block_name)
    offsets = np.cumsum(
        (0,) + tuple(block.cell_count for block in discretization.mesh.blocks)
    )
    local_cells = cells - int(offsets[block_index])
    reference = workset.neighbor_reference if neighbor else workset.reference
    if reference is None:
        raise ValueError("Prepared facet execution requires a prepared reference.")
    facet = reference.facets[int(local_facet)]
    if isinstance(context.metric_data, MappedTensorMetrics):
        physical_points, scaled_normal = _certified_facet_geometry(
            context.metric_data,
            reference,
            facet,
            cells,
            local_facet,
        )
        surface_jacobian = jnp.linalg.norm(scaled_normal, axis=-1)
        normal = scaled_normal / surface_jacobian[..., None]
        physical_weights = surface_jacobian * facet.weights[None, :]
    else:
        tabulations = (
            workset.neighbor_coordinate_tabulations
            if neighbor
            else workset.coordinate_tabulations
        )
        coordinate_basis, coordinate_gradients = tabulations[local_facet]
        coordinate_routes = discretization.coordinate_dofs[block_index][local_cells]
        metric = FiniteElementMetricData(
            coordinate_basis,
            coordinate_gradients,
            _runtime_coordinates(context)[coordinate_routes],
            facet.weights,
        )
        facet_metric = FiniteElementFacetMetricData(
            metric,
            facet.normals,
            facet.weights,
        )
        physical_points = facet_metric.physical_points
        physical_weights = facet_metric.physical_weights
        normal = facet_metric.normal
    physical_weights = _coordinate_weights(
        discretization, physical_points, physical_weights, context
    )
    dof_map = discretization.dof_maps[field_index]
    dofs = dof_map.cell_dofs[block_index][local_cells]
    orientation = dof_map.orientations[block_index][local_cells]
    if state is None:
        trace = None
    else:
        local_state = state[dofs] * orientation.reshape(
            orientation.shape + (1,) * (state[dofs].ndim - orientation.ndim)
        )
        trace = ein.contract("qi,ei...->eq...", facet.basis_values, local_state)
    permutations = _facet_point_permutations(
        discretization.mesh.connectivity,
        workset,
        cells,
        local_facet,
        facet,
        neighbor=neighbor,
    )
    return (
        facet,
        dofs,
        orientation,
        permutations,
        None if trace is None else _canonicalize_facet(trace, permutations),
        _canonicalize_facet(physical_points, permutations),
        _canonicalize_facet(physical_weights, permutations),
        _canonicalize_facet(normal, permutations),
    )


def _prepared_tensor_facet_residual(
    discretization: FiniteElementDiscretization,
    state_by_field: dict[str, Array],
    output_field: str,
    action: InteriorFacetAction | ExteriorFacetAction,
    workset: CompiledWorkset,
    context: FiniteElementExecutionContext,
    accumulation: RelationAccumulation,
    /,
) -> Array:
    reference = workset.reference
    if reference is None:
        raise ValueError("Prepared tensor facet execution requires a reference.")
    block_names = tuple(block.name for block in discretization.mesh.blocks)
    owner_block_index = block_names.index(workset.signature.block_name)
    neighbor_block_index = (
        None
        if workset.signature.neighbor_block_name is None
        else block_names.index(workset.signature.neighbor_block_name)
    )
    if isinstance(action, InteriorFacetAction) and neighbor_block_index is None:
        raise ValueError("Prepared interior facet is missing its neighbor block.")
    output_index = discretization._field_index(output_field)
    output_state = state_by_field[output_field]
    output_owner_element = discretization.elements[output_index][owner_block_index]
    output_neighbor_element = (
        None
        if neighbor_block_index is None
        else discretization.elements[output_index][neighbor_block_index]
    )
    for input_field in action.input_field_names:
        input_index = discretization._field_index(input_field)
        input_owner_element = discretization.elements[input_index][owner_block_index]
        input_neighbor_element = (
            None
            if neighbor_block_index is None
            else discretization.elements[input_index][neighbor_block_index]
        )
        if input_owner_element.element_id != output_owner_element.element_id or (
            output_neighbor_element is not None
            and input_neighbor_element is not None
            and input_neighbor_element.element_id != output_neighbor_element.element_id
        ):
            raise ValueError(
                "Prepared cross-field facets require shared side-specific reference elements."
            )
    owners = jnp.asarray(workset.owner_cells, dtype=jnp.int32)
    neighbors = jnp.maximum(jnp.asarray(workset.neighbor_cells, dtype=jnp.int32), 0)
    owner_local = jnp.asarray(workset.owner_local_entities, dtype=jnp.int32)
    neighbor_local = jnp.asarray(workset.neighbor_local_entities, dtype=jnp.int32)
    valid = jnp.asarray(workset.valid)
    count = owners.shape[0]
    point_count = reference.facets[0].points.shape[0]
    output_component_shape = output_state.shape[1:]
    output_trace_shape = (count, point_count) + output_component_shape
    physical_points = jnp.zeros(
        (count, point_count, _runtime_coordinates(context).shape[-1]),
        dtype=_runtime_coordinates(context).dtype,
    )
    physical_weights = jnp.zeros(
        (count, point_count), dtype=_runtime_coordinates(context).dtype
    )
    normal = jnp.zeros_like(physical_points)
    plus_sides = []
    minus_sides = []
    for local_facet in range(len(reference.facets)):
        plus = _prepared_facet_side(
            discretization,
            output_index,
            None,
            workset,
            owners,
            local_facet,
            context,
            neighbor=False,
        )
        active = valid & (owner_local == local_facet)
        point_mask = active[:, None, None]
        scalar_mask = active[:, None]
        physical_points = jnp.where(point_mask, plus[5], physical_points)
        physical_weights = jnp.where(scalar_mask, plus[6], physical_weights)
        normal = jnp.where(point_mask, plus[7], normal)
        plus_sides.append(plus)
        if isinstance(action, InteriorFacetAction):
            minus_sides.append(
                _prepared_facet_side(
                    discretization,
                    output_index,
                    None,
                    workset,
                    neighbors,
                    local_facet,
                    context,
                    neighbor=True,
                )
            )

    def traces(field_name: str, /, *, neighbor: bool = False) -> Array:
        field_index = discretization._field_index(field_name)
        state = state_by_field[field_name]
        component_shape = state.shape[1:]
        values = jnp.zeros((count, point_count) + component_shape, dtype=state.dtype)
        cells = neighbors if neighbor else owners
        local_entities = neighbor_local if neighbor else owner_local
        for local_facet in range(len(reference.facets)):
            side = _prepared_facet_side(
                discretization,
                field_index,
                state,
                workset,
                cells,
                local_facet,
                context,
                neighbor=neighbor,
            )
            active = valid & (local_entities == local_facet)
            mask = active.reshape((count, 1) + (1,) * len(component_shape))
            trace = side[4]
            # A side built from a supplied state always carries its trace.
            if not (trace is not None):
                raise RuntimeError("Internal invariant failed: trace is not None.")
            values = jnp.where(mask, trace, values)
        return values

    plus_values = tuple(traces(field) for field in action.input_field_names)
    if isinstance(action, InteriorFacetAction):
        minus_values = tuple(
            traces(field, neighbor=True) for field in action.input_field_names
        )
        plus_flux, minus_flux = action.kernel(
            plus_values,
            minus_values,
            physical_points,
            physical_weights,
            normal,
            context,
        )
        plus_flux = jnp.asarray(plus_flux)
        minus_flux = jnp.asarray(minus_flux)
        if (
            plus_flux.shape != output_trace_shape
            or minus_flux.shape != output_trace_shape
        ):
            raise ValueError(
                "Interior facet kernel must return output-field trace shapes."
            )
    else:
        plus_flux = jnp.asarray(
            action.kernel(
                plus_values,
                physical_points,
                physical_weights,
                normal,
                context,
            )
        )
        if plus_flux.shape != output_trace_shape:
            raise ValueError(
                "Exterior facet kernel must return the output-field trace shape."
            )
        minus_flux = None
    weighted_plus = (
        physical_weights.reshape(
            (count, point_count) + (1,) * len(output_component_shape)
        )
        * plus_flux
    )
    result = jnp.zeros_like(output_state)
    for local_facet, plus in enumerate(plus_sides):
        active = valid & (owner_local == local_facet)
        local_flux = _localize_facet(weighted_plus, plus[3])
        local = ein.contract("qi,eq...->ei...", plus[0].basis_values, local_flux)
        local = jnp.where(
            active.reshape((count, 1) + (1,) * len(output_component_shape)),
            local,
            0.0,
        )
        local = local * plus[2].reshape(
            plus[2].shape + (1,) * (local.ndim - plus[2].ndim)
        )
        result = _scatter_local(result, plus[1], local, accumulation)
    if minus_flux is not None:
        weighted_minus = (
            physical_weights.reshape(
                (count, point_count) + (1,) * len(output_component_shape)
            )
            * minus_flux
        )
        for local_facet, minus in enumerate(minus_sides):
            active = valid & (neighbor_local == local_facet)
            local_flux = _localize_facet(weighted_minus, minus[3])
            local = ein.contract("qi,eq...->ei...", minus[0].basis_values, local_flux)
            local = jnp.where(
                active.reshape((count, 1) + (1,) * len(output_component_shape)),
                local,
                0.0,
            )
            local = local * minus[2].reshape(
                minus[2].shape + (1,) * (local.ndim - minus[2].ndim)
            )
            result = _scatter_local(result, minus[1], local, accumulation)
    return result


def _sipg_facet_residual(
    discretization: FiniteElementDiscretization,
    field_index: int,
    state: Array,
    action: SIPGFacetAction,
    domain: IntegrationDomain,
    context: FiniteElementExecutionContext,
    accumulation: RelationAccumulation,
    /,
) -> Array:
    connectivity = discretization.mesh.connectivity
    if not isinstance(connectivity, PolygonalConnectivity):
        raise TypeError("Executable SIPG currently requires a polygonal mesh.")
    if len(discretization.mesh.blocks) != 1:
        raise ValueError(
            "Executable SIPG currently requires one homogeneous polygonal block."
        )
    dof_map = discretization.dof_maps[field_index]
    if dof_map.association != "cell":
        raise ValueError("SIPG requires a discontinuous cell-local field.")
    element = discretization.elements[field_index][0]
    if element.continuity != "discontinuous" or element.value_spec.form_type.degree != 0:
        raise ValueError("SIPG requires an L2-conforming discontinuous element.")
    block = discretization.mesh.blocks[0]
    rule = _interval_rule() if not action.rules else action.rules[0][1]
    rule_data = _reference_rule_data(rule)
    if rule_data.cell != "interval":
        raise ValueError("SIPG polygon facets require an interval rule.")
    facets = jnp.asarray(domain.entity_indices, dtype=jnp.int32)
    owners = jnp.asarray(domain.owner_cells, dtype=jnp.int32)
    neighbors = jnp.asarray(domain.neighbor_cells, dtype=jnp.int32)
    owner_local = jnp.asarray(domain.owner_local_entities, dtype=jnp.int32)
    neighbor_local = jnp.asarray(domain.neighbor_local_entities, dtype=jnp.int32)
    edge_signs = jnp.asarray(connectivity.cell_edge_signs)
    owner_sign = edge_signs[owners, owner_local]
    safe_neighbors = jnp.maximum(neighbors, 0)
    neighbor_sign = edge_signs[safe_neighbors, jnp.maximum(neighbor_local, 0)]
    edge_vertices = jnp.asarray(connectivity.edges, dtype=jnp.int32)[facets]
    edge_points = _runtime_coordinates(context)[edge_vertices]
    parameter = rule_data.points[:, 0]
    physical_points = (1.0 - parameter)[None, :, None] * edge_points[
        :, None, 0, :
    ] + parameter[None, :, None] * edge_points[:, None, 1, :]
    tangent = edge_points[:, 1] - edge_points[:, 0]
    facet_measure = jnp.sqrt(jnp.sum(tangent**2, axis=-1))
    facet_measure = eqx.error_if(
        facet_measure,
        jnp.any(~jnp.isfinite(facet_measure) | (facet_measure <= 0.0)),
        "SIPG facets require positive finite measure.",
    )
    normal = jnp.stack((tangent[:, 1], -tangent[:, 0]), axis=-1)
    normal = normal / facet_measure[:, None]
    cell_centers = jnp.mean(
        _runtime_coordinates(context)[block.vertices],
        axis=1,
    )
    midpoint = 0.5 * (edge_points[:, 0] + edge_points[:, 1])
    outward = jnp.sum(normal * (midpoint - cell_centers[owners]), axis=-1)
    normal = jnp.where((outward < 0.0)[:, None], -normal, normal)
    facet_weights = facet_measure[:, None] * rule_data.weights[None, :]
    facet_weights = _coordinate_weights(
        discretization, physical_points, facet_weights, context
    )
    normal_at_points = jnp.broadcast_to(
        normal[:, None, :],
        physical_points.shape,
    )
    measure_at_points = jnp.broadcast_to(
        facet_measure[:, None],
        physical_points.shape[:-1],
    )
    cell_geometry = discretization.evaluate_block_geometry(
        _action_output_fields(action)[0],
        0,
        _runtime_coordinates(context),
        discretization.block_geometries[field_index][0].reference_points,
        discretization.block_geometries[field_index][0].reference_weights,
    )
    cell_measure = cell_geometry.measure
    coordinate_measure = discretization.coordinate_measure
    if coordinate_measure is not None and coordinate_measure.kind != "cartesian":
        factor = coordinate_measure.factor(
            cell_geometry.physical_points, frame=coordinate_measure.frame
        )
        # Penalty height is a meridional length, not a rotated volume/edge ratio.
        cell_measure = jnp.sum(cell_geometry.physical_weights / factor, axis=-1)
    plus_height = 2.0 * cell_measure[owners] / facet_measure
    diffusivity_entities = (
        facets if action.diffusivity.entity_set_id == domain.entity_set_id else owners
    )
    diffusivity_entity_set = (
        domain.entity_set_id
        if action.diffusivity.entity_set_id == domain.entity_set_id
        else discretization.cell_domain.entity_set_id
    )
    plus_diffusivity = _coefficient_values(
        action.diffusivity,
        physical_points,
        context,
        entity_indices=diffusivity_entities,
        support_id=domain.support_id,
        entity_set_id=diffusivity_entity_set,
        rule_id=action.diffusivity.rule_id,
        side="plus",
    )
    plus_diffusivity = eqx.error_if(
        plus_diffusivity,
        jnp.any(~jnp.isfinite(plus_diffusivity) | (plus_diffusivity <= 0.0)),
        "SIPG diffusivity must be positive and finite.",
    )

    def side_data(
        local_facet: int, orientation: float, cells: Array
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        reference_points = _polygon_side_points(
            block.cell_kind,
            local_facet,
            orientation,
            parameter,
        )
        geometry = discretization.evaluate_block_geometry(
            _action_output_fields(action)[0],
            0,
            _runtime_coordinates(context),
            reference_points,
            jnp.ones_like(rule_data.weights),
        )
        if geometry.basis_values.ndim != 2:
            raise ValueError("SIPG currently requires scalar discontinuous elements.")
        basis = geometry.basis_values
        gradients = geometry.physical_gradients[cells]
        dofs = dof_map.cell_dofs[0][cells]
        orientation_values = dof_map.orientations[0][cells]
        local_state = state[dofs] * orientation_values
        value = ein.contract("qi,ei->eq", basis, local_state)
        gradient = ein.contract("eqid,ei->eqd", gradients, local_state)
        return basis, gradients, dofs, orientation_values, value, gradient

    result = jnp.zeros_like(state)
    orientations = (-1.0, 1.0)
    if domain.kind == "interior_facet":
        minus_height = 2.0 * cell_measure[safe_neighbors] / facet_measure
        minus_diffusivity = _coefficient_values(
            action.diffusivity,
            physical_points,
            context,
            entity_indices=(
                facets
                if action.diffusivity.entity_set_id == domain.entity_set_id
                else safe_neighbors
            ),
            support_id=domain.support_id,
            entity_set_id=diffusivity_entity_set,
            rule_id=action.diffusivity.rule_id,
            side="minus",
        )
        minus_diffusivity = eqx.error_if(
            minus_diffusivity,
            jnp.any(~jnp.isfinite(minus_diffusivity) | (minus_diffusivity <= 0.0)),
            "SIPG diffusivity must be positive and finite.",
        )
        denominator = plus_diffusivity + minus_diffusivity
        plus_weight = minus_diffusivity / denominator
        minus_weight = plus_diffusivity / denominator
        penalty = action.penalty_policy.evaluate(
            element.degree,
            element.degree,
            plus_height[:, None],
            minus_height[:, None],
            plus_diffusivity,
            minus_diffusivity,
        )
        for plus_local_facet in range(block.arity):
            for plus_orientation in orientations:
                plus_mask = (owner_local == plus_local_facet) & (
                    owner_sign * plus_orientation > 0.0
                )
                (
                    plus_basis,
                    plus_gradients,
                    plus_dofs,
                    plus_dof_orientation,
                    plus_value,
                    plus_gradient,
                ) = side_data(plus_local_facet, plus_orientation, owners)
                for minus_local_facet in range(block.arity):
                    for minus_orientation in orientations:
                        active = (
                            plus_mask
                            & (neighbor_local == minus_local_facet)
                            & (neighbor_sign * minus_orientation > 0.0)
                        )
                        (
                            minus_basis,
                            minus_gradients,
                            minus_dofs,
                            minus_dof_orientation,
                            minus_value,
                            minus_gradient,
                        ) = side_data(
                            minus_local_facet,
                            minus_orientation,
                            safe_neighbors,
                        )
                        jet = FacetJet(
                            plus_value,
                            minus_value,
                            plus_gradient,
                            minus_gradient,
                            normal_at_points,
                            measure_at_points,
                        )
                        average_flux = (
                            plus_weight * plus_diffusivity * jet.plus_normal_derivative
                            + minus_weight
                            * minus_diffusivity
                            * jet.minus_normal_derivative
                        )
                        plus_test_normal = jnp.sum(
                            plus_gradients * normal_at_points[:, :, None, :],
                            axis=-1,
                        )
                        minus_test_normal = jnp.sum(
                            minus_gradients * normal_at_points[:, :, None, :],
                            axis=-1,
                        )
                        plus_density = (-average_flux + penalty * jet.jump)[
                            :, :, None
                        ] * plus_basis[None] - (
                            plus_weight * plus_diffusivity * jet.jump
                        )[:, :, None] * plus_test_normal
                        minus_density = (average_flux - penalty * jet.jump)[
                            :, :, None
                        ] * minus_basis[None] - (
                            minus_weight * minus_diffusivity * jet.jump
                        )[:, :, None] * minus_test_normal
                        weights = facet_weights * active[:, None]
                        plus_residual = ein.contract("eq,eqi->ei", weights, plus_density)
                        minus_residual = ein.contract(
                            "eq,eqi->ei", weights, minus_density
                        )
                        result = _scatter_local(
                            result,
                            plus_dofs,
                            plus_residual * plus_dof_orientation,
                            accumulation,
                        )
                        result = _scatter_local(
                            result,
                            minus_dofs,
                            minus_residual * minus_dof_orientation,
                            accumulation,
                        )
        return result
    boundary = action.boundary
    if boundary is None:
        raise ValueError("Exterior SIPG facets require boundary data.")
    boundary_value = _coefficient_values(
        boundary.value,
        physical_points,
        context,
        entity_indices=facets,
        support_id=domain.support_id,
        entity_set_id=domain.entity_set_id,
        rule_id=boundary.value.rule_id,
        side="plus",
    )
    penalty = (
        action.penalty_policy
        if boundary.penalty_policy is None
        else boundary.penalty_policy
    ).evaluate(
        element.degree,
        element.degree,
        plus_height[:, None],
        plus_height[:, None],
        plus_diffusivity,
        plus_diffusivity,
    )
    robin = None
    if boundary.robin_coefficient is not None:
        robin = _coefficient_values(
            boundary.robin_coefficient,
            physical_points,
            context,
            entity_indices=facets,
            support_id=domain.support_id,
            entity_set_id=domain.entity_set_id,
            rule_id=boundary.robin_coefficient.rule_id,
            side="plus",
        )
        robin = eqx.error_if(
            robin,
            jnp.any(~jnp.isfinite(robin) | (robin < 0.0)),
            "Robin coefficients must be nonnegative and finite.",
        )
    for plus_local_facet in range(block.arity):
        for plus_orientation in orientations:
            active = (owner_local == plus_local_facet) & (
                owner_sign * plus_orientation > 0.0
            )
            (
                plus_basis,
                plus_gradients,
                plus_dofs,
                plus_dof_orientation,
                plus_value,
                plus_gradient,
            ) = side_data(plus_local_facet, plus_orientation, owners)
            plus_normal_derivative = jnp.sum(
                plus_gradient * normal_at_points,
                axis=-1,
            )
            if boundary.kind == "dirichlet":
                difference = plus_value - boundary_value
                test_normal = jnp.sum(
                    plus_gradients * normal_at_points[:, :, None, :],
                    axis=-1,
                )
                density = (
                    -plus_diffusivity * plus_normal_derivative + penalty * difference
                )[:, :, None] * plus_basis[None] - (plus_diffusivity * difference)[
                    :, :, None
                ] * test_normal
            elif boundary.kind == "neumann":
                density = -boundary_value[:, :, None] * plus_basis[None]
            else:
                if robin is None:
                    raise ValueError("Robin SIPG data require a coefficient.")
                density = (robin * plus_value - boundary_value)[:, :, None] * plus_basis[
                    None
                ]
            weights = facet_weights * active[:, None]
            plus_residual = ein.contract("eq,eqi->ei", weights, density)
            result = _scatter_local(
                result,
                plus_dofs,
                plus_residual * plus_dof_orientation,
                accumulation,
            )
    return result


def _cell_local_interior_facet_residual(
    discretization: FiniteElementDiscretization,
    field_index: int,
    state: Array,
    action: InteriorFacetAction,
    domain: IntegrationDomain,
    context: FiniteElementExecutionContext,
    accumulation: RelationAccumulation,
    /,
) -> Array:
    connectivity = discretization.mesh.connectivity
    if (
        not isinstance(connectivity, PolygonalConnectivity)
        or len(discretization.mesh.blocks) != 1
    ):
        raise ValueError(
            "Cell-local numerical fluxes require one homogeneous polygonal block."
        )
    block = discretization.mesh.blocks[0]
    dof_map = discretization.dof_maps[field_index]
    rule = _interval_rule() if not action.rules else action.rules[0][1]
    data = _reference_rule_data(rule)
    if data.cell != "interval":
        raise ValueError("Polygon numerical fluxes require an interval rule.")
    facets = jnp.asarray(domain.entity_indices, dtype=jnp.int32)
    owners = jnp.asarray(domain.owner_cells, dtype=jnp.int32)
    neighbors = jnp.asarray(domain.neighbor_cells, dtype=jnp.int32)
    owner_local = jnp.asarray(domain.owner_local_entities, dtype=jnp.int32)
    neighbor_local = jnp.asarray(domain.neighbor_local_entities, dtype=jnp.int32)
    signs = jnp.asarray(connectivity.cell_edge_signs)
    owner_sign = signs[owners, owner_local]
    neighbor_sign = signs[neighbors, neighbor_local]
    edge_vertices = jnp.asarray(connectivity.edges)[facets]
    edge_points = _runtime_coordinates(context)[edge_vertices]
    parameter = data.points[:, 0]
    physical_points = (1.0 - parameter)[None, :, None] * edge_points[
        :, None, 0, :
    ] + parameter[None, :, None] * edge_points[:, None, 1, :]
    tangent = edge_points[:, 1] - edge_points[:, 0]
    measure = jnp.sqrt(jnp.sum(tangent**2, axis=-1))
    normal = jnp.stack((tangent[:, 1], -tangent[:, 0]), axis=-1)
    normal = normal / measure[:, None]
    centers = jnp.mean(_runtime_coordinates(context)[block.vertices], axis=1)
    midpoint = 0.5 * (edge_points[:, 0] + edge_points[:, 1])
    outward = jnp.sum(normal * (midpoint - centers[owners]), axis=-1)
    normal = jnp.where((outward < 0.0)[:, None], -normal, normal)
    weights = measure[:, None] * data.weights[None, :]
    weights = _coordinate_weights(discretization, physical_points, weights, context)

    def side_data(
        local_facet: int, orientation: float, cells: Array
    ) -> tuple[Array, Array, Array, Array]:
        points = _polygon_side_points(
            block.cell_kind,
            local_facet,
            orientation,
            parameter,
        )
        geometry = discretization.evaluate_block_geometry(
            _action_output_fields(action)[0],
            0,
            _runtime_coordinates(context),
            points,
            jnp.ones_like(data.weights),
        )
        if geometry.basis_values.ndim != 2:
            raise ValueError("Cell-local numerical flux requires a scalar element.")
        basis = geometry.basis_values
        dofs = dof_map.cell_dofs[0][cells]
        dof_orientation = dof_map.orientations[0][cells]
        local_state = state[dofs]
        oriented = local_state * dof_orientation.reshape(
            dof_orientation.shape + (1,) * (local_state.ndim - dof_orientation.ndim)
        )
        value = ein.contract("qi,ei...->eq...", basis, oriented)
        return basis, dofs, dof_orientation, value

    result = jnp.zeros_like(state)
    for plus_local_facet in range(block.arity):
        for plus_orientation in (-1.0, 1.0):
            plus_mask = (owner_local == plus_local_facet) & (
                owner_sign * plus_orientation > 0.0
            )
            plus_basis, plus_dofs, plus_dof_orientation, plus_value = side_data(
                plus_local_facet,
                plus_orientation,
                owners,
            )
            for minus_local_facet in range(block.arity):
                for minus_orientation in (-1.0, 1.0):
                    active = (
                        plus_mask
                        & (neighbor_local == minus_local_facet)
                        & (neighbor_sign * minus_orientation > 0.0)
                    )
                    (
                        minus_basis,
                        minus_dofs,
                        minus_dof_orientation,
                        minus_value,
                    ) = side_data(
                        minus_local_facet,
                        minus_orientation,
                        neighbors,
                    )
                    plus_flux, minus_flux = action.kernel(
                        (plus_value,),
                        (minus_value,),
                        physical_points,
                        weights,
                        jnp.broadcast_to(normal[:, None, :], physical_points.shape),
                        context,
                    )
                    plus_flux = jnp.asarray(plus_flux)
                    minus_flux = jnp.asarray(minus_flux)
                    if (
                        plus_flux.shape != plus_value.shape
                        or minus_flux.shape != minus_value.shape
                    ):
                        raise ValueError(
                            "Interior flux kernel must return plus/minus trace shapes."
                        )
                    active_weights = weights * active[:, None]
                    plus_residual = ein.contract(
                        "eq,eq...,qi->ei...",
                        active_weights,
                        plus_flux,
                        plus_basis,
                    )
                    minus_residual = ein.contract(
                        "eq,eq...,qi->ei...",
                        active_weights,
                        minus_flux,
                        minus_basis,
                    )
                    result = _scatter_local(
                        result,
                        plus_dofs,
                        plus_residual
                        * plus_dof_orientation.reshape(
                            plus_dof_orientation.shape
                            + (1,) * (plus_residual.ndim - plus_dof_orientation.ndim)
                        ),
                        accumulation,
                    )
                    result = _scatter_local(
                        result,
                        minus_dofs,
                        minus_residual
                        * minus_dof_orientation.reshape(
                            minus_dof_orientation.shape
                            + (1,) * (minus_residual.ndim - minus_dof_orientation.ndim)
                        ),
                        accumulation,
                    )
    return result


def _exterior_facet_residual(
    discretization: FiniteElementDiscretization,
    field_index: int,
    state: Array,
    action: ExteriorFacetAction,
    domain: IntegrationDomain,
    context: FiniteElementExecutionContext,
    accumulation: RelationAccumulation,
    /,
) -> Array:
    connectivity = discretization.mesh.connectivity
    dof_map = discretization.dof_maps[field_index]
    if (
        not isinstance(connectivity, PolygonalConnectivity)
        or len(discretization.mesh.blocks) != 1
        or dof_map.association != "cell"
    ):
        raise ValueError(
            "Exterior state fluxes currently require one polygonal L2 block."
        )
    block = discretization.mesh.blocks[0]
    rule = _interval_rule() if not action.rules else action.rules[0][1]
    data = _reference_rule_data(rule)
    facets = jnp.asarray(domain.entity_indices, dtype=jnp.int32)
    owners = jnp.asarray(domain.owner_cells, dtype=jnp.int32)
    owner_local = jnp.asarray(domain.owner_local_entities, dtype=jnp.int32)
    signs = jnp.asarray(connectivity.cell_edge_signs)
    owner_sign = signs[owners, owner_local]
    edge_points = _runtime_coordinates(context)[jnp.asarray(connectivity.edges)[facets]]
    parameter = data.points[:, 0]
    physical_points = (1.0 - parameter)[None, :, None] * edge_points[
        :, None, 0, :
    ] + parameter[None, :, None] * edge_points[:, None, 1, :]
    tangent = edge_points[:, 1] - edge_points[:, 0]
    measure = jnp.sqrt(jnp.sum(tangent**2, axis=-1))
    normal = jnp.stack((tangent[:, 1], -tangent[:, 0]), axis=-1)
    normal = normal / measure[:, None]
    centers = jnp.mean(_runtime_coordinates(context)[block.vertices], axis=1)
    midpoint = 0.5 * (edge_points[:, 0] + edge_points[:, 1])
    outward = jnp.sum(normal * (midpoint - centers[owners]), axis=-1)
    normal = jnp.where((outward < 0.0)[:, None], -normal, normal)
    weights = measure[:, None] * data.weights[None, :]
    weights = _coordinate_weights(discretization, physical_points, weights, context)
    result = jnp.zeros_like(state)
    for local_facet in range(block.arity):
        for orientation in (-1.0, 1.0):
            active = (owner_local == local_facet) & (owner_sign * orientation > 0.0)
            points = _polygon_side_points(
                block.cell_kind,
                local_facet,
                orientation,
                parameter,
            )
            geometry = discretization.evaluate_block_geometry(
                _action_output_fields(action)[0],
                0,
                _runtime_coordinates(context),
                points,
                jnp.ones_like(data.weights),
            )
            basis = geometry.basis_values
            if basis.ndim != 2:
                raise ValueError("Exterior state flux requires a scalar element.")
            dofs = dof_map.cell_dofs[0][owners]
            dof_orientation = dof_map.orientations[0][owners]
            local_state = state[dofs]
            oriented = local_state * dof_orientation.reshape(
                dof_orientation.shape + (1,) * (local_state.ndim - dof_orientation.ndim)
            )
            value = ein.contract("qi,ei...->eq...", basis, oriented)
            flux = jnp.asarray(
                action.kernel(
                    (value,),
                    physical_points,
                    weights,
                    jnp.broadcast_to(normal[:, None, :], physical_points.shape),
                    context,
                )
            )
            if flux.shape != value.shape:
                raise ValueError("Exterior flux kernel must return the trace shape.")
            local = ein.contract(
                "eq,eq...,qi->ei...",
                weights * active[:, None],
                flux,
                basis,
            )
            result = _scatter_local(
                result,
                dofs,
                local
                * dof_orientation.reshape(
                    dof_orientation.shape + (1,) * (local.ndim - dof_orientation.ndim)
                ),
                accumulation,
            )
    return result


def _interior_facet_residual(
    discretization: FiniteElementDiscretization,
    field_index: int,
    state: Array,
    action: InteriorFacetAction,
    domain: IntegrationDomain,
    context: FiniteElementExecutionContext,
    accumulation: RelationAccumulation,
    /,
) -> Array:
    connectivity = discretization.mesh.connectivity
    facets = jnp.asarray(domain.entity_indices, dtype=jnp.int32)
    owners = jnp.asarray(domain.owner_cells, dtype=jnp.int32)
    neighbors = jnp.asarray(domain.neighbor_cells, dtype=jnp.int32)
    dof_map = discretization.dof_maps[field_index]
    if dof_map.association == "cell":
        return _cell_local_interior_facet_residual(
            discretization,
            field_index,
            state,
            action,
            domain,
            context,
            accumulation,
        )
    result = jnp.zeros_like(state)
    if isinstance(connectivity, PolygonalConnectivity):
        rule = _interval_rule()
        if action.rules:
            rule = action.rules[0][1]
        data = _reference_rule_data(rule)
        if data.cell != "interval":
            raise ValueError("Polygon interior facets require an interval rule.")
        edge_vertices = jnp.asarray(connectivity.edges)[facets]
        edge_points = _runtime_coordinates(context)[edge_vertices]
        parameter = data.points[:, 0]
        physical_points = (1.0 - parameter)[None, :, None] * edge_points[
            :, None, 0, :
        ] + parameter[None, :, None] * edge_points[:, None, 1, :]
        tangent = edge_points[:, 1] - edge_points[:, 0]
        measure = jnp.sqrt(jnp.sum(tangent**2, axis=-1))
        normal = jnp.stack((tangent[:, 1], -tangent[:, 0]), axis=-1)
        normal = normal / measure[:, None]
        cell_centers = jnp.concatenate(
            tuple(
                jnp.mean(
                    _runtime_coordinates(context)[block.vertices],
                    axis=1,
                )
                for block in discretization.mesh.blocks
            ),
            axis=0,
        )
        owner_centers = cell_centers[owners]
        midpoint = 0.5 * (edge_points[:, 0] + edge_points[:, 1])
        outward = jnp.sum(normal * (midpoint - owner_centers), axis=-1)
        normal = jnp.where((outward < 0.0)[:, None], -normal, normal)
        weights = measure[:, None] * data.weights[None, :]
        if dof_map.association == "cell":
            plus_dofs = jnp.asarray(owners)[:, None]
            minus_dofs = jnp.asarray(neighbors)[:, None]
            trace_basis = jnp.ones((data.points.shape[0], 1))
        elif dof_map.association == "edge":
            plus_dofs = jnp.asarray(facets)[:, None]
            minus_dofs = plus_dofs
            trace_basis = jnp.ones((data.points.shape[0], 1))
        elif dof_map.association == "vertex_edge":
            edge_dofs = discretization.mesh.coordinates.shape[0] + jnp.asarray(facets)
            plus_dofs = jnp.concatenate((edge_vertices, edge_dofs[:, None]), axis=1)
            minus_dofs = plus_dofs
            trace_basis = jnp.stack(
                (
                    (1.0 - parameter) * (1.0 - 2.0 * parameter),
                    parameter * (2.0 * parameter - 1.0),
                    4.0 * parameter * (1.0 - parameter),
                ),
                axis=-1,
            )
        else:
            plus_dofs = edge_vertices
            minus_dofs = edge_vertices
            trace_basis = jnp.stack((1.0 - parameter, parameter), axis=-1)
    elif isinstance(connectivity, TetrahedralConnectivity):
        data = _reference_rule_data(_triangle_rule())
        face_vertices = jnp.asarray(connectivity.faces)[facets]
        face_points = _runtime_coordinates(context)[face_vertices]
        first = data.points[:, 0]
        second = data.points[:, 1]
        trace_basis = jnp.stack((1.0 - first - second, first, second), axis=-1)
        physical_points = ein.contract("qi,eid->eqd", trace_basis, face_points)
        cross = jnp.cross(
            face_points[:, 1] - face_points[:, 0],
            face_points[:, 2] - face_points[:, 0],
        )
        measure = jnp.sqrt(jnp.sum(cross**2, axis=-1))
        normal = cross / measure[:, None]
        weights = measure[:, None] * data.weights[None, :]
        plus_dofs = face_vertices
        minus_dofs = face_vertices
    else:
        raise TypeError("Unsupported interior-facet connectivity.")
    weights = _coordinate_weights(discretization, physical_points, weights, context)
    plus_local = state[plus_dofs]
    minus_local = state[minus_dofs]
    plus_value = ein.contract("qi,ei...->eq...", trace_basis, plus_local)
    minus_value = ein.contract("qi,ei...->eq...", trace_basis, minus_local)
    plus_flux, minus_flux = action.kernel(
        (plus_value,),
        (minus_value,),
        physical_points,
        weights,
        jnp.broadcast_to(normal[:, None, :], physical_points.shape),
        context,
    )
    plus_flux = jnp.asarray(plus_flux)
    minus_flux = jnp.asarray(minus_flux)
    expected = plus_value.shape
    if plus_flux.shape != expected or minus_flux.shape != expected:
        raise ValueError(
            "Interior facet kernel must return plus/minus quadrature flux densities."
        )
    plus_residual = ein.contract(
        "eq,eq...,qi->ei...",
        weights,
        plus_flux,
        trace_basis,
    )
    minus_residual = ein.contract(
        "eq,eq...,qi->ei...",
        weights,
        minus_flux,
        trace_basis,
    )
    result = _scatter_local(result, plus_dofs, plus_residual, accumulation)
    return _scatter_local(result, minus_dofs, minus_residual, accumulation)


def _prepared_tensor_boundary_load(
    discretization: FiniteElementDiscretization,
    field_index: int,
    state: Array,
    action: BoundaryLoadAction,
    workset: CompiledWorkset,
    context: FiniteElementExecutionContext,
    accumulation: RelationAccumulation,
    /,
) -> Array:
    reference = workset.reference
    if reference is None:
        raise ValueError("Prepared tensor boundary load requires a reference.")
    owners = jnp.asarray(workset.owner_cells, dtype=jnp.int32)
    owner_local = jnp.asarray(workset.owner_local_entities, dtype=jnp.int32)
    valid = jnp.asarray(workset.valid)
    count = owners.shape[0]
    point_count = reference.facets[0].points.shape[0]
    component_shape = state.shape[1:]
    physical_points = jnp.zeros(
        (count, point_count, _runtime_coordinates(context).shape[-1]),
        dtype=_runtime_coordinates(context).dtype,
    )
    physical_weights = jnp.zeros(
        (count, point_count), dtype=_runtime_coordinates(context).dtype
    )
    sides = []
    for local_facet in range(len(reference.facets)):
        side = _prepared_facet_side(
            discretization,
            field_index,
            None,
            workset,
            owners,
            local_facet,
            context,
            neighbor=False,
        )
        active = valid & (owner_local == local_facet)
        physical_points = jnp.where(active[:, None, None], side[5], physical_points)
        physical_weights = jnp.where(active[:, None], side[6], physical_weights)
        sides.append(side)
    values = _coefficient_values(
        action.load,
        physical_points,
        context,
        entity_indices=workset.entity_indices,
        value_shape=component_shape,
        support_id=workset.signature.support_id,
        entity_set_id=workset.signature.entity_set_id,
        rule_id=action.load.rule_id,
        side="plus",
    )
    weighted = (
        physical_weights.reshape((count, point_count) + (1,) * len(component_shape))
        * values
    )
    result = jnp.zeros_like(state)
    for local_facet, side in enumerate(sides):
        active = valid & (owner_local == local_facet)
        local_values = _localize_facet(weighted, side[3])
        local = ein.contract("qi,eq...->ei...", side[0].basis_values, local_values)
        local = jnp.where(
            active.reshape((count, 1) + (1,) * len(component_shape)),
            local,
            0.0,
        )
        local = local * side[2].reshape(
            side[2].shape + (1,) * (local.ndim - side[2].ndim)
        )
        result = _scatter_local(result, side[1], local, accumulation)
    return result


def _boundary_load(
    discretization: FiniteElementDiscretization,
    field_index: int,
    action: BoundaryLoadAction,
    domain: IntegrationDomain,
    context: FiniteElementExecutionContext,
    /,
) -> Array:
    connectivity = discretization.mesh.connectivity
    selected = jnp.asarray(domain.entity_indices, dtype=jnp.int32)
    owner_cells = jnp.asarray(domain.owner_cells, dtype=jnp.int32)
    field_shape = discretization.field_spaces[field_index].vector_space.structure().shape
    component_shape = field_shape[1:]
    result = jnp.zeros(field_shape, dtype=_runtime_coordinates(context).dtype)
    rule_bindings = dict(action.rules)
    cell_start = 0
    for block in discretization.mesh.blocks:
        cell_end = cell_start + block.cell_count
        active = (owner_cells >= cell_start) & (owner_cells < cell_end)
        cell_start = cell_end
        facet_indices = selected
        rule = rule_bindings.get(
            block.name,
            _interval_rule()
            if isinstance(connectivity, PolygonalConnectivity)
            else _triangle_rule(),
        )
        data = _reference_rule_data(rule)
        if isinstance(connectivity, PolygonalConnectivity):
            if data.cell != "interval":
                raise ValueError("Polygon boundary terms require an interval rule.")
            edge_vertices = jnp.asarray(connectivity.edges)[facet_indices]
            edge_points = _runtime_coordinates(context)[edge_vertices]
            parameter = data.points[:, 0]
            physical_points = (1.0 - parameter)[None, :, None] * edge_points[
                :, None, 0, :
            ] + parameter[None, :, None] * edge_points[:, None, 1, :]
            measure = jnp.sqrt(
                jnp.sum((edge_points[:, 1] - edge_points[:, 0]) ** 2, axis=-1)
            )
            physical_weights = measure[:, None] * data.weights[None, :]
            if (
                discretization.dof_maps[field_index].global_dof_count
                > discretization.mesh.coordinates.shape[0]
            ):
                basis = jnp.stack(
                    (
                        (1.0 - parameter) * (1.0 - 2.0 * parameter),
                        parameter * (2.0 * parameter - 1.0),
                        4.0 * parameter * (1.0 - parameter),
                    ),
                    axis=-1,
                )
                edge_dofs = discretization.mesh.coordinates.shape[0] + jnp.asarray(
                    facet_indices
                )
                dofs = jnp.concatenate((edge_vertices, edge_dofs[:, None]), axis=1)
            else:
                basis = jnp.stack((1.0 - parameter, parameter), axis=-1)
                dofs = edge_vertices
        elif isinstance(connectivity, TetrahedralConnectivity):
            if data.cell != "triangle":
                raise ValueError("Tetrahedron boundary terms require a triangle rule.")
            face_vertices = jnp.asarray(connectivity.faces)[facet_indices]
            face_points = _runtime_coordinates(context)[face_vertices]
            first = data.points[:, 0]
            second = data.points[:, 1]
            basis = jnp.stack((1.0 - first - second, first, second), axis=-1)
            physical_points = ein.contract("qi,eid->eqd", basis, face_points)
            cross = jnp.cross(
                face_points[:, 1] - face_points[:, 0],
                face_points[:, 2] - face_points[:, 0],
            )
            measure_factor = jnp.sqrt(jnp.sum(cross**2, axis=-1))
            physical_weights = measure_factor[:, None] * data.weights[None, :]
            dofs = face_vertices
        else:
            raise TypeError("Unsupported finite-element boundary connectivity.")
        physical_weights = _coordinate_weights(
            discretization, physical_points, physical_weights, context
        )
        physical_weights = physical_weights * active[:, None]
        values = _coefficient_values(
            action.load,
            physical_points,
            context,
            entity_indices=facet_indices,
            value_shape=component_shape,
            support_id=domain.support_id,
            entity_set_id=domain.entity_set_id,
            rule_id=action.load.rule_id,
            side="plus",
        )
        local = ein.contract(
            "eq,eq...,qi->ei...",
            physical_weights,
            values,
            basis,
        )
        result = result.at[dofs].add(local)
    return result


def _execute_finite_element_functional(
    workset_program: WorksetProgram,
    form: FiniteElementForm,
    discretization: AbstractPreparedLocalDiscretization,
    state: Array | tuple[Array, ...],
    context: FiniteElementExecutionContext,
    /,
    *,
    accumulation: RelationAccumulation | None,
) -> _FunctionalEvaluation:
    functional_actions = tuple(
        action for action in form.actions if isinstance(action, LocalFunctionalAction)
    )
    if form.functional is None or len(functional_actions) != len(form.actions):
        raise ValueError("Finite-element form is not generated by one functional.")
    states = state if isinstance(state, tuple) else (state,)
    if len(states) != len(form.field_names):
        raise ValueError("Finite-element state blocks must match form fields.")
    bindings = {
        name: discretization.local_field_binding(name) for name in form.field_names
    }
    state_by_field = {
        name: bindings[name].flatten(value)
        for name, value in zip(form.field_names, states, strict=True)
    }
    residual_by_field = (
        None
        if accumulation is None
        else {
            field_name: jnp.zeros_like(value)
            for field_name, value in state_by_field.items()
        }
    )
    accumulator_dtype = next(iter(state_by_field.values())).dtype
    term_values = [jnp.zeros((), dtype=accumulator_dtype) for _ in form.actions]
    if isinstance(discretization, FiniteElementDiscretization):
        block_names = tuple(block.name for block in discretization.mesh.blocks)
        cell_offsets = np.cumsum(
            np.asarray(
                (0,) + tuple(block.cell_count for block in discretization.mesh.blocks),
                dtype=np.int32,
            )
        )
    else:
        block_names = ()
        cell_offsets = np.empty((0,), dtype=np.int32)
    for workset in workset_program.worksets:
        if workset.local_region is not None:
            for raw_action_index in workset.action_index_values:
                action = functional_actions[raw_action_index]
                contribution, blocks = _prepared_local_functional_value_and_residual(
                    action,
                    discretization,
                    workset,
                    state_by_field,
                    context,
                    with_residual=residual_by_field is not None,
                )
                if residual_by_field is not None and accumulation is not None:
                    for output_field, dofs, local in blocks:
                        residual_by_field[output_field] = _scatter_local(
                            residual_by_field[output_field],
                            dofs,
                            local,
                            accumulation,
                        )
                term_values[raw_action_index] = (
                    term_values[raw_action_index] + contribution
                )
            continue
        if not isinstance(discretization, FiniteElementDiscretization):
            raise ValueError(
                "Legacy functional worksets require finite-element discretization."
            )
        block_index = block_names.index(workset.signature.block_name)
        work_cells = jnp.asarray(workset.owner_cells, dtype=jnp.int32)
        local_cells = work_cells - int(cell_offsets[block_index])
        for raw_action_index in workset.action_index_values:
            action = functional_actions[raw_action_index]
            domain = (
                _action_domain(action, discretization)
                if len(discretization.mesh.blocks) == 1
                else _workset_domain(action, discretization, workset)
            )
            if domain.kind == "cell":
                if residual_by_field is None or accumulation is None:
                    energy, local_inputs, _, _, _ = _cell_functional_problem(
                        discretization,
                        state_by_field,
                        action,
                        workset,
                        block_index,
                        local_cells,
                        context,
                    )
                    contribution = energy(*local_inputs)
                else:
                    contribution = _accumulate_cell_functional_residual(
                        discretization,
                        state_by_field,
                        residual_by_field,
                        action,
                        workset,
                        block_index,
                        local_cells,
                        context,
                        accumulation,
                    )
            elif domain.kind == "exterior_facet":
                contribution = _exterior_functional_value(
                    discretization,
                    state_by_field,
                    action,
                    workset,
                    domain,
                    context,
                    residual_by_field=residual_by_field,
                    accumulation="fast" if accumulation is None else accumulation,
                )
            else:
                raise ValueError("Unsupported functional integration domain.")
            term_values[raw_action_index] = term_values[raw_action_index] + contribution
    values = tuple(discretization.precision_policy.output(value) for value in term_values)
    total = discretization.precision_policy.output(jnp.sum(jnp.stack(values)))
    if residual_by_field is None:
        return total, values, None
    residuals = tuple(
        DualSpace(
            discretization.field_spaces[discretization._field_index(name)].vector_space
        ).validate(bindings[name].unflatten(residual_by_field[name]))
        for name in form.field_names
    )
    residual = residuals[0] if len(residuals) == 1 else residuals
    return total, values, residual


def execute_finite_element_potential(
    workset_program: WorksetProgram,
    form: FiniteElementForm,
    discretization: AbstractPreparedLocalDiscretization,
    state: Array | tuple[Array, ...],
    context: FiniteElementExecutionContext,
    /,
) -> tuple[Array, tuple[Array, ...]]:
    """Evaluate all declared functional terms on one full FE state."""
    value, term_values, _ = _execute_finite_element_functional(
        workset_program,
        form,
        discretization,
        state,
        context,
        accumulation=None,
    )
    return value, term_values


def execute_finite_element_value_and_residual(
    workset_program: WorksetProgram,
    form: FiniteElementForm,
    discretization: AbstractPreparedLocalDiscretization,
    state: Array | tuple[Array, ...],
    accumulation: RelationAccumulation,
    context: FiniteElementExecutionContext,
    /,
) -> tuple[Array, tuple[Array, ...], Array | tuple[Array, ...]]:
    """Evaluate one functional and all full-space variations in one local pass."""
    value, term_values, residual = _execute_finite_element_functional(
        workset_program,
        form,
        discretization,
        state,
        context,
        accumulation=accumulation,
    )
    # A non-None accumulation always assembles the residual.
    if not (residual is not None):
        raise RuntimeError("Internal invariant failed: residual is not None.")
    return value, term_values, residual


def execute_finite_element_residual(
    action_ir: LocalActionIR,
    workset_program: WorksetProgram,
    form: FiniteElementForm,
    kernel_table: KernelTable,
    discretization: AbstractPreparedLocalDiscretization,
    state: Array | tuple[Array, ...],
    accumulation: RelationAccumulation,
    context: FiniteElementExecutionContext,
    /,
) -> Array | tuple[Array, ...]:
    if (
        not isinstance(action_ir, LocalActionIR)
        or not isinstance(workset_program, WorksetProgram)
        or not isinstance(kernel_table, KernelTable)
        or workset_program.ir.ir_id != action_ir.ir_id
        or tuple(binding.kernel_id for binding in kernel_table.bindings)
        != tuple(action.kernel_id for action in action_ir.actions)
    ):
        raise ValueError(
            "Finite-element IR, workset program, and kernel table are incompatible."
        )
    for workset in workset_program.worksets:
        signature = workset.signature
        for action_index in workset.action_index_values:
            binding = kernel_table.binding(action_ir.actions[action_index].kernel_id)
            strategy_matches = binding.local_kernel == signature.local_kernel or (
                binding.local_kernel.startswith("mixed[")
                and signature.local_kernel in binding.local_kernel[6:-1].split(",")
            )
            if (
                not strategy_matches
                or not set(signature.reference_action_ids).issubset(
                    binding.reference_action_ids
                )
                or not set(signature.field_layout_ids).issubset(binding.field_layout_ids)
                or signature.geometry_action_id not in binding.geometry_action_ids
                or signature.coefficient_layout_ids != binding.coefficient_layout_ids
                or signature.precision_id != binding.precision_id
                or signature.ir_semantics_id != binding.ir_semantics_id
            ):
                raise ValueError(
                    "A workset signature does not match its compiled kernel binding."
                )
    discretization.validate_local_runtime(context.runtime)
    return _full_residual(
        form,
        discretization,
        workset_program,
        state,
        accumulation,
        context,
    )


__all__ = [
    "execute_finite_element_potential",
    "execute_finite_element_value_and_residual",
    "execute_finite_element_residual",
]
