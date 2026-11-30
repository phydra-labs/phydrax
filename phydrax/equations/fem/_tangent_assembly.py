#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Nonlinear finite-element sparse CSR tangent assembly and cached symbolic refresh.

Assembles exact sparse tangent operators ``dR/du`` (and reduced constrained
tangents ``P^T (dR/du) P`` for both Dirichlet selections and general linear MPCs)
directly from element/facet local Jacobians without forming dense global matrices.

``PreparedFiniteElementTangent`` caches the symbolic sparsity pattern and
optional ``PreparedConstraintReduction`` so subsequent Newton steps refresh only
numeric entries in O(nnz) via ``refresh_finite_element_tangent``.
"""

from __future__ import annotations

from math import prod
from typing import final, TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

import phydrax.ein as ein

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...discretization.fem._embedded import EmbeddedQuadrature
from ...discretization.fem._generic import (
    FiniteElementDiscretization,
    FiniteElementRuntimeData,
)
from ...linalg import (
    AbstractLinearOperator,
    AbstractSparseLinearOperator,
    BlockLinearOperator,
    BlockSpace,
    LinearCapabilityError,
    OperatorProperties,
    plan_sparse_assembly,
    prepare_sparse_assembly,
    PreparedConstraintReduction,
    PreparedSparseAssembly,
    refresh_sparse_assembly,
    SparseAssemblyPlan,
    SparseAssemblyPolicy,
)
from ...sparse import EdgeRelation, SparseCoordinateOperator, SparseLinearMap
from ...variational import FunctionalContext, LocalFieldJet, LocalGeometry
from .._variational import (
    _rule_id,
    BoundaryLoadAction,
    DiffusionAction,
    IntegrationRule as ReferenceRule,
    MassAction,
    SourceAction,
    TensorDiffusionAction,
    VariationalCoefficient,
)
from ._executor import _evaluate_embedded_block_geometry
from ._exterior_nitsche import (
    assemble_exterior_nitsche_block_tangents,
    assemble_ghost_penalty_sparse_operator,
    ExteriorNitscheAction,
    GhostPenaltyFacetAction,
)
from ._volumetric import (
    _SupportBoundLocalDensity,
    b_bar_elasticity_cell_stiffness,
    cell_averaged_basis_gradients,
    FBarHyperelasticKernel,
)


if TYPE_CHECKING:
    from .._finite_element_variational import (
        CellBilinearAction,
        CellEnergyAction,
        CellResidualAction,
        CompiledFiniteElementProblem,
        FiniteElementAction,
        FiniteElementExecutionContext,
        LocalFunctionalAction,
    )


@final
class PreparedFiniteElementTangent(StrictModule, NonTrainableState):
    """Cached symbolic FE sparse tangent plan with O(nnz) numerical refresh."""

    compilation_id: str = eqx.field(static=True)
    assembly_plan: SparseAssemblyPlan
    constraint_reduction: PreparedConstraintReduction | None
    operator: AbstractSparseLinearOperator
    numeric_version: Array
    _full_assembly: PreparedSparseAssembly | None

    def __init__(
        self,
        compilation_id: str,
        assembly_plan: SparseAssemblyPlan,
        constraint_reduction: PreparedConstraintReduction | None,
        operator: AbstractSparseLinearOperator,
        numeric_version: Array,
        full_assembly: PreparedSparseAssembly | None = None,
        /,
    ) -> None:
        identifier = str(compilation_id)
        if not identifier:
            raise ValueError("compilation_id must be non-empty.")
        version = jnp.asarray(numeric_version, dtype=jnp.int32)
        if version.ndim != 0:
            raise ValueError("numeric_version must be scalar.")
        self.compilation_id = identifier
        self.assembly_plan = assembly_plan
        self.constraint_reduction = constraint_reduction
        self.operator = operator
        self.numeric_version = version
        self._full_assembly = full_assembly


def _runtime_coordinates(context: FiniteElementExecutionContext, /) -> Array:
    if not isinstance(context.runtime, FiniteElementRuntimeData):
        raise TypeError(
            "Finite-element sparse tangent assembly requires FiniteElementRuntimeData."
        )
    return context.runtime.coordinates


def _block_cell_offset(
    discretization: FiniteElementDiscretization, block_index: int, /
) -> int:
    return sum(block.cell_count for block in discretization.mesh.blocks[:block_index])


def _slice_embedded_for_block(
    quadrature: EmbeddedQuadrature,
    block_entities: np.ndarray,
    /,
) -> EmbeddedQuadrature:
    domain_entities = np.asarray(quadrature.domain.entity_indices, dtype=np.int32)
    if np.array_equal(domain_entities, block_entities):
        return quadrature
    pos_map = {int(e): idx for idx, e in enumerate(domain_entities.tolist())}
    rows = np.asarray(
        [pos_map.get(int(e), 0) for e in block_entities.tolist()],
        dtype=np.int32,
    )
    present = np.asarray(
        [int(e) in pos_map for e in block_entities.tolist()],
        dtype=np.bool_,
    )
    from ..._fingerprint import array_tree_fingerprint
    from ...discretization._integration_domain import IntegrationDomain

    sliced_domain = IntegrationDomain(
        "cell",
        block_entities,
        quadrature.domain.support_id,
        quadrature.domain.entity_set_id,
        selection_id=canonical_fingerprint(
            {
                "kind": "embedded-quadrature-block-slice",
                "source_domain": quadrature.domain.domain_id,
                "entities": array_tree_fingerprint(block_entities),
            }
        ),
    )
    valid = np.asarray(quadrature.valid, dtype=np.bool_)[rows] & present[:, None]
    return EmbeddedQuadrature(
        sliced_domain,
        np.asarray(quadrature.reference_points)[rows],
        np.asarray(quadrature.reference_weights)[rows],
        valid,
        classification_version=quadrature.classification_version,
    )


def _block_geometry_for_rule(
    discretization: FiniteElementDiscretization,
    field_name: str,
    block_index: int,
    rule: ReferenceRule,
    coordinates: Array,
    block_entities: np.ndarray,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array | None]:
    """Return ``(phys_pts, phys_grads, phys_wts, basis, ref_pts, emb_valid)``."""
    if isinstance(rule, EmbeddedQuadrature):
        with jax.ensure_compile_time_eval():
            sliced = _slice_embedded_for_block(rule, block_entities)
            local_cells = jnp.arange(block_entities.size, dtype=jnp.int32)
        pts, grads, wts, basis = _evaluate_embedded_block_geometry(
            discretization,
            field_name,
            block_index,
            local_cells,
            sliced,
            coordinates,
        )
        emb_valid = jnp.asarray(sliced.valid, dtype=jnp.bool_)
        return pts, grads, wts, basis, sliced.reference_points, emb_valid
    from .._finite_element_variational import _reference_rule_data

    rule_data = _reference_rule_data(rule)
    geometry = discretization.evaluate_block_geometry(
        field_name,
        block_index,
        coordinates,
        rule_data.points,
        rule_data.weights,
    )
    return (
        geometry.physical_points,
        geometry.physical_gradients,
        geometry.physical_weights,
        geometry.basis_values,
        rule_data.points,
        None,
    )


def _evaluate_block_coefficient(
    coeff: VariationalCoefficient,
    discretization: FiniteElementDiscretization,
    block_index: int,
    rule: ReferenceRule,
    ref_points: Array,
    phys_points: Array,
    block_entities: np.ndarray,
    context: FiniteElementExecutionContext,
    /,
    *,
    expect_scalar: bool = False,
) -> Array:
    dof_indices = None
    basis_values = None
    orientations = None
    if coeff.location == "dof":
        matches = [
            idx
            for idx, space in enumerate(discretization.field_spaces)
            if space.field_space_id == coeff.field_space_id
        ]
        if len(matches) != 1:
            raise ValueError("DOF coefficient field space is not uniquely available.")
        c_idx = matches[0]
        dof_indices = discretization.dof_maps[c_idx].cell_dofs[block_index]
        orientations = discretization.dof_maps[c_idx].orientations[block_index]
        c_elem = discretization.elements[c_idx][block_index]
        if isinstance(rule, EmbeddedQuadrature):
            c_count, q_cap, r_dim = ref_points.shape
            basis_values = c_elem.tabulate(ref_points.reshape((c_count * q_cap, r_dim)))[
                0
            ].reshape((c_count, q_cap, -1))
        else:
            basis_values = c_elem.tabulate(ref_points)[0]
    point_shape = phys_points.shape[:-1]
    dim = phys_points.shape[-1]
    if not expect_scalar and coeff.evaluator is not None:
        flat_points = phys_points.reshape((-1, dim))
        n_points = flat_points.shape[0]
        values = coeff.evaluate(
            flat_points,
            context,
            entity_indices=block_entities,
            support_id=discretization.support.support_id,
            entity_set_id=discretization.cell_domain.entity_set_id,
            field_space_id=coeff.field_space_id,
            rule_id=_rule_id(rule),
        )
        if values.shape == ():
            return jnp.broadcast_to(values, point_shape)
        if values.shape == (n_points,):
            return values.reshape(point_shape)
        if values.shape == (dim, dim):
            return jnp.broadcast_to(values, point_shape + (dim, dim))
        if values.shape == (n_points, dim, dim):
            return values.reshape(point_shape + (dim, dim))
        return values
    values = coeff.evaluate(
        phys_points,
        context,
        entity_indices=block_entities,
        dof_indices=dof_indices,
        dof_orientations=orientations,
        basis_values=basis_values,
        support_id=discretization.support.support_id,
        entity_set_id=discretization.cell_domain.entity_set_id,
        field_space_id=coeff.field_space_id,
        rule_id=_rule_id(rule),
    )
    if values.shape == ():
        return jnp.broadcast_to(values, point_shape)
    return values


def _wrap_field_sparse_map(
    discretization: FiniteElementDiscretization,
    field_name: str,
    operator: SparseLinearMap,
    /,
) -> SparseCoordinateOperator:
    field_index = discretization._field_index(field_name)
    field_space = discretization.field_spaces[field_index].vector_space
    return SparseCoordinateOperator(
        operator.relation,
        operator.coefficients,
        source=field_space,
        target=field_space,
        properties=operator.properties,
        operator_id=canonical_fingerprint(
            {
                "kind": "fe-tangent-field-sparse-map",
                "operator": operator.operator_id,
                "space": field_space.space_id,
            }
        ),
    )


def _assemble_same_field_cell_blocks(
    discretization: FiniteElementDiscretization,
    field_name: str,
    local_blocks: tuple[Array, ...],
    /,
    *,
    action_id: str,
    coupled_components: bool,
    properties: OperatorProperties | None = None,
) -> SparseCoordinateOperator:
    raw = discretization.assemble_cell_operator(
        field_name,
        local_blocks,
        operator_id=canonical_fingerprint(
            {
                "kind": "fe-tangent-cell-block",
                "action": action_id,
                "field": field_name,
                "coupled": coupled_components,
            }
        ),
        properties=properties,
        coupled_components=coupled_components,
    )
    return _wrap_field_sparse_map(discretization, field_name, raw)


def _assemble_cross_field_cell_blocks(
    discretization: FiniteElementDiscretization,
    row_field: str,
    col_field: str,
    local_blocks: tuple[Array, ...],
    /,
    *,
    action_id: str,
) -> SparseCoordinateOperator:
    """Scatter pre-``cell_transforms`` cross-field blocks ``(c, w_r, c_r, w_c, c_c)``."""
    row_idx = discretization._field_index(row_field)
    col_idx = discretization._field_index(col_field)
    row_map = discretization.dof_maps[row_idx]
    col_map = discretization.dof_maps[col_idx]
    row_space = discretization.field_spaces[row_idx].vector_space
    col_space = discretization.field_spaces[col_idx].vector_space
    row_comps = prod(row_map.component_shape) if row_map.component_shape else 1
    col_comps = prod(col_map.component_shape) if col_map.component_shape else 1
    source_parts: list[Array] = []
    target_parts: list[Array] = []
    value_parts: list[Array] = []

    with jax.ensure_compile_time_eval():
        row_comp_idx = jnp.arange(row_comps, dtype=jnp.int32)
        col_comp_idx = jnp.arange(col_comps, dtype=jnp.int32)
    for block_index, k_ref in enumerate(local_blocks):
        row_t = row_map.cell_transforms[block_index]
        col_t = col_map.cell_transforms[block_index]
        transformed = ein.contract("cai,capbq,cbj->cipjq", row_t, k_ref, col_t)
        with jax.ensure_compile_time_eval():
            row_dofs = jnp.asarray(row_map.cell_dofs[block_index], dtype=jnp.int32)
            col_dofs = jnp.asarray(col_map.cell_dofs[block_index], dtype=jnp.int32)
            flat_rows = row_dofs[..., None] * row_comps + row_comp_idx[None, None, :]
            flat_cols = col_dofs[..., None] * col_comps + col_comp_idx[None, None, :]
            shape = (
                row_dofs.shape[0],
                row_dofs.shape[1],
                row_comps,
                col_dofs.shape[1],
                col_comps,
            )
            target_parts.append(
                jnp.broadcast_to(flat_rows[:, :, :, None, None], shape).reshape((-1,))
            )
            source_parts.append(
                jnp.broadcast_to(flat_cols[:, None, None, :, :], shape).reshape((-1,))
            )
        value_parts.append(transformed.reshape((-1,)))

    with jax.ensure_compile_time_eval():
        relation = EdgeRelation(
            jnp.concatenate(source_parts),
            jnp.concatenate(target_parts),
            source_size=col_map.global_dof_count * col_comps,
            target_size=row_map.global_dof_count * row_comps,
        )
    coefficients = jnp.concatenate(value_parts).astype(discretization.coefficient_dtype)
    return SparseCoordinateOperator(
        relation,
        coefficients,
        source=col_space,
        target=row_space,
        operator_id=canonical_fingerprint(
            {
                "kind": "fe-tangent-cross-field-cell-block",
                "action": action_id,
                "row_field": row_field,
                "col_field": col_field,
            }
        ),
    )


def _block_active_mask(
    action: FiniteElementAction,
    discretization: FiniteElementDiscretization,
    block_entities: np.ndarray,
    /,
) -> Array:
    from .._finite_element_variational import _action_domain

    domain = _action_domain(action, discretization)
    with jax.ensure_compile_time_eval():
        active = np.isin(
            block_entities, np.asarray(domain.entity_indices, dtype=np.int32)
        )
        return jnp.asarray(active, dtype=jnp.bool_)


def _assemble_linear_cell_action_tangent(
    action: DiffusionAction | TensorDiffusionAction | MassAction | CellBilinearAction,
    discretization: FiniteElementDiscretization,
    coordinates: Array,
    context: FiniteElementExecutionContext,
    /,
) -> SparseCoordinateOperator:
    from .._finite_element_variational import _action_rule

    local_blocks: list[Array] = []
    for block_index, block in enumerate(discretization.mesh.blocks):
        start = _block_cell_offset(discretization, block_index)
        block_entities = np.arange(start, start + block.cell_count, dtype=np.int32)
        rule = _action_rule(action, block.name, block.cell_kind)
        pts, grads, wts, basis, ref_pts, _ = _block_geometry_for_rule(
            discretization,
            action.field_name,
            block_index,
            rule,
            coordinates,
            block_entities,
        )
        active = _block_active_mask(action, discretization, block_entities)
        if isinstance(action, TensorDiffusionAction):
            vals = _evaluate_block_coefficient(
                action.diffusivity,
                discretization,
                block_index,
                rule,
                ref_pts,
                pts,
                block_entities,
                context,
            )
            tensor = action.physical_tensor(
                vals, pts.shape[-1], leading_shape=pts.shape[:-1]
            )
            k_loc = ein.contract("cq,cqid,cqde,cqje->cij", wts, grads, tensor, grads)
        elif isinstance(action, DiffusionAction):
            vals = _evaluate_block_coefficient(
                action.diffusivity,
                discretization,
                block_index,
                rule,
                ref_pts,
                pts,
                block_entities,
                context,
                expect_scalar=True,
            )
            k_loc = ein.contract("cq,cq,cqid,cqjd->cij", wts, vals, grads, grads)
        elif isinstance(action, MassAction):
            vals = _evaluate_block_coefficient(
                action.coefficient,
                discretization,
                block_index,
                rule,
                ref_pts,
                pts,
                block_entities,
                context,
                expect_scalar=True,
            )
            if basis.ndim == 2:
                k_loc = ein.contract("cq,cq,qi,qj->cij", wts, vals, basis, basis)
            elif basis.ndim == 3:
                k_loc = ein.contract("cq,cq,cqi,cqj->cij", wts, vals, basis, basis)
            else:
                raise LinearCapabilityError(
                    "Sparse tangent assembly for MassAction requires a scalar reference basis."
                )
        else:
            k_loc = jnp.asarray(action.kernel(pts, wts, basis, grads, context))
        local_blocks.append(jnp.where(active[:, None, None], k_loc, 0.0))

    props = action.properties if isinstance(action, TensorDiffusionAction) else None
    return _assemble_same_field_cell_blocks(
        discretization,
        action.field_name,
        tuple(local_blocks),
        action_id=action.action_id,
        coupled_components=False,
        properties=props,
    )


def _cell_ref_state(
    discretization: FiniteElementDiscretization,
    field_name: str,
    block_index: int,
    state_by_field: dict[str, Array],
    /,
) -> Array:
    field_index = discretization._field_index(field_name)
    dof_map = discretization.dof_maps[field_index]
    dofs = dof_map.cell_dofs[block_index]
    transforms = dof_map.cell_transforms[block_index]
    return ein.contract("cab,cb...->ca...", transforms, state_by_field[field_name][dofs])


def _assemble_cell_energy_tangent(
    action: CellEnergyAction,
    discretization: FiniteElementDiscretization,
    state_by_field: dict[str, Array],
    coordinates: Array,
    context: FiniteElementExecutionContext,
    /,
) -> SparseCoordinateOperator:
    from .._finite_element_variational import _action_rule

    field_index = discretization._field_index(action.field_name)
    comp_count = (
        prod(discretization.dof_maps[field_index].component_shape)
        if discretization.dof_maps[field_index].component_shape
        else 1
    )
    local_blocks: list[Array] = []
    for block_index, block in enumerate(discretization.mesh.blocks):
        start = _block_cell_offset(discretization, block_index)
        block_entities = np.arange(start, start + block.cell_count, dtype=np.int32)
        rule = _action_rule(action, block.name, block.cell_kind)
        pts, grads, wts, basis, _, _ = _block_geometry_for_rule(
            discretization,
            action.field_name,
            block_index,
            rule,
            coordinates,
            block_entities,
        )
        active = _block_active_mask(action, discretization, block_entities)
        u_ref = _cell_ref_state(
            discretization, action.field_name, block_index, state_by_field
        )
        basis_batched = (
            jnp.broadcast_to(basis[None], (block.cell_count,) + basis.shape)
            if basis.ndim == 2
            else basis
        )

        def cell_energy(
            u_c: Array, b_c: Array, g_c: Array, p_c: Array, w_c: Array
        ) -> Array:
            if b_c.ndim == 2:
                val = ein.contract("qi,i...->q...", b_c, u_c)
                grd = ein.contract("qid,i...->qd...", g_c, u_c)
            else:
                val = ein.contract("qiv,i->qv", b_c, u_c)
                grd = ein.contract("qivd,i->qvd", g_c, u_c)
            density = jnp.asarray(
                action.density(val[None], grd[None], p_c[None], context)
            )[0]
            return jnp.sum(density * w_c)

        cell_hess = jax.jacfwd(jax.grad(cell_energy, argnums=0), argnums=0)
        raw = jax.vmap(cell_hess)(u_ref, basis_batched, grads, pts, wts)
        width = u_ref.shape[1] * comp_count
        k_loc = raw.reshape((block.cell_count, width, width))
        local_blocks.append(jnp.where(active[:, None, None], k_loc, 0.0))

    return _assemble_same_field_cell_blocks(
        discretization,
        action.field_name,
        tuple(local_blocks),
        action_id=action.action_id,
        coupled_components=comp_count > 1,
    )


def _field_component_count(
    discretization: FiniteElementDiscretization, field_name: str, /
) -> int:
    field_idx = discretization._field_index(field_name)
    comp_shape = discretization.dof_maps[field_idx].component_shape
    return prod(comp_shape) if comp_shape else 1


def _reshape_and_mask_local_tangent(
    discretization: FiniteElementDiscretization,
    block_index: int,
    cell_count: int,
    out_field: str,
    in_field: str,
    raw_block: Array,
    active: Array,
    /,
) -> Array:
    out_idx = discretization._field_index(out_field)
    in_idx = discretization._field_index(in_field)
    out_w = discretization.dof_maps[out_idx].cell_dofs[block_index].shape[1]
    in_w = discretization.dof_maps[in_idx].cell_dofs[block_index].shape[1]
    out_comps = _field_component_count(discretization, out_field)
    in_comps = _field_component_count(discretization, in_field)
    if out_field == in_field:
        k_loc = raw_block.reshape((cell_count, out_w * out_comps, in_w * in_comps))
        return jnp.where(active[:, None, None], k_loc, 0.0)
    k_loc = raw_block.reshape((cell_count, out_w, out_comps, in_w, in_comps))
    return jnp.where(active[:, None, None, None, None], k_loc, 0.0)


def _scatter_field_pair_blocks(
    discretization: FiniteElementDiscretization,
    pair_blocks: dict[tuple[str, str], list[Array]],
    action_id: str,
    /,
) -> list[tuple[str, str, SparseCoordinateOperator]]:
    result: list[tuple[str, str, SparseCoordinateOperator]] = []
    for (out_field, in_field), block_list in pair_blocks.items():
        blocks = tuple(block_list)
        if out_field == in_field:
            out_comps = _field_component_count(discretization, out_field)
            op = _assemble_same_field_cell_blocks(
                discretization,
                out_field,
                blocks,
                action_id=action_id,
                coupled_components=out_comps > 1,
            )
        else:
            op = _assemble_cross_field_cell_blocks(
                discretization,
                out_field,
                in_field,
                blocks,
                action_id=action_id,
            )
        result.append((out_field, in_field, op))
    return result


def _assemble_linear_elasticity_tangents(
    action: CellResidualAction,
    discretization: FiniteElementDiscretization,
    coordinates: Array,
    context: FiniteElementExecutionContext,
    /,
) -> list[tuple[str, str, SparseCoordinateOperator]]:
    from .._finite_element_variational import (
        _action_rule,
        _broadcast_elasticity_modulus,
        _hooke_cell_stiffness,
        _validate_elasticity_moduli,
        LinearElasticityKernel,
    )

    kernel = action.kernel
    if not isinstance(kernel, LinearElasticityKernel):
        raise TypeError("Expected a LinearElasticityKernel.")
    if action.input_fields != (action.field_name,):
        raise LinearCapabilityError(
            "Sparse linear-elasticity tangent assembly requires a single matching field."
        )
    out_field = action.field_name
    field_index = discretization._field_index(out_field)
    dimension = discretization.mesh.ambient_dimension
    if discretization.dof_maps[field_index].component_shape != (dimension,):
        raise ValueError(
            "Linear elasticity requires a vector field with one component per "
            "physical coordinate."
        )
    use_b_bar = kernel.stabilization is not None and kernel.stabilization.kind == "b_bar"
    local_blocks: list[Array] = []
    for block_index, block in enumerate(discretization.mesh.blocks):
        start = _block_cell_offset(discretization, block_index)
        block_entities = np.arange(start, start + block.cell_count, dtype=np.int32)
        rule = _action_rule(action, block.name, block.cell_kind)
        pts, grads, wts, _, ref_pts, emb_valid = _block_geometry_for_rule(
            discretization, out_field, block_index, rule, coordinates, block_entities
        )
        active = _block_active_mask(action, discretization, block_entities)
        if emb_valid is not None:
            cell_valid = active & jnp.any(emb_valid, axis=-1)
            quad_valid = cell_valid[:, None] & emb_valid
        else:
            cell_valid = active
            quad_valid = jnp.broadcast_to(cell_valid[:, None], wts.shape)
        lam_raw = _evaluate_block_coefficient(
            kernel.lame_lambda,
            discretization,
            block_index,
            rule,
            ref_pts,
            pts,
            block_entities,
            context,
            expect_scalar=True,
        )
        mu_raw = _evaluate_block_coefficient(
            kernel.shear_modulus,
            discretization,
            block_index,
            rule,
            ref_pts,
            pts,
            block_entities,
            context,
            expect_scalar=True,
        )
        point_shape = (wts.shape[0], wts.shape[1])
        lam_q = _broadcast_elasticity_modulus(
            lam_raw, point_shape, grads.dtype, "lame_lambda"
        )
        mu_q = _broadcast_elasticity_modulus(
            mu_raw, point_shape, grads.dtype, "shear_modulus"
        )
        lam_q, mu_q = _validate_elasticity_moduli(
            lam_q, mu_q, dimension, valid=quad_valid
        )
        one = jnp.asarray(1.0, dtype=grads.dtype)
        lam_q = jnp.where(quad_valid, lam_q, one)
        mu_q = jnp.where(quad_valid, mu_q, one)
        if use_b_bar:
            safe_weights = jnp.where(cell_valid[:, None], wts, jnp.ones_like(wts))
            avg_gradients = cell_averaged_basis_gradients(grads, safe_weights)
            k_loc = b_bar_elasticity_cell_stiffness(
                lam_q, mu_q, safe_weights, grads, avg_gradients
            )
        else:
            k_loc = _hooke_cell_stiffness(lam_q, mu_q, wts, grads)
        local_blocks.append(
            jnp.where(
                cell_valid[:, None, None], k_loc, jnp.asarray(0.0, dtype=k_loc.dtype)
            )
        )
    op = _assemble_same_field_cell_blocks(
        discretization,
        out_field,
        tuple(local_blocks),
        action_id=action.action_id,
        coupled_components=True,
        properties=OperatorProperties(
            self_adjoint=True,
            positive_semidefinite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_semidefinite": "construction",
            },
        ),
    )
    return [(out_field, out_field, op)]


def _assemble_cell_residual_tangents(
    action: CellResidualAction,
    discretization: FiniteElementDiscretization,
    state_by_field: dict[str, Array],
    coordinates: Array,
    context: FiniteElementExecutionContext,
    /,
) -> list[tuple[str, str, SparseCoordinateOperator]]:
    from .._finite_element_variational import _action_rule, LinearElasticityKernel

    if isinstance(action.kernel, LinearElasticityKernel):
        return _assemble_linear_elasticity_tangents(
            action, discretization, coordinates, context
        )

    out_field = action.field_name
    pair_blocks: dict[tuple[str, str], list[Array]] = {
        (out_field, name): [] for name in action.input_fields
    }
    is_f_bar = isinstance(action.kernel, FBarHyperelasticKernel)

    for block_index, block in enumerate(discretization.mesh.blocks):
        start = _block_cell_offset(discretization, block_index)
        block_entities = np.arange(start, start + block.cell_count, dtype=np.int32)
        rule = _action_rule(action, block.name, block.cell_kind)
        rule_identifier = _rule_id(rule)
        pts, out_grads, wts, out_basis, _, emb_valid = _block_geometry_for_rule(
            discretization, out_field, block_index, rule, coordinates, block_entities
        )
        active = _block_active_mask(action, discretization, block_entities)
        if is_f_bar:
            cell_valid = (
                active & jnp.any(emb_valid, axis=-1) if emb_valid is not None else active
            )
            eval_wts = jnp.where(cell_valid[:, None], wts, jnp.ones_like(wts))
        else:
            cell_valid = active
            eval_wts = wts
        in_u_refs: list[Array] = []
        in_bases: list[Array] = []
        in_grads: list[Array] = []
        for in_field in action.input_fields:
            _, g_in, _, b_in, _, _ = _block_geometry_for_rule(
                discretization, in_field, block_index, rule, coordinates, block_entities
            )
            in_u_refs.append(
                _cell_ref_state(discretization, in_field, block_index, state_by_field)
            )
            in_bases.append(
                jnp.broadcast_to(b_in[None], (block.cell_count,) + b_in.shape)
                if b_in.ndim == 2
                else b_in
            )
            in_grads.append(g_in)
        out_shared = out_basis.ndim == 2
        out_basis_batched = (
            jnp.broadcast_to(out_basis[None], (block.cell_count,) + out_basis.shape)
            if out_shared
            else out_basis
        )
        entity_arr = jnp.asarray(block_entities, dtype=jnp.int32)

        def cell_residual(
            u_tuple: tuple[Array, ...],
            b_in_tuple: tuple[Array, ...],
            g_in_tuple: tuple[Array, ...],
            p_c: Array,
            w_c: Array,
            b_out_c: Array,
            g_out_c: Array,
            ent_c: Array,
        ) -> Array:
            vals_list = []
            grads_list = []
            for u_c, b_c, g_c in zip(u_tuple, b_in_tuple, g_in_tuple, strict=True):
                if b_c.ndim == 2:
                    vals_list.append(ein.contract("qi,i...->q...", b_c, u_c)[None])
                    grads_list.append(ein.contract("qid,i...->qd...", g_c, u_c)[None])
                else:
                    vals_list.append(ein.contract("qiv,i->qv", b_c, u_c)[None])
                    grads_list.append(ein.contract("qivd,i->qvd", g_c, u_c)[None])
            test_basis = b_out_c if out_shared else b_out_c[None]
            if isinstance(action.kernel, FBarHyperelasticKernel):
                return jnp.asarray(
                    action.kernel.evaluate_residual(
                        tuple(vals_list),
                        tuple(grads_list),
                        p_c[None],
                        w_c[None],
                        test_basis,
                        g_out_c[None],
                        context,
                        entity_indices=ent_c[None],
                        support_id=discretization.support.support_id,
                        entity_set_id=discretization.cell_domain.entity_set_id,
                        rule_id=rule_identifier,
                    )
                )[0]
            return jnp.asarray(
                action.kernel(
                    tuple(vals_list),
                    tuple(grads_list),
                    p_c[None],
                    w_c[None],
                    test_basis,
                    g_out_c[None],
                    context,
                )
            )[0]

        jac_tuple = jax.vmap(jax.jacfwd(cell_residual, argnums=0))(
            tuple(in_u_refs),
            tuple(in_bases),
            tuple(in_grads),
            pts,
            eval_wts,
            out_basis_batched,
            out_grads,
            entity_arr,
        )
        for in_field, raw_jac in zip(action.input_fields, jac_tuple, strict=True):
            pair_blocks[(out_field, in_field)].append(
                _reshape_and_mask_local_tangent(
                    discretization,
                    block_index,
                    block.cell_count,
                    out_field,
                    in_field,
                    raw_jac,
                    cell_valid,
                )
            )
    return _scatter_field_pair_blocks(discretization, pair_blocks, action.action_id)


def _local_functional_block_hessian(
    action: LocalFunctionalAction,
    block_name: str,
    input_indices: dict[str, int],
    functional_context: FunctionalContext,
    in_u_refs: tuple[Array, ...],
    in_bases: tuple[Array, ...],
    in_grads: tuple[Array, ...],
    phys_pts: Array,
    phys_wts: Array,
    entity_arr: Array,
    /,
    *,
    support_id: str,
    entity_set_id: str,
    rule_id: str,
) -> tuple[tuple[Array, ...], ...]:
    semantic_to_field = action.semantic_to_field

    def cell_energy(
        u_tuple: tuple[Array, ...],
        b_tuple: tuple[Array, ...],
        g_tuple: tuple[Array, ...],
        p_c: Array,
        w_c: Array,
        ent_c: Array,
    ) -> Array:
        jets = {}
        for spec in action.term.fields:
            field_name = semantic_to_field[spec.field_name]
            idx = input_indices[field_name]
            u_c = u_tuple[idx]
            b_c = b_tuple[idx]
            g_c = g_tuple[idx]
            if b_c.ndim == 2:
                val = (
                    ein.contract("qi,i...->q...", b_c, u_c)[None] if spec.value else None
                )
                grd = (
                    jnp.moveaxis(ein.contract("qid,i...->qd...", g_c, u_c)[None], 2, -1)
                    if spec.gradient
                    else None
                )
            else:
                val = ein.contract("qiv,i->qv", b_c, u_c)[None] if spec.value else None
                grd = (
                    ein.contract("qivd,i->qvd", g_c, u_c)[None] if spec.gradient else None
                )
            jets[spec.field_name] = LocalFieldJet(value=val, gradient=grd)
        geometry = LocalGeometry(
            p_c[None], entity_indices=ent_c[None], block_name=block_name
        )
        if isinstance(action.term.density, _SupportBoundLocalDensity):
            density = jnp.asarray(
                action.term.density.evaluate_on_support(
                    jets,
                    geometry,
                    functional_context,
                    support_id=support_id,
                    entity_set_id=entity_set_id,
                    rule_id=rule_id,
                )
            )[0]
        else:
            density = jnp.asarray(
                action.term.density(jets, geometry, functional_context)
            )[0]
        return action.term.weight * jnp.sum(density * w_c)

    return jax.vmap(jax.jacfwd(jax.grad(cell_energy, argnums=0), argnums=0))(
        in_u_refs, in_bases, in_grads, phys_pts, phys_wts, entity_arr
    )


def _assemble_local_functional_tangents(
    action: LocalFunctionalAction,
    discretization: FiniteElementDiscretization,
    state_by_field: dict[str, Array],
    coordinates: Array,
    context: FiniteElementExecutionContext,
    /,
) -> list[tuple[str, str, SparseCoordinateOperator]]:
    from .._finite_element_variational import _action_domain, _action_rule

    domain = _action_domain(action, discretization)
    if domain.kind != "cell":
        raise LinearCapabilityError(
            "Sparse tangent assembly for LocalFunctionalAction requires a cell domain."
        )
    input_indices = {name: idx for idx, name in enumerate(action.input_fields)}
    functional_context = FunctionalContext(time=context.time, user_args=context.user_args)
    pair_blocks: dict[tuple[str, str], list[Array]] = {
        (out_field, in_field): []
        for out_field in action.output_fields
        for in_field in action.input_fields
    }

    for block_index, block in enumerate(discretization.mesh.blocks):
        start = _block_cell_offset(discretization, block_index)
        block_entities = np.arange(start, start + block.cell_count, dtype=np.int32)
        rule = _action_rule(action, block.name, block.cell_kind)
        active = _block_active_mask(action, discretization, block_entities)
        in_u_refs: list[Array] = []
        in_bases: list[Array] = []
        in_grads: list[Array] = []
        phys_pts: Array | None = None
        phys_wts: Array | None = None
        for in_field in action.input_fields:
            pts, grads, wts, basis, _, _ = _block_geometry_for_rule(
                discretization, in_field, block_index, rule, coordinates, block_entities
            )
            if phys_pts is None or phys_wts is None:
                phys_pts, phys_wts = pts, wts
            in_u_refs.append(
                _cell_ref_state(discretization, in_field, block_index, state_by_field)
            )
            in_bases.append(
                jnp.broadcast_to(basis[None], (block.cell_count,) + basis.shape)
                if basis.ndim == 2
                else basis
            )
            in_grads.append(grads)
        if phys_pts is None or phys_wts is None:
            raise RuntimeError("Functional action has no input fields.")
        hess_tuple = _local_functional_block_hessian(
            action,
            block.name,
            input_indices,
            functional_context,
            tuple(in_u_refs),
            tuple(in_bases),
            tuple(in_grads),
            phys_pts,
            phys_wts,
            jnp.asarray(block_entities, dtype=jnp.int32),
            support_id=discretization.support.support_id,
            entity_set_id=domain.entity_set_id,
            rule_id=_rule_id(rule),
        )
        for out_field in action.output_fields:
            out_pos = input_indices[out_field]
            for in_field in action.input_fields:
                in_pos = input_indices[in_field]
                pair_blocks[(out_field, in_field)].append(
                    _reshape_and_mask_local_tangent(
                        discretization,
                        block_index,
                        block.cell_count,
                        out_field,
                        in_field,
                        hess_tuple[out_pos][in_pos],
                        active,
                    )
                )
    return _scatter_field_pair_blocks(discretization, pair_blocks, action.action_id)


def _action_tangent_contributions(
    problem: CompiledFiniteElementProblem,
    action_index: int,
    action: FiniteElementAction,
    discretization: FiniteElementDiscretization,
    state_by_field: dict[str, Array],
    coordinates: Array,
    context: FiniteElementExecutionContext,
    /,
) -> list[tuple[str, str, SparseCoordinateOperator]]:
    from .._finite_element_variational import (
        CellBilinearAction,
        CellEnergyAction,
        CellResidualAction,
        LocalFunctionalAction,
    )

    if isinstance(action, (SourceAction, BoundaryLoadAction)):
        return []
    if isinstance(
        action,
        (DiffusionAction, TensorDiffusionAction, MassAction, CellBilinearAction),
    ):
        op = _assemble_linear_cell_action_tangent(
            action, discretization, coordinates, context
        )
        return [(action.field_name, action.field_name, op)]
    if isinstance(action, CellEnergyAction):
        op = _assemble_cell_energy_tangent(
            action, discretization, state_by_field, coordinates, context
        )
        return [(action.field_name, action.field_name, op)]
    if isinstance(action, CellResidualAction):
        return _assemble_cell_residual_tangents(
            action, discretization, state_by_field, coordinates, context
        )
    if isinstance(action, LocalFunctionalAction):
        return _assemble_local_functional_tangents(
            action, discretization, state_by_field, coordinates, context
        )
    if isinstance(action, ExteriorNitscheAction):
        worksets = tuple(
            ws
            for ws in problem._workset_program.worksets
            if action_index in ws.action_index_values
        )
        field_index = discretization._field_index(action.field_name)
        comp_count = (
            prod(discretization.dof_maps[field_index].component_shape)
            if discretization.dof_maps[field_index].component_shape
            else 1
        )
        local_blocks = assemble_exterior_nitsche_block_tangents(
            discretization,
            field_index,
            state_by_field[action.field_name],
            action,
            worksets,
            context,
        )
        op = _assemble_same_field_cell_blocks(
            discretization,
            action.field_name,
            local_blocks,
            action_id=action.action_id,
            coupled_components=comp_count > 1,
        )
        return [(action.field_name, action.field_name, op)]
    if isinstance(action, GhostPenaltyFacetAction):
        worksets = tuple(
            ws
            for ws in problem._workset_program.worksets
            if action_index in ws.action_index_values
        )
        field_index = discretization._field_index(action.field_name)
        op = assemble_ghost_penalty_sparse_operator(
            discretization, field_index, action, worksets, context
        )
        return [(action.field_name, action.field_name, op)]
    raise LinearCapabilityError(
        f"Sparse tangent assembly does not support action type {type(action).__name__}."
    )


def _sum_sparse_terms(terms: list[SparseCoordinateOperator], /) -> AbstractLinearOperator:
    result: AbstractLinearOperator = terms[0]
    for term in terms[1:]:
        result = result + term
    return result


def _empty_field_operator(
    discretization: FiniteElementDiscretization, field_name: str, /
) -> SparseCoordinateOperator:
    field_index = discretization._field_index(field_name)
    field_space = discretization.field_spaces[field_index].vector_space
    with jax.ensure_compile_time_eval():
        relation = EdgeRelation(
            jnp.empty((0,), dtype=jnp.int32),
            jnp.empty((0,), dtype=jnp.int32),
            source_size=field_space.size,
            target_size=field_space.size,
        )
    return SparseCoordinateOperator(
        relation,
        jnp.empty((0,), dtype=discretization.coefficient_dtype),
        source=field_space,
        target=field_space,
        operator_id=canonical_fingerprint(
            {
                "kind": "fe-tangent-zero-operator",
                "space": field_space.space_id,
            }
        ),
    )


def _build_full_tangent_operator(
    problem: CompiledFiniteElementProblem,
    state: object,
    args: object,
    /,
) -> AbstractLinearOperator:
    discretization = problem.discretization
    if not isinstance(discretization, FiniteElementDiscretization):
        raise LinearCapabilityError(
            "Sparse tangent assembly requires a FiniteElementDiscretization."
        )
    context = problem._execution_context(args)
    full_state = problem.expand(state, context)
    states = full_state if isinstance(full_state, tuple) else (full_state,)
    bindings = {
        name: discretization.local_field_binding(name)
        for name in problem.form.field_names
    }
    state_by_field = {
        name: bindings[name].flatten(value)
        for name, value in zip(problem.form.field_names, states, strict=True)
    }
    coordinates = _runtime_coordinates(context)
    grouped: dict[tuple[str, str], list[SparseCoordinateOperator]] = {}
    for action_index, action in enumerate(problem.form.actions):
        for row_field, col_field, op in _action_tangent_contributions(
            problem,
            action_index,
            action,
            discretization,
            state_by_field,
            coordinates,
            context,
        ):
            grouped.setdefault((row_field, col_field), []).append(op)

    fields = problem.form.field_names
    if len(fields) == 1:
        name = fields[0]
        terms = grouped.get((name, name), [])
        return (
            _sum_sparse_terms(terms)
            if terms
            else _empty_field_operator(discretization, name)
        )

    full_space = problem.full_space
    if not isinstance(full_space, BlockSpace):
        raise RuntimeError("Multi-field finite-element form requires a BlockSpace.")
    rows = []
    for row_field in fields:
        row_blocks: list[AbstractLinearOperator | None] = []
        for col_field in fields:
            terms = grouped.get((row_field, col_field), [])
            row_blocks.append(_sum_sparse_terms(terms) if terms else None)
        rows.append(tuple(row_blocks))
    return BlockLinearOperator(
        tuple(rows),
        source=full_space,
        target=full_space,
        operator_id=canonical_fingerprint(
            {
                "kind": "fe-tangent-block-operator",
                "compilation": problem.compilation_id,
            }
        ),
    )


def _bind_tangent_spaces(
    operator: AbstractSparseLinearOperator,
    problem: CompiledFiniteElementProblem,
    /,
) -> SparseCoordinateOperator:
    if not isinstance(operator, SparseCoordinateOperator):
        raise TypeError("Assembled tangent must be a SparseCoordinateOperator.")
    return SparseCoordinateOperator(
        operator.relation,
        operator.coefficients,
        source=problem.state_space,
        target=problem.residual_space,
        properties=OperatorProperties(),
        operator_id=canonical_fingerprint(
            {
                "kind": "finite-element-tangent-operator",
                "compilation": problem.compilation_id,
                "operator": operator.operator_id,
            }
        ),
        storage_plan=operator._storage_plan,
    )


def plan_finite_element_tangent(
    problem: CompiledFiniteElementProblem,
    state: object,
    args: object = None,
    /,
    *,
    policy: SparseAssemblyPolicy | None = None,
) -> PreparedFiniteElementTangent:
    """Plan symbolic CSR tangent assembly and evaluate the tangent at ``(state, args)``."""
    from .._finite_element_variational import CompiledFiniteElementProblem

    if not isinstance(problem, CompiledFiniteElementProblem):
        raise TypeError("problem must be CompiledFiniteElementProblem.")
    if policy is not None and not isinstance(policy, SparseAssemblyPolicy):
        raise TypeError("policy must be SparseAssemblyPolicy or None.")
    full_tangent = _build_full_tangent_operator(problem, state, args)
    has_constraint = any(c is not None for c in problem.constraints)
    if has_constraint:
        constraint_map = problem.constraint_map
        if constraint_map is None:
            raise RuntimeError("Constrained FE problem is missing its ConstraintMap.")
        reduction = constraint_map.prepare_sparse_reduction(full_tangent, policy=policy)
        operator = _bind_tangent_spaces(reduction.operator, problem)
        return PreparedFiniteElementTangent(
            problem.compilation_id,
            reduction.plan,
            reduction,
            operator,
            reduction.numeric_version,
            None,
        )
    assembly_plan = plan_sparse_assembly(full_tangent, policy)
    if assembly_plan.uses_materialization:
        raise LinearCapabilityError(
            "Finite-element tangent assembly requires structurally sparse actions."
        )
    full_assembly = prepare_sparse_assembly(assembly_plan, full_tangent)
    operator = _bind_tangent_spaces(full_assembly.operator, problem)
    return PreparedFiniteElementTangent(
        problem.compilation_id,
        assembly_plan,
        None,
        operator,
        full_assembly.numeric_version,
        full_assembly,
    )


def refresh_finite_element_tangent(
    prepared: PreparedFiniteElementTangent,
    problem: CompiledFiniteElementProblem,
    state: object,
    args: object = None,
    /,
) -> PreparedFiniteElementTangent:
    """Refresh numeric CSR tangent entries at a new ``state`` without symbolic re-planning."""
    from .._finite_element_variational import CompiledFiniteElementProblem

    if not isinstance(prepared, PreparedFiniteElementTangent):
        raise TypeError("prepared must be PreparedFiniteElementTangent.")
    if not isinstance(problem, CompiledFiniteElementProblem):
        raise TypeError("problem must be CompiledFiniteElementProblem.")
    if prepared.compilation_id != problem.compilation_id:
        raise ValueError(
            "PreparedFiniteElementTangent belongs to a different compiled problem."
        )
    full_tangent = _build_full_tangent_operator(problem, state, args)
    if prepared.constraint_reduction is not None:
        constraint_map = problem.constraint_map
        if constraint_map is None:
            raise RuntimeError("Constrained FE problem is missing its ConstraintMap.")
        refreshed = constraint_map.refresh_sparse_reduction(
            prepared.constraint_reduction, full_tangent
        )
        operator = _bind_tangent_spaces(refreshed.operator, problem)
        return PreparedFiniteElementTangent(
            problem.compilation_id,
            refreshed.plan,
            refreshed,
            operator,
            refreshed.numeric_version,
            None,
        )
    if prepared._full_assembly is None:
        raise ValueError("PreparedFiniteElementTangent lost its symbolic assembly state.")
    refreshed_assembly = refresh_sparse_assembly(prepared._full_assembly, full_tangent)
    operator = _bind_tangent_spaces(refreshed_assembly.operator, problem)
    return PreparedFiniteElementTangent(
        problem.compilation_id,
        prepared.assembly_plan,
        None,
        operator,
        refreshed_assembly.numeric_version,
        refreshed_assembly,
    )


def assemble_finite_element_tangent(
    problem: CompiledFiniteElementProblem,
    state: object,
    args: object = None,
    /,
    *,
    policy: SparseAssemblyPolicy | None = None,
) -> AbstractSparseLinearOperator:
    """Assemble the exact sparse CSR tangent operator ``dR/du`` at ``(state, args)``."""
    return plan_finite_element_tangent(problem, state, args, policy=policy).operator


__all__ = [
    "PreparedFiniteElementTangent",
    "assemble_finite_element_tangent",
    "plan_finite_element_tangent",
    "refresh_finite_element_tangent",
]
