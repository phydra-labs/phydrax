#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import assert_never, Literal, TYPE_CHECKING, TypeAlias

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...discretization.fem._generic import FiniteElementDiscretization
from ...linalg import (
    DenseLinearOperator,
    FactorizationPolicy,
    factorize,
    OperatorProperties,
    PreparedFactorization,
)
from ...typing import parse


if TYPE_CHECKING:
    from ...integration._rules import ReferenceRule


_BlockMassStrategy: TypeAlias = Literal[
    "diagonal",
    "affine_scaled",
    "weight_adjusted",
    "exact_batched",
]
DiscontinuousMassStrategy: TypeAlias = Literal["auto", _BlockMassStrategy]


class DiscontinuousMassEvidence(StrictModule, NonTrainableState):
    minimum_eigenvalue: Array
    maximum_condition: Array
    positive_definite: Array
    strategies: tuple[str, ...] = eqx.field(static=True)
    resident_factor_bytes: int = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)


class PreparedDiscontinuousMassInverse(StrictModule):
    discretization: FiniteElementDiscretization
    field_name: str = eqx.field(static=True)
    strategies: tuple[_BlockMassStrategy, ...] = eqx.field(static=True)
    routes: tuple[Array, ...]
    mass_matrices: tuple[Array, ...]
    inverse_diagonals: tuple[Array, ...]
    scales: tuple[Array, ...]
    weight_adjusted_matrices: tuple[Array, ...]
    factorizations: tuple[tuple[PreparedFactorization, ...], ...]
    evidence: DiscontinuousMassEvidence
    operator_id: str = eqx.field(static=True)

    def __init__(
        self,
        discretization: FiniteElementDiscretization,
        field_name: str,
        volume_rules: ReferenceRule | Mapping[str, ReferenceRule],
        /,
        *,
        strategy: DiscontinuousMassStrategy = "auto",
        structure_tolerance: float = 1.0e-11,
    ) -> None:
        if not isinstance(discretization, FiniteElementDiscretization):
            raise TypeError("discretization must be FiniteElementDiscretization.")
        selected_strategy = parse(strategy, DiscontinuousMassStrategy, "strategy")
        tolerance = float(structure_tolerance)
        if not np.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("structure_tolerance must be finite and positive.")
        field = str(field_name)
        field_index = discretization._field_index(field)
        rules = (
            dict(volume_rules)
            if isinstance(volume_rules, Mapping)
            else {discretization.mesh.blocks[0].name: volume_rules}
        )
        if set(rules) != {block.name for block in discretization.mesh.blocks}:
            raise ValueError("One exact mass quadrature rule is required per mesh block.")
        all_routes = []
        all_matrices = []
        all_inverse_diagonals = []
        all_scales = []
        all_weight_adjusted = []
        all_factorizations = []
        strategies: list[_BlockMassStrategy] = []
        minimum = np.inf
        condition = 0.0
        factor_bytes = 0
        properties = OperatorProperties(
            self_adjoint=True,
            positive_definite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_definite": "verified",
            },
        )
        for block_index, block in enumerate(discretization.mesh.blocks):
            prepared = _prepare_mass_block(
                discretization,
                field,
                field_index,
                block_index,
                block.name,
                rules[block.name],
                selected_strategy,
                tolerance,
                properties,
            )
            minimum = min(minimum, prepared.minimum)
            condition = max(condition, prepared.condition)
            factor_bytes += prepared.factor_bytes
            strategies.append(prepared.strategy)
            all_routes.append(prepared.routes)
            all_matrices.append(prepared.matrices)
            all_inverse_diagonals.append(prepared.inverse_diagonal)
            all_scales.append(prepared.scales)
            all_weight_adjusted.append(prepared.weight_adjusted)
            all_factorizations.append(prepared.factorizations)
        if not np.isfinite(minimum) or minimum <= 0.0 or not np.isfinite(condition):
            raise ValueError(
                "Local discontinuous mass matrices must be positive definite."
            )
        evidence_id = canonical_fingerprint(
            {
                "kind": "discontinuous-mass-evidence",
                "field": field,
                "minimum_eigenvalue": minimum,
                "maximum_condition": condition,
                "strategies": tuple(strategies),
                "resident_factor_bytes": factor_bytes,
            }
        )
        self.discretization = discretization
        self.field_name = field
        self.strategies = tuple(strategies)
        self.routes = tuple(all_routes)
        self.mass_matrices = tuple(all_matrices)
        self.inverse_diagonals = tuple(all_inverse_diagonals)
        self.scales = tuple(all_scales)
        self.weight_adjusted_matrices = tuple(all_weight_adjusted)
        self.factorizations = tuple(all_factorizations)
        self.evidence = DiscontinuousMassEvidence(
            jnp.asarray(minimum),
            jnp.asarray(condition),
            jnp.asarray(True),
            tuple(strategies),
            factor_bytes,
            evidence_id,
        )
        self.operator_id = canonical_fingerprint(
            {
                "kind": "prepared-discontinuous-mass-inverse",
                "discretization": discretization.prepared_id,
                "field": field,
                "strategies": tuple(strategies),
                "factorizations": tuple(
                    tuple(value.factorization_id for value in block)
                    for block in all_factorizations
                ),
                "evidence": evidence_id,
            }
        )

    def apply(self, residual: ArrayLike, /) -> Array:
        """Apply the block mass inverse.

        Derivatives are those of the factorized solves: tangents pass through the
        solve's linear, transposable derivative, gated by the primal solve status.
        Status evidence is never recomputed from tangent data.
        """
        value = jnp.asarray(residual)
        result = jnp.zeros_like(value)
        blocks = zip(
            self.routes,
            self.inverse_diagonals,
            self.scales,
            self.weight_adjusted_matrices,
            self.factorizations,
            strict=True,
        )
        for strategy, block in zip(self.strategies, blocks, strict=True):
            routes, inverse_diagonal, scales, weight_adjusted, factors = block
            local = value[routes]
            local_flat = local.reshape((local.shape[0], local.shape[1], -1))
            match strategy:
                case "diagonal":
                    solved_flat = local_flat * inverse_diagonal[..., None]
                case "affine_scaled":
                    solved_flat = (
                        _solve_grouped_factor(factors[0], local_flat)
                        / scales[:, None, None]
                    )
                case "weight_adjusted":
                    first = _solve_grouped_factor(factors[0], local_flat)
                    weighted = ein.contract(
                        "cij,cjk->cik", weight_adjusted, first, backend="jax"
                    )
                    solved_flat = _solve_grouped_factor(factors[0], weighted)
                case "exact_batched":
                    solved_cells = tuple(
                        _solve_grouped_factor(factor, local_flat[cell : cell + 1])[0]
                        for cell, factor in enumerate(factors)
                    )
                    solved_flat = jnp.stack(solved_cells, axis=0)
                case _:
                    assert_never(strategy)
            result = result.at[routes].set(
                solved_flat.reshape(local.shape), unique_indices=True
            )
        return result


@dataclass(frozen=True, slots=True)
class _PreparedMassBlock:
    strategy: _BlockMassStrategy
    routes: Array
    matrices: Array
    inverse_diagonal: Array
    scales: Array
    weight_adjusted: Array
    factorizations: tuple[PreparedFactorization, ...]
    minimum: float
    condition: float
    factor_bytes: int


def _prepare_mass_block(
    discretization: FiniteElementDiscretization,
    field: str,
    field_index: int,
    block_index: int,
    block_name: str,
    rule: ReferenceRule,
    selected_strategy: DiscontinuousMassStrategy,
    tolerance: float,
    properties: OperatorProperties,
    /,
) -> _PreparedMassBlock:
    """Certify local mass structure and prepare its selected inverse action."""
    from ...integration._rules import reference_rule_data

    element = discretization.elements[field_index][block_index]
    dof_map = discretization.dof_maps[field_index]
    if element.continuity != "discontinuous" or dof_map.association != "cell":
        raise ValueError("Discontinuous mass inversion requires a cell-local L2 field.")
    rule_data = reference_rule_data(rule)
    if rule_data.cell != element.cell_kind:
        raise ValueError("Mass quadrature must match each FE cell kind.")
    geometry = discretization.evaluate_block_geometry(
        field,
        block_index,
        discretization.default_runtime.coordinates,
        rule_data.points,
        rule_data.weights,
    )
    basis = geometry.basis_values
    physical_weights = geometry.physical_weights
    if basis.ndim == 2:
        matrices = ein.contract(
            "cq,qi,qj->cij",
            physical_weights,
            basis,
            basis,
            backend="jax",
        )
        basis_host = np.asarray(basis)
    else:
        matrices = ein.contract(
            "cq,cqi,cqj->cij",
            physical_weights,
            basis,
            basis,
            backend="jax",
        )
        basis_host = np.asarray(basis[0])
    matrices_np = np.asarray(matrices)
    eigenvalues = np.linalg.eigvalsh(matrices_np)
    minimum = float(np.min(eigenvalues))
    condition = float(max(np.linalg.cond(matrix) for matrix in matrices_np))
    diagonal = np.stack(tuple(np.diag(matrix) for matrix in matrices_np), axis=0)
    diagonal_matrices = np.zeros_like(matrices_np)
    indices = np.arange(diagonal.shape[1])
    diagonal_matrices[:, indices, indices] = diagonal
    diagonal_defect = np.max(np.abs(matrices_np - diagonal_matrices)) / max(
        1.0, float(np.max(np.abs(matrices_np)))
    )
    reference_physical = matrices_np[0]
    trace = np.trace(matrices_np, axis1=-2, axis2=-1)
    scale_values = trace / trace[0]
    affine_defect = max(
        float(
            np.max(np.abs(matrices_np - scale_values[:, None, None] * reference_physical))
        )
        / max(1.0, float(np.max(np.abs(matrices_np)))),
        0.0,
    )
    block_strategy: _BlockMassStrategy
    if selected_strategy == "auto":
        block_strategy = (
            "diagonal"
            if diagonal_defect <= tolerance
            else "affine_scaled"
            if affine_defect <= tolerance
            else "weight_adjusted"
        )
    else:
        block_strategy = selected_strategy
    if block_strategy == "diagonal" and diagonal_defect > tolerance:
        raise ValueError("Requested diagonal mass is not diagonal.")
    if block_strategy == "affine_scaled" and affine_defect > tolerance:
        raise ValueError("Requested affine-scaled mass matrices are not proportional.")

    block_factorizations: tuple[PreparedFactorization, ...]
    inverse_diagonal = jnp.zeros((0, 0), dtype=matrices.dtype)
    scales = jnp.asarray(scale_values)
    weight_adjusted = jnp.zeros((0, 0, 0), dtype=matrices.dtype)
    factor_bytes = 0
    match block_strategy:
        case "diagonal":
            inverse_diagonal = 1.0 / jnp.asarray(diagonal)
            block_factorizations = ()
        case "affine_scaled":
            factor = _factor_mass_matrix(
                jnp.asarray(reference_physical),
                properties,
                field,
                block_name,
                "affine-reference",
            )
            block_factorizations = (factor,)
            factor_bytes = reference_physical.nbytes
        case "weight_adjusted":
            reference_weights = np.asarray(rule_data.weights)
            reference_mass = ein.contract(
                "q,qi,qj->ij",
                reference_weights,
                basis_host,
                basis_host,
            )
            jacobian = np.asarray(physical_weights) / reference_weights[None, :]
            reciprocal_mass = ein.contract(
                "cq,qi,qj->cij",
                reference_weights[None, :] / jacobian,
                basis_host,
                basis_host,
            )
            factor = _factor_mass_matrix(
                jnp.asarray(reference_mass),
                properties,
                field,
                block_name,
                "weight-adjusted-reference",
            )
            block_factorizations = (factor,)
            weight_adjusted = jnp.asarray(reciprocal_mass)
            factor_bytes = reference_mass.nbytes + reciprocal_mass.nbytes
        case "exact_batched":
            block_factorizations = tuple(
                _factor_mass_matrix(
                    matrix,
                    properties,
                    field,
                    block_name,
                    f"exact-{cell}",
                )
                for cell, matrix in enumerate(matrices)
            )
            factor_bytes = matrices_np.nbytes
        case _:
            assert_never(block_strategy)
    return _PreparedMassBlock(
        block_strategy,
        dof_map.cell_dofs[block_index],
        matrices,
        inverse_diagonal,
        scales,
        weight_adjusted,
        block_factorizations,
        minimum,
        condition,
        factor_bytes,
    )


def _factor_mass_matrix(
    matrix: Array,
    properties: OperatorProperties,
    field: str,
    block: str,
    label: str,
    /,
) -> PreparedFactorization:
    return factorize(
        DenseLinearOperator(
            matrix,
            properties=properties,
            operator_id=canonical_fingerprint(
                {
                    "kind": "local-discontinuous-mass",
                    "field": field,
                    "block": block,
                    "label": label,
                    "matrix": array_tree_fingerprint(np.asarray(matrix)),
                }
            ),
        ),
        FactorizationPolicy("cholesky"),
    )


def _solve_grouped_factor(
    factorization: PreparedFactorization,
    right_hand_sides: Array,
    /,
) -> Array:
    cell_count, local_width, component_count = right_hand_sides.shape
    grouped = jnp.transpose(right_hand_sides, (1, 0, 2)).reshape(
        (local_width, cell_count * component_count)
    )
    solved = factorization.solve(grouped)
    value = eqx.error_if(
        solved.value,
        ~solved.successful,
        "Local discontinuous mass factorization failed.",
    )
    return jnp.transpose(
        value.reshape((local_width, cell_count, component_count)),
        (1, 0, 2),
    )


__all__ = [
    "DiscontinuousMassEvidence",
    "DiscontinuousMassStrategy",
    "PreparedDiscontinuousMassInverse",
]
