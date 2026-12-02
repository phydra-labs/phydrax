#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import Any, final, TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, core as jax_core
from jax.typing import ArrayLike

from phydrax.typing import PyTree

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..typing import checked
from ._assembly import (
    plan_sparse_assembly,
    prepare_sparse_assembly,
    PreparedSparseAssembly,
    refresh_sparse_assembly,
    SparseAssemblyPlan,
    SparseAssemblyPolicy,
)
from ._operators import (
    AbstractLinearOperator,
    FunctionLinearOperator,
    TransposeLinearOperator,
)
from ._properties import LinearCapabilityError, OperatorProperties, PropertyEvidence
from ._spaces import (
    _coordinate_dtype,
    _has_euclidean_pairing,
    AbstractVectorSpace,
    DualSpace,
)


if TYPE_CHECKING:
    from ..sparse import EdgeRelation, SparseCoordinateOperator
    from ..sparse._linear import _SparseStoragePlan


def _prolongation_has_identity_pivots(
    prolongation_plan: SparseAssemblyPlan,
    prolongation_values: Array,
    reduced_size: int,
    full_size: int,
    /,
) -> bool:
    """Return whether every reduced column has an independent unit-row pivot."""
    if reduced_size == 0:
        return True
    if isinstance(prolongation_values, jax_core.Tracer):
        return False
    values = np.asarray(prolongation_values)
    if not np.all(np.isfinite(values)):
        return False
    nonzero = values != 0
    rows = np.asarray(prolongation_plan.row_indices, dtype=np.int64)[nonzero]
    columns = np.asarray(prolongation_plan.column_indices, dtype=np.int64)[nonzero]
    nonzero_values = values[nonzero]
    if rows.size < reduced_size:
        return False
    row_counts = np.bincount(rows, minlength=full_size)
    unit_pivots = (row_counts[rows] == 1) & (nonzero_values == 1)
    return np.unique(columns[unit_pivots]).size == reduced_size


def _prolongation_is_real(
    full_space: AbstractVectorSpace,
    prolongation_values: Array,
    /,
) -> bool:
    if not np.issubdtype(_coordinate_dtype(full_space), np.complexfloating):
        return True
    if isinstance(prolongation_values, jax_core.Tracer):
        return False
    return bool(np.all(np.imag(np.asarray(prolongation_values)) == 0))


def _selection_reduced_properties(
    properties: OperatorProperties,
    /,
    *,
    euclidean_congruence: bool,
) -> OperatorProperties:
    diagonal = properties.diagonal
    self_adjoint = euclidean_congruence and properties.self_adjoint
    positive_semidefinite = euclidean_congruence and properties.positive_semidefinite
    positive_definite = euclidean_congruence and properties.positive_definite
    evidence: dict[str, PropertyEvidence] = {}
    if diagonal and properties.certifies("diagonal"):
        evidence["diagonal"] = "transformed"
    if self_adjoint and properties.certifies("self_adjoint"):
        evidence["self_adjoint"] = "transformed"
    if positive_semidefinite and properties.certifies("positive_semidefinite"):
        evidence["positive_semidefinite"] = "transformed"
    if positive_definite and properties.certifies("positive_definite"):
        evidence["positive_definite"] = "transformed"
    return OperatorProperties(
        diagonal=diagonal,
        self_adjoint=self_adjoint,
        positive_semidefinite=positive_semidefinite,
        positive_definite=positive_definite,
        evidence=evidence,
    )


def _galerkin_reduced_properties(
    properties: OperatorProperties,
    /,
    *,
    full_column_rank: bool,
    real_congruence: bool,
    euclidean_congruence: bool,
) -> OperatorProperties:
    if not (real_congruence and euclidean_congruence):
        return OperatorProperties()
    preserve_pd = properties.certifies("positive_definite") and full_column_rank
    self_adjoint = properties.self_adjoint
    positive_semidefinite = properties.positive_semidefinite or preserve_pd
    evidence: dict[str, PropertyEvidence] = {}
    if self_adjoint and properties.certifies("self_adjoint"):
        evidence["self_adjoint"] = "transformed"
    if positive_semidefinite and (
        properties.certifies("positive_semidefinite") or preserve_pd
    ):
        evidence["positive_semidefinite"] = "transformed"
    if preserve_pd:
        evidence["positive_definite"] = "transformed"
    return OperatorProperties(
        self_adjoint=self_adjoint,
        positive_semidefinite=positive_semidefinite,
        positive_definite=preserve_pd,
        evidence=evidence,
    )


@final
class _PreparedReductionState(StrictModule, NonTrainableState):
    """Internal cached symbolic state for one prepared sparse reduction."""

    operator_assembly: PreparedSparseAssembly
    galerkin_assembly: PreparedSparseAssembly | None
    prolongation_coord: SparseCoordinateOperator | None
    operator_coord_template: SparseCoordinateOperator | None
    kept_indices: Array | None
    reduced_relation: EdgeRelation
    reduced_storage_plan: _SparseStoragePlan
    target: AbstractVectorSpace
    full_column_rank: bool = eqx.field(static=True)
    is_coordinate_selection: bool = eqx.field(static=True)
    is_real_prolongation: bool = eqx.field(static=True)
    euclidean_congruence: bool = eqx.field(static=True)


@final
class PreparedConstraintReduction(StrictModule, NonTrainableState):
    """Cached symbolic sparse reduction ``P^T A P`` with O(nnz) numeric refresh."""

    operator: SparseCoordinateOperator
    plan: SparseAssemblyPlan
    numeric_version: Array
    _state: _PreparedReductionState
    constraint_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        constraint_id: str,
        operator: SparseCoordinateOperator,
        plan: SparseAssemblyPlan,
        numeric_version: ArrayLike,
        state: _PreparedReductionState,
    ) -> None:
        version = jnp.asarray(numeric_version, dtype=jnp.int32)
        if version.ndim != 0:
            raise ValueError("numeric_version must be scalar.")
        version = eqx.error_if(
            version,
            version < 0,
            "numeric_version must be non-negative.",
        )
        self.operator = operator
        self.plan = plan
        self.numeric_version = version
        self._state = state
        self.constraint_id = str(constraint_id)


class ConstraintMap(StrictModule, NonTrainableState):
    """Affine parameterization ``u = P z + g`` over declared vector spaces."""

    full_space: AbstractVectorSpace
    reduced_space: AbstractVectorSpace
    prolongation: AbstractLinearOperator
    dual_pullback: AbstractLinearOperator
    constraint_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        full_space: AbstractVectorSpace,
        reduced_space: AbstractVectorSpace,
        prolongation: AbstractLinearOperator,
        /,
        *,
        constraint_id: str | None = None,
    ) -> None:
        if not prolongation.source.compatible(
            reduced_space
        ) or not prolongation.target.compatible(full_space):
            raise ValueError("Constraint prolongation must map reduced to full space.")
        if prolongation.batch_shape:
            raise ValueError("Constraint prolongation must be unbatched.")
        full_dual = DualSpace(full_space)
        reduced_dual = DualSpace(reduced_space)
        pullback = FunctionLinearOperator(
            lambda value: prolongation.transpose_mv(value),
            source=full_dual,
            target=reduced_dual,
            transpose_action=lambda value: prolongation.mv(value),
            operator_id=canonical_fingerprint(
                {
                    "kind": "constraint-dual-pullback",
                    "prolongation": prolongation.operator_id,
                }
            ),
        )
        if constraint_id is not None and not isinstance(constraint_id, str):
            raise TypeError("constraint_id must be a string or None.")
        resolved_id = (
            canonical_fingerprint(
                {
                    "kind": "constraint-map",
                    "full_space": full_space.space_id,
                    "reduced_space": reduced_space.space_id,
                    "prolongation": prolongation.operator_id,
                }
            )
            if constraint_id is None
            else constraint_id
        )
        if not resolved_id:
            raise ValueError("constraint_id must be non-empty.")
        self.full_space = full_space
        self.reduced_space = reduced_space
        self.prolongation = prolongation
        self.dual_pullback = pullback
        self.constraint_id = resolved_id

    def expand(self, reduced: object, lift: object, /) -> PyTree[Array]:
        reduced_ = self.reduced_space.validate(reduced)
        lift_ = self.full_space.validate(lift)
        return self.full_space.validate(
            jax.tree.map(
                lambda correction, offset: correction + offset,
                self.prolongation.mv(reduced_),
                lift_,
            )
        )

    def homogeneous_correction(self, reduced: object, /) -> PyTree[Array]:
        return self.full_space.validate(
            self.prolongation.mv(self.reduced_space.validate(reduced))
        )

    def pullback_dual(self, residual: PyTree[Any], /) -> PyTree[Array]:
        return self.dual_pullback.mv(residual)

    def reduce_vector(self, residual: PyTree[Any], /) -> PyTree[Array]:
        return self.prolongation.adjoint_mv(self.full_space.validate(residual))

    def coordinate_selection(self) -> np.ndarray | None:
        """Full coordinates kept by a pure coordinate-selection prolongation.

        Returns ``selected`` with ``selected[r]`` the flattened full coordinate of
        reduced coordinate ``r`` when ``P`` stores exactly one unit coefficient
        per reduced coordinate on distinct full coordinates (strong Dirichlet
        elimination), and ``None`` for every other prolongation, including
        traced structure.
        """
        from ..sparse import RowRelation, SparseCoordinateOperator

        prolongation = self.prolongation
        if (
            not isinstance(prolongation, SparseCoordinateOperator)
            or prolongation.block_shape is not None
        ):
            return None
        relation = prolongation.relation
        if isinstance(relation, RowRelation):
            relation = relation.as_edge_relation()
        leaves = (
            relation.source_indices,
            relation.target_indices,
            relation.valid,
            prolongation.coefficients,
        )
        if any(isinstance(leaf, jax_core.Tracer) for leaf in leaves):
            return None
        valid = np.asarray(relation.valid, dtype=np.bool_)
        sources = np.asarray(relation.source_indices)[valid]
        targets = np.asarray(relation.target_indices)[valid]
        coefficients = np.asarray(prolongation.coefficients)[valid]
        size = self.reduced_space.size
        if sources.size != size or np.any(coefficients != 1):
            return None
        order = np.argsort(sources, kind="stable")
        if not np.array_equal(sources[order], np.arange(size)):
            return None
        selected = targets[order].astype(np.int64)
        if np.unique(selected).size != size:
            return None
        return selected

    def _validate_sparse_reduction_operator(
        self,
        operator: AbstractLinearOperator,
        /,
    ) -> AbstractVectorSpace:
        if not isinstance(operator, AbstractLinearOperator):
            raise TypeError("operator must be an AbstractLinearOperator.")
        if not operator.source.compatible(self.full_space):
            raise ValueError("The operator must act on the constraint's full space.")
        if operator.target.compatible(self.full_space):
            return self.reduced_space
        if operator.target.compatible(DualSpace(self.full_space)):
            return DualSpace(self.reduced_space)
        raise ValueError("The operator must map the full space to itself or to its dual.")

    def _has_euclidean_congruence(self) -> bool:
        return _has_euclidean_pairing(self.full_space) and _has_euclidean_pairing(
            self.reduced_space
        )

    def _galerkin_left_prolongation(
        self,
        prolongation_coord: SparseCoordinateOperator,
        target: AbstractVectorSpace,
        operator_target: AbstractVectorSpace,
        /,
    ) -> SparseCoordinateOperator:
        from ..sparse import SparseCoordinateOperator

        if target.compatible(self.reduced_space):
            return prolongation_coord
        return SparseCoordinateOperator(
            prolongation_coord.relation,
            prolongation_coord.coefficients,
            source=target,
            target=operator_target,
            operator_id=canonical_fingerprint(
                {
                    "kind": "constraint-galerkin-left-prolongation",
                    "prolongation": prolongation_coord.operator_id,
                    "source": target.space_id,
                    "target": operator_target.space_id,
                }
            ),
            storage_plan=prolongation_coord._storage_plan,
        )

    def _coordinate_selection_pattern(
        self,
        operator_plan: SparseAssemblyPlan,
        selected: np.ndarray,
        /,
    ) -> tuple[np.ndarray, np.ndarray, Array]:
        with jax.ensure_compile_time_eval():
            reduced_index = np.full((self.full_space.size,), -1, dtype=np.int64)
            reduced_index[selected] = np.arange(selected.size, dtype=np.int64)
            rows = reduced_index[np.asarray(operator_plan.row_indices, dtype=np.int64)]
            columns = reduced_index[
                np.asarray(operator_plan.column_indices, dtype=np.int64)
            ]
            kept = np.flatnonzero((rows >= 0) & (columns >= 0))
            kept_rows = rows[kept]
            kept_columns = columns[kept]
            order = np.lexsort((kept_columns, kept_rows))
            kept_ordered = kept[order]
            kept_rows = kept_rows[order]
            kept_columns = kept_columns[order]
            kept_indices = jnp.asarray(kept_ordered, dtype=jnp.int32)
        return kept_rows, kept_columns, kept_indices

    def _plan_coordinate_selection_plans(
        self,
        operator: AbstractLinearOperator,
        selected: np.ndarray,
        target: AbstractVectorSpace,
        /,
        *,
        policy: SparseAssemblyPolicy | None = None,
    ) -> tuple[SparseAssemblyPlan, SparseAssemblyPlan, Array]:
        from ..sparse import EdgeRelation, SparseCoordinateOperator
        from ..sparse._linear import _SparseStoragePlan

        operator_plan = plan_sparse_assembly(operator, policy)
        if operator_plan.uses_materialization:
            raise LinearCapabilityError(
                "Sparse elimination requires a structurally sparse lowering; "
                "the operator would be densely materialized."
            )
        kept_rows, kept_columns, kept_indices = self._coordinate_selection_pattern(
            operator_plan, selected
        )
        size = self.reduced_space.size
        dtype = _coordinate_dtype(self.reduced_space)
        with jax.ensure_compile_time_eval():
            relation = EdgeRelation(
                kept_columns.astype(np.int32),
                kept_rows.astype(np.int32),
                source_size=size,
                target_size=size,
            )
            storage_plan = _SparseStoragePlan(relation)
            reduced_template = SparseCoordinateOperator(
                relation,
                jnp.zeros((kept_rows.size,), dtype=dtype),
                source=self.reduced_space,
                target=target,
                properties=_selection_reduced_properties(
                    operator.properties,
                    euclidean_congruence=self._has_euclidean_congruence(),
                ),
                storage_plan=storage_plan,
            )
        reduced_plan = plan_sparse_assembly(reduced_template, policy)
        return operator_plan, reduced_plan, kept_indices

    def _plan_galerkin_sparse_plans(
        self,
        operator: AbstractLinearOperator,
        target: AbstractVectorSpace,
        /,
        *,
        policy: SparseAssemblyPolicy | None = None,
    ) -> tuple[SparseAssemblyPlan, SparseAssemblyPlan, SparseAssemblyPlan]:
        from ..sparse import SparseCoordinateOperator

        operator_plan = plan_sparse_assembly(operator, policy)
        if operator_plan.uses_materialization:
            raise LinearCapabilityError(
                "Sparse reduction requires a structurally sparse lowering; "
                "the operator would be densely materialized."
            )
        prolongation_plan = plan_sparse_assembly(self.prolongation, policy)
        if prolongation_plan.uses_materialization:
            raise LinearCapabilityError(
                "Sparse reduction requires a structurally sparse prolongation; "
                "the prolongation would be densely materialized."
            )
        dtype = _coordinate_dtype(self.full_space)
        with jax.ensure_compile_time_eval():
            a_coord = SparseCoordinateOperator(
                operator_plan._relation,
                jnp.zeros((operator_plan.nnz,), dtype=dtype),
                source=self.full_space,
                target=operator.target,
                storage_plan=operator_plan._storage_plan,
            )
            p_coord = SparseCoordinateOperator(
                prolongation_plan._relation,
                jnp.zeros((prolongation_plan.nnz,), dtype=dtype),
                source=self.reduced_space,
                target=self.full_space,
                storage_plan=prolongation_plan._storage_plan,
            )
            p_left = self._galerkin_left_prolongation(p_coord, target, operator.target)
        galerkin_expr = TransposeLinearOperator(p_left) @ a_coord @ p_coord
        galerkin_plan = plan_sparse_assembly(galerkin_expr, policy)
        if galerkin_plan.uses_materialization:
            raise LinearCapabilityError(
                "Sparse Galerkin reduction requires a non-materializing sparse product."
            )
        return operator_plan, prolongation_plan, galerkin_plan

    def _prepare_coordinate_selection_reduction(
        self,
        operator: AbstractLinearOperator,
        selected: np.ndarray,
        target: AbstractVectorSpace,
        /,
        *,
        policy: SparseAssemblyPolicy | None = None,
        plan: SparseAssemblyPlan | None = None,
    ) -> PreparedConstraintReduction:
        from ..sparse import SparseCoordinateOperator

        if plan is not None:
            if plan.uses_materialization:
                raise LinearCapabilityError(
                    "Sparse elimination plan may not use dense materialization."
                )
            if not plan.source.compatible(
                self.reduced_space
            ) or not plan.target.compatible(target):
                raise ValueError(
                    "Sparse reduction plan must match the reduced operator spaces."
                )
            operator_plan = plan_sparse_assembly(operator, policy)
            if operator_plan.uses_materialization:
                raise LinearCapabilityError(
                    "Sparse elimination requires a structurally sparse lowering; "
                    "the operator would be densely materialized."
                )
            kept_rows, kept_columns, kept_indices = self._coordinate_selection_pattern(
                operator_plan, selected
            )
            if (
                plan.nnz != kept_rows.size
                or not np.array_equal(
                    np.asarray(plan.row_indices, dtype=np.int64), kept_rows
                )
                or not np.array_equal(
                    np.asarray(plan.column_indices, dtype=np.int64), kept_columns
                )
            ):
                raise ValueError(
                    "Sparse reduction plan does not match the coordinate-selected sparsity pattern."
                )
            reduced_plan = plan
        else:
            operator_plan, reduced_plan, kept_indices = (
                self._plan_coordinate_selection_plans(
                    operator, selected, target, policy=policy
                )
            )
        op_assembly = prepare_sparse_assembly(operator_plan, operator)
        assembled = op_assembly.operator
        if not isinstance(assembled, SparseCoordinateOperator):
            raise TypeError("Sparse assembly did not produce coordinate storage.")
        euclidean_congruence = self._has_euclidean_congruence()
        reduced = SparseCoordinateOperator(
            reduced_plan._relation,
            assembled.coefficients[kept_indices],
            source=self.reduced_space,
            target=target,
            properties=_selection_reduced_properties(
                operator.properties,
                euclidean_congruence=euclidean_congruence,
            ),
            operator_id=canonical_fingerprint(
                {
                    "kind": "constraint-eliminated-sparse-operator",
                    "constraint": self.constraint_id,
                    "operator": operator.operator_id,
                    "plan": reduced_plan.plan_id,
                }
            ),
            storage_plan=reduced_plan._storage_plan,
        )
        return PreparedConstraintReduction(
            constraint_id=self.constraint_id,
            operator=reduced,
            plan=reduced_plan,
            numeric_version=0,
            state=_PreparedReductionState(
                operator_assembly=op_assembly,
                galerkin_assembly=None,
                prolongation_coord=None,
                operator_coord_template=None,
                kept_indices=kept_indices,
                reduced_relation=reduced_plan._relation,
                reduced_storage_plan=reduced_plan._storage_plan,
                target=target,
                full_column_rank=True,
                is_coordinate_selection=True,
                is_real_prolongation=True,
                euclidean_congruence=euclidean_congruence,
            ),
        )

    def _prepare_galerkin_reduction(
        self,
        operator: AbstractLinearOperator,
        target: AbstractVectorSpace,
        /,
        *,
        policy: SparseAssemblyPolicy | None = None,
        plan: SparseAssemblyPlan | None = None,
    ) -> PreparedConstraintReduction:
        from ..sparse import SparseCoordinateOperator

        if plan is not None:
            if plan.uses_materialization:
                raise LinearCapabilityError(
                    "Sparse Galerkin reduction plan may not use dense materialization."
                )
            if not plan.source.compatible(
                self.reduced_space
            ) or not plan.target.compatible(target):
                raise ValueError(
                    "Sparse reduction plan must match the reduced operator spaces."
                )
        operator_plan = plan_sparse_assembly(operator, policy)
        if operator_plan.uses_materialization:
            raise LinearCapabilityError(
                "Sparse reduction requires a structurally sparse lowering; "
                "the operator would be densely materialized."
            )
        prolongation_plan = plan_sparse_assembly(self.prolongation, policy)
        if prolongation_plan.uses_materialization:
            raise LinearCapabilityError(
                "Sparse reduction requires a structurally sparse prolongation; "
                "the prolongation would be densely materialized."
            )
        op_assembly = prepare_sparse_assembly(operator_plan, operator)
        p_assembly = prepare_sparse_assembly(prolongation_plan, self.prolongation)
        if not isinstance(op_assembly.operator, SparseCoordinateOperator):
            raise TypeError("Sparse assembly did not produce coordinate storage.")
        if not isinstance(p_assembly.operator, SparseCoordinateOperator):
            raise TypeError("Sparse prolongation did not produce coordinate storage.")
        a_coord = SparseCoordinateOperator(
            operator_plan._relation,
            op_assembly.operator.coefficients,
            source=self.full_space,
            target=operator.target,
            storage_plan=operator_plan._storage_plan,
        )
        p_coord = SparseCoordinateOperator(
            prolongation_plan._relation,
            p_assembly.operator.coefficients,
            source=self.reduced_space,
            target=self.full_space,
            storage_plan=prolongation_plan._storage_plan,
        )
        p_left = self._galerkin_left_prolongation(p_coord, target, operator.target)
        galerkin_expr = TransposeLinearOperator(p_left) @ a_coord @ p_coord
        galerkin_plan = (
            plan_sparse_assembly(galerkin_expr, policy) if plan is None else plan
        )
        if galerkin_plan.uses_materialization:
            raise LinearCapabilityError(
                "Sparse Galerkin reduction requires a non-materializing sparse product."
            )
        galerkin_assembly = prepare_sparse_assembly(galerkin_plan, galerkin_expr)
        if not isinstance(galerkin_assembly.operator, SparseCoordinateOperator):
            raise TypeError(
                "Sparse Galerkin assembly did not produce coordinate storage."
            )
        full_column_rank = (
            self.prolongation.properties.certifies("rank")
            and self.prolongation.properties.rank == self.reduced_space.size
        ) or _prolongation_has_identity_pivots(
            prolongation_plan,
            p_coord.coefficients,
            self.reduced_space.size,
            self.full_space.size,
        )
        real_congruence = _prolongation_is_real(self.full_space, p_coord.coefficients)
        euclidean_congruence = self._has_euclidean_congruence()
        reduced = SparseCoordinateOperator(
            galerkin_plan._relation,
            galerkin_assembly.operator.coefficients,
            source=self.reduced_space,
            target=target,
            properties=_galerkin_reduced_properties(
                operator.properties,
                full_column_rank=full_column_rank,
                real_congruence=real_congruence,
                euclidean_congruence=euclidean_congruence,
            ),
            operator_id=canonical_fingerprint(
                {
                    "kind": "constraint-galerkin-sparse-operator",
                    "constraint": self.constraint_id,
                    "operator": operator.operator_id,
                    "plan": galerkin_plan.plan_id,
                }
            ),
            storage_plan=galerkin_plan._storage_plan,
        )
        return PreparedConstraintReduction(
            constraint_id=self.constraint_id,
            operator=reduced,
            plan=galerkin_plan,
            numeric_version=0,
            state=_PreparedReductionState(
                operator_assembly=op_assembly,
                galerkin_assembly=galerkin_assembly,
                prolongation_coord=p_coord,
                operator_coord_template=a_coord,
                kept_indices=None,
                reduced_relation=galerkin_plan._relation,
                reduced_storage_plan=galerkin_plan._storage_plan,
                target=target,
                full_column_rank=full_column_rank,
                is_coordinate_selection=False,
                is_real_prolongation=real_congruence,
                euclidean_congruence=euclidean_congruence,
            ),
        )

    def _eliminate_coordinate_selection_sparse(
        self,
        operator: AbstractLinearOperator,
        selected: np.ndarray,
        target: AbstractVectorSpace,
        /,
        *,
        policy: SparseAssemblyPolicy | None = None,
    ) -> SparseCoordinateOperator:
        return self._prepare_coordinate_selection_reduction(
            operator,
            selected,
            target,
            policy=policy,
        ).operator

    def _galerkin_reduce_sparse(
        self,
        operator: AbstractLinearOperator,
        target: AbstractVectorSpace,
        /,
        *,
        policy: SparseAssemblyPolicy | None = None,
    ) -> SparseCoordinateOperator:
        return self._prepare_galerkin_reduction(
            operator,
            target,
            policy=policy,
        ).operator

    def _refresh_coordinate_selection_reduction(
        self,
        prepared: PreparedConstraintReduction,
        operator: AbstractLinearOperator,
        op_assembly: PreparedSparseAssembly,
        next_version: Array,
        /,
    ) -> PreparedConstraintReduction:
        from ..sparse import SparseCoordinateOperator

        state = prepared._state
        if state.kept_indices is None:
            raise ValueError(
                "Prepared coordinate-selection reduction lost its kept indices."
            )
        if not isinstance(op_assembly.operator, SparseCoordinateOperator):
            raise TypeError("Sparse assembly did not produce coordinate storage.")
        values = op_assembly.operator.coefficients[state.kept_indices]
        reduced = SparseCoordinateOperator(
            state.reduced_relation,
            values,
            source=self.reduced_space,
            target=state.target,
            properties=_selection_reduced_properties(
                operator.properties,
                euclidean_congruence=state.euclidean_congruence,
            ),
            operator_id=canonical_fingerprint(
                {
                    "kind": "constraint-eliminated-sparse-operator",
                    "constraint": self.constraint_id,
                    "operator": operator.operator_id,
                    "plan": prepared.plan.plan_id,
                }
            ),
            storage_plan=state.reduced_storage_plan,
        )
        return PreparedConstraintReduction(
            constraint_id=self.constraint_id,
            operator=reduced,
            plan=prepared.plan,
            numeric_version=next_version,
            state=_PreparedReductionState(
                operator_assembly=op_assembly,
                galerkin_assembly=None,
                prolongation_coord=None,
                operator_coord_template=None,
                kept_indices=state.kept_indices,
                reduced_relation=state.reduced_relation,
                reduced_storage_plan=state.reduced_storage_plan,
                target=state.target,
                full_column_rank=True,
                is_coordinate_selection=True,
                is_real_prolongation=True,
                euclidean_congruence=state.euclidean_congruence,
            ),
        )

    def _refresh_galerkin_reduction(
        self,
        prepared: PreparedConstraintReduction,
        operator: AbstractLinearOperator,
        op_assembly: PreparedSparseAssembly,
        next_version: Array,
        /,
    ) -> PreparedConstraintReduction:
        from ..sparse import SparseCoordinateOperator

        state = prepared._state
        if (
            state.galerkin_assembly is None
            or state.prolongation_coord is None
            or state.operator_coord_template is None
        ):
            raise ValueError(
                "Prepared Galerkin reduction lost its symbolic assembly state."
            )
        if not isinstance(op_assembly.operator, SparseCoordinateOperator):
            raise TypeError("Sparse assembly did not produce coordinate storage.")
        a_coord = eqx.tree_at(
            lambda current: current.coefficients,
            state.operator_coord_template,
            op_assembly.operator.coefficients,
        )
        p_coord = state.prolongation_coord
        p_left = self._galerkin_left_prolongation(p_coord, state.target, operator.target)
        galerkin_expr = TransposeLinearOperator(p_left) @ a_coord @ p_coord
        galerkin_assembly = refresh_sparse_assembly(
            state.galerkin_assembly,
            galerkin_expr,
        )
        if not isinstance(galerkin_assembly.operator, SparseCoordinateOperator):
            raise TypeError(
                "Sparse Galerkin assembly did not produce coordinate storage."
            )
        reduced = SparseCoordinateOperator(
            state.reduced_relation,
            galerkin_assembly.operator.coefficients,
            source=self.reduced_space,
            target=state.target,
            properties=_galerkin_reduced_properties(
                operator.properties,
                full_column_rank=state.full_column_rank,
                real_congruence=state.is_real_prolongation,
                euclidean_congruence=state.euclidean_congruence,
            ),
            operator_id=canonical_fingerprint(
                {
                    "kind": "constraint-galerkin-sparse-operator",
                    "constraint": self.constraint_id,
                    "operator": operator.operator_id,
                    "plan": prepared.plan.plan_id,
                }
            ),
            storage_plan=state.reduced_storage_plan,
        )
        return PreparedConstraintReduction(
            constraint_id=self.constraint_id,
            operator=reduced,
            plan=prepared.plan,
            numeric_version=next_version,
            state=_PreparedReductionState(
                operator_assembly=op_assembly,
                galerkin_assembly=galerkin_assembly,
                prolongation_coord=p_coord,
                operator_coord_template=state.operator_coord_template,
                kept_indices=None,
                reduced_relation=state.reduced_relation,
                reduced_storage_plan=state.reduced_storage_plan,
                target=state.target,
                full_column_rank=state.full_column_rank,
                is_coordinate_selection=False,
                is_real_prolongation=state.is_real_prolongation,
                euclidean_congruence=state.euclidean_congruence,
            ),
        )

    def plan_sparse_reduction(
        self,
        operator: AbstractLinearOperator,
        /,
        *,
        policy: SparseAssemblyPolicy | None = None,
    ) -> SparseAssemblyPlan:
        """Plan symbolic sparse reduction ``P^T A P`` without materializing."""
        target = self._validate_sparse_reduction_operator(operator)
        selected = self.coordinate_selection()
        if selected is not None:
            _, reduced_plan, _ = self._plan_coordinate_selection_plans(
                operator, selected, target, policy=policy
            )
            return reduced_plan
        _, _, galerkin_plan = self._plan_galerkin_sparse_plans(
            operator, target, policy=policy
        )
        return galerkin_plan

    def prepare_sparse_reduction(
        self,
        operator: AbstractLinearOperator,
        /,
        *,
        policy: SparseAssemblyPolicy | None = None,
        plan: SparseAssemblyPlan | None = None,
    ) -> PreparedConstraintReduction:
        """Prepare a cached symbolic sparse reduction ``P^T A P`` for reuse."""
        target = self._validate_sparse_reduction_operator(operator)
        if plan is not None and not isinstance(plan, SparseAssemblyPlan):
            raise TypeError("plan must be a SparseAssemblyPlan or None.")
        selected = self.coordinate_selection()
        if selected is not None:
            return self._prepare_coordinate_selection_reduction(
                operator,
                selected,
                target,
                policy=policy,
                plan=plan,
            )
        return self._prepare_galerkin_reduction(
            operator,
            target,
            policy=policy,
            plan=plan,
        )

    def refresh_sparse_reduction(
        self,
        prepared: PreparedConstraintReduction,
        operator: AbstractLinearOperator,
        /,
    ) -> PreparedConstraintReduction:
        """Refresh numerical ``P^T A P`` values over the cached symbolic plan."""
        if not isinstance(prepared, PreparedConstraintReduction):
            raise TypeError("prepared must be a PreparedConstraintReduction.")
        if prepared.constraint_id != self.constraint_id:
            raise ValueError(
                "Prepared sparse reduction belongs to a different ConstraintMap."
            )
        target = self._validate_sparse_reduction_operator(operator)
        state = prepared._state
        if not target.compatible(state.target):
            raise ValueError("Sparse reduction refresh changed operator target space.")
        op_assembly = refresh_sparse_assembly(state.operator_assembly, operator)
        next_version = prepared.numeric_version + jnp.asarray(1, dtype=jnp.int32)
        if state.is_coordinate_selection:
            return self._refresh_coordinate_selection_reduction(
                prepared, operator, op_assembly, next_version
            )
        return self._refresh_galerkin_reduction(
            prepared, operator, op_assembly, next_version
        )

    def reduce_sparse_operator(
        self,
        operator: AbstractLinearOperator,
        /,
        *,
        policy: SparseAssemblyPolicy | None = None,
    ) -> SparseCoordinateOperator:
        """Reduce a structurally sparse operator to ``P^T A P`` on the reduced space.

        Coordinate-selection constraints (strong Dirichlet elimination) take an
        O(nnz) renumbering fast path that preserves diagonality, symmetry, and
        definiteness. General structurally sparse prolongations (hanging nodes,
        periodic couplings, linear MPCs) assemble ``P^T A P`` via exact symbolic
        sparse Galerkin products without densification, preserving symmetry and
        positive semidefiniteness and certifying positive definiteness when
        ``P`` has certified full column rank or independent unit-row pivots.
        """
        target = self._validate_sparse_reduction_operator(operator)
        selected = self.coordinate_selection()
        if selected is not None:
            return self._eliminate_coordinate_selection_sparse(
                operator,
                selected,
                target,
                policy=policy,
            )
        return self._galerkin_reduce_sparse(
            operator,
            target,
            policy=policy,
        )


def compose_constraint_maps(
    outer: ConstraintMap,
    inner: ConstraintMap,
    /,
    *,
    constraint_id: str | None = None,
) -> ConstraintMap:
    """Compose nested affine charts' homogeneous maps.

    If ``outer`` expands ``y`` into ``x`` and ``inner`` expands ``z`` into
    ``y``, the returned map expands ``z`` into ``x``. Their dynamic lifts
    compose as ``outer.expand(inner_lift, outer_lift)``.
    """
    if not isinstance(outer, ConstraintMap) or not isinstance(inner, ConstraintMap):
        raise TypeError("outer and inner must be ConstraintMap values.")
    if not inner.full_space.compatible(outer.reduced_space):
        raise ValueError(
            "The inner full space must match the outer reduced space exactly."
        )
    if constraint_id is not None and not isinstance(constraint_id, str):
        raise TypeError("constraint_id must be a string or None.")
    identifier = (
        canonical_fingerprint(
            {
                "kind": "composed-constraint-map",
                "outer": outer.constraint_id,
                "inner": inner.constraint_id,
            }
        )
        if constraint_id is None
        else constraint_id
    )
    return ConstraintMap(
        outer.full_space,
        inner.reduced_space,
        outer.prolongation @ inner.prolongation,
        constraint_id=identifier,
    )


__all__ = ["ConstraintMap", "PreparedConstraintReduction", "compose_constraint_maps"]
