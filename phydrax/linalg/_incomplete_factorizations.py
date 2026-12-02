#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import abc
from math import isfinite
from typing import Any, final

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from phydrax.typing import PyTree

from .._fingerprint import canonical_fingerprint
from .._trainable import NonTrainableState
from ..typing import checked, parse
from ._costs import PreconditionerCostEstimate
from ._lowering import lower_operator, lower_space
from ._materialization import MaterializationPolicy
from ._operators import AbstractLinearOperator
from ._preconditioner_properties import PreconditionerProperties
from ._preconditioners import AbstractPreconditioner
from ._preconditioning import (
    AbstractPreconditionerBuilder,
    PlannedPreconditionerSetup,
    PreconditionerRefreshPolicy,
)
from ._properties import LinearCapabilityError
from ._spaces import _coordinate_dtype, AbstractVectorSpace
from ._sparse_contract import AbstractSparseLinearOperator
from ._sparse_factorizations import (
    _refresh_workspace_bytes,
    prepare_sparse_factorization,
    PreparedSparseFactorization,
    refresh_sparse_factorization,
    SparseFactorizationPlan,
    SparseFactorizationPolicy,
    SparseFactorizationStatus,
)
from ._sparse_ordering import SparseOrdering


@final
class SparseFactorizationPreconditioner(AbstractPreconditioner, NonTrainableState):
    """Sparse exact or incomplete factor solve through the preconditioner API."""

    factorization: PreparedSparseFactorization

    @checked
    def __init__(
        self,
        operator: AbstractSparseLinearOperator,
        factorization: PreparedSparseFactorization,
        /,
        *,
        properties: PreconditionerProperties,
        preconditioner_id: str,
        space: AbstractVectorSpace | None = None,
    ) -> None:
        if not operator.source.compatible(operator.target):
            raise ValueError(
                "Sparse factor preconditioning requires one compatible space."
            )
        identifier = str(preconditioner_id)
        if not identifier:
            raise ValueError("preconditioner_id must be non-empty.")
        if factorization.plan.shape != (operator.target.size, operator.source.size):
            raise ValueError(
                "Sparse factorization plan shape must match operator dimensions."
            )
        space_ = operator.source if space is None else space
        if space_.size != operator.source.size:
            raise ValueError(
                f"space size ({space_.size}) must match operator source size ({operator.source.size})."
            )
        space_dtype = _coordinate_dtype(space_).name
        if space_dtype != factorization.plan.value_dtype:
            raise ValueError(
                f"space coordinate dtype ({space_dtype!r}) must match factorization "
                f"value dtype ({factorization.plan.value_dtype!r})."
            )
        cholesky = factorization.plan.kind == "cholesky"
        expected_positive = cholesky and operator.properties.certifies(
            "positive_definite"
        )
        if cholesky and not operator.properties.certifies("self_adjoint"):
            raise ValueError(
                "Sparse Cholesky preconditioning requires certified self-adjointness."
            )
        if (
            not properties.linear
            or not properties.stationary
            or properties.self_adjoint != cholesky
            or properties.positive_definite != expected_positive
        ):
            raise ValueError(
                "Sparse factor preconditioner claims must match the factor kind and setup-operator evidence."
            )
        self.space = space_
        self.properties = properties
        self.preconditioner_id = identifier
        self.factorization = factorization

    @property
    def preparation_failed(self) -> Array:
        success = jnp.asarray(
            int(SparseFactorizationStatus.SUCCESS),
            dtype=self.factorization.status.dtype,
        )
        return jnp.any(self.factorization.status != success)

    def apply(
        self,
        residual: PyTree[Any],
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> PyTree[Array]:
        del iteration
        return self._apply(residual, adjoint=False)

    def apply_adjoint(
        self,
        residual: PyTree[Any],
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> PyTree[Array]:
        """Apply the conjugate-transposed sparse factor inverse."""
        del iteration
        return self._apply(residual, adjoint=True)

    def _apply(self, residual: PyTree[Any], /, *, adjoint: bool) -> PyTree[Array]:
        coordinates = self.space.flatten(self.space.validate(residual))
        solved = self.factorization.solve(coordinates, adjoint=adjoint)
        success = jnp.asarray(
            int(SparseFactorizationStatus.SUCCESS),
            dtype=solved.status.dtype,
        )
        failed = self.preparation_failed | jnp.any(solved.status != success)
        value = jnp.where(
            failed,
            jnp.full((), jnp.nan, dtype=solved.value.dtype),
            solved.value,
        )
        return self.space.unflatten(value)


def _factor_preconditioner_properties(
    setup_operator: AbstractLinearOperator,
    /,
    *,
    cholesky: bool,
) -> PreconditionerProperties:
    if cholesky and not setup_operator.properties.certifies("self_adjoint"):
        raise ValueError(
            "Sparse Cholesky preconditioning requires certified self-adjointness."
        )
    positive = cholesky and setup_operator.properties.certifies("positive_definite")
    claims = {
        "linear": True,
        "stationary": True,
        "self_adjoint": cholesky,
        "positive_definite": positive,
    }
    return PreconditionerProperties(
        **claims,
        evidence={name: "construction" for name, claimed in claims.items() if claimed},
    )


class _AbstractSparseFactorizationBuilder(AbstractPreconditionerBuilder):
    @abc.abstractmethod
    def policy(self) -> SparseFactorizationPolicy:
        raise NotImplementedError

    @property
    def builder_id(self) -> str:
        policy = self.policy()
        return canonical_fingerprint(
            {
                "kind": "sparse-factorization-preconditioner-builder",
                "policy": {
                    "kind": policy.kind,
                    "ordering": policy.ordering,
                    "fill_level": policy.fill_level,
                    "drop_tolerance": policy.drop_tolerance,
                    "maximum_fill_per_row": policy.maximum_fill_per_row,
                    "pivot_tolerance": policy.pivot_tolerance,
                    "diagonal_shift": policy.diagonal_shift,
                    "allow_pivot_replacement": policy.allow_pivot_replacement,
                    "replacement_value": policy.replacement_value,
                    "max_factor_nnz": policy.max_factor_nnz,
                    "max_factor_bytes": policy.max_factor_bytes,
                    "max_symbolic_work": policy.max_symbolic_work,
                },
            }
        )

    @property
    def default_refresh(self) -> PreconditionerRefreshPolicy:
        return "numeric"

    @checked
    def properties_for(
        self,
        setup_operator: AbstractLinearOperator,
        /,
    ) -> PreconditionerProperties:
        if setup_operator.batch_shape or not setup_operator.source.compatible(
            setup_operator.target
        ):
            raise ValueError("Sparse factorization requires an unbatched endomorphism.")
        policy = self.policy()
        cholesky = policy.kind == "cholesky" or (
            policy.kind == "auto"
            and setup_operator.properties.certifies("positive_definite")
        )
        return _factor_preconditioner_properties(
            setup_operator,
            cholesky=cholesky,
        )

    def cost_for(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy | None = None,
    ) -> PreconditionerCostEstimate:
        return self.plan_setup(setup_operator, materialization=materialization).cost

    def plan_setup(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy | None = None,
    ) -> PlannedPreconditionerSetup:
        # The setup operator already stores its sparse values, so nothing is
        # densely materialized; the plan charges the retained factor to
        # SolveResourcePolicy.preconditioner_bytes.
        del materialization
        self.properties_for(setup_operator)
        if not isinstance(setup_operator, AbstractSparseLinearOperator):
            return PlannedPreconditionerSetup(
                PreconditionerCostEstimate(
                    component=self.builder_id,
                    accepted=False,
                    reason="sparse factorization requires canonical sparse operator storage",
                )
            )
        try:
            plan = prepare_sparse_factorization(setup_operator, self.policy())
        except LinearCapabilityError as error:
            return PlannedPreconditionerSetup(
                PreconditionerCostEstimate(
                    component=self.builder_id,
                    accepted=False,
                    reason=str(error),
                )
            )
        itemsize = setup_operator.sparse_storage().values.dtype.itemsize
        factor_entries = plan.factor_size
        cost = PreconditionerCostEstimate(
            component=self.builder_id,
            storage_bytes=plan.factor_bytes,
            preparation_workspace_bytes=factor_entries * itemsize
            + _refresh_workspace_bytes(plan, itemsize),
            apply_workspace_bytes_per_rhs=4 * plan.shape[0] * itemsize,
            accepted=True,
            reason=(
                "fixed-pattern sparse factorization; "
                f"factor_nnz={plan.factor_nnz}, factor_bytes={plan.factor_bytes}, "
                f"symbolic_work={plan.symbolic_work}"
            ),
        )
        return PlannedPreconditionerSetup(
            cost, construction=plan, content_id=setup_operator.operator_id
        )

    def prepare_planned(
        self,
        planned: PlannedPreconditionerSetup,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy,
    ) -> SparseFactorizationPreconditioner:
        properties = self.properties_for(setup_operator)
        if not isinstance(setup_operator, AbstractSparseLinearOperator):
            raise TypeError("Sparse factorization requires a sparse operator.")
        plan = planned.construction_for(setup_operator.operator_id)
        if plan is None:
            return self.prepare(setup_operator, materialization=materialization)
        if not isinstance(plan, SparseFactorizationPlan):
            raise ValueError(
                "Sparse factor preparation requires its planned construction."
            )
        factorization = refresh_sparse_factorization(plan, setup_operator)
        return SparseFactorizationPreconditioner(
            setup_operator,
            factorization,
            properties=properties,
            preconditioner_id=f"{self.builder_id}/{plan.plan_id}",
        )

    def prepare(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy,
    ) -> SparseFactorizationPreconditioner:
        del materialization
        properties = self.properties_for(setup_operator)
        if not isinstance(setup_operator, AbstractSparseLinearOperator):
            raise TypeError("Sparse factorization requires a sparse operator.")
        plan = prepare_sparse_factorization(setup_operator, self.policy())
        factorization = refresh_sparse_factorization(plan, setup_operator)
        return SparseFactorizationPreconditioner(
            setup_operator,
            factorization,
            properties=properties,
            preconditioner_id=f"{self.builder_id}/{plan.plan_id}",
        )

    def refresh(
        self,
        preconditioner: AbstractPreconditioner,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy,
    ) -> SparseFactorizationPreconditioner:
        del materialization
        if not isinstance(preconditioner, SparseFactorizationPreconditioner):
            raise TypeError(
                "Sparse factor refresh requires SparseFactorizationPreconditioner."
            )
        properties = self.properties_for(setup_operator)
        if not isinstance(setup_operator, AbstractSparseLinearOperator):
            raise TypeError("Sparse factorization requires a sparse operator.")
        factorization = refresh_sparse_factorization(
            preconditioner.factorization.plan,
            setup_operator,
        )
        return SparseFactorizationPreconditioner(
            setup_operator,
            factorization,
            properties=properties,
            preconditioner_id=preconditioner.preconditioner_id,
        )

    def plan_lowered_setup(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        compute_dtype: str,
        materialization: MaterializationPolicy | None = None,
    ) -> PlannedPreconditionerSetup:
        del materialization
        self.properties_for(setup_operator)
        if not isinstance(setup_operator, AbstractSparseLinearOperator):
            return PlannedPreconditionerSetup(
                PreconditionerCostEstimate(
                    component=self.builder_id,
                    accepted=False,
                    reason="sparse factorization requires canonical sparse operator storage",
                )
            )
        low_dtype = jnp.dtype(compute_dtype)
        lower_space(setup_operator.source, low_dtype)
        plan = prepare_sparse_factorization(
            setup_operator,
            self.policy(),
            value_dtype=low_dtype,
        )
        low_itemsize = low_dtype.itemsize
        accum_itemsize = jnp.dtype(plan.accumulation_dtype).itemsize
        high_itemsize = _coordinate_dtype(setup_operator.source).itemsize
        factor_entries = plan.factor_size
        cost = PreconditionerCostEstimate(
            component=self.builder_id,
            storage_bytes=plan.factor_bytes,
            preparation_workspace_bytes=factor_entries * low_itemsize
            + _refresh_workspace_bytes(plan, accum_itemsize),
            apply_workspace_bytes_per_rhs=plan.shape[0]
            * (high_itemsize + 2 * low_itemsize + 4 * accum_itemsize),
            accepted=True,
            reason=(
                f"fixed-pattern sparse factorization lowered to {low_dtype.name}; "
                f"factor_nnz={plan.factor_nnz}, factor_bytes={plan.factor_bytes}, "
                f"symbolic_work={plan.symbolic_work}"
            ),
        )
        return PlannedPreconditionerSetup(
            cost,
            construction=plan,
            content_id=f"{setup_operator.operator_id}:{low_dtype.name}",
        )

    def lowered_cost(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        compute_dtype: str,
        materialization: MaterializationPolicy | None = None,
    ) -> PreconditionerCostEstimate:
        return self.plan_lowered_setup(
            setup_operator,
            compute_dtype=compute_dtype,
            materialization=materialization,
        ).cost

    def prepare_lowered_planned(
        self,
        planned: PlannedPreconditionerSetup,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        compute_dtype: str,
        materialization: MaterializationPolicy,
    ) -> SparseFactorizationPreconditioner:
        properties = self.properties_for(setup_operator)
        if not isinstance(setup_operator, AbstractSparseLinearOperator):
            raise TypeError("Sparse factorization requires a sparse operator.")
        low_dtype = jnp.dtype(compute_dtype)
        plan = planned.construction_for(f"{setup_operator.operator_id}:{low_dtype.name}")
        if not isinstance(plan, SparseFactorizationPlan):
            return self.prepare_lowered(
                setup_operator,
                compute_dtype=compute_dtype,
                materialization=materialization,
                previous=None,
            )
        low_op = lower_operator(setup_operator, low_dtype)
        if not isinstance(low_op, AbstractSparseLinearOperator):
            raise TypeError("Lowered sparse factorization requires sparse storage.")
        factorization = refresh_sparse_factorization(plan, low_op)
        low_space = lower_space(setup_operator.source, low_dtype)
        return SparseFactorizationPreconditioner(
            setup_operator,
            factorization,
            properties=properties,
            preconditioner_id=f"{self.builder_id}/{plan.plan_id}",
            space=low_space,
        )

    def prepare_lowered(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        compute_dtype: str,
        materialization: MaterializationPolicy,
        previous: AbstractPreconditioner | None = None,
    ) -> SparseFactorizationPreconditioner:
        del materialization
        properties = self.properties_for(setup_operator)
        if not isinstance(setup_operator, AbstractSparseLinearOperator):
            raise TypeError("Sparse factorization requires a sparse operator.")
        low_dtype = jnp.dtype(compute_dtype)
        low_op = lower_operator(setup_operator, low_dtype)
        if not isinstance(low_op, AbstractSparseLinearOperator):
            raise TypeError("Lowered sparse factorization requires sparse storage.")
        if previous is not None:
            if not isinstance(previous, SparseFactorizationPreconditioner):
                raise TypeError(
                    "Sparse factor lowered refresh requires SparseFactorizationPreconditioner."
                )
            plan = previous.factorization.plan
            if plan.value_dtype != low_dtype.name:
                raise ValueError(
                    "Sparse factor lowered refresh requires a previous factorization "
                    f"with value dtype {low_dtype.name!r}; got {plan.value_dtype!r}."
                )
            preconditioner_id = previous.preconditioner_id
        else:
            plan = prepare_sparse_factorization(
                setup_operator,
                self.policy(),
                value_dtype=low_dtype,
            )
            preconditioner_id = f"{self.builder_id}/{plan.plan_id}"
        factorization = refresh_sparse_factorization(plan, low_op)
        low_space = lower_space(setup_operator.source, low_dtype)
        return SparseFactorizationPreconditioner(
            setup_operator,
            factorization,
            properties=properties,
            preconditioner_id=preconditioner_id,
            space=low_space,
        )


class SparseFactorizationPreconditionerBuilder(_AbstractSparseFactorizationBuilder):
    """Prepare a complete refreshable sparse LU or Cholesky coarse solve."""

    factorization_policy: SparseFactorizationPolicy = eqx.field(static=True)

    def __init__(
        self,
        policy: SparseFactorizationPolicy | None = None,
        /,
    ) -> None:
        policy_ = SparseFactorizationPolicy() if policy is None else policy
        if not isinstance(policy_, SparseFactorizationPolicy):
            raise TypeError("policy must be SparseFactorizationPolicy or None.")
        if policy_.fill_level is not None:
            raise ValueError("A complete sparse coarse solve requires fill_level=None.")
        self.factorization_policy = policy_

    def policy(self) -> SparseFactorizationPolicy:
        return self.factorization_policy


class ILUPreconditionerBuilder(_AbstractSparseFactorizationBuilder):
    """Fixed-pattern level-of-fill ILU(k) builder."""

    fill_level: int = eqx.field(static=True)
    ordering: SparseOrdering = eqx.field(static=True)
    pivot_tolerance: float = eqx.field(static=True)
    diagonal_shift: float = eqx.field(static=True)
    allow_pivot_replacement: bool = eqx.field(static=True)
    replacement_value: float = eqx.field(static=True)

    def __init__(
        self,
        fill_level: int = 0,
        /,
        *,
        ordering: SparseOrdering = "natural",
        pivot_tolerance: float = 0.0,
        diagonal_shift: float = 0.0,
        allow_pivot_replacement: bool = False,
        replacement_value: float = 1e-12,
    ) -> None:
        fill = int(fill_level)
        numeric = tuple(
            float(value) for value in (pivot_tolerance, diagonal_shift, replacement_value)
        )
        if fill < 0:
            raise ValueError("fill_level must be non-negative.")
        if any(not isfinite(value) for value in numeric):
            raise ValueError("ILU numeric policies must be finite.")
        if numeric[0] < 0.0 or numeric[1] < 0.0 or numeric[2] <= 0.0:
            raise ValueError("ILU pivot/shift policies are invalid.")
        ordering = parse(ordering, SparseOrdering, "ordering")
        self.fill_level = fill
        self.ordering = ordering
        self.pivot_tolerance = numeric[0]
        self.diagonal_shift = numeric[1]
        self.allow_pivot_replacement = bool(allow_pivot_replacement)
        self.replacement_value = numeric[2]

    def policy(self) -> SparseFactorizationPolicy:
        return SparseFactorizationPolicy(
            "lu",
            ordering=self.ordering,
            fill_level=self.fill_level,
            pivot_tolerance=self.pivot_tolerance,
            diagonal_shift=self.diagonal_shift,
            allow_pivot_replacement=self.allow_pivot_replacement,
            replacement_value=self.replacement_value,
        )


class ILUTPreconditionerBuilder(_AbstractSparseFactorizationBuilder):
    """Thresholded fixed-candidate ILUT builder with an explicit row fill cap."""

    fill_level: int = eqx.field(static=True)
    drop_tolerance: float = eqx.field(static=True)
    maximum_fill_per_row: int = eqx.field(static=True)
    ordering: SparseOrdering = eqx.field(static=True)
    pivot_tolerance: float = eqx.field(static=True)
    diagonal_shift: float = eqx.field(static=True)
    allow_pivot_replacement: bool = eqx.field(static=True)
    replacement_value: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        fill_level: int = 1,
        drop_tolerance: float = 1e-4,
        maximum_fill_per_row: int = 16,
        ordering: SparseOrdering = "natural",
        pivot_tolerance: float = 0.0,
        diagonal_shift: float = 0.0,
        allow_pivot_replacement: bool = False,
        replacement_value: float = 1e-12,
    ) -> None:
        fill = int(fill_level)
        maximum_fill = int(maximum_fill_per_row)
        numeric = tuple(
            float(value)
            for value in (
                drop_tolerance,
                pivot_tolerance,
                diagonal_shift,
                replacement_value,
            )
        )
        if fill < 0 or maximum_fill < 0:
            raise ValueError("ILUT fill level and row cap must be non-negative.")
        if any(not isfinite(value) for value in numeric):
            raise ValueError("ILUT numeric policies must be finite.")
        if any(value < 0.0 for value in numeric[:3]) or numeric[3] <= 0.0:
            raise ValueError("ILUT drop, pivot, or replacement policy is invalid.")
        ordering = parse(ordering, SparseOrdering, "ordering")
        self.fill_level = fill
        self.drop_tolerance = numeric[0]
        self.maximum_fill_per_row = maximum_fill
        self.ordering = ordering
        self.pivot_tolerance = numeric[1]
        self.diagonal_shift = numeric[2]
        self.allow_pivot_replacement = bool(allow_pivot_replacement)
        self.replacement_value = numeric[3]

    def policy(self) -> SparseFactorizationPolicy:
        return SparseFactorizationPolicy(
            "lu",
            ordering=self.ordering,
            fill_level=self.fill_level,
            drop_tolerance=self.drop_tolerance,
            maximum_fill_per_row=self.maximum_fill_per_row,
            pivot_tolerance=self.pivot_tolerance,
            diagonal_shift=self.diagonal_shift,
            allow_pivot_replacement=self.allow_pivot_replacement,
            replacement_value=self.replacement_value,
        )


class IncompleteCholeskyPreconditionerBuilder(_AbstractSparseFactorizationBuilder):
    """Fixed-pattern incomplete Cholesky IC(k) builder."""

    fill_level: int = eqx.field(static=True)
    drop_tolerance: float = eqx.field(static=True)
    maximum_fill_per_row: int | None = eqx.field(static=True)
    ordering: SparseOrdering = eqx.field(static=True)
    pivot_tolerance: float = eqx.field(static=True)
    diagonal_shift: float = eqx.field(static=True)
    allow_pivot_replacement: bool = eqx.field(static=True)
    replacement_value: float = eqx.field(static=True)

    def __init__(
        self,
        fill_level: int = 0,
        /,
        *,
        drop_tolerance: float = 0.0,
        maximum_fill_per_row: int | None = None,
        ordering: SparseOrdering = "natural",
        pivot_tolerance: float = 0.0,
        diagonal_shift: float = 0.0,
        allow_pivot_replacement: bool = False,
        replacement_value: float = 1e-12,
    ) -> None:
        fill = int(fill_level)
        maximum_fill = None if maximum_fill_per_row is None else int(maximum_fill_per_row)
        numeric = tuple(
            float(value)
            for value in (
                drop_tolerance,
                pivot_tolerance,
                diagonal_shift,
                replacement_value,
            )
        )
        if fill < 0 or (maximum_fill is not None and maximum_fill < 0):
            raise ValueError("IC fill level and row cap must be non-negative.")
        if any(not isfinite(value) for value in numeric):
            raise ValueError("IC numeric policies must be finite.")
        if any(value < 0.0 for value in numeric[:3]) or numeric[3] <= 0.0:
            raise ValueError("IC drop, pivot, or replacement policy is invalid.")
        ordering = parse(ordering, SparseOrdering, "ordering")
        self.fill_level = fill
        self.drop_tolerance = numeric[0]
        self.maximum_fill_per_row = maximum_fill
        self.ordering = ordering
        self.pivot_tolerance = numeric[1]
        self.diagonal_shift = numeric[2]
        self.allow_pivot_replacement = bool(allow_pivot_replacement)
        self.replacement_value = numeric[3]

    def policy(self) -> SparseFactorizationPolicy:
        return SparseFactorizationPolicy(
            "cholesky",
            ordering=self.ordering,
            fill_level=self.fill_level,
            drop_tolerance=self.drop_tolerance,
            maximum_fill_per_row=self.maximum_fill_per_row,
            pivot_tolerance=self.pivot_tolerance,
            diagonal_shift=self.diagonal_shift,
            allow_pivot_replacement=self.allow_pivot_replacement,
            replacement_value=self.replacement_value,
        )


def refresh_incomplete_factorization(
    preconditioner: SparseFactorizationPreconditioner,
    operator: AbstractSparseLinearOperator,
    /,
) -> SparseFactorizationPreconditioner:
    """Refresh incomplete factor values while retaining the symbolic pattern."""
    if not isinstance(preconditioner, SparseFactorizationPreconditioner):
        raise TypeError("preconditioner must be SparseFactorizationPreconditioner.")
    if not isinstance(operator, AbstractSparseLinearOperator):
        raise TypeError("operator must be an AbstractSparseLinearOperator.")
    plan = preconditioner.factorization.plan
    properties = _factor_preconditioner_properties(
        operator,
        cholesky=plan.kind == "cholesky",
    )
    operator_dtype = _coordinate_dtype(operator.source)
    if operator_dtype.name != plan.value_dtype:
        lowered = lower_operator(operator, plan.value_dtype)
        if not isinstance(lowered, AbstractSparseLinearOperator):
            raise TypeError("Lowered sparse factorization requires sparse storage.")
        refresh_operator: AbstractSparseLinearOperator = lowered
    else:
        refresh_operator = operator
    factorization = refresh_sparse_factorization(plan, refresh_operator)
    return SparseFactorizationPreconditioner(
        operator,
        factorization,
        properties=properties,
        preconditioner_id=preconditioner.preconditioner_id,
        space=preconditioner.space,
    )


__all__ = [
    "ILUPreconditionerBuilder",
    "ILUTPreconditionerBuilder",
    "IncompleteCholeskyPreconditionerBuilder",
    "SparseFactorizationPreconditioner",
    "SparseFactorizationPreconditionerBuilder",
    "refresh_incomplete_factorization",
]
