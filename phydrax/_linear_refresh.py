#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import cast

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from ._strict import StrictModule
from .linalg import (
    AbstractLinearOperator,
    AbstractLinearProblem,
    AbstractPreconditioner,
    LinearSolvePolicy,
    LinearSolveTemplate,
    PreconditionerRefreshKind,
    prepare as prepare_linear,
    PreparedLinearSolve,
    PreparedPreconditioner,
    refresh as refresh_linear,
)
from .linalg.backends._native_refinement import (
    NativeRefinementRefreshSeed,
    NativeRefinementState,
)
from .typing import checked


class LinearRefreshState(StrictModule):
    """Problem-free state for reusing one symbolic linear-solve template."""

    template_arrays: LinearSolveTemplate
    template_static: LinearSolveTemplate = eqx.field(static=True)
    preconditioner_arrays: AbstractPreconditioner | None
    preconditioner_static: AbstractPreconditioner | None = eqx.field(static=True)
    numeric_version: Array
    preconditioner_numeric_version: Array
    preconditioner_built_numeric_version: Array
    preconditioner_refresh_kind: str = eqx.field(static=True)
    child_refresh_state: LinearRefreshState | None

    @checked
    def __init__(
        self,
        prepared: PreparedLinearSolve,
        /,
        *,
        template: LinearSolveTemplate | None = None,
        preconditioner_refresh_kind: str | None = None,
    ) -> None:
        template_ = prepared.template if template is None else template
        if not isinstance(template_, LinearSolveTemplate):
            raise TypeError("template must be a LinearSolveTemplate or None.")
        if template_.template_id != prepared.template.template_id:
            raise ValueError("Refresh state must preserve its symbolic template.")
        previous = prepared.preconditioning_state
        template_arrays, template_static = eqx.partition(template_, eqx.is_array)
        action = None if previous is None else previous.action
        preconditioner_arrays, preconditioner_static = eqx.partition(
            action,
            eqx.is_array,
        )
        self.template_arrays = template_arrays
        self.template_static = template_static
        self.preconditioner_arrays = preconditioner_arrays
        self.preconditioner_static = preconditioner_static
        self.numeric_version = jnp.asarray(prepared.numeric_version, dtype=jnp.int32)
        self.preconditioner_numeric_version = jnp.asarray(
            -1 if previous is None else previous.numeric_version,
            dtype=jnp.int32,
        )
        self.preconditioner_built_numeric_version = jnp.asarray(
            -1 if previous is None else previous.built_numeric_version,
            dtype=jnp.int32,
        )
        self.preconditioner_refresh_kind = (
            ("none" if previous is None else previous.refresh_kind)
            if preconditioner_refresh_kind is None
            else str(preconditioner_refresh_kind)
        )
        self.child_refresh_state = (
            LinearRefreshState(prepared.state.child_prepared)
            if isinstance(prepared.state, NativeRefinementState)
            else None
        )

    @property
    def template(self) -> LinearSolveTemplate:
        return eqx.combine(self.template_arrays, self.template_static)

    @property
    def preconditioner(self) -> AbstractPreconditioner | None:
        return eqx.combine(
            self.preconditioner_arrays,
            self.preconditioner_static,
        )

    def _previous_preconditioner(
        self,
        problem: AbstractLinearProblem,
        /,
    ) -> PreparedPreconditioner | None:
        plan = self.template.plan.preconditioner_plan
        if plan is None:
            return None
        if self.preconditioner is None:
            raise ValueError("Prepared refresh state is missing its preconditioner.")
        policy = plan.policy
        setup_operator = (
            None
            if policy.preconditioner is not None
            else policy.resolve_setup_operator(problem.operator)
        )
        return PreparedPreconditioner(
            self.preconditioner,
            setup_operator,
            plan,
            numeric_version=self.preconditioner_numeric_version,
            built_numeric_version=self.preconditioner_built_numeric_version,
            # PreparedPreconditioner rejects stored kinds outside the literal set.
            refresh_kind=cast(
                PreconditionerRefreshKind, self.preconditioner_refresh_kind
            ),
        )

    def _previous_state(self) -> NativeRefinementRefreshSeed | None:
        child = self.child_refresh_state
        if child is None:
            return None
        return NativeRefinementRefreshSeed(
            child_preconditioner_arrays=child.preconditioner_arrays,
            child_preconditioner_static=child.preconditioner_static,
            child_preconditioner_numeric_version=child.preconditioner_numeric_version,
            child_preconditioner_built_numeric_version=(
                child.preconditioner_built_numeric_version
            ),
            child_preconditioner_refresh_kind=child.preconditioner_refresh_kind,
            child_numeric_version=child.numeric_version,
            nested_seed=child._previous_state(),
            numeric_version=self.numeric_version,
        )

    @checked
    def refresh(
        self,
        problem: AbstractLinearProblem,
        /,
        *,
        setup_operator: AbstractLinearOperator | None = None,
    ) -> tuple[PreparedLinearSolve, LinearRefreshState]:
        if setup_operator is not None and not isinstance(
            setup_operator, AbstractLinearOperator
        ):
            raise TypeError("setup_operator must be an AbstractLinearOperator or None.")
        seed = PreparedLinearSolve(
            problem,
            self.template,
            self._previous_state(),
            preconditioning_state=self._previous_preconditioner(problem),
            numeric_version=self.numeric_version,
        )
        prepared = refresh_linear(seed, problem, setup_operator=setup_operator)
        return prepared, LinearRefreshState(
            prepared,
            template=self.template,
            preconditioner_refresh_kind=self.preconditioner_refresh_kind,
        )


def prepare_refresh_state(
    problem: AbstractLinearProblem,
    policy: LinearSolvePolicy,
    /,
    *,
    setup_operator: AbstractLinearOperator | None = None,
) -> tuple[PreparedLinearSolve, LinearRefreshState]:
    """Prepare one numerical solve and retain only loop-safe refresh state."""
    if setup_operator is not None:
        preconditioning = policy.preconditioning
        if preconditioning is None:
            raise ValueError("setup_operator requires a preconditioning policy.")
        policy = eqx.tree_at(
            lambda selected: selected.preconditioning,
            policy,
            preconditioning.with_setup_operator(setup_operator),
        )
    prepared = prepare_linear(problem, policy)
    return prepared, LinearRefreshState(prepared)


__all__ = ["LinearRefreshState", "prepare_refresh_state"]
