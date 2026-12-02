#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import equinox as eqx
from jax import Array

from phydrax.domain import DomainFunction

from .._config_state import context as configuration_context
from .._config_types import NumericsConfig
from .._differentiation import ComponentAuthority, RegularityPolicy
from .._doc import DOC_KEY0
from .._fingerprint import canonical_fingerprint
from .._frozendict import frozendict
from .._iteration import IterationSession
from .._model import TRIAL_SPACE_CERTIFICATE_KEY
from .._precision import PrecisionEvidenceEnvelope
from .._strict import StrictModule
from .._term import AbstractSamplingTerm, AbstractScalarTerm
from .._trainable import partition_parameters, require_parameter_roles
from .._training import (
    DelayedTargetPolicy,
    EvaluationParametersFn,
    ExponentialMovingAverageTargetPolicy,
)
from ..conditions._base import AbstractResidualCondition
from ..discretization import (
    DiscretizationBundle,
    DiscretizationKey,
    DiscretizationRecord,
    DiscretizationRole,
)
from ..enforcement import EnforcementProgram, EnforcementState
from ..equations.trefftz import TrialSpaceCertificate
from ..integration import FixedIntegration
from ..nn.parameters import ParameterSubspace
from ..nn.parameters._low_rank import (
    contains_low_rank_updates,
    validate_low_rank_subspace,
)
from ..operators.differential._requests import (
    DerivativeRequest,
    trace_derivative_requests,
)
from ..optim._evolution_strategy import AbstractDistributionEvolutionMethod
from ..optim._iterative import (
    AbstractCompositeLeastSquaresMethod,
    AbstractLeastSquaresMethod,
    AbstractScalarIterativeMethod,
)
from ..optim._kfac._config import KFAC
from ..optim._mirror_descent import AbstractMirrorOptimizer
from ..optim._riemannian import AbstractRiemannianOptimizer
from ..optim._transformation import (
    GradientTransformationExtraArgsLike,
    GradientTransformationLike,
    rprop,
)
from ..terms import MomentPenalty, ResidualPenalty
from ..terms._randomized_moment import RandomizedMomentPenalty
from ..terms._randomized_residual import RandomizedResidualTerm
from ..typing import PRNGKey
from ._functional_objective import (
    _FunctionalObjective,
    evaluate_prepared_objective,
)
from ._functional_precision import FunctionalPrecisionPolicy
from ._functional_training import FunctionalTrainingPlan, FunctionalTrainingState
from ._jet_factored_linearization import JetFactoredLinearizationPolicy


EXPLORATORY_REGULARITY_POLICY = RegularityPolicy(allow_undeclared=True)


def _has_signed_randomized_objective(
    terms: Sequence[AbstractScalarTerm],
    /,
) -> bool:
    return any(
        isinstance(term, (RandomizedResidualTerm, RandomizedMomentPenalty))
        and term.loss_mode != "plug_in"
        for term in terms
    )


def _validate_fixed_selection_terms(
    terms: Sequence[AbstractScalarTerm],
    /,
) -> None:
    for term in terms:
        if isinstance(term, (ResidualPenalty, MomentPenalty)):
            if not isinstance(term.source, FixedIntegration):
                raise ValueError(
                    "Functional selection residual and moment terms require FixedIntegration sources."
                )
        elif isinstance(term, AbstractSamplingTerm):
            raise TypeError(
                "Functional selection does not accept resampled evaluation terms."
            )


def _functional_discretization_bundle(
    functions: Mapping[str, DomainFunction],
    terms: Sequence[AbstractScalarTerm],
    /,
) -> DiscretizationBundle:
    trial_records = []
    trial_key_ids = []
    for name, function in functions.items():
        certificate = function.metadata.get(TRIAL_SPACE_CERTIFICATE_KEY)
        if certificate is not None and not isinstance(certificate, TrialSpaceCertificate):
            raise TypeError("Trial-space certificate metadata has an invalid value.")
        key = DiscretizationKey(
            f"trial:{name}",
            DiscretizationRole.AUXILIARY,
            domain_labels=function.deps,
        )
        trial_payload = {
            "kind": "functional-trial",
            "name": name,
            "dependencies": list(function.deps),
            "domain": repr(function.domain),
            "function": repr(function.func),
        }
        artifact_kind = "parametric-domain-function"
        if certificate is not None:
            artifact_kind = "exact-pde-trial-space"
            trial_payload["trial_space"] = {
                "certificate_id": certificate.certificate_id,
                "equation_family": certificate.equation_family,
                "ambient_dimension": certificate.ambient_dimension,
                "basis_id": certificate.basis_id,
                "rank": certificate.rank,
            }
        trial_records.append(
            DiscretizationRecord(
                key,
                artifact_kind,
                canonical_fingerprint(trial_payload),
            )
        )
        trial_key_ids.append(key.key_id)
    if not trial_records:
        raise ValueError("FunctionalSolver requires at least one trial function.")
    records = list(trial_records)
    for index, term in enumerate(terms):
        sampling_key = None
        if isinstance(term, AbstractSamplingTerm):
            sampling_key = DiscretizationKey(
                f"sampling:{index}",
                DiscretizationRole.RESIDUAL,
            )
            records.append(
                DiscretizationRecord(
                    sampling_key,
                    f"{type(term).__name__}-sampling",
                    canonical_fingerprint(
                        {
                            "kind": "functional-sampling-plan",
                            "term_type": type(term).__name__,
                            "term": repr(term),
                        }
                    ),
                    dependency_key_ids=tuple(trial_key_ids),
                )
            )
        term_key = DiscretizationKey(
            f"term:{index}",
            DiscretizationRole.RESIDUAL,
        )
        records.append(
            DiscretizationRecord(
                term_key,
                type(term).__name__,
                canonical_fingerprint(
                    {
                        "kind": "functional-scalar-term",
                        "term_type": type(term).__name__,
                        "label": term.label,
                        "term": repr(term),
                    }
                ),
                dependency_key_ids=(
                    tuple(trial_key_ids)
                    if sampling_key is None
                    else (sampling_key.key_id,)
                ),
            )
        )
    return DiscretizationBundle(records)


def _admitted_training_derivatives(
    functions: Mapping[str, DomainFunction],
    terms: Sequence[AbstractScalarTerm],
    policy: RegularityPolicy,
    /,
) -> tuple[DerivativeRequest, ...]:
    requests = []
    for term in terms:
        condition = getattr(term, "condition", None)
        if isinstance(condition, AbstractResidualCondition):
            requests.extend(
                trace_derivative_requests(
                    condition.residual,
                    functions,
                    authority=ComponentAuthority.SURROGATE,
                    policy=policy,
                )
            )
    return tuple(dict.fromkeys(requests))


def _bind_functional_parameter_layout(
    self: FunctionalSolver,
    parameter_subspace: ParameterSubspace | None,
    /,
) -> tuple[
    tuple[str, ...] | None,
    tuple[tuple[int, ...], ...],
    tuple[tuple[str, ...], ...],
    tuple[str, ...],
]:
    """Preserve parameter roles, alias order, and represented leaf metadata."""
    if parameter_subspace is None:
        require_parameter_roles(self.functions, context="FunctionalSolver.solve")
        parameter_paths: tuple[str, ...] | None = None
        parameter_shapes: tuple[tuple[int, ...], ...] = ()
        parameter_alias_groups: tuple[tuple[str, ...], ...] = ()
        parameter_dtypes: tuple[str, ...] = ()
        if contains_low_rank_updates(self.functions):
            raise ValueError(
                "Low-rank FunctionalSolver training requires an explicit parameter_subspace."
            )
    else:
        if not isinstance(parameter_subspace, ParameterSubspace):
            raise TypeError("parameter_subspace must be a ParameterSubspace or None.")
        parameter_subspace.validate_root(self.functions)
        parameter_alias_groups = parameter_subspace.alias_groups
        validate_low_rank_subspace(self.functions, parameter_subspace)
        parameter_paths = parameter_subspace.leaf_paths
        parameter_shapes = parameter_subspace.leaf_shapes
        parameter_dtypes = parameter_subspace.leaf_dtypes
    return parameter_paths, parameter_shapes, parameter_alias_groups, parameter_dtypes


def _admit_functional_resume_and_selection(
    self: FunctionalSolver,
    training: FunctionalTrainingPlan | None,
    resume: bool,
    gradient_accumulation: int,
    keep_best: bool,
    target_policy: DelayedTargetPolicy | ExponentialMovingAverageTargetPolicy | None,
    /,
) -> None:
    """Check the persisted run and validation-policy authority before dispatch."""
    if keep_best and _has_signed_randomized_objective(self.terms):
        raise ValueError(
            "Signed unbiased randomized terms require keep_best=False; "
            "select models with an independent fixed validation objective."
        )
    if training is not None and not isinstance(training, FunctionalTrainingPlan):
        raise TypeError("training must be a FunctionalTrainingPlan or None.")
    if bool(resume) and training is None:
        raise ValueError("resume=True requires the originating training plan.")
    if (
        bool(resume)
        and self.training_state is not None
        and training is not None
        and self.training_state.run_id != training.plan_id
    ):
        raise ValueError("In-memory functional training-plan identity mismatch.")
    if bool(resume) and self.training_state is not None:
        stored_targets = self.training_state.kernel_state.targets
        stored_target_policy = None if stored_targets is None else stored_targets.policy
        if stored_target_policy != target_policy:
            raise ValueError("In-memory functional target-policy identity mismatch.")
        if self.training_state.gradient_accumulation != gradient_accumulation:
            raise ValueError(
                "In-memory functional gradient-accumulation identity mismatch."
            )
    if (
        keep_best
        and (training is None or training.selection is None)
        and (
            target_policy is not None
            or (training is not None and (training.stateful or training.causal))
        )
    ):
        raise ValueError(
            "Stateful, causal, or target-policy training with keep_best=True "
            "requires a fixed FunctionalSelectionPolicy."
        )
    if (
        training is not None
        and training.selection is not None
        and not self.evaluation_terms
    ):
        raise ValueError(
            "FunctionalSelectionPolicy requires at least one evaluation term."
        )
    if training is not None and training.selection is not None:
        _validate_fixed_selection_terms(self.evaluation_terms)
    if (
        bool(resume)
        and self.training_state is None
        and (training is None or training.checkpoint is None)
    ):
        raise ValueError(
            "resume=True requires in-memory training state or a checkpoint policy."
        )


class FunctionalSolver(StrictModule):
    """Optimize one ordered collection of real scalar terms over named fields.

    Penalties and signed objectives share the same term contract. A precompiled
    `EnforcementProgram`, when supplied, is applied before every term evaluation.

    Functional training is exploratory surrogate training: every value derivative
    a training residual requests is admitted at construction, before any batch is
    traced, with `SURROGATE` authority under `regularity_policy`. The default
    policy is the frontend's declared exploratory policy
    `RegularityPolicy(allow_undeclared=True)`: fields whose regularity is
    undeclared train with a recorded `"regularity-undeclared"` condition, while
    almost-everywhere derivatives require `allow_almost_everywhere=True` and
    proven degeneracy is always rejected. `derivative_requests` records the
    admitted requests.
    """

    functions: frozendict[str, DomainFunction]
    objective: _FunctionalObjective
    training_diagnostics: frozendict[str, Array]
    discretization_bundle: DiscretizationBundle
    precision: FunctionalPrecisionPolicy | None
    precision_evidence: PrecisionEvidenceEnvelope | None
    training_state: FunctionalTrainingState | None
    regularity_policy: RegularityPolicy

    def __init__(
        self,
        *,
        functions: Mapping[str, DomainFunction],
        terms: AbstractScalarTerm | Sequence[AbstractScalarTerm],
        evaluation_terms: AbstractScalarTerm | Sequence[AbstractScalarTerm] = (),
        enforcement: EnforcementProgram | None = None,
        collocation_key: PRNGKey = DOC_KEY0,
        regularity_policy: RegularityPolicy = EXPLORATORY_REGULARITY_POLICY,
    ) -> None:
        """Create a solver from fields, scalar terms, and optional enforcement."""
        if not isinstance(regularity_policy, RegularityPolicy):
            raise TypeError("regularity_policy must be a RegularityPolicy.")
        self.functions = frozendict(functions)
        self.objective = _FunctionalObjective(
            terms=terms,
            evaluation_terms=evaluation_terms,
            enforcement=enforcement,
            collocation_key=collocation_key,
        )
        self.training_diagnostics = frozendict()
        self.precision = None
        self.precision_evidence = None
        self.training_state = None
        self.discretization_bundle = _functional_discretization_bundle(
            self.functions,
            self.objective.terms + self.objective.evaluation_terms,
        )
        self.regularity_policy = regularity_policy
        # Admission runs before any batch is traced; rejected derivatives raise here.
        _admitted_training_derivatives(
            self.ansatz_functions(), self.objective.terms, regularity_policy
        )

    @property
    def terms(self) -> tuple[AbstractScalarTerm, ...]:
        """Return the ordered training terms."""
        return self.objective.terms

    @property
    def evaluation_terms(self) -> tuple[AbstractScalarTerm, ...]:
        """Return the ordered diagnostic-only terms."""
        return self.objective.evaluation_terms

    @property
    def enforcement(self) -> EnforcementProgram | None:
        """Return the optional exact-enforcement program."""
        return self.objective.enforcement

    @property
    def collocation(self) -> tuple[Any | None, ...]:
        """Return the population aligned with each training term."""
        return self.objective.populations

    @property
    def derivative_requests(self) -> tuple[DerivativeRequest, ...]:
        """Return the admitted value-derivative requests of the training terms.

        Each request carries its `SURROGATE`-authority regularity admission under
        `regularity_policy`, including the conditions it was admitted with.
        """
        return _admitted_training_derivatives(
            self.ansatz_functions(), self.objective.terms, self.regularity_policy
        )

    def _with_collocation(
        self,
        collocation: Sequence[Any | None],
        /,
    ) -> "FunctionalSolver":
        objective = self.objective.with_populations(collocation)
        return eqx.tree_at(lambda solver: solver.objective, self, objective)

    def _with_precision_evidence(
        self,
        precision: FunctionalPrecisionPolicy | None,
        evidence: PrecisionEvidenceEnvelope | None,
        /,
    ) -> "FunctionalSolver":
        evidence_id = None if evidence is None else evidence.evidence_id
        records = tuple(
            DiscretizationRecord(
                record.key,
                record.artifact_kind,
                record.artifact_id,
                numeric_version=record.numeric_version,
                dependency_key_ids=record.dependency_key_ids,
                realization_id=record.realization_id,
                precision_evidence_id=evidence_id,
                resource_evidence_id=record.resource_evidence_id,
            )
            for record in self.discretization_bundle.records
        )
        bundle = DiscretizationBundle(
            records,
            transfers=self.discretization_bundle.transfers,
            stochastic_coupling_ids=(self.discretization_bundle.stochastic_coupling_ids),
        )
        updated = eqx.tree_at(
            lambda solver: solver.precision,
            self,
            precision,
            is_leaf=lambda value: value is None,
        )
        updated = eqx.tree_at(
            lambda solver: solver.precision_evidence,
            updated,
            evidence,
            is_leaf=lambda value: value is None,
        )
        return eqx.tree_at(
            lambda solver: solver.discretization_bundle,
            updated,
            bundle,
        )

    def _append_training_terms(
        self,
        terms: AbstractScalarTerm | Sequence[AbstractScalarTerm],
        /,
        *,
        key: PRNGKey,
    ) -> "FunctionalSolver":
        objective = self.objective.append_training_terms(terms, key=key)
        updated = eqx.tree_at(lambda solver: solver.objective, self, objective)
        _admitted_training_derivatives(
            updated.ansatz_functions(), objective.terms, updated.regularity_policy
        )
        updated = eqx.tree_at(
            lambda solver: solver.discretization_bundle,
            updated,
            _functional_discretization_bundle(
                updated.functions,
                updated.objective.terms + updated.objective.evaluation_terms,
            ),
        )
        if updated.precision is None:
            return updated
        return updated._with_precision_evidence(
            updated.precision,
            updated.precision_evidence,
        )

    def _retain_training_prefix(self, count: int, /) -> "FunctionalSolver":
        objective = self.objective.retain_training_prefix(count)
        updated = eqx.tree_at(lambda solver: solver.objective, self, objective)
        updated = eqx.tree_at(
            lambda solver: solver.discretization_bundle,
            updated,
            _functional_discretization_bundle(
                updated.functions,
                updated.objective.terms + updated.objective.evaluation_terms,
            ),
        )
        if updated.precision is None:
            return updated
        return updated._with_precision_evidence(
            updated.precision,
            updated.precision_evidence,
        )

    def ansatz_functions(
        self,
        *,
        key: PRNGKey = DOC_KEY0,
        accepted_step: int | None = None,
        parameter_revision: int = 0,
        state: EnforcementState | None = None,
    ) -> frozendict[str, DomainFunction]:
        r"""Return the current field mapping after applying enforcement (if configured)."""
        if state is not None and not isinstance(state, EnforcementState):
            raise TypeError("state must be an EnforcementState or None.")
        if self.enforcement is None:
            return self.functions
        resolved_state = (
            self.training_state.enforcement_state
            if state is None and self.training_state is not None
            else state
        )
        resolved_step = (
            (0 if resolved_state is None else resolved_state.accepted_step)
            if accepted_step is None
            else accepted_step
        )
        return self.enforcement.apply(
            self.functions,
            state=resolved_state,
            key=key,
            accepted_step=resolved_step,
            parameter_revision=parameter_revision,
        )

    def __getitem__(self, var: str) -> DomainFunction:
        """Convenience accessor: return the (ansatz) field named `var`."""
        return self.ansatz_functions()[var]

    def save_onnx(self, var: str, path: str | Path, /, **kwargs: Any) -> Any:
        """Export one named ansatz function to ONNX.

        This is a thin convenience wrapper around `phydrax.export.save_onnx`.
        It exports the inference function `self[var]`, not the solver, loss, or
        scalar terms.
        """
        from ..export import save_onnx

        return save_onnx(self[var], path, **kwargs)

    def partition_functions(self) -> tuple[Any, Any, Any]:
        """Return the `(parameters, model_state, fixed)` role lanes of `functions`.

        The lanes follow `phydrax.partition_parameters`; undeclared inexact leaves
        raise `ValueError`. `phydrax.combine_parameters` recombines them.
        """
        return partition_parameters(self.functions)

    def trainable_functions(self) -> Any:
        """Return the PARAMETER lane used as optimizer/evolution state."""
        parameters, _model_state, _fixed = self.partition_functions()
        return parameters

    def loss(
        self,
        *,
        key: PRNGKey = DOC_KEY0,
        step: int | Array | None = None,
        **kwargs: Any,
    ) -> Array:
        """Evaluate all scalar terms and model-attached losses."""
        prepared = self.objective.prepare_training(
            range(len(self.terms)),
            scale=1.0,
            evaluation_key=key,
            sampling_key=key,
            iteration=step,
            evaluation_kwargs=kwargs,
        )
        precision_context = (
            nullcontext()
            if self.precision is None
            else configuration_context(
                NumericsConfig(matmul_precision=self.precision.matmul_precision)
            )
        )
        with precision_context:
            return evaluate_prepared_objective(prepared, self.functions).total

    def solve(
        self,
        *,
        num_iter: int,
        optim: GradientTransformationLike
        | GradientTransformationExtraArgsLike
        | AbstractDistributionEvolutionMethod
        | KFAC
        | AbstractMirrorOptimizer
        | AbstractRiemannianOptimizer
        | AbstractCompositeLeastSquaresMethod
        | AbstractLeastSquaresMethod
        | AbstractScalarIterativeMethod
        | None = None,
        evaluation_parameters: EvaluationParametersFn | None = None,
        target_policy: DelayedTargetPolicy
        | ExponentialMovingAverageTargetPolicy
        | None = None,
        parameter_subspace: ParameterSubspace | None = None,
        seed: int = 0,
        jit: bool = True,
        keep_best: bool = True,
        log_every: int = 0,
        log_terms: bool = True,
        session: IterationSession | None = None,
        session_every: int = 1,
        tensorboard_log_dir: str | Path | None = None,
        tensorboard_every: int | None = None,
        tensorboard_flush_every: int = 10,
        profile_adaptive: bool = False,
        train_term_sample_size: int | None = None,
        gradient_accumulation: int = 1,
        precision: FunctionalPrecisionPolicy | None = None,
        training: FunctionalTrainingPlan | None = None,
        residual_linearization_policy: JetFactoredLinearizationPolicy | None = None,
        resume: bool = False,
        _accepted_update_hook: Any = None,
    ) -> "FunctionalSolver":
        """Run the training loop and return an updated solver.

        The optimization updates the declared PARAMETER leaves of `self.functions`
        (see `phydrax.resolve_array_roles`). FIXED leaves, including domains and
        observed data, are never trained, and MODEL_STATE leaves are carried
        unchanged. Undeclared inexact leaves raise `ValueError` before training.
        An explicit `parameter_subspace` is itself the parameter declaration and
        restricts supported Optax, native least-squares, and scalar iterative
        runs to exact selected leaves.

        - Standard and extra-argument Optax transformations are accepted.
        - `phydrax.optim.kfac(...)` configurations are accepted and receive frozen
          sampled residual terms from this solver.
        - Phydrax mirror optimizers are accepted and update declared Legendre leaves
          through direct dual-coordinate translations.
        - Phydrax Riemannian optimizers are accepted and update explicitly selected
          trainable leaves through their declared metrics and retractions.
        - Native distribution evolution methods are accepted.
        - Population methods requiring an explicit finite search-space contract remain
          owned by `DesignConstraintSystem.search(...)`.
        - `evaluation_parameters`, when provided, maps Optax optimizer state and raw
          training parameters to the parameter view used for diagnostics, model
          selection, and the returned solver. Mirror and Riemannian optimizers reject
          ambient evaluation transforms because they need not preserve geometric
          membership.
        - Explicit parameter subspaces are supported by standard and extra-argument
          Optax transformations, native least-squares methods, and scalar iterative
          optimizers; mirror and Riemannian optimizers remain unsupported.
        - Experimental `FunctionalTrainingPlan.update_alignment` projects the exact
          standard-Optax proposal against all authored physical objective components.
          It requires one microstep, every term active, and no attached model losses;
          nonstandard backends reject it before training.

        During training, each term receives the one-based iteration index as the
        JAX scalar keyword `iter_`, enabling scheduled coefficients.
        If `SIGINT` or `SIGTERM` is received while the loop is active, the current
        loop exits gracefully and `solve(...)` returns the best/current solver state
        instead of terminating the calling program.
        Signed unbiased randomized terms may be negative on an individual update.
        They require `keep_best=False`; selecting the lowest sampled value would
        select estimator noise rather than a nonnegative physical objective.

        Logging:

        - If `log_every > 0`, emits a `training.step.completed` event every
          `log_every` iterations through `phydrax.logging`.
        - If `log_terms=True`, sampled events include per-term scalar metrics.
        - If `session` is provided, accepted update records are delivered every
          `session_every` updates through the host-only iteration substrate.
          Session delivery does not duplicate structured logging events.
        - If `tensorboard_log_dir` is provided, scalar training metrics are written
          as TensorBoard event files. `tensorboard_every` controls their cadence
          and defaults to `log_every` when positive, otherwise every iteration.
        - If `profile_adaptive=True`, device-synchronized refresh and optimizer wall
          times are returned in `training_diagnostics`.
        - `train_term_sample_size` optionally samples a fixed-size subset of
          stochastic training terms per optimizer step and rescales their values
          to preserve an unbiased estimate of the complete term sum.
        - `gradient_accumulation` averages independently keyed prepared objectives
          before one standard Optax update; `num_iter` continues to count updates.
        """
        from ..terms._target_consistency import TargetConsistencyTerm

        if (
            any(
                isinstance(term, TargetConsistencyTerm)
                for term in self.terms + self.evaluation_terms
            )
            and target_policy is None
        ):
            raise ValueError("TargetConsistencyTerm requires target_policy.")
        num_iter = int(num_iter)
        if num_iter < 0:
            raise ValueError("num_iter must be non-negative.")
        gradient_accumulation = int(gradient_accumulation)
        if gradient_accumulation <= 0:
            raise ValueError("gradient_accumulation must be positive.")
        if num_iter == 0:
            return self
        (
            parameter_paths,
            parameter_shapes,
            parameter_alias_groups,
            parameter_dtypes,
        ) = _bind_functional_parameter_layout(self, parameter_subspace)
        _admit_functional_resume_and_selection(
            self, training, resume, gradient_accumulation, keep_best, target_policy
        )

        from ._functional_backend import solve as _solve
        from ._functional_run import FunctionalSolveConfig

        optimizer = rprop(1e-3) if optim is None else optim
        config = FunctionalSolveConfig(
            num_iter=num_iter,
            evaluation_parameters=evaluation_parameters,
            parameter_paths=parameter_paths,
            parameter_shapes=parameter_shapes,
            parameter_alias_groups=parameter_alias_groups,
            parameter_dtypes=parameter_dtypes,
            seed=seed,
            jit=jit,
            keep_best=keep_best,
            log_every=log_every,
            log_terms=log_terms,
            session=session,
            session_every=session_every,
            tensorboard_log_dir=tensorboard_log_dir,
            tensorboard_every=tensorboard_every,
            tensorboard_flush_every=tensorboard_flush_every,
            profile_adaptive=profile_adaptive,
            train_term_sample_size=train_term_sample_size,
            gradient_accumulation=gradient_accumulation,
            precision=precision,
            training=training,
            resume=bool(resume),
            accepted_update_hook=_accepted_update_hook,
            target_policy=target_policy,
            residual_linearization_policy=residual_linearization_policy,
        )
        return _solve(self, optim=optimizer, config=config)
