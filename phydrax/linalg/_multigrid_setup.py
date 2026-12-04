#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import Any, assert_never, final, Literal, NamedTuple, TypeAlias

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import scipy.linalg as spla
import scipy.sparse as sp
from jax import Array, core as jax_core
from jax.typing import DTypeLike

from phydrax.typing import PyTree

from .._compute._sparse import (
    amg_arnoldi_radius,
    amg_galerkin_rap,
    amg_pairwise_match,
    amg_strength_graph,
    amg_tentative_prolongator,
    amg_vanek_aggregates,
    AmgStrengthMode,
    sparse_cpu_available,
)
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._strict import StrictModule
from .._trainable import fixed_field
from ..typing import checked, parse
from ._assembly import (
    assemble_diagonal,
    plan_sparse_assembly,
    prepare_sparse_assembly,
    PreparedSparseAssembly,
    refresh_sparse_assembly,
    SparseAssemblyPolicy,
)
from ._costs import _array_tree_storage_bytes, PreconditionerCostEstimate
from ._materialization import MaterializationPolicy, materialize
from ._multigrid import (
    _coarse_scaling_diagonal_cost,
    _composition_properties,
    _nonstationary_nonlinear_properties,
    _safe_inverse_diagonal,
    _source_properties,
    _validate_scaling_properties,
    CoarseCorrectionScalingKind,
    MultigridCyclePolicy,
    MultigridHierarchy,
    MultigridLevel,
    MultigridPreconditioner,
    MultigridSetupDiagnostics,
)
from ._operators import (
    AbstractLinearOperator,
    AdjointLinearOperator,
    DenseLinearOperator,
)
from ._pairings import DiagonalPairing, EuclideanPairing
from ._preconditioner_properties import (
    _preconditioner_properties_payload,
    PreconditionerProperties,
)
from ._preconditioners import AbstractPreconditioner
from ._preconditioning import (
    _source_cost,
    _sparse_assembly_policy_payload,
    AbstractPreconditionerBuilder,
    PlannedPreconditionerSetup,
    PreconditionerRefreshPolicy,
    PreconditionerSource,
)
from ._properties import LinearCapabilityError, OperatorCapabilities, OperatorProperties
from ._spaces import _coordinate_dtype, AbstractVectorSpace, ArraySpace
from ._sparse_contract import AbstractSparseLinearOperator
from ._structured_operators import TwoSidedScaledLinearOperator
from ._subspaces import LinearSubspace


MultigridRefreshMode: TypeAlias = Literal[
    "rebuild-all",
    "reuse-aggregates",
    "reuse-transfers",
    "reuse-symbolic-sparse-products",
]
PairwiseMatchingKind: TypeAlias = Literal["heavy-edge", "notay-double"]

# Arnoldi steps of the deterministic spectral-radius estimate of D^-1 A that
# scales prolongator smoothing; Ritz moduli approach the radius from inside.
_SPECTRAL_RADIUS_STEPS = 15


def _planned_setup_key(
    builder_id: str,
    operator: AbstractLinearOperator,
    materialization: MaterializationPolicy | None,
    /,
) -> str | None:
    content = _operator_content_fingerprint(operator)
    if content is None:
        return None
    return canonical_fingerprint(
        {
            "kind": "planned-hierarchy",
            "builder": builder_id,
            "operator": content,
            "materialization": (
                None
                if materialization is None
                else {
                    "max_entries": materialization.max_entries,
                    "max_bytes": materialization.max_bytes,
                    "max_workspace_bytes": materialization.max_workspace_bytes,
                }
            ),
        }
    )


def _operator_content_fingerprint(operator: AbstractLinearOperator, /) -> str | None:
    """Exact identity of a concrete explicit operator; ``None`` otherwise."""
    if isinstance(operator, AbstractSparseLinearOperator):
        storage = operator.sparse_storage()
        arrays: tuple[Array, ...] = (storage.values, storage.indices, storage.indptr)
    elif isinstance(operator, DenseLinearOperator):
        arrays = (operator.matrix,)
    elif isinstance(operator, TwoSidedScaledLinearOperator):
        inner = _operator_content_fingerprint(operator.operator)
        if inner is None:
            return None
        scales: tuple[Array, ...] = (operator.left_scale, operator.right_scale)
        if any(isinstance(value, jax_core.Tracer) for value in scales):
            return None
        properties = operator.properties
        return canonical_fingerprint(
            {
                "type": f"{type(operator).__module__}.{type(operator).__qualname__}",
                "operator_id": operator.operator_id,
                "inner": inner,
                "source": operator.source.space_id,
                "target": operator.target.space_id,
                "congruence": operator.congruence,
                "scales": array_tree_fingerprint(scales),
                "properties": {
                    "diagonal": properties.diagonal,
                    "triangular": properties.triangular,
                    "self_adjoint": properties.self_adjoint,
                    "positive_definite": properties.positive_definite,
                    "positive_semidefinite": properties.positive_semidefinite,
                    "block_diagonal": properties.block_diagonal,
                    "rank": properties.rank,
                    "evidence": properties.evidence,
                },
            }
        )
    else:
        return None
    if any(isinstance(value, jax_core.Tracer) for value in arrays):
        return None
    properties = operator.properties
    return canonical_fingerprint(
        {
            "type": f"{type(operator).__module__}.{type(operator).__qualname__}",
            "operator_id": operator.operator_id,
            "source": operator.source.space_id,
            "target": operator.target.space_id,
            "arrays": array_tree_fingerprint(arrays),
            "properties": {
                "diagonal": properties.diagonal,
                "triangular": properties.triangular,
                "self_adjoint": properties.self_adjoint,
                "positive_definite": properties.positive_definite,
                "positive_semidefinite": properties.positive_semidefinite,
                "block_diagonal": properties.block_diagonal,
                "rank": properties.rank,
                "evidence": properties.evidence,
            },
        }
    )


class GalerkinHierarchyBuilder(AbstractPreconditionerBuilder):
    """Generate every coarse operator from fixed restriction/prolongation pairs.

    ``assembly`` bounds every exact sparse Galerkin product; omitted, the
    default sparse-assembly limits apply under the solve's materialization
    policy. Coarse products grow with the fine operator, so scalable callers
    declare limits proportional to their declared fine capacity.
    """

    transfers: tuple[tuple[AbstractLinearOperator, AbstractLinearOperator], ...] = (
        fixed_field()
    )
    smoothers: tuple[PreconditionerSource, ...]
    coarse_solver: PreconditionerSource
    properties: PreconditionerProperties = fixed_field()
    cycle_policy: MultigridCyclePolicy = fixed_field()
    refresh_mode: MultigridRefreshMode = eqx.field(static=True)
    pre_smoothing: int = eqx.field(static=True)
    post_smoothing: int = eqx.field(static=True)
    assembly: SparseAssemblyPolicy | None
    _properties_supplied: bool = eqx.field(static=True)
    _builder_id: str = eqx.field(static=True)

    def __init__(
        self,
        transfers: tuple[tuple[AbstractLinearOperator, AbstractLinearOperator], ...],
        smoothers: tuple[PreconditionerSource, ...],
        coarse_solver: PreconditionerSource,
        /,
        *,
        properties: PreconditionerProperties | None = None,
        cycle_policy: MultigridCyclePolicy | None = None,
        refresh_mode: MultigridRefreshMode = "rebuild-all",
        pre_smoothing: int = 1,
        post_smoothing: int = 1,
        assembly: SparseAssemblyPolicy | None = None,
    ) -> None:
        transfers_ = tuple(tuple(pair) for pair in transfers)
        smoothers_ = tuple(smoothers)
        if not transfers_:
            raise ValueError("A Galerkin hierarchy requires at least one transfer pair.")
        if len(smoothers_) != len(transfers_):
            raise ValueError("smoothers must contain one source per non-coarse level.")
        for pair in transfers_:
            if len(pair) != 2 or not all(
                isinstance(value, AbstractLinearOperator) for value in pair
            ):
                raise TypeError(
                    "Each transfer must be a (restriction, prolongation) operator pair."
                )
            if pair[0].batch_shape or pair[1].batch_shape:
                raise ValueError("Galerkin transfer operators must be unbatched.")
        for source in (*smoothers_, coarse_solver):
            _validate_preconditioner_source(source)
        mode = _refresh_mode(refresh_mode)
        if mode == "reuse-aggregates":
            raise ValueError(
                "GalerkinHierarchyBuilder has no aggregate dependency to reuse."
            )
        pre, post = int(pre_smoothing), int(post_smoothing)
        if pre < 0 or post < 0:
            raise ValueError("Smoothing counts must be nonnegative.")
        properties_ = PreconditionerProperties() if properties is None else properties
        if not isinstance(properties_, PreconditionerProperties):
            raise TypeError("properties must be PreconditionerProperties.")
        cycle_policy_ = MultigridCyclePolicy() if cycle_policy is None else cycle_policy
        if not isinstance(cycle_policy_, MultigridCyclePolicy):
            raise TypeError("cycle_policy must be a MultigridCyclePolicy.")
        _validate_scaling_properties(properties, cycle_policy_.coarse_correction_scaling)
        if assembly is not None and not isinstance(assembly, SparseAssemblyPolicy):
            raise TypeError("assembly must be a SparseAssemblyPolicy or None.")
        self.transfers = transfers_
        self.smoothers = smoothers_
        self.coarse_solver = coarse_solver
        self.properties = properties_
        self.cycle_policy = cycle_policy_
        self.refresh_mode = mode
        self.pre_smoothing = pre
        self.post_smoothing = post
        self.assembly = assembly
        self._properties_supplied = properties is not None
        self._builder_id = canonical_fingerprint(
            {
                "kind": "galerkin-hierarchy-builder",
                "transfers": [
                    [restriction.operator_id, prolongation.operator_id]
                    for restriction, prolongation in transfers_
                ],
                "smoothers": [_source_identifier(value) for value in smoothers_],
                "coarse_solver": _source_identifier(coarse_solver),
                "properties": _preconditioner_properties_payload(properties_),
                "properties_supplied": properties is not None,
                "refresh_mode": mode,
                "pre_smoothing": pre,
                "post_smoothing": post,
                "cycle": cycle_policy_.cycle_id,
                "assembly": _sparse_assembly_policy_payload(assembly),
            }
        )

    @property
    def builder_id(self) -> str:
        return self._builder_id

    @property
    def default_refresh(self) -> PreconditionerRefreshPolicy:
        return "numeric"

    @property
    def _retains_sparse_products(self) -> bool:
        return self.refresh_mode == "reuse-symbolic-sparse-products"

    def properties_for(
        self,
        setup_operator: AbstractLinearOperator,
        /,
    ) -> PreconditionerProperties:
        operators = _symbolic_galerkin_operators(setup_operator, self.transfers)
        components = tuple(
            _source_properties(source, operator)
            for source, operator in zip(
                (*self.smoothers, self.coarse_solver), operators, strict=True
            )
        )
        if self.cycle_policy.coarse_correction_scaling == "rayleigh-jacobi":
            return _nonstationary_nonlinear_properties()
        return _composition_properties(
            components,
            self.properties if self._properties_supplied else None,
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
        sources = (*self.smoothers, self.coarse_solver)
        scaling = self.cycle_policy.coarse_correction_scaling
        plan = _plan_galerkin_hierarchy(
            setup_operator,
            self.transfers,
            sources,
            materialization,
            role_prefix="galerkin-coarse",
            assembly=self.assembly,
            coarse_correction_scaling=scaling,
        )
        itemsize = _coordinate_dtype(setup_operator.source).itemsize
        dimensions = (
            setup_operator.source.size,
            *(prolongation.source.size for _, prolongation in self.transfers),
        )
        preparation_workspace = max(
            (
                plan.construction_workspace_bytes,
                *(estimate.preparation_workspace_bytes for estimate in plan.estimates),
            )
        )
        cost = PreconditionerCostEstimate(
            component=self.builder_id,
            storage_bytes=(
                _galerkin_stored_state_bytes(
                    self.transfers,
                    plan.operators[1:],
                    plan.sparse_assemblies if self._retains_sparse_products else (),
                )
                + _coarse_scaling_storage_bytes(plan.operators, scaling)
                + sum(estimate.storage_bytes for estimate in plan.estimates)
            ),
            preparation_workspace_bytes=preparation_workspace,
            apply_workspace_bytes_per_rhs=(
                sum(
                    (6 if scaling == "rayleigh-jacobi" else 4) * size * itemsize
                    for size in dimensions[:-1]
                )
                + sum(
                    estimate.apply_workspace_bytes_per_rhs for estimate in plan.estimates
                )
            ),
            setup_matvec_count=(
                sum(estimate.setup_matvec_count for estimate in plan.estimates)
                + plan.scaling_matvec_count
            ),
            accepted=plan.accepted,
            reason=plan.reason,
        )
        content_id = _planned_setup_key(self.builder_id, setup_operator, materialization)
        if not plan.accepted or content_id is None:
            return PlannedPreconditionerSetup(cost)
        # Symbolic product recipes travel only when preparation retains them.
        carried = (
            plan
            if self._retains_sparse_products
            else plan._replace(sparse_assemblies=(None,) * len(self.transfers))
        )
        return PlannedPreconditionerSetup(
            cost, construction=carried, content_id=content_id
        )

    def prepare_hierarchy(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy,
    ) -> MultigridHierarchy:
        return self._prepare_hierarchy(setup_operator, materialization, None)

    def _prepare_hierarchy(
        self,
        setup_operator: AbstractLinearOperator,
        materialization: MaterializationPolicy,
        plan: _GalerkinPlan | None,
        /,
    ) -> MultigridHierarchy:
        self.properties_for(setup_operator)
        decisions = tuple(
            f"level-{index}:builder-transfers-used;coarse-values-recomputed"
            for index in range(len(self.transfers))
        )
        return _prepare_galerkin_hierarchy(
            setup_operator,
            self.transfers,
            self.smoothers,
            self.coarse_solver,
            materialization=materialization,
            supplied_properties=(self.properties if self._properties_supplied else None),
            pre_smoothing=self.pre_smoothing,
            post_smoothing=self.post_smoothing,
            builder_id=self.builder_id,
            assembly=self.assembly,
            retain_sparse_assemblies=self._retains_sparse_products,
            reuse_decisions=decisions,
            plan=plan,
            coarse_correction_scaling=self.cycle_policy.coarse_correction_scaling,
        )

    def prepare(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy,
    ) -> AbstractPreconditioner:
        return MultigridPreconditioner(
            self.prepare_hierarchy(setup_operator, materialization=materialization),
            cycle_policy=self.cycle_policy,
        )

    def prepare_planned(
        self,
        planned: PlannedPreconditionerSetup,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy,
    ) -> AbstractPreconditioner:
        construction = planned.construction_for(
            _planned_setup_key(self.builder_id, setup_operator, materialization)
        )
        return MultigridPreconditioner(
            self._prepare_hierarchy(
                setup_operator,
                materialization,
                construction if isinstance(construction, _GalerkinPlan) else None,
            ),
            cycle_policy=self.cycle_policy,
        )

    def refresh(
        self,
        preconditioner: AbstractPreconditioner,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy,
    ) -> AbstractPreconditioner:
        if not isinstance(preconditioner, MultigridPreconditioner):
            raise TypeError("Galerkin refresh requires a MultigridPreconditioner.")
        self.properties_for(setup_operator)
        old = preconditioner.hierarchy
        fine_pattern = _operator_pattern_fingerprint(setup_operator)
        old_patterns = old.diagnostics.operator_pattern_fingerprints
        pattern_matches = bool(old_patterns) and old_patterns[0] == fine_pattern
        expected_transfer_ids = tuple(
            (restriction.operator_id, prolongation.operator_id)
            for restriction, prolongation in self.transfers
        )
        dependencies_match = (
            old.diagnostics.transfer_ids == expected_transfer_ids
            and len(old.levels) == len(self.transfers) + 1
        )
        reuse_requested = self.refresh_mode in (
            "reuse-transfers",
            "reuse-symbolic-sparse-products",
        )
        reuse = reuse_requested and pattern_matches and dependencies_match
        if reuse:
            old_transfers = tuple(
                (level.restriction, level.prolongation) for level in old.levels[:-1]
            )
            reuse = all(
                restriction is not None and prolongation is not None
                for restriction, prolongation in old_transfers
            )
        if reuse:
            concrete_transfers = tuple(
                (restriction, prolongation)
                for restriction, prolongation in old_transfers
                if restriction is not None and prolongation is not None
            )
            previous_sparse_assemblies = (
                old.sparse_assemblies
                if self.refresh_mode == "reuse-symbolic-sparse-products"
                else ()
            )
            decisions = tuple(
                (
                    f"level-{index}:transfers-reused;sparse-route-reused;coarse-values-refreshed"
                    if (
                        previous_sparse_assemblies
                        and previous_sparse_assemblies[index] is not None
                    )
                    else f"level-{index}:transfers-reused;coarse-values-recomputed"
                )
                for index in range(len(concrete_transfers))
            )
        else:
            concrete_transfers = self.transfers
            previous_sparse_assemblies = ()
            if reuse_requested and not pattern_matches:
                invalidation = "reuse-invalidated-pattern-change;"
            elif reuse_requested and not dependencies_match:
                invalidation = "reuse-invalidated-transfer-dependency-change;"
            else:
                invalidation = ""
            decisions = tuple(
                f"level-{index}:{invalidation}builder-transfers-used;coarse-values-recomputed"
                for index in range(len(concrete_transfers))
            )
        hierarchy = _prepare_galerkin_hierarchy(
            setup_operator,
            concrete_transfers,
            self.smoothers,
            self.coarse_solver,
            materialization=materialization,
            supplied_properties=(self.properties if self._properties_supplied else None),
            pre_smoothing=self.pre_smoothing,
            post_smoothing=self.post_smoothing,
            builder_id=self.builder_id,
            assembly=self.assembly,
            retain_sparse_assemblies=self._retains_sparse_products,
            reuse_decisions=decisions,
            previous_sparse_assemblies=previous_sparse_assemblies,
            previous_levels=(
                old.levels
                if (
                    reuse
                    and old.diagnostics.reuse_dependency_fingerprint == self.builder_id
                )
                else ()
            ),
            # Reused transfers over an unchanged fine pattern fix every level
            # pattern, so the accepted level costs stand and only values flow.
            estimate_levels=not reuse,
            previous_workspace_bytes=(
                old.diagnostics.setup_workspace_bytes if reuse else 0
            ),
            coarse_correction_scaling=self.cycle_policy.coarse_correction_scaling,
        )
        return MultigridPreconditioner(hierarchy, cycle_policy=self.cycle_policy)


class SmoothedAggregationPolicy(StrictModule):
    """Deterministic coarsening, tentative-basis, and stopping controls.

    Coarsening is Vaněk–Mandel–Brezina smoothed aggregation. A connection is
    strong when ``|a_ij| >= theta_l sqrt(|a_ii a_jj|)``, symmetrized; the
    threshold is ``strength_threshold`` on the finest level and halves on each
    coarser level (``theta_l = strength_threshold 2^-l``), because Galerkin
    smoothing spreads coarse stencils. Aggregation runs three deterministic
    passes in index order: roots whose closed strong neighbourhood is entirely
    free, attachment of the remaining nodes to their most strongly connected
    first-pass aggregate, and new aggregates from what is left. Nodes without
    any strong connection (for example decoupled Dirichlet rows) stay
    unaggregated, recorded as ``-1``, and are left to the smoother.

    Each smoothing step applies ``P <- (I - omega/rho D^-1 A) P`` with
    ``omega = prolongation_damping`` and ``rho`` a deterministic Arnoldi
    estimate of the spectral radius of ``D^-1 A``; the estimates are retained
    as setup evidence.
    """

    strength_threshold: float = eqx.field(static=True)
    max_levels: int = eqx.field(static=True)
    minimum_coarse_size: int = eqx.field(static=True)
    prolongation_smoothing_steps: int = eqx.field(static=True)
    prolongation_damping: float = eqx.field(static=True)
    candidate_rank_tolerance: float | None = eqx.field(static=True)
    pre_smoothing: int = eqx.field(static=True)
    post_smoothing: int = eqx.field(static=True)
    maximum_grid_complexity: float | None = eqx.field(static=True)
    maximum_operator_complexity: float | None = eqx.field(static=True)
    maximum_level_storage_bytes: int | None = eqx.field(static=True)
    maximum_compatible_relaxation_factor: float | None = eqx.field(static=True)
    block_size: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        strength_threshold: float = 0.08,
        max_levels: int = 10,
        minimum_coarse_size: int = 8,
        prolongation_smoothing_steps: int = 1,
        prolongation_damping: float = 4.0 / 3.0,
        candidate_rank_tolerance: float | None = None,
        pre_smoothing: int = 1,
        post_smoothing: int = 1,
        maximum_grid_complexity: float | None = None,
        maximum_operator_complexity: float | None = None,
        maximum_level_storage_bytes: int | None = None,
        maximum_compatible_relaxation_factor: float | None = None,
        block_size: int = 1,
    ) -> None:
        threshold = float(strength_threshold)
        levels = int(max_levels)
        coarse_size = int(minimum_coarse_size)
        steps = int(prolongation_smoothing_steps)
        damping = float(prolongation_damping)
        rank_tolerance = (
            None if candidate_rank_tolerance is None else float(candidate_rank_tolerance)
        )
        pre, post = int(pre_smoothing), int(post_smoothing)
        grid_limit = (
            None if maximum_grid_complexity is None else float(maximum_grid_complexity)
        )
        operator_limit = (
            None
            if maximum_operator_complexity is None
            else float(maximum_operator_complexity)
        )
        level_byte_limit = (
            None
            if maximum_level_storage_bytes is None
            else int(maximum_level_storage_bytes)
        )
        relaxation_limit = (
            None
            if maximum_compatible_relaxation_factor is None
            else float(maximum_compatible_relaxation_factor)
        )
        if not np.isfinite(threshold) or threshold < 0.0 or threshold > 1.0:
            raise ValueError("strength_threshold must lie in [0, 1].")
        if levels < 2:
            raise ValueError("max_levels must be at least two.")
        if coarse_size < 1:
            raise ValueError("minimum_coarse_size must be positive.")
        if steps < 0:
            raise ValueError("prolongation_smoothing_steps must be nonnegative.")
        if not np.isfinite(damping) or damping <= 0.0:
            raise ValueError("prolongation_damping must be finite and positive.")
        if rank_tolerance is not None and (
            not np.isfinite(rank_tolerance) or rank_tolerance <= 0.0
        ):
            raise ValueError(
                "candidate_rank_tolerance must be finite and positive when supplied."
            )
        if pre < 0 or post < 0:
            raise ValueError("Smoothing counts must be nonnegative.")
        if grid_limit is not None and (not np.isfinite(grid_limit) or grid_limit < 1.0):
            raise ValueError("maximum_grid_complexity must be finite and at least one.")
        if operator_limit is not None and (
            not np.isfinite(operator_limit) or operator_limit < 1.0
        ):
            raise ValueError(
                "maximum_operator_complexity must be finite and at least one."
            )
        if level_byte_limit is not None and level_byte_limit < 1:
            raise ValueError("maximum_level_storage_bytes must be positive.")
        if relaxation_limit is not None and (
            not np.isfinite(relaxation_limit) or relaxation_limit < 0.0
        ):
            raise ValueError(
                "maximum_compatible_relaxation_factor must be finite and nonnegative."
            )
        if isinstance(block_size, bool) or not isinstance(block_size, int):
            raise TypeError("block_size must be an integer.")
        if block_size < 1:
            raise ValueError("block_size must be positive.")
        self.strength_threshold = threshold
        self.max_levels = levels
        self.minimum_coarse_size = coarse_size
        self.prolongation_smoothing_steps = steps
        self.prolongation_damping = damping
        self.candidate_rank_tolerance = rank_tolerance
        self.pre_smoothing = pre
        self.post_smoothing = post
        self.maximum_grid_complexity = grid_limit
        self.maximum_operator_complexity = operator_limit
        self.maximum_level_storage_bytes = level_byte_limit
        self.maximum_compatible_relaxation_factor = relaxation_limit
        self.block_size = block_size


class SmoothedAggregationHierarchyBuilder(AbstractPreconditionerBuilder):
    """Host-setup deterministic smoothed aggregation for explicit operators.

    ``assembly`` bounds every exact sparse Galerkin product, as for
    :class:`GalerkinHierarchyBuilder`.
    """

    policy: SmoothedAggregationPolicy = fixed_field()
    smoother: PreconditionerSource
    coarse_solver: PreconditionerSource
    near_nullspaces: tuple[LinearSubspace, ...] = fixed_field()
    properties: PreconditionerProperties = fixed_field()
    cycle_policy: MultigridCyclePolicy = fixed_field()
    refresh_mode: MultigridRefreshMode = eqx.field(static=True)
    assembly: SparseAssemblyPolicy | None
    _properties_supplied: bool = eqx.field(static=True)
    _builder_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        policy: SmoothedAggregationPolicy,
        smoother: PreconditionerSource,
        coarse_solver: PreconditionerSource,
        /,
        *,
        near_nullspaces: tuple[LinearSubspace, ...] = (),
        properties: PreconditionerProperties | None = None,
        cycle_policy: MultigridCyclePolicy | None = None,
        refresh_mode: MultigridRefreshMode = "rebuild-all",
        assembly: SparseAssemblyPolicy | None = None,
    ) -> None:
        _validate_preconditioner_source(smoother)
        _validate_preconditioner_source(coarse_solver)
        near_nullspaces_ = tuple(near_nullspaces)
        if not all(
            isinstance(candidate, LinearSubspace) for candidate in near_nullspaces_
        ):
            raise TypeError("near_nullspaces must contain LinearSubspace values.")
        properties_ = PreconditionerProperties() if properties is None else properties
        if not isinstance(properties_, PreconditionerProperties):
            raise TypeError("properties must be PreconditionerProperties.")
        cycle_policy_ = MultigridCyclePolicy() if cycle_policy is None else cycle_policy
        if not isinstance(cycle_policy_, MultigridCyclePolicy):
            raise TypeError("cycle_policy must be a MultigridCyclePolicy.")
        _validate_scaling_properties(properties, cycle_policy_.coarse_correction_scaling)
        if assembly is not None and not isinstance(assembly, SparseAssemblyPolicy):
            raise TypeError("assembly must be a SparseAssemblyPolicy or None.")
        mode = _refresh_mode(refresh_mode)
        self.policy = policy
        self.smoother = smoother
        self.coarse_solver = coarse_solver
        self.near_nullspaces = near_nullspaces_
        self.properties = properties_
        self.cycle_policy = cycle_policy_
        self.refresh_mode = mode
        self.assembly = assembly
        self._properties_supplied = properties is not None
        policy_payload: dict[str, Any] = {
            "strength_threshold": policy.strength_threshold,
            "max_levels": policy.max_levels,
            "minimum_coarse_size": policy.minimum_coarse_size,
            "prolongation_smoothing_steps": (policy.prolongation_smoothing_steps),
            "prolongation_damping": policy.prolongation_damping,
            "candidate_rank_tolerance": policy.candidate_rank_tolerance,
            "pre_smoothing": policy.pre_smoothing,
            "post_smoothing": policy.post_smoothing,
            "maximum_grid_complexity": policy.maximum_grid_complexity,
            "maximum_operator_complexity": policy.maximum_operator_complexity,
            "maximum_level_storage_bytes": (policy.maximum_level_storage_bytes),
            "maximum_compatible_relaxation_factor": (
                policy.maximum_compatible_relaxation_factor
            ),
        }
        if policy.block_size != 1:
            policy_payload["block_size"] = policy.block_size
        self._builder_id = canonical_fingerprint(
            {
                "kind": "smoothed-aggregation-hierarchy-builder",
                "policy": policy_payload,
                "smoother": _source_identifier(smoother),
                "coarse_solver": _source_identifier(coarse_solver),
                "near_nullspaces": [
                    {
                        "id": candidate.subspace_id,
                        "basis": array_tree_fingerprint(candidate.basis),
                        "dimension": int(np.asarray(candidate.dimension)),
                    }
                    for candidate in near_nullspaces_
                ],
                "properties": _preconditioner_properties_payload(properties_),
                "properties_supplied": properties is not None,
                "refresh_mode": mode,
                "cycle": cycle_policy_.cycle_id,
                "assembly": _sparse_assembly_policy_payload(assembly),
            }
        )

    @property
    def builder_id(self) -> str:
        return self._builder_id

    @property
    def default_refresh(self) -> PreconditionerRefreshPolicy:
        return "numeric"

    def properties_for(
        self,
        setup_operator: AbstractLinearOperator,
        /,
    ) -> PreconditionerProperties:
        _validate_sa_operator(
            setup_operator,
            self.near_nullspaces,
        )
        components = (
            _source_properties(self.smoother, setup_operator),
            _source_properties(self.coarse_solver, setup_operator),
        )
        if self.cycle_policy.coarse_correction_scaling == "rayleigh-jacobi":
            return _nonstationary_nonlinear_properties()
        return _composition_properties(
            components,
            self.properties if self._properties_supplied else None,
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
        _validate_endomorphism(setup_operator)
        if materialization is not None and not isinstance(
            materialization, MaterializationPolicy
        ):
            raise TypeError("materialization must be a MaterializationPolicy or None.")
        explicit = isinstance(
            setup_operator, (DenseLinearOperator, AbstractSparseLinearOperator)
        ) or _is_scaled_sparse_operator(setup_operator)
        semantic_candidates = isinstance(setup_operator.source, ArraySpace) or bool(
            self.near_nullspaces
        )
        candidate_space_matches = all(
            candidate.space.compatible(setup_operator.source)
            for candidate in self.near_nullspaces
        )
        if isinstance(setup_operator, AbstractSparseLinearOperator):
            storage = setup_operator.sparse_storage()
            canonical_sparse = storage.canonical and storage.sorted_indices
        else:
            canonical_sparse = True
        coarsening_allowed = setup_operator.source.size > self.policy.minimum_coarse_size
        if (
            not explicit
            or not semantic_candidates
            or not candidate_space_matches
            or not canonical_sparse
            or not coarsening_allowed
        ):
            return PlannedPreconditionerSetup(
                PreconditionerCostEstimate(
                    component=self.builder_id,
                    accepted=False,
                    reason=(
                        "smoothed aggregation requires an explicit dense/canonical-CSR "
                        "operator, matching explicit candidates for semantic spaces, "
                        "and a fine dimension above minimum_coarse_size"
                    ),
                )
            )
        reuse = _smoothed_aggregation_reuse(self, setup_operator, None)
        try:
            levels = _build_smoothed_aggregation_levels(
                self,
                setup_operator,
                materialization,
                invalidation=reuse.invalidation,
            )
        except LinearCapabilityError as error:
            # A refused construction is this estimate's declared rejection.
            return PlannedPreconditionerSetup(
                PreconditionerCostEstimate(
                    component=self.builder_id,
                    accepted=False,
                    reason=str(error),
                )
            )
        cost = _smoothed_aggregation_cost(self, setup_operator, levels)
        content_id = _planned_setup_key(self.builder_id, setup_operator, materialization)
        if content_id is None:
            return PlannedPreconditionerSetup(cost)
        return PlannedPreconditionerSetup(
            cost, construction=levels, content_id=content_id
        )

    def prepare_hierarchy(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy,
    ) -> MultigridHierarchy:
        self.properties_for(setup_operator)
        return self._prepare_hierarchy(
            setup_operator,
            materialization=materialization,
            old_hierarchy=None,
        )

    def prepare(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy,
    ) -> AbstractPreconditioner:
        return MultigridPreconditioner(
            self.prepare_hierarchy(setup_operator, materialization=materialization),
            cycle_policy=self.cycle_policy,
        )

    def prepare_planned(
        self,
        planned: PlannedPreconditionerSetup,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy,
    ) -> AbstractPreconditioner:
        self.properties_for(setup_operator)
        construction = planned.construction_for(
            _planned_setup_key(self.builder_id, setup_operator, materialization)
        )
        return MultigridPreconditioner(
            self._prepare_hierarchy(
                setup_operator,
                materialization=materialization,
                old_hierarchy=None,
                planned_levels=(
                    construction
                    if isinstance(construction, _SmoothedAggregationLevels)
                    else None
                ),
            ),
            cycle_policy=self.cycle_policy,
        )

    def refresh(
        self,
        preconditioner: AbstractPreconditioner,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy,
    ) -> AbstractPreconditioner:
        if not isinstance(preconditioner, MultigridPreconditioner):
            raise TypeError(
                "Smoothed-aggregation refresh requires a MultigridPreconditioner."
            )
        self.properties_for(setup_operator)
        hierarchy = self._prepare_hierarchy(
            setup_operator,
            materialization=materialization,
            old_hierarchy=preconditioner.hierarchy,
        )
        return MultigridPreconditioner(hierarchy, cycle_policy=self.cycle_policy)

    def _prepare_hierarchy(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy,
        old_hierarchy: MultigridHierarchy | None,
        planned_levels: _SmoothedAggregationLevels | None = None,
    ) -> MultigridHierarchy:
        reuse = _smoothed_aggregation_reuse(self, setup_operator, old_hierarchy)
        levels = planned_levels
        discarded: tuple[str, ...] = ()
        if reuse.mode in ("reuse-transfers", "reuse-symbolic-sparse-products"):
            refreshed = _refresh_smoothed_aggregation_levels(
                self, setup_operator, materialization, reuse
            )
            if isinstance(refreshed, _SmoothedAggregationLevels):
                levels = refreshed
            else:
                discarded = refreshed
                reuse = _SmoothedAggregationReuse(
                    "rebuild-all", "reuse-invalidated-dependent-pattern-change;"
                )
        if levels is None:
            levels = _build_smoothed_aggregation_levels(
                self,
                setup_operator,
                materialization,
                reused_assignments=(
                    reuse.assignments if reuse.mode == "reuse-aggregates" else ()
                ),
                reused_patterns=reuse.patterns,
                invalidation=reuse.invalidation,
                prior_decisions=discarded,
            )
        reusable_levels = (
            old_hierarchy is not None
            and self.refresh_mode != "rebuild-all"
            and tuple(_operator_pattern_fingerprint(value) for value in levels.operators)
            == old_hierarchy.diagnostics.operator_pattern_fingerprints
        )
        return _prepare_levels_from_operators(
            levels.operators,
            levels.transfers,
            (self.smoother,) * len(levels.transfers),
            self.coarse_solver,
            materialization=materialization,
            supplied_properties=(self.properties if self._properties_supplied else None),
            pre_smoothing=self.policy.pre_smoothing,
            post_smoothing=self.policy.post_smoothing,
            builder_id=self.builder_id,
            construction_modes=levels.construction_modes,
            reuse_decisions=levels.decisions,
            setup_workspace_bytes=levels.workspace_bytes,
            aggregate_assignments=levels.assignments,
            sparse_assemblies=levels.sparse_assemblies,
            estimates=levels.estimates,
            compatible_relaxation_factors=levels.relaxation_factors,
            aggregate_candidate_ranks=levels.candidate_ranks,
            prolongation_spectral_radii=levels.spectral_radii,
            previous_levels=(
                old_hierarchy.levels
                if old_hierarchy is not None and reusable_levels
                else ()
            ),
            coarse_correction_scaling=self.cycle_policy.coarse_correction_scaling,
        )


class _SmoothedAggregationReuse(NamedTuple):
    mode: MultigridRefreshMode
    invalidation: str
    patterns: tuple[str, ...] = ()
    assignments: tuple[tuple[int, ...], ...] = ()
    transfers: tuple[tuple[AbstractLinearOperator, AbstractLinearOperator], ...] = ()
    sparse_assemblies: tuple[PreparedSparseAssembly | None, ...] = ()
    relaxation_factors: tuple[float, ...] = ()
    candidate_ranks: tuple[tuple[int, ...], ...] = ()
    spectral_radii: tuple[float, ...] = ()
    workspace_bytes: int = 0


def _smoothed_aggregation_reuse(
    builder: SmoothedAggregationHierarchyBuilder,
    setup_operator: AbstractLinearOperator,
    old_hierarchy: MultigridHierarchy | None,
    /,
) -> _SmoothedAggregationReuse:
    """Resolve which prepared dependencies the requested refresh may reuse."""
    requested = builder.refresh_mode
    if requested == "rebuild-all":
        return _SmoothedAggregationReuse(requested, "")
    if old_hierarchy is None:
        return _SmoothedAggregationReuse(
            "rebuild-all", "initial-prepare-no-reusable-state;"
        )
    diagnostics = old_hierarchy.diagnostics
    if diagnostics.reuse_dependency_fingerprint != builder.builder_id:
        return _SmoothedAggregationReuse(
            "rebuild-all", "reuse-invalidated-builder-dependency-change;"
        )
    patterns = diagnostics.operator_pattern_fingerprints
    if not patterns or patterns[0] != _operator_pattern_fingerprint(setup_operator):
        return _SmoothedAggregationReuse(
            "rebuild-all", "reuse-invalidated-pattern-change;"
        )
    assignments = diagnostics.aggregate_assignments
    if requested == "reuse-aggregates":
        if not assignments:
            return _SmoothedAggregationReuse(
                "rebuild-all", "reuse-invalidated-missing-aggregate-state;"
            )
        return _SmoothedAggregationReuse(
            requested, "", patterns=patterns, assignments=assignments
        )
    transfers = tuple(
        (level.restriction, level.prolongation)
        for level in old_hierarchy.levels[:-1]
        if level.restriction is not None and level.prolongation is not None
    )
    if (
        len(transfers) != len(old_hierarchy.levels) - 1
        or len(assignments) != len(transfers)
        or len(patterns) != len(transfers) + 1
    ):
        return _SmoothedAggregationReuse(
            "rebuild-all", "reuse-invalidated-missing-transfer-dependencies;"
        )
    return _SmoothedAggregationReuse(
        requested,
        "",
        patterns=patterns,
        assignments=assignments,
        transfers=transfers,
        sparse_assemblies=old_hierarchy.sparse_assemblies,
        relaxation_factors=diagnostics.compatible_relaxation_factors,
        candidate_ranks=diagnostics.aggregate_candidate_ranks,
        spectral_radii=diagnostics.prolongation_spectral_radii,
        workspace_bytes=diagnostics.setup_workspace_bytes,
    )


def _refresh_smoothed_aggregation_levels(
    builder: SmoothedAggregationHierarchyBuilder,
    setup_operator: AbstractLinearOperator,
    materialization: MaterializationPolicy,
    reuse: _SmoothedAggregationReuse,
    /,
) -> _SmoothedAggregationLevels | tuple[str, ...]:
    """Recompute coarse values over reused transfers without host value reads.

    Patterns are static, so the accepted level costs are unchanged and are not
    re-estimated; only values flow, which keeps this route traceable. A
    dependent pattern change returns the discarded decisions for a rebuild.
    """
    symbolic = reuse.mode == "reuse-symbolic-sparse-products"
    operators: list[AbstractLinearOperator] = [setup_operator]
    modes: list[str] = []
    assemblies: list[PreparedSparseAssembly | None] = []
    decisions: list[str] = []
    workspace = reuse.workspace_bytes
    final = len(reuse.transfers) - 1
    for index, (restriction, prolongation) in enumerate(reuse.transfers):
        current = operators[-1]
        _validate_transfer_pair(current, restriction, prolongation, index)
        previous = reuse.sparse_assemblies[index] if symbolic else None
        if previous is None:
            construction = _construct_galerkin_operator(
                current,
                restriction,
                prolongation,
                materialization,
                role=f"sa-coarse-{index}",
                assembly=builder.assembly,
                resident_operators=(
                    *operators,
                    *(value for pair in reuse.transfers[: index + 1] for value in pair),
                ),
                allow_matrix_free=index == final,
            )
            if construction.mode == "matrix-free-composition" and index != final:
                raise LinearCapabilityError(
                    "Generated Galerkin setup requires an explicit coarse operator "
                    f"before the next setup level: {construction.fallback_reason}"
                )
            product = "coarse-values-recomputed"
        else:
            construction = _refresh_galerkin_operator(
                current, restriction, prolongation, previous
            )
            product = "sparse-route-reused;coarse-values-refreshed"
        operators.append(construction.operator)
        rejection = _hierarchy_limit_rejection(builder.policy, operators)
        if rejection is not None:
            raise LinearCapabilityError(rejection)
        modes.append(construction.mode)
        assemblies.append(construction.sparse_assembly if symbolic else None)
        decisions.append(
            f"level-{index}:{reuse.invalidation}aggregates-reused;transfers-reused;{product}"
        )
        workspace = max(workspace, construction.workspace_bytes)
    if tuple(_operator_pattern_fingerprint(value) for value in operators) != (
        reuse.patterns
    ):
        return (*decisions, "reuse-transfers:discarded-after-dependent-pattern-change")
    return _SmoothedAggregationLevels(
        operators=tuple(operators),
        transfers=reuse.transfers,
        assignments=reuse.assignments,
        candidate_ranks=reuse.candidate_ranks,
        relaxation_factors=reuse.relaxation_factors,
        spectral_radii=reuse.spectral_radii,
        construction_modes=tuple(modes),
        sparse_assemblies=tuple(assemblies),
        estimates=None,
        decisions=(*decisions, "stop:reused-transfer-depth"),
        workspace_bytes=workspace,
        stop_reason="reused-transfer-depth",
        fallback_reasons=(),
    )


class _SmoothedAggregationLevels(NamedTuple):
    operators: tuple[AbstractLinearOperator, ...]
    transfers: tuple[tuple[AbstractLinearOperator, AbstractLinearOperator], ...]
    assignments: tuple[tuple[int, ...], ...]
    candidate_ranks: tuple[tuple[int, ...], ...]
    relaxation_factors: tuple[float, ...]
    spectral_radii: tuple[float, ...]
    construction_modes: tuple[str, ...]
    sparse_assemblies: tuple[PreparedSparseAssembly | None, ...]
    estimates: tuple[PreconditionerCostEstimate, ...] | None
    decisions: tuple[str, ...]
    workspace_bytes: int
    stop_reason: str
    fallback_reasons: tuple[str, ...]


class _SmoothedTransition(NamedTuple):
    restriction: AbstractLinearOperator
    prolongation: AbstractLinearOperator
    spectral_radius: float
    relaxation_factor: float
    workspace_bytes: int


def _build_smoothed_aggregation_levels(
    builder: SmoothedAggregationHierarchyBuilder,
    setup_operator: AbstractLinearOperator,
    materialization: MaterializationPolicy | None,
    /,
    *,
    reused_assignments: tuple[tuple[int, ...], ...] = (),
    reused_patterns: tuple[str, ...] = (),
    invalidation: str = "",
    prior_decisions: tuple[str, ...] = (),
) -> _SmoothedAggregationLevels:
    """Construct every level once from host values; every refusal raises.

    Costing and preparation share this one construction. Nonempty
    ``reused_assignments`` reuse aggregates level by level while the level
    pattern still matches ``reused_patterns``.
    """
    policy = builder.policy
    rejection = _hierarchy_limit_rejection(policy, [setup_operator])
    if rejection is not None:
        raise LinearCapabilityError(rejection)
    reuse_aggregates = bool(reused_assignments)
    retain_products = builder.refresh_mode == "reuse-symbolic-sparse-products"
    current_operator = setup_operator
    current_matrix = _explicit_host_matrix(setup_operator, builder.assembly)
    current_candidates = _initial_candidates(
        setup_operator.source, builder.near_nullspaces
    )
    operators: list[AbstractLinearOperator] = [setup_operator]
    transfers: list[tuple[AbstractLinearOperator, AbstractLinearOperator]] = []
    assignments: list[tuple[int, ...]] = []
    candidate_ranks: list[tuple[int, ...]] = []
    relaxation_factors: list[float] = []
    spectral_radii: list[float] = []
    modes: list[str] = []
    assemblies: list[PreparedSparseAssembly | None] = []
    fallback_reasons: list[str] = []
    decisions = list(prior_decisions)
    workspace = max(_csr_bytes(current_matrix), current_candidates.nbytes)
    stop_reason = "maximum-levels"
    transition_limit = policy.max_levels - 1
    for index in range(transition_limit):
        dimension = current_operator.source.size
        if dimension <= policy.minimum_coarse_size:
            stop_reason = "minimum-coarse-size"
            break
        if reuse_aggregates and index >= len(reused_assignments):
            stop_reason = "reused-aggregate-depth"
            break
        if reuse_aggregates and (
            index >= len(reused_patterns)
            or _operator_pattern_fingerprint(current_operator) != reused_patterns[index]
        ):
            reuse_aggregates = False
            invalidation = f"reuse-invalidated-level-{index}-pattern-change;"
        if reuse_aggregates:
            aggregate = np.asarray(reused_assignments[index], dtype=np.int64)
            _validate_aggregate_assignment(aggregate, dimension)
            aggregate_workspace = aggregate.nbytes
            aggregate_decision = "aggregates-reused"
        else:
            aggregate, aggregate_workspace = _compute_level_aggregates(
                current_matrix,
                policy.strength_threshold * 0.5**index,
                index,
                policy.block_size,
                candidate_ranks[-1] if candidate_ranks else None,
            )
            aggregate_decision = "aggregates-rebuilt"
        aggregate_count = int(aggregate.max()) + 1
        if aggregate_count == 0 or aggregate_count >= dimension:
            stop_reason = "no-coarsening"
            break
        tentative, coarse_candidates, ranks = _tentative_prolongator(
            aggregate,
            current_candidates,
            policy.candidate_rank_tolerance,
        )
        if tentative.shape[1] <= 0 or tentative.shape[1] >= dimension:
            stop_reason = "rank-revealing-no-coarsening"
            break
        transition = _smoothed_aggregation_transition(
            builder,
            current_operator,
            current_matrix,
            tentative,
            aggregate,
            ranks,
            index,
            materialization,
        )
        terminal = (
            transition.prolongation.source.size <= policy.minimum_coarse_size
            or index == transition_limit - 1
        )
        construction = _construct_galerkin_operator(
            current_operator,
            transition.restriction,
            transition.prolongation,
            materialization,
            role=f"sa-coarse-{index}",
            assembly=builder.assembly,
            resident_operators=(
                *operators,
                *(value for pair in transfers for value in pair),
                transition.restriction,
                transition.prolongation,
            ),
            allow_matrix_free=terminal,
        )
        if construction.mode == "matrix-free-composition" and not terminal:
            raise LinearCapabilityError(
                f"level-{index} requires an explicit coarse operator for the next "
                f"strength/aggregate setup: {construction.fallback_reason}"
            )
        operators.append(construction.operator)
        rejection = _hierarchy_limit_rejection(policy, operators)
        if rejection is not None:
            raise LinearCapabilityError(rejection)
        transfers.append((transition.restriction, transition.prolongation))
        assignments.append(tuple(aggregate.tolist()))
        candidate_ranks.append(tuple(ranks))
        relaxation_factors.append(transition.relaxation_factor)
        spectral_radii.append(transition.spectral_radius)
        modes.append(construction.mode)
        # Symbolic product recipes are preconditioner state only when the
        # builder refreshes through them; otherwise they are setup workspace.
        assemblies.append(construction.sparse_assembly if retain_products else None)
        if construction.fallback_reason is not None:
            fallback_reasons.append(f"level-{index}:{construction.fallback_reason}")
        decisions.append(
            f"level-{index}:{invalidation}{aggregate_decision};transfers-rebuilt;coarse-values-recomputed"
        )
        workspace = max(
            workspace,
            aggregate_workspace,
            transition.workspace_bytes,
            current_candidates.nbytes + coarse_candidates.nbytes,
            construction.workspace_bytes,
        )
        current_operator = construction.operator
        if terminal:
            stop_reason = (
                "minimum-coarse-size"
                if current_operator.source.size <= policy.minimum_coarse_size
                else "maximum-levels"
            )
            break
        current_matrix = _explicit_host_matrix(current_operator)
        current_candidates = coarse_candidates
    if len(operators) == 1:
        raise LinearCapabilityError(
            "Smoothed aggregation could not produce a smaller coarse level under "
            f"the configured stopping policy (stop:{stop_reason})."
        )
    estimates = _smoothed_aggregation_estimates(
        builder, tuple(operators), tuple(modes), materialization, stop_reason
    )
    decisions.append(f"stop:{stop_reason}")
    return _SmoothedAggregationLevels(
        operators=tuple(operators),
        transfers=tuple(transfers),
        assignments=tuple(assignments),
        candidate_ranks=tuple(candidate_ranks),
        relaxation_factors=tuple(relaxation_factors),
        spectral_radii=tuple(spectral_radii),
        construction_modes=tuple(modes),
        sparse_assemblies=tuple(assemblies),
        estimates=estimates,
        decisions=tuple(decisions),
        workspace_bytes=workspace,
        stop_reason=stop_reason,
        fallback_reasons=tuple(fallback_reasons),
    )


def _smoothed_aggregation_transition(
    builder: SmoothedAggregationHierarchyBuilder,
    operator: AbstractLinearOperator,
    matrix: sp.csr_matrix,
    tentative: sp.csr_matrix,
    aggregate: np.ndarray,
    ranks: tuple[int, ...],
    index: int,
    materialization: MaterializationPolicy | None,
    /,
) -> _SmoothedTransition:
    """Smooth one tentative prolongator with its spectral-radius evidence."""
    policy = builder.policy
    diagonal = matrix.diagonal()
    if np.any(~np.isfinite(diagonal)) or np.any(diagonal == 0):
        raise LinearCapabilityError(
            f"Level {index} smoothed aggregation requires finite nonzero diagonal entries."
        )
    spectral_radius = _smoothing_spectral_radius(matrix)
    weight = policy.prolongation_damping / spectral_radius
    relaxation_factor = _compatible_relaxation_factor(matrix, tentative, weight=weight)
    relaxation_limit = policy.maximum_compatible_relaxation_factor
    if relaxation_limit is not None and relaxation_factor > relaxation_limit:
        raise LinearCapabilityError(
            f"Level {index} compatible-relaxation factor {relaxation_factor:.6g} "
            f"exceeds limit {relaxation_limit:.6g}."
        )
    prolongator = _smooth_prolongator(
        matrix,
        tentative,
        steps=policy.prolongation_smoothing_steps,
        weight=weight,
    )
    identity = {
        "builder": builder.builder_id,
        "fine_space": operator.source.space_id,
        "aggregate": aggregate.tolist(),
        "ranks": list(ranks),
    }
    coarse_space = ArraySpace(
        (prolongator.shape[1],),
        dtype=_coordinate_dtype(operator.source),
        space_id=canonical_fingerprint(
            {"kind": "sa-coarse-space", **identity, "level": index + 1}
        ),
    )
    restriction, prolongation, transfer_workspace = _pairing_aware_transfers(
        prolongator,
        coarse_space,
        operator.source,
        materialization,
        transfer_id_payload={**identity, "level": index},
        level=index,
    )
    return _SmoothedTransition(
        restriction,
        prolongation,
        spectral_radius,
        relaxation_factor,
        max(transfer_workspace, _csr_bytes(tentative), _csr_bytes(prolongator)),
    )


def _smoothed_aggregation_estimates(
    builder: SmoothedAggregationHierarchyBuilder,
    operators: tuple[AbstractLinearOperator, ...],
    modes: tuple[str, ...],
    materialization: MaterializationPolicy | None,
    stop_reason: str,
    /,
) -> tuple[PreconditionerCostEstimate, ...]:
    estimates: list[PreconditionerCostEstimate] = []
    for index, operator in enumerate(operators):
        coarse = index == len(operators) - 1
        source = builder.coarse_solver if coarse else builder.smoother
        role = "coarse solver" if coarse else "smoother"
        route = "input-operator" if index == 0 else modes[index - 1]
        if isinstance(source, AbstractPreconditioner) and not (
            source.space.compatible(operator.source)
        ):
            raise LinearCapabilityError(
                f"level-{index} {role} on {route} requires a supplied action on "
                "the generated level space"
            )
        estimate = _source_cost(source, operator, materialization=materialization)
        if not estimate.accepted:
            raise LinearCapabilityError(
                f"level-{index} {role} on {route} rejected setup: "
                f"{estimate.reason}; stop:{stop_reason}"
            )
        estimates.append(estimate)
    return tuple(estimates)


def _smoothed_aggregation_cost(
    builder: SmoothedAggregationHierarchyBuilder,
    setup_operator: AbstractLinearOperator,
    levels: _SmoothedAggregationLevels,
    /,
) -> PreconditionerCostEstimate:
    estimates = () if levels.estimates is None else levels.estimates
    scaling = builder.cycle_policy.coarse_correction_scaling
    hierarchy_storage = (
        _galerkin_stored_state_bytes(
            levels.transfers,
            levels.operators[1:],
            levels.sparse_assemblies,
        )
        + _coarse_scaling_storage_bytes(levels.operators, scaling)
        + 8 * sum(len(assignment) for assignment in levels.assignments)
    )
    planning_reason = ";".join((f"stop:{levels.stop_reason}", *levels.fallback_reasons))
    downstream_reason = ";".join(
        f"level-{index}:{estimate.reason}" for index, estimate in enumerate(estimates)
    )
    return PreconditionerCostEstimate(
        component=builder.builder_id,
        storage_bytes=hierarchy_storage
        + sum(estimate.storage_bytes for estimate in estimates),
        preparation_workspace_bytes=max(
            levels.workspace_bytes,
            *(estimate.preparation_workspace_bytes for estimate in estimates),
        ),
        apply_workspace_bytes_per_rhs=(
            _coarse_scaling_apply_workspace_bytes(levels.operators, scaling)
            + sum(estimate.apply_workspace_bytes_per_rhs for estimate in estimates)
        ),
        setup_matvec_count=sum(estimate.setup_matvec_count for estimate in estimates),
        accepted=True,
        reason=(
            "deterministic smoothed-aggregation plan "
            f"({','.join(levels.construction_modes)});{planning_reason};"
            f"{downstream_reason}"
        ),
    )


def _validate_preconditioner_source(source: PreconditionerSource, /) -> None:
    if not isinstance(source, (AbstractPreconditioner, AbstractPreconditionerBuilder)):
        raise TypeError("Preconditioner sources must be prepared actions or builders.")


def _source_identifier(source: PreconditionerSource, /) -> str:
    return (
        source.preconditioner_id
        if isinstance(source, AbstractPreconditioner)
        else source.builder_id
    )


def _refresh_mode(value: str, /) -> MultigridRefreshMode:
    return parse(str(value), MultigridRefreshMode, "refresh_mode")


def _validate_endomorphism(operator: AbstractLinearOperator, /) -> None:
    if not isinstance(operator, AbstractLinearOperator):
        raise TypeError("setup_operator must be an AbstractLinearOperator.")
    if operator.batch_shape or not operator.source.compatible(operator.target):
        raise ValueError("Hierarchy setup requires an unbatched endomorphism.")


def _non_materializing_sparse_policy(
    assembly: SparseAssemblyPolicy | None, /
) -> SparseAssemblyPolicy:
    if assembly is None:
        return SparseAssemblyPolicy()
    if assembly.materialization is None:
        return assembly
    return SparseAssemblyPolicy(
        max_nnz=assembly.max_nnz,
        max_bytes=assembly.max_bytes,
        max_contributions=assembly.max_contributions,
        max_workspace_bytes=assembly.max_workspace_bytes,
        materialization=None,
    )


def _is_scaled_sparse_operator(operator: AbstractLinearOperator, /) -> bool:
    return isinstance(
        operator, TwoSidedScaledLinearOperator
    ) and _is_sparse_galerkin_operand(operator)


def _validate_sa_operator(
    operator: AbstractLinearOperator,
    near_nullspaces: tuple[LinearSubspace, ...],
    /,
) -> None:
    _validate_endomorphism(operator)
    if not (
        isinstance(operator, (DenseLinearOperator, AbstractSparseLinearOperator))
        or _is_scaled_sparse_operator(operator)
    ):
        raise LinearCapabilityError(
            "Smoothed aggregation requires an explicit dense or canonical sparse "
            "operator; matrix-free setup is not supported."
        )
    if not near_nullspaces and not isinstance(operator.source, ArraySpace):
        raise LinearCapabilityError(
            "Semantic vector spaces require explicit near-nullspace candidates."
        )
    if any(
        not candidate.space.compatible(operator.source) for candidate in near_nullspaces
    ):
        raise ValueError("Every near-nullspace block must belong to the fine space.")
    if isinstance(operator, AbstractSparseLinearOperator):
        storage = operator.sparse_storage()
        if not storage.canonical or not storage.sorted_indices:
            raise LinearCapabilityError(
                "Smoothed aggregation requires canonical sorted CSR storage."
            )


def _validate_transfer_pair(
    operator: AbstractLinearOperator,
    restriction: AbstractLinearOperator,
    prolongation: AbstractLinearOperator,
    level: int,
    /,
) -> None:
    _validate_endomorphism(operator)
    if restriction.batch_shape or prolongation.batch_shape:
        raise ValueError("Galerkin transfers must be unbatched.")
    if not restriction.source.compatible(operator.source):
        raise ValueError(f"Restriction source mismatch at transition {level}.")
    if not prolongation.target.compatible(operator.target):
        raise ValueError(f"Prolongation target mismatch at transition {level}.")
    if not restriction.target.compatible(prolongation.source):
        raise ValueError(f"Coarse transfer-space mismatch at transition {level}.")


def _symbolic_galerkin_operators(
    setup_operator: AbstractLinearOperator,
    transfers: tuple[tuple[AbstractLinearOperator, AbstractLinearOperator], ...],
    /,
) -> tuple[AbstractLinearOperator, ...]:
    _validate_endomorphism(setup_operator)
    operators: list[AbstractLinearOperator] = [setup_operator]
    current = setup_operator
    for index, (restriction, prolongation) in enumerate(transfers):
        _validate_transfer_pair(current, restriction, prolongation, index)
        current = restriction @ current @ prolongation
        operators.append(current)
    return tuple(operators)


class _MatrixFreeGalerkinOperator(AbstractLinearOperator):
    """Composition envelope that permanently forbids downstream materialization."""

    operator: AbstractLinearOperator

    def __init__(self, operator: AbstractLinearOperator, /, *, role: str) -> None:
        self.source = operator.source
        self.target = operator.target
        self.operator = operator
        self.properties = operator.properties
        self.capabilities = OperatorCapabilities(
            transpose=operator.capabilities.transpose,
            adjoint=operator.capabilities.adjoint,
            materialize=False,
        )
        self.batch_shape = operator.batch_shape
        self.operator_id = canonical_fingerprint(
            {
                "kind": "matrix-free-galerkin",
                "role": role,
                "composition": operator.operator_id,
            }
        )

    def mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return self.operator.mv(vector)

    def transpose_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return self.operator.transpose_mv(vector)

    def adjoint_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        return self.operator.adjoint_mv(vector)

    def _materialize(self, /) -> Array:
        raise LinearCapabilityError(
            "Matrix-free Galerkin operators cannot be materialized."
        )


class _GalerkinConstruction(NamedTuple):
    operator: AbstractLinearOperator
    mode: str
    workspace_bytes: int
    fallback_reason: str | None
    sparse_assembly: PreparedSparseAssembly | None


class _GalerkinPlan(NamedTuple):
    operators: tuple[AbstractLinearOperator, ...]
    modes: tuple[str, ...]
    estimates: tuple[PreconditionerCostEstimate, ...]
    construction_workspace_bytes: int
    sparse_assemblies: tuple[PreparedSparseAssembly | None, ...]
    accepted: bool
    reason: str
    scaling_matvec_count: int = 0


def _galerkin_level_route_label(
    modes: list[str],
    route_descriptions: list[str],
    /,
) -> str:
    route = modes[-1] if modes else "input-operator"
    fallback = (
        f" ({route_descriptions[-1]})"
        if modes and route_descriptions[-1] != route
        else ""
    )
    return f"{route}{fallback}"


def _plan_galerkin_hierarchy(
    setup_operator: AbstractLinearOperator,
    transfers: tuple[tuple[AbstractLinearOperator, AbstractLinearOperator], ...],
    sources: tuple[PreconditionerSource, ...],
    materialization: MaterializationPolicy | None,
    /,
    *,
    role_prefix: str,
    assembly: SparseAssemblyPolicy | None,
    previous_sparse_assemblies: tuple[PreparedSparseAssembly | None, ...] = (),
    estimate_levels: bool = True,
    coarse_correction_scaling: CoarseCorrectionScalingKind = "none",
) -> _GalerkinPlan:
    if len(sources) != len(transfers) + 1:
        raise ValueError("Generated hierarchy source counts are inconsistent.")
    if materialization is not None and not isinstance(
        materialization, MaterializationPolicy
    ):
        raise TypeError("materialization must be a MaterializationPolicy or None.")
    if previous_sparse_assemblies and (len(previous_sparse_assemblies) != len(transfers)):
        raise ValueError(
            "Previous sparse assemblies must align with Galerkin transitions."
        )
    _validate_endomorphism(setup_operator)
    operators: list[AbstractLinearOperator] = [setup_operator]
    modes: list[str] = []
    estimates: list[PreconditionerCostEstimate] = []
    sparse_assemblies: list[PreparedSparseAssembly | None] = []
    route_descriptions: list[str] = []
    workspace = 0
    scaling_matvecs = 0
    for source_index, source in enumerate(sources):
        operator = operators[-1]
        if isinstance(source, AbstractPreconditioner) and not (
            source.space.compatible(operator.source)
        ):
            return _GalerkinPlan(
                tuple(operators),
                tuple(modes),
                tuple(estimates),
                workspace,
                tuple(sparse_assemblies),
                False,
                f"level-{source_index} {modes[-1] if modes else 'input-operator'} "
                "requires a supplied action on the generated level space",
                scaling_matvecs,
            )
        if estimate_levels:
            estimate = _source_cost(
                source,
                operator,
                materialization=materialization,
            )
            estimates.append(estimate)
            if not estimate.accepted:
                label = _galerkin_level_route_label(modes, route_descriptions)
                return _GalerkinPlan(
                    tuple(operators),
                    tuple(modes),
                    tuple(estimates),
                    workspace,
                    tuple(sparse_assemblies),
                    False,
                    f"level-{source_index} {label} rejected setup: {estimate.reason}",
                    scaling_matvecs,
                )
            if coarse_correction_scaling == "rayleigh-jacobi" and source_index < len(
                transfers
            ):
                diag_accepted, diag_reason, diag_workspace, diag_matvecs = (
                    _coarse_scaling_diagonal_cost(operator, materialization)
                )
                workspace = max(workspace, diag_workspace)
                scaling_matvecs += diag_matvecs
                if not diag_accepted:
                    label = _galerkin_level_route_label(modes, route_descriptions)
                    return _GalerkinPlan(
                        tuple(operators),
                        tuple(modes),
                        tuple(estimates),
                        workspace,
                        tuple(sparse_assemblies),
                        False,
                        f"level-{source_index} {label} rayleigh-jacobi diagonal "
                        f"rejected setup: {diag_reason}",
                        scaling_matvecs,
                    )
        if source_index == len(transfers):
            break
        restriction, prolongation = transfers[source_index]
        _validate_transfer_pair(
            operator,
            restriction,
            prolongation,
            source_index,
        )
        used_transfers = tuple(
            value for pair in transfers[: source_index + 1] for value in pair
        )
        previous = (
            None
            if not previous_sparse_assemblies
            else previous_sparse_assemblies[source_index]
        )
        construction = (
            _construct_galerkin_operator(
                operator,
                restriction,
                prolongation,
                materialization,
                role=f"{role_prefix}-{source_index}",
                assembly=assembly,
                resident_operators=(*operators, *used_transfers),
            )
            if previous is None
            else _refresh_galerkin_operator(
                operator,
                restriction,
                prolongation,
                previous,
            )
        )
        operators.append(construction.operator)
        modes.append(construction.mode)
        sparse_assemblies.append(construction.sparse_assembly)
        route_descriptions.append(
            construction.mode
            if construction.fallback_reason is None
            else f"{construction.mode}; {construction.fallback_reason}"
        )
        workspace = max(workspace, construction.workspace_bytes)
    routes = ", ".join(route_descriptions)
    return _GalerkinPlan(
        tuple(operators),
        tuple(modes),
        tuple(estimates),
        workspace,
        tuple(sparse_assemblies),
        True,
        f"generated Galerkin hierarchy via {routes}",
        scaling_matvecs,
    )


def _prepare_galerkin_hierarchy(
    setup_operator: AbstractLinearOperator,
    transfers: tuple[tuple[AbstractLinearOperator, AbstractLinearOperator], ...],
    smoothers: tuple[PreconditionerSource, ...],
    coarse_solver: PreconditionerSource,
    /,
    *,
    materialization: MaterializationPolicy,
    supplied_properties: PreconditionerProperties | None,
    pre_smoothing: int,
    post_smoothing: int,
    builder_id: str,
    assembly: SparseAssemblyPolicy | None,
    retain_sparse_assemblies: bool,
    reuse_decisions: tuple[str, ...],
    previous_sparse_assemblies: tuple[PreparedSparseAssembly | None, ...] = (),
    previous_levels: tuple[MultigridLevel, ...] = (),
    plan: _GalerkinPlan | None = None,
    estimate_levels: bool = True,
    previous_workspace_bytes: int = 0,
    coarse_correction_scaling: CoarseCorrectionScalingKind = "none",
) -> MultigridHierarchy:
    plan_ = (
        _plan_galerkin_hierarchy(
            setup_operator,
            transfers,
            (*smoothers, coarse_solver),
            materialization,
            role_prefix="galerkin-coarse",
            assembly=assembly,
            previous_sparse_assemblies=previous_sparse_assemblies,
            estimate_levels=estimate_levels,
            coarse_correction_scaling=coarse_correction_scaling,
        )
        if plan is None
        else plan
    )
    if not plan_.accepted:
        raise LinearCapabilityError(plan_.reason)
    return _prepare_levels_from_operators(
        plan_.operators,
        transfers,
        smoothers,
        coarse_solver,
        materialization=materialization,
        supplied_properties=supplied_properties,
        pre_smoothing=pre_smoothing,
        post_smoothing=post_smoothing,
        builder_id=builder_id,
        construction_modes=plan_.modes,
        reuse_decisions=reuse_decisions,
        setup_workspace_bytes=max(
            plan_.construction_workspace_bytes, previous_workspace_bytes
        ),
        aggregate_assignments=(),
        # Symbolic product recipes are retained only for symbolic-reuse
        # refresh; otherwise they are setup workspace, not preconditioner state.
        sparse_assemblies=(
            plan_.sparse_assemblies
            if retain_sparse_assemblies
            else (None,) * len(transfers)
        ),
        estimates=plan_.estimates if estimate_levels else None,
        previous_levels=previous_levels,
        coarse_correction_scaling=coarse_correction_scaling,
    )


def _level_coarse_scale_inv_diagonal(
    operator: AbstractLinearOperator,
    scaling: CoarseCorrectionScalingKind,
    materialization: MaterializationPolicy,
    /,
) -> Array | None:
    match scaling:
        case "none":
            return None
        case "rayleigh-jacobi":
            return _safe_inverse_diagonal(
                assemble_diagonal(operator, materialization=materialization)
            )
        case _ as unreachable:
            assert_never(unreachable)


def _prepare_levels_from_operators(
    operators: tuple[AbstractLinearOperator, ...],
    transfers: tuple[tuple[AbstractLinearOperator, AbstractLinearOperator], ...],
    smoothers: tuple[PreconditionerSource, ...],
    coarse_solver: PreconditionerSource,
    /,
    *,
    materialization: MaterializationPolicy,
    supplied_properties: PreconditionerProperties | None,
    pre_smoothing: int,
    post_smoothing: int,
    builder_id: str,
    construction_modes: tuple[str, ...],
    reuse_decisions: tuple[str, ...],
    setup_workspace_bytes: int,
    aggregate_assignments: tuple[tuple[int, ...], ...],
    sparse_assemblies: tuple[PreparedSparseAssembly | None, ...],
    estimates: tuple[PreconditionerCostEstimate, ...] | None,
    compatible_relaxation_factors: tuple[float, ...] = (),
    aggregate_candidate_ranks: tuple[tuple[int, ...], ...] = (),
    prolongation_spectral_radii: tuple[float, ...] = (),
    previous_levels: tuple[MultigridLevel, ...] = (),
    coarse_correction_scaling: CoarseCorrectionScalingKind = "none",
) -> MultigridHierarchy:
    """Prepare level actions from accepted level estimates.

    ``estimates`` are the construction's accepted per-level costs, never
    recomputed here; ``None`` marks a numeric refresh whose static level
    patterns keep the previously accepted costs.
    """
    if len(operators) != len(transfers) + 1 or len(smoothers) != len(transfers):
        raise ValueError("Generated hierarchy source counts are inconsistent.")
    if len(sparse_assemblies) != len(transfers):
        raise ValueError("Sparse assemblies must align with Galerkin transitions.")
    if previous_levels and len(previous_levels) != len(operators):
        raise ValueError("Previous multigrid levels must align with refreshed operators.")
    if estimates is not None and len(estimates) != len(operators):
        raise ValueError("Level estimates must align with the hierarchy levels.")
    prepared_levels: list[MultigridLevel] = []
    component_properties: list[PreconditionerProperties] = []
    action_decisions: list[str] = []
    preparation_workspace = max(
        (
            int(setup_workspace_bytes),
            *(
                ()
                if estimates is None
                else (estimate.preparation_workspace_bytes for estimate in estimates)
            ),
        )
    )
    for index, source in enumerate((*smoothers, coarse_solver)):
        operator = operators[index]
        if estimates is not None and not estimates[index].accepted:
            raise LinearCapabilityError(
                f"Level {index} preconditioner rejected setup: {estimates[index].reason}"
            )
        if isinstance(source, AbstractPreconditioner):
            if not source.space.compatible(operator.source):
                raise ValueError(
                    f"Prepared level preconditioner space mismatch at level {index}."
                )
            prepared = source
            action_decisions.append(f"level-{index}:supplied-action-reused")
        else:
            if previous_levels and source.default_refresh == "numeric":
                prepared = source.refresh(
                    previous_levels[index].smoother,
                    operator,
                    materialization=materialization,
                )
                action_decisions.append(f"level-{index}:builder-action-refreshed")
            else:
                prepared = source.prepare(operator, materialization=materialization)
                action_decisions.append(f"level-{index}:builder-action-prepared")
        component_properties.append(prepared.properties)
        if index < len(transfers):
            restriction, prolongation = transfers[index]
            inv_diagonal = _level_coarse_scale_inv_diagonal(
                operator,
                coarse_correction_scaling,
                materialization,
            )
            prepared_levels.append(
                MultigridLevel(
                    operator,
                    prepared,
                    restriction=restriction,
                    prolongation=prolongation,
                    pre_smoothing=pre_smoothing,
                    post_smoothing=post_smoothing,
                    coarse_scale_inv_diagonal=inv_diagonal,
                )
            )
        else:
            prepared_levels.append(MultigridLevel(operator, prepared))
    properties = _composition_properties(tuple(component_properties), supplied_properties)
    levels = tuple(prepared_levels)
    diagnostics = _setup_diagnostics(
        levels,
        construction_modes=construction_modes,
        reuse_decisions=(*reuse_decisions, *action_decisions),
        setup_workspace_bytes=preparation_workspace,
        aggregate_assignments=aggregate_assignments,
        reuse_dependency_fingerprint=builder_id,
        sparse_assemblies=sparse_assemblies,
        compatible_relaxation_factors=compatible_relaxation_factors,
        aggregate_candidate_ranks=aggregate_candidate_ranks,
        prolongation_spectral_radii=prolongation_spectral_radii,
    )
    return MultigridHierarchy(
        levels,
        properties=properties,
        hierarchy_id=canonical_fingerprint(
            {
                "kind": "generated-multigrid-hierarchy",
                "builder": builder_id,
                "fine_pattern": diagnostics.operator_pattern_fingerprints[0],
                "transfers": diagnostics.transfer_ids,
            }
        ),
        diagnostics=diagnostics,
        sparse_assemblies=sparse_assemblies,
    )


def _construct_galerkin_operator(
    operator: AbstractLinearOperator,
    restriction: AbstractLinearOperator,
    prolongation: AbstractLinearOperator,
    policy: MaterializationPolicy | None,
    /,
    *,
    role: str,
    assembly: SparseAssemblyPolicy | None,
    resident_operators: tuple[AbstractLinearOperator, ...] = (),
    allow_matrix_free: bool = True,
) -> _GalerkinConstruction:
    composed = restriction @ operator @ prolongation
    operands = (operator, restriction, prolongation)
    sparse_rejection: str | None = None
    if _all_canonical_sparse(operands):
        try:
            sparse_plan = plan_sparse_assembly(
                composed,
                # A declared assembly policy bounds the product as a whole;
                # otherwise default limits apply under the solve's policy.
                SparseAssemblyPolicy(materialization=policy)
                if assembly is None
                else assembly,
            )
            sparse_assembly = prepare_sparse_assembly(sparse_plan, composed)
        except LinearCapabilityError as error:
            sparse_rejection = str(error)
        else:
            sparse_cost = sparse_plan.cost
            workspace = max(
                sparse_cost.output_bytes,
                sparse_cost.recipe_bytes,
                sparse_cost.symbolic_workspace_bytes,
                sparse_cost.numeric_workspace_bytes,
            )
            return _GalerkinConstruction(
                sparse_assembly.operator,
                "planned-sparse-assembly",
                workspace,
                None,
                sparse_assembly,
            )
    explicit = all(
        _is_explicit_operator(value) and _has_canonical_sparse_leaves(value)
        for value in operands
    )
    if explicit:
        required_entries, required_bytes, workspace = _dense_galerkin_resources(
            operands,
            resident_operators,
        )
        dense_rejection = _dense_budget_rejection(
            required_entries,
            required_bytes,
            policy,
        )
        if dense_rejection is None:
            dense_matrices: dict[int, np.ndarray] = {}
            for value in operands:
                if id(value) not in dense_matrices:
                    dense_matrices[id(value)] = _explicit_dense_matrix(value, policy)
            dense_middle = dense_matrices[id(operator)]
            dense_left = dense_matrices[id(restriction)]
            dense_right = dense_matrices[id(prolongation)]
            intermediate = dense_middle @ dense_right
            coarse_matrix = dense_left @ intermediate
            return _GalerkinConstruction(
                DenseLinearOperator(
                    jnp.asarray(
                        coarse_matrix,
                        dtype=_coordinate_dtype(restriction.target),
                    ),
                    source=prolongation.source,
                    target=restriction.target,
                    operator_id=canonical_fingerprint(
                        {
                            "kind": role,
                            "mode": "bounded-dense-product",
                            "left": restriction.operator_id,
                            "middle_pattern": _operator_pattern_fingerprint(operator),
                            "right": prolongation.operator_id,
                        }
                    ),
                ),
                "bounded-dense-product",
                workspace,
                None,
                None,
            )
        fallback_reason = f"bounded-dense-product unavailable: {dense_rejection}"
        if sparse_rejection is not None:
            fallback_reason = f"planned-sparse-assembly unavailable: {sparse_rejection}; {fallback_reason}"
        if not allow_matrix_free:
            fallback_reason += (
                "; matrix-free-composition unavailable because the next setup "
                "level requires an explicit coarse operator"
            )
        return _GalerkinConstruction(
            _MatrixFreeGalerkinOperator(composed, role=role),
            "matrix-free-composition",
            0,
            fallback_reason,
            None,
        )
    fallback_reason = None
    if not allow_matrix_free:
        fallback_reason = "matrix-free-composition unavailable because the next setup level requires an explicit coarse operator"
    return _GalerkinConstruction(
        _MatrixFreeGalerkinOperator(composed, role=role),
        "matrix-free-composition",
        0,
        fallback_reason,
        None,
    )


def _refresh_galerkin_operator(
    operator: AbstractLinearOperator,
    restriction: AbstractLinearOperator,
    prolongation: AbstractLinearOperator,
    previous: PreparedSparseAssembly,
    /,
) -> _GalerkinConstruction:
    composed = restriction @ operator @ prolongation
    refreshed = refresh_sparse_assembly(previous, composed)
    cost = refreshed.plan.cost
    return _GalerkinConstruction(
        refreshed.operator,
        "planned-sparse-assembly",
        max(
            cost.output_bytes,
            cost.recipe_bytes,
            cost.numeric_workspace_bytes,
        ),
        None,
        refreshed,
    )


def _explicit_host_matrix(
    operator: AbstractLinearOperator,
    assembly: SparseAssemblyPolicy | None = None,
    /,
) -> sp.csr_matrix:
    if isinstance(operator, DenseLinearOperator):
        return sp.csr_matrix(np.asarray(operator.matrix))
    if isinstance(operator, AbstractSparseLinearOperator):
        return _canonical_csr(operator)
    if isinstance(operator, TwoSidedScaledLinearOperator):
        plan = plan_sparse_assembly(operator, _non_materializing_sparse_policy(assembly))
        if plan.uses_materialization:
            raise LinearCapabilityError(
                "Host setup requires a non-materializing sparse operator."
            )
        assembled = prepare_sparse_assembly(plan, operator).operator
        return _canonical_csr(assembled)
    raise LinearCapabilityError(
        "Host setup requires an explicit dense or canonical sparse operator."
    )


def _is_canonical_sparse(operator: AbstractSparseLinearOperator, /) -> bool:
    storage = operator.sparse_storage()
    return bool(storage.canonical and storage.sorted_indices)


def _is_sparse_galerkin_operand(operator: AbstractLinearOperator, /) -> bool:
    if isinstance(operator, AbstractSparseLinearOperator):
        return _is_canonical_sparse(operator)
    if isinstance(operator, TwoSidedScaledLinearOperator):
        return _is_sparse_galerkin_operand(operator.operator)
    return False


def _all_canonical_sparse(
    operators: tuple[AbstractLinearOperator, ...],
    /,
) -> bool:
    return all(_is_sparse_galerkin_operand(operator) for operator in operators)


def _resident_dense_arrays(
    operator: AbstractLinearOperator,
    /,
) -> tuple[Array, ...]:
    if isinstance(operator, DenseLinearOperator):
        return (operator.matrix,)
    if isinstance(operator, (AdjointLinearOperator, TwoSidedScaledLinearOperator)):
        return _resident_dense_arrays(operator.operator)
    return ()


def _dense_galerkin_resources(
    operands: tuple[
        AbstractLinearOperator,
        AbstractLinearOperator,
        AbstractLinearOperator,
    ],
    resident_operators: tuple[AbstractLinearOperator, ...],
    /,
) -> tuple[int, int, int]:
    operator, restriction, prolongation = operands
    resident_arrays = {
        id(array): array
        for resident in resident_operators
        for array in _resident_dense_arrays(resident)
    }
    entries = sum(array.size for array in resident_arrays.values())
    required_bytes = sum(
        array.size * array.dtype.itemsize for array in resident_arrays.values()
    )
    temporary_operands: dict[int, AbstractLinearOperator] = {}
    for operand in operands:
        if not isinstance(operand, DenseLinearOperator):
            temporary_operands.setdefault(id(operand), operand)
    for operand in temporary_operands.values():
        operand_entries = operand.target.size * operand.source.size
        entries += operand_entries
        required_bytes += operand_entries * _explicit_operator_dtype(operand).itemsize
    result_itemsize = np.result_type(
        *(_explicit_operator_dtype(value) for value in operands)
    ).itemsize
    intermediate_entries = operator.source.size * prolongation.source.size
    coarse_entries = restriction.target.size * prolongation.source.size
    entries += intermediate_entries + coarse_entries
    required_bytes += (intermediate_entries + coarse_entries) * result_itemsize
    output_bytes = coarse_entries * _coordinate_dtype(restriction.target).itemsize
    return int(entries), int(required_bytes), int(required_bytes + output_bytes)


def _dense_budget_rejection(
    entries: int,
    required_bytes: int,
    policy: MaterializationPolicy | None,
    /,
) -> str | None:
    if policy is None:
        return "cumulative dense setup requires an active materialization policy"
    if entries > policy.max_entries:
        return (
            f"cumulative dense setup requires {entries} entries, exceeding the "
            f"materialization limit {policy.max_entries}"
        )
    if required_bytes > policy.max_bytes:
        return (
            f"cumulative dense setup requires {required_bytes} bytes, exceeding "
            f"the materialization limit {policy.max_bytes}"
        )
    return None


def _galerkin_stored_state_bytes(
    transfers: tuple[tuple[AbstractLinearOperator, AbstractLinearOperator], ...],
    coarse_operators: tuple[AbstractLinearOperator, ...],
    sparse_assemblies: tuple[PreparedSparseAssembly | None, ...] = (),
    /,
) -> int:
    """Distinct retained buffers; CSR views are derived on demand, not stored."""
    explicit_coarse = tuple(
        operator
        for operator in coarse_operators
        if isinstance(
            operator,
            (DenseLinearOperator, AbstractSparseLinearOperator),
        )
    )
    return _array_tree_storage_bytes((transfers, explicit_coarse, sparse_assemblies))


def _is_explicit_operator(operator: AbstractLinearOperator, /) -> bool:
    if isinstance(operator, (DenseLinearOperator, AbstractSparseLinearOperator)):
        return True
    if isinstance(operator, (AdjointLinearOperator, TwoSidedScaledLinearOperator)):
        return _is_explicit_operator(operator.operator)
    return False


def _has_canonical_sparse_leaves(operator: AbstractLinearOperator, /) -> bool:
    if isinstance(operator, AbstractSparseLinearOperator):
        return _is_canonical_sparse(operator)
    if isinstance(operator, (AdjointLinearOperator, TwoSidedScaledLinearOperator)):
        return _has_canonical_sparse_leaves(operator.operator)
    return True


def _explicit_operator_dtype(operator: AbstractLinearOperator, /) -> np.dtype:
    if isinstance(operator, DenseLinearOperator):
        return np.dtype(operator.matrix.dtype)
    if isinstance(operator, AbstractSparseLinearOperator):
        return np.dtype(operator.sparse_storage().values.dtype)
    if isinstance(operator, AdjointLinearOperator):
        return _explicit_operator_dtype(operator.operator)
    if isinstance(operator, TwoSidedScaledLinearOperator):
        return np.result_type(
            _explicit_operator_dtype(operator.operator),
            np.dtype(operator.left_scale.dtype),
            np.dtype(operator.right_scale.dtype),
        )
    raise LinearCapabilityError("An explicit operator dtype was required.")


def _explicit_dense_matrix(
    operator: AbstractLinearOperator,
    policy: MaterializationPolicy | None,
    /,
) -> np.ndarray:
    if policy is None:
        raise LinearCapabilityError(
            "Dense Galerkin construction requires an active materialization policy."
        )
    if isinstance(operator, DenseLinearOperator):
        return np.asarray(operator.matrix)
    if isinstance(operator, AbstractSparseLinearOperator):
        return _canonical_csr(operator).toarray()
    if isinstance(operator, TwoSidedScaledLinearOperator) and _is_explicit_operator(
        operator.operator
    ):
        left = np.asarray(operator.left_scale)
        right = np.asarray(operator.right_scale)
        return (
            left[:, None]
            * _explicit_dense_matrix(operator.operator, policy)
            * right[None, :]
        )
    if isinstance(operator, AdjointLinearOperator) and _is_explicit_operator(
        operator.operator
    ):
        return np.asarray(materialize(operator, policy))
    raise LinearCapabilityError("An explicit operator matrix was required.")


def _canonical_csr(operator: AbstractSparseLinearOperator, /) -> sp.csr_matrix:
    storage = operator.sparse_storage()
    if not storage.canonical or not storage.sorted_indices:
        raise LinearCapabilityError("Sparse Galerkin products require canonical CSR.")
    return sp.csr_matrix(
        (
            np.asarray(storage.values),
            np.asarray(storage.indices),
            np.asarray(storage.indptr),
        ),
        shape=storage.shape,
    )


def _sparse_operator_from_csr(
    matrix: sp.csr_matrix,
    /,
    *,
    source: AbstractVectorSpace,
    target: AbstractVectorSpace,
    operator_id: str,
) -> AbstractSparseLinearOperator:
    from ..sparse import EdgeRelation, SparseCoordinateOperator

    canonical = matrix.tocsr(copy=True)
    canonical.sum_duplicates()
    canonical.sort_indices()
    canonical.data = canonical.data.astype(_coordinate_dtype(target), copy=False)
    identifier = canonical_fingerprint(
        {
            "declared": str(operator_id),
            "shape": list(canonical.shape),
            "indices": array_tree_fingerprint(canonical.indices),
            "indptr": array_tree_fingerprint(canonical.indptr),
        }
    )
    rows = np.repeat(
        np.arange(canonical.shape[0], dtype=np.int64), np.diff(canonical.indptr)
    )
    relation = EdgeRelation(
        canonical.indices,
        rows,
        source_size=canonical.shape[1],
        target_size=canonical.shape[0],
    )
    return SparseCoordinateOperator(
        relation,
        canonical.data,
        source=source,
        target=target,
        properties=OperatorProperties(),
        operator_id=identifier,
    )


def _initial_candidates(
    space: AbstractVectorSpace,
    near_nullspaces: tuple[LinearSubspace, ...],
    /,
) -> np.ndarray:
    if near_nullspaces:
        blocks: list[np.ndarray] = []
        for candidate in near_nullspaces:
            dimension = int(np.asarray(candidate.dimension))
            if dimension <= 0:
                raise ValueError(
                    "Every near-nullspace block must contain an active candidate."
                )
            blocks.append(np.asarray(candidate.basis[:, :dimension]))
        return np.concatenate(blocks, axis=1)
    if not isinstance(space, ArraySpace):
        raise LinearCapabilityError(
            "A semantic vector space requires explicit near-nullspace candidates."
        )
    candidate = jnp.ones((space.size,), dtype=_coordinate_dtype(space))
    vector = space.unflatten(candidate)
    norm = float(np.asarray(jnp.sqrt(jnp.real(space.inner(vector, vector)))))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError("The default constant candidate has invalid pairing norm.")
    return np.asarray(candidate / norm)[:, None]


def _level_block_offsets(
    dimension: int,
    level_index: int,
    policy_block_size: int,
    previous_ranks: tuple[int, ...] | None,
    /,
) -> np.ndarray | None:
    """Return cumulative supernode offsets for nodal-block amalgamation, or ``None``."""
    if policy_block_size == 1:
        return None
    if level_index == 0:
        if dimension % policy_block_size != 0:
            raise LinearCapabilityError(
                f"Fine dimension {dimension} must be divisible by block_size "
                f"{policy_block_size}."
            )
        return np.arange(0, dimension + 1, policy_block_size, dtype=np.int64)
    if previous_ranks is None:
        raise LinearCapabilityError(
            f"Coarse level {level_index} nodal-block setup requires previous aggregate ranks."
        )
    positive_ranks = np.asarray(
        [rank for rank in previous_ranks if rank > 0], dtype=np.int64
    )
    if int(np.sum(positive_ranks, dtype=np.int64)) != dimension:
        raise LinearCapabilityError(
            f"Coarse level {level_index} dimension {dimension} does not match "
            "previous aggregate candidate ranks."
        )
    return np.concatenate(
        (np.zeros((1,), dtype=np.int64), np.cumsum(positive_ranks, dtype=np.int64))
    )


_NATIVE_AMG_DTYPES = frozenset(
    (
        np.dtype(np.float32),
        np.dtype(np.float64),
        np.dtype(np.complex64),
        np.dtype(np.complex128),
    )
)


def _amalgamate_block_strength_graph(
    matrix: sp.csr_matrix,
    block_offsets: np.ndarray,
    threshold: float,
    /,
) -> sp.csr_matrix:
    """Symmetrized nodal strength graph using block Frobenius norms."""
    canonical = matrix.tocsr(copy=True)
    canonical.sum_duplicates()
    canonical.sort_indices()
    block_sizes = np.diff(block_offsets)
    num_blocks = block_sizes.size
    if sparse_cpu_available() and canonical.dtype in _NATIVE_AMG_DTYPES:
        out_indptr, out_indices, out_weights, _ = amg_strength_graph(
            AmgStrengthMode.VANEK_BLOCK,
            canonical.shape[0],
            canonical.indptr,
            canonical.indices,
            canonical.data,
            num_blocks=num_blocks,
            block_offsets=block_offsets,
            threshold=threshold,
        )
        return sp.csr_matrix(
            (out_weights, out_indices, out_indptr),
            shape=(num_blocks, num_blocks),
        )
    dof_to_block = np.repeat(np.arange(num_blocks, dtype=np.int64), block_sizes)
    coo = canonical.tocoo()
    mags = np.abs(coo.data).astype(np.float64, copy=False)
    if mags.size > 0:
        peak = float(np.max(mags))
        if peak > 0.0 and np.isfinite(peak):
            mags = mags / peak
    sq_magnitudes = mags * mags
    sq_blocks = sp.coo_matrix(
        (sq_magnitudes, (dof_to_block[coo.row], dof_to_block[coo.col])),
        shape=(num_blocks, num_blocks),
    ).tocsr()
    sq_blocks.sum_duplicates()
    sq_blocks.sort_indices()
    diag_frob = np.sqrt(np.maximum(sq_blocks.diagonal(), 0.0))
    block_coo = sq_blocks.tocoo()
    off_diagonal = block_coo.row != block_coo.col
    rows = block_coo.row[off_diagonal]
    columns = block_coo.col[off_diagonal]
    norms = np.sqrt(np.maximum(block_coo.data[off_diagonal], 0.0))
    scales = np.sqrt(diag_frob[rows] * diag_frob[columns])
    strong = (norms >= threshold * scales) & (norms > 0.0)
    with np.errstate(divide="ignore"):
        weights = norms[strong] / scales[strong]
    adjacency = sp.coo_matrix(
        (weights, (rows[strong], columns[strong])),
        shape=(num_blocks, num_blocks),
    ).tocsr()
    adjacency = adjacency.maximum(adjacency.transpose()).tocsr()
    adjacency.sort_indices()
    return adjacency


def _lift_supernode_aggregates(
    supernode_aggregates: np.ndarray,
    block_offsets: np.ndarray,
    /,
) -> np.ndarray:
    """Broadcast nodal supernode aggregate labels to their constituent DOFs."""
    block_sizes = np.diff(block_offsets)
    if supernode_aggregates.shape != (block_sizes.size,):
        raise ValueError(
            "Supernode aggregate assignment does not match the level block count."
        )
    return np.repeat(
        np.asarray(supernode_aggregates, dtype=np.int64),
        block_sizes,
    )


def _compute_level_aggregates(
    matrix: sp.csr_matrix,
    threshold: float,
    level_index: int,
    policy_block_size: int,
    previous_ranks: tuple[int, ...] | None,
    /,
) -> tuple[np.ndarray, int]:
    block_offsets = _level_block_offsets(
        matrix.shape[0],
        level_index,
        policy_block_size,
        previous_ranks,
    )
    if block_offsets is None:
        strength = _strength_graph(matrix, threshold)
        aggregate = _vanek_aggregates(strength)
        return aggregate, _csr_bytes(strength) + aggregate.nbytes
    strength = _amalgamate_block_strength_graph(matrix, block_offsets, threshold)
    supernode_aggregates = _vanek_aggregates(strength)
    aggregate = _lift_supernode_aggregates(supernode_aggregates, block_offsets)
    return aggregate, _csr_bytes(strength) + aggregate.nbytes


def _strength_graph(matrix: sp.csr_matrix, threshold: float, /) -> sp.csr_matrix:
    """Symmetrized strong-connection graph weighted by normalized strength.

    The entry ``(i, j)`` is the larger of ``|a_ij| / sqrt(|a_ii a_jj|)`` and
    ``|a_ji| / sqrt(|a_ii a_jj|)`` over strong directions; a zero diagonal
    scale makes every nonzero coupling infinitely strong.
    """
    canonical = matrix.tocsr(copy=True)
    canonical.sum_duplicates()
    canonical.sort_indices()
    if sparse_cpu_available() and canonical.dtype in _NATIVE_AMG_DTYPES:
        out_indptr, out_indices, out_weights, _ = amg_strength_graph(
            AmgStrengthMode.VANEK_SCALAR,
            canonical.shape[0],
            canonical.indptr,
            canonical.indices,
            canonical.data,
            threshold=threshold,
        )
        return sp.csr_matrix(
            (out_weights, out_indices, out_indptr),
            shape=canonical.shape,
        )
    diagonal = np.abs(canonical.diagonal())
    coo = canonical.tocoo()
    off_diagonal = coo.row != coo.col
    rows = coo.row[off_diagonal]
    columns = coo.col[off_diagonal]
    magnitudes = np.abs(coo.data[off_diagonal])
    scales = np.sqrt(diagonal[rows] * diagonal[columns])
    strong = magnitudes >= threshold * scales
    strong &= magnitudes > 0.0
    with np.errstate(divide="ignore"):
        weights = magnitudes[strong] / scales[strong]
    adjacency = sp.coo_matrix(
        (weights, (rows[strong], columns[strong])),
        shape=canonical.shape,
    ).tocsr()
    adjacency = adjacency.maximum(adjacency.transpose()).tocsr()
    adjacency.sort_indices()
    return adjacency


def _vanek_aggregates(strength: sp.csr_matrix, /) -> np.ndarray:
    """Three-pass Vaněk–Mandel–Brezina aggregation in deterministic index order.

    Labels are numbered in creation order. A node without strong connections
    stays unaggregated (label ``-1``): it is left to the smoother, as for a
    decoupled Dirichlet row, and contributes no coarse unknown. Host lists keep
    the inherently sequential greedy passes at one interpreter step per stored
    strong connection.
    """
    dimension = strength.shape[0]
    if sparse_cpu_available():
        aggregate_arr, _ = amg_vanek_aggregates(
            dimension, strength.indptr, strength.indices, strength.data
        )
        return aggregate_arr
    indptr = strength.indptr.tolist()
    indices = strength.indices.tolist()
    weights = strength.data.tolist()
    aggregate = [-1] * dimension
    count = 0
    for node in range(dimension):
        if aggregate[node] >= 0 or indptr[node] == indptr[node + 1]:
            continue
        neighbors = indices[indptr[node] : indptr[node + 1]]
        if any(aggregate[neighbor] >= 0 for neighbor in neighbors):
            continue
        aggregate[node] = count
        for neighbor in neighbors:
            aggregate[neighbor] = count
        count += 1
    roots = list(aggregate)
    for node in range(dimension):
        if aggregate[node] >= 0:
            continue
        best_label, best_weight = -1, -1.0
        for position in range(indptr[node], indptr[node + 1]):
            label = roots[indices[position]]
            if label >= 0 and weights[position] > best_weight:
                best_label, best_weight = label, weights[position]
        aggregate[node] = best_label
    for node in range(dimension):
        if aggregate[node] >= 0 or indptr[node] == indptr[node + 1]:
            continue
        aggregate[node] = count
        for neighbor in indices[indptr[node] : indptr[node + 1]]:
            if aggregate[neighbor] < 0:
                aggregate[neighbor] = count
        count += 1
    return np.asarray(aggregate, dtype=np.int64)


def _validate_aggregate_assignment(
    aggregate: np.ndarray,
    dimension: int,
    /,
) -> None:
    if aggregate.shape != (dimension,) or np.any(aggregate < -1):
        raise ValueError("Reused aggregate assignment does not match the level space.")
    labels = np.unique(aggregate[aggregate >= 0])
    if not np.array_equal(labels, np.arange(labels.size)):
        raise ValueError("Reused aggregate labels must be contiguous from zero.")


def _tentative_prolongator(
    aggregate: np.ndarray,
    candidates: np.ndarray,
    rank_tolerance: float | None,
    /,
) -> tuple[sp.csr_matrix, np.ndarray, tuple[int, ...]]:
    if candidates.ndim != 2 or candidates.shape[0] != aggregate.size:
        raise ValueError("Candidate coordinates must align with aggregate nodes.")
    number_aggregates = int(aggregate.max()) + 1 if aggregate.size > 0 else 0
    if sparse_cpu_available():
        if number_aggregates <= 0:
            raise LinearCapabilityError(
                "Rank-revealing aggregation eliminated every candidate."
            )
        if np.issubdtype(candidates.dtype, np.complexfloating):
            work_dtype = np.complex64 if candidates.dtype.itemsize <= 8 else np.complex128
        elif np.issubdtype(candidates.dtype, np.floating):
            work_dtype = np.float32 if candidates.dtype.itemsize <= 4 else np.float64
        else:
            work_dtype = np.float64
        local_candidates = np.asarray(candidates, dtype=work_dtype)
        indptr, indices, values, coarse, ranks_arr = amg_tentative_prolongator(
            aggregate.size,
            number_aggregates,
            aggregate,
            local_candidates,
            rank_tolerance=rank_tolerance,
            parallelism=4 if number_aggregates >= 256 else 1,
        )
        if coarse.shape[0] <= 0:
            raise LinearCapabilityError(
                "Rank-revealing aggregation eliminated every candidate."
            )
        tentative = sp.csr_matrix(
            (values, indices, indptr), shape=(aggregate.size, coarse.shape[0])
        )
        tentative.sum_duplicates()
        tentative.sort_indices()
        return (
            tentative,
            coarse.astype(candidates.dtype, copy=False),
            tuple(ranks_arr.tolist()),
        )
    local_data: list[tuple[np.ndarray, np.ndarray, int]] = []
    ranks: list[int] = []
    coarse_size = 0
    # One stable grouping: members of each aggregate in ascending node order.
    members = np.argsort(aggregate, kind="stable")
    bounds = np.searchsorted(aggregate[members], np.arange(number_aggregates + 1))
    for aggregate_index in range(number_aggregates):
        nodes = members[bounds[aggregate_index] : bounds[aggregate_index + 1]]
        local = candidates[nodes, :]
        if np.issubdtype(local.dtype, np.complexfloating):
            local = np.asarray(
                local,
                dtype=np.complex64 if local.dtype.itemsize <= 8 else np.complex128,
            )
        elif np.issubdtype(local.dtype, np.floating):
            local = np.asarray(
                local,
                dtype=np.float32 if local.dtype.itemsize <= 4 else np.float64,
            )
        else:
            local = np.asarray(local, dtype=np.float64)
        q, r, _ = spla.qr(local, mode="economic", pivoting=True)
        diagonal = np.abs(np.diag(r))
        if diagonal.size:
            relative = (
                np.finfo(local.real.dtype).eps * max(local.shape)
                if rank_tolerance is None
                else rank_tolerance
            )
            cutoff = relative * diagonal[0]
            rank = int(np.count_nonzero(diagonal > cutoff))
        else:
            rank = 0
        q_active = q[:, :rank]
        local_data.append((nodes, q_active, coarse_size))
        ranks.append(rank)
        coarse_size += rank
    if coarse_size <= 0:
        raise LinearCapabilityError(
            "Rank-revealing aggregation eliminated every candidate."
        )
    row_parts: list[np.ndarray] = []
    column_parts: list[np.ndarray] = []
    value_parts: list[np.ndarray] = []
    coarse_candidates = np.zeros(
        (coarse_size, candidates.shape[1]), dtype=candidates.dtype
    )
    for nodes, q_active, offset in local_data:
        rank = q_active.shape[1]
        if rank == 0:
            continue
        row_parts.append(np.repeat(nodes, rank))
        column_parts.append(
            np.tile(np.arange(offset, offset + rank, dtype=np.int64), nodes.size)
        )
        value_parts.append(q_active.reshape((-1,)))
        coarse_candidates[offset : offset + rank, :] = (
            q_active.conj().T @ candidates[nodes, :]
        )
    tentative = sp.coo_matrix(
        (
            np.concatenate(value_parts),
            (np.concatenate(row_parts), np.concatenate(column_parts)),
        ),
        shape=(aggregate.size, coarse_size),
    ).tocsr()
    tentative.sum_duplicates()
    tentative.sort_indices()
    return tentative, coarse_candidates, tuple(ranks)


def _smoothing_spectral_radius(matrix: sp.csr_matrix, /) -> float:
    """Deterministic Arnoldi estimate of the spectral radius of ``D^-1 A``.

    Host setup: a fixed probe start and at most ``_SPECTRAL_RADIUS_STEPS``
    modified Gram-Schmidt steps; the largest Ritz modulus of the small
    Hessenberg matrix is the estimate (exact on invariant-subspace breakdown).
    The caller guarantees a finite nonzero diagonal.
    """
    dimension = matrix.shape[0]
    if sparse_cpu_available() and matrix.dtype in _NATIVE_AMG_DTYPES:
        canonical = matrix.tocsr(copy=False)
        canonical.sum_duplicates()
        canonical.sort_indices()
        radius = amg_arnoldi_radius(
            dimension,
            canonical.indptr,
            canonical.indices,
            canonical.data,
            max_steps=_SPECTRAL_RADIUS_STEPS,
        )
        if not np.isfinite(radius) or radius <= 0.0:
            raise LinearCapabilityError(
                "Smoothed aggregation requires a finite positive spectral-radius "
                "estimate of the Jacobi-scaled operator."
            )
        return radius
    inverse_diagonal = 1.0 / matrix.diagonal()
    dtype = np.result_type(inverse_diagonal.dtype, np.float64)
    steps = min(_SPECTRAL_RADIUS_STEPS, dimension)
    basis = np.zeros((steps + 1, dimension), dtype=dtype)
    hessenberg = np.zeros((steps + 1, steps), dtype=dtype)
    start = _deterministic_probe(dimension)
    basis[0] = start / np.linalg.norm(start)
    size = steps
    for step in range(steps):
        vector = inverse_diagonal * (matrix @ basis[step])
        scale = np.linalg.norm(vector)
        for previous in range(step + 1):
            hessenberg[previous, step] = np.vdot(basis[previous], vector)
            vector = vector - hessenberg[previous, step] * basis[previous]
        residual = np.linalg.norm(vector)
        hessenberg[step + 1, step] = residual
        if residual <= np.finfo(np.float64).eps * dimension * scale:
            size = step + 1
            break
        basis[step + 1] = vector / residual
    ritz = np.linalg.eigvals(hessenberg[:size, :size])
    radius = float(np.max(np.abs(ritz)))
    if not np.isfinite(radius) or radius <= 0.0:
        raise LinearCapabilityError(
            "Smoothed aggregation requires a finite positive spectral-radius "
            "estimate of the Jacobi-scaled operator."
        )
    return radius


def _smooth_prolongator(
    matrix: sp.csr_matrix,
    tentative: sp.csr_matrix,
    /,
    *,
    steps: int,
    weight: float,
) -> sp.csr_matrix:
    prolongator = tentative.tocsr(copy=True)
    if steps == 0:
        return prolongator
    inverse_diagonal = sp.diags(1.0 / matrix.diagonal(), format="csr")
    use_native = (
        sparse_cpu_available()
        and matrix.dtype in _NATIVE_AMG_DTYPES
        and prolongator.dtype in _NATIVE_AMG_DTYPES
    )
    if use_native:
        canonical = matrix.tocsr(copy=False)
        canonical.sum_duplicates()
        canonical.sort_indices()
        for _ in range(steps):
            ap_indptr, ap_indices, ap_values = amg_galerkin_rap(
                r_rows=0,
                a_rows=canonical.shape[0],
                a_cols=canonical.shape[1],
                p_cols=prolongator.shape[1],
                r_indptr=None,
                r_indices=None,
                r_values=None,
                a_indptr=canonical.indptr,
                a_indices=canonical.indices,
                a_values=canonical.data,
                p_indptr=prolongator.indptr,
                p_indices=prolongator.indices,
                p_values=prolongator.data,
                drop_zeros=True,
                parallelism=4 if canonical.shape[0] >= 512 else 1,
            )
            ap = sp.csr_matrix(
                (ap_values, ap_indices, ap_indptr),
                shape=(canonical.shape[0], prolongator.shape[1]),
            )
            prolongator = (prolongator - weight * (inverse_diagonal @ ap)).tocsr()
            prolongator.sum_duplicates()
            prolongator.eliminate_zeros()
            prolongator.sort_indices()
        return prolongator
    for _ in range(steps):
        prolongator = (
            prolongator - weight * (inverse_diagonal @ (matrix @ prolongator))
        ).tocsr()
        prolongator.sum_duplicates()
        prolongator.eliminate_zeros()
        prolongator.sort_indices()
    return prolongator


def _deterministic_probe(dimension: int, /) -> np.ndarray:
    indices = np.arange(dimension, dtype=np.float64)
    return np.sin((indices + 1.0) * np.sqrt(2.0)) + np.cos((indices + 1.0) * np.sqrt(3.0))


def _pairing_aware_transfers(
    prolongator: sp.csr_matrix,
    coarse_space: ArraySpace,
    fine_space: AbstractVectorSpace,
    policy: MaterializationPolicy | None,
    /,
    *,
    transfer_id_payload: dict[str, object],
    level: int,
) -> tuple[AbstractLinearOperator, AbstractLinearOperator, int]:
    prolongator_id = canonical_fingerprint(
        {"kind": "sa-prolongation", **transfer_id_payload}
    )
    restriction_id = canonical_fingerprint(
        {"kind": "sa-restriction-adjoint", **transfer_id_payload}
    )
    if isinstance(fine_space, ArraySpace) and isinstance(
        fine_space.pairing, (EuclideanPairing, DiagonalPairing)
    ):
        restriction_matrix = prolongator.conjugate().transpose().tocsr()
        if isinstance(fine_space.pairing, DiagonalPairing):
            weights = np.asarray(fine_space.pairing.weights).reshape((-1,))
            restriction_matrix = (
                restriction_matrix @ sp.diags(weights, format="csr")
            ).tocsr()
        prolongation = _sparse_operator_from_csr(
            prolongator,
            source=coarse_space,
            target=fine_space,
            operator_id=prolongator_id,
        )
        restriction = _sparse_operator_from_csr(
            restriction_matrix,
            source=fine_space,
            target=coarse_space,
            operator_id=restriction_id,
        )
        return (
            restriction,
            prolongation,
            _csr_bytes(prolongator) + _csr_bytes(restriction_matrix),
        )
    if policy is None:
        raise LinearCapabilityError(
            f"level-{level} pairing-aware dense transfers require an active "
            "materialization policy"
        )
    entries = 2 * prolongator.shape[0] * prolongator.shape[1]
    _check_dense_budget(entries, prolongator.dtype.itemsize, policy)
    dense = prolongator.toarray()
    prolongation = DenseLinearOperator(
        jnp.asarray(dense),
        source=coarse_space,
        target=fine_space,
        operator_id=prolongator_id,
    )
    adjoint = AdjointLinearOperator(prolongation)
    restriction_matrix = materialize(adjoint, policy)
    restriction = DenseLinearOperator(
        restriction_matrix,
        source=fine_space,
        target=coarse_space,
        operator_id=restriction_id,
    )
    return restriction, prolongation, int(entries * dense.dtype.itemsize)


def _setup_diagnostics(
    levels: tuple[MultigridLevel, ...],
    /,
    *,
    construction_modes: tuple[str, ...],
    reuse_decisions: tuple[str, ...],
    setup_workspace_bytes: int,
    aggregate_assignments: tuple[tuple[int, ...], ...],
    reuse_dependency_fingerprint: str,
    sparse_assemblies: tuple[PreparedSparseAssembly | None, ...],
    compatible_relaxation_factors: tuple[float, ...] = (),
    aggregate_candidate_ranks: tuple[tuple[int, ...], ...] = (),
    prolongation_spectral_radii: tuple[float, ...] = (),
) -> MultigridSetupDiagnostics:
    dimensions = tuple(level.operator.source.size for level in levels)
    nonzeros = tuple(_operator_nnz(level.operator) for level in levels)
    operator_complexity = (
        sum(value for value in nonzeros if value is not None) / nonzeros[0]
        if all(value is not None for value in nonzeros)
        and nonzeros[0] is not None
        and nonzeros[0] > 0
        else None
    )
    transfer_ids = tuple(
        (level.restriction.operator_id, level.prolongation.operator_id)
        for level in levels[:-1]
        if level.restriction is not None and level.prolongation is not None
    )
    prepared_bytes = _array_tree_storage_bytes((levels, sparse_assemblies)) + 8 * sum(
        len(assignment) for assignment in aggregate_assignments
    )
    return MultigridSetupDiagnostics(
        level_dimensions=dimensions,
        level_nnz=nonzeros,
        grid_complexity=(sum(dimensions) / dimensions[0] if dimensions[0] else 0.0),
        operator_complexity=operator_complexity,
        prepared_state_bytes=prepared_bytes,
        setup_workspace_bytes=setup_workspace_bytes,
        transfer_ids=transfer_ids,
        coarse_construction_modes=construction_modes,
        reuse_decisions=reuse_decisions,
        operator_pattern_fingerprints=tuple(
            _operator_pattern_fingerprint(level.operator) for level in levels
        ),
        aggregate_assignments=aggregate_assignments,
        level_storage_bytes=tuple(
            _array_tree_storage_bytes(level.operator) for level in levels
        ),
        compatible_relaxation_factors=compatible_relaxation_factors,
        aggregate_candidate_ranks=aggregate_candidate_ranks,
        prolongation_spectral_radii=prolongation_spectral_radii,
        reuse_dependency_fingerprint=reuse_dependency_fingerprint,
    )


def _operator_nnz(operator: AbstractLinearOperator, /) -> int | None:
    if isinstance(operator, AbstractSparseLinearOperator):
        return operator.sparse_storage().values.size
    if isinstance(operator, TwoSidedScaledLinearOperator):
        return _operator_nnz(operator.operator)
    if isinstance(operator, DenseLinearOperator) and not isinstance(
        operator.matrix, jax_core.Tracer
    ):
        return int(np.count_nonzero(np.asarray(operator.matrix)))
    return None


def _operator_storage_bytes(operator: AbstractLinearOperator, /) -> int:
    if isinstance(operator, AbstractSparseLinearOperator):
        storage = operator.sparse_storage()
        return storage.values.nbytes + storage.indices.nbytes + storage.indptr.nbytes
    if isinstance(operator, DenseLinearOperator):
        return operator.matrix.nbytes
    return _array_tree_storage_bytes(operator)


def _hierarchy_limit_rejection(
    policy: SmoothedAggregationPolicy | PairwiseAggregationPolicy,
    operators: list[AbstractLinearOperator],
    /,
) -> str | None:
    dimensions = tuple(operator.source.size for operator in operators)
    if not dimensions or dimensions[0] == 0:
        return None
    grid_complexity = sum(dimensions) / dimensions[0]
    if (
        policy.maximum_grid_complexity is not None
        and grid_complexity > policy.maximum_grid_complexity
    ):
        return f"Grid complexity {grid_complexity:.6g} exceeds limit {policy.maximum_grid_complexity:.6g}."
    if policy.maximum_operator_complexity is not None:
        nonzeros = tuple(_operator_nnz(operator) for operator in operators)
        counts = tuple(value for value in nonzeros if value is not None)
        if len(counts) == len(nonzeros) and counts[0]:
            operator_complexity = sum(int(value) for value in counts) / int(counts[0])
            if operator_complexity > policy.maximum_operator_complexity:
                return f"Operator complexity {operator_complexity:.6g} exceeds limit {policy.maximum_operator_complexity:.6g}."
    if policy.maximum_level_storage_bytes is not None:
        for index, operator in enumerate(operators):
            storage = _operator_storage_bytes(operator)
            if storage > policy.maximum_level_storage_bytes:
                return f"Level {index} storage {storage} bytes exceeds limit {policy.maximum_level_storage_bytes}."
    return None


def _compatible_relaxation_factor(
    matrix: sp.csr_matrix,
    tentative: sp.csr_matrix,
    /,
    *,
    weight: float,
) -> float:
    probe = _deterministic_probe(matrix.shape[0])
    coefficients = tentative.conjugate().transpose() @ probe
    error = probe - tentative @ coefficients
    norm = float(np.linalg.norm(error))
    if norm == 0.0:
        return 0.0
    relaxed = error - weight * (matrix @ error) / matrix.diagonal()
    return float(np.linalg.norm(relaxed) / norm)


def _operator_pattern_fingerprint(
    operator: AbstractLinearOperator,
    /,
) -> str:
    if isinstance(operator, AbstractSparseLinearOperator):
        storage = operator.sparse_storage()
        return canonical_fingerprint(
            {
                "kind": "canonical-csr-pattern",
                "shape": list(storage.shape),
                "indices": array_tree_fingerprint(storage.indices),
                "indptr": array_tree_fingerprint(storage.indptr),
                "source": operator.source.space_id,
                "target": operator.target.space_id,
            }
        )
    if isinstance(operator, TwoSidedScaledLinearOperator):
        return canonical_fingerprint(
            {
                "kind": "two-sided-scaled-pattern",
                "operator": _operator_pattern_fingerprint(operator.operator),
                "source": operator.source.space_id,
                "target": operator.target.space_id,
            }
        )
    if isinstance(operator, DenseLinearOperator):
        return canonical_fingerprint(
            {
                "kind": "dense-storage-pattern",
                "shape": list(operator.matrix.shape),
                "dtype": np.dtype(operator.matrix.dtype).str,
                "source": operator.source.space_id,
                "target": operator.target.space_id,
            }
        )
    return canonical_fingerprint(
        {
            "kind": "matrix-free-composition-pattern",
            "operator": operator.operator_id,
            "source": operator.source.space_id,
            "target": operator.target.space_id,
        }
    )


def _check_dense_budget(
    entries: int,
    itemsize: int,
    policy: MaterializationPolicy,
    /,
) -> None:
    if entries > policy.max_entries:
        raise LinearCapabilityError(
            f"Dense Galerkin setup requires {entries} entries, exceeding the "
            f"materialization limit {policy.max_entries}."
        )
    required_bytes = int(entries) * int(itemsize)
    if required_bytes > policy.max_bytes:
        raise LinearCapabilityError(
            f"Dense Galerkin setup requires {required_bytes} bytes, exceeding the "
            f"materialization limit {policy.max_bytes}."
        )


def _csr_bytes(matrix: sp.csr_matrix, /) -> int:
    return matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes


def _coarse_scaling_storage_bytes(
    operators: tuple[AbstractLinearOperator, ...],
    scaling: CoarseCorrectionScalingKind,
    /,
) -> int:
    match scaling:
        case "none":
            return 0
        case "rayleigh-jacobi":
            return sum(
                operator.source.size * _coordinate_dtype(operator.source).itemsize
                for operator in operators[:-1]
            )
        case _ as unreachable:
            assert_never(unreachable)


def _coarse_scaling_apply_workspace_bytes(
    operators: tuple[AbstractLinearOperator, ...],
    scaling: CoarseCorrectionScalingKind,
    /,
) -> int:
    match scaling:
        case "none":
            vectors = 4
        case "rayleigh-jacobi":
            vectors = 6
        case _ as unreachable:
            assert_never(unreachable)
    return sum(
        vectors * operator.source.size * _coordinate_dtype(operator.source).itemsize
        for operator in operators[:-1]
    )


def _validate_int_bound(value: int, name: str, /, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value


def _validate_optional_complexity_limit(
    value: float | None, name: str, /
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real number or None, not bool.")
    limit = float(value)
    if not np.isfinite(limit) or limit < 1.0:
        raise ValueError(f"{name} must be finite and at least one.")
    return limit


def _validate_optional_positive_int(value: int | None, name: str, /) -> int | None:
    if value is None:
        return None
    return _validate_int_bound(value, name, minimum=1)


@final
class PairwiseAggregationPolicy(StrictModule):
    """Deterministic multi-pass merged pairwise-aggregation controls."""

    merge_levels: int = eqx.field(static=True)
    strength_threshold: float = eqx.field(static=True)
    matching_strategy: PairwiseMatchingKind = eqx.field(static=True)
    max_levels: int = eqx.field(static=True)
    minimum_coarse_size: int = eqx.field(static=True)
    pre_smoothing: int = eqx.field(static=True)
    post_smoothing: int = eqx.field(static=True)
    maximum_grid_complexity: float | None = eqx.field(static=True)
    maximum_operator_complexity: float | None = eqx.field(static=True)
    maximum_level_storage_bytes: int | None = eqx.field(static=True)
    block_size: int = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        merge_levels: int = 2,
        strength_threshold: float = 0.25,
        matching_strategy: PairwiseMatchingKind = "heavy-edge",
        max_levels: int = 10,
        minimum_coarse_size: int = 8,
        pre_smoothing: int = 1,
        post_smoothing: int = 1,
        maximum_grid_complexity: float | None = None,
        maximum_operator_complexity: float | None = None,
        maximum_level_storage_bytes: int | None = None,
        block_size: int = 1,
    ) -> None:
        merges = _validate_int_bound(merge_levels, "merge_levels", minimum=1)
        if isinstance(strength_threshold, bool):
            raise TypeError("strength_threshold must be a real number, not bool.")
        threshold = float(strength_threshold)
        if not np.isfinite(threshold) or threshold < 0.0 or threshold > 1.0:
            raise ValueError("strength_threshold must lie in [0, 1].")
        strategy = parse(matching_strategy, PairwiseMatchingKind, "matching_strategy")
        levels = _validate_int_bound(max_levels, "max_levels", minimum=2)
        coarse_size = _validate_int_bound(
            minimum_coarse_size, "minimum_coarse_size", minimum=1
        )
        pre = _validate_int_bound(pre_smoothing, "pre_smoothing", minimum=0)
        post = _validate_int_bound(post_smoothing, "post_smoothing", minimum=0)
        grid_limit = _validate_optional_complexity_limit(
            maximum_grid_complexity, "maximum_grid_complexity"
        )
        operator_limit = _validate_optional_complexity_limit(
            maximum_operator_complexity, "maximum_operator_complexity"
        )
        level_byte_limit = _validate_optional_positive_int(
            maximum_level_storage_bytes, "maximum_level_storage_bytes"
        )
        block = _validate_int_bound(block_size, "block_size", minimum=1)
        payload: dict[str, object] = {
            "kind": "pairwise-aggregation-policy",
            "merge_levels": merges,
            "strength_threshold": threshold,
            "matching_strategy": strategy,
            "max_levels": levels,
            "minimum_coarse_size": coarse_size,
            "pre_smoothing": pre,
            "post_smoothing": post,
            "maximum_grid_complexity": grid_limit,
            "maximum_operator_complexity": operator_limit,
            "maximum_level_storage_bytes": level_byte_limit,
        }
        if block != 1:
            payload["block_size"] = block
        self.merge_levels = merges
        self.strength_threshold = threshold
        self.matching_strategy = strategy
        self.max_levels = levels
        self.minimum_coarse_size = coarse_size
        self.pre_smoothing = pre
        self.post_smoothing = post
        self.maximum_grid_complexity = grid_limit
        self.maximum_operator_complexity = operator_limit
        self.maximum_level_storage_bytes = level_byte_limit
        self.block_size = block
        self.policy_id = canonical_fingerprint(payload)


def _filter_strength_matrix(
    matrix: sp.csr_matrix,
    threshold: float,
    strategy: PairwiseMatchingKind,
    /,
) -> tuple[sp.csr_matrix, np.ndarray | None]:
    canonical = matrix.tocsr(copy=True)
    canonical.sum_duplicates()
    canonical.sort_indices()
    dimension = canonical.shape[0]
    if sparse_cpu_available() and canonical.dtype in _NATIVE_AMG_DTYPES:
        mode = (
            AmgStrengthMode.PAIRWISE_HEAVY_EDGE
            if strategy == "heavy-edge"
            else AmgStrengthMode.PAIRWISE_NOTAY_DOUBLE
        )
        out_indptr, out_indices, out_weights, in_degree = amg_strength_graph(
            mode,
            dimension,
            canonical.indptr,
            canonical.indices,
            canonical.data,
            threshold=threshold,
        )
        if out_indices.size == 0 and (in_degree is None or not np.any(in_degree)):
            return sp.csr_matrix((dimension, dimension), dtype=np.float64), None
        return (
            sp.csr_matrix(
                (out_weights, out_indices, out_indptr),
                shape=(dimension, dimension),
            ),
            in_degree,
        )
    coo = canonical.tocoo()
    off_diagonal = coo.row != coo.col
    rows = coo.row[off_diagonal]
    columns = coo.col[off_diagonal]
    magnitudes = np.abs(coo.data[off_diagonal]).astype(np.float64, copy=False)
    nonzero = magnitudes > 0.0
    rows = rows[nonzero]
    columns = columns[nonzero]
    magnitudes = magnitudes[nonzero]
    if rows.size == 0:
        return sp.csr_matrix((dimension, dimension), dtype=np.float64), None
    raw_abs = sp.coo_matrix(
        (magnitudes, (rows, columns)), shape=(dimension, dimension)
    ).tocsr()
    sym_weights = (raw_abs + raw_abs.transpose()).tocsr()
    sym_weights.sum_duplicates()
    sym_weights.sort_indices()
    match strategy:
        case "heavy-edge":
            sym_coo = sym_weights.tocoo()
            row_max = np.zeros((dimension,), dtype=np.float64)
            np.maximum.at(row_max, sym_coo.row, sym_coo.data)
            scales = np.sqrt(row_max[sym_coo.row]) * np.sqrt(row_max[sym_coo.col])
            keep = (sym_coo.data >= threshold * scales) & (sym_coo.data > 0.0)
            strength = sp.coo_matrix(
                (sym_coo.data[keep], (sym_coo.row[keep], sym_coo.col[keep])),
                shape=(dimension, dimension),
            ).tocsr()
            strength.sort_indices()
            return strength, None
        case "notay-double":
            row_max = np.zeros((dimension,), dtype=np.float64)
            np.maximum.at(row_max, rows, magnitudes)
            strong = magnitudes >= threshold * row_max[rows]
            strong_count = np.count_nonzero(strong)
            directed = sp.coo_matrix(
                (
                    np.ones((strong_count,), dtype=np.float64),
                    (rows[strong], columns[strong]),
                ),
                shape=(dimension, dimension),
            ).tocsr()
            in_degree = np.asarray(directed.sum(axis=0)).reshape((-1,)).astype(np.int64)
            mask = (directed + directed.transpose()).tocsr()
            mask.data[:] = 1.0
            strength = sym_weights.multiply(mask).tocsr()
            strength.eliminate_zeros()
            strength.sort_indices()
            return strength, in_degree
        case _ as unreachable:
            assert_never(unreachable)


def _pairwise_strength_and_priority(
    matrix: sp.csr_matrix,
    threshold: float,
    strategy: PairwiseMatchingKind,
    block_size: int = 1,
    /,
) -> tuple[sp.csr_matrix, np.ndarray | None]:
    if block_size > 1:
        if matrix.shape[0] % block_size != 0:
            raise LinearCapabilityError(
                f"Level dimension {matrix.shape[0]} must be divisible by "
                f"block_size {block_size}."
            )
        block_offsets = np.arange(0, matrix.shape[0] + 1, block_size, dtype=np.int64)
        amalgamated = _amalgamate_block_strength_graph(matrix, block_offsets, 0.0)
        if amalgamated.data.size and not np.all(np.isfinite(amalgamated.data)):
            finite_mask = np.isfinite(amalgamated.data)
            peak = (
                float(np.max(amalgamated.data[finite_mask]))
                if np.any(finite_mask)
                else 1.0
            )
            replacement = peak * 1.0e6 if peak > 0.0 else 1.0
            amalgamated.data = np.where(finite_mask, amalgamated.data, replacement)
        return _filter_strength_matrix(amalgamated, threshold, strategy)
    return _filter_strength_matrix(matrix, threshold, strategy)


def _pairwise_strength_graph(
    matrix: sp.csr_matrix,
    threshold: float,
    strategy: PairwiseMatchingKind,
    block_size: int = 1,
    /,
) -> sp.csr_matrix:
    """Symmetrized strong-coupling graph for deterministic pairwise matching."""
    strength, _ = _pairwise_strength_and_priority(matrix, threshold, strategy, block_size)
    return strength


def _pairwise_match_pass(
    strength_csr: sp.csr_matrix,
    /,
    *,
    drop_isolated: bool = True,
    node_priority: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Deterministic greedy heavy-edge matching ordered by ascending strong degree."""
    strength = strength_csr.tocsr(copy=True)
    strength.setdiag(0.0)
    strength.eliminate_zeros()
    strength.sort_indices()
    dimension = strength.shape[0]
    if dimension == 0:
        return np.empty((0,), dtype=np.int64), 0
    if sparse_cpu_available():
        return amg_pairwise_match(
            dimension,
            strength.indptr,
            strength.indices,
            strength.data,
            drop_isolated=drop_isolated,
            node_priority=node_priority,
        )
    indptr = strength.indptr.tolist()
    indices = strength.indices.tolist()
    weights = strength.data.tolist()
    degrees = [indptr[node + 1] - indptr[node] for node in range(dimension)]
    order = (
        [node for node in range(dimension) if degrees[node] > 0]
        if drop_isolated
        else list(range(dimension))
    )
    if node_priority is not None:
        priority = node_priority.tolist()
        order.sort(key=lambda node: (priority[node], degrees[node], node))
    else:
        order.sort(key=lambda node: (degrees[node], node))
    aggregate = [-1] * dimension
    count = 0
    for node in order:
        if aggregate[node] >= 0:
            continue
        best_neighbor = -1
        best_weight = -1.0
        for position in range(indptr[node], indptr[node + 1]):
            neighbor = indices[position]
            if aggregate[neighbor] < 0 and weights[position] > best_weight:
                best_neighbor = neighbor
                best_weight = weights[position]
        aggregate[node] = count
        if best_neighbor >= 0:
            aggregate[best_neighbor] = count
        count += 1
    return np.asarray(aggregate, dtype=np.int64), count


def _contract_strength_graph(
    strength_csr: sp.csr_matrix,
    aggregate: np.ndarray,
    n_coarse: int,
    /,
) -> sp.csr_matrix:
    """Contract a scalar strength graph via lightweight boolean restriction."""
    active = aggregate >= 0
    columns = np.nonzero(active)[0]
    rows = aggregate[active]
    restrict = sp.csr_matrix(
        (np.ones((rows.size,), dtype=np.float64), (rows, columns)),
        shape=(n_coarse, strength_csr.shape[0]),
    )
    if sparse_cpu_available() and strength_csr.dtype in _NATIVE_AMG_DTYPES:
        restrict.sort_indices()
        prolong = restrict.transpose().tocsr()
        prolong.sort_indices()
        canonical = strength_csr.tocsr(copy=False)
        canonical.sum_duplicates()
        canonical.sort_indices()
        out_indptr, out_indices, out_values = amg_galerkin_rap(
            r_rows=n_coarse,
            a_rows=canonical.shape[0],
            a_cols=canonical.shape[1],
            p_cols=n_coarse,
            r_indptr=restrict.indptr,
            r_indices=restrict.indices,
            r_values=restrict.data,
            a_indptr=canonical.indptr,
            a_indices=canonical.indices,
            a_values=canonical.data,
            p_indptr=prolong.indptr,
            p_indices=prolong.indices,
            p_values=prolong.data,
            drop_zeros=True,
            parallelism=4 if n_coarse >= 512 else 1,
        )
        contracted = sp.csr_matrix(
            (out_values, out_indices, out_indptr),
            shape=(n_coarse, n_coarse),
        )
    else:
        contracted = (restrict @ strength_csr @ restrict.T).tocsr()
    contracted.setdiag(0.0)
    contracted.eliminate_zeros()
    contracted.sum_duplicates()
    contracted.sort_indices()
    return contracted


def _merged_pairwise_aggregates(
    matrix: sp.csr_matrix,
    *,
    merge_levels: int,
    threshold: float,
    strategy: PairwiseMatchingKind,
    block_size: int = 1,
    minimum_coarse_size: int = 1,
) -> tuple[np.ndarray, int]:
    """Compose up to ``merge_levels`` pairwise passes by pure index composition."""
    strength, priority = _pairwise_strength_and_priority(
        matrix, threshold, strategy, block_size
    )
    step_agg, n_coarse = _pairwise_match_pass(
        strength,
        drop_isolated=True,
        node_priority=priority,
    )
    merged = step_agg
    current_graph = strength
    n_nodes = strength.shape[0]
    if 0 < n_coarse < n_nodes:
        for _ in range(1, merge_levels):
            if n_coarse * block_size <= minimum_coarse_size:
                break
            contracted = _contract_strength_graph(current_graph, step_agg, n_coarse)
            next_agg, n_next = _pairwise_match_pass(contracted, drop_isolated=False)
            if n_next == 0 or n_next >= n_coarse:
                break
            merged = np.where(merged >= 0, next_agg[np.maximum(merged, 0)], -1)
            step_agg = next_agg
            current_graph = contracted
            n_coarse = n_next
    dof_aggregate = np.repeat(merged, block_size) if block_size > 1 else merged
    return dof_aggregate, n_coarse


def _injection_prolongator(
    aggregate: np.ndarray,
    *,
    block_size: int = 1,
    dtype: DTypeLike = np.float64,
) -> sp.csr_matrix:
    """Exact piecewise-constant boolean injection CSR prolongator."""
    labels = np.asarray(aggregate, dtype=np.int64)
    if labels.ndim != 1 or labels.size % block_size != 0:
        raise ValueError(
            "Aggregate assignment must be 1D with length divisible by block_size."
        )
    if block_size > 1:
        grouped = labels.reshape((-1, block_size))
        super_agg = grouped[:, 0]
        if not np.all(grouped == super_agg[:, None]):
            raise ValueError(
                "Block aggregate assignment must be uniform across each nodal block."
            )
    else:
        super_agg = labels
    active_nodes = np.nonzero(super_agg >= 0)[0]
    n_coarse_nodes = int(super_agg.max()) + 1 if active_nodes.size > 0 else 0
    offsets = np.arange(block_size, dtype=np.int64)
    rows = (active_nodes[:, None] * block_size + offsets[None, :]).reshape((-1,))
    columns = (super_agg[active_nodes, None] * block_size + offsets[None, :]).reshape(
        (-1,)
    )
    data = np.ones((rows.size,), dtype=np.dtype(dtype))
    prolongator = sp.csr_matrix(
        (data, (rows, columns)),
        shape=(labels.size, n_coarse_nodes * block_size),
    )
    prolongator.sum_duplicates()
    prolongator.sort_indices()
    return prolongator


@final
class PairwiseAggregationHierarchyBuilder(AbstractPreconditionerBuilder):
    """Host-setup deterministic merged pairwise aggregation for explicit operators."""

    policy: PairwiseAggregationPolicy = fixed_field()
    smoother: PreconditionerSource
    coarse_solver: PreconditionerSource
    properties: PreconditionerProperties = fixed_field()
    cycle_policy: MultigridCyclePolicy = fixed_field()
    refresh_mode: MultigridRefreshMode = eqx.field(static=True)
    assembly: SparseAssemblyPolicy | None
    _properties_supplied: bool = eqx.field(static=True)
    _builder_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        policy: PairwiseAggregationPolicy,
        smoother: PreconditionerSource,
        coarse_solver: PreconditionerSource,
        /,
        *,
        properties: PreconditionerProperties | None = None,
        cycle_policy: MultigridCyclePolicy | None = None,
        refresh_mode: MultigridRefreshMode = "rebuild-all",
        assembly: SparseAssemblyPolicy | None = None,
    ) -> None:
        _validate_preconditioner_source(smoother)
        _validate_preconditioner_source(coarse_solver)
        properties_ = PreconditionerProperties() if properties is None else properties
        cycle_policy_ = MultigridCyclePolicy() if cycle_policy is None else cycle_policy
        _validate_scaling_properties(properties, cycle_policy_.coarse_correction_scaling)
        mode = _refresh_mode(refresh_mode)
        self.policy = policy
        self.smoother = smoother
        self.coarse_solver = coarse_solver
        self.properties = properties_
        self.cycle_policy = cycle_policy_
        self.refresh_mode = mode
        self.assembly = assembly
        self._properties_supplied = properties is not None
        self._builder_id = canonical_fingerprint(
            {
                "kind": "pairwise-aggregation-hierarchy-builder",
                "policy": policy.policy_id,
                "smoother": _source_identifier(smoother),
                "coarse_solver": _source_identifier(coarse_solver),
                "properties": _preconditioner_properties_payload(properties_),
                "properties_supplied": properties is not None,
                "refresh_mode": mode,
                "cycle": cycle_policy_.cycle_id,
                "assembly": _sparse_assembly_policy_payload(assembly),
            }
        )

    @property
    def builder_id(self) -> str:
        return self._builder_id

    @property
    def default_refresh(self) -> PreconditionerRefreshPolicy:
        return "numeric"

    def properties_for(
        self,
        setup_operator: AbstractLinearOperator,
        /,
    ) -> PreconditionerProperties:
        _validate_pairwise_operator(setup_operator)
        components = (
            _source_properties(self.smoother, setup_operator),
            _source_properties(self.coarse_solver, setup_operator),
        )
        match self.cycle_policy.coarse_correction_scaling:
            case "rayleigh-jacobi":
                return _nonstationary_nonlinear_properties()
            case "none":
                return _composition_properties(
                    components,
                    self.properties if self._properties_supplied else None,
                )
            case _ as unreachable:
                assert_never(unreachable)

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
        _validate_endomorphism(setup_operator)
        if materialization is not None and not isinstance(
            materialization, MaterializationPolicy
        ):
            raise TypeError("materialization must be a MaterializationPolicy or None.")
        ineligible = _pairwise_operator_ineligibility(self.policy, setup_operator)
        if ineligible is not None:
            return PlannedPreconditionerSetup(
                PreconditionerCostEstimate(
                    component=self.builder_id,
                    accepted=False,
                    reason=ineligible,
                )
            )
        reuse = _pairwise_aggregation_reuse(self, setup_operator, None)
        try:
            levels = _build_pairwise_aggregation_levels(
                self,
                setup_operator,
                materialization,
                invalidation=reuse.invalidation,
            )
        except LinearCapabilityError as error:
            # A refused construction is this estimate's declared rejection.
            return PlannedPreconditionerSetup(
                PreconditionerCostEstimate(
                    component=self.builder_id,
                    accepted=False,
                    reason=str(error),
                )
            )
        cost = _pairwise_aggregation_cost(self, levels)
        content_id = _planned_setup_key(self.builder_id, setup_operator, materialization)
        if content_id is None:
            return PlannedPreconditionerSetup(cost)
        return PlannedPreconditionerSetup(
            cost, construction=levels, content_id=content_id
        )

    def prepare_hierarchy(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy,
    ) -> MultigridHierarchy:
        self.properties_for(setup_operator)
        return self._prepare_hierarchy(
            setup_operator,
            materialization=materialization,
            old_hierarchy=None,
        )

    def prepare(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy,
    ) -> AbstractPreconditioner:
        return MultigridPreconditioner(
            self.prepare_hierarchy(setup_operator, materialization=materialization),
            cycle_policy=self.cycle_policy,
        )

    def prepare_planned(
        self,
        planned: PlannedPreconditionerSetup,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy,
    ) -> AbstractPreconditioner:
        self.properties_for(setup_operator)
        construction = planned.construction_for(
            _planned_setup_key(self.builder_id, setup_operator, materialization)
        )
        return MultigridPreconditioner(
            self._prepare_hierarchy(
                setup_operator,
                materialization=materialization,
                old_hierarchy=None,
                planned_levels=(
                    construction
                    if isinstance(construction, _PairwiseAggregationLevels)
                    else None
                ),
            ),
            cycle_policy=self.cycle_policy,
        )

    def refresh(
        self,
        preconditioner: AbstractPreconditioner,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy,
    ) -> AbstractPreconditioner:
        if not isinstance(preconditioner, MultigridPreconditioner):
            raise TypeError(
                "Pairwise-aggregation refresh requires a MultigridPreconditioner."
            )
        self.properties_for(setup_operator)
        hierarchy = self._prepare_hierarchy(
            setup_operator,
            materialization=materialization,
            old_hierarchy=preconditioner.hierarchy,
        )
        return MultigridPreconditioner(hierarchy, cycle_policy=self.cycle_policy)

    def _prepare_hierarchy(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy,
        old_hierarchy: MultigridHierarchy | None,
        planned_levels: _PairwiseAggregationLevels | None = None,
    ) -> MultigridHierarchy:
        reuse = _pairwise_aggregation_reuse(self, setup_operator, old_hierarchy)
        levels = planned_levels
        discarded: tuple[str, ...] = ()
        if reuse.mode in ("reuse-transfers", "reuse-symbolic-sparse-products"):
            refreshed = _refresh_pairwise_aggregation_levels(
                self, setup_operator, materialization, reuse
            )
            if isinstance(refreshed, _PairwiseAggregationLevels):
                levels = refreshed
            else:
                discarded = refreshed
                reuse = _PairwiseAggregationReuse(
                    "rebuild-all", "reuse-invalidated-dependent-pattern-change;"
                )
        if levels is None:
            levels = _build_pairwise_aggregation_levels(
                self,
                setup_operator,
                materialization,
                reused_assignments=(
                    reuse.assignments if reuse.mode == "reuse-aggregates" else ()
                ),
                reused_patterns=reuse.patterns,
                invalidation=reuse.invalidation,
                prior_decisions=discarded,
            )
        reusable_levels = (
            old_hierarchy is not None
            and self.refresh_mode != "rebuild-all"
            and tuple(_operator_pattern_fingerprint(value) for value in levels.operators)
            == old_hierarchy.diagnostics.operator_pattern_fingerprints
        )
        return _prepare_levels_from_operators(
            levels.operators,
            levels.transfers,
            (self.smoother,) * len(levels.transfers),
            self.coarse_solver,
            materialization=materialization,
            supplied_properties=(self.properties if self._properties_supplied else None),
            pre_smoothing=self.policy.pre_smoothing,
            post_smoothing=self.policy.post_smoothing,
            builder_id=self.builder_id,
            construction_modes=levels.construction_modes,
            reuse_decisions=levels.decisions,
            setup_workspace_bytes=levels.workspace_bytes,
            aggregate_assignments=levels.assignments,
            sparse_assemblies=levels.sparse_assemblies,
            estimates=levels.estimates,
            prolongation_spectral_radii=(),
            previous_levels=(
                old_hierarchy.levels
                if old_hierarchy is not None and reusable_levels
                else ()
            ),
            coarse_correction_scaling=self.cycle_policy.coarse_correction_scaling,
        )


class _PairwiseAggregationReuse(NamedTuple):
    mode: MultigridRefreshMode
    invalidation: str
    patterns: tuple[str, ...] = ()
    assignments: tuple[tuple[int, ...], ...] = ()
    transfers: tuple[tuple[AbstractLinearOperator, AbstractLinearOperator], ...] = ()
    sparse_assemblies: tuple[PreparedSparseAssembly | None, ...] = ()
    workspace_bytes: int = 0


class _PairwiseAggregationLevels(NamedTuple):
    operators: tuple[AbstractLinearOperator, ...]
    transfers: tuple[tuple[AbstractLinearOperator, AbstractLinearOperator], ...]
    assignments: tuple[tuple[int, ...], ...]
    construction_modes: tuple[str, ...]
    sparse_assemblies: tuple[PreparedSparseAssembly | None, ...]
    estimates: tuple[PreconditionerCostEstimate, ...] | None
    decisions: tuple[str, ...]
    workspace_bytes: int
    stop_reason: str
    fallback_reasons: tuple[str, ...]


def _validate_pairwise_operator(operator: AbstractLinearOperator, /) -> None:
    _validate_endomorphism(operator)
    if not (
        isinstance(operator, (DenseLinearOperator, AbstractSparseLinearOperator))
        or _is_scaled_sparse_operator(operator)
    ):
        raise LinearCapabilityError(
            "Pairwise aggregation requires an explicit dense or canonical sparse "
            "operator; matrix-free setup is not supported."
        )
    if not isinstance(operator.source, ArraySpace):
        raise LinearCapabilityError(
            "Pairwise aggregation requires an ArraySpace coordinate layout."
        )
    if isinstance(operator, AbstractSparseLinearOperator):
        storage = operator.sparse_storage()
        if not storage.canonical or not storage.sorted_indices:
            raise LinearCapabilityError(
                "Pairwise aggregation requires canonical sorted CSR storage."
            )


def _pairwise_operator_ineligibility(
    policy: PairwiseAggregationPolicy,
    operator: AbstractLinearOperator,
    /,
) -> str | None:
    explicit = isinstance(
        operator, (DenseLinearOperator, AbstractSparseLinearOperator)
    ) or _is_scaled_sparse_operator(operator)
    canonical_sparse = (
        _is_canonical_sparse(operator)
        if isinstance(operator, AbstractSparseLinearOperator)
        else True
    )
    if (
        not explicit
        or not isinstance(operator.source, ArraySpace)
        or not canonical_sparse
    ):
        return (
            "pairwise aggregation requires an explicit dense/canonical-CSR "
            "ArraySpace operator"
        )
    if operator.source.size <= policy.minimum_coarse_size:
        return (
            "pairwise aggregation requires a fine dimension above "
            f"minimum_coarse_size ({policy.minimum_coarse_size}; "
            "stop:minimum-coarse-size)"
        )
    return None


def _pairwise_aggregation_reuse(
    builder: PairwiseAggregationHierarchyBuilder,
    setup_operator: AbstractLinearOperator,
    old_hierarchy: MultigridHierarchy | None,
    /,
) -> _PairwiseAggregationReuse:
    requested = builder.refresh_mode
    if requested == "rebuild-all":
        return _PairwiseAggregationReuse(requested, "")
    if old_hierarchy is None:
        return _PairwiseAggregationReuse(
            "rebuild-all", "initial-prepare-no-reusable-state;"
        )
    diagnostics = old_hierarchy.diagnostics
    if diagnostics.reuse_dependency_fingerprint != builder.builder_id:
        return _PairwiseAggregationReuse(
            "rebuild-all", "reuse-invalidated-builder-dependency-change;"
        )
    patterns = diagnostics.operator_pattern_fingerprints
    if not patterns or patterns[0] != _operator_pattern_fingerprint(setup_operator):
        return _PairwiseAggregationReuse(
            "rebuild-all", "reuse-invalidated-pattern-change;"
        )
    assignments = diagnostics.aggregate_assignments
    if requested == "reuse-aggregates":
        if not assignments:
            return _PairwiseAggregationReuse(
                "rebuild-all", "reuse-invalidated-missing-aggregate-state;"
            )
        return _PairwiseAggregationReuse(
            requested, "", patterns=patterns, assignments=assignments
        )
    transfers = tuple(
        (level.restriction, level.prolongation)
        for level in old_hierarchy.levels[:-1]
        if level.restriction is not None and level.prolongation is not None
    )
    if (
        len(transfers) != len(old_hierarchy.levels) - 1
        or len(assignments) != len(transfers)
        or len(patterns) != len(transfers) + 1
    ):
        return _PairwiseAggregationReuse(
            "rebuild-all", "reuse-invalidated-missing-transfer-dependencies;"
        )
    return _PairwiseAggregationReuse(
        requested,
        "",
        patterns=patterns,
        assignments=assignments,
        transfers=transfers,
        sparse_assemblies=old_hierarchy.sparse_assemblies,
        workspace_bytes=diagnostics.setup_workspace_bytes,
    )


def _refresh_pairwise_aggregation_levels(
    builder: PairwiseAggregationHierarchyBuilder,
    setup_operator: AbstractLinearOperator,
    materialization: MaterializationPolicy,
    reuse: _PairwiseAggregationReuse,
    /,
) -> _PairwiseAggregationLevels | tuple[str, ...]:
    """Recompute coarse values over reused transfers without host value reads."""
    symbolic = reuse.mode == "reuse-symbolic-sparse-products"
    operators: list[AbstractLinearOperator] = [setup_operator]
    modes: list[str] = []
    assemblies: list[PreparedSparseAssembly | None] = []
    decisions: list[str] = []
    workspace = reuse.workspace_bytes
    final = len(reuse.transfers) - 1
    for index, (restriction, prolongation) in enumerate(reuse.transfers):
        current = operators[-1]
        _validate_transfer_pair(current, restriction, prolongation, index)
        previous = reuse.sparse_assemblies[index] if symbolic else None
        if previous is None:
            construction = _construct_galerkin_operator(
                current,
                restriction,
                prolongation,
                materialization,
                role=f"pairwise-coarse-{index}",
                assembly=builder.assembly,
                resident_operators=(
                    *operators,
                    *(value for pair in reuse.transfers[: index + 1] for value in pair),
                ),
                allow_matrix_free=index == final,
            )
            if construction.mode == "matrix-free-composition" and index != final:
                raise LinearCapabilityError(
                    "Generated Galerkin setup requires an explicit coarse operator "
                    f"before the next setup level: {construction.fallback_reason}"
                )
            product = "coarse-values-recomputed"
        else:
            construction = _refresh_galerkin_operator(
                current, restriction, prolongation, previous
            )
            product = "sparse-route-reused;coarse-values-refreshed"
        operators.append(construction.operator)
        rejection = _hierarchy_limit_rejection(builder.policy, operators)
        if rejection is not None:
            raise LinearCapabilityError(rejection)
        modes.append(construction.mode)
        assemblies.append(construction.sparse_assembly if symbolic else None)
        decisions.append(
            f"level-{index}:{reuse.invalidation}aggregates-reused;transfers-reused;{product}"
        )
        workspace = max(workspace, construction.workspace_bytes)
    if tuple(_operator_pattern_fingerprint(value) for value in operators) != (
        reuse.patterns
    ):
        return (*decisions, "reuse-transfers:discarded-after-dependent-pattern-change")
    return _PairwiseAggregationLevels(
        operators=tuple(operators),
        transfers=reuse.transfers,
        assignments=reuse.assignments,
        construction_modes=tuple(modes),
        sparse_assemblies=tuple(assemblies),
        estimates=None,
        decisions=(*decisions, "stop:reused-transfer-depth"),
        workspace_bytes=workspace,
        stop_reason="reused-transfer-depth",
        fallback_reasons=(),
    )


def _resolve_pairwise_level_aggregates(
    policy: PairwiseAggregationPolicy,
    current_operator: AbstractLinearOperator,
    current_matrix: sp.csr_matrix,
    index: int,
    reuse_aggregates: bool,
    reused_assignments: tuple[tuple[int, ...], ...],
    reused_patterns: tuple[str, ...],
    invalidation: str,
    /,
) -> tuple[np.ndarray, int, bool, str, str]:
    dimension = current_operator.source.size
    if reuse_aggregates and (
        index >= len(reused_patterns)
        or _operator_pattern_fingerprint(current_operator) != reused_patterns[index]
    ):
        reuse_aggregates = False
        invalidation = f"reuse-invalidated-level-{index}-pattern-change;"
    if reuse_aggregates:
        aggregate = np.asarray(reused_assignments[index], dtype=np.int64)
        _validate_aggregate_assignment(aggregate, dimension)
        return (
            aggregate,
            aggregate.nbytes,
            reuse_aggregates,
            invalidation,
            "aggregates-reused",
        )
    aggregate, _ = _merged_pairwise_aggregates(
        current_matrix,
        merge_levels=policy.merge_levels,
        threshold=policy.strength_threshold,
        strategy=policy.matching_strategy,
        block_size=policy.block_size,
        minimum_coarse_size=policy.minimum_coarse_size,
    )
    return (
        aggregate,
        _csr_bytes(current_matrix) + aggregate.nbytes,
        reuse_aggregates,
        invalidation,
        "aggregates-rebuilt",
    )


def _pairwise_aggregation_transition(
    builder: PairwiseAggregationHierarchyBuilder,
    operator: AbstractLinearOperator,
    aggregate: np.ndarray,
    index: int,
    materialization: MaterializationPolicy | None,
    /,
) -> tuple[AbstractLinearOperator, AbstractLinearOperator, int] | None:
    policy = builder.policy
    prolongator = _injection_prolongator(
        aggregate,
        block_size=policy.block_size,
        dtype=_coordinate_dtype(operator.source),
    )
    if prolongator.shape[1] <= 0 or prolongator.shape[1] >= operator.source.size:
        return None
    identity: dict[str, object] = {
        "builder": builder.builder_id,
        "fine_space": operator.source.space_id,
        "aggregate": aggregate.tolist(),
        "block_size": policy.block_size,
    }
    coarse_space = ArraySpace(
        (prolongator.shape[1],),
        dtype=_coordinate_dtype(operator.source),
        space_id=canonical_fingerprint(
            {"kind": "pairwise-coarse-space", **identity, "level": index + 1}
        ),
    )
    restriction, prolongation, transfer_workspace = _pairing_aware_transfers(
        prolongator,
        coarse_space,
        operator.source,
        materialization,
        transfer_id_payload={**identity, "level": index},
        level=index,
    )
    return restriction, prolongation, max(transfer_workspace, _csr_bytes(prolongator))


def _construct_pairwise_coarse_level(
    builder: PairwiseAggregationHierarchyBuilder,
    current_operator: AbstractLinearOperator,
    restriction: AbstractLinearOperator,
    prolongation: AbstractLinearOperator,
    operators: list[AbstractLinearOperator],
    transfers: list[tuple[AbstractLinearOperator, AbstractLinearOperator]],
    index: int,
    terminal: bool,
    materialization: MaterializationPolicy | None,
    /,
) -> _GalerkinConstruction:
    construction = _construct_galerkin_operator(
        current_operator,
        restriction,
        prolongation,
        materialization,
        role=f"pairwise-coarse-{index}",
        assembly=builder.assembly,
        resident_operators=(
            *operators,
            *(value for pair in transfers for value in pair),
            restriction,
            prolongation,
        ),
        allow_matrix_free=terminal,
    )
    if construction.mode == "matrix-free-composition" and not terminal:
        raise LinearCapabilityError(
            f"level-{index} requires an explicit coarse operator for the next "
            f"pairwise setup level: {construction.fallback_reason}"
        )
    rejection = _hierarchy_limit_rejection(
        builder.policy, [*operators, construction.operator]
    )
    if rejection is not None:
        raise LinearCapabilityError(rejection)
    return construction


def _build_pairwise_aggregation_levels(
    builder: PairwiseAggregationHierarchyBuilder,
    setup_operator: AbstractLinearOperator,
    materialization: MaterializationPolicy | None,
    /,
    *,
    reused_assignments: tuple[tuple[int, ...], ...] = (),
    reused_patterns: tuple[str, ...] = (),
    invalidation: str = "",
    prior_decisions: tuple[str, ...] = (),
) -> _PairwiseAggregationLevels:
    policy = builder.policy
    ineligible = _pairwise_operator_ineligibility(policy, setup_operator)
    if ineligible is not None:
        raise LinearCapabilityError(ineligible)
    rejection = _hierarchy_limit_rejection(policy, [setup_operator])
    if rejection is not None:
        raise LinearCapabilityError(rejection)
    reuse_aggregates = bool(reused_assignments)
    retain_products = builder.refresh_mode == "reuse-symbolic-sparse-products"
    current_operator = setup_operator
    current_matrix = _explicit_host_matrix(setup_operator, builder.assembly)
    operators: list[AbstractLinearOperator] = [setup_operator]
    transfers: list[tuple[AbstractLinearOperator, AbstractLinearOperator]] = []
    assignments: list[tuple[int, ...]] = []
    modes: list[str] = []
    assemblies: list[PreparedSparseAssembly | None] = []
    fallback_reasons: list[str] = []
    decisions = list(prior_decisions)
    workspace = _csr_bytes(current_matrix)
    stop_reason = "maximum-levels"
    transition_limit = policy.max_levels - 1
    for index in range(transition_limit):
        if current_operator.source.size <= policy.minimum_coarse_size:
            stop_reason = "minimum-coarse-size"
            break
        if reuse_aggregates and index >= len(reused_assignments):
            stop_reason = "reused-aggregate-depth"
            break
        (
            aggregate,
            aggregate_workspace,
            reuse_aggregates,
            invalidation,
            aggregate_decision,
        ) = _resolve_pairwise_level_aggregates(
            policy,
            current_operator,
            current_matrix,
            index,
            reuse_aggregates,
            reused_assignments,
            reused_patterns,
            invalidation,
        )
        transition = _pairwise_aggregation_transition(
            builder, current_operator, aggregate, index, materialization
        )
        if transition is None:
            stop_reason = "no-coarsening"
            break
        restriction, prolongation, transfer_workspace = transition
        terminal = (
            prolongation.source.size <= policy.minimum_coarse_size
            or index == transition_limit - 1
        )
        construction = _construct_pairwise_coarse_level(
            builder,
            current_operator,
            restriction,
            prolongation,
            operators,
            transfers,
            index,
            terminal,
            materialization,
        )
        operators.append(construction.operator)
        transfers.append((restriction, prolongation))
        assignments.append(tuple(aggregate.tolist()))
        modes.append(construction.mode)
        assemblies.append(construction.sparse_assembly if retain_products else None)
        if construction.fallback_reason is not None:
            fallback_reasons.append(f"level-{index}:{construction.fallback_reason}")
        decisions.append(
            f"level-{index}:{invalidation}{aggregate_decision};transfers-rebuilt;coarse-values-recomputed"
        )
        workspace = max(
            workspace,
            aggregate_workspace,
            transfer_workspace,
            construction.workspace_bytes,
        )
        current_operator = construction.operator
        if terminal:
            stop_reason = (
                "minimum-coarse-size"
                if current_operator.source.size <= policy.minimum_coarse_size
                else "maximum-levels"
            )
            break
        current_matrix = _explicit_host_matrix(current_operator)
    if len(operators) == 1:
        raise LinearCapabilityError(
            "Pairwise aggregation could not produce a smaller coarse level under "
            f"the configured stopping policy (stop:{stop_reason})."
        )
    estimates = _pairwise_aggregation_estimates(
        builder, tuple(operators), tuple(modes), materialization, stop_reason
    )
    decisions.append(f"stop:{stop_reason}")
    return _PairwiseAggregationLevels(
        operators=tuple(operators),
        transfers=tuple(transfers),
        assignments=tuple(assignments),
        construction_modes=tuple(modes),
        sparse_assemblies=tuple(assemblies),
        estimates=estimates,
        decisions=tuple(decisions),
        workspace_bytes=workspace,
        stop_reason=stop_reason,
        fallback_reasons=tuple(fallback_reasons),
    )


def _pairwise_aggregation_estimates(
    builder: PairwiseAggregationHierarchyBuilder,
    operators: tuple[AbstractLinearOperator, ...],
    modes: tuple[str, ...],
    materialization: MaterializationPolicy | None,
    stop_reason: str,
    /,
) -> tuple[PreconditionerCostEstimate, ...]:
    estimates: list[PreconditionerCostEstimate] = []
    for index, operator in enumerate(operators):
        coarse = index == len(operators) - 1
        source = builder.coarse_solver if coarse else builder.smoother
        role = "coarse solver" if coarse else "smoother"
        route = "input-operator" if index == 0 else modes[index - 1]
        if isinstance(source, AbstractPreconditioner) and not (
            source.space.compatible(operator.source)
        ):
            raise LinearCapabilityError(
                f"level-{index} {role} on {route} requires a supplied action on "
                "the generated level space"
            )
        estimate = _source_cost(source, operator, materialization=materialization)
        if not estimate.accepted:
            raise LinearCapabilityError(
                f"level-{index} {role} on {route} rejected setup: "
                f"{estimate.reason}; stop:{stop_reason}"
            )
        estimates.append(estimate)
    return tuple(estimates)


def _pairwise_aggregation_cost(
    builder: PairwiseAggregationHierarchyBuilder,
    levels: _PairwiseAggregationLevels,
    /,
) -> PreconditionerCostEstimate:
    estimates = () if levels.estimates is None else levels.estimates
    scaling = builder.cycle_policy.coarse_correction_scaling
    hierarchy_storage = (
        _galerkin_stored_state_bytes(
            levels.transfers,
            levels.operators[1:],
            levels.sparse_assemblies,
        )
        + _coarse_scaling_storage_bytes(levels.operators, scaling)
        + 8 * sum(len(assignment) for assignment in levels.assignments)
    )
    planning_reason = ";".join((f"stop:{levels.stop_reason}", *levels.fallback_reasons))
    downstream_reason = ";".join(
        f"level-{index}:{estimate.reason}" for index, estimate in enumerate(estimates)
    )
    return PreconditionerCostEstimate(
        component=builder.builder_id,
        storage_bytes=hierarchy_storage
        + sum(estimate.storage_bytes for estimate in estimates),
        preparation_workspace_bytes=max(
            levels.workspace_bytes,
            *(estimate.preparation_workspace_bytes for estimate in estimates),
        ),
        apply_workspace_bytes_per_rhs=(
            _coarse_scaling_apply_workspace_bytes(levels.operators, scaling)
            + sum(estimate.apply_workspace_bytes_per_rhs for estimate in estimates)
        ),
        setup_matvec_count=sum(estimate.setup_matvec_count for estimate in estimates),
        accepted=True,
        reason=(
            "deterministic pairwise-aggregation plan "
            f"({','.join(levels.construction_modes)});{planning_reason};"
            f"{downstream_reason}"
        ),
    )


__all__ = [
    "GalerkinHierarchyBuilder",
    "MultigridRefreshMode",
    "PairwiseAggregationHierarchyBuilder",
    "PairwiseAggregationPolicy",
    "PairwiseMatchingKind",
    "SmoothedAggregationHierarchyBuilder",
    "SmoothedAggregationPolicy",
]
