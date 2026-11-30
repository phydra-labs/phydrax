#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Fokas--Schwarz domain decomposition via per-subdomain Global Relation completion.

Each subdomain ``Omega_k`` owns a ``PreparedGlobalRelation`` whose interface
boundary patches receive prescribed Dirichlet, Neumann, or Robin traces from
neighboring subdomains' ``SchwarzTraceState`` through the exact affine lift
``L_0(d)``, while the local Global Relation completes the complementary unknown
boundary traces. Transmission across interfaces is therefore exact (zero
interface penalty tuning).
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._callable import _ensure_special_kwonly_args
from ..._doc import DOC_KEY0
from ..._frozendict import frozendict
from ..._strict import StrictModule
from ..._trainable import NonTrainableState, partition_parameters
from ..._validation import (
    canonical_identifier,
    finite_real_scalar,
    nonnegative_integer,
    positive_finite_float,
    positive_integer,
    real_number_array,
)
from ...conditions import (
    CallableConditionOperator,
    Condition,
    ConditionQuantifier,
    Equality,
    FieldCodomain,
    FieldSpec,
    ProductFieldSpec,
)
from ...domain import AbstractScalarDomain, DomainFunction
from ...domain._function import _drop_model_construction_certificates
from ...enforcement import (
    ConditionEvaluationContext,
    EnforcementProgram,
    EnforcementSpec,
    FieldRealizationResult,
    GlobalRelationCompletion,
    GlobalRelationSolution,
    GlobalRelationSolverConfig,
    PreparedGlobalRelation,
    RealizationLifecycleState,
    solve_global_relation,
)
from ...enforcement._global_relation import (
    _CompletedGlobalRelationEvaluator,
    _evaluate_domain_function_on_coords,
    _use_linear_fast_path,
    NonlinearTerm,
)
from ...integration import FixedIntegration
from ...linalg import PreparedLinearization
from ...nonlinear import SensitivityStatus
from ...operators.differential._runtime import derivative_runtime_context
from ...optim import (
    GaussNewton,
    LevenbergMarquardt,
    NonlinearLeastSquaresProblem,
    OptimizationStatus,
    OptimizationTermination,
)
from ...terms import ResidualPenalty
from ...typing import (
    as_array,
    Bool,
    checked,
    ConvertibleToArray,
    Dim,
    Float64,
    parse,
    Scalar,
    Scope,
)
from .._functional_residual import (
    _blocks_to_vector,
    _evaluate_prepared_residual_term_enforced,
    materialize_prepared_residual_terms,
)
from .._functional_solver import FunctionalSolver
from .._jet_factored_linearization import (
    _certified_solution_mask,
    _make_prepared_optimality_evaluator,
    build_jet_factored_residual_linearization,
    JetFactoredLinearizationPolicy,
)
from .._model_losses import function_model_loss_labels
from ._problem import FunctionalDecompositionProblem
from ._schwarz import SchwarzTraceState, TraceExchangeState


class InterfacePointDim(Dim, minimum=1):
    """Number of quadrature or collocation points on one Schwarz interface patch."""


class JumpPointDim(Dim, minimum=1):
    """Number of evaluation points used to measure interface continuity jumps."""


class CoordDim(Dim, minimum=1):
    """Ambient spatial coordinate dimension of a Fokas--Schwarz decomposition."""


class SubdomainDim(Dim, minimum=1):
    """Number of subdomains in a Fokas--Schwarz decomposition."""


type SchwarzTransmissionKind = Literal["dirichlet", "neumann", "robin"]
type SchwarzSweepOrder = Literal["gauss-seidel", "jacobi"]


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _host_finite_float64(value: ConvertibleToArray, name: str, /) -> np.ndarray:
    arr = real_number_array(value, name)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite entries.")
    return arr


def _default_subdomain_condition(
    field: DomainFunction,
    source_field: str,
    condition_id: str,
    /,
) -> Condition:
    support = field.domain.component()
    codomain = FieldCodomain(support)
    spec = ProductFieldSpec((FieldSpec(source_field, codomain),))

    def _identity_op(
        values: Mapping[str, Any], *, key: Any | None = None, **kwargs: Any
    ) -> DomainFunction:
        del key, kwargs
        return values[source_field]

    return Condition(
        condition_id,
        spec,
        CallableConditionOperator(_identity_op),
        codomain,
        Equality(),
        quantifier=ConditionQuantifier.deterministic,
    )


def _scalar_field_at_point(field: DomainFunction, point: Array, /) -> Array:
    """Evaluate a scalar ``DomainFunction`` at a single 1D coordinate vector ``(D,)``."""
    safe_fn = _ensure_special_kwonly_args(field.func)
    deps = field.deps
    if not deps:
        raw = safe_fn()
    elif len(deps) == 1:
        dep = deps[0]
        factor = field.domain.factor(dep)
        if isinstance(factor, AbstractScalarDomain) and point.shape == (1,):
            raw = safe_fn(point[0])
        else:
            raw = safe_fn(point)
    elif len(deps) == 2:
        f0 = field.domain.factor(deps[0])
        f1 = field.domain.factor(deps[1])
        if (
            isinstance(f0, AbstractScalarDomain)
            and isinstance(f1, AbstractScalarDomain)
            and point.shape == (2,)
        ):
            raw = safe_fn(point[0], point[1])
        else:
            raw = safe_fn(point[:-1], point[-1])
    else:
        raise ValueError(
            f"GlobalRelationSchwarzAdapter supports 0, 1, or 2 domain dependencies; "
            f"got {deps!r}."
        )
    arr = jnp.asarray(raw, dtype=jnp.float64)
    if arr.size != 1:
        raise ValueError(
            f"Completed field must evaluate to a scalar at one point; got shape {arr.shape}."
        )
    return arr.reshape(())


def _extract_field_traces(
    field: DomainFunction,
    coords: Array,
    normals: Array,
    *,
    robin_alpha: float | None = None,
) -> frozendict[str, Array]:
    """Compute exact Dirichlet, outward Neumann, and optional Robin traces via JAX AD."""

    def _eval_one(pt: Array) -> Array:
        return _scalar_field_at_point(field, pt)

    dirichlet = jax.vmap(_eval_one)(coords)
    neumann = jax.vmap(lambda pt, n: jax.jvp(_eval_one, (pt,), (n,))[1])(coords, normals)
    traces: dict[str, Array] = {
        "dirichlet": dirichlet.astype(jnp.float64),
        "neumann": neumann.astype(jnp.float64),
    }
    if robin_alpha is not None:
        alpha = jnp.asarray(robin_alpha, dtype=jnp.float64)
        traces["robin"] = (neumann + alpha * dirichlet).astype(jnp.float64)
    return frozendict(traces)


def _extract_incoming_target(
    neighbor_field: DomainFunction,
    target_coords: Array,
    target_outward_normals: Array,
    transmission: SchwarzTransmissionKind,
    robin_alpha: float,
    /,
) -> Array:
    """Evaluate incoming trace prescribed to receiver at ``(target_coords, target_outward_normals)``."""
    traces = _extract_field_traces(
        neighbor_field,
        target_coords,
        target_outward_normals,
        robin_alpha=robin_alpha if transmission == "robin" else None,
    )
    match transmission:
        case "dirichlet":
            return traces["dirichlet"]
        case "neumann":
            return traces["neumann"]
        case "robin":
            return traces["robin"]
        case _:
            assert_never(transmission)


def _format_target_value(
    target: Array,
    adapter: Callable[[Array], Any] | None,
    /,
) -> Any:
    if adapter is not None:
        return adapter(target)
    if target.shape == (1,):
        return target[0]
    return target


def _invoke_optimizer_factory(
    factory: Callable[..., Any] | None,
    subdomain_index: int,
    cycle: int,
    /,
) -> Any:
    if factory is None:
        return GaussNewton()
    sig = inspect.signature(factory)
    pos_params = [
        p
        for p in sig.parameters.values()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    has_varargs = any(
        p.kind is inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
    )
    if has_varargs or len(pos_params) >= 2:
        return factory(subdomain_index, cycle)
    if len(pos_params) == 1:
        return factory(subdomain_index)
    return factory()


def _validate_data_keys(keys: Sequence[str], name: str, /) -> tuple[str, ...]:
    if isinstance(keys, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of string keys, not a bare string.")
    normalized = tuple(keys)
    if any(not isinstance(k, str) for k in normalized):
        raise TypeError(f"{name} must contain only string keys.")
    if not normalized or any(not k for k in normalized):
        raise ValueError(f"{name} must contain at least one non-empty boundary_data key.")
    return normalized


def _prepare_interface_geometry(
    left_coords: ConvertibleToArray,
    left_normals: ConvertibleToArray,
    right_coords: ConvertibleToArray | None,
    right_normals: ConvertibleToArray | None,
    jump_coords: ConvertibleToArray | None,
    jump_left_normals: ConvertibleToArray | None,
    scope: Scope,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    lc_host = _host_finite_float64(left_coords, "left_coords")
    ln_host = _host_finite_float64(left_normals, "left_normals")
    rc_host = (
        lc_host
        if right_coords is None
        else _host_finite_float64(right_coords, "right_coords")
    )
    rn_host = (
        -ln_host
        if right_normals is None
        else _host_finite_float64(right_normals, "right_normals")
    )
    jc_host = (
        (0.5 * (lc_host + rc_host))
        if jump_coords is None
        else _host_finite_float64(jump_coords, "jump_coords")
    )
    jn_host = (
        ln_host
        if jump_left_normals is None
        else _host_finite_float64(jump_left_normals, "jump_left_normals")
    )
    return (
        as_array(
            lc_host, Float64[InterfacePointDim, CoordDim], "left_coords", scope=scope
        ),
        as_array(
            ln_host, Float64[InterfacePointDim, CoordDim], "left_normals", scope=scope
        ),
        as_array(
            rc_host, Float64[InterfacePointDim, CoordDim], "right_coords", scope=scope
        ),
        as_array(
            rn_host, Float64[InterfacePointDim, CoordDim], "right_normals", scope=scope
        ),
        as_array(jc_host, Float64[JumpPointDim, CoordDim], "jump_coords", scope=scope),
        as_array(
            jn_host, Float64[JumpPointDim, CoordDim], "jump_left_normals", scope=scope
        ),
    )


def _prepare_interface_target(
    target: ConvertibleToArray | None,
    n_if: int,
    name: str,
    scope: Scope,
    /,
) -> Array:
    host = (
        np.zeros((n_if,), dtype=np.float64)
        if target is None
        else np.broadcast_to(_host_finite_float64(target, name), (n_if,))
    )
    return as_array(host, Float64[InterfacePointDim], name, scope=scope)


# ---------------------------------------------------------------------------
# Subdomain, Interface, Cycle Record, and Result Containers
# ---------------------------------------------------------------------------


@final
class FokasSchwarzInterface(StrictModule, NonTrainableState):
    """Coupled interface specification between two subdomains in Fokas--Schwarz."""

    __strict_contract__ = True

    interface_id: str = eqx.field(static=True)
    left_index: int = eqx.field(static=True)
    right_index: int = eqx.field(static=True)
    left_coords: Float64[InterfacePointDim, CoordDim]
    left_normals: Float64[InterfacePointDim, CoordDim]
    right_coords: Float64[InterfacePointDim, CoordDim]
    right_normals: Float64[InterfacePointDim, CoordDim]
    jump_coords: Float64[JumpPointDim, CoordDim]
    jump_left_normals: Float64[JumpPointDim, CoordDim]
    initial_left_target: Float64[InterfacePointDim]
    initial_right_target: Float64[InterfacePointDim]
    left_transmission: SchwarzTransmissionKind = eqx.field(static=True)
    right_transmission: SchwarzTransmissionKind = eqx.field(static=True)
    left_robin_alpha: float = eqx.field(static=True)
    right_robin_alpha: float = eqx.field(static=True)
    left_data_keys: tuple[str, ...] = eqx.field(static=True)
    right_data_keys: tuple[str, ...] = eqx.field(static=True)
    left_data_adapter: Callable[[Array], Any] | None = eqx.field(static=True)
    right_data_adapter: Callable[[Array], Any] | None = eqx.field(static=True)

    def __init__(
        self,
        *,
        interface_id: str,
        left_index: int,
        right_index: int,
        left_coords: ConvertibleToArray,
        left_normals: ConvertibleToArray,
        left_data_keys: Sequence[str],
        right_data_keys: Sequence[str],
        right_coords: ConvertibleToArray | None = None,
        right_normals: ConvertibleToArray | None = None,
        jump_coords: ConvertibleToArray | None = None,
        jump_left_normals: ConvertibleToArray | None = None,
        left_transmission: SchwarzTransmissionKind = "dirichlet",
        right_transmission: SchwarzTransmissionKind = "neumann",
        left_robin_alpha: float = 1.0,
        right_robin_alpha: float = 1.0,
        left_data_adapter: Callable[[Array], Any] | None = None,
        right_data_adapter: Callable[[Array], Any] | None = None,
        initial_left_target: ConvertibleToArray | None = None,
        initial_right_target: ConvertibleToArray | None = None,
    ) -> None:
        iface_id = canonical_identifier(interface_id, "interface_id")
        l_idx = nonnegative_integer(left_index, "left_index")
        r_idx = nonnegative_integer(right_index, "right_index")
        if l_idx == r_idx:
            raise ValueError(
                "left_index and right_index must refer to distinct subdomains."
            )
        l_trans = parse(left_transmission, SchwarzTransmissionKind, "left_transmission")
        r_trans = parse(right_transmission, SchwarzTransmissionKind, "right_transmission")
        l_alpha = positive_finite_float(left_robin_alpha, "left_robin_alpha")
        r_alpha = positive_finite_float(right_robin_alpha, "right_robin_alpha")
        l_keys = _validate_data_keys(left_data_keys, "left_data_keys")
        r_keys = _validate_data_keys(right_data_keys, "right_data_keys")
        if left_data_adapter is not None and not callable(left_data_adapter):
            raise TypeError("left_data_adapter must be callable or None.")
        if right_data_adapter is not None and not callable(right_data_adapter):
            raise TypeError("right_data_adapter must be callable or None.")

        scope = Scope()
        lc_arr, ln_arr, rc_arr, rn_arr, jc_arr, jn_arr = _prepare_interface_geometry(
            left_coords,
            left_normals,
            right_coords,
            right_normals,
            jump_coords,
            jump_left_normals,
            scope,
        )
        n_if = lc_arr.shape[0]
        init_l = _prepare_interface_target(
            initial_left_target, n_if, "initial_left_target", scope
        )
        init_r = _prepare_interface_target(
            initial_right_target, n_if, "initial_right_target", scope
        )

        self.interface_id = iface_id
        self.left_index = l_idx
        self.right_index = r_idx
        self.left_coords = lc_arr
        self.left_normals = ln_arr
        self.right_coords = rc_arr
        self.right_normals = rn_arr
        self.jump_coords = jc_arr
        self.jump_left_normals = jn_arr
        self.initial_left_target = init_l
        self.initial_right_target = init_r
        self.left_transmission = l_trans
        self.right_transmission = r_trans
        self.left_robin_alpha = l_alpha
        self.right_robin_alpha = r_alpha
        self.left_data_keys = l_keys
        self.right_data_keys = r_keys
        self.left_data_adapter = left_data_adapter
        self.right_data_adapter = right_data_adapter


@final
class FokasSchwarzSubdomain(StrictModule):
    """One subdomain pairing a local ``FunctionalSolver`` with a ``PreparedGlobalRelation``."""

    solver: FunctionalSolver
    prepared_relation: PreparedGlobalRelation
    condition: Condition
    nonlinear_term: NonlinearTerm | None
    physical_boundary_data: frozendict[str, Any]
    solver_config: GlobalRelationSolverConfig
    subdomain_id: str = eqx.field(static=True)
    source_field: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        subdomain_id: str,
        solver: FunctionalSolver,
        prepared_relation: PreparedGlobalRelation,
        source_field: str = "u",
        nonlinear_term: NonlinearTerm | None = None,
        physical_boundary_data: Mapping[str, Any] | None = None,
        solver_config: GlobalRelationSolverConfig | None = None,
        condition: Condition | None = None,
    ) -> None:
        sub_id = canonical_identifier(subdomain_id, "subdomain_id")
        field_name = canonical_identifier(source_field, "source_field")
        if field_name not in solver.functions:
            raise KeyError(
                f"Subdomain {sub_id!r} solver is missing source field {field_name!r}."
            )
        if physical_boundary_data is not None and not isinstance(
            physical_boundary_data, Mapping
        ):
            raise TypeError("physical_boundary_data must be a Mapping or None.")
        cfg = GlobalRelationSolverConfig() if solver_config is None else solver_config
        cond = (
            _default_subdomain_condition(
                solver.functions[field_name], field_name, f"fokas-schwarz:{sub_id}"
            )
            if condition is None
            else condition
        )
        self.subdomain_id = sub_id
        self.solver = solver
        self.prepared_relation = prepared_relation
        self.source_field = field_name
        self.nonlinear_term = nonlinear_term
        self.physical_boundary_data = (
            frozendict()
            if physical_boundary_data is None
            else frozendict(physical_boundary_data)
        )
        self.solver_config = cfg
        self.condition = cond

    def bind(
        self,
        boundary_data: Mapping[str, Any],
        /,
        *,
        solver: FunctionalSolver | None = None,
    ) -> tuple[FunctionalSolver, GlobalRelationCompletion]:
        """Bind a fresh ``GlobalRelationCompletion`` for ``boundary_data`` onto the solver."""
        base_solver = self.solver if solver is None else solver
        if not isinstance(base_solver, FunctionalSolver):
            raise TypeError("solver must be a FunctionalSolver or None.")
        completion = GlobalRelationCompletion(
            self.prepared_relation,
            source_field=self.source_field,
            nonlinear_term=self.nonlinear_term,
            boundary_data=boundary_data,
            solver_config=self.solver_config,
        )
        gr_spec = EnforcementSpec(self.condition, realization=completion)
        existing = base_solver.enforcement
        if existing is None:
            program = EnforcementProgram.build(
                functions=base_solver.functions,
                specs=(gr_spec,),
            )
        else:
            preserved = tuple(
                spec
                for spec in existing.realization_specs
                if not (
                    isinstance(spec.condition, Condition)
                    and spec.condition.condition_id == self.condition.condition_id
                )
            )
            program = EnforcementProgram(
                existing.pipelines,
                field_order=tuple(base_solver.functions.keys()),
                realization_specs=(*preserved, gr_spec),
            )
        bound = FunctionalSolver(
            functions=base_solver.functions,
            terms=base_solver.terms,
            evaluation_terms=base_solver.evaluation_terms,
            enforcement=program,
            regularity_policy=base_solver.regularity_policy,
        )
        return bound, completion

    def realize_completed_field(
        self,
        boundary_data: Mapping[str, Any],
        /,
        *,
        solver: FunctionalSolver | None = None,
        state: RealizationLifecycleState | None = None,
        accepted_step: int = 0,
    ) -> tuple[DomainFunction, FieldRealizationResult]:
        """Realize and return the completed ``DomainFunction`` on this subdomain."""
        base_solver = self.solver if solver is None else solver
        if not isinstance(base_solver, FunctionalSolver):
            raise TypeError("solver must be a FunctionalSolver or None.")
        completion = GlobalRelationCompletion(
            self.prepared_relation,
            source_field=self.source_field,
            nonlinear_term=self.nonlinear_term,
            boundary_data=boundary_data,
            solver_config=self.solver_config,
        )
        context = ConditionEvaluationContext(
            self.condition,
            accepted_step=nonnegative_integer(accepted_step, "accepted_step"),
        )
        result = completion.realize(base_solver.functions, state=state, context=context)
        if not result.successful or result.fields is None:
            raise RuntimeError(
                f"GlobalRelationCompletion failed on subdomain {self.subdomain_id!r}: "
                f"{result.message}"
            )
        completed = result.fields[self.source_field]
        if not isinstance(completed, DomainFunction):
            raise TypeError("Completed field must be a DomainFunction.")
        return completed, result


@final
class FokasSchwarzCycleRecord(StrictModule, NonTrainableState):
    """Per-cycle interface continuity and subdomain residual diagnostics."""

    __strict_contract__ = True

    cycle: int = eqx.field(static=True)
    max_value_jump: Float64[Scalar]
    max_flux_jump: Float64[Scalar]
    subdomain_losses: Float64[SubdomainDim]
    converged: Bool[Scalar]

    def __init__(
        self,
        *,
        cycle: int,
        max_value_jump: ArrayLike,
        max_flux_jump: ArrayLike,
        subdomain_losses: ArrayLike,
        converged: ArrayLike,
    ) -> None:
        self.cycle = positive_integer(cycle, "cycle")
        self.max_value_jump = jnp.asarray(max_value_jump, dtype=jnp.float64).reshape(())
        self.max_flux_jump = jnp.asarray(max_flux_jump, dtype=jnp.float64).reshape(())
        losses_arr = jnp.asarray(subdomain_losses, dtype=jnp.float64)
        if losses_arr.ndim != 1 or losses_arr.shape[0] < 1:
            raise ValueError(
                f"subdomain_losses must be a non-empty 1D array; got {losses_arr.shape}."
            )
        self.subdomain_losses = losses_arr
        self.converged = jnp.asarray(converged, dtype=jnp.bool_).reshape(())


@final
class FokasSchwarzResult(StrictModule):
    """Final Fokas--Schwarz per-subdomain solvers, completed fields, jumps, and history."""

    __strict_contract__ = True

    solvers: tuple[FunctionalSolver, ...]
    completed_fields: tuple[DomainFunction, ...]
    trace_state: SchwarzTraceState
    max_value_jump: Float64[Scalar]
    max_flux_jump: Float64[Scalar]
    history: tuple[FokasSchwarzCycleRecord, ...]
    cycles_completed: int = eqx.field(static=True)
    converged: bool = eqx.field(static=True)
    status: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        solvers: Sequence[FunctionalSolver],
        completed_fields: Sequence[DomainFunction],
        trace_state: SchwarzTraceState,
        max_value_jump: ArrayLike,
        max_flux_jump: ArrayLike,
        history: Sequence[FokasSchwarzCycleRecord],
        cycles_completed: int,
        converged: bool,
        status: str,
    ) -> None:
        solvers_ = tuple(solvers)
        fields_ = tuple(completed_fields)
        history_ = tuple(history)
        if not solvers_ or len(solvers_) != len(fields_):
            raise ValueError(
                "solvers and completed_fields must be non-empty and have equal length."
            )
        if any(not isinstance(s, FunctionalSolver) for s in solvers_):
            raise TypeError("solvers must contain FunctionalSolver instances.")
        if any(not isinstance(f, DomainFunction) for f in fields_):
            raise TypeError("completed_fields must contain DomainFunction instances.")
        if any(not isinstance(rec, FokasSchwarzCycleRecord) for rec in history_):
            raise TypeError("history must contain FokasSchwarzCycleRecord instances.")
        if not isinstance(converged, bool):
            raise TypeError("converged must be boolean.")
        if not isinstance(status, str):
            raise TypeError("status must be a string.")
        if not status:
            raise ValueError("status must be non-empty.")
        self.solvers = solvers_
        self.completed_fields = fields_
        self.trace_state = trace_state
        self.max_value_jump = jnp.asarray(max_value_jump, dtype=jnp.float64).reshape(())
        self.max_flux_jump = jnp.asarray(max_flux_jump, dtype=jnp.float64).reshape(())
        self.history = history_
        self.cycles_completed = nonnegative_integer(cycles_completed, "cycles_completed")
        self.converged = converged
        self.status = status


# ---------------------------------------------------------------------------
# GlobalRelationSchwarzAdapter & Driver
# ---------------------------------------------------------------------------


def _validate_schwarz_subdomains(
    subdomains: Sequence[FokasSchwarzSubdomain], /
) -> tuple[tuple[FokasSchwarzSubdomain, ...], int]:
    subs = tuple(subdomains)
    if len(subs) < 2:
        raise ValueError("GlobalRelationSchwarzAdapter requires at least 2 subdomains.")
    if any(not isinstance(sub, FokasSchwarzSubdomain) for sub in subs):
        raise TypeError("subdomains must contain FokasSchwarzSubdomain instances.")
    sub_ids = tuple(sub.subdomain_id for sub in subs)
    if len(set(sub_ids)) != len(sub_ids):
        raise ValueError("subdomain_id values must be unique.")
    spatial_dims = {sub.prepared_relation.lift.spatial_dim for sub in subs}
    if len(spatial_dims) != 1:
        raise ValueError(
            f"All subdomains must share one spatial_dim; got {sorted(spatial_dims)}."
        )
    return subs, next(iter(spatial_dims))


def _validate_schwarz_interfaces(
    interfaces: Sequence[FokasSchwarzInterface],
    k_count: int,
    spatial_dim: int,
    /,
) -> tuple[FokasSchwarzInterface, ...]:
    ifaces = tuple(interfaces)
    if not ifaces:
        raise ValueError("GlobalRelationSchwarzAdapter requires at least one interface.")
    if any(not isinstance(iface, FokasSchwarzInterface) for iface in ifaces):
        raise TypeError("interfaces must contain FokasSchwarzInterface instances.")
    iface_ids = tuple(iface.interface_id for iface in ifaces)
    if len(set(iface_ids)) != len(iface_ids):
        raise ValueError("interface_id values must be unique.")
    for iface in ifaces:
        if iface.left_index >= k_count or iface.right_index >= k_count:
            raise ValueError(
                f"Interface {iface.interface_id!r} references subdomain index "
                f"outside [0, {k_count - 1}]."
            )
        if iface.left_coords.shape[1] != spatial_dim:
            raise ValueError(
                f"Interface {iface.interface_id!r} coordinate dim "
                f"{iface.left_coords.shape[1]} does not match spatial_dim {spatial_dim}."
            )
    return ifaces


def _relax_interface_side(
    sender_field: DomainFunction | None,
    receiver_coords: Array,
    receiver_normals: Array,
    receiver_transmission: SchwarzTransmissionKind,
    receiver_robin_alpha: float,
    old_values: Array,
    old_target: Array,
    *,
    receiver_key: tuple[str, Literal["left", "right"]],
    is_dn_pair: bool,
    relaxation: float,
    seed_uninitialized: bool,
    consumed_targets: set[tuple[str, Literal["left", "right"]]],
    gauss_seidel_dn: bool,
) -> tuple[Array, Array]:
    if sender_field is None:
        return old_values, old_target
    incoming = _extract_incoming_target(
        sender_field,
        receiver_coords,
        receiver_normals,
        receiver_transmission,
        receiver_robin_alpha,
    )
    use_full = (
        gauss_seidel_dn and is_dn_pair and receiver_transmission == "neumann"
    ) or (seed_uninitialized and receiver_key not in consumed_targets)
    omega = jnp.asarray(1.0 if use_full else relaxation, dtype=jnp.float64)
    target = (jnp.asarray(1.0, dtype=jnp.float64) - omega) * old_target + omega * incoming
    return incoming, target


@final
class GlobalRelationSchwarzAdapter(StrictModule):
    """Bridge between ``SchwarzTraceState`` and per-subdomain ``GlobalRelationCompletion``."""

    subdomains: tuple[FokasSchwarzSubdomain, ...]
    interfaces: tuple[FokasSchwarzInterface, ...]
    problem: FunctionalDecompositionProblem | None
    spatial_dim: int = eqx.field(static=True)

    def __init__(
        self,
        subdomains: Sequence[FokasSchwarzSubdomain],
        interfaces: Sequence[FokasSchwarzInterface],
        /,
        *,
        problem: FunctionalDecompositionProblem | None = None,
    ) -> None:
        subs, dim = _validate_schwarz_subdomains(subdomains)
        ifaces = _validate_schwarz_interfaces(interfaces, len(subs), dim)
        if problem is not None and not isinstance(
            problem, FunctionalDecompositionProblem
        ):
            raise TypeError("problem must be FunctionalDecompositionProblem or None.")
        self.subdomains = subs
        self.interfaces = ifaces
        self.problem = problem
        self.spatial_dim = dim

    def _validate_subdomain_index(self, subdomain_index: int, /) -> int:
        idx = nonnegative_integer(subdomain_index, "subdomain_index")
        if idx >= len(self.subdomains):
            raise IndexError(
                f"subdomain_index {idx} out of range for {len(self.subdomains)} subdomains."
            )
        return idx

    def initial_trace_state(self) -> SchwarzTraceState:
        """Create the sweep-0 ``SchwarzTraceState`` from each interface's initial targets."""
        exchanges = tuple(
            TraceExchangeState(
                pairing_id=iface.interface_id,
                points=(iface.left_coords, iface.right_coords),
                left_values=iface.initial_right_target,
                right_values=iface.initial_left_target,
                left_target=iface.initial_left_target,
                right_target=iface.initial_right_target,
                quantity_id=f"{iface.left_transmission}:{iface.right_transmission}",
            )
            for iface in self.interfaces
        )
        return SchwarzTraceState(exchanges, sweep=0)

    @checked
    def subdomain_boundary_data(
        self,
        subdomain_index: int,
        trace_state: SchwarzTraceState,
        /,
    ) -> Mapping[str, Any]:
        """Assemble ``boundary_data`` for ``subdomain_index`` from physical + Schwarz traces."""
        idx = self._validate_subdomain_index(subdomain_index)
        data: dict[str, Any] = dict(self.subdomains[idx].physical_boundary_data)
        for iface in self.interfaces:
            if iface.left_index == idx:
                exchange = trace_state.exchange(iface.interface_id)
                val = _format_target_value(exchange.left_target, iface.left_data_adapter)
                for key in iface.left_data_keys:
                    data[key] = val
            if iface.right_index == idx:
                exchange = trace_state.exchange(iface.interface_id)
                val = _format_target_value(
                    exchange.right_target, iface.right_data_adapter
                )
                for key in iface.right_data_keys:
                    data[key] = val
        return frozendict(data)

    @checked
    def extract_interface_traces(
        self,
        subdomain_index: int,
        completed_field: DomainFunction,
        interface_coords: ConvertibleToArray,
        interface_normals: ConvertibleToArray,
        /,
        *,
        robin_alpha: float | None = None,
    ) -> Mapping[str, Array]:
        """Extract exact Dirichlet, outward Neumann, and optional Robin traces on an interface."""
        self._validate_subdomain_index(subdomain_index)
        coords = jnp.asarray(interface_coords, dtype=jnp.float64)
        normals = jnp.asarray(interface_normals, dtype=jnp.float64)
        if coords.ndim != 2 or coords.shape[0] < 1 or coords.shape[1] != self.spatial_dim:
            raise ValueError(
                f"interface_coords must have shape (N >= 1, {self.spatial_dim}); "
                f"got {coords.shape}."
            )
        if normals.shape != coords.shape:
            raise ValueError(
                f"interface_normals shape {normals.shape} must match "
                f"interface_coords shape {coords.shape}."
            )
        alpha = (
            None
            if robin_alpha is None
            else positive_finite_float(robin_alpha, "robin_alpha")
        )
        return _extract_field_traces(completed_field, coords, normals, robin_alpha=alpha)

    def compute_interface_jumps(
        self,
        completed_fields: Sequence[DomainFunction],
        /,
    ) -> tuple[Array, Array]:
        """Compute global ``(max |u_i - u_j|, max |dn u_i + dn u_j|)`` across all interfaces."""
        if len(completed_fields) != len(self.subdomains):
            raise ValueError(
                f"Expected {len(self.subdomains)} completed_fields; "
                f"got {len(completed_fields)}."
            )
        val_jumps: list[Array] = []
        flux_jumps: list[Array] = []
        for iface in self.interfaces:
            left_tr = _extract_field_traces(
                completed_fields[iface.left_index],
                iface.jump_coords,
                iface.jump_left_normals,
            )
            right_tr = _extract_field_traces(
                completed_fields[iface.right_index],
                iface.jump_coords,
                -iface.jump_left_normals,
            )
            val_jumps.append(
                jnp.max(jnp.abs(left_tr["dirichlet"] - right_tr["dirichlet"]))
            )
            flux_jumps.append(jnp.max(jnp.abs(left_tr["neumann"] + right_tr["neumann"])))
        max_val = jnp.max(jnp.stack(tuple(val_jumps)))
        max_flux = jnp.max(jnp.stack(tuple(flux_jumps)))
        return max_val.astype(jnp.float64), max_flux.astype(jnp.float64)

    def _update_interface_exchange(
        self,
        iface: FokasSchwarzInterface,
        old: TraceExchangeState,
        *,
        sender_index: int | None,
        completed_fields: Sequence[DomainFunction | None],
        relaxation: float,
        seed_uninitialized: bool,
        consumed_targets: set[tuple[str, Literal["left", "right"]]],
        gauss_seidel_dn: bool,
    ) -> TraceExchangeState:
        left_values = old.left_values
        right_values = old.right_values
        left_target = old.left_target
        right_target = old.right_target
        is_dn_pair = {iface.left_transmission, iface.right_transmission} == {
            "dirichlet",
            "neumann",
        }

        if sender_index is None or sender_index == iface.left_index:
            left_values, right_target = _relax_interface_side(
                completed_fields[iface.left_index],
                iface.right_coords,
                iface.right_normals,
                iface.right_transmission,
                iface.right_robin_alpha,
                left_values,
                old.right_target,
                receiver_key=(iface.interface_id, "right"),
                is_dn_pair=is_dn_pair,
                relaxation=relaxation,
                seed_uninitialized=seed_uninitialized,
                consumed_targets=consumed_targets,
                gauss_seidel_dn=gauss_seidel_dn,
            )

        if sender_index is None or sender_index == iface.right_index:
            right_values, left_target = _relax_interface_side(
                completed_fields[iface.right_index],
                iface.left_coords,
                iface.left_normals,
                iface.left_transmission,
                iface.left_robin_alpha,
                right_values,
                old.left_target,
                receiver_key=(iface.interface_id, "left"),
                is_dn_pair=is_dn_pair,
                relaxation=relaxation,
                seed_uninitialized=seed_uninitialized,
                consumed_targets=consumed_targets,
                gauss_seidel_dn=gauss_seidel_dn,
            )

        return TraceExchangeState(
            pairing_id=iface.interface_id,
            points=old.points,
            left_values=left_values,
            right_values=right_values,
            left_target=left_target,
            right_target=right_target,
            quantity_id=old.quantity_id,
        )

    def _mark_consumed(
        self,
        subdomain_index: int,
        consumed_targets: set[tuple[str, Literal["left", "right"]]],
        /,
    ) -> None:
        for iface in self.interfaces:
            if iface.left_index == subdomain_index:
                consumed_targets.add((iface.interface_id, "left"))
            if iface.right_index == subdomain_index:
                consumed_targets.add((iface.interface_id, "right"))

    def _run_cycle(
        self,
        cycle: int,
        current_solvers: list[FunctionalSolver],
        completed_fields: list[DomainFunction | None],
        trace_state: SchwarzTraceState,
        consumed_targets: set[tuple[str, Literal["left", "right"]]],
        runner_cache: dict[int, _CompiledSubdomainRunner],
        *,
        relaxation: float,
        optimizer_factory: Callable[..., Any] | None,
        steps_per_cycle: int,
        sweep: SchwarzSweepOrder,
        seed: int,
        jit: bool,
        residual_linearization_policy: JetFactoredLinearizationPolicy | None,
    ) -> tuple[SchwarzTraceState, Array]:
        k_count = len(self.subdomains)
        losses: list[Array] = []
        cycle_start_trace = trace_state

        for idx, subdomain in enumerate(self.subdomains):
            active_trace = trace_state if sweep == "gauss-seidel" else cycle_start_trace
            bdata = self.subdomain_boundary_data(idx, active_trace)
            self._mark_consumed(idx, consumed_targets)
            optim = _invoke_optimizer_factory(optimizer_factory, idx, cycle)
            step_seed = seed + cycle * k_count + idx
            trained, completed_field, loss_val = _run_subdomain_step(
                subdomain,
                current_solvers[idx],
                bdata,
                optim,
                runner_cache,
                idx,
                cycle=cycle,
                steps_per_cycle=steps_per_cycle,
                step_seed=step_seed,
                jit=jit,
                residual_linearization_policy=residual_linearization_policy,
            )
            current_solvers[idx] = trained
            completed_fields[idx] = completed_field
            losses.append(loss_val)
            if sweep == "gauss-seidel":
                updated_exchanges = tuple(
                    self._update_interface_exchange(
                        iface,
                        trace_state.exchange(iface.interface_id),
                        sender_index=idx,
                        completed_fields=completed_fields,
                        relaxation=relaxation,
                        seed_uninitialized=True,
                        consumed_targets=consumed_targets,
                        gauss_seidel_dn=True,
                    )
                    for iface in self.interfaces
                )
                trace_state = SchwarzTraceState(updated_exchanges, sweep=cycle)

        if sweep == "jacobi":
            updated_exchanges = tuple(
                self._update_interface_exchange(
                    iface,
                    trace_state.exchange(iface.interface_id),
                    sender_index=None,
                    completed_fields=completed_fields,
                    relaxation=relaxation,
                    seed_uninitialized=False,
                    consumed_targets=consumed_targets,
                    gauss_seidel_dn=False,
                )
                for iface in self.interfaces
            )
            trace_state = SchwarzTraceState(updated_exchanges, sweep=cycle)

        return trace_state, jnp.stack(tuple(losses))


def _contains_callable(value: Any, /) -> bool:
    if callable(value):
        return True
    if isinstance(value, Mapping):
        return any(_contains_callable(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return any(_contains_callable(item) for item in value)
    return False


def _normalize_dynamic_value(value: Any, /) -> Any:
    if isinstance(value, Mapping):
        return frozendict(
            {key: _normalize_dynamic_value(item) for key, item in value.items()}
        )
    if type(value) is tuple:
        return tuple(_normalize_dynamic_value(item) for item in value)
    if isinstance(value, list):
        return [_normalize_dynamic_value(item) for item in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, (complex, np.complexfloating)) or (
        isinstance(value, (np.ndarray, Array)) and jnp.iscomplexobj(value)
    ):
        return jnp.asarray(value, dtype=jnp.complex128)
    if isinstance(value, (int, float, np.number, np.ndarray, Array)):
        if isinstance(value, (np.ndarray, Array)) and value.dtype == jnp.bool_:
            return value
        return jnp.asarray(value, dtype=jnp.float64)
    return value


def _normalize_dynamic_boundary_data(
    boundary_data: Mapping[str, Any], /
) -> frozendict[str, Any]:
    """Promote numeric boundary_data leaves recursively to JAX float64/complex128 arrays."""
    return frozendict(
        {key: _normalize_dynamic_value(val) for key, val in boundary_data.items()}
    )


def _can_use_compiled_fast_path(
    subdomain: FokasSchwarzSubdomain,
    optim: Any,
    boundary_data: Mapping[str, Any],
    *,
    jit: bool,
) -> bool:
    """True when one JIT-compiled native least-squares kernel can serve every cycle."""
    if not jit or not isinstance(optim, (GaussNewton, LevenbergMarquardt)):
        return False
    if subdomain.solver.enforcement is not None or not subdomain.solver.terms:
        return False
    if function_model_loss_labels(subdomain.solver.functions):
        return False
    _, model_state, _ = partition_parameters(subdomain.solver.functions)
    if jax.tree.leaves(model_state):
        return False
    if any(
        not (
            isinstance(term, ResidualPenalty)
            and isinstance(term.source, FixedIntegration)
        )
        for term in subdomain.solver.terms
    ):
        return False
    return not _contains_callable(boundary_data)


_FATAL_OPTIMIZER_STATUSES = frozenset(
    {
        OptimizationStatus.LINEAR_SOLVE_FAILED,
        OptimizationStatus.NONFINITE_INPUT,
        OptimizationStatus.NONFINITE_EVALUATION,
        OptimizationStatus.INVALID_DIRECTION,
        OptimizationStatus.BACKEND_FAILED,
        OptimizationStatus.DIVERGENCE,
        OptimizationStatus.INFEASIBLE,
        OptimizationStatus.CONSTRAINT_QUALIFICATION_FAILED,
        OptimizationStatus.RESTORATION_FAILED,
        OptimizationStatus.CERTIFICATION_FAILED,
    }
)


def _build_runner_linearization_provider(
    prep: PreparedGlobalRelation,
    nonlinear_term: NonlinearTerm | None,
    cfg: GlobalRelationSolverConfig,
    policy: JetFactoredLinearizationPolicy | None,
    is_linear_fp: bool,
    eval_v: Callable[[Any], tuple[DomainFunction, Array, Array | None]],
    complete_fn: Callable[[Any, tuple[Mapping[str, Any], Array]], GlobalRelationSolution],
    residual_of_z: Callable[[Array, Any, Mapping[str, Any]], Array],
    /,
) -> Callable[[Any, tuple[Mapping[str, Any], Array]], PreparedLinearization] | None:
    if policy is None:
        return None

    def _lin(
        candidate: Any, args: tuple[Mapping[str, Any], Array]
    ) -> PreparedLinearization:
        bd, _ = args
        opt_eval = _make_prepared_optimality_evaluator(
            prep, nonlinear_term, bd, is_linear_fast_path=is_linear_fp
        )

        def _opt_fn(z: Array, cand: Any) -> Array:
            _, v_vol, v_end = eval_v(cand)
            return opt_eval(z, v_vol, v_end)

        lin, _ = build_jet_factored_residual_linearization(
            lambda z, cand: residual_of_z(z, cand, bd),
            lambda cand: complete_fn(cand, args),
            candidate,
            policy=policy,
            optimality_fn=_opt_fn,
            rule=prep.rule,
            pd_tolerance=cfg.pd_tolerance,
            require_pd_for_least_squares=cfg.require_pd_for_least_squares,
        )
        return lin

    return _lin


@eqx.filter_jit
def _compiled_run_subdomain_once(
    prep: PreparedGlobalRelation,
    nonlinear_term: NonlinearTerm | None,
    cfg: GlobalRelationSolverConfig,
    source_field: str,
    subdomain_id: str,
    held: Any,
    terms: tuple[Any, ...],
    iteration: Array,
    steps_per_cycle: int,
    policy: JetFactoredLinearizationPolicy | None,
    params: Any,
    bdata: Mapping[str, Any],
    z_warm: Array,
    optim: GaussNewton | LevenbergMarquardt,
) -> tuple[Any, Array, Array, Array, Array, Array, Array, Array]:
    is_linear_fp = _use_linear_fast_path(prep, cfg)

    def _eval_v(candidate: Any) -> tuple[DomainFunction, Array, Array | None]:
        functions = eqx.combine(candidate, held)
        base_field = functions[source_field]
        v_vol = _evaluate_domain_function_on_coords(
            base_field, prep.volume_coords, key=DOC_KEY0
        )
        v_end = (
            _evaluate_domain_function_on_coords(base_field, prep.end_coords, key=DOC_KEY0)
            if prep.end_coords is not None
            else None
        )
        return base_field, v_vol, v_end

    def _complete(
        candidate: Any, args: tuple[Mapping[str, Any], Array]
    ) -> GlobalRelationSolution:
        bd, z_init = args
        _, v_vol, v_end = _eval_v(candidate)
        sol = solve_global_relation(
            prep,
            v_vol,
            nonlinear_term,
            bd,
            z_init=z_init,
            config=cfg,
            v_at_end=v_end,
        )
        return _certified_solution_mask(sol, require_pd=cfg.require_pd_for_least_squares)

    def _residual_of_z(z: Array, candidate: Any, bd: Mapping[str, Any]) -> Array:
        functions = eqx.combine(candidate, held)
        base_field = functions[source_field]
        completed = DomainFunction(
            domain=base_field.domain,
            deps=base_field.deps,
            func=_CompletedGlobalRelationEvaluator(base_field.func, prep.lift, z, bd),
            metadata=_drop_model_construction_certificates(base_field.metadata),
        )
        updated = dict(functions)
        updated[source_field] = completed
        with derivative_runtime_context():
            pieces = tuple(
                _blocks_to_vector(
                    _evaluate_prepared_residual_term_enforced(
                        updated, term, iteration=iteration
                    )
                )
                for term in terms
            )
        return pieces[0] if len(pieces) == 1 else jnp.concatenate(pieces, axis=0)

    def _coupled_residual(candidate: Any, args: tuple[Mapping[str, Any], Array]) -> Array:
        bd, _ = args
        sol = _complete(candidate, args)
        return _residual_of_z(sol.z, candidate, bd)

    lin_provider = _build_runner_linearization_provider(
        prep,
        nonlinear_term,
        cfg,
        policy,
        is_linear_fp,
        _eval_v,
        _complete,
        _residual_of_z,
    )
    problem = NonlinearLeastSquaresProblem(
        _coupled_residual,
        problem_id=f"fokas-schwarz:{subdomain_id}",
        residual_linearization=lin_provider,
    )
    result = optim.solve(
        problem,
        params,
        termination=OptimizationTermination(maximum_steps=steps_per_cycle),
        args=(bdata, z_warm),
    )
    final_sol = _complete(result.parameters, (bdata, z_warm))
    final_res = jnp.asarray(result.residual, dtype=jnp.float64)
    final_loss = jnp.dot(final_res, final_res)
    ev = final_sol.evidence
    return (
        result.parameters,
        jax.lax.stop_gradient(final_sol.z),
        final_loss.reshape(()),
        jax.lax.stop_gradient(jnp.asarray(ev.converged, dtype=jnp.bool_).reshape(())),
        jax.lax.stop_gradient(jnp.asarray(ev.finite, dtype=jnp.bool_).reshape(())),
        jax.lax.stop_gradient(jnp.asarray(ev.pd_certified, dtype=jnp.bool_).reshape(())),
        jax.lax.stop_gradient(
            jnp.asarray(ev.sensitivity_status_code, dtype=jnp.int32).reshape(())
        ),
        jax.lax.stop_gradient(jnp.asarray(result.status, dtype=jnp.int32).reshape(())),
    )


@final
class _CompiledSubdomainRunner:
    """Compiles one native least-squares cycle kernel per subdomain and reuses it across cycles."""

    def __init__(
        self,
        subdomain: FokasSchwarzSubdomain,
        *,
        steps_per_cycle: int,
        residual_linearization_policy: JetFactoredLinearizationPolicy | None,
    ) -> None:
        self.subdomain = subdomain
        self.steps_per_cycle = steps_per_cycle
        self.policy = residual_linearization_policy
        physical = subdomain.solver.objective.prepare_training(
            range(len(subdomain.solver.terms)),
            scale=1.0,
            evaluation_key=DOC_KEY0,
            sampling_key=DOC_KEY0,
            iteration=jnp.asarray(1.0, dtype=jnp.float64),
        )
        self.prepared_terms = materialize_prepared_residual_terms(
            physical, require_all=True
        )
        self.iteration = physical.iteration
        _, model_state, fixed = partition_parameters(subdomain.solver.functions)
        self.held = eqx.combine(model_state, fixed)
        self.z_warm: Array = jnp.zeros(
            (subdomain.prepared_relation.num_unknowns,), dtype=jnp.float64
        )

    def run_cycle(
        self,
        solver: FunctionalSolver,
        bdata: Mapping[str, Any],
        optim: GaussNewton | LevenbergMarquardt,
    ) -> tuple[FunctionalSolver, DomainFunction, Array]:
        params, _, _ = partition_parameters(solver.functions)
        dyn_bdata = _normalize_dynamic_boundary_data(bdata)
        (
            new_params,
            new_z,
            loss,
            converged,
            finite,
            pd_certified,
            sensitivity_status_code,
            opt_status_code,
        ) = _compiled_run_subdomain_once(
            self.subdomain.prepared_relation,
            self.subdomain.nonlinear_term,
            self.subdomain.solver_config,
            self.subdomain.source_field,
            self.subdomain.subdomain_id,
            self.held,
            self.prepared_terms,
            self.iteration,
            self.steps_per_cycle,
            self.policy,
            params,
            dyn_bdata,
            self.z_warm,
            optim,
        )
        require_pd = self.subdomain.solver_config.require_pd_for_least_squares
        conv_ok = bool(jax.device_get(converged))
        fin_ok = bool(jax.device_get(finite))
        pd_ok = bool(jax.device_get(pd_certified)) if require_pd else True
        sens_code = int(jax.device_get(sensitivity_status_code))
        nonsingular = sens_code != int(SensitivityStatus.SINGULAR)
        z_finite = bool(jax.device_get(jnp.all(jnp.isfinite(new_z))))
        opt_status = OptimizationStatus(int(jax.device_get(opt_status_code)))
        if not (conv_ok and fin_ok and pd_ok and nonsingular and z_finite):
            raise RuntimeError(
                f"GlobalRelationCompletion failed on subdomain "
                f"{self.subdomain.subdomain_id!r} "
                f"(converged={conv_ok}, finite={fin_ok}, pd_certified={pd_ok}, "
                f"sensitivity_status={SensitivityStatus(sens_code).name}, "
                f"z_finite={z_finite}, optimizer_status={opt_status.name})."
            )
        loss_finite = bool(jax.device_get(jnp.isfinite(loss)))
        if opt_status in _FATAL_OPTIMIZER_STATUSES or not loss_finite:
            raise RuntimeError(
                f"GlobalRelationCompletion least-squares solve failed on subdomain "
                f"{self.subdomain.subdomain_id!r} "
                f"(optimizer_status={opt_status.name}, loss_finite={loss_finite})."
            )
        self.z_warm = new_z
        updated_functions = eqx.combine(new_params, self.held)
        updated_solver = eqx.tree_at(lambda s: s.functions, solver, updated_functions)
        base_field = updated_functions[self.subdomain.source_field]
        completed = DomainFunction(
            domain=base_field.domain,
            deps=base_field.deps,
            func=_CompletedGlobalRelationEvaluator(
                base_field.func,
                self.subdomain.prepared_relation.lift,
                new_z,
                dyn_bdata,
            ),
            metadata=_drop_model_construction_certificates(base_field.metadata),
        )
        return updated_solver, completed, loss


def _run_subdomain_step(
    subdomain: FokasSchwarzSubdomain,
    current_solver: FunctionalSolver,
    bdata: Mapping[str, Any],
    optim: Any,
    runner_cache: dict[int, _CompiledSubdomainRunner],
    idx: int,
    *,
    cycle: int,
    steps_per_cycle: int,
    step_seed: int,
    jit: bool,
    residual_linearization_policy: JetFactoredLinearizationPolicy | None,
) -> tuple[FunctionalSolver, DomainFunction, Array]:
    if _can_use_compiled_fast_path(subdomain, optim, bdata, jit=jit):
        runner = runner_cache.get(idx)
        if runner is None:
            runner = _CompiledSubdomainRunner(
                subdomain,
                steps_per_cycle=steps_per_cycle,
                residual_linearization_policy=residual_linearization_policy,
            )
            runner_cache[idx] = runner
        return runner.run_cycle(current_solver, bdata, optim)
    bound_solver, _ = subdomain.bind(bdata, solver=current_solver)
    trained = bound_solver.solve(
        num_iter=steps_per_cycle,
        optim=optim,
        seed=step_seed,
        jit=jit,
        keep_best=True,
        log_every=0,
        residual_linearization_policy=residual_linearization_policy,
    )
    completed_field, _ = subdomain.realize_completed_field(
        bdata, solver=trained, accepted_step=cycle
    )
    loss = jnp.asarray(trained.loss(key=jr.key(step_seed)), dtype=jnp.float64).reshape(())
    return trained, completed_field, loss


@dataclass(frozen=True, slots=True)
class _ValidatedSchwarzOptions:
    adapter: GlobalRelationSchwarzAdapter
    max_cycles: int
    steps_per_cycle: int
    relaxation: float
    tolerance: float
    sweep: SchwarzSweepOrder


def _validate_schwarz_solve_inputs(
    subdomains: GlobalRelationSchwarzAdapter | Sequence[FokasSchwarzSubdomain],
    interfaces: Sequence[FokasSchwarzInterface] | None,
    *,
    max_cycles: int,
    relaxation: float,
    optimizer_factory: Callable[..., Any] | None,
    steps_per_cycle: int,
    tolerance: float,
    sweep: SchwarzSweepOrder,
    residual_linearization_policy: JetFactoredLinearizationPolicy | None,
) -> _ValidatedSchwarzOptions:
    if isinstance(subdomains, GlobalRelationSchwarzAdapter):
        if interfaces is not None:
            raise ValueError(
                "Do not pass interfaces when subdomains is already a "
                "GlobalRelationSchwarzAdapter."
            )
        adapter = subdomains
    else:
        if interfaces is None:
            raise ValueError("interfaces must be provided when subdomains is a sequence.")
        adapter = GlobalRelationSchwarzAdapter(subdomains, interfaces)

    max_cycles_ = positive_integer(max_cycles, "max_cycles")
    steps_ = positive_integer(steps_per_cycle, "steps_per_cycle")
    relax_ = finite_real_scalar(relaxation, "relaxation")
    if not 0.0 < relax_ <= 1.0:
        raise ValueError("relaxation must lie in (0, 1].")
    tol_ = finite_real_scalar(tolerance, "tolerance")
    if tol_ < 0.0:
        raise ValueError("tolerance must be nonnegative.")
    sweep_ = parse(sweep, SchwarzSweepOrder, "sweep")
    if optimizer_factory is not None and not callable(optimizer_factory):
        raise TypeError("optimizer_factory must be callable or None.")
    if residual_linearization_policy is not None and not isinstance(
        residual_linearization_policy, JetFactoredLinearizationPolicy
    ):
        raise TypeError(
            "residual_linearization_policy must be JetFactoredLinearizationPolicy or None."
        )
    return _ValidatedSchwarzOptions(
        adapter=adapter,
        max_cycles=max_cycles_,
        steps_per_cycle=steps_,
        relaxation=relax_,
        tolerance=tol_,
        sweep=sweep_,
    )


def solve_fokas_schwarz(
    subdomains: GlobalRelationSchwarzAdapter | Sequence[FokasSchwarzSubdomain],
    /,
    *,
    interfaces: Sequence[FokasSchwarzInterface] | None = None,
    max_cycles: int = 10,
    relaxation: float = 1.0,
    optimizer_factory: Callable[..., Any] | None = None,
    steps_per_cycle: int = 20,
    tolerance: float = 1e-9,
    sweep: SchwarzSweepOrder = "gauss-seidel",
    seed: int = 0,
    jit: bool = True,
    residual_linearization_policy: JetFactoredLinearizationPolicy | None = None,
) -> FokasSchwarzResult:
    """Solve a multi-subdomain BVP via Fokas--Schwarz exact trace transmission.

    Each cycle solves every subdomain's local ``FunctionalSolver`` under exact
    ``GlobalRelationCompletion`` with incoming interface data prescribed from
    ``SchwarzTraceState``, extracts the completed outgoing interface traces,
    and checks global value jump ``max |u_i - u_j|`` and normal-flux jump
    ``max |dn u_i + dn u_j|``.
    """
    opts = _validate_schwarz_solve_inputs(
        subdomains,
        interfaces,
        max_cycles=max_cycles,
        relaxation=relaxation,
        optimizer_factory=optimizer_factory,
        steps_per_cycle=steps_per_cycle,
        tolerance=tolerance,
        sweep=sweep,
        residual_linearization_policy=residual_linearization_policy,
    )
    adapter = opts.adapter
    current_solvers: list[FunctionalSolver] = [sub.solver for sub in adapter.subdomains]
    completed_fields: list[DomainFunction | None] = [None] * len(adapter.subdomains)
    trace_state = adapter.initial_trace_state()
    consumed_targets: set[tuple[str, Literal["left", "right"]]] = set()
    runner_cache: dict[int, _CompiledSubdomainRunner] = {}
    history: list[FokasSchwarzCycleRecord] = []
    converged = False
    val_jump = jnp.asarray(jnp.inf, dtype=jnp.float64)
    flux_jump = jnp.asarray(jnp.inf, dtype=jnp.float64)

    for cycle in range(1, opts.max_cycles + 1):
        trace_state, losses = adapter._run_cycle(
            cycle,
            current_solvers,
            completed_fields,
            trace_state,
            consumed_targets,
            runner_cache,
            relaxation=opts.relaxation,
            optimizer_factory=optimizer_factory,
            steps_per_cycle=opts.steps_per_cycle,
            sweep=opts.sweep,
            seed=seed,
            jit=jit,
            residual_linearization_policy=residual_linearization_policy,
        )
        realized = tuple(f for f in completed_fields if f is not None)
        if len(realized) != len(adapter.subdomains):
            raise RuntimeError("Fokas--Schwarz cycle did not realize every subdomain.")
        val_jump, flux_jump = adapter.compute_interface_jumps(realized)
        cycle_finite = bool(jnp.isfinite(val_jump) & jnp.isfinite(flux_jump))
        cycle_conv = cycle_finite and (
            max(float(val_jump), float(flux_jump)) <= opts.tolerance
        )
        history.append(
            FokasSchwarzCycleRecord(
                cycle=cycle,
                max_value_jump=val_jump,
                max_flux_jump=flux_jump,
                subdomain_losses=losses,
                converged=cycle_conv,
            )
        )
        if cycle_conv:
            converged = True
            break

    final_fields = tuple(f for f in completed_fields if f is not None)
    if len(final_fields) != len(adapter.subdomains):
        raise RuntimeError("Fokas--Schwarz finished without all completed fields.")
    final_solvers = tuple(
        sub.bind(
            adapter.subdomain_boundary_data(idx, trace_state),
            solver=current_solvers[idx],
        )[0]
        for idx, sub in enumerate(adapter.subdomains)
    )
    return FokasSchwarzResult(
        solvers=final_solvers,
        completed_fields=final_fields,
        trace_state=trace_state,
        max_value_jump=val_jump,
        max_flux_jump=flux_jump,
        history=tuple(history),
        cycles_completed=len(history),
        converged=converged,
        status="converged" if converged else "max_cycles_reached",
    )


__all__ = [
    "CoordDim",
    "FokasSchwarzCycleRecord",
    "FokasSchwarzInterface",
    "FokasSchwarzResult",
    "FokasSchwarzSubdomain",
    "GlobalRelationSchwarzAdapter",
    "InterfacePointDim",
    "JumpPointDim",
    "SchwarzSweepOrder",
    "SchwarzTransmissionKind",
    "SubdomainDim",
    "solve_fokas_schwarz",
]
