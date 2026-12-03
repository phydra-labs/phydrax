#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Quarantined optional Diffrax temporal solver interop (`pip install phydrax[diffrax]`)."""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Callable
from math import isfinite, prod
from typing import Any, ClassVar, final

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein
from phydrax.typing import PyTree

from .._iteration import (
    bind_iteration_scope,
    finalize_iteration,
    initialize_iteration,
    IterationCapabilities,
    IterationCoordinates,
    IterationPhase,
    IterationPlan,
    IterationRecord,
    IterationRuntimeState,
    update_iteration,
)
from .._strict import StrictModule
from .._temporal_precision import TemporalPrecisionPolicy
from ..linalg import AbstractLinearOperator, AbstractRealCoordinateMap, ArraySpace
from ..stochastic._wiener import WienerRealization
from ._differential import (
    DifferentialProblem,
    DifferentialSolution,
    DifferentialVectorField,
)
from ._differential_ir import lower_deterministic_problem
from ._differential_solve import _validate_realization_interval
from ._hybrid_event import HybridGuardPlan
from ._save_schedule import validate_save_times
from ._split_differential import SplitDifferentialProblem
from ._state_packing import (
    _PreparedStateAdapter,
    ComplexStatePolicy,
    prepare_state_adapter,
    validate_real_backend_tree,
)
from ._temporal_adjoint import (
    AbstractTemporalAdjoint,
    BacksolveAdjoint,
    ForwardModeAdjoint,
    FrozenScheduleReplayAdjoint,
    ImplicitAdjoint,
    OnlineBinomialAdjoint,
)
from ._temporal_controllers import (
    AbstractDifferentialStepController,
    ClipStepSizeController,
    ConstantStepSize,
    DynamicBreakpointController,
    PIDController,
    StepTo,
)
from ._temporal_events import (
    DifferentialEvent,
    DifferentialEventCondition,
    SteadyStateCondition,
)
from ._temporal_interpolation import AbstractLocalInterpolation, LocalLinearInterpolation
from ._temporal_method import (
    configuration_id,
    NoiseRequirement,
    qualified_type_name,
    TemporalCheckpointing,
    TemporalDecisionSemantics,
    TemporalDifferentiationEvidence,
    TemporalDifferentiationForm,
    TemporalDifferentiationOrientation,
    TemporalEquationForm,
    TemporalEventSemantics,
    TemporalMethodCapabilities,
    TemporalMethodClass,
    TemporalSolveEvidence,
    TemporalStochasticSemantics,
)
from ._temporal_solvers import AbstractTemporalSolver
from ._temporal_status import (
    is_temporal_event,
    is_temporal_okay,
    temporal_status_array,
    TemporalStatus,
)


_MISSING_DIFFRAX_MESSAGE = (
    "DiffraxMethod requires the optional 'diffrax' dependency extra "
    "(`pip install phydrax[diffrax]`)."
)
_MISSING_LINEAX_MESSAGE = (
    "Operator Wiener terms under DiffraxMethod require the optional 'diffrax' "
    "dependency extra (`pip install phydrax[diffrax]`, providing lineax)."
)
_MISSING_OPTIMISTIX_MESSAGE = (
    "Continuous events under DiffraxMethod require the optional 'diffrax' "
    "dependency extra (`pip install phydrax[diffrax]`, providing optimistix)."
)


def _require_diffrax() -> Any:
    """Lazily verify and import the optional ``diffrax`` provider."""
    if importlib.util.find_spec("diffrax") is None:
        raise ImportError(_MISSING_DIFFRAX_MESSAGE)
    return importlib.import_module("diffrax")


def _require_lineax() -> Any:
    """Lazily verify and import ``lineax`` when operator Wiener terms are bridged."""
    if importlib.util.find_spec("lineax") is None:
        raise ImportError(_MISSING_LINEAX_MESSAGE)
    return importlib.import_module("lineax")


def _require_optimistix() -> Any:
    """Lazily verify and import ``optimistix`` when continuous events are bridged."""
    if importlib.util.find_spec("optimistix") is None:
        raise ImportError(_MISSING_OPTIMISTIX_MESSAGE)
    return importlib.import_module("optimistix")


# ---------------------------------------------------------------------------
# Diffrax capability and differentiation classification (lazy-imported)
# ---------------------------------------------------------------------------

_EXPLICIT: tuple[TemporalEquationForm, ...] = ("explicit-ode",)
_EXPLICIT_SDE: tuple[TemporalEquationForm, ...] = ("explicit-ode", "sde")
_ADDITIVE: tuple[TemporalEquationForm, ...] = ("additive-ode",)
_SDE: tuple[TemporalEquationForm, ...] = ("sde",)

_DIFFRAX_CAPABILITY_SPECS: tuple[tuple[str, dict[str, Any]], ...] = (
    (
        "Euler",
        {
            "method_class": "erk",
            "forms": _EXPLICIT_SDE,
            "order": 1,
            "dense": 1,
            "adaptive": False,
            "strong_orders": (("general", 0.5),),
            "noise_requirement": "general",
        },
    ),
    (
        "Heun",
        {
            "method_class": "erk",
            "forms": _EXPLICIT_SDE,
            "order": 2,
            "embedded": 1,
            "dense": 2,
            "adaptive": True,
            "strong_orders": (("general", 0.5),),
            "noise_requirement": "general",
        },
    ),
    (
        "Midpoint",
        {
            "method_class": "erk",
            "forms": _EXPLICIT_SDE,
            "order": 2,
            "embedded": 1,
            "dense": 2,
            "adaptive": True,
            "strong_orders": (("general", 0.5),),
            "noise_requirement": "general",
        },
    ),
    (
        "Ralston",
        {
            "method_class": "erk",
            "forms": _EXPLICIT_SDE,
            "order": 2,
            "embedded": 1,
            "dense": 2,
            "adaptive": True,
            "strong_orders": (("general", 0.5),),
            "noise_requirement": "general",
        },
    ),
    (
        "Bosh3",
        {
            "method_class": "erk",
            "forms": _EXPLICIT,
            "order": 3,
            "embedded": 2,
            "dense": 3,
            "adaptive": True,
        },
    ),
    (
        "Tsit5",
        {
            "method_class": "erk",
            "forms": _EXPLICIT,
            "order": 5,
            "embedded": 4,
            "dense": 5,
            "adaptive": True,
        },
    ),
    (
        "Dopri5",
        {
            "method_class": "erk",
            "forms": _EXPLICIT,
            "order": 5,
            "embedded": 4,
            "dense": 5,
            "adaptive": True,
        },
    ),
    (
        "Dopri8",
        {
            "method_class": "erk",
            "forms": _EXPLICIT,
            "order": 8,
            "embedded": 7,
            "dense": 8,
            "adaptive": True,
        },
    ),
    (
        "ImplicitEuler",
        {
            "method_class": "dirk",
            "forms": _EXPLICIT,
            "order": 1,
            "embedded": 2,
            "dense": 1,
            "adaptive": True,
            "a_stable": True,
            "l_stable": True,
            "stiffly_accurate": True,
        },
    ),
    (
        "Kvaerno3",
        {
            "method_class": "dirk",
            "forms": _EXPLICIT,
            "order": 3,
            "embedded": 2,
            "dense": 3,
            "adaptive": True,
            "a_stable": True,
            "l_stable": True,
            "stiffly_accurate": True,
        },
    ),
    (
        "Kvaerno4",
        {
            "method_class": "dirk",
            "forms": _EXPLICIT,
            "order": 4,
            "embedded": 3,
            "dense": 3,
            "adaptive": True,
            "a_stable": True,
            "l_stable": True,
            "stiffly_accurate": True,
        },
    ),
    (
        "Kvaerno5",
        {
            "method_class": "dirk",
            "forms": _EXPLICIT,
            "order": 5,
            "embedded": 4,
            "dense": 3,
            "adaptive": True,
            "a_stable": True,
            "l_stable": True,
            "stiffly_accurate": True,
        },
    ),
    (
        "KenCarp3",
        {
            "method_class": "ark",
            "forms": _ADDITIVE,
            "order": 3,
            "embedded": 2,
            "dense": 2,
            "adaptive": True,
            "a_stable": True,
            "l_stable": True,
            "stiffly_accurate": True,
        },
    ),
    (
        "KenCarp4",
        {
            "method_class": "ark",
            "forms": _ADDITIVE,
            "order": 4,
            "embedded": 3,
            "dense": 3,
            "adaptive": True,
            "a_stable": True,
            "l_stable": True,
            "stiffly_accurate": True,
        },
    ),
    (
        "KenCarp5",
        {
            "method_class": "ark",
            "forms": _ADDITIVE,
            "order": 5,
            "embedded": 4,
            "dense": 3,
            "adaptive": True,
            "a_stable": True,
            "l_stable": True,
            "stiffly_accurate": True,
        },
    ),
    (
        "Sil3",
        {
            "method_class": "ark",
            "forms": _ADDITIVE,
            "order": 2,
            "embedded": 2,
            "dense": 2,
            "adaptive": True,
            "a_stable": True,
        },
    ),
    (
        "SemiImplicitEuler",
        {
            "method_class": "partitioned",
            "forms": ("partitioned",),
            "order": 1,
            "dense": 1,
            "adaptive": False,
            "symplectic": True,
        },
    ),
    (
        "LeapfrogMidpoint",
        {
            "method_class": "partitioned",
            "forms": _EXPLICIT,
            "order": 2,
            "dense": 1,
            "adaptive": False,
            "reversible": True,
        },
    ),
    (
        "ReversibleHeun",
        {
            "method_class": "erk",
            "forms": _EXPLICIT_SDE,
            "order": 2,
            "embedded": 1,
            "dense": 1,
            "adaptive": True,
            "reversible": True,
            "strong_orders": (("general", 0.5),),
            "noise_requirement": "general",
        },
    ),
    (
        "EulerHeun",
        {
            "method_class": "stochastic-rk",
            "forms": _SDE,
            "order": 1,
            "dense": 1,
            "adaptive": False,
            "strong_orders": (("general", 0.5),),
            "noise_requirement": "general",
        },
    ),
    (
        "ItoMilstein",
        {
            "method_class": "stochastic-rk",
            "forms": _SDE,
            "order": 1,
            "dense": 1,
            "adaptive": False,
            "strong_orders": (("additive", 1.0), ("commutative", 1.0)),
            "noise_requirement": "commutative",
        },
    ),
    (
        "StratonovichMilstein",
        {
            "method_class": "stochastic-rk",
            "forms": _SDE,
            "order": 1,
            "dense": 1,
            "adaptive": False,
            "strong_orders": (("additive", 1.0), ("commutative", 1.0)),
            "noise_requirement": "commutative",
        },
    ),
    (
        "SEA",
        {
            "method_class": "stochastic-rk",
            "forms": _SDE,
            "order": 1,
            "dense": 1,
            "adaptive": False,
            "strong_orders": (("additive", 1.0),),
            "noise_requirement": "additive",
            "levy_area": "space_time",
        },
    ),
    (
        "SRA1",
        {
            "method_class": "stochastic-rk",
            "forms": _SDE,
            "order": 1,
            "dense": 1,
            "adaptive": False,
            "strong_orders": (("additive", 1.5),),
            "noise_requirement": "additive",
            "levy_area": "space_time",
        },
    ),
    (
        "ShARK",
        {
            "method_class": "stochastic-rk",
            "forms": _SDE,
            "order": 1,
            "dense": 1,
            "adaptive": False,
            "strong_orders": (("additive", 1.5),),
            "noise_requirement": "additive",
            "levy_area": "space_time",
        },
    ),
    (
        "SlowRK",
        {
            "method_class": "stochastic-rk",
            "forms": _SDE,
            "order": 1,
            "dense": 1,
            "adaptive": False,
            "strong_orders": (("additive", 1.5), ("commutative", 1.5), ("general", 0.5)),
            "noise_requirement": "general",
            "levy_area": "space_time",
        },
    ),
    (
        "GeneralShARK",
        {
            "method_class": "stochastic-rk",
            "forms": _SDE,
            "order": 1,
            "dense": 1,
            "adaptive": False,
            "strong_orders": (("additive", 1.5), ("commutative", 1.0), ("general", 0.5)),
            "noise_requirement": "general",
            "levy_area": "space_time",
        },
    ),
    (
        "SPaRK",
        {
            "method_class": "stochastic-rk",
            "forms": _SDE,
            "order": 1,
            "dense": 1,
            "adaptive": True,
            "strong_orders": (("additive", 1.5), ("commutative", 1.0), ("general", 0.5)),
            "noise_requirement": "general",
            "levy_area": "space_time",
        },
    ),
)


def _capabilities_from_spec(
    name: str, spec: dict[str, Any], /
) -> TemporalMethodCapabilities:
    method_class: TemporalMethodClass = spec["method_class"]
    forms: tuple[TemporalEquationForm, ...] = spec["forms"]
    noise_req: NoiseRequirement = spec.get("noise_requirement", "none")
    return TemporalMethodCapabilities(
        equation_forms=forms,
        method_class=method_class,
        order=spec["order"],
        embedded_order=spec.get("embedded"),
        dense_order=spec.get("dense"),
        strong_orders=spec.get("strong_orders", ()),
        adaptive=spec["adaptive"],
        a_stable=spec.get("a_stable", False),
        l_stable=spec.get("l_stable", False),
        stiffly_accurate=spec.get("stiffly_accurate", False),
        symplectic=spec.get("symplectic", False),
        reversible=spec.get("reversible", False),
        noise_requirement=noise_req,
        levy_area=spec.get("levy_area"),
        method_id=f"temporal:diffrax:{name}",
    )


def _classify_diffrax_solver(solver: Any, /) -> TemporalMethodCapabilities:
    dfx = _require_diffrax()
    for name, spec in _DIFFRAX_CAPABILITY_SPECS:
        cls = getattr(dfx, name, None)
        if cls is not None and isinstance(solver, cls):
            return _capabilities_from_spec(name, spec)
    return TemporalMethodCapabilities(
        equation_forms=("explicit-ode",),
        method_class="unknown",
        order=None,
        adaptive=isinstance(solver, dfx.AbstractAdaptiveSolver),
        method_id=f"temporal:diffrax:unknown:{qualified_type_name(solver)}",
        verified=False,
    )


def _classify_diffrax_adjoint(
    adjoint: Any,
    /,
    *,
    adaptive: bool,
    has_event: bool,
    stochastic: bool,
    maximum_steps: int | None,
) -> TemporalDifferentiationEvidence:
    dfx = _require_diffrax()
    implementation_id = configuration_id(adjoint, prefix="adjoint")
    decision_semantics: TemporalDecisionSemantics = (
        "frozen-adaptive-schedule" if adaptive else "fixed-grid"
    )
    stochastic_semantics: TemporalStochasticSemantics = (
        "fixed-realization-pathwise" if stochastic else "deterministic"
    )
    event_semantics: TemporalEventSemantics = (
        "backend-branchwise-unqualified" if has_event else "none"
    )
    checkpoint_count: int | None = None
    verified = True
    if isinstance(adjoint, dfx.RecursiveCheckpointAdjoint):
        form: TemporalDifferentiationForm = "discretize-then-optimize"
        orientations: tuple[TemporalDifferentiationOrientation, ...] = ("reverse",)
        checkpointing: TemporalCheckpointing = "online-binomial"
        checkpoint_count = adjoint.checkpoints
        verified = checkpoint_count is not None or maximum_steps is not None
    elif isinstance(adjoint, dfx.ForwardMode):
        form = "discretize-then-optimize"
        orientations = ("forward",)
        checkpointing = "none"
    elif isinstance(adjoint, dfx.DirectAdjoint):
        form = "discretize-then-optimize"
        orientations = ("forward", "reverse")
        checkpointing = "bounded-rematerialization"
        verified = maximum_steps is not None
    elif isinstance(adjoint, dfx.ImplicitAdjoint):
        form = "implicit-solution-map"
        orientations = ("reverse",)
        checkpointing = "backend-defined"
    elif isinstance(adjoint, dfx.BacksolveAdjoint):
        form = "optimize-then-discretize"
        orientations = ("reverse",)
        checkpointing = "none"
        event_semantics = "unsupported" if has_event else "none"
        verified = not has_event and not stochastic
    else:
        form = "unknown"
        orientations = ()
        checkpointing = "backend-defined"
        decision_semantics = "backend-defined"
        event_semantics = "unknown" if has_event else "none"
        stochastic_semantics = "unknown" if stochastic else "deterministic"
        verified = False
    return TemporalDifferentiationEvidence(
        form=form,
        orientations=orientations,
        checkpointing=checkpointing,
        checkpoint_count=checkpoint_count,
        decision_semantics=decision_semantics,
        event_semantics=event_semantics,
        stochastic_semantics=stochastic_semantics,
        implementation_id=implementation_id,
        verified=verified,
    )


# ---------------------------------------------------------------------------
# DiffraxMethod public adapter
# ---------------------------------------------------------------------------


@final
class DiffraxMethod(AbstractTemporalSolver):
    """Optional adapter delegating ``solve_differential`` to a ``diffrax`` solver.

    Requires the optional extra ``pip install phydrax[diffrax]``. Dynamic array
    leaves inside ``solver``, ``stepsize_controller``, or ``adjoint`` remain
    JAX PyTree leaves so parameters stay differentiable without static-capture
    warnings.
    """

    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        LocalLinearInterpolation
    )
    solver: Any
    stepsize_controller: Any | None
    adjoint: Any | None
    complex_state_policy: ComplexStatePolicy | None
    capabilities: TemporalMethodCapabilities = eqx.field(static=True)
    solver_id: str = eqx.field(static=True)

    def __init__(
        self,
        solver: Any,
        /,
        *,
        stepsize_controller: Any | None = None,
        adjoint: Any | None = None,
        complex_state_policy: ComplexStatePolicy | None = None,
        solver_id: str | None = None,
    ) -> None:
        dfx = _require_diffrax()
        if not isinstance(solver, dfx.AbstractSolver):
            raise TypeError(
                "DiffraxMethod requires a diffrax.AbstractSolver instance; "
                f"got {type(solver).__name__}."
            )
        if stepsize_controller is not None and not isinstance(
            stepsize_controller, dfx.AbstractStepSizeController
        ):
            raise TypeError(
                "DiffraxMethod stepsize_controller must be a diffrax.AbstractStepSizeController or None."
            )
        if adjoint is not None and not isinstance(adjoint, dfx.AbstractAdjoint):
            raise TypeError(
                "DiffraxMethod adjoint must be a diffrax.AbstractAdjoint or None."
            )
        if complex_state_policy is not None and not isinstance(
            complex_state_policy, ComplexStatePolicy
        ):
            raise TypeError(
                "DiffraxMethod complex_state_policy must be ComplexStatePolicy or None."
            )
        resolved_id = (
            f"solver:diffrax:{type(solver).__name__}"
            if solver_id is None
            else str(solver_id)
        )
        if not resolved_id:
            raise ValueError("DiffraxMethod solver_id must be non-empty.")
        self.solver = solver
        self.stepsize_controller = stepsize_controller
        self.adjoint = adjoint
        self.complex_state_policy = complex_state_policy
        self.capabilities = _classify_diffrax_solver(solver)
        self.solver_id = resolved_id

    def init(
        self,
        ctx: Any,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        /,
    ) -> Any:
        del ctx, t0, t1, y0, args
        raise NotImplementedError(
            "DiffraxMethod executes through solve_differential / solve_differential_ensemble."
        )

    def step(
        self,
        ctx: Any,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        solver_state: Any,
        made_jump: Array,
        /,
        *,
        right_at_start: Array | None = None,
        right_at_end: Array | None = None,
        dense: bool = True,
    ) -> Any:
        del ctx, t0, t1, y0, args, solver_state, made_jump
        del right_at_start, right_at_end, dense
        raise NotImplementedError(
            "DiffraxMethod executes through solve_differential / solve_differential_ensemble."
        )

    def dense_info_spec(self, y0: PyTree[Any], /) -> Any:
        del y0
        raise NotImplementedError(
            "DiffraxMethod executes through solve_differential / solve_differential_ensemble."
        )


# ---------------------------------------------------------------------------
# Diffrax execution helpers
# ---------------------------------------------------------------------------


@final
class _DiffraxVectorizedDenseInterpolation(StrictModule):
    """Dense Diffrax interpolation over shared arbitrarily shaped query times."""

    interpolation: Any
    precision: TemporalPrecisionPolicy
    state_adapter: _PreparedStateAdapter
    sample_shape: tuple[int, ...] = eqx.field(static=True)

    def __init__(
        self,
        interpolation: Any,
        sample_shape: tuple[int, ...],
        precision: TemporalPrecisionPolicy,
        state_adapter: _PreparedStateAdapter,
        /,
    ) -> None:
        samples = tuple(sample_shape)
        batch_ndim = len(samples)
        self.interpolation = jax.tree.map(
            lambda value: value.reshape((-1,) + value.shape[batch_ndim:]),
            interpolation,
            is_leaf=eqx.is_array,
        )
        self.precision = precision
        self.state_adapter = state_adapter
        self.sample_shape = samples

    @eqx.filter_jit
    def evaluate(
        self,
        query_times: ArrayLike,
        /,
        *,
        left: bool = True,
    ) -> Any:
        if not isinstance(left, bool):
            raise TypeError("left must be a bool.")
        query = jnp.asarray(query_times)
        if jnp.iscomplexobj(query):
            raise TypeError("Dense interpolation query times must be real-valued.")
        if query.size == 0:
            raise ValueError("Dense interpolation query times must be non-empty.")
        query = query.astype(jnp.dtype(self.state_adapter.backend_dtype))
        query = eqx.error_if(
            query,
            ~jnp.all(jnp.isfinite(query)),
            "Dense interpolation query times must be finite.",
        )
        bounds = jax.vmap(lambda interp: jnp.stack((interp.t0, interp.t1)))(
            self.interpolation
        )
        lower = jnp.max(jnp.minimum(bounds[:, 0], bounds[:, 1]))
        upper = jnp.min(jnp.maximum(bounds[:, 0], bounds[:, 1]))
        query = eqx.error_if(
            query,
            jnp.any((query < lower) | (query > upper)),
            "Dense interpolation query times must lie within every solution interval.",
        )
        flat_times = query.reshape(-1)
        values = jax.vmap(
            lambda interp: jax.vmap(lambda time: interp.evaluate(time, left=left))(
                flat_times
            )
        )(self.interpolation)
        values = self.state_adapter.unpack_values(values, 2)
        if self.state_adapter.tree_mode and self.state_adapter.coordinates is not None:
            source_specs = self.state_adapter.coordinates.source_space.structure()
            reshaped = jax.tree.map(
                lambda leaf, spec: leaf.reshape(
                    self.sample_shape + query.shape + tuple(spec.shape)
                ),
                values,
                source_specs,
            )
            return self.precision.output(reshaped)
        return self.precision.output(
            jax.tree.map(
                lambda leaf: leaf.reshape(
                    self.sample_shape + query.shape + leaf.shape[2:]
                ),
                values,
            )
        )


def _dfx_levy_area(dfx: Any, kind: str, /) -> type:
    if kind == "brownian":
        return dfx.BrownianIncrement
    if kind == "space_time":
        return dfx.SpaceTimeLevyArea
    if kind == "space_time_time":
        return dfx.SpaceTimeTimeLevyArea
    raise ValueError(f"Unsupported Lévy area kind {kind!r}.")


def _map_diffrax_status(dfx: Any, result: Any, /) -> Array:
    """Map one scalar or batched ``dfx.RESULTS`` value to ``TemporalStatus`` int32."""
    is_succ = result == dfx.RESULTS.successful
    is_ev = result == dfx.RESULTS.event_occurred
    is_max = (result == dfx.RESULTS.max_steps_reached) | (
        result == dfx.RESULTS.max_steps_rejected
    )
    is_dtmin = result == dfx.RESULTS.dt_min_reached
    is_lin = (
        (result == dfx.RESULTS.singular)
        | (result == dfx.RESULTS.breakdown)
        | (result == dfx.RESULTS.stagnation)
        | (result == dfx.RESULTS.conlim)
    )
    is_nonfinite = (result == dfx.RESULTS.nonfinite) | (
        result == dfx.RESULTS.nonfinite_input
    )
    code = jnp.where(
        is_succ,
        temporal_status_array(TemporalStatus.SUCCESS),
        jnp.where(
            is_ev,
            temporal_status_array(TemporalStatus.EVENT_OCCURRED),
            jnp.where(
                is_max,
                temporal_status_array(TemporalStatus.MAX_STEPS_REACHED),
                jnp.where(
                    is_dtmin,
                    temporal_status_array(TemporalStatus.DT_MIN_REACHED),
                    jnp.where(
                        is_lin,
                        temporal_status_array(TemporalStatus.LINEAR_SOLVE_FAILED),
                        jnp.where(
                            is_nonfinite,
                            temporal_status_array(TemporalStatus.NONFINITE_STATE),
                            temporal_status_array(TemporalStatus.NONLINEAR_SOLVE_FAILED),
                        ),
                    ),
                ),
            ),
        ),
    )
    return code.astype(jnp.int32)


def _bridge_controller(
    dfx: Any,
    method: DiffraxMethod,
    outer_controller: AbstractDifferentialStepController | Any | None,
    *,
    rtol: float,
    atol: float,
) -> Any:
    if method.stepsize_controller is not None:
        if outer_controller is not None:
            raise ValueError(
                "Pass stepsize_controller either on DiffraxMethod or on solve_differential, not both."
            )
        return method.stepsize_controller
    if outer_controller is None:
        if isinstance(method.solver, dfx.AbstractAdaptiveSolver):
            return dfx.PIDController(rtol=float(rtol), atol=float(atol))
        return dfx.ConstantStepSize()
    if isinstance(outer_controller, dfx.AbstractStepSizeController):
        return outer_controller
    if isinstance(outer_controller, ConstantStepSize):
        if outer_controller.step_ts is not None or outer_controller.jump_ts is not None:
            raise ValueError(
                "Diffrax ConstantStepSize cannot honor fixed-step breakpoints; "
                "use a native solver or supply a complete StepTo grid."
            )
        return dfx.ConstantStepSize()
    if isinstance(outer_controller, StepTo):
        if outer_controller.jump_ts is not None:
            raise ValueError("Diffrax StepTo cannot honor jump_ts; use a native solver.")
        return dfx.StepTo(ts=outer_controller.ts)
    if isinstance(
        outer_controller, (ClipStepSizeController, DynamicBreakpointController)
    ):
        if (
            isinstance(outer_controller, ClipStepSizeController)
            and outer_controller.store_rejected_steps
        ):
            raise ValueError(
                "Diffrax rejected-step storage requires an explicit capacity; "
                "pass a diffrax.ClipStepSizeController with store_rejected_steps set."
            )
        inner = _bridge_controller(
            dfx, method, outer_controller.controller, rtol=rtol, atol=atol
        )
        if not isinstance(inner, dfx.AbstractAdaptiveStepSizeController):
            raise ValueError(
                "Diffrax breakpoint clipping requires an adaptive controller."
            )
        return dfx.ClipStepSizeController(
            inner, step_ts=outer_controller.step_ts, jump_ts=outer_controller.jump_ts
        )
    if isinstance(outer_controller, PIDController):
        optx = _require_optimistix()
        if outer_controller.nonlinear_shrink != 0.5:
            raise ValueError("Diffrax PIDController cannot set nonlinear_shrink.")
        return dfx.PIDController(
            rtol=outer_controller.rtol,
            atol=outer_controller.atol,
            norm=optx.max_norm if outer_controller.norm == "max" else optx.rms_norm,
            pcoeff=outer_controller.pcoeff,
            icoeff=outer_controller.icoeff,
            dcoeff=outer_controller.dcoeff,
            dtmin=outer_controller.dtmin,
            dtmax=outer_controller.dtmax,
            force_dtmin=outer_controller.force_dtmin,
            safety=outer_controller.safety,
            factormin=outer_controller.factormin,
            factormax=outer_controller.factormax,
            step_ts=outer_controller.step_ts,
            jump_ts=outer_controller.jump_ts,
        )
    raise TypeError(
        "Unsupported stepsize_controller for DiffraxMethod; pass ConstantStepSize, "
        f"StepTo, PIDController, or a diffrax controller, got {type(outer_controller).__name__}."
    )


def _bridge_adjoint(
    dfx: Any,
    method: DiffraxMethod,
    outer_adjoint: AbstractTemporalAdjoint | Any | None,
) -> Any:
    if method.adjoint is not None:
        if outer_adjoint is not None:
            raise ValueError(
                "Pass adjoint either on DiffraxMethod or on solve_differential, not both."
            )
        return method.adjoint
    if outer_adjoint is None:
        return dfx.RecursiveCheckpointAdjoint()
    if isinstance(outer_adjoint, dfx.AbstractAdjoint):
        return outer_adjoint
    if isinstance(outer_adjoint, OnlineBinomialAdjoint):
        return dfx.RecursiveCheckpointAdjoint(checkpoints=outer_adjoint.checkpoints)
    if isinstance(outer_adjoint, ForwardModeAdjoint):
        return dfx.ForwardMode()
    if isinstance(outer_adjoint, FrozenScheduleReplayAdjoint):
        return dfx.DirectAdjoint()
    if isinstance(outer_adjoint, BacksolveAdjoint):
        return dfx.BacksolveAdjoint()
    if isinstance(outer_adjoint, ImplicitAdjoint):
        return dfx.ImplicitAdjoint()
    raise TypeError(
        f"Unsupported adjoint {type(outer_adjoint).__name__} for DiffraxMethod."
    )


@final
class _DiffraxConditionBridge(StrictModule):
    guard: Any
    state_adapter: _PreparedStateAdapter

    def __call__(self, t: Array, y: PyTree[Any], args: Any, **kwargs: Any) -> Array:
        del kwargs
        return jnp.asarray(
            self.guard(
                t,
                self.state_adapter.unpack_state(y),
                self.state_adapter.unpack_args(args),
            )
        )


@final
class _DiffraxSteadyStateBridge(StrictModule):
    condition: SteadyStateCondition
    vector_field: Any
    state_adapter: _PreparedStateAdapter

    def __call__(self, t: Array, y: PyTree[Any], args: Any, **kwargs: Any) -> Array:
        del kwargs
        return self.condition.check(
            t,
            self.state_adapter.unpack_state(y),
            self.state_adapter.unpack_args(args),
            self.vector_field,
        )


def _bridge_event(
    dfx: Any,
    event: Any | None,
    state_adapter: _PreparedStateAdapter,
    public_vf: Any,
    sample_t: Array,
    sample_y_packed: Any,
    sample_args_packed: Any,
    /,
) -> Any | None:
    if event is None:
        return None
    if isinstance(event, dfx.Event):
        if not state_adapter.active:
            return event
        wrapped = jax.tree.map(
            lambda fn: _DiffraxConditionBridge(fn, state_adapter),
            event.cond_fn,
            is_leaf=callable,
        )
        return dfx.Event(
            wrapped, root_finder=event.root_finder, direction=event.direction
        )
    if isinstance(event, HybridGuardPlan):
        event = DifferentialEvent(DifferentialEventCondition.from_guard_plan(event))
    elif isinstance(event, (DifferentialEventCondition, SteadyStateCondition)):
        event = DifferentialEvent(event)
    if not isinstance(event, DifferentialEvent):
        raise TypeError(
            "DiffraxMethod event must be DifferentialEvent, DifferentialEventCondition, "
            "HybridGuardPlan, SteadyStateCondition, diffrax.Event, or None."
        )
    cond_bridges: list[Any] = []
    directions: list[bool | None] = []
    has_continuous = False
    for cond in event.flat_conditions:
        if isinstance(cond, SteadyStateCondition):
            cond_bridges.append(_DiffraxSteadyStateBridge(cond, public_vf, state_adapter))
            directions.append(True)
            continue
        if not cond.terminal or cond.reset is not None:
            raise ValueError(
                "DiffraxMethod only supports terminal events without state resets; "
                "use a native Phydrax temporal solver for non-terminal events or state resets."
            )
        bridge = _DiffraxConditionBridge(cond.guard, state_adapter)
        out_shape = eqx.filter_eval_shape(
            bridge, sample_t, sample_y_packed, sample_args_packed
        )
        if out_shape.dtype != jnp.dtype(jnp.bool_):
            has_continuous = True
        cond_bridges.append(bridge)
        directions.append(None if cond.direction == 0 else (cond.direction == 1))
    cond_tree = jax.tree.unflatten(event.condition_treedef, cond_bridges)
    dir_tree = jax.tree.unflatten(event.condition_treedef, directions)
    root_finder = None
    if has_continuous:
        optx = _require_optimistix()
        root_finder = optx.Newton(
            rtol=event.root_termination.relative_residual,
            atol=event.root_termination.absolute_residual,
        )
    return dfx.Event(cond_tree, root_finder=root_finder, direction=dir_tree)


def _dfx_vector_field(
    function: DifferentialVectorField,
    state_adapter: _PreparedStateAdapter,
    /,
) -> Callable[[Any, PyTree[Any], PyTree[Any]], PyTree[Any]]:
    def evaluate(t: Any, state: PyTree[Any], args: PyTree[Any]) -> PyTree[Any]:
        public_state = state_adapter.unpack_state(state)
        public_args = state_adapter.unpack_args(args)
        value = function(t, public_state, public_args)
        return state_adapter.pack_state(value, owner="Vector field")

    return evaluate


def _apply_structured_wiener_term(
    term: Any,
    coeff: Any,
    local: Array,
    tangent_shape: tuple[int, ...],
    /,
) -> Array:
    if term.representation == "operator":
        if not isinstance(coeff, AbstractLinearOperator):
            raise TypeError(
                "Operator Wiener coefficients must return AbstractLinearOperator."
            )
        local_in = (
            local.astype(coeff.source.dtype)
            if isinstance(coeff.source, ArraySpace) and local.dtype != coeff.source.dtype
            else local
        )
        return jnp.asarray(coeff.mv(local_in))
    if term.representation == "diagonal":
        return jnp.asarray(coeff) * local
    t_size = prod(tangent_shape) if tangent_shape else 1
    mat = jnp.asarray(coeff).reshape((t_size, term.noise_size))
    return ein.contract("ij,j->i", mat, local.reshape((term.noise_size,))).reshape(
        tangent_shape
    )


def _eval_structured_wiener_coeffs(
    problem: DifferentialProblem,
    time: Any,
    public_state: Any,
    public_args: Any,
    tangent_shape: tuple[int, ...],
    /,
) -> tuple[Any, ...]:
    return tuple(
        term.coefficient_operator(
            time, public_state, public_args, output_shape=tangent_shape
        )
        if term.representation == "operator"
        else term.coefficient_array(
            time, public_state, public_args, output_shape=tangent_shape
        )
        for term in problem.wiener_terms
    )


def _dfx_combined_diffusion(
    problem: DifferentialProblem,
    path_sign: Array,
    state_adapter: _PreparedStateAdapter,
    /,
) -> Callable[[Any, PyTree[Any], PyTree[Any]], Any]:
    structured = any(term.representation != "dense" for term in problem.wiener_terms)
    lx = _require_lineax() if structured else None

    def evaluate(time: Any, state: PyTree[Any], args: PyTree[Any]) -> Any:
        public_state = state_adapter.unpack_state(state)
        public_args = state_adapter.unpack_args(args)
        tangent_shape = problem.tangent_shape
        if tangent_shape is None:
            raise RuntimeError("Stochastic array problem lacks a tangent shape.")
        if not structured:
            cols = [
                term.coefficient_array(
                    time, public_state, public_args, output_shape=tangent_shape
                ).reshape(tangent_shape + (term.noise_size,))
                for term in problem.wiener_terms
            ]
            combined = path_sign * jnp.concatenate(cols, axis=-1)
            return state_adapter.pack_diffusion(
                combined, problem.noise_shape, output_shape=tangent_shape
            )
        noise_layout = problem.noise_layout
        if noise_layout is None:
            raise RuntimeError("Structured Wiener terms require a noise layout.")
        coeffs = _eval_structured_wiener_coeffs(
            problem, time, public_state, public_args, tangent_shape
        )

        def apply(control: ArrayLike) -> Array:
            flat_ctrl = jnp.asarray(control).reshape(problem.noise_shape)
            total = jnp.zeros(tangent_shape, dtype=public_state.dtype)
            for term, block, coeff in zip(
                problem.wiener_terms, noise_layout.blocks, coeffs, strict=True
            ):
                local = flat_ctrl[block.start : block.stop].reshape(block.shape)
                total = total + _apply_structured_wiener_term(
                    term, coeff, local, tangent_shape
                )
            return state_adapter.pack_tangent(
                path_sign * total, tangent_shape, owner="Diffusion action"
            )

        if lx is None:
            raise RuntimeError("Structured Wiener terms require lineax.")
        return lx.FunctionLinearOperator(
            apply,
            jax.ShapeDtypeStruct(problem.noise_shape, public_state.real.dtype),
            closure_convert=False,
        )

    return evaluate


def _validate_dfx_stochastic_solver(
    dfx: Any,
    problem: DifferentialProblem,
    method: DiffraxMethod,
    realization: WienerRealization,
    /,
) -> None:
    solver = method.solver
    is_ito = isinstance(solver, dfx.AbstractItoSolver)
    is_strat = isinstance(solver, dfx.AbstractStratonovichSolver)
    if not is_ito and not is_strat:
        raise ValueError(
            "A stochastic problem requires a Diffrax solver marked as Itô or Stratonovich."
        )
    if not problem.additive_noise:
        if problem.interpretation == "ito" and not is_ito:
            raise ValueError("An Itô problem requires an Itô-compatible Diffrax solver.")
        if problem.interpretation == "stratonovich" and not is_strat:
            raise ValueError(
                "A Stratonovich problem requires a Stratonovich-compatible Diffrax solver."
            )
    if isinstance(solver, dfx.AbstractSRK):
        provided = _dfx_levy_area(dfx, realization.levy_area)
        required = solver.minimal_levy_area
        if not issubclass(provided, required):
            raise ValueError(
                f"{type(solver).__name__} requires {required.__name__}, "
                f"but realization provides {provided.__name__}."
            )
    structures = tuple(term.structure for term in problem.wiener_terms)
    if method.capabilities.noise_requirement == "additive" and any(
        s != "additive" for s in structures
    ):
        raise ValueError(f"{type(solver).__name__} requires explicitly additive noise.")
    if method.capabilities.noise_requirement == "commutative" and any(
        s == "general" for s in structures
    ):
        raise ValueError(
            f"{type(solver).__name__} requires explicitly commutative noise."
        )


def _split_backsolve_record(native: Any, count: int, /) -> Any:
    times = jnp.asarray(native.ts)
    terminal = jnp.sum(jnp.isfinite(times)) - 1
    requested = jnp.arange(count) < terminal

    def requested_values(leaf: Array) -> Array:
        mask = requested.reshape((count,) + (1,) * (leaf.ndim - 1))
        return jnp.where(mask, leaf[:count], jnp.inf)

    return eqx.tree_at(
        lambda sol: (sol.ts, sol.ys),
        native,
        (
            {"requested": requested_values(times), "terminal": times[terminal][None]},
            {
                "requested": jax.tree.map(requested_values, native.ys),
                "terminal": jax.tree.map(lambda leaf: leaf[terminal][None], native.ys),
            },
        ),
    )


def _dfx_valid_mask(times: Array, states: Any, /, *, sample_ndim: int) -> Array:
    if eqx.is_array_like(states):
        arr = jnp.asarray(states)
        state_axes = tuple(range(sample_ndim + 1, arr.ndim))
        finite = jnp.isfinite(arr)
        if state_axes:
            finite = jnp.all(finite, axis=state_axes)
        return jnp.isfinite(times) & finite
    leaf_ok = tuple(
        jnp.all(jnp.isfinite(leaf), axis=tuple(range(sample_ndim + 1, leaf.ndim)))
        for leaf in jax.tree.leaves(states)
    )
    return jnp.isfinite(times) & jnp.all(jnp.stack(leaf_ok), axis=0)


def _run_dfx_single(
    dfx: Any,
    problem: DifferentialProblem | SplitDifferentialProblem,
    save_times: Array,
    *,
    initial_state: Any | None,
    realization: WienerRealization | None,
    path_key: Array | None,
    path_sign: Array | None,
    method: DiffraxMethod,
    precision: TemporalPrecisionPolicy,
    state_adapter: _PreparedStateAdapter,
    controller: Any,
    adjoint: Any,
    dt0: ArrayLike | None,
    event: Any | None,
    dense: bool,
    max_steps: int | None,
    throw: bool,
) -> Any:
    resolved_initial = problem.initial_state if initial_state is None else initial_state
    time_dtype = jnp.asarray(jax.tree.leaves(resolved_initial)[0]).real.dtype
    start = precision.coefficient(jnp.asarray(problem.t0, dtype=time_dtype))
    end = precision.coefficient(jnp.asarray(problem.t1, dtype=time_dtype))
    end = eqx.error_if(
        end, ~(end > start), "Diffrax time bounds collapse in the backend clock dtype."
    )
    save_ts = validate_save_times(start, end, save_times)
    resolved_dt0 = (
        None if dt0 is None else precision.coefficient(jnp.asarray(dt0, dtype=time_dtype))
    )
    backend_state = state_adapter.pack_state(resolved_initial, owner="Initial state")
    backend_args = state_adapter.pack_args(problem.args)

    if isinstance(problem, SplitDifferentialProblem):
        lowered = lower_deterministic_problem(problem)
        if lowered.implicit_rhs is None:
            raise RuntimeError("Split lowering must provide implicit_rhs.")
        terms = dfx.MultiTerm(
            dfx.ODETerm(_dfx_vector_field(lowered.explicit_rhs, state_adapter)),
            dfx.ODETerm(_dfx_vector_field(lowered.implicit_rhs, state_adapter)),
        )
        public_vf: Any = lambda t, y, a: (
            problem.explicit_drift(t, y, a) + problem.implicit_drift(t, y, a)
        )
    elif problem.stochastic:
        if realization is None or path_key is None or path_sign is None:
            raise ValueError("Stochastic problems require a WienerRealization.")
        real_dtype = jnp.asarray(resolved_initial).real.dtype
        from ._diffrax_brownian import DiffraxBrownianPath

        brownian = DiffraxBrownianPath(
            realization.brownian_tree(path_key, dtype=real_dtype),
            _dfx_levy_area(dfx, realization.levy_area),
        )
        signed = jnp.asarray(path_sign, dtype=real_dtype)
        terms = dfx.MultiTerm(
            dfx.ODETerm(_dfx_vector_field(problem.drift, state_adapter)),
            dfx.ControlTerm(
                _dfx_combined_diffusion(problem, signed, state_adapter), brownian
            ),
        )
        public_vf = problem.drift
    else:
        lowered = lower_deterministic_problem(problem)
        terms = dfx.ODETerm(_dfx_vector_field(lowered.explicit_rhs, state_adapter))
        public_vf = problem.drift

    backend_event = _bridge_event(
        dfx, event, state_adapter, public_vf, start, backend_state, backend_args
    )
    if state_adapter.active:
        validate_real_backend_tree((terms, backend_state, backend_args))

    single_record = isinstance(adjoint, dfx.BacksolveAdjoint)
    saveat = (
        dfx.SaveAt(ts=save_ts, t1=True, dense=dense)
        if single_record
        else dfx.SaveAt(
            subs={
                "requested": dfx.SubSaveAt(ts=save_ts),
                "terminal": dfx.SubSaveAt(t1=True),
            },
            dense=dense,
        )
    )
    native = dfx.diffeqsolve(
        terms,
        method.solver,
        t0=start,
        t1=end,
        dt0=resolved_dt0,
        y0=backend_state,
        args=backend_args,
        saveat=saveat,
        stepsize_controller=controller,
        adjoint=adjoint,
        event=backend_event,
        max_steps=max_steps,
        throw=bool(throw),
    )
    return _split_backsolve_record(native, save_ts.shape[0]) if single_record else native


def _attach_dfx_iteration(
    solution: DifferentialSolution,
    problem: DifferentialProblem | SplitDifferentialProblem,
    iteration: IterationPlan | None,
    /,
) -> DifferentialSolution:
    if iteration is None:
        return solution
    if not isinstance(iteration, IterationPlan):
        raise TypeError("iteration must be IterationPlan or None.")
    from ._differential_solve import DifferentialIterationMetrics

    capabilities = IterationCapabilities(("terminal", "output"), mapped_records=True)
    scope = bind_iteration_scope(iteration, capabilities, solution.solver_id)
    sample_shape = solution.times.shape[:-1]
    zero_i = jnp.zeros(sample_shape, dtype=jnp.int32)
    zero_f = jnp.zeros(sample_shape, dtype=solution.times.dtype)
    ones_b = jnp.ones(sample_shape, dtype=jnp.bool_)
    zeros_b = jnp.zeros(sample_shape, dtype=jnp.bool_)
    initial = IterationRecord(
        IterationCoordinates(IterationPhase.START, 0, active=ones_b),
        zero_i,
        DifferentialIterationMetrics(
            time=jnp.broadcast_to(
                jnp.asarray(problem.t0, dtype=solution.times.dtype), sample_shape
            ),
            dt=zero_f,
            error_ratio=zero_f,
            accepted=ones_b,
            event_triggered=zeros_b,
            nonlinear_iterations=zero_i,
            linear_iterations=zero_i,
            valid=ones_b,
        ),
    )
    state = initialize_iteration(iteration, initial)
    out_count = solution.times.shape[-1]
    if iteration.granularity == "output" and out_count > 0:

        def update_out(
            idx: int | Array, carry: IterationRuntimeState
        ) -> IterationRuntimeState:
            valid = solution.valid[..., idx]
            rec = IterationRecord(
                IterationCoordinates(
                    IterationPhase.COMMIT,
                    idx + 1,
                    attempt=idx + 1,
                    accepted=idx + 1,
                    active=valid,
                    committed=valid,
                ),
                jnp.where(valid, 0, 1).astype(jnp.int32),
                DifferentialIterationMetrics(
                    time=solution.times[..., idx],
                    dt=zero_f,
                    error_ratio=zero_f,
                    accepted=valid,
                    event_triggered=jnp.broadcast_to(
                        solution.event_terminated, sample_shape
                    ),
                    nonlinear_iterations=zero_i,
                    linear_iterations=zero_i,
                    valid=valid,
                ),
            )
            return update_iteration(iteration, carry, rec, allow_stop=False)

        state = update_out(0, state)
        if out_count > 1:
            state = jax.lax.fori_loop(1, out_count, update_out, state)

    term_ok = solution.backend_successful & solution.terminal_valid
    terminal = IterationRecord(
        IterationCoordinates(
            IterationPhase.TERMINAL,
            out_count,
            attempt=out_count,
            accepted=jnp.sum(solution.valid, axis=-1, dtype=jnp.int32),
            active=solution.terminal_valid,
            committed=term_ok,
            terminal=True,
        ),
        jnp.asarray(solution.backend_result, dtype=jnp.int32),
        DifferentialIterationMetrics(
            time=solution.terminal_time,
            dt=zero_f,
            error_ratio=zero_f,
            accepted=term_ok,
            event_triggered=jnp.broadcast_to(solution.event_terminated, sample_shape),
            nonlinear_iterations=zero_i,
            linear_iterations=zero_i,
            valid=solution.terminal_valid,
        ),
    )
    evidence = finalize_iteration(iteration, scope, capabilities, state, terminal)
    return eqx.tree_at(
        lambda value: value.iteration_evidence,
        solution,
        evidence,
        is_leaf=lambda value: value is None,
    )


def _dfx_equation_form(
    problem: DifferentialProblem | SplitDifferentialProblem, /
) -> TemporalEquationForm:
    if isinstance(problem, SplitDifferentialProblem):
        return "additive-ode"
    return "sde" if problem.stochastic else "explicit-ode"


def _validate_diffrax_precision(
    precision: TemporalPrecisionPolicy, state: Any, /
) -> None:
    """Enforce Diffrax's uniform internal precision and state/time dtype matching."""
    from .._temporal_precision import _effective_dtype, _real_component

    observed = precision.validate_state(state)
    state_real = _real_component(observed)
    if (
        observed != state_real
        and precision.output_dtype is not None
        and _real_component(precision.output_dtype) == precision.output_dtype
    ):
        raise ValueError(
            "Complex Diffrax state requires a complex output dtype; explicit "
            "real/imaginary projection belongs outside the temporal backend."
        )
    coefficient = (
        state_real if precision.coefficient_dtype is None else precision.coefficient_dtype
    )
    if coefficient != state_real:
        raise ValueError(
            "Diffrax requires coefficient precision to match the real component "
            "of state precision because it promotes state against time."
        )
    stage = _effective_dtype(precision.stage_dtype, observed)
    residual = _effective_dtype(precision.residual_dtype, observed)
    accumulation = _effective_dtype(precision.accumulation_dtype, stage)
    decision = (
        _real_component(accumulation)
        if precision.decision_dtype is None
        else precision.decision_dtype
    )
    checkpoint = _effective_dtype(precision.checkpoint_dtype, observed)
    if (
        stage != observed
        or residual != observed
        or accumulation != observed
        or decision != state_real
        or checkpoint != observed
    ):
        raise ValueError(
            "Generic Diffrax solvers do not expose internal stage, residual, "
            "accumulation, decision, or checkpoint placement; only matching "
            "internal precision and an independent output dtype are supported."
        )


def _prepare_dfx_execution(
    dfx: Any,
    problem: DifferentialProblem | SplitDifferentialProblem,
    method: DiffraxMethod,
    *,
    realization: WienerRealization | None,
    stepsize_controller: Any | None,
    adjoint: Any | None,
    dt0: ArrayLike | None,
    event: Any | None,
    rtol: float,
    atol: float,
    dense: bool,
    max_steps: int | None,
    solver_configuration_id: str | None,
    precision: TemporalPrecisionPolicy | None,
    complex_state_policy: ComplexStatePolicy | None,
    state_coordinates: AbstractRealCoordinateMap | None,
) -> tuple[
    TemporalPrecisionPolicy,
    _PreparedStateAdapter,
    Any,
    Any,
    TemporalSolveEvidence,
]:
    if problem.state_geometry is not None and not problem.state_geometry.trivial:
        raise ValueError(
            "DiffraxMethod does not execute intrinsic manifold state_geometry; "
            "use native geometric solvers (GeometricEuler, RKMK, CommutatorFreeSolver, SRKMK)."
        )
    precision_ = TemporalPrecisionPolicy() if precision is None else precision
    if not isinstance(precision_, TemporalPrecisionPolicy):
        raise TypeError("precision must be a TemporalPrecisionPolicy or None.")
    _validate_diffrax_precision(precision_, problem.initial_state)

    eff_policy = (
        method.complex_state_policy
        if complex_state_policy is None
        else complex_state_policy
    )
    state_adapter = prepare_state_adapter(
        problem.initial_state,
        eff_policy,
        state_coordinates,
        problem.state_geometry,
        default_complex_strategy="real_coordinates",
    )
    if realization is not None and isinstance(problem, DifferentialProblem):
        _validate_dfx_stochastic_solver(dfx, problem, method, realization)
    form = _dfx_equation_form(problem)
    if form not in method.capabilities.equation_forms:
        raise ValueError(
            f"{type(method.solver).__name__} does not accept temporal equation form "
            f"{form!r}; supported forms are {method.capabilities.equation_forms}."
        )
    if not (
        isfinite(float(rtol)) and isfinite(float(atol)) and rtol > 0.0 and atol > 0.0
    ):
        raise ValueError("rtol and atol must be finite and positive.")
    controller = _bridge_controller(
        dfx, method, stepsize_controller, rtol=rtol, atol=atol
    )
    if (
        not isinstance(controller, dfx.AbstractAdaptiveStepSizeController)
        and not isinstance(controller, dfx.StepTo)
        and dt0 is None
    ):
        raise ValueError("Fixed-step Diffrax controllers require an explicit dt0.")
    resolved_adjoint = _bridge_adjoint(dfx, method, adjoint)
    adaptive = isinstance(controller, dfx.AbstractAdaptiveStepSizeController)
    diff_evidence = _classify_diffrax_adjoint(
        resolved_adjoint,
        adaptive=adaptive,
        has_event=event is not None,
        stochastic=problem.stochastic,
        maximum_steps=max_steps,
    )
    cfg_id = (
        solver_configuration_id
        if solver_configuration_id is not None
        else configuration_id(
            (
                method.solver_id,
                controller,
                resolved_adjoint,
                event,
                float(rtol),
                float(atol),
                None if dt0 is None else repr(dt0),
                bool(dense),
                max_steps,
                precision_.policy_id,
            ),
            prefix="temporal-configuration",
        )
    )
    evidence = TemporalSolveEvidence(
        method.capabilities,
        diff_evidence,
        equation_form=form,
        backend_id="backend:diffrax",
        configuration_id=cfg_id,
        controller_id=configuration_id(controller, prefix="controller"),
        event_id=None if event is None else configuration_id(event, prefix="event"),
        adaptive=adaptive,
        dense=dense,
        maximum_steps=max_steps,
        precision_evidence=precision_.evidence_for(problem.initial_state, problem.t0),
        state_coordinates=state_adapter.evidence,
    )
    return precision_, state_adapter, controller, resolved_adjoint, evidence


def _assemble_dfx_solution(
    dfx: Any,
    problem: DifferentialProblem | SplitDifferentialProblem,
    method: DiffraxMethod,
    native: Any,
    *,
    sample_shape: tuple[int, ...],
    realization: WienerRealization | None,
    precision: TemporalPrecisionPolicy,
    state_adapter: _PreparedStateAdapter,
    evidence: TemporalSolveEvidence,
    dense: bool,
    iteration: IterationPlan | None,
) -> DifferentialSolution:
    sample_ndim = len(sample_shape)
    native_times = jnp.asarray(native.ts["requested"])
    native_states = precision.output(
        state_adapter.unpack_values(native.ys["requested"], sample_ndim + 1)
    )
    terminal_time = jnp.asarray(native.ts["terminal"])[..., 0]
    terminal_values = precision.output(
        state_adapter.unpack_values(native.ys["terminal"], sample_ndim + 1)
    )
    terminal_state = jax.tree.map(
        lambda leaf: jnp.take(leaf, 0, axis=sample_ndim), terminal_values
    )
    status = _map_diffrax_status(dfx, native.result)
    interpolation = (
        _DiffraxVectorizedDenseInterpolation(
            native.interpolation, sample_shape, precision, state_adapter
        )
        if dense
        else None
    )
    solution = DifferentialSolution(
        times=native_times,
        states=native_states,
        valid=_dfx_valid_mask(native_times, native_states, sample_ndim=sample_ndim),
        terminal_time=terminal_time,
        terminal_state=terminal_state,
        sample_shape=sample_shape,
        interpolation=interpolation,
        backend_result=status,
        stats=native.stats,
        event_mask=native.event_mask,
        realization=realization,
        wiener_term_slices=problem.wiener_term_slices,
        solver_name=type(method.solver).__name__,
        interpretation=problem.interpretation,
        state_geometry_id=problem.state_geometry_id,
        solver_id=method.solver_id,
        resolved_method=type(method.solver).__name__,
        discretization_bundle=problem.discretization_bundle,
        backend_successful=is_temporal_okay(status),
        event_terminated=is_temporal_event(status),
        temporal_evidence=evidence,
        problem_id=problem.problem_id,
    )
    return _attach_dfx_iteration(solution, problem, iteration)


def execute_diffrax_method(
    problem: DifferentialProblem | SplitDifferentialProblem,
    method: DiffraxMethod,
    /,
    *,
    save_times: ArrayLike,
    realization: WienerRealization | None = None,
    stepsize_controller: Any | None = None,
    adjoint: Any | None = None,
    dt0: ArrayLike | None = None,
    event: Any | None = None,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    dense: bool = False,
    max_steps: int | None = 4096,
    throw: bool = False,
    solver_configuration_id: str | None = None,
    precision: TemporalPrecisionPolicy | None = None,
    complex_state_policy: ComplexStatePolicy | None = None,
    state_coordinates: AbstractRealCoordinateMap | None = None,
    iteration: IterationPlan | None = None,
) -> DifferentialSolution:
    """Execute one single-trajectory solve via the optional ``diffrax`` backend."""
    dfx = _require_diffrax()
    bounds = (
        _validate_realization_interval(problem, realization)
        if isinstance(problem, DifferentialProblem) and realization is not None
        else (problem.t0, problem.t1)
    )
    times = validate_save_times(*bounds, save_times)
    precision_, state_adapter, controller, resolved_adjoint, evidence = (
        _prepare_dfx_execution(
            dfx,
            problem,
            method,
            realization=realization,
            stepsize_controller=stepsize_controller,
            adjoint=adjoint,
            dt0=dt0,
            event=event,
            rtol=rtol,
            atol=atol,
            dense=dense,
            max_steps=max_steps,
            solver_configuration_id=solver_configuration_id,
            precision=precision,
            complex_state_policy=complex_state_policy,
            state_coordinates=state_coordinates,
        )
    )
    native = _run_dfx_single(
        dfx,
        problem,
        times,
        initial_state=None,
        realization=realization,
        path_key=None if realization is None else realization.path_keys,
        path_sign=None if realization is None else realization.path_signs,
        method=method,
        precision=precision_,
        state_adapter=state_adapter,
        controller=controller,
        adjoint=resolved_adjoint,
        dt0=dt0,
        event=event,
        dense=dense,
        max_steps=max_steps,
        throw=throw,
    )
    return _assemble_dfx_solution(
        dfx,
        problem,
        method,
        native,
        sample_shape=(),
        realization=realization,
        precision=precision_,
        state_adapter=state_adapter,
        evidence=evidence,
        dense=dense,
        iteration=iteration,
    )


def execute_diffrax_ensemble(
    problem: DifferentialProblem,
    method: DiffraxMethod,
    /,
    *,
    save_times: ArrayLike,
    realization: WienerRealization,
    initial_states: ArrayLike | None = None,
    stepsize_controller: Any | None = None,
    adjoint: Any | None = None,
    dt0: ArrayLike | None = None,
    event: Any | None = None,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    dense: bool = False,
    max_steps: int | None = 4096,
    throw: bool = False,
    solver_configuration_id: str | None = None,
    precision: TemporalPrecisionPolicy | None = None,
    complex_state_policy: ComplexStatePolicy | None = None,
    state_coordinates: AbstractRealCoordinateMap | None = None,
    iteration: IterationPlan | None = None,
) -> DifferentialSolution:
    """Execute a vectorized SDE ensemble via the optional ``diffrax`` backend."""
    dfx = _require_diffrax()
    bounds = _validate_realization_interval(problem, realization)
    times = validate_save_times(*bounds, save_times)
    precision_, state_adapter, controller, resolved_adjoint, evidence = (
        _prepare_dfx_execution(
            dfx,
            problem,
            method,
            realization=realization,
            stepsize_controller=stepsize_controller,
            adjoint=adjoint,
            dt0=dt0,
            event=event,
            rtol=rtol,
            atol=atol,
            dense=dense,
            max_steps=max_steps,
            solver_configuration_id=solver_configuration_id,
            precision=precision,
            complex_state_policy=complex_state_policy,
            state_coordinates=state_coordinates,
        )
    )
    expected_shape = realization.sample_shape + tuple(problem.initial_state.shape)
    ensemble_initials = (
        jnp.broadcast_to(problem.initial_state, expected_shape)
        if initial_states is None
        else jnp.asarray(initial_states)
    )
    count = realization.num_paths
    keys = realization.path_keys.reshape((count,) + tuple(realization.root_key.shape))
    signs = realization.path_signs.reshape((count,))
    initials = ensemble_initials.reshape((count,) + tuple(problem.initial_state.shape))

    def solve_one(key: Array, sign: Array, y0: Array) -> Any:
        return _run_dfx_single(
            dfx,
            problem,
            times,
            initial_state=y0,
            realization=realization,
            path_key=key,
            path_sign=sign,
            method=method,
            precision=precision_,
            state_adapter=state_adapter,
            controller=controller,
            adjoint=resolved_adjoint,
            dt0=dt0,
            event=event,
            dense=dense,
            max_steps=max_steps,
            throw=throw,
        )

    batched = jax.vmap(solve_one)(keys, signs, initials)
    native = jax.tree.map(
        lambda val: (
            val.reshape(realization.sample_shape + val.shape[1:])
            if eqx.is_array(val)
            else val
        ),
        batched,
        is_leaf=eqx.is_array,
    )
    return _assemble_dfx_solution(
        dfx,
        problem,
        method,
        native,
        sample_shape=realization.sample_shape,
        realization=realization,
        precision=precision_,
        state_adapter=state_adapter,
        evidence=evidence,
        dense=dense,
        iteration=iteration,
    )


__all__ = [
    "DiffraxMethod",
    "execute_diffrax_ensemble",
    "execute_diffrax_method",
]
