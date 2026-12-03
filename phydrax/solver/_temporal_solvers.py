#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Native explicit, implicit, IMEX, partitioned, and stochastic temporal solvers."""

from __future__ import annotations

import abc
from collections.abc import Callable, Sequence
from math import prod
from typing import (
    Any,
    assert_never,
    cast,
    ClassVar,
    final,
    Protocol,
    runtime_checkable,
    TYPE_CHECKING,
)

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.typing import PyTree

from .._numerics._online_checkpoint import unvmap_all, unvmap_any
from .._strict import StrictModule
from .._temporal_precision import TemporalPrecisionPolicy
from .._trainable import NonTrainableState
from .._tree_math import (
    tree_add,
    tree_allfinite,
    tree_subtract,
    tree_where,
    tree_zeros_like,
    validate_inexact_tree,
)
from .._validation import positive_finite_float
from ..linalg import ArraySpace
from ..stochastic._brownian_tree import (
    AbstractBrownianIncrement,
    BrownianIncrement,
    LevyAreaKind,
    SpaceTimeLevyArea,
    SpaceTimeTimeLevyArea,
    VirtualBrownianTree,
)
from ._differential import WienerTerm
from ._stage_solver import (
    ImplicitStagePolicy,
    init_stage_cache,
    solve_implicit_stage,
    StageLinearizationCache,
)
from ._temporal_interpolation import (
    _polynomial_rk_terms,
    _PolynomialRKStepData,
    AbstractLocalInterpolation,
    LocalLinearInterpolation,
    PolynomialRKInterpolation,
    ThirdOrderHermiteInterpolation,
)
from ._temporal_method import (
    NoiseRequirement,
    TemporalEquationForm,
    TemporalMethodCapabilities,
    TemporalMethodClass,
)
from ._temporal_status import temporal_status_array, TemporalStatus
from ._temporal_tableau import (
    BOSH3_TABLEAU,
    ButcherTableau,
    DOPRI5_TABLEAU,
    DOPRI8_TABLEAU,
    EULER_TABLEAU,
    EXPLICIT_MIDPOINT_TABLEAU,
    HEUN_TABLEAU,
    IMEXTableau,
    IMPLICIT_EULER_TABLEAU,
    KENCARP3_TABLEAU,
    KENCARP4_TABLEAU,
    KENCARP5_TABLEAU,
    KVAERNO3_TABLEAU,
    KVAERNO4_TABLEAU,
    KVAERNO5_TABLEAU,
    RALSTON_TABLEAU,
    SIL3_TABLEAU,
    TSIT5_TABLEAU,
)
from ._wiener_operator import WienerNoiseLayout


type VectorFieldLike = (
    Callable[[Array, PyTree[Any], Any], PyTree[Any]] | SideAwareVectorField
)
type DiffusionApply = Callable[[Array, PyTree[Any], Any, Array], PyTree[Any]]


@runtime_checkable
class SideAwareVectorField(Protocol):
    """Protocol for vector fields with exact one-sided limits at discontinuities."""

    def evaluate_sided(
        self,
        t: Array,
        y: PyTree[Array],
        args: Any,
        /,
        *,
        right: Array,
    ) -> PyTree[Array]:
        """Evaluate the right (``right=True``) or left (``right=False``) limit at ``t``."""
        ...


@runtime_checkable
class SeparableHamiltonianProtocol(Protocol):
    """Structural contract for separable canonical Hamiltonians ``H(q, p) = V(q) + T(p)``."""

    potential_gradient: Callable[[Array, Array, Any], Array]
    kinetic_gradient: Callable[[Array, Array, Any], Array]

    def split(self, state: Array, /) -> tuple[Array, Array]:
        """Split a canonical phase vector into ``(position, momentum)``."""
        ...


def evaluate_vector_field(
    vf: VectorFieldLike,
    t: Array,
    y: PyTree[Array],
    args: Any,
    *,
    right: ArrayLike = True,
) -> PyTree[Array]:
    """Evaluate a vector field, honoring ``SideAwareVectorField.evaluate_sided`` when present."""
    right_flag = jnp.asarray(right, dtype=jnp.bool_)
    if isinstance(vf, SideAwareVectorField):
        return vf.evaluate_sided(t, y, args, right=right_flag)
    return vf(t, y, args)


def _validate_vector_field_or_none(
    value: VectorFieldLike | None, name: str, /
) -> VectorFieldLike | None:
    if value is None:
        return None
    if isinstance(value, SideAwareVectorField) or callable(value):
        return value
    raise TypeError(f"{name} must be callable, a SideAwareVectorField, or None.")


def _validate_path_sign(value: ArrayLike | None, /) -> Array | None:
    if value is None:
        return None
    arr = jnp.asarray(value)
    if jnp.iscomplexobj(arr) or arr.dtype == jnp.bool_:
        raise TypeError("path_sign must be a real scalar or None.")
    if arr.ndim != 0:
        raise ValueError("path_sign must be a scalar.")
    if not jnp.issubdtype(arr.dtype, jnp.floating):
        arr = arr.astype(jnp.float64)
    return arr


def _validate_optional_bool_scalar(value: ArrayLike | None, name: str, /) -> Array | None:
    if value is None:
        return None
    arr = jnp.asarray(value)
    if arr.dtype != jnp.dtype(jnp.bool_):
        raise TypeError(f"{name} must be a boolean scalar or None.")
    if arr.ndim != 0:
        raise ValueError(f"{name} must be a scalar.")
    return arr


@final
class TemporalStepContext(StrictModule):
    """Unified deterministic, split, stochastic, and geometric step evaluation context."""

    drift: VectorFieldLike | None
    implicit_rhs: VectorFieldLike | None
    diffusion_apply: DiffusionApply | None
    brownian: VirtualBrownianTree | None
    path_sign: Array | None
    hamiltonian: Any | None
    precision: TemporalPrecisionPolicy
    default_rtol: float | None = eqx.field(static=True)
    default_atol: float | None = eqx.field(static=True)
    compute_extra_dense_stages: Array | None

    def __init__(
        self,
        *,
        drift: VectorFieldLike | None = None,
        implicit_rhs: VectorFieldLike | None = None,
        diffusion_apply: DiffusionApply | None = None,
        brownian: VirtualBrownianTree | None = None,
        path_sign: ArrayLike | None = None,
        hamiltonian: Any | None = None,
        precision: TemporalPrecisionPolicy | None = None,
        default_rtol: float | None = None,
        default_atol: float | None = None,
        compute_extra_dense_stages: ArrayLike | None = None,
    ) -> None:
        drift_val = _validate_vector_field_or_none(drift, "drift")
        implicit_val = _validate_vector_field_or_none(implicit_rhs, "implicit_rhs")
        if diffusion_apply is not None and not callable(diffusion_apply):
            raise TypeError("diffusion_apply must be callable or None.")
        if brownian is not None and not isinstance(brownian, VirtualBrownianTree):
            raise TypeError("brownian must be a VirtualBrownianTree or None.")
        sign_val = _validate_path_sign(path_sign)
        prec_val = TemporalPrecisionPolicy() if precision is None else precision
        if not isinstance(prec_val, TemporalPrecisionPolicy):
            raise TypeError("precision must be a TemporalPrecisionPolicy or None.")
        rtol_val = (
            None
            if default_rtol is None
            else positive_finite_float(default_rtol, "default_rtol")
        )
        atol_val = (
            None
            if default_atol is None
            else positive_finite_float(default_atol, "default_atol")
        )
        extra_dense_val = _validate_optional_bool_scalar(
            compute_extra_dense_stages, "compute_extra_dense_stages"
        )
        self.drift = drift_val
        self.implicit_rhs = implicit_val
        self.diffusion_apply = diffusion_apply
        self.brownian = brownian
        self.path_sign = sign_val
        self.hamiltonian = hamiltonian
        self.precision = prec_val
        self.default_rtol = rtol_val
        self.default_atol = atol_val
        self.compute_extra_dense_stages = extra_dense_val


@final
class SolverStepOutcome(StrictModule):
    """Result and solver telemetry emitted by one native temporal solver step."""

    y1: PyTree[Array]
    y_error: PyTree[Array] | None
    dense_info: Any
    solver_state: Any
    status: Array
    nonlinear_iterations: Array
    linear_iterations: Array


def _real_dtype(dtype: Any, /) -> np.dtype[Any]:
    return np.empty((), dtype=jnp.dtype(dtype)).real.dtype


def _apply_wiener_term(
    term: WienerTerm,
    t: Array,
    state: Array,
    args: Any,
    dw_real: Array,
    output_shape: tuple[int, ...],
    /,
) -> Array:
    representation = term.representation
    match representation:
        case "dense" | "diagonal":
            coeff = term.coefficient_array(t, state, args, output_shape=output_shape)
            if not jnp.issubdtype(coeff.dtype, jnp.inexact):
                coeff = coeff.astype(dw_real.dtype)
            if representation == "dense":
                mat = coeff.reshape(output_shape + (term.noise_size,))
                return mat @ dw_real.reshape((term.noise_size,)).astype(coeff.dtype)
            return coeff * dw_real.astype(coeff.dtype)
        case "operator":
            op = term.coefficient_operator(t, state, args, output_shape=output_shape)
            source = cast(ArraySpace, op.source)  # Validated by coefficient_operator.
            return jnp.asarray(op.mv(dw_real.astype(source.dtype)))
        case _:
            assert_never(representation)


def build_wiener_diffusion_apply(
    wiener_terms: Sequence[WienerTerm],
    noise_layout: WienerNoiseLayout | None = None,
    /,
) -> DiffusionApply:
    """Build a native ``diffusion_apply(t, y, args, dW)`` for combined ``WienerTerm``s.

    Applies dense, diagonal, and ``AbstractLinearOperator`` terms directly via ``@``,
    elementwise multiplication, and ``AbstractLinearOperator.mv``.
    """
    terms = tuple(wiener_terms)
    if not terms or any(not isinstance(term, WienerTerm) for term in terms):
        raise ValueError("wiener_terms must be a non-empty sequence of WienerTerm.")
    layout = (
        WienerNoiseLayout(
            tuple((term.name, term.noise_shape, term.basis_id) for term in terms)
        )
        if noise_layout is None
        else noise_layout
    )
    if not isinstance(layout, WienerNoiseLayout):
        raise TypeError("noise_layout must be a WienerNoiseLayout or None.")
    blocks = tuple(layout.block(term.name) for term in terms)
    total_size = layout.total_size

    def apply_diffusion(t: Array, y: PyTree[Any], args: Any, dW: Array) -> Array:
        state = jnp.asarray(y)
        dw_flat = jnp.asarray(dW).reshape((total_size,))
        real_dtype = _real_dtype(state.dtype)
        acc = jnp.zeros_like(state)
        for term, block in zip(terms, blocks, strict=True):
            dw_block = dw_flat[block.start : block.stop].reshape(block.shape)
            dw_real = dw_block.astype(real_dtype)
            contrib = _apply_wiener_term(term, t, state, args, dw_real, state.shape)
            if not jnp.iscomplexobj(state) and jnp.iscomplexobj(contrib):
                raise TypeError(
                    "Complex Wiener diffusion requires a complex-valued state."
                )
            acc = acc + contrib.astype(state.dtype)
        return acc

    return apply_diffusion


def _scalar_for_leaf(scalar: Array, leaf: Array, /) -> Array:
    """Cast a real clock/coefficient scalar to match a leaf without upcasting it."""
    real_dtype = _real_dtype(leaf.dtype)
    return scalar.astype(real_dtype).astype(leaf.dtype)


def _apply_precision(
    cast_fn: Callable[[ArrayLike], Array], tree: PyTree[Any], /
) -> PyTree[Array]:
    return jax.tree.map(cast_fn, tree)


def _cast_like_template(tree: PyTree[Array], template: PyTree[Array], /) -> PyTree[Array]:
    return jax.tree.map(
        lambda val, ref: jnp.asarray(val, dtype=ref.dtype), tree, template
    )


def _stage_cast(
    tree: PyTree[Array],
    template: PyTree[Array],
    precision: TemporalPrecisionPolicy,
    /,
) -> PyTree[Array]:
    if precision.stage_dtype is None:
        return _cast_like_template(tree, template)
    return _apply_precision(precision.stage, tree)


def _residual_cast(
    tree: PyTree[Array],
    template: PyTree[Array],
    precision: TemporalPrecisionPolicy,
    /,
) -> PyTree[Array]:
    if precision.residual_dtype is not None:
        return _apply_precision(precision.residual, tree)
    if precision.stage_dtype is not None:
        return _apply_precision(precision.stage, tree)
    return _cast_like_template(tree, template)


def _tree_lincomb_stages(weights: Array, stages: PyTree[Array], /) -> PyTree[Array]:
    """Contract ``weights`` of shape ``(s,)`` against stage leaves ``(s, *shape)``."""
    num_stages = weights.shape[0]

    def contract_leaf(stage_leaf: Array) -> Array:
        w_leaf = _scalar_for_leaf(weights, stage_leaf)
        flat = stage_leaf.reshape((num_stages, -1))
        return (w_leaf @ flat).reshape(stage_leaf.shape[1:])

    return jax.tree.map(contract_leaf, stages)


def _tree_add_scaled_scalar(
    base: PyTree[Array], delta: PyTree[Array], scale: Array, /
) -> PyTree[Array]:
    return jax.tree.map(lambda b, d: b + _scalar_for_leaf(scale, b) * d, base, delta)


def _tree_scale_scalar(tree: PyTree[Array], scale: Array, /) -> PyTree[Array]:
    return jax.tree.map(lambda leaf: _scalar_for_leaf(scale, leaf) * leaf, tree)


def _resolve_step_clock(
    t0: ArrayLike,
    t1: ArrayLike,
    precision: TemporalPrecisionPolicy,
    /,
) -> tuple[Array, Array, Array]:
    t0_arr = precision.coefficient(jnp.asarray(t0))
    if not jnp.issubdtype(t0_arr.dtype, jnp.floating):
        t0_arr = t0_arr.astype(jnp.float64)
    t1_arr = precision.coefficient(jnp.asarray(t1, dtype=t0_arr.dtype))
    return t0_arr, t1_arr, t1_arr - t0_arr


def _resolve_sides(
    right_at_start: Array | None, right_at_end: Array | None, /
) -> tuple[Array, Array]:
    r_start = (
        jnp.asarray(True, dtype=jnp.bool_)
        if right_at_start is None
        else jnp.asarray(right_at_start, dtype=jnp.bool_)
    )
    r_end = (
        jnp.asarray(True, dtype=jnp.bool_)
        if right_at_end is None
        else jnp.asarray(right_at_end, dtype=jnp.bool_)
    )
    return r_start, r_end


def _stage_time(c_val: Array, t0: Array, t1: Array, dt: Array, /) -> Array:
    # Reconstructing t1 as t0 + (t1 - t0) can miss a clipped breakpoint.
    return jnp.where(c_val == jnp.ones_like(c_val), t1, t0 + c_val * dt)


def _stage_side(c_val: Array, right_start: Array, right_end: Array, /) -> Array:
    zero = jnp.asarray(0.0, dtype=c_val.dtype)
    one = jnp.asarray(1.0, dtype=c_val.dtype)
    interior = jnp.asarray(True, dtype=jnp.bool_)
    return jnp.where(
        c_val == one, right_end, jnp.where(c_val == zero, right_start, interior)
    )


def _sample_brownian(
    ctx: TemporalStepContext,
    t0: Array,
    t1: Array,
    /,
    *,
    require_levy: LevyAreaKind = "brownian",
) -> AbstractBrownianIncrement:
    if ctx.brownian is None:
        raise ValueError("Stochastic solver step requires ctx.brownian.")
    inc = ctx.brownian._evaluate_unchecked(t0, t1)
    if require_levy == "space_time" and not isinstance(
        inc, (SpaceTimeLevyArea, SpaceTimeTimeLevyArea)
    ):
        raise ValueError(
            "Solver requires a VirtualBrownianTree with levy_area='space_time' or 'space_time_time'."
        )
    if ctx.path_sign is None:
        return inc
    sign = ctx.path_sign.astype(inc.W.dtype)
    if isinstance(inc, SpaceTimeTimeLevyArea):
        return SpaceTimeTimeLevyArea(
            dt=inc.dt, W=sign * inc.W, H=sign * inc.H, K=sign * inc.K
        )
    if isinstance(inc, SpaceTimeLevyArea):
        return SpaceTimeLevyArea(dt=inc.dt, W=sign * inc.W, H=sign * inc.H)
    return BrownianIncrement(dt=inc.dt, W=sign * inc.W)


def _eval_drift_res(
    drift: VectorFieldLike,
    t: Array,
    y: PyTree[Array],
    args: Any,
    precision: TemporalPrecisionPolicy,
    right: Array,
    /,
) -> PyTree[Array]:
    raw = evaluate_vector_field(drift, t, y, args, right=right)
    return _residual_cast(raw, y, precision)


def _eval_combined_increment(
    ctx: TemporalStepContext,
    t: Array,
    y: PyTree[Array],
    args: Any,
    dt: Array,
    dW: Array | None,
    right: Array,
    /,
) -> PyTree[Array]:
    """Compute ``dt * f(t, y, args) + g(t, y, args, dW)`` in accumulation precision."""
    prec = ctx.precision
    y_acc = _apply_precision(prec.accumulation, y)
    inc = tree_zeros_like(y_acc)
    if ctx.drift is not None:
        f_val = _eval_drift_res(ctx.drift, t, y, args, prec, right)
        f_acc = _apply_precision(prec.accumulation, f_val)
        inc = tree_add(inc, _tree_scale_scalar(f_acc, dt))
    if dW is not None and ctx.diffusion_apply is not None:
        g_val = _apply_precision(prec.residual, ctx.diffusion_apply(t, y, args, dW))
        g_acc = _apply_precision(prec.accumulation, g_val)
        inc = tree_add(inc, g_acc)
    return inc


def _check_finite_status(y1: PyTree[Array], y_error: PyTree[Array] | None, /) -> Array:
    ok = tree_allfinite(y1)
    if y_error is not None:
        ok = ok & tree_allfinite(y_error)
    return jnp.where(
        ok,
        temporal_status_array(TemporalStatus.SUCCESS),
        temporal_status_array(TemporalStatus.NONFINITE_STATE),
    )


def _zero_stage_buffer(template: PyTree[Array], num_stages: int, /) -> PyTree[Array]:
    return jax.tree.map(
        lambda leaf: jnp.zeros((num_stages,) + leaf.shape, dtype=leaf.dtype),
        template,
    )


def _set_stage_slot(
    buf: PyTree[Array], idx: Array, value: PyTree[Array], /
) -> PyTree[Array]:
    return jax.tree.map(lambda b, v: b.at[idx].set(v), buf, value)


def _slice_stage_slot(buf: PyTree[Array], idx: int, /) -> PyTree[Array]:
    return jax.tree.map(lambda b: b[idx], buf)


def _dopri8_combined_error(e5: PyTree[Array], e3: PyTree[Array], /) -> PyTree[Array]:
    """Hairer DOP853 combined 8th-order local error estimator, U(1)-invariant for complex."""

    def combine_leaf(err5: Array, err3: Array) -> Array:
        mag5 = jnp.abs(err5)
        mag3 = jnp.abs(err3)
        tenth = jnp.asarray(0.1, dtype=mag5.dtype)
        denom = jnp.hypot(mag5, tenth * mag3)
        zero = denom == jnp.asarray(0.0, dtype=denom.dtype)
        safe = jnp.where(zero, jnp.ones_like(denom), denom)
        ratio = jnp.where(zero, jnp.zeros_like(denom), mag5 / safe)
        return err5 * ratio.astype(err5.dtype)

    return jax.tree.map(combine_leaf, e5, e3)


def _resolve_stage_policy(
    stage_policy: ImplicitStagePolicy | None,
    rtol: float | None,
    atol: float | None,
    /,
) -> tuple[ImplicitStagePolicy, bool]:
    if stage_policy is not None:
        if not isinstance(stage_policy, ImplicitStagePolicy):
            raise TypeError("stage_policy must be an ImplicitStagePolicy or None.")
        if rtol is not None or atol is not None:
            raise ValueError(
                "Pass either stage_policy or convenience rtol/atol, not both."
            )
        return stage_policy, True
    custom = (rtol is not None) or (atol is not None)
    return (
        ImplicitStagePolicy(
            rtol=1e-6 if rtol is None else rtol,
            atol=1e-8 if atol is None else atol,
        ),
        custom,
    )


def _effective_stage_policy(
    stage_policy: ImplicitStagePolicy,
    custom: bool,
    ctx: TemporalStepContext,
    /,
) -> ImplicitStagePolicy:
    if custom or (ctx.default_rtol is None and ctx.default_atol is None):
        return stage_policy
    rtol = stage_policy.rtol if ctx.default_rtol is None else ctx.default_rtol
    atol = stage_policy.atol if ctx.default_atol is None else ctx.default_atol
    if rtol == stage_policy.rtol and atol == stage_policy.atol:
        return stage_policy
    return ImplicitStagePolicy(
        linear_policy=stage_policy.linear_policy,
        dense_threshold=stage_policy.dense_threshold,
        reuse_policy=stage_policy.reuse_policy,
        complex_jacobian=stage_policy.complex_jacobian,
        differentiation_mode=stage_policy.differentiation_mode,
        derivative_route=stage_policy.derivative_route,
        max_newton_steps=stage_policy.max_newton_steps,
        kappa=stage_policy.kappa,
        divergence_rate=stage_policy.divergence_rate,
        rtol=rtol,
        atol=atol,
    )


def _native_capabilities(
    name: str,
    method_class: TemporalMethodClass,
    equation_forms: tuple[TemporalEquationForm, ...],
    order: int,
    *,
    embedded_order: int | None = None,
    dense_order: int,
    adaptive: bool,
    history_depth: int = 1,
    stage_abscissae: tuple[float, ...] = (),
    causal_stage_extent: float = 1.0,
    a_stable: bool = False,
    l_stable: bool = False,
    stiffly_accurate: bool = False,
    symplectic: bool = False,
    reversible: bool = False,
    noise_requirement: NoiseRequirement = "none",
    strong_orders: tuple[tuple[NoiseRequirement, float], ...] = (),
    levy_area: str | None = None,
) -> TemporalMethodCapabilities:
    return TemporalMethodCapabilities(
        equation_forms=equation_forms,
        method_class=method_class,
        order=order,
        embedded_order=embedded_order,
        dense_order=dense_order,
        strong_orders=strong_orders,
        adaptive=adaptive,
        history_depth=history_depth,
        stage_abscissae=stage_abscissae,
        causal_stage_extent=causal_stage_extent,
        a_stable=a_stable,
        l_stable=l_stable,
        stiffly_accurate=stiffly_accurate,
        symplectic=symplectic,
        reversible=reversible,
        noise_requirement=noise_requirement,
        levy_area=levy_area,
        verified=True,
        method_id=f"temporal:native:{name}",
    )


def _tableau_extent(c_values: np.ndarray, /) -> float:
    return max(1.0, float(np.max(c_values)))


def _linear_dense_spec(y0: PyTree[Any], /) -> tuple[PyTree[Any], PyTree[Any]]:
    spec = jax.tree.map(
        lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype),
        validate_inexact_tree(y0, name="y0"),
    )
    return (spec, spec)


def _hermite_dense_spec(
    y0: PyTree[Any], /
) -> tuple[PyTree[Any], PyTree[Any], PyTree[Any], PyTree[Any]]:
    spec = jax.tree.map(
        lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype),
        validate_inexact_tree(y0, name="y0"),
    )
    return (spec, spec, spec, spec)


def _polynomial_dense_spec(
    y0: PyTree[Any], degree: int, precision: TemporalPrecisionPolicy, /
) -> _PolynomialRKStepData:
    y0_tree = validate_inexact_tree(y0, name="y0")
    state_spec = jax.tree.map(
        lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), y0_tree
    )
    cast_acc = (
        precision.stage
        if precision.accumulation_dtype is None
        else precision.accumulation
    )
    accum_spec = jax.eval_shape(lambda tree: _apply_precision(cast_acc, tree), y0_tree)
    terms_spec = jax.tree.map(
        lambda leaf: jax.ShapeDtypeStruct((degree,) + leaf.shape, leaf.dtype), accum_spec
    )
    return _PolynomialRKStepData(y0=state_spec, y1=state_spec, terms=terms_spec)


# ---------------------------------------------------------------------------
# Abstract Base Hierarchy
# ---------------------------------------------------------------------------


class AbstractTemporalSolver(StrictModule, NonTrainableState):
    """Base contract for every native Phydrax temporal solver."""

    capabilities: eqx.AbstractVar[TemporalMethodCapabilities]
    solver_id: eqx.AbstractVar[str]
    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]]

    @abc.abstractmethod
    def init(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        /,
    ) -> Any:
        """Initialize solver-carried state prior to stepping on ``[t0, t1]``."""
        raise NotImplementedError

    @abc.abstractmethod
    def step(
        self,
        ctx: TemporalStepContext,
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
    ) -> SolverStepOutcome:
        """Advance one temporal step from ``t0`` to ``t1``."""
        raise NotImplementedError

    @abc.abstractmethod
    def dense_info_spec(self, y0: PyTree[Any], /) -> Any:
        """Statically declare the default ``ShapeDtypeStruct`` layout of ``dense_info``."""
        raise NotImplementedError

    def _dense_info_spec(
        self, y0: PyTree[Any], precision: TemporalPrecisionPolicy, /
    ) -> Any:
        del precision
        return self.dense_info_spec(y0)


class AbstractAdaptiveTemporalSolver(AbstractTemporalSolver):
    """Base class for native temporal solvers supplying embedded error estimates."""


class AbstractRungeKuttaSolver(AbstractAdaptiveTemporalSolver):
    """Base class for native adaptive explicit, implicit, and IMEX RK solvers."""


class AbstractImplicitTemporalSolver(AbstractRungeKuttaSolver):
    """Base class for native implicit SDIRK, ESDIRK, and IMEX ARK solvers."""

    stage_policy: eqx.AbstractVar[ImplicitStagePolicy]


class AbstractStochasticTemporalSolver(AbstractTemporalSolver):
    """Base class for native stochastic ODE/SDE temporal solvers."""

    ito: ClassVar[bool]
    stratonovich: ClassVar[bool]
    minimal_levy_area: ClassVar[LevyAreaKind]


class AbstractPartitionedTemporalSolver(AbstractTemporalSolver):
    """Base class for native partitioned, symplectic, and reversible multistep solvers."""


# ---------------------------------------------------------------------------
# Single-Traced Explicit RK Engine
# ---------------------------------------------------------------------------


@final
class _ExplicitFSALState(StrictModule):
    fsal_f: PyTree[Array]
    fsal_valid: Array


def _explicit_rk_stage0(
    tableau: ButcherTableau,
    ctx: TemporalStepContext,
    t0: Array,
    y0: PyTree[Array],
    y0_acc: PyTree[Array],
    args: Any,
    dt: Array,
    dW: Array | None,
    solver_state: Any,
    made_jump: Array,
    right_start: Array,
    /,
) -> tuple[PyTree[Array], PyTree[Array]]:
    """Compute stage-0 increment ``k0`` and raw ``f0``, reusing FSAL when valid."""
    prec = ctx.precision
    y0_stage = _stage_cast(y0, y0, prec)
    if dW is not None and ctx.diffusion_apply is not None:
        k0 = _eval_combined_increment(ctx, t0, y0_stage, args, dt, dW, right_start)
        return k0, tree_zeros_like(y0)
    if ctx.drift is None:
        raise ValueError("Explicit RK ODE step requires ctx.drift.")
    drift = ctx.drift

    def eval_f0(_: None) -> PyTree[Array]:
        return _eval_drift_res(drift, t0, y0_stage, args, prec, right_start)

    if tableau.fsal and isinstance(solver_state, _ExplicitFSALState):
        reuse = solver_state.fsal_valid & (~jnp.asarray(made_jump, dtype=jnp.bool_))
        cached_f = solver_state.fsal_f
        f0 = jax.lax.cond(
            unvmap_all(reuse),
            lambda _: cached_f,
            lambda _: tree_where(
                reuse, cached_f, _cast_like_template(eval_f0(None), cached_f)
            ),
            None,
        )
    else:
        f0 = eval_f0(None)
    k0 = _tree_scale_scalar(_cast_like_template(f0, y0_acc), dt)
    return k0, f0


def _explicit_rk_dense_info(
    tableau: ButcherTableau,
    interp_cls: type[AbstractLocalInterpolation],
    y0: PyTree[Array],
    y1: PyTree[Array],
    stages: PyTree[Array],
    t_dtype: jnp.dtype,
    /,
) -> Any:
    if interp_cls is LocalLinearInterpolation:
        return (y0, y1)
    if interp_cls is ThirdOrderHermiteInterpolation:
        stages_state = _cast_like_template(stages, y0)
        end_idx = (
            tableau.fsal_stage
            if tableau.fsal_stage is not None
            else tableau.step_stages - 1
        )
        return (
            y0,
            y1,
            _slice_stage_slot(stages_state, 0),
            _slice_stage_slot(stages_state, end_idx),
        )
    if interp_cls is PolynomialRKInterpolation:
        b_dense = tableau.b_dense
        if b_dense is None:
            raise RuntimeError(
                f"Tableau {tableau.tableau_id} lacks b_dense for PolynomialRKInterpolation."
            )
        terms = _polynomial_rk_terms(stages, jnp.asarray(b_dense, dtype=t_dtype))
        return _PolynomialRKStepData(y0=y0, y1=y1, terms=terms)
    raise TypeError(f"Unsupported local interpolation class {interp_cls!r}.")


def _run_explicit_rk_stages(
    tableau: ButcherTableau,
    ctx: TemporalStepContext,
    t0_c: Array,
    t1_c: Array,
    dt_c: Array,
    y0_tree: PyTree[Array],
    y0_acc: PyTree[Array],
    args: Any,
    dW: Array | None,
    r_start: Array,
    r_end: Array,
    start_stage: int,
    end_stage: int,
    stages_init: PyTree[Array],
    f0_val: PyTree[Array],
    stochastic: bool,
    /,
) -> tuple[PyTree[Array], PyTree[Array]]:
    if end_stage <= start_stage:
        return stages_init, f0_val
    prec = ctx.precision
    a_lower = jnp.asarray(tableau.a_lower, dtype=t0_c.dtype)
    c_vec = jnp.asarray(tableau.c, dtype=t0_c.dtype)
    fsal_target = (
        jnp.int32(tableau.fsal_stage) if tableau.fsal_stage is not None else jnp.int32(-1)
    )
    type _Carry = tuple[PyTree[Array], PyTree[Array]]

    def scan_body(carry: _Carry, idx: Array) -> tuple[_Carry, None]:
        stages_buf, f_fsal = carry
        delta_acc = _tree_lincomb_stages(a_lower[idx], stages_buf)
        y_stage = _stage_cast(tree_add(y0_acc, delta_acc), y0_tree, prec)
        t_stage = _stage_time(c_vec[idx], t0_c, t1_c, dt_c)
        side = _stage_side(c_vec[idx], r_start, r_end)
        if stochastic:
            k_i = _eval_combined_increment(ctx, t_stage, y_stage, args, dt_c, dW, side)
            f_i = f_fsal
        else:
            if ctx.drift is None:
                raise ValueError("Explicit RK ODE step requires ctx.drift.")
            f_i = _cast_like_template(
                _eval_drift_res(ctx.drift, t_stage, y_stage, args, prec, side), f_fsal
            )
            k_i = _tree_scale_scalar(_cast_like_template(f_i, y0_acc), dt_c)
        next_stages = _set_stage_slot(stages_buf, idx, k_i)
        next_fsal = (
            tree_where(idx == fsal_target, f_i, f_fsal) if tableau.fsal else f_fsal
        )
        return (next_stages, next_fsal), None

    (stages_final, f_fsal_out), _ = jax.lax.scan(
        scan_body,
        (stages_init, f0_val),
        jnp.arange(start_stage, end_stage, dtype=jnp.int32),
    )
    return stages_final, f_fsal_out


def _explicit_rk_error(
    tableau: ButcherTableau,
    stages_final: PyTree[Array],
    y0_tree: PyTree[Array],
    t_dtype: jnp.dtype,
    /,
) -> PyTree[Array] | None:
    if tableau.b_error is None:
        return None
    b_err = jnp.asarray(tableau.b_error, dtype=t_dtype)
    err_primary = _tree_lincomb_stages(b_err, stages_final)
    if tableau.b_error_secondary is not None:
        b_err2 = jnp.asarray(tableau.b_error_secondary, dtype=t_dtype)
        err_secondary = _tree_lincomb_stages(b_err2, stages_final)
        err_acc = _dopri8_combined_error(err_primary, err_secondary)
    else:
        err_acc = err_primary
    return _cast_like_template(err_acc, y0_tree)


def _run_explicit_rk_step(
    tableau: ButcherTableau,
    interp_cls: type[AbstractLocalInterpolation],
    ctx: TemporalStepContext,
    t0: Array,
    t1: Array,
    y0: PyTree[Any],
    args: Any,
    solver_state: Any,
    made_jump: Array,
    *,
    right_at_start: Array | None,
    right_at_end: Array | None,
    dense: bool,
    allow_stochastic: bool,
) -> SolverStepOutcome:
    """Single-traced explicit RK engine supporting ODEs, SDEs, FSAL, and 8-placement precision."""
    y0_tree = validate_inexact_tree(y0, name="y0")
    prec = ctx.precision
    t0_c, t1_c, dt_c = _resolve_step_clock(t0, t1, prec)
    r_start, r_end = _resolve_sides(right_at_start, right_at_end)

    stochastic = allow_stochastic and (
        ctx.brownian is not None and ctx.diffusion_apply is not None
    )
    dW = _sample_brownian(ctx, t0_c, t1_c).W if stochastic else None

    num_stages = tableau.num_stages
    step_stages = tableau.step_stages
    cast_acc = prec.stage if prec.accumulation_dtype is None else prec.accumulation
    y0_acc = _apply_precision(cast_acc, y0_tree)
    k0_acc, f0_val = _explicit_rk_stage0(
        tableau,
        ctx,
        t0_c,
        y0_tree,
        y0_acc,
        args,
        dt_c,
        dW,
        solver_state,
        made_jump,
        r_start,
    )
    stages_init = _set_stage_slot(
        _zero_stage_buffer(y0_acc, num_stages), jnp.int32(0), k0_acc
    )
    dynamic_extra = (
        dense
        and (num_stages > step_stages)
        and (ctx.compute_extra_dense_stages is not None)
    )
    first_end = step_stages if (not dense or dynamic_extra) else num_stages
    stages_final, f_fsal_out = _run_explicit_rk_stages(
        tableau,
        ctx,
        t0_c,
        t1_c,
        dt_c,
        y0_tree,
        y0_acc,
        args,
        dW,
        r_start,
        r_end,
        1,
        first_end,
        stages_init,
        f0_val,
        stochastic,
    )
    if dynamic_extra and ctx.compute_extra_dense_stages is not None:
        stages_final = jax.lax.cond(
            unvmap_any(ctx.compute_extra_dense_stages),
            lambda buf: _run_explicit_rk_stages(
                tableau,
                ctx,
                t0_c,
                t1_c,
                dt_c,
                y0_tree,
                y0_acc,
                args,
                dW,
                r_start,
                r_end,
                step_stages,
                num_stages,
                buf,
                f_fsal_out,
                stochastic,
            )[0],
            lambda buf: buf,
            stages_final,
        )

    b_sol = jnp.asarray(tableau.b_sol, dtype=t0_c.dtype)
    y1_acc = tree_add(y0_acc, _tree_lincomb_stages(b_sol, stages_final))
    y1 = _cast_like_template(y1_acc, y0_tree)
    y_error = _explicit_rk_error(tableau, stages_final, y0_tree, t0_c.dtype)

    dense_info = _explicit_rk_dense_info(
        tableau, interp_cls, y0_tree, y1, stages_final, t0_c.dtype
    )
    next_state: Any = (
        _ExplicitFSALState(
            fsal_f=f_fsal_out, fsal_valid=jnp.asarray(not stochastic, dtype=jnp.bool_)
        )
        if tableau.fsal
        else None
    )
    status = _check_finite_status(y1, y_error)
    zero_i32 = jnp.int32(0)
    return SolverStepOutcome(
        y1=y1,
        y_error=y_error,
        dense_info=dense_info,
        solver_state=next_state,
        status=status,
        nonlinear_iterations=zero_i32,
        linear_iterations=zero_i32,
    )


# ---------------------------------------------------------------------------
# Single-Traced Implicit (E)SDIRK & IMEX ARK Engine
# ---------------------------------------------------------------------------


@final
class _ImplicitRKState(StrictModule):
    cache: StageLinearizationCache
    fsal_f_imp: PyTree[Array]
    fsal_f_exp: PyTree[Array] | None
    fsal_valid: Array


def _implicit_stage0(
    explicit_first: bool,
    fsal: bool,
    f_imp_raw: VectorFieldLike,
    f_exp_raw: VectorFieldLike | None,
    t0: Array,
    y0: PyTree[Array],
    args: Any,
    dt: Array,
    precision: TemporalPrecisionPolicy,
    solver_state: _ImplicitRKState,
    made_jump: Array,
    right_start: Array,
    /,
) -> tuple[PyTree[Array], PyTree[Array], PyTree[Array] | None, PyTree[Array] | None]:
    """Compute hoisted explicit stage 0 ``(f_imp_0, k_imp_0, f_exp_0, k_exp_0)``."""
    if not explicit_first:
        z_imp = tree_zeros_like(y0)
        z_exp = None if f_exp_raw is None else tree_zeros_like(y0)
        return z_imp, z_imp, z_exp, z_exp

    reuse = (
        solver_state.fsal_valid & (~jnp.asarray(made_jump, dtype=jnp.bool_))
        if fsal
        else jnp.asarray(False, dtype=jnp.bool_)
    )

    def eval_imp0(_: None) -> PyTree[Array]:
        return _cast_like_template(
            _eval_drift_res(f_imp_raw, t0, y0, args, precision, right_start),
            solver_state.fsal_f_imp,
        )

    f_imp_0 = (
        jax.lax.cond(
            unvmap_all(reuse),
            lambda _: solver_state.fsal_f_imp,
            lambda _: tree_where(reuse, solver_state.fsal_f_imp, eval_imp0(None)),
            None,
        )
        if fsal
        else eval_imp0(None)
    )
    k_imp_0 = _tree_scale_scalar(_apply_precision(precision.accumulation, f_imp_0), dt)

    if f_exp_raw is None:
        return f_imp_0, k_imp_0, None, None

    def eval_exp0(_: None) -> PyTree[Array]:
        return _cast_like_template(
            _eval_drift_res(f_exp_raw, t0, y0, args, precision, right_start),
            y0,
        )

    if fsal and solver_state.fsal_f_exp is not None:
        cached_exp = solver_state.fsal_f_exp
        f_exp_0 = jax.lax.cond(
            unvmap_all(reuse),
            lambda _: cached_exp,
            lambda _: tree_where(
                reuse, cached_exp, _cast_like_template(eval_exp0(None), cached_exp)
            ),
            None,
        )
    else:
        f_exp_0 = eval_exp0(None)
    k_exp_0 = _tree_scale_scalar(_apply_precision(precision.accumulation, f_exp_0), dt)
    return f_imp_0, k_imp_0, f_exp_0, k_exp_0


def _implicit_stage_predictor(
    a_pred: Array | None,
    idx: Array,
    k_imp_buf: PyTree[Array],
    y0: PyTree[Array],
    /,
) -> PyTree[Array]:
    if a_pred is None:
        return tree_zeros_like(y0)
    return _cast_like_template(_tree_lincomb_stages(a_pred[idx], k_imp_buf), y0)


def _implicit_dense_info(
    interp_cls: type[AbstractLocalInterpolation],
    y0: PyTree[Array],
    y1: PyTree[Array],
    k_imp: PyTree[Array],
    k_exp: PyTree[Array] | None,
    b_dense: np.ndarray | None,
    num_stages: int,
    t_dtype: jnp.dtype,
    /,
) -> Any:
    if interp_cls is LocalLinearInterpolation:
        return (y0, y1)
    k_tot = k_imp if k_exp is None else tree_add(k_imp, k_exp)
    if interp_cls is ThirdOrderHermiteInterpolation:
        k_tot_state = _cast_like_template(k_tot, y0)
        return (
            y0,
            y1,
            _slice_stage_slot(k_tot_state, 0),
            _slice_stage_slot(k_tot_state, num_stages - 1),
        )
    if interp_cls is PolynomialRKInterpolation:
        if b_dense is None:
            raise RuntimeError("PolynomialRKInterpolation requires b_dense.")
        terms = _polynomial_rk_terms(k_tot, jnp.asarray(b_dense, dtype=t_dtype))
        return _PolynomialRKStepData(y0=y0, y1=y1, terms=terms)
    raise TypeError(f"Unsupported local interpolation class {interp_cls!r}.")


def _finalize_implicit_outcome(
    *,
    y0: PyTree[Array],
    y0_acc: PyTree[Array],
    t_dtype: jnp.dtype,
    k_imp_buf: PyTree[Array],
    k_exp_buf: PyTree[Array] | None,
    b_imp_sol: np.ndarray,
    b_imp_err: np.ndarray | None,
    b_exp_sol: np.ndarray | None,
    b_exp_err: np.ndarray | None,
    b_dense: np.ndarray | None,
    interp_cls: type[AbstractLocalInterpolation],
    num_stages: int,
    cache_out: StageLinearizationCache,
    f_imp_last: PyTree[Array],
    f_exp_last: PyTree[Array] | None,
    fsal: bool,
    dt: Array,
    stage_status: Array,
    total_nl: Array,
    total_lin: Array,
) -> SolverStepOutcome:
    dy_acc = _tree_lincomb_stages(jnp.asarray(b_imp_sol, dtype=t_dtype), k_imp_buf)
    if k_exp_buf is not None and b_exp_sol is not None:
        dy_acc = tree_add(
            dy_acc,
            _tree_lincomb_stages(jnp.asarray(b_exp_sol, dtype=t_dtype), k_exp_buf),
        )
    y1 = _cast_like_template(tree_add(y0_acc, dy_acc), y0)

    y_error: PyTree[Array] | None = None
    if b_imp_err is not None:
        err_acc = _tree_lincomb_stages(jnp.asarray(b_imp_err, dtype=t_dtype), k_imp_buf)
        if k_exp_buf is not None and b_exp_err is not None:
            err_acc = tree_add(
                err_acc,
                _tree_lincomb_stages(jnp.asarray(b_exp_err, dtype=t_dtype), k_exp_buf),
            )
        y_error = _cast_like_template(err_acc, y0)

    dense_info = _implicit_dense_info(
        interp_cls, y0, y1, k_imp_buf, k_exp_buf, b_dense, num_stages, t_dtype
    )
    stage_ok = stage_status == jnp.int32(TemporalStatus.SUCCESS)
    finite_status = _check_finite_status(y1, y_error)
    final_status = jnp.where(stage_ok, finite_status, stage_status)
    all_ok = final_status == jnp.int32(TemporalStatus.SUCCESS)
    next_state = _ImplicitRKState(
        cache=cache_out,
        fsal_f_imp=f_imp_last,
        fsal_f_exp=f_exp_last,
        fsal_valid=jnp.asarray(fsal, dtype=jnp.bool_) & all_ok & (dt != 0.0),
    )
    return SolverStepOutcome(
        y1=y1,
        y_error=y_error,
        dense_info=dense_info,
        solver_state=next_state,
        status=final_status,
        nonlinear_iterations=total_nl,
        linear_iterations=total_lin,
    )


def _resolve_implicit_vector_fields(
    ctx: TemporalStepContext, exp_tableau: ButcherTableau | None, /
) -> tuple[VectorFieldLike, VectorFieldLike | None]:
    if exp_tableau is None:
        if ctx.implicit_rhs is not None and ctx.drift is not None:
            raise ValueError(
                "Single-RHS implicit solver accepts either ctx.drift or ctx.implicit_rhs, not both."
            )
        f_imp_raw = ctx.implicit_rhs if ctx.implicit_rhs is not None else ctx.drift
        f_exp_raw: VectorFieldLike | None = None
    elif ctx.implicit_rhs is not None:
        f_imp_raw = ctx.implicit_rhs
        f_exp_raw = ctx.drift
    else:
        f_imp_raw = ctx.drift
        f_exp_raw = None
    if f_imp_raw is None:
        raise ValueError("Implicit temporal step requires an implicit vector field.")
    return f_imp_raw, f_exp_raw


type _ImplicitLoopCarry = tuple[
    Array,
    PyTree[Array],
    PyTree[Array] | None,
    StageLinearizationCache,
    PyTree[Array],
    PyTree[Array] | None,
    Array,
    Array,
    Array,
]


def _run_implicit_stage_loop(
    *,
    imp_tableau: ButcherTableau,
    exp_tableau: ButcherTableau | None,
    fsal: bool,
    stage_policy: ImplicitStagePolicy,
    f_imp_raw: VectorFieldLike,
    f_exp_raw: VectorFieldLike | None,
    t0_c: Array,
    t1_c: Array,
    dt_c: Array,
    y0_tree: PyTree[Array],
    y0_acc: PyTree[Array],
    args: Any,
    prec: TemporalPrecisionPolicy,
    r_start: Array,
    r_end: Array,
    jump_flag: Array,
    first_imp_stage: int,
    init_carry: _ImplicitLoopCarry,
) -> _ImplicitLoopCarry:
    num_stages = imp_tableau.num_stages
    a_imp_lower = jnp.asarray(imp_tableau.a_lower, dtype=t0_c.dtype)
    a_imp_diag_np = imp_tableau.a_diagonal
    if a_imp_diag_np is None:
        raise RuntimeError("Implicit tableau must define a_diagonal.")
    a_imp_diag = jnp.asarray(a_imp_diag_np, dtype=t0_c.dtype)
    a_pred = (
        None
        if imp_tableau.a_predictor is None
        else jnp.asarray(imp_tableau.a_predictor, dtype=t0_c.dtype)
    )
    a_exp_lower = (
        None
        if exp_tableau is None
        else jnp.asarray(exp_tableau.a_lower, dtype=t0_c.dtype)
    )
    c_vec = jnp.asarray(imp_tableau.c, dtype=t0_c.dtype)
    safe_dt = jnp.where(
        dt_c == jnp.asarray(0.0, dtype=dt_c.dtype), jnp.ones_like(dt_c), dt_c
    )
    inv_dt = jnp.ones_like(safe_dt) / safe_dt

    def run_stage(carry: _ImplicitLoopCarry, idx: Array) -> _ImplicitLoopCarry:
        _, k_imp_b, k_exp_b, cache_c, f_imp_prev, f_exp_prev, _, nl_acc, lin_acc = carry
        part_acc = tree_add(y0_acc, _tree_lincomb_stages(a_imp_lower[idx], k_imp_b))
        if k_exp_b is not None and a_exp_lower is not None:
            part_acc = tree_add(part_acc, _tree_lincomb_stages(a_exp_lower[idx], k_exp_b))
        y_part = _cast_like_template(part_acc, y0_tree)
        k_pred = _implicit_stage_predictor(a_pred, idx, k_imp_b, y0_tree)
        t_stage = _stage_time(c_vec[idx], t0_c, t1_c, dt_c)
        side = _stage_side(c_vec[idx], r_start, r_end)

        def f_imp_stage(t_v: Array, y_v: PyTree[Array], a_v: Any) -> PyTree[Array]:
            return _eval_drift_res(f_imp_raw, t_v, y_v, a_v, prec, side)

        is_first = idx == jnp.int32(first_imp_stage)
        stage_res = solve_implicit_stage(
            f_imp_stage,
            t_stage,
            y_part,
            k_pred,
            dt_c,
            a_imp_diag[idx],
            args,
            y_scale=y0_tree,
            cache=cache_c,
            policy=stage_policy,
            new_step=is_first,
            force_refresh=is_first & jump_flag,
        )
        next_k_imp = _set_stage_slot(
            k_imp_b, idx, _apply_precision(prec.accumulation, stage_res.k)
        )
        f_imp_i = _tree_scale_scalar(stage_res.k, inv_dt) if fsal else f_imp_prev
        next_k_exp, next_f_exp = k_exp_b, f_exp_prev
        if f_exp_raw is not None and k_exp_b is not None:
            f_exp_i = _eval_drift_res(
                f_exp_raw, t_stage, stage_res.y_stage, args, prec, side
            )
            k_exp_i = _tree_scale_scalar(
                _apply_precision(prec.accumulation, f_exp_i), dt_c
            )
            next_k_exp = _set_stage_slot(k_exp_b, idx, k_exp_i)
            next_f_exp = f_exp_i
        return (
            idx + jnp.int32(1),
            next_k_imp,
            next_k_exp,
            stage_res.cache,
            f_imp_i,
            next_f_exp,
            stage_res.status,
            nl_acc + stage_res.iterations,
            lin_acc + stage_res.linear_solves,
        )

    def scan_body(
        carry: _ImplicitLoopCarry, idx: Array
    ) -> tuple[_ImplicitLoopCarry, None]:
        should_run = carry[6] == jnp.int32(TemporalStatus.SUCCESS)

        def _run_masked(
            pair: tuple[_ImplicitLoopCarry, Array],
        ) -> _ImplicitLoopCarry:
            cur_carry, cur_idx = pair
            cand = run_stage(cur_carry, cur_idx)
            cand_dyn, carry_static = eqx.partition(cand, eqx.is_array)
            cur_dyn, _ = eqx.partition(cur_carry, eqx.is_array)
            return eqx.combine(tree_where(should_run, cand_dyn, cur_dyn), carry_static)

        next_carry = jax.lax.cond(
            unvmap_any(should_run),
            _run_masked,
            lambda pair: pair[0],
            (carry, idx),
        )
        return next_carry, None

    final_carry, _ = jax.lax.scan(
        scan_body,
        init_carry,
        jnp.arange(first_imp_stage, num_stages, dtype=jnp.int32),
    )
    return final_carry


def _run_implicit_or_imex_step(
    *,
    imp_tableau: ButcherTableau,
    exp_tableau: ButcherTableau | None,
    b_dense: np.ndarray | None,
    fsal: bool,
    interp_cls: type[AbstractLocalInterpolation],
    stage_policy: ImplicitStagePolicy,
    ctx: TemporalStepContext,
    t0: Array,
    t1: Array,
    y0: PyTree[Any],
    args: Any,
    solver_state: Any,
    made_jump: Array,
    right_at_start: Array | None,
    right_at_end: Array | None,
) -> SolverStepOutcome:
    """Single-traced ESDIRK / SDIRK / IMEX ARK step with early abort and 3-tier cache reuse."""
    y0_tree = validate_inexact_tree(y0, name="y0")
    prec = ctx.precision
    prec.validate_implicit_state(y0_tree)
    t0_c, t1_c, dt_c = _resolve_step_clock(t0, t1, prec)
    r_start, r_end = _resolve_sides(right_at_start, right_at_end)
    f_imp_raw, f_exp_raw = _resolve_implicit_vector_fields(ctx, exp_tableau)
    if not isinstance(solver_state, _ImplicitRKState):
        raise TypeError("solver_state must be initialized by solver.init().")

    num_stages = imp_tableau.num_stages
    explicit_first = imp_tableau.explicit_first_stage
    first_imp_stage = 1 if explicit_first else 0
    y0_acc = _apply_precision(prec.accumulation, y0_tree)
    f_imp_0, k_imp_0, f_exp_0, k_exp_0 = _implicit_stage0(
        explicit_first,
        fsal,
        f_imp_raw,
        f_exp_raw,
        t0_c,
        y0_tree,
        args,
        dt_c,
        prec,
        solver_state,
        made_jump,
        r_start,
    )
    k_imp_init = _zero_stage_buffer(y0_acc, num_stages)
    k_exp_init: PyTree[Array] | None = (
        None if f_exp_raw is None else _zero_stage_buffer(y0_acc, num_stages)
    )
    if explicit_first:
        k_imp_init = _set_stage_slot(k_imp_init, jnp.int32(0), k_imp_0)
        if k_exp_init is not None and k_exp_0 is not None:
            k_exp_init = _set_stage_slot(k_exp_init, jnp.int32(0), k_exp_0)

    init_carry: _ImplicitLoopCarry = (
        jnp.int32(first_imp_stage),
        k_imp_init,
        k_exp_init,
        solver_state.cache,
        f_imp_0,
        f_exp_0,
        temporal_status_array(TemporalStatus.SUCCESS),
        jnp.int32(0),
        jnp.int32(0),
    )
    (
        _,
        k_imp_out,
        k_exp_out,
        cache_out,
        f_imp_last,
        f_exp_last,
        stage_status,
        total_nl,
        total_lin,
    ) = _run_implicit_stage_loop(
        imp_tableau=imp_tableau,
        exp_tableau=exp_tableau,
        fsal=fsal,
        stage_policy=stage_policy,
        f_imp_raw=f_imp_raw,
        f_exp_raw=f_exp_raw,
        t0_c=t0_c,
        t1_c=t1_c,
        dt_c=dt_c,
        y0_tree=y0_tree,
        y0_acc=y0_acc,
        args=args,
        prec=prec,
        r_start=r_start,
        r_end=r_end,
        jump_flag=jnp.asarray(made_jump, dtype=jnp.bool_),
        first_imp_stage=first_imp_stage,
        init_carry=init_carry,
    )

    return _finalize_implicit_outcome(
        y0=y0_tree,
        y0_acc=y0_acc,
        t_dtype=t0_c.dtype,
        k_imp_buf=k_imp_out,
        k_exp_buf=k_exp_out,
        b_imp_sol=imp_tableau.b_sol,
        b_imp_err=imp_tableau.b_error,
        b_exp_sol=None if exp_tableau is None else exp_tableau.b_sol,
        b_exp_err=None if exp_tableau is None else exp_tableau.b_error,
        b_dense=b_dense,
        interp_cls=interp_cls,
        num_stages=num_stages,
        cache_out=cache_out,
        f_imp_last=f_imp_last,
        f_exp_last=f_exp_last,
        fsal=fsal,
        dt=dt_c,
        stage_status=stage_status,
        total_nl=total_nl,
        total_lin=total_lin,
    )


# ---------------------------------------------------------------------------
# Concrete Explicit ODE (+ SDE) Solvers
# ---------------------------------------------------------------------------


@final
class Euler(AbstractStochasticTemporalSolver):
    """First-order explicit Euler (ODE) and Euler-Maruyama (Itô SDE) solver."""

    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        LocalLinearInterpolation
    )
    ito: ClassVar[bool] = True
    stratonovich: ClassVar[bool] = False
    minimal_levy_area: ClassVar[LevyAreaKind] = "brownian"

    capabilities: TemporalMethodCapabilities = eqx.field(static=True)
    solver_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.capabilities = _native_capabilities(
            "Euler",
            "erk",
            ("explicit-ode", "sde"),
            1,
            dense_order=1,
            adaptive=False,
            stage_abscissae=tuple(EULER_TABLEAU.c.tolist()),
            strong_orders=(("general", 0.5),),
            noise_requirement="general",
        )
        self.solver_id = "solver:native:Euler"

    def init(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        /,
    ) -> None:
        del ctx, t0, t1, y0, args
        return None

    def step(
        self,
        ctx: TemporalStepContext,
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
    ) -> SolverStepOutcome:
        return _run_explicit_rk_step(
            EULER_TABLEAU,
            self.interpolation_cls,
            ctx,
            t0,
            t1,
            y0,
            args,
            solver_state,
            made_jump,
            right_at_start=right_at_start,
            right_at_end=right_at_end,
            dense=dense,
            allow_stochastic=True,
        )

    def dense_info_spec(self, y0: PyTree[Any], /) -> Any:
        return _linear_dense_spec(y0)


class _AbstractTwoStageSDESolver(
    AbstractRungeKuttaSolver, AbstractStochasticTemporalSolver
):
    """Shared base for adaptive 2-stage explicit RK + Stratonovich SDE solvers."""

    _tableau: ClassVar[ButcherTableau]
    _name: ClassVar[str]
    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        PolynomialRKInterpolation
    )
    ito: ClassVar[bool] = False
    stratonovich: ClassVar[bool] = True
    minimal_levy_area: ClassVar[LevyAreaKind] = "brownian"

    capabilities: TemporalMethodCapabilities = eqx.field(static=True)
    solver_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        tab = self._tableau
        self.capabilities = _native_capabilities(
            self._name,
            "erk",
            ("explicit-ode", "sde"),
            tab.order,
            embedded_order=tab.embedded_order,
            dense_order=tab.dense_order,
            adaptive=True,
            stage_abscissae=tuple(tab.c.tolist()),
            strong_orders=(("general", 0.5),),
            noise_requirement="general",
        )
        self.solver_id = f"solver:native:{self._name}"

    def init(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        /,
    ) -> None:
        del ctx, t0, t1, y0, args
        return None

    def step(
        self,
        ctx: TemporalStepContext,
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
    ) -> SolverStepOutcome:
        return _run_explicit_rk_step(
            self._tableau,
            self.interpolation_cls,
            ctx,
            t0,
            t1,
            y0,
            args,
            solver_state,
            made_jump,
            right_at_start=right_at_start,
            right_at_end=right_at_end,
            dense=dense,
            allow_stochastic=True,
        )

    def dense_info_spec(self, y0: PyTree[Any], /) -> Any:
        return self._dense_info_spec(y0, TemporalPrecisionPolicy())

    def _dense_info_spec(
        self, y0: PyTree[Any], precision: TemporalPrecisionPolicy, /
    ) -> Any:
        return _polynomial_dense_spec(y0, 2, precision)


@final
class Heun(_AbstractTwoStageSDESolver):
    """Second-order explicit Heun (ODE) and Stratonovich Heun (SDE) solver."""

    _tableau: ClassVar[ButcherTableau] = HEUN_TABLEAU
    _name: ClassVar[str] = "Heun"
    if TYPE_CHECKING:
        __init__ = _AbstractTwoStageSDESolver.__init__


@final
class ExplicitMidpoint(_AbstractTwoStageSDESolver):
    """Second-order explicit midpoint (ODE) and Stratonovich midpoint (SDE) solver."""

    _tableau: ClassVar[ButcherTableau] = EXPLICIT_MIDPOINT_TABLEAU
    _name: ClassVar[str] = "ExplicitMidpoint"
    if TYPE_CHECKING:
        __init__ = _AbstractTwoStageSDESolver.__init__


@final
class Ralston(_AbstractTwoStageSDESolver):
    """Second-order Ralston (ODE) and Stratonovich Ralston (SDE) solver."""

    _tableau: ClassVar[ButcherTableau] = RALSTON_TABLEAU
    _name: ClassVar[str] = "Ralston"
    if TYPE_CHECKING:
        __init__ = _AbstractTwoStageSDESolver.__init__


class _AbstractFSALExplicitRKSolver(AbstractRungeKuttaSolver):
    """Shared base for adaptive FSAL explicit Runge-Kutta ODE solvers."""

    _tableau: ClassVar[ButcherTableau]
    _name: ClassVar[str]
    _embedded_order_override: ClassVar[int | None] = None

    capabilities: TemporalMethodCapabilities = eqx.field(static=True)
    solver_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        tab = self._tableau
        emb = (
            self._embedded_order_override
            if self._embedded_order_override is not None
            else tab.embedded_order
        )
        self.capabilities = _native_capabilities(
            self._name,
            "erk",
            ("explicit-ode",),
            tab.order,
            embedded_order=emb,
            dense_order=tab.dense_order,
            adaptive=True,
            stage_abscissae=tuple(tab.c.tolist()),
            causal_stage_extent=_tableau_extent(tab.c),
        )
        self.solver_id = f"solver:native:{self._name}"

    def init(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        /,
    ) -> _ExplicitFSALState:
        del t0, t1, args
        y0_tree = validate_inexact_tree(y0, name="y0")
        return _ExplicitFSALState(
            fsal_f=_residual_cast(tree_zeros_like(y0_tree), y0_tree, ctx.precision),
            fsal_valid=jnp.asarray(False, dtype=jnp.bool_),
        )

    def step(
        self,
        ctx: TemporalStepContext,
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
    ) -> SolverStepOutcome:
        return _run_explicit_rk_step(
            self._tableau,
            self.interpolation_cls,
            ctx,
            t0,
            t1,
            y0,
            args,
            solver_state,
            made_jump,
            right_at_start=right_at_start,
            right_at_end=right_at_end,
            dense=dense,
            allow_stochastic=False,
        )

    def dense_info_spec(self, y0: PyTree[Any], /) -> Any:
        return self._dense_info_spec(y0, TemporalPrecisionPolicy())

    def _dense_info_spec(
        self, y0: PyTree[Any], precision: TemporalPrecisionPolicy, /
    ) -> Any:
        if self.interpolation_cls is ThirdOrderHermiteInterpolation:
            return _hermite_dense_spec(y0)
        b_dense = self._tableau.b_dense
        if b_dense is None:
            raise RuntimeError(f"{self._name} tableau lacks b_dense.")
        return _polynomial_dense_spec(y0, b_dense.shape[1], precision)


@final
class Bosh3(_AbstractFSALExplicitRKSolver):
    """Bogacki-Shampine 3(2) FSAL explicit Runge-Kutta solver with Hermite dense output."""

    _tableau: ClassVar[ButcherTableau] = BOSH3_TABLEAU
    _name: ClassVar[str] = "Bosh3"
    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        ThirdOrderHermiteInterpolation
    )
    if TYPE_CHECKING:
        __init__ = _AbstractFSALExplicitRKSolver.__init__


@final
class Tsit5(_AbstractFSALExplicitRKSolver):
    """Tsitouras 5(4) FSAL explicit Runge-Kutta solver with 4th-order dense polynomial."""

    _tableau: ClassVar[ButcherTableau] = TSIT5_TABLEAU
    _name: ClassVar[str] = "Tsit5"
    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        PolynomialRKInterpolation
    )
    if TYPE_CHECKING:
        __init__ = _AbstractFSALExplicitRKSolver.__init__


@final
class Dopri5(_AbstractFSALExplicitRKSolver):
    """Dormand-Prince 5(4) FSAL explicit Runge-Kutta solver with 4th-order dense polynomial."""

    _tableau: ClassVar[ButcherTableau] = DOPRI5_TABLEAU
    _name: ClassVar[str] = "Dopri5"
    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        PolynomialRKInterpolation
    )
    if TYPE_CHECKING:
        __init__ = _AbstractFSALExplicitRKSolver.__init__


@final
class Dopri8(_AbstractFSALExplicitRKSolver):
    """Dormand-Prince 8(5,3) FSAL explicit Runge-Kutta solver with 7th-order dense output."""

    _tableau: ClassVar[ButcherTableau] = DOPRI8_TABLEAU
    _name: ClassVar[str] = "Dopri8"
    _embedded_order_override: ClassVar[int | None] = 7
    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        PolynomialRKInterpolation
    )
    if TYPE_CHECKING:
        __init__ = _AbstractFSALExplicitRKSolver.__init__


@final
class _ReversibleHeunState(StrictModule):
    y_hat: PyTree[Array]
    initialized: Array


@final
class ReversibleHeun(AbstractAdaptiveTemporalSolver, AbstractStochasticTemporalSolver):
    """Algebraically reversible 2nd-order ODE and Stratonovich SDE solver."""

    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        LocalLinearInterpolation
    )
    ito: ClassVar[bool] = False
    stratonovich: ClassVar[bool] = True
    minimal_levy_area: ClassVar[LevyAreaKind] = "brownian"

    capabilities: TemporalMethodCapabilities = eqx.field(static=True)
    solver_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.capabilities = _native_capabilities(
            "ReversibleHeun",
            "erk",
            ("explicit-ode", "sde"),
            2,
            embedded_order=1,
            dense_order=1,
            adaptive=True,
            reversible=True,
            stage_abscissae=(0.0, 1.0),
            strong_orders=(("general", 0.5),),
            noise_requirement="general",
        )
        self.solver_id = "solver:native:ReversibleHeun"

    def init(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        /,
    ) -> _ReversibleHeunState:
        del ctx, t0, t1, args
        y0_tree = validate_inexact_tree(y0, name="y0")
        return _ReversibleHeunState(
            y_hat=y0_tree,
            initialized=jnp.asarray(True, dtype=jnp.bool_),
        )

    def step(
        self,
        ctx: TemporalStepContext,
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
    ) -> SolverStepOutcome:
        del dense
        y0_tree = validate_inexact_tree(y0, name="y0")
        prec = ctx.precision
        t0_c, t1_c, dt_c = _resolve_step_clock(t0, t1, prec)
        r_start, r_end = _resolve_sides(right_at_start, right_at_end)
        stochastic = ctx.brownian is not None and ctx.diffusion_apply is not None
        dW = _sample_brownian(ctx, t0_c, t1_c).W if stochastic else None
        if not stochastic and ctx.drift is None:
            raise ValueError("ReversibleHeun ODE step requires ctx.drift.")

        if isinstance(solver_state, _ReversibleHeunState):
            reset_hat = jnp.asarray(made_jump, dtype=jnp.bool_) | (
                ~solver_state.initialized
            )
            y_hat = tree_where(reset_hat, y0_tree, solver_state.y_hat)
        else:
            y_hat = y0_tree

        y0_acc = _apply_precision(prec.accumulation, y0_tree)
        y_hat_acc = _apply_precision(prec.accumulation, y_hat)
        k_prev = _eval_combined_increment(
            ctx, t0_c, _stage_cast(y_hat, y0_tree, prec), args, dt_c, dW, r_start
        )
        two = jnp.asarray(2.0, dtype=t0_c.dtype)
        half = jnp.asarray(0.5, dtype=t0_c.dtype)
        y_hat_next_acc = tree_add(
            tree_subtract(_tree_scale_scalar(y0_acc, two), y_hat_acc), k_prev
        )
        y_hat_next = _cast_like_template(y_hat_next_acc, y0_tree)
        k_next = _eval_combined_increment(
            ctx, t1_c, _stage_cast(y_hat_next, y0_tree, prec), args, dt_c, dW, r_end
        )
        y1_acc = tree_add(y0_acc, _tree_scale_scalar(tree_add(k_prev, k_next), half))
        y_err_acc = _tree_scale_scalar(tree_subtract(k_next, k_prev), half)
        y1 = _cast_like_template(y1_acc, y0_tree)
        y_error = _cast_like_template(y_err_acc, y0_tree)
        next_state = _ReversibleHeunState(
            y_hat=y_hat_next, initialized=jnp.asarray(True, dtype=jnp.bool_)
        )
        zero_i32 = jnp.int32(0)
        return SolverStepOutcome(
            y1=y1,
            y_error=y_error,
            dense_info=(y0_tree, y1),
            solver_state=next_state,
            status=_check_finite_status(y1, y_error),
            nonlinear_iterations=zero_i32,
            linear_iterations=zero_i32,
        )

    def dense_info_spec(self, y0: PyTree[Any], /) -> Any:
        return _linear_dense_spec(y0)


# ---------------------------------------------------------------------------
# Concrete Stiff SDIRK / ESDIRK Solvers
# ---------------------------------------------------------------------------


class _AbstractSDIRKSolver(AbstractImplicitTemporalSolver):
    """Shared base for L-stable single-RHS (E)SDIRK solvers."""

    _tableau: ClassVar[ButcherTableau]
    _name: ClassVar[str]

    stage_policy: ImplicitStagePolicy
    _custom_stage_policy: bool = eqx.field(static=True)
    capabilities: TemporalMethodCapabilities = eqx.field(static=True)
    solver_id: str = eqx.field(static=True)

    def __init__(
        self,
        stage_policy: ImplicitStagePolicy | None = None,
        *,
        rtol: float | None = None,
        atol: float | None = None,
    ) -> None:
        tab = self._tableau
        policy, custom = _resolve_stage_policy(stage_policy, rtol, atol)
        self.stage_policy = policy
        self._custom_stage_policy = custom
        self.capabilities = _native_capabilities(
            self._name,
            "dirk",
            ("explicit-ode",),
            tab.order,
            embedded_order=tab.embedded_order,
            dense_order=tab.dense_order,
            adaptive=True,
            stage_abscissae=tuple(tab.c.tolist()),
            causal_stage_extent=_tableau_extent(tab.c),
            a_stable=tab.a_stable,
            l_stable=tab.l_stable,
            stiffly_accurate=tab.stiffly_accurate,
        )
        self.solver_id = f"solver:native:{self._name}"

    def init(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        /,
    ) -> _ImplicitRKState:
        del t0, t1, args
        y0_tree = validate_inexact_tree(y0, name="y0")
        ctx.precision.validate_implicit_state(y0_tree)
        eff_policy = _effective_stage_policy(
            self.stage_policy, self._custom_stage_policy, ctx
        )
        return _ImplicitRKState(
            cache=init_stage_cache(y0_tree, eff_policy),
            fsal_f_imp=tree_zeros_like(y0_tree),
            fsal_f_exp=None,
            fsal_valid=jnp.asarray(False, dtype=jnp.bool_),
        )

    def step(
        self,
        ctx: TemporalStepContext,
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
    ) -> SolverStepOutcome:
        del dense
        eff_policy = _effective_stage_policy(
            self.stage_policy, self._custom_stage_policy, ctx
        )
        return _run_implicit_or_imex_step(
            imp_tableau=self._tableau,
            exp_tableau=None,
            b_dense=self._tableau.b_dense,
            fsal=self._tableau.fsal,
            interp_cls=self.interpolation_cls,
            stage_policy=eff_policy,
            ctx=ctx,
            t0=t0,
            t1=t1,
            y0=y0,
            args=args,
            solver_state=solver_state,
            made_jump=made_jump,
            right_at_start=right_at_start,
            right_at_end=right_at_end,
        )

    def dense_info_spec(self, y0: PyTree[Any], /) -> Any:
        if self.interpolation_cls is LocalLinearInterpolation:
            return _linear_dense_spec(y0)
        return _hermite_dense_spec(y0)


@final
class ImplicitEuler(_AbstractSDIRKSolver):
    """First-order L-stable implicit Euler solver with 2nd-order trapezoidal error estimate."""

    _tableau: ClassVar[ButcherTableau] = IMPLICIT_EULER_TABLEAU
    _name: ClassVar[str] = "ImplicitEuler"
    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        LocalLinearInterpolation
    )
    if TYPE_CHECKING:
        __init__ = _AbstractSDIRKSolver.__init__


@final
class Kvaerno3(_AbstractSDIRKSolver):
    """Third-order L-stable ESDIRK32a stiff solver with cubic Hermite dense output."""

    _tableau: ClassVar[ButcherTableau] = KVAERNO3_TABLEAU
    _name: ClassVar[str] = "Kvaerno3"
    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        ThirdOrderHermiteInterpolation
    )
    if TYPE_CHECKING:
        __init__ = _AbstractSDIRKSolver.__init__


@final
class Kvaerno4(_AbstractSDIRKSolver):
    """Fourth-order L-stable ESDIRK43a stiff solver with cubic Hermite dense output."""

    _tableau: ClassVar[ButcherTableau] = KVAERNO4_TABLEAU
    _name: ClassVar[str] = "Kvaerno4"
    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        ThirdOrderHermiteInterpolation
    )
    if TYPE_CHECKING:
        __init__ = _AbstractSDIRKSolver.__init__


@final
class Kvaerno5(_AbstractSDIRKSolver):
    """Fifth-order L-stable ESDIRK54a stiff solver with cubic Hermite dense output."""

    _tableau: ClassVar[ButcherTableau] = KVAERNO5_TABLEAU
    _name: ClassVar[str] = "Kvaerno5"
    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        ThirdOrderHermiteInterpolation
    )
    if TYPE_CHECKING:
        __init__ = _AbstractSDIRKSolver.__init__


# ---------------------------------------------------------------------------
# Concrete Additive IMEX ARK Solvers
# ---------------------------------------------------------------------------


class _AbstractIMEXSolver(AbstractImplicitTemporalSolver):
    """Shared base for L-stable additive implicit-explicit Runge-Kutta solvers."""

    _imex_tableau: ClassVar[IMEXTableau]
    _name: ClassVar[str]

    stage_policy: ImplicitStagePolicy
    _custom_stage_policy: bool = eqx.field(static=True)
    capabilities: TemporalMethodCapabilities = eqx.field(static=True)
    solver_id: str = eqx.field(static=True)

    def __init__(
        self,
        stage_policy: ImplicitStagePolicy | None = None,
        *,
        rtol: float | None = None,
        atol: float | None = None,
    ) -> None:
        tab = self._imex_tableau
        policy, custom = _resolve_stage_policy(stage_policy, rtol, atol)
        self.stage_policy = policy
        self._custom_stage_policy = custom
        self.capabilities = _native_capabilities(
            self._name,
            "ark",
            ("additive-ode", "explicit-ode"),
            tab.order,
            embedded_order=tab.embedded_order,
            dense_order=tab.dense_order,
            adaptive=True,
            stage_abscissae=tuple(tab.c.tolist()),
            causal_stage_extent=_tableau_extent(tab.c),
            a_stable=tab.implicit.a_stable,
            l_stable=tab.implicit.l_stable,
            stiffly_accurate=tab.implicit.stiffly_accurate,
        )
        self.solver_id = f"solver:native:{self._name}"

    def init(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        /,
    ) -> _ImplicitRKState:
        del t0, t1, args
        y0_tree = validate_inexact_tree(y0, name="y0")
        ctx.precision.validate_implicit_state(y0_tree)
        has_exp = ctx.implicit_rhs is not None and ctx.drift is not None
        eff_policy = _effective_stage_policy(
            self.stage_policy, self._custom_stage_policy, ctx
        )
        return _ImplicitRKState(
            cache=init_stage_cache(y0_tree, eff_policy),
            fsal_f_imp=tree_zeros_like(y0_tree),
            fsal_f_exp=tree_zeros_like(y0_tree) if has_exp else None,
            fsal_valid=jnp.asarray(False, dtype=jnp.bool_),
        )

    def step(
        self,
        ctx: TemporalStepContext,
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
    ) -> SolverStepOutcome:
        del dense
        tab = self._imex_tableau
        eff_policy = _effective_stage_policy(
            self.stage_policy, self._custom_stage_policy, ctx
        )
        return _run_implicit_or_imex_step(
            imp_tableau=tab.implicit,
            exp_tableau=tab.explicit,
            b_dense=tab.b_dense,
            fsal=tab.fsal,
            interp_cls=self.interpolation_cls,
            stage_policy=eff_policy,
            ctx=ctx,
            t0=t0,
            t1=t1,
            y0=y0,
            args=args,
            solver_state=solver_state,
            made_jump=made_jump,
            right_at_start=right_at_start,
            right_at_end=right_at_end,
        )

    def dense_info_spec(self, y0: PyTree[Any], /) -> Any:
        return self._dense_info_spec(y0, TemporalPrecisionPolicy())

    def _dense_info_spec(
        self, y0: PyTree[Any], precision: TemporalPrecisionPolicy, /
    ) -> Any:
        if self.interpolation_cls is ThirdOrderHermiteInterpolation:
            return _hermite_dense_spec(y0)
        b_dense = self._imex_tableau.b_dense
        if b_dense is None:
            raise RuntimeError(f"{self._name} tableau lacks b_dense.")
        return _polynomial_dense_spec(y0, b_dense.shape[1], precision)


@final
class KenCarp3(_AbstractIMEXSolver):
    """Kennedy-Carpenter ARK3(2)4L[2]SA additive IMEX solver."""

    _imex_tableau: ClassVar[IMEXTableau] = KENCARP3_TABLEAU
    _name: ClassVar[str] = "KenCarp3"
    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        PolynomialRKInterpolation
    )
    if TYPE_CHECKING:
        __init__ = _AbstractIMEXSolver.__init__


@final
class KenCarp4(_AbstractIMEXSolver):
    """Kennedy-Carpenter ARK4(3)6L[2]SA additive IMEX solver."""

    _imex_tableau: ClassVar[IMEXTableau] = KENCARP4_TABLEAU
    _name: ClassVar[str] = "KenCarp4"
    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        PolynomialRKInterpolation
    )
    if TYPE_CHECKING:
        __init__ = _AbstractIMEXSolver.__init__


@final
class KenCarp5(_AbstractIMEXSolver):
    """Kennedy-Carpenter ARK5(4)8L[2]SA additive IMEX solver."""

    _imex_tableau: ClassVar[IMEXTableau] = KENCARP5_TABLEAU
    _name: ClassVar[str] = "KenCarp5"
    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        PolynomialRKInterpolation
    )
    if TYPE_CHECKING:
        __init__ = _AbstractIMEXSolver.__init__


@final
class Sil3(_AbstractIMEXSolver):
    """Whitaker-Kar varying-diagonal L-stable IMEX solver with Tier-1 LU reuse."""

    _imex_tableau: ClassVar[IMEXTableau] = SIL3_TABLEAU
    _name: ClassVar[str] = "Sil3"
    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        ThirdOrderHermiteInterpolation
    )
    if TYPE_CHECKING:
        __init__ = _AbstractIMEXSolver.__init__


# ---------------------------------------------------------------------------
# Concrete Partitioned / Symplectic Solvers
# ---------------------------------------------------------------------------


def _step_separable_hamiltonian_euler(
    hamiltonian: SeparableHamiltonianProtocol,
    t0: Array,
    y0: PyTree[Array],
    args: Any,
    dt: Array,
    precision: TemporalPrecisionPolicy,
    /,
) -> PyTree[Array]:
    is_tuple = isinstance(y0, tuple) and len(y0) == 2
    if is_tuple:
        q0, p0 = jnp.asarray(y0[0]), jnp.asarray(y0[1])
    else:
        q0, p0 = hamiltonian.split(jnp.asarray(y0))
    dp = -jnp.asarray(
        precision.residual(hamiltonian.potential_gradient(t0, precision.stage(q0), args))
    )
    p1_acc = precision.accumulation(p0) + precision.accumulation(
        _scalar_for_leaf(dt, dp) * dp
    )
    p1 = jnp.asarray(p1_acc, dtype=p0.dtype)
    dq = jnp.asarray(
        precision.residual(hamiltonian.kinetic_gradient(t0, precision.stage(p1), args))
    )
    q1_acc = precision.accumulation(q0) + precision.accumulation(
        _scalar_for_leaf(dt, dq) * dq
    )
    q1 = jnp.asarray(q1_acc, dtype=q0.dtype)
    return (q1, p1) if is_tuple else jnp.concatenate((q1, p1), axis=-1)


def _step_partitioned_tuple_euler(
    ctx: TemporalStepContext,
    t0: Array,
    y0: PyTree[Array],
    args: Any,
    dt: Array,
    right_start: Array,
    /,
) -> tuple[PyTree[Array], PyTree[Array]]:
    if not isinstance(y0, tuple) or len(y0) != 2:
        raise TypeError(
            "SemiImplicitEuler requires a 2-tuple (q, p) state or a SeparableHamiltonianVectorField."
        )
    q0, p0 = y0
    prec = ctx.precision
    if isinstance(ctx.hamiltonian, tuple) and len(ctx.hamiltonian) == 2:
        f_q, f_p = ctx.hamiltonian
        dq = _apply_precision(prec.residual, f_q(t0, _stage_cast(p0, p0, prec), args))
        q1_acc = _tree_add_scaled_scalar(
            _apply_precision(prec.accumulation, q0),
            _apply_precision(prec.accumulation, dq),
            dt,
        )
        q1 = _cast_like_template(q1_acc, q0)
        dp = _apply_precision(prec.residual, f_p(t0, _stage_cast(q1, q0, prec), args))
        p1_acc = _tree_add_scaled_scalar(
            _apply_precision(prec.accumulation, p0),
            _apply_precision(prec.accumulation, dp),
            dt,
        )
        return q1, _cast_like_template(p1_acc, p0)
    if ctx.drift is None:
        raise ValueError("SemiImplicitEuler requires ctx.hamiltonian or ctx.drift.")
    dq0, _ = _eval_drift_res(
        ctx.drift,
        t0,
        (_stage_cast(q0, q0, prec), _stage_cast(p0, p0, prec)),
        args,
        prec,
        right_start,
    )
    q1_acc = _tree_add_scaled_scalar(
        _apply_precision(prec.accumulation, q0),
        _apply_precision(prec.accumulation, dq0),
        dt,
    )
    q1 = _cast_like_template(q1_acc, q0)
    _, dp1 = _eval_drift_res(
        ctx.drift,
        t0,
        (_stage_cast(q1, q0, prec), _stage_cast(p0, p0, prec)),
        args,
        prec,
        right_start,
    )
    p1_acc = _tree_add_scaled_scalar(
        _apply_precision(prec.accumulation, p0),
        _apply_precision(prec.accumulation, dp1),
        dt,
    )
    return q1, _cast_like_template(p1_acc, p0)


@final
class SemiImplicitEuler(AbstractPartitionedTemporalSolver):
    """First-order symplectic semi-implicit Euler solver for partitioned / Hamiltonian systems."""

    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        LocalLinearInterpolation
    )

    capabilities: TemporalMethodCapabilities = eqx.field(static=True)
    solver_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.capabilities = _native_capabilities(
            "SemiImplicitEuler",
            "partitioned",
            ("partitioned",),
            1,
            dense_order=1,
            adaptive=False,
            symplectic=True,
            stage_abscissae=(0.0,),
        )
        self.solver_id = "solver:native:SemiImplicitEuler"

    def init(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        /,
    ) -> None:
        del ctx, t0, t1, y0, args
        return None

    def step(
        self,
        ctx: TemporalStepContext,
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
    ) -> SolverStepOutcome:
        del solver_state, made_jump, dense
        y0_tree = validate_inexact_tree(y0, name="y0")
        t0_c, _, dt_c = _resolve_step_clock(t0, t1, ctx.precision)
        r_start, _ = _resolve_sides(right_at_start, right_at_end)

        ham_source = (
            ctx.hamiltonian
            if isinstance(ctx.hamiltonian, SeparableHamiltonianProtocol)
            else (
                ctx.drift if isinstance(ctx.drift, SeparableHamiltonianProtocol) else None
            )
        )
        if ham_source is not None:
            y1 = _step_separable_hamiltonian_euler(
                ham_source, t0_c, y0_tree, args, dt_c, ctx.precision
            )
        else:
            y1 = _step_partitioned_tuple_euler(ctx, t0_c, y0_tree, args, dt_c, r_start)
        zero_i32 = jnp.int32(0)
        return SolverStepOutcome(
            y1=y1,
            y_error=None,
            dense_info=(y0_tree, y1),
            solver_state=None,
            status=_check_finite_status(y1, None),
            nonlinear_iterations=zero_i32,
            linear_iterations=zero_i32,
        )

    def dense_info_spec(self, y0: PyTree[Any], /) -> Any:
        return _linear_dense_spec(y0)


@final
class _LeapfrogState(StrictModule):
    y_prev: PyTree[Array]
    dt_prev: Array
    initialized: Array


@final
class LeapfrogMidpoint(AbstractPartitionedTemporalSolver):
    """Reversible second-order leapfrog midpoint explicit multistep ODE solver."""

    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        LocalLinearInterpolation
    )

    capabilities: TemporalMethodCapabilities = eqx.field(static=True)
    solver_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.capabilities = _native_capabilities(
            "LeapfrogMidpoint",
            "partitioned",
            ("explicit-ode",),
            2,
            dense_order=1,
            adaptive=False,
            history_depth=2,
            reversible=True,
            stage_abscissae=(0.0, 0.5),
        )
        self.solver_id = "solver:native:LeapfrogMidpoint"

    def init(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        /,
    ) -> _LeapfrogState:
        del args
        y0_tree = validate_inexact_tree(y0, name="y0")
        t0_c, _, _ = _resolve_step_clock(t0, t1, ctx.precision)
        return _LeapfrogState(
            y_prev=tree_zeros_like(y0_tree),
            dt_prev=jnp.asarray(0.0, dtype=t0_c.dtype),
            initialized=jnp.asarray(False, dtype=jnp.bool_),
        )

    def step(
        self,
        ctx: TemporalStepContext,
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
    ) -> SolverStepOutcome:
        del right_at_end, dense
        if ctx.drift is None:
            raise ValueError("LeapfrogMidpoint requires ctx.drift.")
        y0_tree = validate_inexact_tree(y0, name="y0")
        prec = ctx.precision
        t0_c, _, dt_c = _resolve_step_clock(t0, t1, prec)
        r_start, _ = _resolve_sides(right_at_start, None)
        drift = ctx.drift
        y0_acc = _apply_precision(prec.accumulation, y0_tree)

        f0 = _eval_drift_res(
            drift, t0_c, _stage_cast(y0_tree, y0_tree, prec), args, prec, r_start
        )
        f0_acc = _apply_precision(prec.accumulation, f0)

        def startup_step(_: None) -> PyTree[Array]:
            half = jnp.asarray(0.5, dtype=t0_c.dtype)
            y_mid = _stage_cast(
                _tree_add_scaled_scalar(y0_acc, f0_acc, half * dt_c), y0_tree, prec
            )
            f_mid = _eval_drift_res(
                drift,
                t0_c + half * dt_c,
                y_mid,
                args,
                prec,
                jnp.asarray(True, dtype=jnp.bool_),
            )
            return _tree_add_scaled_scalar(
                y0_acc, _apply_precision(prec.accumulation, f_mid), dt_c
            )

        if isinstance(solver_state, _LeapfrogState):
            zero = jnp.asarray(0.0, dtype=t0_c.dtype)
            has_prev = (
                solver_state.initialized
                & (~jnp.asarray(made_jump, dtype=jnp.bool_))
                & (solver_state.dt_prev != zero)
            )
            safe_prev_dt = jnp.where(has_prev, solver_state.dt_prev, jnp.ones_like(dt_c))
            ratio = dt_c / safe_prev_dt
            use_leapfrog = has_prev & (
                jnp.abs(ratio) <= jnp.asarray(1.5, dtype=t0_c.dtype)
            )
            y_prev_acc = _apply_precision(prec.accumulation, solver_state.y_prev)

            def leapfrog_step(_: None) -> PyTree[Array]:
                one = jnp.asarray(1.0, dtype=t0_c.dtype)
                r2 = ratio * ratio
                base = tree_add(
                    _tree_scale_scalar(y0_acc, one - r2),
                    _tree_scale_scalar(y_prev_acc, r2),
                )
                return _tree_add_scaled_scalar(base, f0_acc, dt_c * (one + ratio))

            y1_acc = jax.lax.cond(
                unvmap_all(use_leapfrog),
                leapfrog_step,
                lambda _: tree_where(
                    use_leapfrog, leapfrog_step(None), startup_step(None)
                ),
                None,
            )
        else:
            y1_acc = startup_step(None)

        y1 = _cast_like_template(y1_acc, y0_tree)
        next_state = _LeapfrogState(
            y_prev=y0_tree,
            dt_prev=dt_c,
            initialized=jnp.asarray(True, dtype=jnp.bool_),
        )
        zero_i32 = jnp.int32(0)
        return SolverStepOutcome(
            y1=y1,
            y_error=None,
            dense_info=(y0_tree, y1),
            solver_state=next_state,
            status=_check_finite_status(y1, None),
            nonlinear_iterations=zero_i32,
            linear_iterations=zero_i32,
        )

    def dense_info_spec(self, y0: PyTree[Any], /) -> Any:
        return _linear_dense_spec(y0)


# ---------------------------------------------------------------------------
# Concrete Stochastic RK Solvers
# ---------------------------------------------------------------------------


def _require_diffusion(ctx: TemporalStepContext, name: str, /) -> DiffusionApply:
    if ctx.diffusion_apply is None:
        raise ValueError(f"{name} requires ctx.diffusion_apply.")
    return ctx.diffusion_apply


def _milstein_ito_trace_correction(
    diffusion_apply: DiffusionApply,
    t0: Array,
    y0: PyTree[Array],
    args: Any,
    dW: Array,
    /,
) -> PyTree[Array]:
    """Matrix-free exact ``sum_j (D_y g_j) g_j`` via ``jax.lax.scan`` + ``jax.jvp``."""
    noise_size = prod(dW.shape) if dW.shape else 1
    noise_shape = dW.shape
    dw_dtype = dW.dtype
    idx_grid = jnp.arange(noise_size, dtype=jnp.int32)

    def single_basis_jvp(
        acc: PyTree[Array], basis_idx: Array
    ) -> tuple[PyTree[Array], None]:
        e_j = (idx_grid == basis_idx).astype(dw_dtype).reshape(noise_shape)
        g_j = diffusion_apply(t0, y0, args, e_j)
        _, jvp_j = jax.jvp(lambda y: diffusion_apply(t0, y, args, e_j), (y0,), (g_j,))
        return tree_add(acc, jvp_j), None

    trace_sum, _ = jax.lax.scan(single_basis_jvp, tree_zeros_like(y0), idx_grid)
    return trace_sum


def _run_milstein_step(
    *,
    is_ito: bool,
    name: str,
    ctx: TemporalStepContext,
    t0: Array,
    t1: Array,
    y0: PyTree[Any],
    args: Any,
    right_at_start: Array | None,
) -> SolverStepOutcome:
    y0_tree = validate_inexact_tree(y0, name="y0")
    prec = ctx.precision
    t0_c, t1_c, dt_c = _resolve_step_clock(t0, t1, prec)
    r_start, _ = _resolve_sides(right_at_start, None)
    diffusion = _require_diffusion(ctx, name)
    dW = _sample_brownian(ctx, t0_c, t1_c, require_levy="brownian").W

    y0_stage = _stage_cast(y0_tree, y0_tree, prec)
    y0_acc = _apply_precision(prec.accumulation, y0_tree)
    inc = tree_zeros_like(y0_acc)
    if ctx.drift is not None:
        f0 = _eval_drift_res(ctx.drift, t0_c, y0_stage, args, prec, r_start)
        inc = tree_add(
            inc, _tree_scale_scalar(_apply_precision(prec.accumulation, f0), dt_c)
        )

    g_dw = diffusion(t0_c, y0_stage, args, dW)
    _, corr_quad = jax.jvp(lambda y: diffusion(t0_c, y, args, dW), (y0_stage,), (g_dw,))
    half = jnp.asarray(0.5, dtype=t0_c.dtype)
    corr_acc = _apply_precision(prec.accumulation, corr_quad)
    if is_ito:
        trace_corr = _milstein_ito_trace_correction(diffusion, t0_c, y0_stage, args, dW)
        trace_acc = _tree_scale_scalar(
            _apply_precision(prec.accumulation, trace_corr), dt_c
        )
        corr_acc = tree_subtract(corr_acc, trace_acc)

    inc = tree_add(inc, _apply_precision(prec.accumulation, g_dw))
    inc = tree_add(inc, _tree_scale_scalar(corr_acc, half))
    y1 = _cast_like_template(tree_add(y0_acc, inc), y0_tree)
    zero_i32 = jnp.int32(0)
    return SolverStepOutcome(
        y1=y1,
        y_error=None,
        dense_info=(y0_tree, y1),
        solver_state=None,
        status=_check_finite_status(y1, None),
        nonlinear_iterations=zero_i32,
        linear_iterations=zero_i32,
    )


def _run_additive_strong15_step(
    *,
    c2: float,
    b1: float,
    b2: float,
    a1_w: float,
    g1_h: float,
    a2_w: float,
    g2_h: float,
    name: str,
    ctx: TemporalStepContext,
    t0: Array,
    t1: Array,
    y0: PyTree[Any],
    args: Any,
    right_at_start: Array | None,
    right_at_end: Array | None,
) -> SolverStepOutcome:
    """Two-stage strong-order-1.5, weak-order-2 additive-noise SRK engine using ``(W, H)``."""
    y0_tree = validate_inexact_tree(y0, name="y0")
    prec = ctx.precision
    t0_c, t1_c, dt_c = _resolve_step_clock(t0, t1, prec)
    r_start, r_end = _resolve_sides(right_at_start, right_at_end)
    diffusion = _require_diffusion(ctx, name)
    inc_levy = _sample_brownian(ctx, t0_c, t1_c, require_levy="space_time")
    if not isinstance(inc_levy, (SpaceTimeLevyArea, SpaceTimeTimeLevyArea)):
        raise RuntimeError("Expected SpaceTimeLevyArea increment.")
    w_inc = inc_levy.W
    h_inc = inc_levy.H
    half_w = jnp.asarray(0.5, dtype=w_inc.dtype) * w_inc
    w_plus = half_w + h_inc
    w_minus = half_w - h_inc

    y0_stage = _stage_cast(y0_tree, y0_tree, prec)
    y0_acc = _apply_precision(prec.accumulation, y0_tree)

    g_t0_plus = _apply_precision(
        prec.accumulation, diffusion(t0_c, y0_stage, args, w_plus)
    )
    g_t1_minus = _apply_precision(
        prec.accumulation, diffusion(t1_c, y0_stage, args, w_minus)
    )
    diff_total = tree_add(g_t0_plus, g_t1_minus)

    if ctx.drift is None:
        y1 = _cast_like_template(tree_add(y0_acc, diff_total), y0_tree)
    else:
        drift = ctx.drift
        if a1_w == 0.0 and g1_h == 0.0:
            y_stage1 = y0_stage
        else:
            shift1 = (
                jnp.asarray(a1_w, dtype=w_inc.dtype) * w_inc
                + jnp.asarray(g1_h, dtype=h_inc.dtype) * h_inc
            )
            g_shift1 = _apply_precision(
                prec.accumulation, diffusion(t0_c, y0_stage, args, shift1)
            )
            y_stage1 = _stage_cast(tree_add(y0_acc, g_shift1), y0_tree, prec)
        f1 = _eval_drift_res(drift, t0_c, y_stage1, args, prec, r_start)
        f1_acc = _apply_precision(prec.accumulation, f1)

        shift2 = (
            jnp.asarray(a2_w, dtype=w_inc.dtype) * w_inc
            + jnp.asarray(g2_h, dtype=h_inc.dtype) * h_inc
        )
        g_shift2 = _apply_precision(
            prec.accumulation, diffusion(t0_c, y0_stage, args, shift2)
        )
        c2_arr = jnp.asarray(c2, dtype=t0_c.dtype)
        y_stage2_acc = tree_add(
            _tree_add_scaled_scalar(y0_acc, f1_acc, c2_arr * dt_c), g_shift2
        )
        y_stage2 = _stage_cast(y_stage2_acc, y0_tree, prec)
        f2 = _eval_drift_res(
            drift,
            t0_c + c2_arr * dt_c,
            y_stage2,
            args,
            prec,
            _stage_side(c2_arr, r_start, r_end),
        )
        f2_acc = _apply_precision(prec.accumulation, f2)
        drift_total = tree_add(
            _tree_scale_scalar(f1_acc, jnp.asarray(b1, dtype=t0_c.dtype) * dt_c),
            _tree_scale_scalar(f2_acc, jnp.asarray(b2, dtype=t0_c.dtype) * dt_c),
        )
        y1 = _cast_like_template(
            tree_add(y0_acc, tree_add(drift_total, diff_total)), y0_tree
        )

    zero_i32 = jnp.int32(0)
    return SolverStepOutcome(
        y1=y1,
        y_error=None,
        dense_info=(y0_tree, y1),
        solver_state=None,
        status=_check_finite_status(y1, None),
        nonlinear_iterations=zero_i32,
        linear_iterations=zero_i32,
    )


@final
class EulerHeun(AbstractStochasticTemporalSolver):
    """Stratonovich Euler-Heun solver with strong order 0.5 for general noise."""

    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        LocalLinearInterpolation
    )
    ito: ClassVar[bool] = False
    stratonovich: ClassVar[bool] = True
    minimal_levy_area: ClassVar[LevyAreaKind] = "brownian"

    capabilities: TemporalMethodCapabilities = eqx.field(static=True)
    solver_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.capabilities = _native_capabilities(
            "EulerHeun",
            "stochastic-rk",
            ("sde",),
            1,
            dense_order=1,
            adaptive=False,
            stage_abscissae=(0.0,),
            strong_orders=(("general", 0.5),),
            noise_requirement="general",
        )
        self.solver_id = "solver:native:EulerHeun"

    def init(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        /,
    ) -> None:
        del ctx, t0, t1, y0, args
        return None

    def step(
        self,
        ctx: TemporalStepContext,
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
    ) -> SolverStepOutcome:
        del solver_state, made_jump, right_at_end, dense
        y0_tree = validate_inexact_tree(y0, name="y0")
        prec = ctx.precision
        t0_c, t1_c, dt_c = _resolve_step_clock(t0, t1, prec)
        r_start, _ = _resolve_sides(right_at_start, None)
        diffusion = _require_diffusion(ctx, "EulerHeun")
        dW = _sample_brownian(ctx, t0_c, t1_c, require_levy="brownian").W

        y0_stage = _stage_cast(y0_tree, y0_tree, prec)
        y0_acc = _apply_precision(prec.accumulation, y0_tree)
        g0 = _apply_precision(prec.accumulation, diffusion(t0_c, y0_stage, args, dW))
        y_bar = _stage_cast(tree_add(y0_acc, g0), y0_tree, prec)
        g1 = _apply_precision(prec.accumulation, diffusion(t0_c, y_bar, args, dW))
        half = jnp.asarray(0.5, dtype=t0_c.dtype)
        inc = _tree_scale_scalar(tree_add(g0, g1), half)
        if ctx.drift is not None:
            f0 = _eval_drift_res(ctx.drift, t0_c, y0_stage, args, prec, r_start)
            inc = tree_add(
                inc, _tree_scale_scalar(_apply_precision(prec.accumulation, f0), dt_c)
            )
        y1 = _cast_like_template(tree_add(y0_acc, inc), y0_tree)
        zero_i32 = jnp.int32(0)
        return SolverStepOutcome(
            y1=y1,
            y_error=None,
            dense_info=(y0_tree, y1),
            solver_state=None,
            status=_check_finite_status(y1, None),
            nonlinear_iterations=zero_i32,
            linear_iterations=zero_i32,
        )

    def dense_info_spec(self, y0: PyTree[Any], /) -> Any:
        return _linear_dense_spec(y0)


@final
class ItoMilstein(AbstractStochasticTemporalSolver):
    """Matrix-free JVP Itô Milstein solver (strong order 1.0 for commutative noise)."""

    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        LocalLinearInterpolation
    )
    ito: ClassVar[bool] = True
    stratonovich: ClassVar[bool] = False
    minimal_levy_area: ClassVar[LevyAreaKind] = "brownian"

    capabilities: TemporalMethodCapabilities = eqx.field(static=True)
    solver_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.capabilities = _native_capabilities(
            "ItoMilstein",
            "stochastic-rk",
            ("sde",),
            1,
            dense_order=1,
            adaptive=False,
            stage_abscissae=(0.0,),
            strong_orders=(("additive", 1.0), ("commutative", 1.0)),
            noise_requirement="commutative",
        )
        self.solver_id = "solver:native:ItoMilstein"

    def init(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        /,
    ) -> None:
        del ctx, t0, t1, y0, args
        return None

    def step(
        self,
        ctx: TemporalStepContext,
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
    ) -> SolverStepOutcome:
        del solver_state, made_jump, right_at_end, dense
        return _run_milstein_step(
            is_ito=True,
            name="ItoMilstein",
            ctx=ctx,
            t0=t0,
            t1=t1,
            y0=y0,
            args=args,
            right_at_start=right_at_start,
        )

    def dense_info_spec(self, y0: PyTree[Any], /) -> Any:
        return _linear_dense_spec(y0)


@final
class StratonovichMilstein(AbstractStochasticTemporalSolver):
    """Matrix-free JVP Stratonovich Milstein solver (strong order 1.0 commutative)."""

    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        LocalLinearInterpolation
    )
    ito: ClassVar[bool] = False
    stratonovich: ClassVar[bool] = True
    minimal_levy_area: ClassVar[LevyAreaKind] = "brownian"

    capabilities: TemporalMethodCapabilities = eqx.field(static=True)
    solver_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.capabilities = _native_capabilities(
            "StratonovichMilstein",
            "stochastic-rk",
            ("sde",),
            1,
            dense_order=1,
            adaptive=False,
            stage_abscissae=(0.0,),
            strong_orders=(("additive", 1.0), ("commutative", 1.0)),
            noise_requirement="commutative",
        )
        self.solver_id = "solver:native:StratonovichMilstein"

    def init(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        /,
    ) -> None:
        del ctx, t0, t1, y0, args
        return None

    def step(
        self,
        ctx: TemporalStepContext,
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
    ) -> SolverStepOutcome:
        del solver_state, made_jump, right_at_end, dense
        return _run_milstein_step(
            is_ito=False,
            name="StratonovichMilstein",
            ctx=ctx,
            t0=t0,
            t1=t1,
            y0=y0,
            args=args,
            right_at_start=right_at_start,
        )

    def dense_info_spec(self, y0: PyTree[Any], /) -> Any:
        return _linear_dense_spec(y0)


@final
class SRA1(AbstractStochasticTemporalSolver):
    """Rößler SRA1 additive-noise SRK solver (strong order 1.5 using ``SpaceTimeLevyArea``)."""

    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        LocalLinearInterpolation
    )
    ito: ClassVar[bool] = True
    stratonovich: ClassVar[bool] = True
    minimal_levy_area: ClassVar[LevyAreaKind] = "space_time"

    capabilities: TemporalMethodCapabilities = eqx.field(static=True)
    solver_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.capabilities = _native_capabilities(
            "SRA1",
            "stochastic-rk",
            ("sde",),
            2,
            dense_order=1,
            adaptive=False,
            stage_abscissae=(0.0, 0.75),
            strong_orders=(("additive", 1.5),),
            noise_requirement="additive",
            levy_area="space_time",
        )
        self.solver_id = "solver:native:SRA1"

    def init(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        /,
    ) -> None:
        del ctx, t0, t1, y0, args
        return None

    def step(
        self,
        ctx: TemporalStepContext,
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
    ) -> SolverStepOutcome:
        del solver_state, made_jump, dense
        # Rößler (2010) SRA1: c2=3/4, b=(1/3, 2/3), stage2 shift = 3/2 * (W/2 + H).
        return _run_additive_strong15_step(
            c2=0.75,
            b1=1.0 / 3.0,
            b2=2.0 / 3.0,
            a1_w=0.0,
            g1_h=0.0,
            a2_w=0.75,
            g2_h=1.5,
            name="SRA1",
            ctx=ctx,
            t0=t0,
            t1=t1,
            y0=y0,
            args=args,
            right_at_start=right_at_start,
            right_at_end=right_at_end,
        )

    def dense_info_spec(self, y0: PyTree[Any], /) -> Any:
        return _linear_dense_spec(y0)


@final
class ShARK(AbstractStochasticTemporalSolver):
    """Shifted additive-noise RK solver (strong order 1.5, weak order 2 via ``SpaceTimeLevyArea``)."""

    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        LocalLinearInterpolation
    )
    ito: ClassVar[bool] = True
    stratonovich: ClassVar[bool] = True
    minimal_levy_area: ClassVar[LevyAreaKind] = "space_time"

    capabilities: TemporalMethodCapabilities = eqx.field(static=True)
    solver_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.capabilities = _native_capabilities(
            "ShARK",
            "stochastic-rk",
            ("sde",),
            2,
            dense_order=1,
            adaptive=False,
            stage_abscissae=(0.0, 5.0 / 6.0),
            strong_orders=(("additive", 1.5),),
            noise_requirement="additive",
            levy_area="space_time",
        )
        self.solver_id = "solver:native:ShARK"

    def init(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        /,
    ) -> None:
        del ctx, t0, t1, y0, args
        return None

    def step(
        self,
        ctx: TemporalStepContext,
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
    ) -> SolverStepOutcome:
        del solver_state, made_jump, dense
        # Shifted Additive RK: stage1 shifted by H, stage2 at c2=5/6 shifted by (5/6)W + H,
        # weights (2/5, 3/5) matching strong 1.5, WH projection, and weak order 2 (5/12 + 1/12 = 1/2).
        return _run_additive_strong15_step(
            c2=5.0 / 6.0,
            b1=0.4,
            b2=0.6,
            a1_w=0.0,
            g1_h=1.0,
            a2_w=5.0 / 6.0,
            g2_h=1.0,
            name="ShARK",
            ctx=ctx,
            t0=t0,
            t1=t1,
            y0=y0,
            args=args,
            right_at_start=right_at_start,
            right_at_end=right_at_end,
        )

    def dense_info_spec(self, y0: PyTree[Any], /) -> Any:
        return _linear_dense_spec(y0)


__all__ = [
    "AbstractAdaptiveTemporalSolver",
    "AbstractImplicitTemporalSolver",
    "AbstractPartitionedTemporalSolver",
    "AbstractRungeKuttaSolver",
    "AbstractStochasticTemporalSolver",
    "AbstractTemporalSolver",
    "Bosh3",
    "Dopri5",
    "Dopri8",
    "Euler",
    "EulerHeun",
    "ExplicitMidpoint",
    "Heun",
    "ImplicitEuler",
    "ItoMilstein",
    "KenCarp3",
    "KenCarp4",
    "KenCarp5",
    "Kvaerno3",
    "Kvaerno4",
    "Kvaerno5",
    "LeapfrogMidpoint",
    "Ralston",
    "ReversibleHeun",
    "SRA1",
    "SemiImplicitEuler",
    "SeparableHamiltonianProtocol",
    "ShARK",
    "SideAwareVectorField",
    "Sil3",
    "SolverStepOutcome",
    "StratonovichMilstein",
    "TemporalStepContext",
    "Tsit5",
    "build_wiener_diffusion_apply",
    "evaluate_vector_field",
]
