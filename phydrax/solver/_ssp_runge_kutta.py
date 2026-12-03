#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Native Strong-Stability-Preserving Runge-Kutta (SSPRK) temporal solvers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from phydrax.typing import PyTree

from .._numerics._ssp_runge_kutta import ssprk33_step, ssprk54_step
from .._temporal_precision import TemporalPrecisionPolicy
from .._tree_math import tree_add, tree_allfinite, validate_inexact_tree
from ._temporal_interpolation import AbstractLocalInterpolation, LocalLinearInterpolation
from ._temporal_method import TemporalMethodCapabilities
from ._temporal_solvers import (
    AbstractTemporalSolver,
    evaluate_vector_field,
    SolverStepOutcome,
    TemporalStepContext,
)
from ._temporal_status import temporal_status_array, TemporalStatus


_DEFAULT_PRECISION_ID: str = TemporalPrecisionPolicy().policy_id


def _scalar_for_leaf(scalar: Array, leaf: Array, /) -> Array:
    real_dtype = np.empty((), dtype=jnp.dtype(leaf.dtype)).real.dtype
    return scalar.astype(real_dtype).astype(leaf.dtype)


def _tree_stage(
    tree: PyTree[Array], precision: TemporalPrecisionPolicy, /
) -> PyTree[Array]:
    return jax.tree.map(precision.stage, tree)


def _tree_acc(
    tree: PyTree[Array], precision: TemporalPrecisionPolicy, /
) -> PyTree[Array]:
    return jax.tree.map(precision.accumulation, tree)


def _tree_scale(tree: PyTree[Array], scale: Array, /) -> PyTree[Array]:
    return jax.tree.map(lambda leaf: _scalar_for_leaf(scale, leaf) * leaf, tree)


def _tree_cast_like(tree: PyTree[Array], template: PyTree[Array], /) -> PyTree[Array]:
    return jax.tree.map(
        lambda val, ref: jnp.asarray(val, dtype=ref.dtype), tree, template
    )


def _ssprk33_tree_step(
    vf: Callable[[Array, PyTree[Array], Any], PyTree[Array]],
    t0: Array,
    y0: PyTree[Array],
    dt: Array,
    args: Any,
    precision: TemporalPrecisionPolicy,
    /,
) -> PyTree[Array]:
    """Advance one Shu--Osher SSPRK(3,3) step on an arbitrary inexact PyTree."""
    y0_s = _tree_stage(y0, precision)
    y0_a = _tree_acc(y0_s, precision)
    c_three_quarter = jnp.asarray(0.75, dtype=t0.dtype)
    c_quarter = jnp.asarray(0.25, dtype=t0.dtype)
    c_half = jnp.asarray(0.5, dtype=t0.dtype)
    c_third = jnp.asarray(1.0 / 3.0, dtype=t0.dtype)
    c_two_thirds = jnp.asarray(2.0 / 3.0, dtype=t0.dtype)

    f0 = _tree_stage(vf(t0, y0_s, args), precision)
    y1_s = _tree_stage(
        tree_add(y0_a, _tree_acc(_tree_scale(f0, dt), precision)), precision
    )

    f1 = _tree_stage(vf(t0 + dt, y1_s, args), precision)
    inc2 = _tree_acc(tree_add(y1_s, _tree_scale(f1, dt)), precision)
    y2_s = _tree_stage(
        tree_add(_tree_scale(y0_a, c_three_quarter), _tree_scale(inc2, c_quarter)),
        precision,
    )

    f2 = _tree_stage(vf(t0 + c_half * dt, y2_s, args), precision)
    inc3 = _tree_acc(tree_add(y2_s, _tree_scale(f2, dt)), precision)
    y3_s = _tree_stage(
        tree_add(_tree_scale(y0_a, c_third), _tree_scale(inc3, c_two_thirds)),
        precision,
    )
    return _tree_cast_like(y3_s, y0)


def _ssprk54_tree_step(
    vf: Callable[[Array, PyTree[Array], Any], PyTree[Array]],
    t0: Array,
    y0: PyTree[Array],
    dt: Array,
    args: Any,
    precision: TemporalPrecisionPolicy,
    /,
) -> PyTree[Array]:
    """Advance one optimal Spiteri--Ruuth SSPRK(5,4) step on an arbitrary inexact PyTree."""
    y0_s = _tree_stage(y0, precision)
    y0_a = _tree_acc(y0_s, precision)
    td = t0.dtype

    def coef(val: float) -> Array:
        return jnp.asarray(val, dtype=td)

    f0 = _tree_stage(vf(t0, y0_s, args), precision)
    y1_s = _tree_stage(
        tree_add(
            y0_a, _tree_acc(_tree_scale(f0, coef(0.391752226571890) * dt), precision)
        ),
        precision,
    )

    f1 = _tree_stage(vf(t0 + coef(0.391752226571890) * dt, y1_s, args), precision)
    y2_s = _tree_stage(
        tree_add(
            tree_add(
                _tree_acc(_tree_scale(y0_s, coef(0.444370493651235)), precision),
                _tree_acc(_tree_scale(y1_s, coef(0.555629506348765)), precision),
            ),
            _tree_acc(_tree_scale(f1, coef(0.368410593050371) * dt), precision),
        ),
        precision,
    )

    f2 = _tree_stage(vf(t0 + coef(0.586079689311540) * dt, y2_s, args), precision)
    y3_s = _tree_stage(
        tree_add(
            tree_add(
                _tree_acc(_tree_scale(y0_s, coef(0.620101851488403)), precision),
                _tree_acc(_tree_scale(y2_s, coef(0.379898148511597)), precision),
            ),
            _tree_acc(_tree_scale(f2, coef(0.251891774271694) * dt), precision),
        ),
        precision,
    )

    f3 = _tree_stage(vf(t0 + coef(0.474542363026870) * dt, y3_s, args), precision)
    y4_s = _tree_stage(
        tree_add(
            tree_add(
                _tree_acc(_tree_scale(y0_s, coef(0.178079954393132)), precision),
                _tree_acc(_tree_scale(y3_s, coef(0.821920045606868)), precision),
            ),
            _tree_acc(_tree_scale(f3, coef(0.544974750228521) * dt), precision),
        ),
        precision,
    )

    f4 = _tree_stage(vf(t0 + coef(0.935010631009240) * dt, y4_s, args), precision)
    y5_s = _tree_stage(
        tree_add(
            tree_add(
                tree_add(
                    _tree_acc(_tree_scale(y2_s, coef(0.517231671970585)), precision),
                    _tree_acc(_tree_scale(y3_s, coef(0.096059710526147)), precision),
                ),
                _tree_acc(_tree_scale(f3, coef(0.063692468666290) * dt), precision),
            ),
            tree_add(
                _tree_acc(_tree_scale(y4_s, coef(0.386708617503269)), precision),
                _tree_acc(_tree_scale(f4, coef(0.226007483236906) * dt), precision),
            ),
        ),
        precision,
    )
    return _tree_cast_like(y5_s, y0)


def _effective_precision(
    solver_precision: TemporalPrecisionPolicy,
    ctx_precision: TemporalPrecisionPolicy,
    /,
) -> TemporalPrecisionPolicy:
    if solver_precision.policy_id == _DEFAULT_PRECISION_ID:
        return ctx_precision
    return solver_precision


def _ssprk_dense_spec(y0: PyTree[Any], /) -> tuple[PyTree[Any], PyTree[Any]]:
    spec = jax.tree.map(
        lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype),
        validate_inexact_tree(y0, name="y0"),
    )
    return (spec, spec)


def _run_ssprk_step(
    stepper: Callable[
        [
            Callable[[Array, PyTree[Array], Any], PyTree[Array]],
            Array,
            PyTree[Array],
            Array,
            Any,
            TemporalPrecisionPolicy,
        ],
        PyTree[Array],
    ],
    solver_precision: TemporalPrecisionPolicy,
    ctx: TemporalStepContext,
    t0: Array,
    t1: Array,
    y0: PyTree[Any],
    args: Any,
    right_at_start: Array | None,
    /,
) -> SolverStepOutcome:
    if ctx.drift is None:
        raise ValueError("SSPRK solver requires ctx.drift.")
    prec = _effective_precision(solver_precision, ctx.precision)
    y0_tree = validate_inexact_tree(y0, name="y0")
    prec.validate_state(y0_tree)
    t0_c = prec.coefficient(jnp.asarray(t0))
    if not jnp.issubdtype(t0_c.dtype, jnp.floating):
        t0_c = t0_c.astype(jnp.float64)
    t1_c = prec.coefficient(jnp.asarray(t1, dtype=t0_c.dtype))
    r_start = (
        jnp.asarray(True, dtype=jnp.bool_)
        if right_at_start is None
        else jnp.asarray(right_at_start, dtype=jnp.bool_)
    )
    drift = ctx.drift

    def vf(time: Array, state: PyTree[Array], vf_args: Any) -> PyTree[Array]:
        side = jnp.where(time == t0_c, r_start, jnp.asarray(True, dtype=jnp.bool_))
        return validate_inexact_tree(
            evaluate_vector_field(drift, time, state, vf_args, right=side),
            name="drift",
        )

    y1 = stepper(vf, t0_c, y0_tree, t1_c - t0_c, args, prec)
    status = jnp.where(
        tree_allfinite(y1),
        temporal_status_array(TemporalStatus.SUCCESS),
        temporal_status_array(TemporalStatus.NONFINITE_STATE),
    )
    zero = jnp.int32(0)
    return SolverStepOutcome(
        y1=y1,
        y_error=None,
        dense_info=(y0_tree, y1),
        solver_state=None,
        status=status,
        nonlinear_iterations=zero,
        linear_iterations=zero,
    )


@final
class SSPRK33(AbstractTemporalSolver):
    """Three-stage, third-order strong-stability-preserving Runge--Kutta method."""

    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        LocalLinearInterpolation
    )
    capabilities: TemporalMethodCapabilities = eqx.field(static=True)
    precision: TemporalPrecisionPolicy
    solver_id: str = eqx.field(static=True)

    def __init__(self, *, precision: TemporalPrecisionPolicy | None = None) -> None:
        precision_ = TemporalPrecisionPolicy() if precision is None else precision
        if not isinstance(precision_, TemporalPrecisionPolicy):
            raise TypeError("precision must be a TemporalPrecisionPolicy or None.")
        self.precision = precision_
        self.solver_id = "temporal:ssprk:3:3"
        self.capabilities = TemporalMethodCapabilities(
            equation_forms=("explicit-ode",),
            method_class="ssp-rk",
            order=3,
            dense_order=1,
            adaptive=False,
            stage_abscissae=(0.0, 1.0, 0.5),
            causal_stage_extent=1.0,
            ssp_coefficient=1.0,
            verified=True,
            method_id=self.solver_id,
        )

    def init(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        /,
    ) -> None:
        del t0, t1, args
        _effective_precision(self.precision, ctx.precision).validate_state(y0)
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
        return _run_ssprk_step(
            _ssprk33_tree_step, self.precision, ctx, t0, t1, y0, args, right_at_start
        )

    def dense_info_spec(self, y0: PyTree[Any], /) -> Any:
        return _ssprk_dense_spec(y0)


@final
class SSPRK54(AbstractTemporalSolver):
    """Five-stage, fourth-order optimal SSP Runge--Kutta method."""

    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        LocalLinearInterpolation
    )
    capabilities: TemporalMethodCapabilities = eqx.field(static=True)
    precision: TemporalPrecisionPolicy
    solver_id: str = eqx.field(static=True)

    def __init__(self, *, precision: TemporalPrecisionPolicy | None = None) -> None:
        precision_ = TemporalPrecisionPolicy() if precision is None else precision
        if not isinstance(precision_, TemporalPrecisionPolicy):
            raise TypeError("precision must be a TemporalPrecisionPolicy or None.")
        self.precision = precision_
        self.solver_id = "temporal:ssprk:5:4"
        self.capabilities = TemporalMethodCapabilities(
            equation_forms=("explicit-ode",),
            method_class="ssp-rk",
            order=4,
            dense_order=1,
            adaptive=False,
            stage_abscissae=(
                0.0,
                0.391752226571890,
                0.586079689311540,
                0.474542363026870,
                0.935010631009240,
            ),
            causal_stage_extent=1.0,
            ssp_coefficient=1.50818004975927,
            verified=True,
            method_id=self.solver_id,
        )

    def init(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        /,
    ) -> None:
        del t0, t1, args
        _effective_precision(self.precision, ctx.precision).validate_state(y0)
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
        return _run_ssprk_step(
            _ssprk54_tree_step, self.precision, ctx, t0, t1, y0, args, right_at_start
        )

    def dense_info_spec(self, y0: PyTree[Any], /) -> Any:
        return _ssprk_dense_spec(y0)


__all__ = ["SSPRK33", "SSPRK54", "ssprk33_step", "ssprk54_step"]
