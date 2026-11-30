#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Alternative iterations for the operator-valued cone program.

Every method consumes only response actions ``W p`` of the program, iterates
in the congruently scaled variables of its block layout, and hands its
candidate to the common physical certificate of :mod:`._cone`.  Loops are
bounded JAX loops without host decisions.
"""

from __future__ import annotations

from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

import phydrax.linalg as la

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import ConvertibleToArray, parse
from ._cone import (
    _certify,
    build_contact_cone_result,
    component_scales,
    ContactBlockLaw,
    ContactConeProgram,
    ContactConeResult,
    project_contact_blocks,
)


type SAPRestartMode = Literal["none", "gradient-adaptive", "cosine-damped"]


@final
class SAPContactSolverPlan(StrictModule, NonTrainableState):
    """Accelerated projected gradient with descent-lemma backtracking."""

    maximum_iterations: int = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    acceleration: bool = eqx.field(static=True)
    maximum_step_reductions: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    restart: SAPRestartMode = eqx.field(static=True)

    def __init__(
        self,
        *,
        maximum_iterations: int = 300,
        tolerance: float = 1.0e-10,
        acceleration: bool = True,
        maximum_step_reductions: int = 64,
        restart: SAPRestartMode = "none",
    ) -> None:
        iterations = int(maximum_iterations)
        tolerance_ = float(tolerance)
        reductions = int(maximum_step_reductions)
        restart_ = parse(restart, SAPRestartMode, "restart")
        if iterations <= 0 or tolerance_ <= 0.0 or reductions < 0:
            raise ValueError("SAP solver controls are invalid.")
        self.maximum_iterations = iterations
        self.tolerance = tolerance_
        self.acceleration = bool(acceleration)
        self.maximum_step_reductions = reductions
        self.restart = restart_
        self.plan_id = canonical_fingerprint(
            {
                "kind": "sap-contact-solver-plan",
                "maximum_iterations": iterations,
                "tolerance": tolerance_.hex(),
                "acceleration": bool(acceleration),
                "maximum_step_reductions": reductions,
                "restart": restart_,
                "step": "descent-lemma-backtracking",
            }
        )

    @property
    def absolute_tolerance(self) -> float:
        return self.tolerance

    @property
    def relative_tolerance(self) -> float:
        return 0.0

    @property
    def relaxation(self) -> float:
        return 1.0


class SemismoothContactSolverPlan(StrictModule, NonTrainableState):
    """Semismooth Newton on the natural map with matrix-free GMRES directions.

    ``regularization`` shifts the generalized Jacobian, ``J + r I``; the
    direction is accepted only through a strict natural-residual decrease.
    """

    maximum_iterations: int = eqx.field(static=True)
    maximum_linear_iterations: int = eqx.field(static=True)
    maximum_line_search: int = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    regularization: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        maximum_iterations: int = 50,
        maximum_linear_iterations: int = 200,
        maximum_line_search: int = 20,
        tolerance: float = 1.0e-10,
        regularization: float = 1.0e-10,
    ) -> None:
        nonlinear = int(maximum_iterations)
        linear = int(maximum_linear_iterations)
        line_search = int(maximum_line_search)
        tolerance_ = float(tolerance)
        regularization_ = float(regularization)
        if (
            nonlinear <= 0
            or linear <= 0
            or line_search <= 0
            or tolerance_ <= 0.0
            or regularization_ < 0.0
        ):
            raise ValueError("Semismooth contact solver controls are invalid.")
        self.maximum_iterations = nonlinear
        self.maximum_linear_iterations = linear
        self.maximum_line_search = line_search
        self.tolerance = tolerance_
        self.regularization = regularization_
        self.plan_id = canonical_fingerprint(
            {
                "kind": "semismooth-contact-solver-plan",
                "maximum_iterations": nonlinear,
                "maximum_linear_iterations": linear,
                "maximum_line_search": line_search,
                "tolerance": tolerance_.hex(),
                "regularization": regularization_.hex(),
                "linear": "gmres",
            }
        )

    @property
    def absolute_tolerance(self) -> float:
        return self.tolerance

    @property
    def relative_tolerance(self) -> float:
        return 0.0

    @property
    def relaxation(self) -> float:
        return 1.0


class PrimalDualContactSolverPlan(StrictModule, NonTrainableState):
    """Log-barrier interior iteration with matrix-free conjugate-gradient steps."""

    outer_iterations: int = eqx.field(static=True)
    inner_iterations: int = eqx.field(static=True)
    maximum_linear_iterations: int = eqx.field(static=True)
    maximum_line_search: int = eqx.field(static=True)
    initial_barrier: float = eqx.field(static=True)
    barrier_reduction: float = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    regularization: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        outer_iterations: int = 8,
        inner_iterations: int = 20,
        maximum_linear_iterations: int = 200,
        maximum_line_search: int = 30,
        initial_barrier: float = 1.0e-2,
        barrier_reduction: float = 0.2,
        tolerance: float = 1.0e-10,
        regularization: float = 1.0e-10,
    ) -> None:
        outer = int(outer_iterations)
        inner = int(inner_iterations)
        linear = int(maximum_linear_iterations)
        line_search = int(maximum_line_search)
        barrier = float(initial_barrier)
        reduction = float(barrier_reduction)
        tolerance_ = float(tolerance)
        regularization_ = float(regularization)
        if (
            outer <= 0
            or inner <= 0
            or linear <= 0
            or line_search <= 0
            or barrier <= 0.0
            or not 0.0 < reduction < 1.0
            or tolerance_ <= 0.0
            or regularization_ < 0.0
        ):
            raise ValueError("Primal-dual contact solver controls are invalid.")
        self.outer_iterations = outer
        self.inner_iterations = inner
        self.maximum_linear_iterations = linear
        self.maximum_line_search = line_search
        self.initial_barrier = barrier
        self.barrier_reduction = reduction
        self.tolerance = tolerance_
        self.regularization = regularization_
        self.plan_id = canonical_fingerprint(
            {
                "kind": "primal-dual-contact-solver-plan",
                "outer_iterations": outer,
                "inner_iterations": inner,
                "maximum_linear_iterations": linear,
                "maximum_line_search": line_search,
                "initial_barrier": barrier.hex(),
                "barrier_reduction": reduction.hex(),
                "tolerance": tolerance_.hex(),
                "regularization": regularization_.hex(),
                "linear": "conjugate-gradient",
            }
        )

    @property
    def maximum_iterations(self) -> int:
        return self.outer_iterations * self.inner_iterations

    @property
    def absolute_tolerance(self) -> float:
        return self.tolerance

    @property
    def relative_tolerance(self) -> float:
        return 0.0

    @property
    def relaxation(self) -> float:
        return 1.0


@final
class _ScaledProgram(StrictModule):
    """Scaled response action, bias and projection of one program."""

    program: ContactConeProgram
    scale: Array
    bias: Array
    mask: Array
    scaled_adhesion: Array
    scaled_box_lower: Array
    scaled_box_upper: Array
    scaled_torsional_friction: Array
    scaled_rolling_friction: Array

    def action(self, value: Array, /) -> Array:
        impulse = self.scale * value
        return self.scale * (
            self.program.response.mv(impulse) + self.program.compliance * impulse
        )

    def project(self, value: Array, /, *, friction: Array | None = None) -> Array:
        return project_contact_blocks(
            value,
            self.program.dynamic_friction if friction is None else friction,
            self.program.layout,
            self.program.valid,
            adhesion=self.scaled_adhesion,
            box_lower=self.scaled_box_lower,
            box_upper=self.scaled_box_upper,
            torsional_friction=self.scaled_torsional_friction,
            rolling_friction=self.scaled_rolling_friction,
            characteristic_length=None,
        )

    def natural_residual(
        self, value: Array, /, *, friction: Array | None = None
    ) -> Array:
        return value - self.project(
            value - (self.action(value) + self.bias), friction=friction
        )

    def unscale(self, value: Array, /) -> Array:
        return self.scale * value


def _scaled(program: ContactConeProgram, /) -> _ScaledProgram:
    if not isinstance(program, ContactConeProgram):
        raise TypeError("program must be ContactConeProgram.")
    dtype = program.free_velocity.dtype
    scale = component_scales(program)
    length = program.certificate.characteristic_length.astype(dtype)[
        program.layout.unit_family
    ]
    return _ScaledProgram(
        program,
        scale,
        scale * program.law_free_velocity,
        program.layout.component_mask & program.valid[:, None],
        program.adhesion / scale[:, 0],
        program.box_lower / scale,
        program.box_upper / scale,
        program.torsional_friction / length,
        program.rolling_friction / length,
    )


def _initial(
    scaled: _ScaledProgram,
    initial_impulse: ConvertibleToArray | None,
    /,
    *,
    friction: Array | None = None,
) -> Array:
    program = scaled.program
    shape = program.free_velocity.shape
    dtype = program.free_velocity.dtype
    value = (
        jnp.zeros(shape, dtype=dtype)
        if initial_impulse is None
        else jnp.asarray(initial_impulse, dtype=dtype)
    )
    if value.shape != shape:
        raise ValueError("initial_impulse has invalid shape.")
    return scaled.project(value / scaled.scale, friction=friction)


def _norm(value: Array, /) -> Array:
    return jnp.sqrt(jnp.sum(value * value))


def _sap_momentum_update(
    restart: SAPRestartMode,
    acceleration: Array,
    momentum: Array,
    natural: Array,
    dx: Array,
    tiny: Array,
    /,
) -> tuple[Array, Array]:
    """Compute effective Nesterov weight and next momentum counter."""

    base_beta = acceleration * ((momentum - 1.0) / (momentum + 2.0))
    dot_g_dx = jnp.sum(natural * dx)
    match restart:
        case "none":
            return base_beta, momentum + 1.0
        case "gradient-adaptive":
            restarting = dot_g_dx > 0.0
            return (
                jnp.where(restarting, 0.0, base_beta),
                jnp.where(restarting, 1.0, momentum + 1.0),
            )
        case "cosine-damped":
            denom = _norm(natural) * _norm(dx)
            has_vec = denom > tiny
            cos_theta = jnp.where(
                has_vec, dot_g_dx / jnp.where(has_vec, denom, 1.0), -1.0
            )
            damp = jnp.maximum(0.0, -cos_theta) ** 2
            return (
                base_beta * damp,
                jnp.where(cos_theta >= 0.0, 1.0, momentum + 1.0),
            )
        case _ as unreachable:
            assert_never(unreachable)


def _run_sap_stage(
    scaled: _ScaledProgram,
    solver: SAPContactSolverPlan,
    start: Array,
    friction: Array,
    max_reductions: Array | int,
    /,
    *,
    require_certificate: bool,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    """Run one FISTA/SAP stage with fixed tangential friction ``friction``."""

    program = scaled.program
    dtype = start.dtype
    slack = jnp.sqrt(jnp.finfo(dtype).eps)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    tolerance = jnp.asarray(solver.tolerance, dtype=dtype)
    start_proj = scaled.project(start, friction=friction)
    descent = scaled.natural_residual(start_proj, friction=friction)
    curvature = jnp.sum(descent * scaled.action(descent))
    squared = jnp.sum(descent * descent)
    initial_step = jnp.where(
        (squared > 0.0) & (curvature > tiny),
        squared / jnp.maximum(curvature, tiny),
        jnp.asarray(1.0, dtype=dtype),
    )
    zero = jnp.asarray(0, dtype=jnp.int32)
    false = jnp.asarray(False)
    acceleration = jnp.asarray(1.0 if solver.acceleration else 0.0, dtype=dtype)

    type _State = tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array]

    def condition(state: _State) -> Array:
        index, _, _, _, _, converged, _, _, exhausted = state
        return (index < solver.maximum_iterations) & ~converged & ~exhausted

    def check_certified(value: Array) -> Array:
        impulse = scaled.unscale(value)
        cert = _certify(program, impulse, program.response_action(impulse))
        unrecoverable = ~(
            cert.numeric_inputs_valid & cert.material_law_complete & cert.finite
        )
        return cert.successful | unrecoverable

    def body(state: _State) -> _State:
        index, value, previous, momentum, step, _, _, reductions, _ = state
        natural = scaled.natural_residual(value, friction=friction)
        residual = _norm(natural)
        within = residual <= tolerance
        if require_certificate:
            now = jax.lax.cond(within, check_certified, lambda _: false, value)
        else:
            now = within

        def hold(_: None) -> tuple[Array, Array, Array, Array, Array, Array]:
            return value, previous, momentum, step, reductions, false

        def advance(_: None) -> tuple[Array, Array, Array, Array, Array, Array]:
            dx = value - previous
            beta_eff, next_momentum = _sap_momentum_update(
                solver.restart, acceleration, momentum, natural, dx, tiny
            )
            extrapolated = scaled.project(value + beta_eff * dx, friction=friction)
            gradient = scaled.action(extrapolated) + scaled.bias

            def trial(step_: Array) -> tuple[Array, Array]:
                candidate = scaled.project(
                    extrapolated - step_ * gradient, friction=friction
                )
                difference = candidate - extrapolated
                accepted = jnp.sum(difference * scaled.action(difference)) <= (
                    (1.0 + slack) * jnp.sum(difference * difference) / step_
                )
                return candidate, accepted

            first, first_accepted = trial(step)

            def search_condition(search: tuple[Array, Array, Array, Array]) -> Array:
                _, _, accepted, count = search
                return (~accepted) & (count < max_reductions)

            def search_body(
                search: tuple[Array, Array, Array, Array],
            ) -> tuple[Array, Array, Array, Array]:
                step_, _, _, count = search
                halved = 0.5 * step_
                candidate, accepted = trial(halved)
                return halved, candidate, accepted, count + 1

            final_step, candidate, accepted, count = jax.lax.while_loop(
                search_condition,
                search_body,
                (step, first, first_accepted, reductions),
            )
            return (
                jnp.where(accepted, candidate, value),
                jnp.where(accepted, value, previous),
                jnp.where(accepted, next_momentum, momentum),
                final_step,
                count,
                ~accepted,
            )

        next_value, next_prev, next_mom, next_step, next_reds, exhausted = jax.lax.cond(
            now, hold, advance, None
        )
        return (
            index + 1,
            next_value,
            next_prev,
            next_mom,
            next_step,
            now,
            residual,
            next_reds,
            exhausted,
        )

    (
        iterations,
        value,
        _,
        _,
        step,
        converged,
        residual,
        reductions,
        exhausted,
    ) = jax.lax.while_loop(
        condition,
        body,
        (
            zero,
            start_proj,
            start_proj,
            jnp.asarray(1.0, dtype=dtype),
            initial_step,
            false,
            jnp.asarray(jnp.inf, dtype=dtype),
            zero,
            false,
        ),
    )
    return value, converged, iterations, residual, step, reductions, exhausted


def solve_contact_sap(
    program: ContactConeProgram,
    /,
    *,
    solver: SAPContactSolverPlan | None = None,
    initial_impulse: ConvertibleToArray | None = None,
) -> ContactConeResult:
    """Accelerated projected gradient (FISTA) with backtracking and adaptive restart."""

    scaled = _scaled(program)
    solver_ = SAPContactSolverPlan() if solver is None else solver
    if not isinstance(solver_, SAPContactSolverPlan):
        raise TypeError("solver must be SAPContactSolverPlan or None.")
    start = _initial(scaled, initial_impulse, friction=program.static_friction)
    dtype = start.dtype
    tolerance = jnp.asarray(solver_.tolerance, dtype=dtype)
    law = program.layout.law
    is_frictional = (
        (law == int(ContactBlockLaw.COULOMB))
        | (law == int(ContactBlockLaw.COULOMB_TORSIONAL))
        | (law == int(ContactBlockLaw.COULOMB_SPATIAL))
    )
    has_two_stage = jnp.any(
        (program.static_friction > program.dynamic_friction)
        & program.valid
        & is_frictional
    )

    def run_static(_unused: None) -> tuple[Array, Array, Array, Array]:
        static_val, _, static_iters, _, _, static_reds, _ = _run_sap_stage(
            scaled,
            solver_,
            start,
            program.static_friction,
            solver_.maximum_step_reductions,
            require_certificate=False,
        )
        static_imp = scaled.unscale(static_val)
        cert = _certify(program, static_imp, program.response_action(static_imp))
        sticking = (cert.law_slip_speed <= cert.slip_speed_tolerance) & (
            cert.cone_defect <= cert.impulse_tolerance
        )
        selected = jnp.where(sticking, program.static_friction, program.dynamic_friction)
        return static_val, selected, static_iters, static_reds

    def skip_static(_: None) -> tuple[Array, Array, Array, Array]:
        zero = jnp.asarray(0, dtype=jnp.int32)
        return start, program.dynamic_friction, zero, zero

    stage2_start, selected_friction, static_iterations, static_reductions = jax.lax.cond(
        has_two_stage, run_static, skip_static, None
    )
    remaining_reductions = jnp.maximum(
        solver_.maximum_step_reductions - static_reductions, 0
    )
    value, converged, iterations, residual, step, reductions, exhausted = _run_sap_stage(
        scaled,
        solver_,
        stage2_start,
        selected_friction,
        remaining_reductions,
        require_certificate=True,
    )
    return build_contact_cone_result(
        program,
        solver_,
        scaled.unscale(value),
        converged=converged,
        iterations=static_iterations + iterations,
        fixed_point_residual=residual,
        iteration_tolerance=tolerance,
        step_size=step,
        step_reductions=static_reductions + reductions,
        step_budget_exhausted=exhausted,
    )


def solve_contact_semismooth(
    program: ContactConeProgram,
    /,
    *,
    solver: SemismoothContactSolverPlan | None = None,
    initial_impulse: ConvertibleToArray | None = None,
) -> ContactConeResult:
    """Semismooth Newton with prepared linearizations and restarted GMRES."""

    scaled = _scaled(program)
    solver_ = SemismoothContactSolverPlan() if solver is None else solver
    if not isinstance(solver_, SemismoothContactSolverPlan):
        raise TypeError("solver must be SemismoothContactSolverPlan or None.")
    start = _initial(scaled, initial_impulse)
    dtype = start.dtype
    space = la.ArraySpace(start.shape, dtype=dtype)
    tolerance = jnp.asarray(solver_.tolerance, dtype=dtype)
    regularization = jnp.asarray(solver_.regularization, dtype=dtype)
    linear_policy = la.LinearSolvePolicy(
        la.GMRES(),
        tolerance=la.TolerancePolicy(
            relative=1.0e-2 * solver_.tolerance,
            absolute=0.0,
            max_steps=solver_.maximum_linear_iterations,
        ),
    )
    zero = jnp.asarray(0, dtype=jnp.int32)
    false = jnp.asarray(False)

    _State = tuple[Array, Array, Array, Array, Array, Array, Array]

    def condition(state: _State) -> Array:
        index, _, _, converged, _, _, stalled = state
        return (index < solver_.maximum_iterations) & ~converged & ~stalled

    def body(state: _State) -> _State:
        index, value, _, _, rate, reductions, _ = state
        linearization = la.prepare_linearization(
            scaled.natural_residual, value, source=space, target=space
        )
        residual = linearization.primal
        residual_norm = _norm(residual)
        now = residual_norm <= tolerance

        def shifted(direction: Array) -> Array:
            return linearization.jvp(direction) + regularization * direction

        def shifted_transpose(direction: Array) -> Array:
            return linearization.vjp(direction) + regularization * direction

        operator = la.FunctionLinearOperator(
            shifted,
            source=space,
            target=space,
            transpose_action=shifted_transpose,
            operator_id="semismooth-contact-newton-operator",
        )
        solution = la.solve(la.LinearSystem(operator), -residual, policy=linear_policy)
        direction = jnp.where(
            jnp.all(jnp.isfinite(solution.value)), solution.value, -residual
        )

        def trial(rate_: Array) -> tuple[Array, Array]:
            candidate = scaled.project(value + rate_ * direction)
            return candidate, _norm(scaled.natural_residual(candidate)) < residual_norm

        first, first_accepted = trial(jnp.asarray(1.0, dtype=dtype))

        def search_condition(search: tuple[Array, Array, Array, Array]) -> Array:
            _, _, accepted, count = search
            return (~accepted) & (count < solver_.maximum_line_search)

        def search_body(
            search: tuple[Array, Array, Array, Array],
        ) -> tuple[Array, Array, Array, Array]:
            rate_, _, _, count = search
            halved = 0.5 * rate_
            candidate, accepted = trial(halved)
            return halved, candidate, accepted, count + 1

        final_rate, candidate, accepted, count = jax.lax.while_loop(
            search_condition,
            search_body,
            (jnp.asarray(1.0, dtype=dtype), first, first_accepted, zero),
        )
        advance = (~now) & accepted
        return (
            index + 1,
            jnp.where(advance, candidate, value),
            residual_norm,
            now,
            jnp.where(advance, final_rate, rate),
            reductions + jnp.where(now, 0, count),
            (~now) & ~accepted,
        )

    iterations, value, residual, converged, rate, reductions, stalled = (
        jax.lax.while_loop(
            condition,
            body,
            (
                zero,
                start,
                jnp.asarray(jnp.inf, dtype=dtype),
                false,
                jnp.asarray(1.0, dtype=dtype),
                zero,
                false,
            ),
        )
    )
    return build_contact_cone_result(
        program,
        solver_,
        scaled.unscale(value),
        converged=converged,
        iterations=iterations,
        fixed_point_residual=residual,
        iteration_tolerance=tolerance,
        step_size=rate,
        step_reductions=reductions,
        step_budget_exhausted=stalled,
    )


def _barrier_terms(
    scaled: _ScaledProgram, value: Array, /
) -> tuple[Array, Array, Array, Array, Array]:
    """Return normal, cone, lower/upper box margins and interior flags."""

    program = scaled.program
    dtype = value.dtype
    tiny = jnp.finfo(dtype).tiny
    law = program.layout.law
    is_coulomb = (law == int(ContactBlockLaw.COULOMB)) & program.valid
    is_normal_only = (law == int(ContactBlockLaw.NORMAL_ONLY)) & program.valid
    is_unilateral = is_coulomb | is_normal_only
    frictional_coulomb = is_coulomb & (program.dynamic_friction > 0.0)
    shifted_normal = value[:, 0] + scaled.scaled_adhesion
    tangent = jnp.where(scaled.mask[:, 1:], value[:, 1:], 0.0)
    margin = (program.dynamic_friction * shifted_normal) ** 2 - jnp.sum(
        tangent**2, axis=-1
    )
    box_mask = ((law == int(ContactBlockLaw.BOX)) & program.valid)[:, None] & scaled.mask
    has_lo = box_mask & jnp.isfinite(scaled.scaled_box_lower)
    has_hi = box_mask & jnp.isfinite(scaled.scaled_box_upper)
    safe_lo = jnp.where(has_lo, scaled.scaled_box_lower, 0.0)
    safe_hi = jnp.where(has_hi, scaled.scaled_box_upper, 0.0)
    lo_gap = value - safe_lo
    hi_gap = safe_hi - value
    interior_unilateral = (~is_unilateral) | (
        (shifted_normal > 0.0) & ((~frictional_coulomb) | (margin > 0.0))
    )
    interior_box = jnp.all(
        (~has_lo | (lo_gap > 0.0)) & (~has_hi | (hi_gap > 0.0)), axis=-1
    )
    interior = interior_unilateral & interior_box
    safe_normal = jnp.where(is_unilateral, jnp.maximum(shifted_normal, tiny), 1.0)
    safe_margin = jnp.where(frictional_coulomb, jnp.maximum(margin, tiny), 1.0)
    safe_lo_gap = jnp.where(has_lo, jnp.maximum(lo_gap, tiny), 1.0)
    safe_hi_gap = jnp.where(has_hi, jnp.maximum(hi_gap, tiny), 1.0)
    return safe_normal, safe_margin, safe_lo_gap, safe_hi_gap, interior


def _interior_offset(bound: Array, /) -> Array:
    """Scale strict-interior offset relative to bound magnitude and machine epsilon."""

    dtype = bound.dtype
    return jnp.maximum(
        jnp.asarray(1.0e-3, dtype=dtype),
        jnp.asarray(16.0 * jnp.finfo(dtype).eps, dtype=dtype)
        * jnp.maximum(jnp.abs(bound), jnp.asarray(1.0, dtype=dtype)),
    )


def _primal_dual_setup(scaled: _ScaledProgram, /) -> tuple[Array, Array, Array]:
    """Build active mask, strict interior starting point, and support flag."""

    program = scaled.program
    dtype = program.free_velocity.dtype
    shape = program.free_velocity.shape
    law = program.layout.law
    is_coulomb = (law == int(ContactBlockLaw.COULOMB)) & program.valid
    is_normal_only = (law == int(ContactBlockLaw.NORMAL_ONLY)) & program.valid
    is_box = (law == int(ContactBlockLaw.BOX)) & program.valid
    is_unilateral = is_coulomb | is_normal_only
    frictional = is_coulomb & (program.dynamic_friction > 0.0)
    normal_component = (jnp.arange(program.local_dimension) == 0)[None, :]
    box_mask = is_box[:, None] & scaled.mask
    mask = scaled.mask & (
        frictional[:, None] | (is_unilateral[:, None] & normal_component) | box_mask
    )
    lo = scaled.scaled_box_lower
    hi = scaled.scaled_box_upper
    has_lo = box_mask & jnp.isfinite(lo)
    has_hi = box_mask & jnp.isfinite(hi)
    safe_lo = jnp.where(has_lo, lo, 0.0)
    safe_hi = jnp.where(has_hi, hi, 0.0)
    box_start = jnp.where(
        has_lo & has_hi,
        0.5 * safe_lo + 0.5 * safe_hi,
        jnp.where(
            has_lo,
            safe_lo + _interior_offset(safe_lo),
            jnp.where(has_hi, safe_hi - _interior_offset(safe_hi), 0.0),
        ),
    )
    adhesion_offset = _interior_offset(scaled.scaled_adhesion)
    unilateral_start = (
        jnp.zeros(shape, dtype=dtype)
        .at[:, 0]
        .set(jnp.where(is_unilateral, -scaled.scaled_adhesion + adhesion_offset, 0.0))
    )
    start = jnp.where(box_mask, box_start, unilateral_start)
    start = jnp.where(mask, start, 0.0)
    laws_supported = jnp.all((~program.valid) | is_coulomb | is_normal_only | is_box)
    box_strict_interior = jnp.all((~(has_lo & has_hi)) | (safe_lo < safe_hi))
    return mask, start, laws_supported & box_strict_interior


def solve_contact_primal_dual(
    program: ContactConeProgram,
    /,
    *,
    solver: PrimalDualContactSolverPlan | None = None,
) -> ContactConeResult:
    """Log-barrier path following on the cone QP with matrix-free CG Newton steps.

    Supports ``COULOMB`` (with adhesion), ``NORMAL_ONLY`` (with adhesion), and
    ``BOX`` constraints.  Fails closed (``successful=False``) when the program
    contains valid ``BILATERAL``, ``COULOMB_TORSIONAL``, or ``COULOMB_SPATIAL``
    blocks.
    """

    scaled = _scaled(program)
    solver_ = PrimalDualContactSolverPlan() if solver is None else solver
    if not isinstance(solver_, PrimalDualContactSolverPlan):
        raise TypeError("solver must be PrimalDualContactSolverPlan or None.")
    dtype = program.free_velocity.dtype
    shape = program.free_velocity.shape
    space = la.ArraySpace(shape, dtype=dtype)
    mask, start, admissible = _primal_dual_setup(scaled)
    tolerance = jnp.asarray(solver_.tolerance, dtype=dtype)
    regularization = jnp.asarray(solver_.regularization, dtype=dtype)
    linear_policy = la.LinearSolvePolicy(
        la.ConjugateGradient(),
        tolerance=la.TolerancePolicy(
            relative=1.0e-2 * solver_.tolerance,
            absolute=0.0,
            max_steps=solver_.maximum_linear_iterations,
        ),
    )
    zero = jnp.asarray(0, dtype=jnp.int32)

    def objective(value: Array, barrier: Array) -> Array:
        quadratic = 0.5 * jnp.sum(value * scaled.action(value)) + jnp.sum(
            scaled.bias * value
        )
        safe_normal, safe_margin, safe_lo_gap, safe_hi_gap, _ = _barrier_terms(
            scaled, value
        )
        return quadratic - barrier * (
            jnp.sum(jnp.log(safe_normal) + jnp.log(safe_margin))
            + jnp.sum(jnp.log(safe_lo_gap) + jnp.log(safe_hi_gap))
        )

    def masked_gradient(value: Array, barrier: Array) -> Array:
        return jnp.where(mask, jax.grad(objective)(value, barrier), 0.0)

    def newton_step(
        state: tuple[Array, Array, Array, Array], barrier: Array
    ) -> tuple[Array, Array, Array, Array]:
        value, iterations, reductions, stalled = state
        gradient, hessian = jax.linearize(
            lambda point: masked_gradient(point, barrier), value
        )
        gradient_norm = _norm(gradient)
        done = gradient_norm <= tolerance

        def action(direction: Array) -> Array:
            masked = jnp.where(mask, direction, 0.0)
            return (
                jnp.where(mask, hessian(masked), 0.0)
                + jnp.where(mask, 0.0, direction)
                + regularization * direction
            )

        operator = la.FunctionLinearOperator(
            action,
            source=space,
            target=space,
            transpose_action=action,
            properties=la.OperatorProperties(
                self_adjoint=True,
                positive_definite=True,
                evidence={
                    "self_adjoint": "construction",
                    "positive_definite": "construction",
                },
            ),
            operator_id="primal-dual-contact-barrier-hessian",
        )
        solution = la.solve(la.LinearSystem(operator), -gradient, policy=linear_policy)
        direction = jnp.where(mask, solution.value, 0.0)
        current = objective(value, barrier)

        def trial(rate: Array) -> tuple[Array, Array]:
            candidate = jnp.where(mask, value + rate * direction, 0.0)
            _, _, _, _, interior = _barrier_terms(scaled, candidate)
            accepted = (
                jnp.all(interior)
                & jnp.all(jnp.isfinite(candidate))
                & (objective(candidate, barrier) < current)
            )
            return candidate, accepted

        first, first_accepted = trial(jnp.asarray(1.0, dtype=dtype))

        def search_condition(search: tuple[Array, Array, Array, Array]) -> Array:
            _, _, accepted, count = search
            return (~accepted) & (count < solver_.maximum_line_search)

        def search_body(
            search: tuple[Array, Array, Array, Array],
        ) -> tuple[Array, Array, Array, Array]:
            rate, _, _, count = search
            halved = 0.5 * rate
            candidate, accepted = trial(halved)
            return halved, candidate, accepted, count + 1

        _, candidate, accepted, count = jax.lax.while_loop(
            search_condition,
            search_body,
            (jnp.asarray(1.0, dtype=dtype), first, first_accepted, zero),
        )
        active = (~done) & ~stalled
        advance = active & accepted
        return (
            jnp.where(advance, candidate, value),
            iterations + jnp.where(active, 1, 0),
            reductions + jnp.where(active, count, 0),
            stalled | (active & ~accepted),
        )

    def barrier_level(
        level: Array, state: tuple[Array, Array, Array, Array]
    ) -> tuple[Array, Array, Array, Array]:
        barrier = solver_.initial_barrier * jnp.asarray(
            solver_.barrier_reduction, dtype=dtype
        ) ** level.astype(dtype)
        value, iterations, reductions, _ = state
        return jax.lax.fori_loop(
            0,
            solver_.inner_iterations,
            lambda _, inner: newton_step(inner, barrier),
            (value, iterations, reductions, jnp.asarray(False)),
        )

    def run_barrier(_: None) -> tuple[Array, Array, Array, Array, Array, Array]:
        val, iters, reds, stalled_ = jax.lax.fori_loop(
            0,
            solver_.outer_iterations,
            barrier_level,
            (start, zero, zero, jnp.asarray(False)),
        )
        val = scaled.project(val)
        res = _norm(scaled.natural_residual(val))
        converged_ = res <= tolerance
        return val, iters, reds, stalled_ & ~converged_, res, converged_

    def refuse_unsupported(_: None) -> tuple[Array, Array, Array, Array, Array, Array]:
        return (
            jnp.zeros(shape, dtype=dtype),
            zero,
            zero,
            jnp.asarray(False),
            jnp.asarray(jnp.inf, dtype=dtype),
            jnp.asarray(False),
        )

    value, iterations, reductions, stalled, residual, converged = jax.lax.cond(
        admissible, run_barrier, refuse_unsupported, None
    )
    return build_contact_cone_result(
        program,
        solver_,
        scaled.unscale(value),
        converged=converged & admissible,
        iterations=iterations,
        fixed_point_residual=residual,
        iteration_tolerance=tolerance,
        step_size=jnp.asarray(1.0, dtype=dtype),
        step_reductions=reductions,
        step_budget_exhausted=stalled,
    )


__all__ = [
    "PrimalDualContactSolverPlan",
    "SAPContactSolverPlan",
    "SAPRestartMode",
    "SemismoothContactSolverPlan",
    "solve_contact_primal_dual",
    "solve_contact_sap",
    "solve_contact_semismooth",
]
