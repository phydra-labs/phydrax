#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Powder, hysteretic-adhesive, friction, rolling, bonded, and thermal DEM contact laws.

Every constitutive law in this module is a `@final` `StrictModule` with pure-JAX
vectorized evaluation kernels, explicit history states, and energy/dissipation
ledgers.
"""

from __future__ import annotations

from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...nonlinear import LocalRootPlan
from ...typing import parse


BondContactLawKind: TypeAlias = Literal["linear", "hertz"]


def _validate_positive(value: float, name: str, /) -> float:
    scalar = float(value)
    if not np.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return scalar


def _validate_nonnegative(value: float, name: str, /) -> float:
    scalar = float(value)
    if not np.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return scalar


def _validate_nonpositive(value: float, name: str, /) -> float:
    scalar = float(value)
    if not np.isfinite(scalar) or scalar > 0.0:
        raise ValueError(f"{name} must be finite and nonpositive.")
    return scalar


def _safe_sqrt(value: Array, /) -> Array:
    pos = value > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, value, 1.0)), 0.0)


def _safe_norm(vector: Array, /) -> Array:
    squared = jnp.sum(vector * vector, axis=-1)
    pos = squared > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, squared, 1.0)), 0.0)


def _jkr_solve_root_u(root_plan: LocalRootPlan, shifted_y: Array, /) -> Array:
    """Solve ``u * sqrt(u^2 + 4 u + 6) = sqrt(shifted_y)`` for ``u = s - 1 >= 0``.

    With ``s = sqrt(a / a_f) = 1 + u`` and ``shifted_y = delta / delta_scale + 3 >= 0``,
    this is algebraically equivalent to ``delta = a^2 / R* - sqrt(2 pi gamma a / E*)``
    while maintaining ``dr/du >= sqrt(6)`` everywhere including snap-off ``u = 0``.
    """
    target = _safe_sqrt(shifted_y)
    guess = jnp.minimum(
        _safe_sqrt(shifted_y / 6.0),
        jnp.maximum(jnp.power(jnp.maximum(shifted_y, 0.0) + 1.0, 0.25) - 1.0, 0.0),
    )

    def solve_one(rhs: Array, initial: Array) -> Array:
        def residual(u: Array) -> Array:
            u_safe = jnp.maximum(u, 0.0)
            return u_safe * jnp.sqrt(u_safe * u_safe + 4.0 * u_safe + 6.0) - rhs

        return jnp.maximum(root_plan.solve(residual, initial), 0.0)

    flat_rhs = target.reshape((-1,))
    flat_guess = guess.reshape((-1,))
    solved = jax.vmap(solve_one)(flat_rhs, flat_guess)
    return solved.reshape(target.shape)


# ---------------------------------------------------------------------------
# 1. Edinburgh Elasto-Plastic Adhesion (EEPA) — Thakur et al. (2014)
# ---------------------------------------------------------------------------


@final
class EEPAState(StrictModule):
    """Per-contact plastic/maximum overlap history for :class:`EEPANormalLaw`."""

    delta_max: Array
    delta_p: Array
    previous_overlap: Array
    previous_force: Array
    previous_elastic_energy: Array
    cumulative_dissipated_energy: Array
    active: Array


@final
class EEPAEvaluation(StrictModule):
    """Force, stiffness, energy ledger, and updated state from :class:`EEPANormalLaw`."""

    normal_force: Array
    minimum_force: Array
    adhesive_turn_overlap: Array
    tangent_stiffness: Array
    elastic_energy: Array
    step_dissipated_energy: Array
    next_state: EEPAState
    active: Array
    successful: Array


@final
class EEPANormalLaw(StrictModule, NonTrainableState):
    """Edinburgh Elasto-Plastic Adhesion normal contact law (Thakur et al., 2014).

    Tracks virgin loading ``f = f_0 + k_1 delta^n``, steeper unloading/reloading
    ``f = f_0 + k_2 (delta^n - delta_p^n)``, and adhesive softening down to
    ``f_min = f_0 - k_adh (delta_max - delta_p)^chi`` (capped to keep
    ``delta_min >= 0``), with explicit history ``(delta_max, delta_p)`` and an
    elastic/dissipated energy ledger.
    """

    k_1: float = eqx.field(static=True)
    k_2: float = eqx.field(static=True)
    k_adh: float = eqx.field(static=True)
    exponent: float = eqx.field(static=True)
    adhesion_exponent: float = eqx.field(static=True)
    f_0: float = eqx.field(static=True)
    damping_coefficient: float = eqx.field(static=True)
    law_id: str = eqx.field(static=True)

    def __init__(
        self,
        k_1: float,
        k_2: float,
        k_adh: float,
        /,
        *,
        exponent: float = 1.5,
        adhesion_exponent: float | None = None,
        f_0: float = 0.0,
        damping_coefficient: float = 0.0,
    ) -> None:
        k1 = _validate_positive(k_1, "k_1")
        k2 = _validate_positive(k_2, "k_2")
        if k2 < k1:
            raise ValueError("k_2 must be greater than or equal to k_1.")
        kadh = _validate_nonnegative(k_adh, "k_adh")
        n = _validate_positive(exponent, "exponent")
        if n < 1.0:
            raise ValueError("exponent must be at least 1.0.")
        chi = (
            n
            if adhesion_exponent is None
            else _validate_positive(adhesion_exponent, "adhesion_exponent")
        )
        if chi < 1.0:
            raise ValueError("adhesion_exponent must be at least 1.0.")
        f0 = _validate_nonpositive(f_0, "f_0")
        c_n = _validate_nonnegative(damping_coefficient, "damping_coefficient")
        self.k_1 = k1
        self.k_2 = k2
        self.k_adh = kadh
        self.exponent = n
        self.adhesion_exponent = chi
        self.f_0 = f0
        self.damping_coefficient = c_n
        self.law_id = canonical_fingerprint(
            {
                "kind": "eepa-normal-law",
                "k_1": k1,
                "k_2": k2,
                "k_adh": kadh,
                "exponent": n,
                "adhesion_exponent": chi,
                "f_0": f0,
                "damping_coefficient": c_n,
            }
        )

    def initialize_state(
        self, shape: tuple[int, ...], dtype: DTypeLike = jnp.float64, /
    ) -> EEPAState:
        zeros = jnp.zeros(shape, dtype=dtype)
        return EEPAState(
            delta_max=zeros,
            delta_p=zeros,
            previous_overlap=zeros,
            previous_force=zeros,
            previous_elastic_energy=zeros,
            cumulative_dissipated_energy=zeros,
            active=jnp.zeros(shape, dtype=jnp.bool_),
        )

    def evaluate(
        self,
        overlap: ArrayLike,
        overlap_rate: ArrayLike,
        state: EEPAState,
        step_size: ArrayLike,
        /,
        *,
        valid: ArrayLike | None = None,
    ) -> EEPAEvaluation:
        delta = jnp.asarray(overlap)
        dtype = delta.dtype
        v_n = jnp.asarray(overlap_rate, dtype=dtype)
        dt = jnp.asarray(step_size, dtype=dtype)
        valid_mask = (
            jnp.ones(delta.shape, dtype=jnp.bool_)
            if valid is None
            else jnp.asarray(valid, dtype=jnp.bool_)
        )
        if v_n.shape != delta.shape or valid_mask.shape != delta.shape:
            raise ValueError("EEPA inputs must share one contact batch shape.")

        active = valid_mask & (delta > 0.0)
        d_pos = jnp.where(active, delta, 0.0)
        prev_max = jnp.where(state.active, state.delta_max, 0.0)
        delta_max = jnp.where(active, jnp.maximum(prev_max, d_pos), 0.0)

        n = self.exponent
        chi = self.adhesion_exponent
        plastic_ratio = max(1.0 - self.k_1 / self.k_2, 0.0)
        delta_p = delta_max * (plastic_ratio ** (1.0 / n))

        # f_min = f_0 - k_adh * (delta_max - delta_p)^chi, bounded so delta_min >= 0.
        gap_plastic = jnp.maximum(delta_max - delta_p, 0.0)
        raw_f_min = self.f_0 - self.k_adh * (gap_plastic**chi)
        floor_f_min = self.f_0 - self.k_2 * (delta_p**n)
        f_min = jnp.where(active, jnp.maximum(raw_f_min, floor_f_min), 0.0)

        delta_min_pow = jnp.maximum(delta_p**n + (f_min - self.f_0) / self.k_2, 0.0)
        delta_min = jnp.where(active, delta_min_pow ** (1.0 / n), 0.0)

        f_load = self.f_0 + self.k_1 * (d_pos**n)
        f_unload = self.f_0 + self.k_2 * (d_pos**n - delta_p**n)
        safe_dmin = jnp.where(delta_min > 0.0, delta_min, 1.0)
        f_adh = jnp.where(
            delta_min > 0.0,
            self.f_0 + (f_min - self.f_0) * ((d_pos / safe_dmin) ** chi),
            self.f_0,
        )

        is_virgin = (d_pos >= prev_max) & (d_pos >= delta_min)
        is_adh = (d_pos < delta_min) & (delta_min > 0.0)
        elastic_force = jnp.where(
            active,
            jnp.where(is_virgin, f_load, jnp.where(is_adh, f_adh, f_unload)),
            0.0,
        )

        # Tangent stiffness df_el / ddelta
        safe_d = jnp.where(d_pos > 0.0, d_pos, 1.0)
        k_virgin = self.k_1 * n * (safe_d ** (n - 1.0))
        k_unload = self.k_2 * n * (safe_d ** (n - 1.0))
        k_soft = jnp.where(
            delta_min > 0.0,
            (f_min - self.f_0) * chi * ((d_pos / safe_dmin) ** (chi - 1.0)) / safe_dmin,
            0.0,
        )
        tangent = jnp.where(
            active,
            jnp.where(is_virgin, k_virgin, jnp.where(is_adh, k_soft, k_unload)),
            0.0,
        )

        viscous = jnp.where(active, self.damping_coefficient * v_n, 0.0)
        total_force = elastic_force + viscous

        # Reversible elastic energy stored above delta_p along the k_2 branch.
        above_p = active & (d_pos > delta_p)
        elastic_energy = jnp.where(
            above_p,
            self.k_2
            * (
                (d_pos ** (n + 1.0) - delta_p ** (n + 1.0)) / (n + 1.0)
                - (delta_p**n) * (d_pos - delta_p)
            ),
            0.0,
        )

        prev_d = jnp.where(state.active, state.previous_overlap, 0.0)
        prev_f_hyst = jnp.where(state.active, state.previous_force - self.f_0, 0.0)
        curr_f_hyst = jnp.where(active, elastic_force - self.f_0, 0.0)
        prev_e = jnp.where(state.active, state.previous_elastic_energy, 0.0)
        mech_work = 0.5 * (prev_f_hyst + curr_f_hyst) * (d_pos - prev_d)
        plastic_diss = jnp.where(
            active | state.active,
            jnp.maximum(mech_work - (elastic_energy - prev_e), 0.0),
            0.0,
        )
        viscous_diss = jnp.where(
            active, self.damping_coefficient * (v_n * v_n) * jnp.maximum(dt, 0.0), 0.0
        )
        step_diss = plastic_diss + viscous_diss
        next_state = EEPAState(
            delta_max=delta_max,
            delta_p=jnp.where(active, delta_p, 0.0),
            previous_overlap=d_pos,
            previous_force=elastic_force,
            previous_elastic_energy=elastic_energy,
            cumulative_dissipated_energy=state.cumulative_dissipated_energy + step_diss,
            active=active,
        )
        successful = (
            jnp.all(jnp.isfinite(total_force))
            & jnp.all(jnp.isfinite(elastic_energy))
            & jnp.all(jnp.isfinite(step_diss))
            & (dt >= 0.0)
        )
        return EEPAEvaluation(
            normal_force=total_force,
            minimum_force=f_min,
            adhesive_turn_overlap=delta_min,
            tangent_stiffness=tangent,
            elastic_energy=elastic_energy,
            step_dissipated_energy=step_diss,
            next_state=next_state,
            active=active,
            successful=successful,
        )


# ---------------------------------------------------------------------------
# 2. Luding (2008) Cohesive Elasto-Plastic Linear Hysteretic Spring
# ---------------------------------------------------------------------------


@final
class LudingState(StrictModule):
    """Per-contact plastic/maximum overlap history for :class:`LudingNormalLaw`."""

    delta_max: Array
    delta_0: Array
    previous_overlap: Array
    previous_force: Array
    previous_elastic_energy: Array
    cumulative_dissipated_energy: Array
    active: Array


@final
class LudingEvaluation(StrictModule):
    """Force, effective stiffness, and dissipation ledger from :class:`LudingNormalLaw`."""

    normal_force: Array
    effective_unloading_stiffness: Array
    plastic_overlap: Array
    minimum_force: Array
    elastic_energy: Array
    step_dissipated_energy: Array
    cycle_analytical_dissipation: Array
    next_state: LudingState
    active: Array
    successful: Array


@final
class LudingNormalLaw(StrictModule, NonTrainableState):
    """Luding (2008) cohesive elasto-plastic linear hysteretic spring contact law.

    Unloading/reloading stiffness interpolates linearly from ``k_1`` up to
    ``k_2_max`` via ``delta_max / delta_max_star``, paired with an adhesive
    softening branch of slope ``-k_c`` back to ``f_0`` at zero overlap.
    """

    k_1: float = eqx.field(static=True)
    k_2_max: float = eqx.field(static=True)
    k_c: float = eqx.field(static=True)
    delta_max_star: float = eqx.field(static=True)
    f_0: float = eqx.field(static=True)
    damping_coefficient: float = eqx.field(static=True)
    law_id: str = eqx.field(static=True)

    def __init__(
        self,
        k_1: float,
        k_2_max: float,
        k_c: float,
        delta_max_star: float,
        /,
        *,
        f_0: float = 0.0,
        damping_coefficient: float = 0.0,
    ) -> None:
        k1 = _validate_positive(k_1, "k_1")
        k2m = _validate_positive(k_2_max, "k_2_max")
        if k2m < k1:
            raise ValueError("k_2_max must be greater than or equal to k_1.")
        kc = _validate_nonnegative(k_c, "k_c")
        dstar = _validate_positive(delta_max_star, "delta_max_star")
        f0 = _validate_nonpositive(f_0, "f_0")
        c_n = _validate_nonnegative(damping_coefficient, "damping_coefficient")
        self.k_1 = k1
        self.k_2_max = k2m
        self.k_c = kc
        self.delta_max_star = dstar
        self.f_0 = f0
        self.damping_coefficient = c_n
        self.law_id = canonical_fingerprint(
            {
                "kind": "luding-normal-law",
                "k_1": k1,
                "k_2_max": k2m,
                "k_c": kc,
                "delta_max_star": dstar,
                "f_0": f0,
                "damping_coefficient": c_n,
            }
        )

    def initialize_state(
        self, shape: tuple[int, ...], dtype: DTypeLike = jnp.float64, /
    ) -> LudingState:
        zeros = jnp.zeros(shape, dtype=dtype)
        return LudingState(
            delta_max=zeros,
            delta_0=zeros,
            previous_overlap=zeros,
            previous_force=zeros,
            previous_elastic_energy=zeros,
            cumulative_dissipated_energy=zeros,
            active=jnp.zeros(shape, dtype=jnp.bool_),
        )

    def evaluate(
        self,
        overlap: ArrayLike,
        overlap_rate: ArrayLike,
        state: LudingState,
        step_size: ArrayLike,
        /,
        *,
        valid: ArrayLike | None = None,
    ) -> LudingEvaluation:
        delta = jnp.asarray(overlap)
        dtype = delta.dtype
        v_n = jnp.asarray(overlap_rate, dtype=dtype)
        dt = jnp.asarray(step_size, dtype=dtype)
        valid_mask = (
            jnp.ones(delta.shape, dtype=jnp.bool_)
            if valid is None
            else jnp.asarray(valid, dtype=jnp.bool_)
        )
        if v_n.shape != delta.shape or valid_mask.shape != delta.shape:
            raise ValueError("Luding inputs must share one contact batch shape.")

        active = valid_mask & (delta > 0.0)
        d_pos = jnp.where(active, delta, 0.0)
        prev_max = jnp.where(state.active, state.delta_max, 0.0)
        delta_max = jnp.where(active, jnp.maximum(prev_max, d_pos), 0.0)

        ratio = jnp.clip(delta_max / self.delta_max_star, 0.0, 1.0)
        k_2 = self.k_1 + (self.k_2_max - self.k_1) * ratio
        delta_0 = jnp.where(active, (1.0 - self.k_1 / k_2) * delta_max, 0.0)
        delta_min = jnp.where(active, (k_2 / (k_2 + self.k_c)) * delta_0, 0.0)
        f_min = jnp.where(active, self.f_0 - self.k_c * delta_min, 0.0)

        f_load = self.k_1 * d_pos
        f_unload = k_2 * (d_pos - delta_0)
        f_adh = -self.k_c * d_pos
        elastic_force = jnp.where(
            active,
            self.f_0 + jnp.maximum(f_adh, jnp.minimum(f_load, f_unload)),
            0.0,
        )
        viscous = jnp.where(active, self.damping_coefficient * v_n, 0.0)
        total_force = elastic_force + viscous

        elastic_energy = jnp.where(
            active & (d_pos > delta_0),
            0.5 * k_2 * ((d_pos - delta_0) ** 2),
            0.0,
        )
        prev_d = jnp.where(state.active, state.previous_overlap, 0.0)
        prev_f_hyst = jnp.where(state.active, state.previous_force - self.f_0, 0.0)
        curr_f_hyst = jnp.where(active, elastic_force - self.f_0, 0.0)
        prev_e = jnp.where(state.active, state.previous_elastic_energy, 0.0)
        mech_work = 0.5 * (prev_f_hyst + curr_f_hyst) * (d_pos - prev_d)
        hyst_diss = jnp.where(
            active | state.active,
            jnp.maximum(mech_work - (elastic_energy - prev_e), 0.0),
            0.0,
        )
        visc_diss = jnp.where(
            active, self.damping_coefficient * (v_n * v_n) * jnp.maximum(dt, 0.0), 0.0
        )
        step_diss = hyst_diss + visc_diss

        # Exact closed-cycle dissipation for loading to delta_max and unloading to 0.
        cycle_diss = jnp.where(
            active,
            0.5 * self.k_1 * (delta_max**2)
            - 0.5 * (self.k_1**2 / k_2) * (delta_max**2)
            + 0.5 * self.k_c * delta_min * delta_0,
            0.0,
        )
        next_state = LudingState(
            delta_max=delta_max,
            delta_0=delta_0,
            previous_overlap=d_pos,
            previous_force=elastic_force,
            previous_elastic_energy=elastic_energy,
            cumulative_dissipated_energy=state.cumulative_dissipated_energy + step_diss,
            active=active,
        )
        successful = (
            jnp.all(jnp.isfinite(total_force))
            & jnp.all(jnp.isfinite(elastic_energy))
            & jnp.all(jnp.isfinite(step_diss))
            & (dt >= 0.0)
        )
        return LudingEvaluation(
            normal_force=total_force,
            effective_unloading_stiffness=k_2,
            plastic_overlap=delta_0,
            minimum_force=f_min,
            elastic_energy=elastic_energy,
            step_dissipated_energy=step_diss,
            cycle_analytical_dissipation=cycle_diss,
            next_state=next_state,
            active=active,
            successful=successful,
        )


# ---------------------------------------------------------------------------
# 3. True JKR / Thornton–Ning (1998) Pull-Off Hysteresis Normal Law
# ---------------------------------------------------------------------------


@final
class JKRState(StrictModule):
    """Adhesion-contact hysteresis state for :class:`JKRThorntonNingNormalLaw`."""

    contact_active: Array
    previous_contact_radius: Array
    previous_potential_energy: Array
    cumulative_dissipated_energy: Array


@final
class JKREvaluation(StrictModule):
    """Exact JKR contact radius, force, snap-off thresholds, and hysteresis ledger."""

    normal_force: Array
    contact_radius: Array
    snap_off_overlap: Array
    pull_off_force: Array
    potential_energy: Array
    step_dissipated_energy: Array
    jumped_in: Array
    snapped_off: Array
    next_state: JKRState
    active: Array
    successful: Array


@final
class JKRThorntonNingNormalLaw(StrictModule, NonTrainableState):
    """True JKR / Thornton–Ning (1998) adhesive normal law with snap-off hysteresis.

    Solves the exact implicit JKR contact-radius relation
    ``delta = a^2 / R* - sqrt(2 pi gamma a / E*)`` via
    :class:`phydrax.nonlinear.LocalRootPlan`. Contact activates on approach at
    ``delta >= 0`` and remains active on unloading down to the negative snap-off
    overlap ``delta_f = -(3 / 4) (pi^2 gamma^2 R* / E*^2)^(1/3)``, passing through
    the exact pull-off force ``F_pull = -1.5 pi gamma R*``.
    """

    effective_young: float = eqx.field(static=True)
    work_of_adhesion: float = eqx.field(static=True)
    root_plan: LocalRootPlan
    law_id: str = eqx.field(static=True)

    def __init__(
        self,
        effective_young: float,
        work_of_adhesion: float,
        /,
        *,
        maximum_root_steps: int = 30,
        root_tolerance: float = 1.0e-12,
    ) -> None:
        e_star = _validate_positive(effective_young, "effective_young")
        gamma = _validate_positive(work_of_adhesion, "work_of_adhesion")
        plan = LocalRootPlan(
            maximum_steps=maximum_root_steps,
            tolerance=root_tolerance,
            minimum_derivative=1.0e-12,
            plan_id="jkr-thornton-ning-contact-radius",
        )
        self.effective_young = e_star
        self.work_of_adhesion = gamma
        self.root_plan = plan
        self.law_id = canonical_fingerprint(
            {
                "kind": "jkr-thornton-ning-normal-law",
                "effective_young": e_star,
                "work_of_adhesion": gamma,
                "root_plan": plan.plan_id,
            }
        )

    def initialize_state(
        self, shape: tuple[int, ...], dtype: DTypeLike = jnp.float64, /
    ) -> JKRState:
        zeros = jnp.zeros(shape, dtype=dtype)
        return JKRState(
            contact_active=jnp.zeros(shape, dtype=jnp.bool_),
            previous_contact_radius=zeros,
            previous_potential_energy=zeros,
            cumulative_dissipated_energy=zeros,
        )

    def snap_off_overlap(self, effective_radius: ArrayLike, /) -> Array:
        """Exact fixed-displacement snap-off overlap ``delta_f < 0``."""
        r_star = jnp.asarray(effective_radius)
        gamma = self.work_of_adhesion
        e_star = self.effective_young
        return -0.75 * jnp.cbrt((jnp.pi**2 * gamma**2 * r_star) / (e_star**2))

    def pull_off_force(self, effective_radius: ArrayLike, /) -> Array:
        """Exact JKR pull-off force ``F_pull = -1.5 pi gamma R*``."""
        r_star = jnp.asarray(effective_radius)
        return -1.5 * jnp.pi * self.work_of_adhesion * r_star

    def evaluate(
        self,
        overlap: ArrayLike,
        effective_radius: ArrayLike,
        state: JKRState,
        /,
        *,
        valid: ArrayLike | None = None,
    ) -> JKREvaluation:
        delta = jnp.asarray(overlap)
        dtype = delta.dtype
        r_star = jnp.asarray(effective_radius, dtype=dtype)
        valid_mask = (
            jnp.ones(delta.shape, dtype=jnp.bool_)
            if valid is None
            else jnp.asarray(valid, dtype=jnp.bool_)
        )
        if r_star.shape != delta.shape or valid_mask.shape != delta.shape:
            raise ValueError("JKR inputs must share one contact batch shape.")

        gamma = self.work_of_adhesion
        e_star = self.effective_young
        safe_r = jnp.where(r_star > 0.0, r_star, 1.0)
        a_f = jnp.cbrt((jnp.pi * gamma * safe_r * safe_r) / (8.0 * e_star))
        delta_scale = (a_f * a_f) / safe_r
        delta_f = -3.0 * delta_scale
        f_pull = -1.5 * jnp.pi * gamma * safe_r

        # Approach activates at delta >= 0; adhered contacts persist down to delta >= delta_f.
        can_engage = valid_mask & (r_star > 0.0)
        jumped_in = can_engage & ~state.contact_active & (delta >= 0.0)
        retained = can_engage & state.contact_active & (delta >= delta_f)
        active = jumped_in | retained
        snapped_off = state.contact_active & ~active

        y = jnp.where(active, delta / delta_scale, 0.0)
        shifted_y = jnp.maximum(y + 3.0, 0.0)
        u_root = _jkr_solve_root_u(self.root_plan, shifted_y)
        s_root = 1.0 + u_root
        contact_radius = jnp.where(active, a_f * (s_root * s_root), 0.0)

        a3 = contact_radius**3
        force_active = (4.0 * e_star / (3.0 * safe_r)) * a3 - jnp.sqrt(
            8.0 * jnp.pi * gamma * e_star * jnp.maximum(a3, 0.0)
        )
        normal_force = jnp.where(active, force_active, 0.0)

        # Exact JKR potential energy U(s) satisfying dU/ddelta = F(a).
        s_sq = s_root * s_root
        s4 = s_sq * s_sq
        s7 = s4 * s_sq * s_root
        s10 = s4 * s4 * s_sq
        energy_scale = jnp.pi * gamma * (a_f * a_f)
        potential_active = energy_scale * ((1.0 / 15.0) * s10 - (2.0 / 3.0) * s7 + s4)
        potential = jnp.where(active, potential_active, 0.0)

        # Jump-in releases -U(a_touch) > 0; snap-off dissipates stored U(a_prev) > 0.
        jump_in_loss = jnp.where(jumped_in, jnp.maximum(-potential_active, 0.0), 0.0)
        snap_off_loss = jnp.where(
            snapped_off, jnp.maximum(state.previous_potential_energy, 0.0), 0.0
        )
        step_diss = jump_in_loss + snap_off_loss

        next_state = JKRState(
            contact_active=active,
            previous_contact_radius=contact_radius,
            previous_potential_energy=potential,
            cumulative_dissipated_energy=state.cumulative_dissipated_energy + step_diss,
        )
        # Residual check of exact JKR implicit relation delta == a^2/R* - sqrt(2 pi gamma a / E*).
        implied_delta = (contact_radius * contact_radius) / safe_r - jnp.sqrt(
            2.0 * jnp.pi * gamma * contact_radius / e_star
        )
        residual = jnp.where(active, jnp.abs(implied_delta - delta), 0.0)
        tolerance = 1.0e-8 * jnp.maximum(delta_scale, 1.0e-12)
        successful = (
            jnp.all(jnp.isfinite(normal_force))
            & jnp.all(jnp.isfinite(contact_radius))
            & jnp.all(residual <= tolerance)
        )
        return JKREvaluation(
            normal_force=normal_force,
            contact_radius=contact_radius,
            snap_off_overlap=delta_f,
            pull_off_force=f_pull,
            potential_energy=potential,
            step_dissipated_energy=step_diss,
            jumped_in=jumped_in,
            snapped_off=snapped_off,
            next_state=next_state,
            active=active,
            successful=successful,
        )


# ---------------------------------------------------------------------------
# 4. Brilliantov–Spahn–Hertzsch–Pöschel (BSHP) Viscoelastic Hertz Law
# ---------------------------------------------------------------------------


@final
class BSHPEvaluation(StrictModule):
    """Force, elastic/viscous split, and exact dissipation power for BSHP Hertz."""

    normal_force: Array
    elastic_force: Array
    viscous_force: Array
    elastic_energy: Array
    dissipation_power: Array
    active: Array
    successful: Array


@final
class BSHPViscoelasticNormalLaw(StrictModule, NonTrainableState):
    """Brilliantov–Spahn–Hertzsch–Pöschel viscoelastic Hertz contact law.

    Evaluates
    ``F_n = max((4/3) E* sqrt(R*) (delta^(3/2) + (3/2) A_diss sqrt(delta) delta_dot), 0)``
    where ``delta_dot = d(delta)/dt`` is positive during approach, with exact
    non-negative dissipation power ``P_diss = (F_n - F_el) * delta_dot >= 0``.
    """

    effective_young: float = eqx.field(static=True)
    dissipative_constant: float = eqx.field(static=True)
    law_id: str = eqx.field(static=True)

    def __init__(self, effective_young: float, dissipative_constant: float, /) -> None:
        e_star = _validate_positive(effective_young, "effective_young")
        a_diss = _validate_nonnegative(dissipative_constant, "dissipative_constant")
        self.effective_young = e_star
        self.dissipative_constant = a_diss
        self.law_id = canonical_fingerprint(
            {
                "kind": "bshp-viscoelastic-normal-law",
                "effective_young": e_star,
                "dissipative_constant": a_diss,
            }
        )

    def evaluate(
        self,
        overlap: ArrayLike,
        overlap_rate: ArrayLike,
        effective_radius: ArrayLike,
        /,
        *,
        valid: ArrayLike | None = None,
    ) -> BSHPEvaluation:
        delta = jnp.asarray(overlap)
        dtype = delta.dtype
        delta_dot = jnp.asarray(overlap_rate, dtype=dtype)
        r_star = jnp.asarray(effective_radius, dtype=dtype)
        valid_mask = (
            jnp.ones(delta.shape, dtype=jnp.bool_)
            if valid is None
            else jnp.asarray(valid, dtype=jnp.bool_)
        )
        if (
            delta_dot.shape != delta.shape
            or r_star.shape != delta.shape
            or valid_mask.shape != delta.shape
        ):
            raise ValueError("BSHP inputs must share one contact batch shape.")

        active = valid_mask & (delta > 0.0) & (r_star > 0.0)
        d_pos = jnp.where(active, delta, 0.0)
        sqrt_r = _safe_sqrt(jnp.where(active, r_star, 0.0))
        sqrt_d = _safe_sqrt(d_pos)
        prefactor = (4.0 / 3.0) * self.effective_young * sqrt_r
        elastic_force = prefactor * d_pos * sqrt_d
        viscous_raw = prefactor * (1.5 * self.dissipative_constant) * sqrt_d * delta_dot
        total_force = jnp.where(
            active, jnp.maximum(elastic_force + viscous_raw, 0.0), 0.0
        )
        effective_viscous = jnp.where(active, total_force - elastic_force, 0.0)
        elastic_energy = jnp.where(
            active,
            (8.0 / 15.0) * self.effective_young * sqrt_r * (d_pos * d_pos * sqrt_d),
            0.0,
        )
        # Exact power balance: F_n * delta_dot == dE_el/dt + P_diss, strictly >= 0.
        dissipation_power = jnp.where(
            active, jnp.maximum(effective_viscous * delta_dot, 0.0), 0.0
        )
        successful = (
            jnp.all(jnp.isfinite(total_force))
            & jnp.all(jnp.isfinite(elastic_energy))
            & jnp.all(jnp.isfinite(dissipation_power))
        )
        return BSHPEvaluation(
            normal_force=total_force,
            elastic_force=elastic_force,
            viscous_force=effective_viscous,
            elastic_energy=elastic_energy,
            dissipation_power=dissipation_power,
            active=active,
            successful=successful,
        )


# ---------------------------------------------------------------------------
# 5. Distinct Static / Dynamic Friction Law (mu_s > mu_d)
# ---------------------------------------------------------------------------


@final
class StaticDynamicFrictionState(StrictModule):
    """Per-contact tangential spring and stick/slip mode state."""

    displacement: Array
    slipping: Array
    cumulative_dissipated_energy: Array


@final
class StaticDynamicFrictionEvaluation(StrictModule):
    """Tangential force, stick/slip mode, dissipation, and updated state."""

    tangential_force: Array
    sticking: Array
    slipping: Array
    elastic_energy: Array
    step_dissipated_energy: Array
    next_state: StaticDynamicFrictionState
    successful: Array


@final
class StaticDynamicFrictionLaw(StrictModule, NonTrainableState):
    """Stick-slip tangential friction with distinct ``mu_s >= mu_d``.

    A sticking contact yields when ``||F_trial|| > mu_s * F_n`` and drops cleanly
    to dynamic sliding magnitude ``mu_d * F_n``. A slipping contact re-sticks
    once ``||F_trial|| <= mu_d * F_n``.
    """

    tangential_stiffness: float = eqx.field(static=True)
    static_friction: float = eqx.field(static=True)
    dynamic_friction: float = eqx.field(static=True)
    tangential_damping: float = eqx.field(static=True)
    law_id: str = eqx.field(static=True)

    def __init__(
        self,
        tangential_stiffness: float,
        static_friction: float,
        dynamic_friction: float,
        *,
        tangential_damping: float = 0.0,
    ) -> None:
        kt = _validate_positive(tangential_stiffness, "tangential_stiffness")
        mu_s = _validate_nonnegative(static_friction, "static_friction")
        mu_d = _validate_nonnegative(dynamic_friction, "dynamic_friction")
        if mu_s < mu_d:
            raise ValueError(
                "static_friction must be greater than or equal to dynamic_friction."
            )
        ct = _validate_nonnegative(tangential_damping, "tangential_damping")
        self.tangential_stiffness = kt
        self.static_friction = mu_s
        self.dynamic_friction = mu_d
        self.tangential_damping = ct
        self.law_id = canonical_fingerprint(
            {
                "kind": "static-dynamic-friction-law",
                "tangential_stiffness": kt,
                "static_friction": mu_s,
                "dynamic_friction": mu_d,
                "tangential_damping": ct,
            }
        )

    def initialize_state(
        self, count: int, dimension: int, dtype: DTypeLike = jnp.float64, /
    ) -> StaticDynamicFrictionState:
        return StaticDynamicFrictionState(
            displacement=jnp.zeros((count, dimension), dtype=dtype),
            slipping=jnp.zeros((count,), dtype=jnp.bool_),
            cumulative_dissipated_energy=jnp.zeros((count,), dtype=dtype),
        )

    def evaluate(
        self,
        tangential_velocity: ArrayLike,
        normal_force: ArrayLike,
        state: StaticDynamicFrictionState,
        step_size: ArrayLike,
        /,
        *,
        active: ArrayLike | None = None,
    ) -> StaticDynamicFrictionEvaluation:
        v_t = jnp.asarray(tangential_velocity)
        dtype = v_t.dtype
        f_n = jnp.asarray(normal_force, dtype=dtype)
        dt = jnp.asarray(step_size, dtype=dtype)
        active_mask = (
            f_n > 0.0
            if active is None
            else jnp.asarray(active, dtype=jnp.bool_) & (f_n > 0.0)
        )
        if (
            v_t.ndim != 2
            or f_n.shape != (v_t.shape[0],)
            or active_mask.shape != f_n.shape
        ):
            raise ValueError("StaticDynamicFrictionLaw input shapes are incompatible.")

        u_prev = jnp.where(active_mask[:, None], state.displacement, 0.0)
        u_trial = u_prev + dt * v_t
        f_trial = -self.tangential_stiffness * u_trial - self.tangential_damping * v_t
        trial_norm = _safe_norm(f_trial)

        static_limit = self.static_friction * jnp.maximum(f_n, 0.0)
        dynamic_limit = self.dynamic_friction * jnp.maximum(f_n, 0.0)
        yield_threshold = jnp.where(state.slipping, dynamic_limit, static_limit)
        slipping = active_mask & (trial_norm > yield_threshold)
        sticking = active_mask & ~slipping

        safe_norm = jnp.where(trial_norm > 0.0, trial_norm, 1.0)
        f_slip = (dynamic_limit / safe_norm)[:, None] * f_trial
        force = jnp.where(
            active_mask[:, None], jnp.where(slipping[:, None], f_slip, f_trial), 0.0
        )
        # During gross sliding, disable viscous damping and align spring at dynamic Coulomb limit.
        u_slip = -f_slip / self.tangential_stiffness
        u_next = jnp.where(
            active_mask[:, None], jnp.where(slipping[:, None], u_slip, u_trial), 0.0
        )

        old_energy = 0.5 * self.tangential_stiffness * jnp.sum(u_prev * u_prev, axis=-1)
        elastic_energy = (
            0.5 * self.tangential_stiffness * jnp.sum(u_next * u_next, axis=-1)
        )
        mech_work = -jnp.sum(force * v_t, axis=-1) * jnp.maximum(dt, 0.0)
        step_diss = jnp.where(
            active_mask, jnp.maximum(mech_work - (elastic_energy - old_energy), 0.0), 0.0
        )
        next_state = StaticDynamicFrictionState(
            displacement=u_next,
            slipping=slipping,
            cumulative_dissipated_energy=state.cumulative_dissipated_energy + step_diss,
        )
        successful = (
            jnp.all(jnp.isfinite(force)) & jnp.all(jnp.isfinite(step_diss)) & (dt >= 0.0)
        )
        return StaticDynamicFrictionEvaluation(
            tangential_force=force,
            sticking=sticking,
            slipping=slipping,
            elastic_energy=elastic_energy,
            step_dissipated_energy=step_diss,
            next_state=next_state,
            successful=successful,
        )


# ---------------------------------------------------------------------------
# 6. McNamara et al. (2008) Anti-Ratcheting Tangential Law
# ---------------------------------------------------------------------------


@final
class AntiRatchetingState(StrictModule):
    """Per-contact tangential spring and previous normal load for anti-ratcheting."""

    displacement: Array
    previous_normal_force: Array
    cumulative_dissipated_energy: Array


@final
class AntiRatchetingEvaluation(StrictModule):
    """Bounded tangential response with unloading rescaling evidence."""

    tangential_force: Array
    ratchet_scale: Array
    sliding: Array
    elastic_energy: Array
    step_dissipated_energy: Array
    next_state: AntiRatchetingState
    successful: Array


@final
class AntiRatchetingTangentialLaw(StrictModule, NonTrainableState):
    """McNamara et al. (2008) anti-ratcheting tangential contact law.

    Scales stored tangential spring displacement proportionally when the normal
    force unloads (``F_n < F_n_prev``), preventing spurious cyclic energy
    ratcheting under oscillating oblique loads.
    """

    tangential_stiffness: float = eqx.field(static=True)
    friction: float = eqx.field(static=True)
    tangential_damping: float = eqx.field(static=True)
    unloading_scaling: float = eqx.field(static=True)
    law_id: str = eqx.field(static=True)

    def __init__(
        self,
        tangential_stiffness: float,
        friction: float,
        *,
        tangential_damping: float = 0.0,
        unloading_scaling: float = 1.0,
    ) -> None:
        kt = _validate_positive(tangential_stiffness, "tangential_stiffness")
        mu = _validate_nonnegative(friction, "friction")
        ct = _validate_nonnegative(tangential_damping, "tangential_damping")
        alpha = float(unloading_scaling)
        if not np.isfinite(alpha) or alpha < 0.0 or alpha > 1.0:
            raise ValueError("unloading_scaling must lie in [0, 1].")
        self.tangential_stiffness = kt
        self.friction = mu
        self.tangential_damping = ct
        self.unloading_scaling = alpha
        self.law_id = canonical_fingerprint(
            {
                "kind": "anti-ratcheting-tangential-law",
                "tangential_stiffness": kt,
                "friction": mu,
                "tangential_damping": ct,
                "unloading_scaling": alpha,
            }
        )

    def initialize_state(
        self, count: int, dimension: int, dtype: DTypeLike = jnp.float64, /
    ) -> AntiRatchetingState:
        return AntiRatchetingState(
            displacement=jnp.zeros((count, dimension), dtype=dtype),
            previous_normal_force=jnp.zeros((count,), dtype=dtype),
            cumulative_dissipated_energy=jnp.zeros((count,), dtype=dtype),
        )

    def evaluate(
        self,
        tangential_velocity: ArrayLike,
        normal_force: ArrayLike,
        state: AntiRatchetingState,
        step_size: ArrayLike,
        /,
        *,
        active: ArrayLike | None = None,
    ) -> AntiRatchetingEvaluation:
        v_t = jnp.asarray(tangential_velocity)
        dtype = v_t.dtype
        f_n = jnp.asarray(normal_force, dtype=dtype)
        dt = jnp.asarray(step_size, dtype=dtype)
        active_mask = (
            f_n > 0.0
            if active is None
            else jnp.asarray(active, dtype=jnp.bool_) & (f_n > 0.0)
        )
        if (
            v_t.ndim != 2
            or f_n.shape != (v_t.shape[0],)
            or active_mask.shape != f_n.shape
        ):
            raise ValueError("AntiRatchetingTangentialLaw input shapes are incompatible.")

        prev_fn = state.previous_normal_force
        unloading = active_mask & (prev_fn > 0.0) & (f_n < prev_fn)
        safe_prev_fn = jnp.where(prev_fn > 0.0, prev_fn, 1.0)
        ratio = jnp.clip(f_n / safe_prev_fn, 0.0, 1.0)
        ratchet_scale = jnp.where(
            unloading, 1.0 - self.unloading_scaling * (1.0 - ratio), 1.0
        )

        u_prev = jnp.where(active_mask[:, None], state.displacement, 0.0)
        u_scaled = ratchet_scale[:, None] * u_prev
        u_trial = u_scaled + dt * v_t
        f_trial = -self.tangential_stiffness * u_trial - self.tangential_damping * v_t
        trial_norm = _safe_norm(f_trial)

        limit = self.friction * jnp.maximum(f_n, 0.0)
        sliding = active_mask & (trial_norm > limit)
        safe_norm = jnp.where(trial_norm > 0.0, trial_norm, 1.0)
        f_capped = (limit / safe_norm)[:, None] * f_trial
        force = jnp.where(
            active_mask[:, None], jnp.where(sliding[:, None], f_capped, f_trial), 0.0
        )
        # During sliding, disable viscous damping and align spring at Coulomb limit.
        u_capped = -f_capped / self.tangential_stiffness
        u_next = jnp.where(
            active_mask[:, None], jnp.where(sliding[:, None], u_capped, u_trial), 0.0
        )

        # Energy released by unloading rescaling is dissipated rather than regenerated.
        e_prev = 0.5 * self.tangential_stiffness * jnp.sum(u_prev * u_prev, axis=-1)
        e_scaled = 0.5 * self.tangential_stiffness * jnp.sum(u_scaled * u_scaled, axis=-1)
        elastic_energy = (
            0.5 * self.tangential_stiffness * jnp.sum(u_next * u_next, axis=-1)
        )
        unloading_diss = jnp.maximum(e_prev - e_scaled, 0.0)
        mech_work = -jnp.sum(force * v_t, axis=-1) * jnp.maximum(dt, 0.0)
        slide_diss = jnp.maximum(mech_work - (elastic_energy - e_scaled), 0.0)
        step_diss = jnp.where(active_mask, unloading_diss + slide_diss, 0.0)

        next_state = AntiRatchetingState(
            displacement=u_next,
            previous_normal_force=jnp.where(active_mask, f_n, 0.0),
            cumulative_dissipated_energy=state.cumulative_dissipated_energy + step_diss,
        )
        successful = (
            jnp.all(jnp.isfinite(force)) & jnp.all(jnp.isfinite(step_diss)) & (dt >= 0.0)
        )
        return AntiRatchetingEvaluation(
            tangential_force=force,
            ratchet_scale=ratchet_scale,
            sliding=sliding,
            elastic_energy=elastic_energy,
            step_dissipated_energy=step_diss,
            next_state=next_state,
            successful=successful,
        )


# ---------------------------------------------------------------------------
# 7. Ai et al. (2011) EPSD Rolling Resistance + Schwartz Activation Delay
# ---------------------------------------------------------------------------


@final
class EPSDRollingState(StrictModule):
    """Elastic rolling torque and contact-age state for :class:`EPSDRollingResistanceLaw`."""

    elastic_torque: Array
    contact_age: Array
    cumulative_dissipated_energy: Array


@final
class EPSDRollingEvaluation(StrictModule):
    """Rolling torque, activation status, yield flag, and dissipation ledger."""

    rolling_torque: Array
    rolling_stiffness: Array
    torque_limit: Array
    rolling_activated: Array
    yielded: Array
    elastic_energy: Array
    step_dissipated_energy: Array
    next_state: EPSDRollingState
    successful: Array


@final
class EPSDRollingResistanceLaw(StrictModule, NonTrainableState):
    """Ai et al. (2011) Elastic-Plastic Spring-Dashpot rolling law with Schwartz delay.

    Sets ``k_r = k_t * R*^2``, torque limit ``M_r_max = mu_r * R* * F_n``, and
    viscous torque ``-eta_r * omega_r``. Engagement is gated on
    ``contact_age >= activation_delay`` (Schwartz et al., 2012) to prevent
    spurious rolling lock during initial contact bounce.
    """

    tangential_stiffness: float = eqx.field(static=True)
    rolling_friction: float = eqx.field(static=True)
    viscous_damping: float = eqx.field(static=True)
    activation_delay: float = eqx.field(static=True)
    law_id: str = eqx.field(static=True)

    def __init__(
        self,
        tangential_stiffness: float,
        rolling_friction: float,
        /,
        *,
        viscous_damping: float = 0.0,
        activation_delay: float = 0.0,
    ) -> None:
        kt = _validate_positive(tangential_stiffness, "tangential_stiffness")
        mu_r = _validate_nonnegative(rolling_friction, "rolling_friction")
        eta_r = _validate_nonnegative(viscous_damping, "viscous_damping")
        delay = _validate_nonnegative(activation_delay, "activation_delay")
        self.tangential_stiffness = kt
        self.rolling_friction = mu_r
        self.viscous_damping = eta_r
        self.activation_delay = delay
        self.law_id = canonical_fingerprint(
            {
                "kind": "epsd-rolling-resistance-law",
                "tangential_stiffness": kt,
                "rolling_friction": mu_r,
                "viscous_damping": eta_r,
                "activation_delay": delay,
            }
        )

    def initialize_state(
        self, count: int, angular_dimension: int, dtype: DTypeLike = jnp.float64, /
    ) -> EPSDRollingState:
        return EPSDRollingState(
            elastic_torque=jnp.zeros((count, angular_dimension), dtype=dtype),
            contact_age=jnp.zeros((count,), dtype=dtype),
            cumulative_dissipated_energy=jnp.zeros((count,), dtype=dtype),
        )

    def evaluate(
        self,
        relative_rolling_velocity: ArrayLike,
        normal_force: ArrayLike,
        effective_radius: ArrayLike,
        state: EPSDRollingState,
        step_size: ArrayLike,
        /,
        *,
        active: ArrayLike | None = None,
    ) -> EPSDRollingEvaluation:
        omega_r = jnp.asarray(relative_rolling_velocity)
        dtype = omega_r.dtype
        f_n = jnp.asarray(normal_force, dtype=dtype)
        r_star = jnp.asarray(effective_radius, dtype=dtype)
        dt = jnp.asarray(step_size, dtype=dtype)
        active_mask = (
            (f_n > 0.0) & (r_star > 0.0)
            if active is None
            else jnp.asarray(active, dtype=jnp.bool_) & (f_n > 0.0) & (r_star > 0.0)
        )
        if (
            omega_r.ndim != 2
            or f_n.shape != (omega_r.shape[0],)
            or r_star.shape != f_n.shape
            or active_mask.shape != f_n.shape
        ):
            raise ValueError("EPSDRollingResistanceLaw input shapes are incompatible.")

        next_age = jnp.where(active_mask, state.contact_age + jnp.maximum(dt, 0.0), 0.0)
        engaged = active_mask & (next_age >= self.activation_delay)

        k_r = self.tangential_stiffness * (r_star * r_star)
        m_limit = self.rolling_friction * r_star * jnp.maximum(f_n, 0.0)

        m_prev = jnp.where(engaged[:, None], state.elastic_torque, 0.0)
        m_trial_el = m_prev - (k_r * dt)[:, None] * omega_r
        el_norm = _safe_norm(m_trial_el)
        yielded = engaged & (el_norm > m_limit)
        safe_norm = jnp.where(el_norm > 0.0, el_norm, 1.0)
        m_el = jnp.where(
            engaged[:, None],
            jnp.where(
                yielded[:, None], (m_limit / safe_norm)[:, None] * m_trial_el, m_trial_el
            ),
            0.0,
        )
        # Ai Model C: viscous dashpot active in elastic regime, zero once mobilized.
        m_visc = jnp.where(
            (engaged & ~yielded)[:, None], -self.viscous_damping * omega_r, 0.0
        )
        m_total = m_el + m_visc

        safe_kr = jnp.where(k_r > 0.0, k_r, 1.0)
        old_energy = jnp.where(
            engaged, 0.5 * jnp.sum(m_prev * m_prev, axis=-1) / safe_kr, 0.0
        )
        elastic_energy = jnp.where(
            engaged, 0.5 * jnp.sum(m_el * m_el, axis=-1) / safe_kr, 0.0
        )
        mech_work = -jnp.sum(m_total * omega_r, axis=-1) * jnp.maximum(dt, 0.0)
        step_diss = jnp.where(
            engaged, jnp.maximum(mech_work - (elastic_energy - old_energy), 0.0), 0.0
        )
        next_state = EPSDRollingState(
            elastic_torque=m_el,
            contact_age=next_age,
            cumulative_dissipated_energy=state.cumulative_dissipated_energy + step_diss,
        )
        successful = (
            jnp.all(jnp.isfinite(m_total))
            & jnp.all(jnp.isfinite(step_diss))
            & (dt >= 0.0)
        )
        return EPSDRollingEvaluation(
            rolling_torque=m_total,
            rolling_stiffness=k_r,
            torque_limit=m_limit,
            rolling_activated=engaged,
            yielded=yielded,
            elastic_energy=elastic_energy,
            step_dissipated_energy=step_diss,
            next_state=next_state,
            successful=successful,
        )


# ---------------------------------------------------------------------------
# 8. Parallel Damageable Bond + Unilateral Contact Law (bondedStateDam)
# ---------------------------------------------------------------------------


@final
class ParallelBondDamageState(StrictModule):
    """Damage scalar ``D in [0, 1]`` and dissipated fracture work."""

    damage: Array
    cumulative_dissipated_energy: Array


@final
class ParallelBondDamageEvaluation(StrictModule):
    """Superposed unilateral contact + damaged bond forces, moments, and yield ratio."""

    total_normal_force: Array
    contact_normal_force: Array
    bond_normal_force: Array
    bond_shear_force: Array
    bond_bending_moment: Array
    bond_twisting_moment: Array
    yield_ratio: Array
    damage: Array
    bond_broken: Array
    elastic_energy: Array
    step_dissipated_energy: Array
    next_state: ParallelBondDamageState
    successful: Array


@final
class ParallelDamageableBondContactLaw(StrictModule, NonTrainableState):
    """Parallel unilateral contact superposed with a damageable cohesive solid bond.

    Combines a unilateral compressive contact law (``"linear"`` or ``"hertz"``)
    with a parallel solid beam bond whose stiffness degrades via a monotonic
    damage scalar ``D in [0, 1]`` driven by the combined normal/shear/moment
    perimeter stress criterion.
    """

    bond_normal_stiffness: float = eqx.field(static=True)
    bond_shear_stiffness: float = eqx.field(static=True)
    bond_bending_stiffness: float = eqx.field(static=True)
    bond_twisting_stiffness: float = eqx.field(static=True)
    tensile_strength: float = eqx.field(static=True)
    shear_strength: float = eqx.field(static=True)
    bond_radius: float = eqx.field(static=True)
    contact_stiffness: float = eqx.field(static=True)
    contact_kind: BondContactLawKind = eqx.field(static=True)
    softening_rate: float = eqx.field(static=True)
    law_id: str = eqx.field(static=True)

    def __init__(
        self,
        bond_normal_stiffness: float,
        bond_shear_stiffness: float,
        tensile_strength: float,
        shear_strength: float,
        bond_radius: float,
        contact_stiffness: float,
        *,
        bond_bending_stiffness: float = 0.0,
        bond_twisting_stiffness: float = 0.0,
        contact_kind: BondContactLawKind = "linear",
        softening_rate: float = 0.0,
    ) -> None:
        kbn = _validate_positive(bond_normal_stiffness, "bond_normal_stiffness")
        kbs = _validate_positive(bond_shear_stiffness, "bond_shear_stiffness")
        kbb = _validate_nonnegative(bond_bending_stiffness, "bond_bending_stiffness")
        kbt = _validate_nonnegative(bond_twisting_stiffness, "bond_twisting_stiffness")
        sig_t = _validate_positive(tensile_strength, "tensile_strength")
        tau_c = _validate_positive(shear_strength, "shear_strength")
        r_b = _validate_positive(bond_radius, "bond_radius")
        k_c = _validate_positive(contact_stiffness, "contact_stiffness")
        kind = parse(contact_kind, BondContactLawKind, "contact_kind")
        soft = _validate_nonnegative(softening_rate, "softening_rate")
        self.bond_normal_stiffness = kbn
        self.bond_shear_stiffness = kbs
        self.bond_bending_stiffness = kbb
        self.bond_twisting_stiffness = kbt
        self.tensile_strength = sig_t
        self.shear_strength = tau_c
        self.bond_radius = r_b
        self.contact_stiffness = k_c
        self.contact_kind = kind
        self.softening_rate = soft
        self.law_id = canonical_fingerprint(
            {
                "kind": "parallel-damageable-bond-contact-law",
                "bond_normal_stiffness": kbn,
                "bond_shear_stiffness": kbs,
                "bond_bending_stiffness": kbb,
                "bond_twisting_stiffness": kbt,
                "tensile_strength": sig_t,
                "shear_strength": tau_c,
                "bond_radius": r_b,
                "contact_stiffness": k_c,
                "contact_kind": kind,
                "softening_rate": soft,
            }
        )

    def initialize_state(
        self, shape: tuple[int, ...], dtype: DTypeLike = jnp.float64, /
    ) -> ParallelBondDamageState:
        zeros = jnp.zeros(shape, dtype=dtype)
        return ParallelBondDamageState(damage=zeros, cumulative_dissipated_energy=zeros)

    def evaluate(
        self,
        overlap: ArrayLike,
        bond_normal_extension: ArrayLike,
        bond_shear_displacement: ArrayLike,
        bond_bending_angle: ArrayLike,
        bond_twisting_angle: ArrayLike,
        state: ParallelBondDamageState,
        /,
        *,
        effective_radius: ArrayLike | None = None,
        valid: ArrayLike | None = None,
    ) -> ParallelBondDamageEvaluation:
        delta = jnp.asarray(overlap)
        dtype = delta.dtype
        u_n = jnp.asarray(bond_normal_extension, dtype=dtype)
        u_s = jnp.asarray(bond_shear_displacement, dtype=dtype)
        theta_b = jnp.asarray(bond_bending_angle, dtype=dtype)
        theta_t = jnp.asarray(bond_twisting_angle, dtype=dtype)
        valid_mask = (
            jnp.ones(delta.shape, dtype=jnp.bool_)
            if valid is None
            else jnp.asarray(valid, dtype=jnp.bool_)
        )
        if (
            u_n.shape != delta.shape
            or u_s.shape[:-1] != delta.shape
            or theta_b.shape[:-1] != delta.shape
            or theta_t.shape[:-1] != delta.shape
            or valid_mask.shape != delta.shape
        ):
            raise ValueError(
                "ParallelDamageableBondContactLaw input shapes are incompatible."
            )

        # 1. Unilateral compressive contact force (always active even after bond failure).
        d_pos = jnp.where(valid_mask & (delta > 0.0), delta, 0.0)
        match self.contact_kind:
            case "linear":
                contact_force = self.contact_stiffness * d_pos
                contact_energy = 0.5 * self.contact_stiffness * (d_pos * d_pos)
            case "hertz":
                if effective_radius is None:
                    raise ValueError("Hertz contact_kind requires effective_radius.")
                r_star = jnp.asarray(effective_radius, dtype=dtype)
                sqrt_r = _safe_sqrt(r_star)
                contact_force = (
                    (4.0 / 3.0) * self.contact_stiffness * sqrt_r * (d_pos**1.5)
                )
                contact_energy = (
                    (8.0 / 15.0) * self.contact_stiffness * sqrt_r * (d_pos**2.5)
                )
            case _:
                assert_never(self.contact_kind)

        # 2. Undamaged effective bond forces/moments and perimeter stresses.
        f_bn_eff = self.bond_normal_stiffness * u_n
        f_bs_eff = -self.bond_shear_stiffness * u_s
        m_bb_eff = -self.bond_bending_stiffness * theta_b
        m_bt_eff = -self.bond_twisting_stiffness * theta_t

        r_b = self.bond_radius
        area = np.pi * r_b * r_b
        inertia = 0.25 * np.pi * (r_b**4)
        polar_inertia = 0.5 * np.pi * (r_b**4)
        sigma_max = (
            jnp.maximum(f_bn_eff, 0.0) / area + _safe_norm(m_bb_eff) * r_b / inertia
        )
        tau_max = _safe_norm(f_bs_eff) / area + _safe_norm(m_bt_eff) * r_b / polar_inertia
        yield_ratio = _safe_sqrt(
            (sigma_max / self.tensile_strength) ** 2
            + (tau_max / self.shear_strength) ** 2
        )

        # 3. Monotonic damage update D in [0, 1].
        prev_d = jnp.clip(state.damage, 0.0, 1.0)
        if self.softening_rate == 0.0:
            trial_d = jnp.where(yield_ratio >= 1.0, 1.0, prev_d)
        else:
            safe_phi = jnp.maximum(yield_ratio, 1.0)
            soft_d = 1.0 - (1.0 / safe_phi) * jnp.exp(
                -self.softening_rate * (safe_phi - 1.0)
            )
            trial_d = jnp.where(yield_ratio > 1.0, soft_d, prev_d)
        damage = jnp.where(
            valid_mask, jnp.clip(jnp.maximum(prev_d, trial_d), 0.0, 1.0), prev_d
        )
        integrity = 1.0 - damage
        bond_broken = damage >= (1.0 - 1.0e-12)

        # Sign convention: compression positive => tensile bond extension pulls (-f_bn).
        bond_normal_force = jnp.where(valid_mask, -integrity * f_bn_eff, 0.0)
        bond_shear_force = jnp.where(
            valid_mask[..., None], integrity[..., None] * f_bs_eff, 0.0
        )
        bond_bending_moment = jnp.where(
            valid_mask[..., None], integrity[..., None] * m_bb_eff, 0.0
        )
        bond_twisting_moment = jnp.where(
            valid_mask[..., None], integrity[..., None] * m_bt_eff, 0.0
        )
        total_normal_force = contact_force + bond_normal_force

        undamaged_bond_energy = (
            0.5 * self.bond_normal_stiffness * (u_n * u_n)
            + 0.5 * self.bond_shear_stiffness * jnp.sum(u_s * u_s, axis=-1)
            + 0.5 * self.bond_bending_stiffness * jnp.sum(theta_b * theta_b, axis=-1)
            + 0.5 * self.bond_twisting_stiffness * jnp.sum(theta_t * theta_t, axis=-1)
        )
        bond_energy = jnp.where(valid_mask, integrity * undamaged_bond_energy, 0.0)
        delta_d = jnp.maximum(damage - prev_d, 0.0)
        step_diss = jnp.where(valid_mask, delta_d * undamaged_bond_energy, 0.0)
        next_state = ParallelBondDamageState(
            damage=damage,
            cumulative_dissipated_energy=state.cumulative_dissipated_energy + step_diss,
        )
        successful = (
            jnp.all(jnp.isfinite(total_normal_force))
            & jnp.all(jnp.isfinite(bond_shear_force))
            & jnp.all(jnp.isfinite(damage))
        )
        return ParallelBondDamageEvaluation(
            total_normal_force=total_normal_force,
            contact_normal_force=contact_force,
            bond_normal_force=bond_normal_force,
            bond_shear_force=bond_shear_force,
            bond_bending_moment=bond_bending_moment,
            bond_twisting_moment=bond_twisting_moment,
            yield_ratio=yield_ratio,
            damage=damage,
            bond_broken=bond_broken,
            elastic_energy=contact_energy + bond_energy,
            step_dissipated_energy=step_diss,
            next_state=next_state,
            successful=successful,
        )


# ---------------------------------------------------------------------------
# 9. Frenkel / Parhami–McMeeking Solid-State Viscous Sintering Law
# ---------------------------------------------------------------------------


@final
class SinteringState(StrictModule):
    """Per-contact sintered neck radius state."""

    neck_radius: Array
    active: Array


@final
class SinteringEvaluation(StrictModule):
    """Sintering force, Arrhenius diffusion parameter, neck growth rate, and next state."""

    sintering_force: Array
    capillary_force: Array
    viscous_resistance: Array
    diffusion_parameter: Array
    neck_growth_rate: Array
    next_state: SinteringState
    successful: Array


@final
class ParhamiMcMeekingSinteringLaw(StrictModule, NonTrainableState):
    """Frenkel / Parhami–McMeeking solid-state viscous neck-growth sintering law.

    Uses the standard compression-positive DEM normal convention (matching
    ``EEPANormalLaw``, ``LudingNormalLaw``, ``JKRThorntonNingNormalLaw``, and
    ``CoreShellMeltingContactLaw``): attractive sintering pull is negative and
    ``normal_velocity`` is approach-positive (``d(overlap)/dt > 0`` when centers
    move closer). Evaluates
    ``F_sint = -(9/8) pi gamma_s R* + (pi a_neck^4 / (8 Delta_b)) v_n``
    with Arrhenius grain-boundary diffusivity
    ``Delta_b(T) = (delta_b D_0b Omega / (k_B T)) exp(-Q_b / (R_gas T))``
    and exact Coble-type neck ODE ``da/dt = 18 Delta_b gamma_s R*^2 / a^5``
    integrated analytically via ``a_next = (a^6 + 108 Delta_b gamma_s R*^2 dt)^(1/6)``.
    """

    surface_energy: float = eqx.field(static=True)
    atomic_volume: float = eqx.field(static=True)
    pre_exponential_gb_diffusivity: float = eqx.field(static=True)
    activation_energy: float = eqx.field(static=True)
    gas_constant: float = eqx.field(static=True)
    boltzmann_constant: float = eqx.field(static=True)
    minimum_neck_ratio: float = eqx.field(static=True)
    maximum_neck_ratio: float = eqx.field(static=True)
    law_id: str = eqx.field(static=True)

    def __init__(
        self,
        surface_energy: float,
        atomic_volume: float,
        pre_exponential_gb_diffusivity: float,
        activation_energy: float,
        *,
        gas_constant: float = 8.31446261815324,
        boltzmann_constant: float = 1.380649e-23,
        minimum_neck_ratio: float = 1.0e-3,
        maximum_neck_ratio: float = 0.8,
    ) -> None:
        gamma_s = _validate_positive(surface_energy, "surface_energy")
        omega = _validate_positive(atomic_volume, "atomic_volume")
        d0b = _validate_positive(
            pre_exponential_gb_diffusivity, "pre_exponential_gb_diffusivity"
        )
        qb = _validate_positive(activation_energy, "activation_energy")
        r_gas = _validate_positive(gas_constant, "gas_constant")
        k_b = _validate_positive(boltzmann_constant, "boltzmann_constant")
        min_r = _validate_positive(minimum_neck_ratio, "minimum_neck_ratio")
        max_r = _validate_positive(maximum_neck_ratio, "maximum_neck_ratio")
        if min_r >= max_r:
            raise ValueError(
                "minimum_neck_ratio must be strictly below maximum_neck_ratio."
            )
        self.surface_energy = gamma_s
        self.atomic_volume = omega
        self.pre_exponential_gb_diffusivity = d0b
        self.activation_energy = qb
        self.gas_constant = r_gas
        self.boltzmann_constant = k_b
        self.minimum_neck_ratio = min_r
        self.maximum_neck_ratio = max_r
        self.law_id = canonical_fingerprint(
            {
                "kind": "parhami-mcmeeking-sintering-law",
                "surface_energy": gamma_s,
                "atomic_volume": omega,
                "pre_exponential_gb_diffusivity": d0b,
                "activation_energy": qb,
                "gas_constant": r_gas,
                "boltzmann_constant": k_b,
                "minimum_neck_ratio": min_r,
                "maximum_neck_ratio": max_r,
            }
        )

    def initialize_state(
        self, effective_radius: ArrayLike, /, *, initial_neck_ratio: float | None = None
    ) -> SinteringState:
        r_star = jnp.asarray(effective_radius)
        ratio = (
            self.minimum_neck_ratio
            if initial_neck_ratio is None
            else _validate_positive(initial_neck_ratio, "initial_neck_ratio")
        )
        return SinteringState(
            neck_radius=jnp.maximum(r_star, 0.0) * ratio,
            active=r_star > 0.0,
        )

    def diffusion_parameter(self, temperature: ArrayLike, /) -> Array:
        """Arrhenius grain-boundary diffusion parameter ``Delta_b(T)`` [m^5/(N s)]."""
        temp = jnp.asarray(temperature)
        safe_temp = jnp.maximum(temp, 1.0)
        exponent = jnp.clip(
            -self.activation_energy / (self.gas_constant * safe_temp), -700.0, 0.0
        )
        prefactor = (
            self.pre_exponential_gb_diffusivity
            * self.atomic_volume
            / self.boltzmann_constant
        )
        return jnp.where(temp > 0.0, (prefactor / safe_temp) * jnp.exp(exponent), 0.0)

    def evaluate(
        self,
        effective_radius: ArrayLike,
        normal_velocity: ArrayLike,
        temperature: ArrayLike,
        state: SinteringState,
        step_size: ArrayLike,
        /,
        *,
        valid: ArrayLike | None = None,
    ) -> SinteringEvaluation:
        r_star = jnp.asarray(effective_radius)
        dtype = r_star.dtype
        v_n = jnp.asarray(normal_velocity, dtype=dtype)
        temp = jnp.asarray(temperature, dtype=dtype)
        dt = jnp.asarray(step_size, dtype=dtype)
        valid_mask = (
            jnp.ones(r_star.shape, dtype=jnp.bool_)
            if valid is None
            else jnp.asarray(valid, dtype=jnp.bool_)
        )
        if (
            v_n.shape != r_star.shape
            or temp.shape != r_star.shape
            or valid_mask.shape != r_star.shape
        ):
            raise ValueError(
                "ParhamiMcMeekingSinteringLaw input shapes are incompatible."
            )

        active = valid_mask & state.active & (r_star > 0.0) & (temp > 0.0)
        delta_b = self.diffusion_parameter(temp)
        a_min = self.minimum_neck_ratio * jnp.maximum(r_star, 0.0)
        a_max = self.maximum_neck_ratio * jnp.maximum(r_star, 0.0)
        a_curr = jnp.where(active, jnp.clip(state.neck_radius, a_min, a_max), 0.0)

        capillary = jnp.where(
            active, -(9.0 / 8.0) * jnp.pi * self.surface_energy * r_star, 0.0
        )
        safe_db = jnp.where(delta_b > 0.0, delta_b, 1.0)
        viscous_resistance = jnp.where(
            active & (delta_b > 0.0),
            (jnp.pi * (a_curr**4)) / (8.0 * safe_db),
            0.0,
        )
        sintering_force = jnp.where(active, capillary + viscous_resistance * v_n, 0.0)

        # Analytical integration of da/dt = 18 Delta_b gamma_s R*^2 / a^5.
        safe_a = jnp.where(a_curr > 0.0, a_curr, 1.0)
        below_cap = active & (a_curr < a_max)
        growth_rate = jnp.where(
            below_cap,
            18.0 * delta_b * self.surface_energy * (r_star * r_star) / (safe_a**5),
            0.0,
        )
        a6_next = (a_curr**6) + 108.0 * delta_b * self.surface_energy * (
            r_star * r_star
        ) * jnp.maximum(dt, 0.0)
        a_next = jnp.where(active, jnp.minimum(a6_next ** (1.0 / 6.0), a_max), 0.0)

        next_state = SinteringState(neck_radius=a_next, active=active)
        successful = (
            jnp.all(jnp.isfinite(sintering_force))
            & jnp.all(jnp.isfinite(a_next))
            & jnp.all(~valid_mask | (temp > 0.0))
            & (dt >= 0.0)
        )
        return SinteringEvaluation(
            sintering_force=sintering_force,
            capillary_force=capillary,
            viscous_resistance=viscous_resistance,
            diffusion_parameter=delta_b,
            neck_growth_rate=growth_rate,
            next_state=next_state,
            successful=successful,
        )


# ---------------------------------------------------------------------------
# 10. Core-Shell Melting Contact Law
# ---------------------------------------------------------------------------


@final
class CoreShellMeltingEvaluation(StrictModule):
    """Blended elastic core + molten liquid-shell capillary/viscous bridge response."""

    normal_force: Array
    core_elastic_force: Array
    capillary_force: Array
    viscous_force: Array
    melt_fraction: Array
    left_core_radius: Array
    right_core_radius: Array
    bridge_volume: Array
    active: Array
    successful: Array


@final
class CoreShellMeltingContactLaw(StrictModule, NonTrainableState):
    """Temperature-driven solid-core / molten-shell particle contact law.

    Smoothly maps particle temperature to liquid fraction ``f_melt(T) in [0, 1]``
    over ``[T_solidus, T_liquidus]``, shrinking the elastic solid core radius
    ``R_core = R (1 - f_melt)^(1/3)`` while activating capillary and squeeze-film
    viscous bridge forces in the molten outer shell.
    """

    solidus_temperature: float = eqx.field(static=True)
    liquidus_temperature: float = eqx.field(static=True)
    core_young_modulus: float = eqx.field(static=True)
    melt_surface_tension: float = eqx.field(static=True)
    melt_viscosity: float = eqx.field(static=True)
    contact_angle: float = eqx.field(static=True)
    minimum_lubrication_gap_ratio: float = eqx.field(static=True)
    law_id: str = eqx.field(static=True)

    def __init__(
        self,
        solidus_temperature: float,
        liquidus_temperature: float,
        core_young_modulus: float,
        melt_surface_tension: float,
        melt_viscosity: float,
        *,
        contact_angle: float = 0.0,
        minimum_lubrication_gap_ratio: float = 1.0e-5,
    ) -> None:
        t_s = _validate_positive(solidus_temperature, "solidus_temperature")
        t_l = _validate_positive(liquidus_temperature, "liquidus_temperature")
        if t_l <= t_s:
            raise ValueError("liquidus_temperature must exceed solidus_temperature.")
        e_core = _validate_positive(core_young_modulus, "core_young_modulus")
        gamma = _validate_positive(melt_surface_tension, "melt_surface_tension")
        mu = _validate_positive(melt_viscosity, "melt_viscosity")
        theta = _validate_nonnegative(contact_angle, "contact_angle")
        if theta > 0.5 * np.pi:
            raise ValueError("contact_angle must lie in [0, pi / 2].")
        eps_gap = _validate_positive(
            minimum_lubrication_gap_ratio, "minimum_lubrication_gap_ratio"
        )
        self.solidus_temperature = t_s
        self.liquidus_temperature = t_l
        self.core_young_modulus = e_core
        self.melt_surface_tension = gamma
        self.melt_viscosity = mu
        self.contact_angle = theta
        self.minimum_lubrication_gap_ratio = eps_gap
        self.law_id = canonical_fingerprint(
            {
                "kind": "core-shell-melting-contact-law",
                "solidus_temperature": t_s,
                "liquidus_temperature": t_l,
                "core_young_modulus": e_core,
                "melt_surface_tension": gamma,
                "melt_viscosity": mu,
                "contact_angle": theta,
                "minimum_lubrication_gap_ratio": eps_gap,
            }
        )

    def melt_fraction(self, temperature: ArrayLike, /) -> Array:
        """C^1 smoothstep liquid fraction ``f_melt(T) in [0, 1]``."""
        temp = jnp.asarray(temperature)
        xi = jnp.clip(
            (temp - self.solidus_temperature)
            / (self.liquidus_temperature - self.solidus_temperature),
            0.0,
            1.0,
        )
        return xi * xi * (3.0 - 2.0 * xi)

    def evaluate(
        self,
        center_distance: ArrayLike,
        normal_separation_velocity: ArrayLike,
        left_radius: ArrayLike,
        right_radius: ArrayLike,
        left_temperature: ArrayLike,
        right_temperature: ArrayLike,
        /,
        *,
        valid: ArrayLike | None = None,
    ) -> CoreShellMeltingEvaluation:
        dist = jnp.asarray(center_distance)
        dtype = dist.dtype
        v_n = jnp.asarray(normal_separation_velocity, dtype=dtype)
        r_i = jnp.asarray(left_radius, dtype=dtype)
        r_j = jnp.asarray(right_radius, dtype=dtype)
        t_i = jnp.asarray(left_temperature, dtype=dtype)
        t_j = jnp.asarray(right_temperature, dtype=dtype)
        valid_mask = (
            jnp.ones(dist.shape, dtype=jnp.bool_)
            if valid is None
            else jnp.asarray(valid, dtype=jnp.bool_)
        )
        if any(arr.shape != dist.shape for arr in (v_n, r_i, r_j, t_i, t_j, valid_mask)):
            raise ValueError("CoreShellMeltingContactLaw inputs must share one shape.")

        f_i = self.melt_fraction(t_i)
        f_j = self.melt_fraction(t_j)
        f_melt = 0.5 * (f_i + f_j)

        r_core_i = r_i * jnp.cbrt(jnp.maximum(1.0 - f_i, 0.0))
        r_core_j = r_j * jnp.cbrt(jnp.maximum(1.0 - f_j, 0.0))
        core_sum = r_core_i + r_core_j
        r_core_eff = jnp.where(
            (r_core_i > 0.0) & (r_core_j > 0.0),
            (r_core_i * r_core_j) / jnp.where(core_sum > 0.0, core_sum, 1.0),
            0.0,
        )
        delta_core = jnp.maximum(core_sum - dist, 0.0)
        core_active = valid_mask & (delta_core > 0.0) & (r_core_eff > 0.0)
        core_force = jnp.where(
            core_active,
            (4.0 / 3.0)
            * self.core_young_modulus
            * _safe_sqrt(r_core_eff)
            * (delta_core**1.5),
            0.0,
        )

        # Molten shell bridge mechanics.
        r_sum = r_i + r_j
        r_eff = jnp.where(
            (r_i > 0.0) & (r_j > 0.0),
            (r_i * r_j) / jnp.where(r_sum > 0.0, r_sum, 1.0),
            0.0,
        )
        shell_vol = (4.0 / 3.0) * jnp.pi * (f_i * (r_i**3) + f_j * (r_j**3))
        bridge_volume = 0.25 * shell_vol
        rupture_gap = (1.0 + 0.5 * self.contact_angle) * jnp.cbrt(
            jnp.maximum(bridge_volume, 0.0)
        )
        outer_gap = dist - r_sum
        shell_active = (
            valid_mask & (f_melt > 0.0) & (outer_gap < rupture_gap) & (r_eff > 0.0)
        )
        safe_rupt = jnp.where(rupture_gap > 0.0, rupture_gap, 1.0)
        cap_shape = jnp.clip(1.0 - jnp.maximum(outer_gap, 0.0) / safe_rupt, 0.0, 1.0)
        capillary_force = jnp.where(
            shell_active,
            -f_melt
            * 2.0
            * jnp.pi
            * r_eff
            * self.melt_surface_tension
            * jnp.cos(self.contact_angle)
            * cap_shape,
            0.0,
        )

        # Viscous squeeze-film between solid cores inside molten shell.
        gap_floor = self.minimum_lubrication_gap_ratio * jnp.maximum(r_eff, 1.0e-30)
        core_gap = jnp.maximum(dist - core_sum, gap_floor)
        viscous_force = jnp.where(
            shell_active,
            -f_melt
            * (6.0 * jnp.pi * self.melt_viscosity * (r_eff * r_eff) / core_gap)
            * v_n,
            0.0,
        )

        total_force = core_force + capillary_force + viscous_force
        active = core_active | shell_active
        successful = jnp.all(jnp.isfinite(total_force)) & jnp.all(
            ~valid_mask | ((r_i > 0.0) & (r_j > 0.0) & (dist > 0.0))
        )
        return CoreShellMeltingEvaluation(
            normal_force=total_force,
            core_elastic_force=core_force,
            capillary_force=capillary_force,
            viscous_force=viscous_force,
            melt_fraction=f_melt,
            left_core_radius=r_core_i,
            right_core_radius=r_core_j,
            bridge_volume=jnp.where(shell_active, bridge_volume, 0.0),
            active=active,
            successful=successful,
        )


__all__ = [
    "AntiRatchetingEvaluation",
    "AntiRatchetingState",
    "AntiRatchetingTangentialLaw",
    "BSHPEvaluation",
    "BSHPViscoelasticNormalLaw",
    "BondContactLawKind",
    "CoreShellMeltingContactLaw",
    "CoreShellMeltingEvaluation",
    "EEPAEvaluation",
    "EEPANormalLaw",
    "EEPAState",
    "EPSDRollingEvaluation",
    "EPSDRollingResistanceLaw",
    "EPSDRollingState",
    "JKREvaluation",
    "JKRState",
    "JKRThorntonNingNormalLaw",
    "LudingEvaluation",
    "LudingNormalLaw",
    "LudingState",
    "ParallelBondDamageEvaluation",
    "ParallelBondDamageState",
    "ParallelDamageableBondContactLaw",
    "ParhamiMcMeekingSinteringLaw",
    "SinteringEvaluation",
    "SinteringState",
    "StaticDynamicFrictionEvaluation",
    "StaticDynamicFrictionLaw",
    "StaticDynamicFrictionState",
]
