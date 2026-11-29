#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Single-point two-phase & three-phase unsaturated MPM poromechanics.

Implements:
  - ``SinglePointTwoPhaseMPMPlan``: single-point ``v_s - v_w - p_w`` saturated
    poromechanics (Jassim et al. 2013; Bandara & Soga 2015) with exact closed-form
    2x2 pointwise implicit nodal Darcy drag (unconditionally stable down to
    ``k -> 1e-14 m/s``), pore-water storage updates, and material-segregated
    nodal volumetric smoothing.
  - ``SinglePointUnsaturatedMPMPlan``: three-phase solid-water-gas unsaturated
    poromechanics composing ``VanGenuchtenMualem`` SWCC, Bishop effective stress
    (``chi = S_w``), and local 2x2 coupled ``(Delta p_w, Delta p_g)`` solves via
    ``phydrax.linalg.solve_small_linear(SmallLinearSolvePlan(2), ...)``.
  - ``SeepageFaceHydraulicBoundaryPlan``: complementarity seepage-face
    (``p_w <= 0``, outflow-only ``q_n >= 0``) and infiltration/ponding BCs.
  - ``evaluate_free_surface_bed_transition``: continuous ``n -> 1`` porous-bed to
    free-surface Navier-Stokes drag transition.
  - ``ImmersedBoundaryMPMProjectionPlan``: pre- and post-projection rigid-body
    velocity enforcement eliminating fractional-step slip errors.
"""

from __future__ import annotations

from math import isfinite
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import Tracer
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...linalg import SmallLinearSolvePlan, solve_small_linear
from ...typing import checked
from ..porous_media import VanGenuchtenMualem


_SOLVE2 = SmallLinearSolvePlan(2)


def _scalar_real(value: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(value)
    if array.shape != ():
        raise ValueError(f"{name} must be a finite scalar.")
    if not jnp.issubdtype(array.dtype, jnp.inexact):
        array = array.astype(jnp.float64)
    if isinstance(array, Tracer):
        return eqx.error_if(
            array, ~jnp.isfinite(array), f"{name} must be a finite scalar."
        )
    if not bool(jnp.isfinite(array)):
        raise ValueError(f"{name} must be a finite scalar.")
    return array


def _validate_admissible[T](values: T, invalid: Array, message: str, /) -> T:
    if isinstance(invalid, Tracer):
        return eqx.error_if(values, invalid, message)
    if bool(invalid):
        raise ValueError(message)
    return values


# ---------------------------------------------------------------------------
# 1. SinglePointTwoPhaseMPMPlan (v_s - v_w - p_w)
# ---------------------------------------------------------------------------


@final
class SinglePointTwoPhaseState(StrictModule):
    """Single-point saturated porous mixture state on one material-point set."""

    porosity: Array
    solid_velocity: Array
    fluid_velocity: Array
    pore_pressure: Array


@final
class TwoPhaseNodalMomentumResult(StrictModule):
    """Updated solid and fluid nodal velocities with audited Darcy drag dissipation."""

    solid_velocity: Array
    fluid_velocity: Array
    drag_coefficient: Array
    drag_dissipation: Array
    momentum_conservation_defect: Array
    successful: Array


@final
class TwoPhasePressureUpdateResult(StrictModule):
    """Updated pore-water pressure and porosity from coupled volumetric storage."""

    pore_pressure: Array
    porosity: Array
    pressure_increment: Array
    successful: Array


@final
class SinglePointTwoPhaseMPMPlan(StrictModule, NonTrainableState):
    """Single-point ``v_s - v_w - p_w`` saturated poromechanics MPM plan.

    Nodal momentum balance uses the exact analytical 2x2 implicit Darcy drag
    solution written in cancellation-free mixture/relative form:
      ``m_tot = m_s + m_w``, ``v_bar = (r_s + r_w) / m_tot``,
      ``beta = 1 / (1 + dt * c_d * m_tot / (m_s * m_w))``,
      ``v_s^{n+1} = v_bar + beta * (r_s / m_s - v_bar)``,
      ``v_w^{n+1} = v_bar + beta * (r_w / m_w - v_bar)``.
    This preserves exact mixture momentum and remains unconditionally stable
    down to arbitrarily low permeability (``k -> 1e-14 m/s`` and below).
    """

    fluid_bulk_modulus: Array
    hydraulic_conductivity: Array
    fluid_density: Array
    solid_density: Array
    gravity_magnitude: Array
    volumetric_smoothing_weight: Array
    minimum_porosity: Array
    maximum_porosity: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        fluid_bulk_modulus: ArrayLike,
        hydraulic_conductivity: ArrayLike,
        fluid_density: ArrayLike = 1000.0,
        solid_density: ArrayLike = 2650.0,
        /,
        *,
        gravity_magnitude: ArrayLike = 9.81,
        volumetric_smoothing_weight: ArrayLike = 0.0,
        minimum_porosity: ArrayLike = 1.0e-3,
        maximum_porosity: ArrayLike = 0.999,
    ) -> None:
        kw = _scalar_real(fluid_bulk_modulus, "fluid_bulk_modulus")
        k_hyd = _scalar_real(hydraulic_conductivity, "hydraulic_conductivity")
        rhow = _scalar_real(fluid_density, "fluid_density")
        rhos = _scalar_real(solid_density, "solid_density")
        grav = _scalar_real(gravity_magnitude, "gravity_magnitude")
        alpha = _scalar_real(volumetric_smoothing_weight, "volumetric_smoothing_weight")
        n_min = _scalar_real(minimum_porosity, "minimum_porosity")
        n_max = _scalar_real(maximum_porosity, "maximum_porosity")
        kw, k_hyd, rhow, rhos, grav, alpha, n_min, n_max = _validate_admissible(
            (kw, k_hyd, rhow, rhos, grav, alpha, n_min, n_max),
            (kw <= 0.0)
            | (k_hyd <= 0.0)
            | (rhow <= 0.0)
            | (rhos <= 0.0)
            | (grav <= 0.0)
            | (alpha < 0.0)
            | (alpha > 1.0)
            | (n_min <= 0.0)
            | (n_max >= 1.0)
            | (n_min >= n_max),
            "Two-phase poromechanics parameters are inadmissible.",
        )
        self.fluid_bulk_modulus = kw
        self.hydraulic_conductivity = k_hyd
        self.fluid_density = rhow
        self.solid_density = rhos
        self.gravity_magnitude = grav
        self.volumetric_smoothing_weight = alpha
        self.minimum_porosity = n_min
        self.maximum_porosity = n_max
        self.plan_id = canonical_fingerprint(
            {
                "kind": "single-point-two-phase-mpm",
                "formulation": "vs-vw-pw-implicit-nodal-darcy-drag",
            }
        )

    def darcy_drag_coefficient(
        self,
        porosity: ArrayLike,
        nodal_volume: ArrayLike,
        /,
        *,
        hydraulic_conductivity: ArrayLike | None = None,
    ) -> Array:
        """Compute nodal Darcy drag coefficient ``c_d = V * n^2 * rho_w * g / k``."""
        n = jnp.asarray(porosity)
        if not jnp.issubdtype(n.dtype, jnp.inexact):
            n = n.astype(jnp.float64)
        dtype = n.dtype
        vol = jnp.broadcast_to(jnp.asarray(nodal_volume, dtype=dtype), n.shape)
        k_hyd = (
            self.hydraulic_conductivity.astype(dtype)
            if hydraulic_conductivity is None
            else jnp.broadcast_to(
                jnp.asarray(hydraulic_conductivity, dtype=dtype), n.shape
            )
        )
        return (
            vol
            * n
            * n
            * self.fluid_density.astype(dtype)
            * self.gravity_magnitude.astype(dtype)
            / k_hyd
        )

    def solve_nodal_momentum(
        self,
        solid_mass: ArrayLike,
        fluid_mass: ArrayLike,
        solid_velocity: ArrayLike,
        fluid_velocity: ArrayLike,
        solid_force: ArrayLike,
        fluid_force: ArrayLike,
        porosity: ArrayLike,
        nodal_volume: ArrayLike,
        step_size: ArrayLike,
        /,
        *,
        hydraulic_conductivity: ArrayLike | None = None,
    ) -> TwoPhaseNodalMomentumResult:
        """Exact analytical 2x2 pointwise implicit nodal Darcy drag velocity update."""
        vs = jnp.asarray(solid_velocity)
        if not jnp.issubdtype(vs.dtype, jnp.inexact):
            vs = vs.astype(jnp.float64)
        dtype = vs.dtype
        vw = jnp.asarray(fluid_velocity, dtype=dtype)
        fs = jnp.asarray(solid_force, dtype=dtype)
        fw = jnp.asarray(fluid_force, dtype=dtype)
        ms = jnp.asarray(solid_mass, dtype=dtype)
        mw = jnp.asarray(fluid_mass, dtype=dtype)
        n = jnp.asarray(porosity, dtype=dtype)
        vol = jnp.asarray(nodal_volume, dtype=dtype)
        dt = jnp.asarray(step_size, dtype=dtype)

        if vw.shape != vs.shape or fs.shape != vs.shape or fw.shape != vs.shape:
            raise ValueError("Solid and fluid nodal vectors must share shape.")
        node_shape = vs.shape[:-1]
        if (
            ms.shape != node_shape
            or mw.shape != node_shape
            or n.shape != node_shape
            or vol.shape != node_shape
        ):
            raise ValueError("Nodal scalar arrays must match leading velocity shape.")

        k_hyd = (
            jnp.broadcast_to(self.hydraulic_conductivity.astype(dtype), n.shape)
            if hydraulic_conductivity is None
            else jnp.broadcast_to(
                jnp.asarray(hydraulic_conductivity, dtype=dtype), n.shape
            )
        )
        inputs_valid = (
            jnp.all(jnp.isfinite(n) & (n > 0.0) & (n <= 1.0))
            & jnp.all(jnp.isfinite(vol) & (vol >= 0.0))
            & jnp.all(jnp.isfinite(k_hyd) & (k_hyd > 0.0))
            & jnp.all(jnp.isfinite(ms) & (ms >= 0.0))
            & jnp.all(jnp.isfinite(mw) & (mw >= 0.0))
        )
        safe_k = jnp.where(k_hyd > 0.0, k_hyd, jnp.ones_like(k_hyd))
        safe_vol = jnp.where(vol >= 0.0, vol, jnp.zeros_like(vol))
        safe_n = jnp.where((n > 0.0) & (n <= 1.0), n, jnp.ones_like(n))
        c_d = self.darcy_drag_coefficient(safe_n, safe_vol, hydraulic_conductivity=safe_k)
        both_active = (ms > 0.0) & (mw > 0.0)
        only_solid = (ms > 0.0) & ~(mw > 0.0)
        only_fluid = (mw > 0.0) & ~(ms > 0.0)

        safe_ms = jnp.where(ms > 0.0, ms, jnp.ones_like(ms))
        safe_mw = jnp.where(mw > 0.0, mw, jnp.ones_like(mw))
        r_s = ms[..., None] * vs + dt * fs
        r_w = mw[..., None] * vw + dt * fw

        m_tot = safe_ms + safe_mw
        v_bar = (r_s + r_w) / m_tot[..., None]
        vs_star = r_s / safe_ms[..., None]
        vw_star = r_w / safe_mw[..., None]

        # Dimensionless drag stiffness: unconditionally finite even as k -> 0.
        reduced_mass = (safe_ms * safe_mw) / m_tot
        stiffness = dt * c_d / reduced_mass
        beta = 1.0 / (1.0 + jnp.maximum(stiffness, 0.0))

        vs_coupled = v_bar + beta[..., None] * (vs_star - v_bar)
        vw_coupled = v_bar + beta[..., None] * (vw_star - v_bar)

        vs_next = jnp.where(
            both_active[..., None],
            vs_coupled,
            jnp.where(only_solid[..., None], vs_star, jnp.zeros_like(vs)),
        )
        vw_next = jnp.where(
            both_active[..., None],
            vw_coupled,
            jnp.where(only_fluid[..., None], vw_star, jnp.zeros_like(vw)),
        )

        rel_v = vw_next - vs_next
        drag_dissipation = jnp.where(
            both_active,
            dt * c_d * jnp.sum(rel_v * rel_v, axis=-1),
            jnp.zeros_like(c_d),
        )
        target_mom = jnp.where(
            (ms > 0.0)[..., None], r_s, jnp.zeros_like(r_s)
        ) + jnp.where((mw > 0.0)[..., None], r_w, jnp.zeros_like(r_w))
        actual_mom = ms[..., None] * vs_next + mw[..., None] * vw_next
        mom_defect = jnp.max(jnp.abs(actual_mom - target_mom))

        successful = (
            inputs_valid
            & jnp.isfinite(dt)
            & (dt >= 0.0)
            & jnp.all(jnp.isfinite(vs_next))
            & jnp.all(jnp.isfinite(vw_next))
            & jnp.all(jnp.isfinite(drag_dissipation))
            & jnp.all(drag_dissipation >= 0.0)
        )
        return TwoPhaseNodalMomentumResult(
            solid_velocity=jnp.where(successful, vs_next, vs),
            fluid_velocity=jnp.where(successful, vw_next, vw),
            drag_coefficient=jnp.where(successful, c_d, jnp.zeros_like(c_d)),
            drag_dissipation=jnp.where(
                successful, drag_dissipation, jnp.zeros_like(drag_dissipation)
            ),
            momentum_conservation_defect=jnp.where(
                successful, mom_defect, jnp.zeros_like(mom_defect)
            ),
            successful=successful,
        )

    def update_pore_pressure(
        self,
        pore_pressure: ArrayLike,
        porosity: ArrayLike,
        solid_divergence: ArrayLike,
        fluid_divergence: ArrayLike,
        step_size: ArrayLike,
        /,
        *,
        weights: ArrayLike | None = None,
        particle_volume: ArrayLike | None = None,
        material_ids: ArrayLike | None = None,
        smoothing_weight: ArrayLike | None = None,
        material_count: int | None = None,
    ) -> TwoPhasePressureUpdateResult:
        """Update ``p_w`` via ``dp_w = -(K_w / n) [(1 - n) div v_s + n div v_w] dt``."""
        pw = jnp.asarray(pore_pressure)
        if not jnp.issubdtype(pw.dtype, jnp.inexact):
            pw = pw.astype(jnp.float64)
        dtype = pw.dtype
        n = jnp.asarray(porosity, dtype=dtype)
        div_s = jnp.asarray(solid_divergence, dtype=dtype)
        div_w = jnp.asarray(fluid_divergence, dtype=dtype)
        dt = jnp.asarray(step_size, dtype=dtype)

        kw = self.fluid_bulk_modulus.astype(dtype)
        n_valid = (n > 0.0) & (n < 1.0)
        safe_n = jnp.where(n_valid, n, jnp.full_like(n, 0.5))
        dp_w = -(kw / safe_n) * ((1.0 - safe_n) * div_s + safe_n * div_w) * dt
        pw_next = pw + dp_w
        n_next = jnp.clip(
            safe_n + (1.0 - safe_n) * div_s * dt,
            self.minimum_porosity.astype(dtype),
            self.maximum_porosity.astype(dtype),
        )

        alpha = (
            self.volumetric_smoothing_weight.astype(dtype)
            if smoothing_weight is None
            else jnp.asarray(smoothing_weight, dtype=dtype)
        )
        if (
            weights is not None
            and particle_volume is not None
            and material_ids is not None
        ):
            pw_next = self.smooth_pore_pressure_by_material(
                pw_next,
                weights,
                particle_volume,
                material_ids,
                alpha=alpha,
                material_count=material_count,
            )

        successful = (
            jnp.all(n_valid)
            & jnp.isfinite(dt)
            & (dt >= 0.0)
            & jnp.all(jnp.isfinite(pw_next))
            & jnp.all(jnp.isfinite(n_next))
        )
        return TwoPhasePressureUpdateResult(
            pore_pressure=jnp.where(successful, pw_next, pw),
            porosity=jnp.where(successful, n_next, n),
            pressure_increment=jnp.where(successful, pw_next - pw, jnp.zeros_like(pw)),
            successful=successful,
        )

    def smooth_pore_pressure_by_material(
        self,
        pore_pressure: ArrayLike,
        weights: ArrayLike,
        particle_volume: ArrayLike,
        material_ids: ArrayLike,
        /,
        *,
        alpha: ArrayLike | None = None,
        material_count: int | None = None,
    ) -> Array:
        """Material-segregated nodal volumetric smoothing in ``O(M * N)`` memory.

        Accumulates per-material nodal volumes and volume-weighted pressures via
        ``jax.ops.segment_sum`` without allocating a dense ``(P, P)`` particle
        matrix. Passing ``material_count`` bounds JIT scratch to ``(M, N)``.
        """
        pw = jnp.asarray(pore_pressure)
        dtype = pw.dtype
        w = jnp.asarray(weights, dtype=dtype)
        vol = jnp.asarray(particle_volume, dtype=dtype)
        mats = jnp.asarray(material_ids, dtype=jnp.int32)
        blend = (
            self.volumetric_smoothing_weight.astype(dtype)
            if alpha is None
            else jnp.asarray(alpha, dtype=dtype)
        )
        if (
            w.ndim != 2
            or pw.shape != (w.shape[0],)
            or vol.shape != pw.shape
            or mats.shape != pw.shape
        ):
            raise ValueError("Smoothing inputs must align with weights shape (P, N).")
        n_particles = w.shape[0]
        if n_particles == 0:
            return pw

        if material_count is not None:
            m_count = int(material_count)
            if m_count <= 0:
                raise ValueError("material_count must be strictly positive.")
            mats = _validate_admissible(
                mats,
                jnp.any((mats < 0) | (mats >= m_count)),
                "material_ids must lie in [0, material_count).",
            )
            slots = mats
        elif not isinstance(mats, Tracer):
            unique_ids, inv_slots = np.unique(
                np.asarray(mats, dtype=np.int32), return_inverse=True
            )
            m_count = int(unique_ids.size)
            slots = jnp.asarray(inv_slots, dtype=jnp.int32)
        else:
            # Traced fallback without material_count: sort-based contiguous slot IDs
            # in O(P log P) time and O(P * N) memory (never O(P^2)).
            order = jnp.argsort(mats)
            sorted_mats = mats[order]
            is_new = jnp.concatenate(
                (
                    jnp.asarray([False], dtype=jnp.bool_),
                    sorted_mats[1:] != sorted_mats[:-1],
                )
            )
            sorted_slots = jnp.cumsum(is_new, dtype=jnp.int32)
            slots = jnp.empty_like(sorted_slots).at[order].set(sorted_slots)
            m_count = n_particles

        wv = w * vol[:, None]
        mat_node_vol = jax.ops.segment_sum(wv, slots, num_segments=m_count)
        mat_node_pv = jax.ops.segment_sum(wv * pw[:, None], slots, num_segments=m_count)
        has_vol = mat_node_vol > 0.0
        mat_node_p = jnp.where(
            has_vol,
            mat_node_pv / jnp.where(has_vol, mat_node_vol, jnp.ones_like(mat_node_vol)),
            jnp.zeros_like(mat_node_vol),
        )

        def _gather_particle(w_p: Array, pw_p: Array, slot_p: Array) -> Array:
            node_p = jnp.where(has_vol[slot_p], mat_node_p[slot_p], pw_p)
            return jnp.sum(w_p * node_p)

        pw_smooth = jax.vmap(_gather_particle)(w, pw, slots)
        return (1.0 - blend) * pw + blend * pw_smooth


# ---------------------------------------------------------------------------
# 2. SinglePointUnsaturatedMPMPlan (3-phase solid-water-gas)
# ---------------------------------------------------------------------------


@final
class UnsaturatedRetentionEvaluation(StrictModule):
    """Evaluated van Genuchten-Mualem SWCC and gas-phase relative permeability."""

    suction: Array
    saturation: Array
    effective_saturation: Array
    water_relative_permeability: Array
    gas_relative_permeability: Array
    retention_slope: Array


@final
class UnsaturatedPressureBalanceResult(StrictModule):
    """Updated ``(p_w, p_g)`` from local 2x2 coupled pore-pressure storage solve."""

    water_pressure: Array
    gas_pressure: Array
    delta_water_pressure: Array
    delta_gas_pressure: Array
    saturation: Array
    bishop_effective_pressure: Array
    condition_estimate: Array
    successful: Array


@final
class SinglePointUnsaturatedMPMPlan(StrictModule, NonTrainableState):
    """Three-phase solid-water-gas unsaturated MPM poromechanics plan.

    Composes Phydrax's ``VanGenuchtenMualem`` SWCC for ``S_w(s)`` and relative
    permeabilities ``(k_rw, k_rg)``, Bishop effective stress
    ``sigma' = sigma + (S_w p_w + (1 - S_w) p_g) I``, and solves the local 2x2
    coupled ``(Delta p_w, Delta p_g)`` storage balance using
    ``phydrax.linalg.solve_small_linear(SmallLinearSolvePlan(2), ...)``.
    """

    retention: VanGenuchtenMualem
    water_bulk_modulus: Array
    atmospheric_pressure: Array
    minimum_gas_bulk_modulus: Array
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        retention: VanGenuchtenMualem,
        water_bulk_modulus: ArrayLike = 2.2e9,
        *,
        atmospheric_pressure: ArrayLike = 101325.0,
        minimum_gas_bulk_modulus: ArrayLike = 1000.0,
    ) -> None:
        kw = _scalar_real(water_bulk_modulus, "water_bulk_modulus")
        patm = _scalar_real(atmospheric_pressure, "atmospheric_pressure")
        kg_min = _scalar_real(minimum_gas_bulk_modulus, "minimum_gas_bulk_modulus")
        kw, patm, kg_min = _validate_admissible(
            (kw, patm, kg_min),
            (kw <= 0.0) | (patm <= 0.0) | (kg_min <= 0.0),
            "Unsaturated poromechanics moduli must be positive.",
        )
        self.retention = retention
        self.water_bulk_modulus = kw
        self.atmospheric_pressure = patm
        self.minimum_gas_bulk_modulus = kg_min
        self.plan_id = canonical_fingerprint(
            {
                "kind": "single-point-unsaturated-mpm",
                "swcc": "van-genuchten-mualem",
                "effective_stress": "bishop-chi-equals-sw",
                "storage_solve": _SOLVE2.plan_id,
            }
        )

    def evaluate_retention(
        self, water_pressure: ArrayLike, gas_pressure: ArrayLike, /
    ) -> UnsaturatedRetentionEvaluation:
        """Evaluate ``S_w(s)``, ``(k_rw, k_rg)``, and ``C_s = dS_w / d(p_w - p_g)``."""
        pw = jnp.asarray(water_pressure)
        if not jnp.issubdtype(pw.dtype, jnp.inexact):
            pw = pw.astype(jnp.float64)
        dtype = pw.dtype
        pg = jnp.broadcast_to(jnp.asarray(gas_pressure, dtype=dtype), pw.shape)
        p_gauge = pw - pg
        suction = pg - pw
        sat = self.retention.saturation(p_gauge).astype(dtype)
        se = self.retention.effective_saturation(p_gauge).astype(dtype)
        k_rw = self.retention.relative_permeability(p_gauge).astype(dtype)

        # Mualem-van Genuchten gas relative permeability: (1 - Se)^0.5 * (1 - Se^(1/m))^(2m).
        m = self.retention.m.astype(dtype)
        one_minus_se = jnp.clip(1.0 - se, 0.0, 1.0)
        se_clipped = jnp.clip(se, 0.0, 1.0)
        se_pos = se_clipped > 0.0
        se_pow = jnp.where(
            se_pos,
            jnp.where(se_pos, se_clipped, 1.0) ** (1.0 / m),
            jnp.zeros_like(se_clipped),
        )
        bracket = jnp.clip(1.0 - se_pow, 0.0, 1.0)
        br_pos = bracket > 0.0
        oms_pos = one_minus_se > 0.0
        sqrt_oms = jnp.where(
            oms_pos,
            jnp.sqrt(jnp.where(oms_pos, one_minus_se, jnp.ones_like(one_minus_se))),
            jnp.zeros_like(one_minus_se),
        )
        k_rg = sqrt_oms * jnp.where(
            br_pos,
            jnp.where(br_pos, bracket, jnp.ones_like(bracket)) ** (2.0 * m),
            jnp.zeros_like(bracket),
        )
        k_rg = jnp.where(p_gauge >= 0.0, jnp.zeros_like(k_rg), k_rg)

        def scalar_sat(p_val: Array) -> Array:
            return self.retention.saturation(p_val).astype(dtype)

        slope = jax.vmap(jax.grad(scalar_sat))(p_gauge.reshape((-1,))).reshape(pw.shape)
        slope = jnp.maximum(jnp.where(p_gauge >= 0.0, jnp.zeros_like(slope), slope), 0.0)
        return UnsaturatedRetentionEvaluation(
            suction=suction,
            saturation=sat,
            effective_saturation=se,
            water_relative_permeability=k_rw,
            gas_relative_permeability=k_rg,
            retention_slope=slope,
        )

    def bishop_effective_stress(
        self,
        total_stress: ArrayLike,
        water_pressure: ArrayLike,
        gas_pressure: ArrayLike,
        /,
    ) -> tuple[Array, Array]:
        """Return ``sigma' = sigma + (S_w p_w + (1 - S_w) p_g) I`` and ``chi = S_w``."""
        sigma = jnp.asarray(total_stress)
        dtype = sigma.dtype
        if sigma.ndim < 2 or sigma.shape[-1] != sigma.shape[-2]:
            raise ValueError("total_stress must end in a square tensor.")
        batch = sigma.shape[:-2]
        pw = jnp.broadcast_to(jnp.asarray(water_pressure, dtype=dtype), batch)
        pg = jnp.broadcast_to(jnp.asarray(gas_pressure, dtype=dtype), batch)
        ret = self.evaluate_retention(pw, pg)
        chi = ret.saturation
        p_eff = chi * pw + (1.0 - chi) * pg
        dim = sigma.shape[-1]
        identity = jnp.broadcast_to(jnp.eye(dim, dtype=dtype), sigma.shape)
        return sigma + p_eff[..., None, None] * identity, chi

    def update_pore_pressures(
        self,
        water_pressure: ArrayLike,
        gas_pressure: ArrayLike,
        porosity: ArrayLike,
        solid_divergence: ArrayLike,
        water_divergence: ArrayLike,
        gas_divergence: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> UnsaturatedPressureBalanceResult:
        """Solve local 2x2 coupled ``(Delta p_w, Delta p_g)`` storage balance."""
        pw = jnp.asarray(water_pressure)
        if not jnp.issubdtype(pw.dtype, jnp.inexact):
            pw = pw.astype(jnp.float64)
        dtype = pw.dtype
        shape = pw.shape
        pg = jnp.broadcast_to(jnp.asarray(gas_pressure, dtype=dtype), shape)
        n = jnp.broadcast_to(jnp.asarray(porosity, dtype=dtype), shape)
        div_s = jnp.broadcast_to(jnp.asarray(solid_divergence, dtype=dtype), shape)
        div_w = jnp.broadcast_to(jnp.asarray(water_divergence, dtype=dtype), shape)
        div_g = jnp.broadcast_to(jnp.asarray(gas_divergence, dtype=dtype), shape)
        dt = jnp.asarray(step_size, dtype=dtype)

        kw = self.water_bulk_modulus.astype(dtype)
        patm = self.atmospheric_pressure.astype(dtype)
        kg_min = self.minimum_gas_bulk_modulus.astype(dtype)

        def solve_point(
            pw_i: Array,
            pg_i: Array,
            n_i: Array,
            ds_i: Array,
            dw_i: Array,
            dg_i: Array,
        ) -> tuple[Array, Array, Array, Array, Array]:
            ret = self.evaluate_retention(pw_i, pg_i)
            sw = ret.saturation
            c_s = ret.retention_slope
            kg = jnp.maximum(pg_i + patm, kg_min)
            n_ok = (n_i > 0.0) & (n_i < 1.0)
            safe_n = jnp.where(n_ok, n_i, jnp.asarray(0.5, dtype=dtype))

            rhs_w = -sw * ((1.0 - safe_n) * ds_i + safe_n * dw_i) * dt
            rhs_g = -(1.0 - sw) * ((1.0 - safe_n) * ds_i + safe_n * dg_i) * dt
            rhs = jnp.stack((rhs_w, rhs_g))

            a00 = safe_n * (sw / kw + c_s)
            a01 = -safe_n * c_s
            a11 = safe_n * ((1.0 - sw) / kg + c_s)

            # Fully saturated limit: gas decoupled (dp_g = 0), pure water storage.
            saturated = (1.0 - sw) <= 1.0e-12
            mat = jnp.where(
                saturated,
                jnp.stack(
                    (
                        jnp.stack((safe_n / kw, jnp.zeros_like(safe_n))),
                        jnp.stack((jnp.zeros_like(safe_n), jnp.ones_like(safe_n))),
                    )
                ),
                jnp.stack((jnp.stack((a00, a01)), jnp.stack((a01, a11)))),
            )
            rhs_eff = jnp.where(saturated, jnp.stack((rhs_w, jnp.zeros_like(rhs_w))), rhs)
            solved = solve_small_linear(_SOLVE2, mat, rhs_eff)
            dp_w = solved.value[0]
            dp_g = solved.value[1]
            ok = (
                n_ok
                & solved.successful
                & jnp.isfinite(dp_w)
                & jnp.isfinite(dp_g)
                & jnp.isfinite(dt)
                & (dt >= 0.0)
            )
            return dp_w, dp_g, sw, solved.condition_estimate, ok

        dp_w, dp_g, _, cond_est, ok = jax.vmap(solve_point)(
            pw.reshape((-1,)),
            pg.reshape((-1,)),
            n.reshape((-1,)),
            div_s.reshape((-1,)),
            div_w.reshape((-1,)),
            div_g.reshape((-1,)),
        )
        dp_w = dp_w.reshape(shape)
        dp_g = dp_g.reshape(shape)
        ok = ok.reshape(shape)
        pw_next = jnp.where(ok, pw + dp_w, pw)
        pg_next = jnp.where(ok, pg + dp_g, pg)
        ret_next = self.evaluate_retention(pw_next, pg_next)
        p_bishop = ret_next.saturation * pw_next + (1.0 - ret_next.saturation) * pg_next
        return UnsaturatedPressureBalanceResult(
            water_pressure=pw_next,
            gas_pressure=pg_next,
            delta_water_pressure=jnp.where(ok, dp_w, jnp.zeros_like(pw)),
            delta_gas_pressure=jnp.where(ok, dp_g, jnp.zeros_like(pg)),
            saturation=ret_next.saturation,
            bishop_effective_pressure=p_bishop,
            condition_estimate=cond_est.reshape(shape),
            successful=ok,
        )


# ---------------------------------------------------------------------------
# 3. SeepageFaceHydraulicBoundaryPlan
# ---------------------------------------------------------------------------


@final
class SeepageFaceBoundaryResult(StrictModule):
    """Enforced seepage-face complementarity and infiltration/ponding BCs."""

    pore_pressure: Array
    normal_flux: Array
    runoff_flux: Array
    seepage_active: Array
    ponding_active: Array
    successful: Array


@final
class SeepageFaceHydraulicBoundaryPlan(StrictModule, NonTrainableState):
    """Hydraulic seepage-face (``p_w <= 0``, outflow ``q_n >= 0``) & infiltration BCs.

    Convention: ``normal_flux`` is positive outward across the boundary.
      - On ``seepage_mask`` nodes: enforces complementarity ``p_w <= 0``,
        ``q_n >= 0``, ``p_w * q_n = 0`` (prevents non-physical inflow on an
        unsaturated seepage face while permitting drainage whenever ``p_w > 0``).
      - On ``infiltration_mask`` nodes: prescribes inward flux ``q_in >= 0``
        (``q_n = -q_in``) unless pore pressure exceeds ``ponding_pressure``, in
        which case pressure caps at ``ponding_pressure`` and excess becomes
        surface ``runoff_flux >= 0``.
    """

    seepage_mask: Array
    infiltration_mask: Array
    infiltration_flux: Array
    ponding_pressure: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        seepage_mask: ArrayLike,
        *,
        infiltration_mask: ArrayLike | None = None,
        infiltration_flux: ArrayLike = 0.0,
        ponding_pressure: ArrayLike = 0.0,
    ) -> None:
        s_mask_host = np.asarray(seepage_mask, dtype=np.bool_)
        i_mask_host = (
            np.zeros_like(s_mask_host)
            if infiltration_mask is None
            else np.asarray(infiltration_mask, dtype=np.bool_)
        )
        if i_mask_host.shape != s_mask_host.shape:
            raise ValueError("Seepage and infiltration masks must share shape.")
        if bool(np.any(s_mask_host & i_mask_host)):
            raise ValueError("A boundary node cannot be both seepage and infiltration.")
        s_mask = jnp.asarray(s_mask_host, dtype=jnp.bool_)
        i_mask = jnp.asarray(i_mask_host, dtype=jnp.bool_)
        q_in = jnp.broadcast_to(
            jnp.asarray(infiltration_flux, dtype=jnp.float64), s_mask.shape
        )
        p_pond = _scalar_real(ponding_pressure, "ponding_pressure")
        q_in, p_pond = _validate_admissible(
            (q_in, p_pond),
            jnp.any(~jnp.isfinite(q_in) | (q_in < 0.0)) | (p_pond < 0.0),
            "Infiltration flux and ponding pressure must be nonnegative.",
        )
        self.seepage_mask = s_mask
        self.infiltration_mask = i_mask
        self.infiltration_flux = q_in
        self.ponding_pressure = p_pond
        self.plan_id = canonical_fingerprint(
            {
                "kind": "seepage-face-hydraulic-boundary",
                "shape": s_mask.shape,
                "seepage_mask": array_tree_fingerprint(s_mask_host),
                "infiltration_mask": array_tree_fingerprint(i_mask_host),
            }
        )

    def apply(
        self,
        trial_pore_pressure: ArrayLike,
        trial_normal_flux: ArrayLike,
        *,
        hydraulic_conductance: ArrayLike = 1.0,
    ) -> SeepageFaceBoundaryResult:
        pw = jnp.asarray(trial_pore_pressure)
        if not jnp.issubdtype(pw.dtype, jnp.inexact):
            pw = pw.astype(jnp.float64)
        dtype = pw.dtype
        q_n = jnp.asarray(trial_normal_flux, dtype=dtype)
        if pw.shape != self.seepage_mask.shape or q_n.shape != self.seepage_mask.shape:
            raise ValueError("Trial pressure and flux must match boundary mask shape.")
        cond = jnp.broadcast_to(jnp.asarray(hydraulic_conductance, dtype=dtype), pw.shape)
        zero = jnp.zeros_like(pw)

        # Seepage face: if pw > 0, clamp pw = 0 and allow outflow q_n = max(q_n, cond * pw) >= 0.
        seepage_active = self.seepage_mask & (pw > 0.0)
        seepage_pw = jnp.where(seepage_active, zero, pw)
        seepage_qn = jnp.where(seepage_active, jnp.maximum(q_n, cond * pw), zero)

        # Infiltration face: prescribe q_n = -q_in unless ponding (pw > p_pond).
        q_in = self.infiltration_flux.astype(dtype)
        p_pond = self.ponding_pressure.astype(dtype)
        ponding_active = self.infiltration_mask & (pw > p_pond)
        infil_pw = jnp.where(ponding_active, p_pond, pw)
        infil_actual_in = jnp.where(
            ponding_active, jnp.maximum(q_in - cond * (pw - p_pond), zero), q_in
        )
        infil_qn = -infil_actual_in
        runoff = jnp.where(
            ponding_active, jnp.maximum(q_in - infil_actual_in, zero), zero
        )

        out_pw = jnp.where(
            self.seepage_mask,
            seepage_pw,
            jnp.where(self.infiltration_mask, infil_pw, pw),
        )
        out_qn = jnp.where(
            self.seepage_mask,
            seepage_qn,
            jnp.where(self.infiltration_mask, infil_qn, q_n),
        )
        successful = (
            jnp.all(jnp.isfinite(out_pw))
            & jnp.all(jnp.isfinite(out_qn))
            & jnp.all(jnp.isfinite(runoff))
            & jnp.all(cond > 0.0)
        )
        return SeepageFaceBoundaryResult(
            pore_pressure=out_pw,
            normal_flux=out_qn,
            runoff_flux=runoff,
            seepage_active=seepage_active,
            ponding_active=ponding_active,
            successful=successful,
        )


# ---------------------------------------------------------------------------
# 4. Double-Point Free-Surface <-> Porous-Bed Transition
# ---------------------------------------------------------------------------


@final
class FreeSurfaceBedTransitionResult(StrictModule):
    """Continuous porous-bed to free-surface Navier-Stokes drag transition state."""

    porosity: Array
    solid_fraction: Array
    darcy_drag_coefficient: Array
    inertial_drag_coefficient: Array
    total_drag_coefficient: Array
    regime_code: Array
    successful: Array


def evaluate_free_surface_bed_transition(
    porosity: ArrayLike,
    relative_speed: ArrayLike,
    fluid_viscosity: ArrayLike,
    fluid_density: ArrayLike,
    grain_diameter: ArrayLike,
    /,
    *,
    free_surface_porosity_threshold: float = 0.999,
    transition_porosity_threshold: float = 0.75,
    minimum_porosity: float = 1.0e-3,
) -> FreeSurfaceBedTransitionResult:
    """Evaluate smooth ``n -> 1`` Ergun/Kozeny-Carman porous-to-fluid drag transition.

    As porosity ``n -> 1`` (solid fraction ``1 - n -> 0``), both the viscous
    Kozeny-Carman drag ``180 mu (1 - n)^2 / (n^3 d_p^2)`` and the Ergun inertial
    drag ``1.75 rho_f (1 - n) |v_w - v_s| / d_p`` vanish continuously to zero,
    recovering pure Navier-Stokes free-surface fluid dynamics without switches.
    Regime codes: ``0`` porous bed, ``1`` dilute transition, ``2`` pure fluid.
    """
    n = jnp.asarray(porosity)
    if not jnp.issubdtype(n.dtype, jnp.inexact):
        n = n.astype(jnp.float64)
    dtype = n.dtype
    speed = jnp.broadcast_to(jnp.asarray(relative_speed, dtype=dtype), n.shape)
    mu = jnp.asarray(fluid_viscosity, dtype=dtype)
    rho_f = jnp.asarray(fluid_density, dtype=dtype)
    d_p = jnp.asarray(grain_diameter, dtype=dtype)

    valid_n = jnp.isfinite(n) & (n >= minimum_porosity) & (n <= 1.0)
    safe_n = jnp.clip(jnp.where(valid_n, n, 1.0), minimum_porosity, 1.0)
    phi_s = jnp.maximum(1.0 - safe_n, 0.0)
    darcy_cd = 180.0 * mu * (phi_s * phi_s) / (safe_n * safe_n * safe_n * d_p * d_p)
    inertial_cd = 1.75 * rho_f * phi_s * jnp.abs(speed) / d_p
    total_cd = darcy_cd + inertial_cd

    regime = jnp.where(
        safe_n >= free_surface_porosity_threshold,
        2,
        jnp.where(safe_n >= transition_porosity_threshold, 1, 0),
    ).astype(jnp.int32)
    successful = (
        jnp.all(valid_n)
        & jnp.all(jnp.isfinite(speed))
        & jnp.isfinite(mu)
        & (mu >= 0.0)
        & jnp.isfinite(rho_f)
        & (rho_f > 0.0)
        & jnp.isfinite(d_p)
        & (d_p > 0.0)
    )
    return FreeSurfaceBedTransitionResult(
        porosity=safe_n,
        solid_fraction=phi_s,
        darcy_drag_coefficient=jnp.where(valid_n, darcy_cd, 0.0),
        inertial_drag_coefficient=jnp.where(valid_n, inertial_cd, 0.0),
        total_drag_coefficient=jnp.where(valid_n, total_cd, 0.0),
        regime_code=regime,
        successful=successful,
    )


# ---------------------------------------------------------------------------
# 5. Pre/Post-Projection IBM Rigid Coupling
# ---------------------------------------------------------------------------


@final
class IBMVelocityProjectionResult(StrictModule):
    """Enforced rigid-body immersed-boundary velocity and audited reaction impulse."""

    velocity: Array
    impulse: Array
    rigid_reaction_force: Array
    maximum_slip_error: Array
    successful: Array


@final
class ImmersedBoundaryMPMProjectionPlan(StrictModule, NonTrainableState):
    """Pre- and post-pressure-projection IBM rigid-body velocity enforcement.

    Applying ``pre_project_velocity`` before the pore-pressure projection step
    and ``post_project_velocity`` after the pressure gradient update eliminates
    fractional-step velocity slip on immersed rigid bodies while accumulating
    exact hydrodynamic/contact reaction impulse.
    """

    sharp_threshold: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(self, *, sharp_threshold: float = 0.0) -> None:
        thresh = float(sharp_threshold)
        if not isfinite(thresh) or thresh < 0.0 or thresh > 1.0:
            raise ValueError("sharp_threshold must lie in [0, 1].")
        self.sharp_threshold = thresh
        self.plan_id = canonical_fingerprint(
            {"kind": "immersed-boundary-mpm-projection", "sharp_threshold": thresh}
        )

    def _effective_alpha(self, solid_volume_fraction: Array) -> Array:
        alpha = jnp.clip(solid_volume_fraction, 0.0, 1.0)
        if self.sharp_threshold > 0.0:
            return jnp.where(alpha >= self.sharp_threshold, 1.0, 0.0).astype(alpha.dtype)
        return alpha

    def pre_project_velocity(
        self,
        nodal_velocity: ArrayLike,
        solid_volume_fraction: ArrayLike,
        rigid_velocity: ArrayLike,
        nodal_mass: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> IBMVelocityProjectionResult:
        """Enforce rigid-body velocity constraint prior to pressure projection."""
        vel = jnp.asarray(nodal_velocity)
        if not jnp.issubdtype(vel.dtype, jnp.inexact):
            vel = vel.astype(jnp.float64)
        dtype = vel.dtype
        v_rigid = jnp.broadcast_to(jnp.asarray(rigid_velocity, dtype=dtype), vel.shape)
        alpha = self._effective_alpha(
            jnp.broadcast_to(
                jnp.asarray(solid_volume_fraction, dtype=dtype), vel.shape[:-1]
            )
        )
        mass = jnp.broadcast_to(jnp.asarray(nodal_mass, dtype=dtype), vel.shape[:-1])
        dt = jnp.asarray(step_size, dtype=dtype)

        next_vel = (1.0 - alpha[..., None]) * vel + alpha[..., None] * v_rigid
        delta_mom = mass[..., None] * (next_vel - vel)
        impulse = jnp.sum(delta_mom.reshape((-1, vel.shape[-1])), axis=0)
        safe_dt = jnp.where(dt > 0.0, dt, jnp.ones_like(dt))
        reaction = jnp.where(dt > 0.0, -impulse / safe_dt, jnp.zeros_like(impulse))
        slip_vec = jnp.where(
            alpha[..., None] >= 1.0 - 1.0e-12,
            next_vel - v_rigid,
            jnp.zeros_like(next_vel),
        )
        slip_sq = jnp.sum(slip_vec * slip_vec, axis=-1)
        slip_pos = slip_sq > 0.0
        slip = jnp.where(
            slip_pos,
            jnp.sqrt(jnp.where(slip_pos, slip_sq, jnp.ones_like(slip_sq))),
            jnp.zeros_like(slip_sq),
        )
        max_slip = jnp.max(slip)
        successful = (
            jnp.isfinite(dt)
            & (dt > 0.0)
            & jnp.all(jnp.isfinite(next_vel))
            & jnp.all(jnp.isfinite(impulse))
        )
        return IBMVelocityProjectionResult(
            velocity=next_vel,
            impulse=impulse,
            rigid_reaction_force=reaction,
            maximum_slip_error=max_slip,
            successful=successful,
        )

    def post_project_velocity(
        self,
        projected_velocity: ArrayLike,
        solid_volume_fraction: ArrayLike,
        rigid_velocity: ArrayLike,
        nodal_mass: ArrayLike,
        step_size: ArrayLike,
        /,
        *,
        pre_impulse: ArrayLike | None = None,
    ) -> IBMVelocityProjectionResult:
        """Re-enforce rigid-body velocity constraint after pore-pressure projection."""
        post = self.pre_project_velocity(
            projected_velocity,
            solid_volume_fraction,
            rigid_velocity,
            nodal_mass,
            step_size,
        )
        if pre_impulse is None:
            return post
        total_impulse = jnp.asarray(pre_impulse, dtype=post.impulse.dtype) + post.impulse
        dt = jnp.asarray(step_size, dtype=post.impulse.dtype)
        safe_dt = jnp.where(dt > 0.0, dt, jnp.ones_like(dt))
        total_reaction = jnp.where(
            dt > 0.0, -total_impulse / safe_dt, jnp.zeros_like(total_impulse)
        )
        return IBMVelocityProjectionResult(
            velocity=post.velocity,
            impulse=total_impulse,
            rigid_reaction_force=total_reaction,
            maximum_slip_error=post.maximum_slip_error,
            successful=post.successful & jnp.all(jnp.isfinite(total_impulse)),
        )


__all__ = [
    "FreeSurfaceBedTransitionResult",
    "IBMVelocityProjectionResult",
    "ImmersedBoundaryMPMProjectionPlan",
    "SeepageFaceBoundaryResult",
    "SeepageFaceHydraulicBoundaryPlan",
    "SinglePointTwoPhaseMPMPlan",
    "SinglePointTwoPhaseState",
    "SinglePointUnsaturatedMPMPlan",
    "TwoPhaseNodalMomentumResult",
    "TwoPhasePressureUpdateResult",
    "UnsaturatedPressureBalanceResult",
    "UnsaturatedRetentionEvaluation",
    "evaluate_free_surface_bed_transition",
]
