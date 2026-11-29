#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import ConvertibleToArray, parse
from ._smoothing import AbstractSPHSmoothingKernel, WendlandC2SPHKernel


WaveAbsorptionMode: TypeAlias = Literal[
    "tanh-relaxation", "exponential-sponge", "active-absorption"
]
SplitPattern3D: TypeAlias = Literal["tetra-5", "cubic-9", "fcc-13"]


def _unit_direction_host(vector: ConvertibleToArray, name: str, /) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] not in (1, 2, 3):
        raise ValueError(f"{name} must be a 1D vector of length 1, 2, or 3.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite.")
    norm = float(np.sqrt(np.sum(arr * arr)))
    if norm <= 0.0:
        raise ValueError(f"{name} must have positive Euclidean norm.")
    return arr / norm


@final
class HybridCharacteristicOutletResult(StrictModule):
    """Output state and acoustic diagnostics of the hybrid characteristic outlet."""

    pressure: Array
    velocity: Array
    density: Array
    outgoing_invariant: Array
    incoming_invariant: Array
    acoustic_energy: Array
    characteristic_gate: Array
    reflected_invariant: Array
    successful: Array


@final
class HybridCharacteristicOutletPlan(StrictModule, NonTrainableState):
    """Negi-Ramachandran-Haftu (2020) ``E_acu``-gated non-reflecting outlet.

    Computes linearized acoustic Riemann invariants along ``outward_normal``:

    - Outgoing invariant ``J_1 = (p - p_ref) / (rho_0 * c_0) + (v_n - v_ref)``
    - Incoming invariant ``J_2 = (p - p_ref) / (rho_0 * c_0) - (v_n - v_ref)``
    - Acoustic energy density
      ``E_acu = 0.5 * rho_0 * (((p - p_ref) / (rho_0 * c_0))^2 + (v_n - v_ref)^2)``

    Blends smoothly via ``gamma = E_acu^2 / (E_acu^2 + E_thr^2)`` between the
    non-reflecting characteristic state (``J_2 = 0``) when acoustic waves reach
    the outlet and reference pressure/velocity relaxation when calm.
    """

    outward_normal: Array
    dimension: int = eqx.field(static=True)
    reference_density: float = eqx.field(static=True)
    sound_speed: float = eqx.field(static=True)
    reference_pressure: float = eqx.field(static=True)
    reference_velocity: float = eqx.field(static=True)
    energy_threshold: float = eqx.field(static=True)
    relaxation_factor: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        outward_normal: ConvertibleToArray,
        /,
        *,
        reference_density: float = 1000.0,
        sound_speed: float = 10.0,
        reference_pressure: float = 0.0,
        reference_velocity: float = 0.0,
        energy_threshold: float = 1e-4,
        relaxation_factor: float = 1.0,
    ) -> None:
        unit_normal = _unit_direction_host(outward_normal, "outward_normal")
        rho0 = float(reference_density)
        c0 = float(sound_speed)
        p_ref = float(reference_pressure)
        v_ref = float(reference_velocity)
        e_thr = float(energy_threshold)
        relax = float(relaxation_factor)
        if not np.isfinite(rho0) or rho0 <= 0.0:
            raise ValueError("reference_density must be finite and positive.")
        if not np.isfinite(c0) or c0 <= 0.0:
            raise ValueError("sound_speed must be finite and positive.")
        if not np.isfinite(p_ref) or not np.isfinite(v_ref):
            raise ValueError("reference_pressure and reference_velocity must be finite.")
        if not np.isfinite(e_thr) or e_thr <= 0.0:
            raise ValueError("energy_threshold must be finite and positive.")
        if not np.isfinite(relax) or not 0.0 < relax <= 1.0:
            raise ValueError("relaxation_factor must be in (0, 1].")
        self.outward_normal = jnp.asarray(unit_normal, dtype=jnp.float64)
        self.dimension = unit_normal.shape[0]
        self.reference_density = rho0
        self.sound_speed = c0
        self.reference_pressure = p_ref
        self.reference_velocity = v_ref
        self.energy_threshold = e_thr
        self.relaxation_factor = relax
        self.plan_id = canonical_fingerprint(
            {
                "kind": "hybrid-characteristic-outlet-plan",
                "outward_normal": array_tree_fingerprint(unit_normal),
                "reference_density": rho0,
                "sound_speed": c0,
                "reference_pressure": p_ref,
                "reference_velocity": v_ref,
                "energy_threshold": e_thr,
                "relaxation_factor": relax,
            }
        )

    def apply(
        self,
        pressure: ArrayLike,
        velocity: ArrayLike,
        /,
        *,
        mask: ArrayLike | None = None,
    ) -> HybridCharacteristicOutletResult:
        """Apply the acoustic-energy-gated hybrid characteristic outlet condition."""
        p = jnp.asarray(pressure)
        if not jnp.issubdtype(p.dtype, jnp.inexact):
            p = p.astype(jnp.float64)
        dtype = p.dtype
        v = jnp.asarray(velocity, dtype=dtype)
        if p.ndim != 1:
            raise ValueError("pressure must have shape (particles,).")
        if v.ndim != 2 or v.shape != (p.shape[0], self.dimension):
            raise ValueError("velocity must have shape (particles, dimension).")
        if mask is None:
            active = jnp.ones(p.shape, dtype=jnp.bool_)
        else:
            active = jnp.asarray(mask, dtype=jnp.bool_)
            if active.shape != p.shape:
                raise ValueError("mask must match pressure shape.")

        normal = self.outward_normal.astype(dtype)
        rho0 = jnp.asarray(self.reference_density, dtype=dtype)
        c0 = jnp.asarray(self.sound_speed, dtype=dtype)
        impedance = rho0 * c0
        p_ref = jnp.asarray(self.reference_pressure, dtype=dtype)
        v_ref = jnp.asarray(self.reference_velocity, dtype=dtype)
        e_thr = jnp.asarray(self.energy_threshold, dtype=dtype)
        relax = jnp.asarray(self.relaxation_factor, dtype=dtype)
        half = jnp.asarray(0.5, dtype=dtype)

        v_n = jnp.sum(v * normal[None, :], axis=-1)
        v_tan = v - v_n[:, None] * normal[None, :]
        dp_scaled = (p - p_ref) / impedance
        dv_n = v_n - v_ref

        j1 = dp_scaled + dv_n
        j2 = dp_scaled - dv_n
        e_acu = half * rho0 * (dp_scaled * dp_scaled + dv_n * dv_n)
        one = jnp.asarray(1.0, dtype=dtype)
        above = e_acu > e_thr
        safe_e_acu = jnp.where(above, e_acu, e_thr)
        inv_ratio = e_thr / safe_e_acu
        ratio = jnp.where(above, one, e_acu / e_thr)
        gate = jnp.where(
            above,
            one / (one + inv_ratio * inv_ratio),
            (ratio * ratio) / (one + ratio * ratio),
        )

        p_char = p_ref + half * impedance * j1
        v_n_char = v_ref + half * j1

        one_minus_relax = jnp.asarray(1.0, dtype=dtype) - relax
        p_calm = one_minus_relax * p + relax * p_ref
        v_n_calm = one_minus_relax * v_n + relax * v_ref

        one_minus_gate = jnp.asarray(1.0, dtype=dtype) - gate
        p_updated = gate * p_char + one_minus_gate * p_calm
        v_n_updated = gate * v_n_char + one_minus_gate * v_n_calm
        v_updated = v_tan + v_n_updated[:, None] * normal[None, :]

        p_out = jnp.where(active, p_updated, p)
        v_out = jnp.where(active[:, None], v_updated, v)
        rho_out = rho0 + (p_out - p_ref) / (c0 * c0)
        v_n_out = jnp.sum(v_out * normal[None, :], axis=-1)
        j2_out = (p_out - p_ref) / impedance - (v_n_out - v_ref)
        successful = (
            jnp.all(jnp.isfinite(p_out))
            & jnp.all(jnp.isfinite(v_out))
            & jnp.all(jnp.isfinite(e_acu))
        )
        return HybridCharacteristicOutletResult(
            pressure=p_out,
            velocity=v_out,
            density=rho_out,
            outgoing_invariant=j1,
            incoming_invariant=j2,
            acoustic_energy=e_acu,
            characteristic_gate=gate,
            reflected_invariant=j2_out,
            successful=successful,
        )


@final
class WaveRelaxationResult(StrictModule):
    """Output state and absorption evidence from a wave relaxation/sponge/AWAS zone."""

    velocity: Array
    elevation: Array | None
    damping_weight: Array
    zone_coordinate: Array
    piston_velocity: Array | None
    energy_ratio: Array
    successful: Array


@final
class WaveRelaxationZonePlan(StrictModule, NonTrainableState):
    """Wave generation and absorption zones for free-surface particle flows.

    Supports three modes selected by ``WaveAbsorptionMode``:
    - ``"tanh-relaxation"``: smooth normalized tanh blending between fluid state
      and analytical target kinematics across ``[zone_start, zone_end]``.
    - ``"exponential-sponge"``: unconditionally stable implicit damping sponge
      ``v <- v_target + (v - v_target) / (1 + dt * alpha * xi**beta)``.
    - ``"active-absorption"`` (AWAS): shallow-water paddle velocity correction
      ``u_piston = u_target - wave_direction * sqrt(g / d) * (eta_measured - eta_target)``.
    """

    mode: WaveAbsorptionMode = eqx.field(static=True)
    zone_start: float = eqx.field(static=True)
    zone_end: float = eqx.field(static=True)
    direction: Array
    dimension: int = eqx.field(static=True)
    steepness: float = eqx.field(static=True)
    damping_coefficient: float = eqx.field(static=True)
    exponent: float = eqx.field(static=True)
    gravity: float = eqx.field(static=True)
    water_depth: float = eqx.field(static=True)
    wave_direction: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        mode: WaveAbsorptionMode,
        zone_start: float,
        zone_end: float,
        /,
        *,
        direction: ConvertibleToArray = (1.0, 0.0),
        steepness: float = 3.5,
        damping_coefficient: float = 1.0,
        exponent: float = 2.0,
        gravity: float = 9.81,
        water_depth: float = 1.0,
        wave_direction: float = 1.0,
    ) -> None:
        mode = parse(mode, WaveAbsorptionMode, "mode")
        start = float(zone_start)
        end = float(zone_end)
        unit_dir = _unit_direction_host(direction, "direction")
        steep = float(steepness)
        alpha = float(damping_coefficient)
        beta = float(exponent)
        g_val = float(gravity)
        depth = float(water_depth)
        wave_dir = float(wave_direction)
        if not np.isfinite(start) or not np.isfinite(end) or start == end:
            raise ValueError("zone_start and zone_end must be finite and distinct.")
        if not np.isfinite(steep) or steep <= 0.0:
            raise ValueError("steepness must be finite and positive.")
        if not np.isfinite(alpha) or alpha < 0.0:
            raise ValueError("damping_coefficient must be finite and non-negative.")
        if not np.isfinite(beta) or beta <= 0.0:
            raise ValueError("exponent must be finite and positive.")
        if not np.isfinite(g_val) or g_val <= 0.0:
            raise ValueError("gravity must be finite and positive.")
        if not np.isfinite(depth) or depth <= 0.0:
            raise ValueError("water_depth must be finite and positive.")
        if wave_dir not in (-1.0, 1.0):
            raise ValueError("wave_direction must be +1.0 or -1.0.")
        self.mode = mode
        self.zone_start = start
        self.zone_end = end
        self.direction = jnp.asarray(unit_dir, dtype=jnp.float64)
        self.dimension = unit_dir.shape[0]
        self.steepness = steep
        self.damping_coefficient = alpha
        self.exponent = beta
        self.gravity = g_val
        self.water_depth = depth
        self.wave_direction = wave_dir
        self.plan_id = canonical_fingerprint(
            {
                "kind": "wave-relaxation-zone-plan",
                "mode": mode,
                "zone_start": start,
                "zone_end": end,
                "direction": array_tree_fingerprint(unit_dir),
                "steepness": steep,
                "damping_coefficient": alpha,
                "exponent": beta,
                "gravity": g_val,
                "water_depth": depth,
                "wave_direction": wave_dir,
            }
        )

    def _zone_coordinate(self, positions: Array) -> Array:
        dtype = positions.dtype
        axis = self.direction.astype(dtype)
        s = jnp.sum(positions * axis[None, :], axis=-1)
        x0 = jnp.asarray(self.zone_start, dtype=dtype)
        length = jnp.asarray(self.zone_end - self.zone_start, dtype=dtype)
        return jnp.clip((s - x0) / length, 0.0, 1.0)

    def _apply_tanh_relaxation(
        self,
        xi: Array,
        velocities: Array,
        target_v: Array,
        measured_eta: Array | None,
        target_eta: Array | None,
    ) -> tuple[Array, Array | None, Array, Array | None]:
        dtype = velocities.dtype
        beta = jnp.asarray(self.steepness, dtype=dtype)
        half = jnp.asarray(0.5, dtype=dtype)
        raw = jnp.tanh(beta * (xi - half))
        low = jnp.tanh(-beta * half)
        high = jnp.tanh(beta * half)
        weight = jnp.where(xi > 0.0, (raw - low) / (high - low), 0.0)
        weight = jnp.where(xi >= 1.0, jnp.asarray(1.0, dtype=dtype), weight)
        v_new = (jnp.asarray(1.0, dtype=dtype) - weight[:, None]) * velocities + weight[
            :, None
        ] * target_v
        eta_out: Array | None = None
        if measured_eta is not None:
            t_eta = jnp.zeros_like(measured_eta) if target_eta is None else target_eta
            eta_out = (
                jnp.asarray(1.0, dtype=dtype) - weight
            ) * measured_eta + weight * t_eta
        return v_new, eta_out, weight, None

    def _apply_exponential_sponge(
        self,
        xi: Array,
        velocities: Array,
        target_v: Array,
        step_size: ArrayLike | None,
    ) -> tuple[Array, Array | None, Array, Array | None]:
        if step_size is None:
            raise ValueError("exponential-sponge mode requires step_size.")
        dtype = velocities.dtype
        dt = jnp.asarray(step_size, dtype=dtype)
        dt = eqx.error_if(
            dt,
            jnp.any(~jnp.isfinite(dt) | (dt <= 0.0)),
            "step_size must be finite and positive.",
        )
        alpha = jnp.asarray(self.damping_coefficient, dtype=dtype)
        beta = jnp.asarray(self.exponent, dtype=dtype)
        # Avoid 0**beta gradient singularity by guarding positive xi.
        xi_pos = jnp.where(xi > 0.0, xi, 1.0)
        profile = jnp.where(xi > 0.0, xi_pos**beta, 0.0)
        factor = jnp.asarray(1.0, dtype=dtype) / (
            jnp.asarray(1.0, dtype=dtype) + dt * alpha * profile
        )
        v_new = target_v + factor[:, None] * (velocities - target_v)
        damping_weight = jnp.asarray(1.0, dtype=dtype) - factor
        return v_new, None, damping_weight, None

    def _apply_active_absorption(
        self,
        xi: Array,
        velocities: Array,
        target_v: Array,
        measured_eta: Array | None,
        target_eta: Array | None,
    ) -> tuple[Array, Array | None, Array, Array]:
        if measured_eta is None:
            raise ValueError("active-absorption mode requires measured_elevation.")
        dtype = velocities.dtype
        axis = self.direction.astype(dtype)
        t_eta = jnp.zeros_like(measured_eta) if target_eta is None else target_eta
        admittance = jnp.sqrt(jnp.asarray(self.gravity / self.water_depth, dtype=dtype))
        sign = jnp.asarray(self.wave_direction, dtype=dtype)
        u_target = jnp.sum(target_v * axis[None, :], axis=-1)
        u_piston = u_target - sign * admittance * (measured_eta - t_eta)
        in_zone = xi > 0.0
        v_tan = (
            velocities
            - jnp.sum(velocities * axis[None, :], axis=-1)[:, None] * axis[None, :]
        )
        v_piston = v_tan + u_piston[:, None] * axis[None, :]
        v_new = jnp.where(in_zone[:, None], v_piston, velocities)
        weight = jnp.where(in_zone, jnp.asarray(1.0, dtype=dtype), 0.0)
        return v_new, measured_eta, weight, u_piston

    def apply(
        self,
        positions: ArrayLike,
        velocities: ArrayLike,
        /,
        *,
        step_size: ArrayLike | None = None,
        target_velocities: ArrayLike | None = None,
        measured_elevation: ArrayLike | None = None,
        target_elevation: ArrayLike | None = None,
    ) -> WaveRelaxationResult:
        """Apply the configured wave relaxation, sponge damping, or AWAS boundary law."""
        pos = jnp.asarray(positions)
        if not jnp.issubdtype(pos.dtype, jnp.inexact):
            pos = pos.astype(jnp.float64)
        dtype = pos.dtype
        vel = jnp.asarray(velocities, dtype=dtype)
        if pos.ndim != 2 or pos.shape[1] != self.dimension:
            raise ValueError("positions must have shape (particles, dimension).")
        if vel.shape != pos.shape:
            raise ValueError("velocities must match positions shape.")
        target_v = (
            jnp.zeros_like(vel)
            if target_velocities is None
            else jnp.broadcast_to(jnp.asarray(target_velocities, dtype=dtype), vel.shape)
        )
        eta_meas = (
            None
            if measured_elevation is None
            else jnp.broadcast_to(
                jnp.asarray(measured_elevation, dtype=dtype), (pos.shape[0],)
            )
        )
        eta_targ = (
            None
            if target_elevation is None
            else jnp.broadcast_to(
                jnp.asarray(target_elevation, dtype=dtype), (pos.shape[0],)
            )
        )
        xi = self._zone_coordinate(pos)

        match self.mode:
            case "tanh-relaxation":
                v_new, eta_out, weight, u_piston = self._apply_tanh_relaxation(
                    xi, vel, target_v, eta_meas, eta_targ
                )
            case "exponential-sponge":
                v_new, eta_out, weight, u_piston = self._apply_exponential_sponge(
                    xi, vel, target_v, step_size
                )
            case "active-absorption":
                v_new, eta_out, weight, u_piston = self._apply_active_absorption(
                    xi, vel, target_v, eta_meas, eta_targ
                )
            case _:
                assert_never(self.mode)

        e_before = jnp.sum(vel * vel)
        e_after = jnp.sum(v_new * v_new)
        safe_before = jnp.where(e_before > 0.0, e_before, 1.0)
        energy_ratio = jnp.where(e_before > 0.0, e_after / safe_before, 1.0)
        successful = jnp.all(jnp.isfinite(v_new)) & jnp.all(jnp.isfinite(weight))
        return WaveRelaxationResult(
            velocity=v_new,
            elevation=eta_out,
            damping_weight=weight,
            zone_coordinate=xi,
            piston_velocity=u_piston,
            energy_ratio=energy_ratio,
            successful=successful,
        )


def _split_unit_offsets_host(
    dimension: int, pattern_3d: SplitPattern3D, orientation_angle: float
) -> tuple[np.ndarray, float]:
    """Return unit outer daughter direction vectors and default L2-optimal epsilon."""
    if dimension == 2:
        angles = np.arange(6, dtype=np.float64) * (np.pi / 3.0) + orientation_angle
        dirs = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
        return dirs, 0.35
    match pattern_3d:
        case "tetra-5":
            dirs = np.array(
                [
                    [1.0, 1.0, 1.0],
                    [1.0, -1.0, -1.0],
                    [-1.0, 1.0, -1.0],
                    [-1.0, -1.0, 1.0],
                ],
                dtype=np.float64,
            ) / np.sqrt(3.0)
            return dirs, 0.44
        case "cubic-9":
            dirs = np.array(
                [
                    [sx, sy, sz]
                    for sx in (-1.0, 1.0)
                    for sy in (-1.0, 1.0)
                    for sz in (-1.0, 1.0)
                ],
                dtype=np.float64,
            ) / np.sqrt(3.0)
            return dirs, 0.42
        case "fcc-13":
            dirs = np.array(
                [[sx, sy, 0.0] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
                + [[sx, 0.0, sz] for sx in (-1.0, 1.0) for sz in (-1.0, 1.0)]
                + [[0.0, sy, sz] for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
                dtype=np.float64,
            ) / np.sqrt(2.0)
            return dirs, 0.42
        case _:
            assert_never(pattern_3d)


@final
class AdaptiveParticleState(StrictModule):
    """Fixed-capacity particle state for XLA-compilable adaptive splitting and coalescing."""

    positions: Array
    velocities: Array
    masses: Array
    smoothing_lengths: Array
    active_mask: Array

    def __init__(
        self,
        positions: ArrayLike,
        velocities: ArrayLike,
        masses: ArrayLike,
        smoothing_lengths: ArrayLike,
        active_mask: ArrayLike,
        /,
    ) -> None:
        pos = jnp.asarray(positions)
        if not jnp.issubdtype(pos.dtype, jnp.inexact):
            pos = pos.astype(jnp.float64)
        dtype = pos.dtype
        vel = jnp.asarray(velocities, dtype=dtype)
        m = jnp.asarray(masses, dtype=dtype)
        h = jnp.asarray(smoothing_lengths, dtype=dtype)
        active = jnp.asarray(active_mask, dtype=jnp.bool_)
        if pos.ndim != 2 or pos.shape[1] not in (2, 3):
            raise ValueError("positions must have shape (capacity, d) with d in (2, 3).")
        capacity = pos.shape[0]
        if vel.shape != pos.shape:
            raise ValueError("velocities must match positions shape.")
        if (
            m.shape != (capacity,)
            or h.shape != (capacity,)
            or active.shape != (capacity,)
        ):
            raise ValueError(
                "masses, smoothing_lengths, and active_mask must have shape (capacity,)."
            )
        self.positions = pos
        self.velocities = vel
        self.masses = m
        self.smoothing_lengths = h
        self.active_mask = active


@final
class AdaptiveParticleResult(StrictModule):
    """Output state, slot-pool diagnostics, and conservation errors of adaptive refinement."""

    state: AdaptiveParticleState
    split_count: Array
    coalesce_count: Array
    active_count: Array
    pool_overflow: Array
    needed_slots: Array
    available_slots: Array
    mass_conservation_error: Array
    momentum_conservation_error: Array
    successful: Array


def _safe_norm(vectors: Array, /) -> Array:
    sq = jnp.sum(vectors * vectors, axis=-1)
    zero = jnp.asarray(0.0, dtype=sq.dtype)
    one = jnp.asarray(1.0, dtype=sq.dtype)
    return jnp.where(sq > zero, jnp.sqrt(jnp.where(sq > zero, sq, one)), zero)


def _conservation_defects(
    before: AdaptiveParticleState, after: AdaptiveParticleState
) -> tuple[Array, Array]:
    dtype = before.masses.dtype
    m_before = jnp.where(before.active_mask, before.masses, 0.0)
    m_after = jnp.where(after.active_mask, after.masses, 0.0)
    total_mass_before = jnp.sum(m_before)
    total_mass_after = jnp.sum(m_after)
    mass_err = jnp.abs(total_mass_after - total_mass_before)
    mom_before = jnp.sum(m_before[:, None] * before.velocities, axis=0)
    mom_after = jnp.sum(m_after[:, None] * after.velocities, axis=0)
    mom_err = _safe_norm(mom_after - mom_before)
    return mass_err.astype(dtype), mom_err.astype(dtype)


@final
class VacondioAdaptiveParticlePlan(StrictModule, NonTrainableState):
    """Vacondio et al. (2013) L2-optimal fixed-capacity particle splitting and coalescing.

    Operates strictly on fixed-capacity ``active_mask`` pools with zero dynamic
    array resizing so every operation compiles cleanly under XLA ``jax.jit``.
    Splitting uses centrosymmetric L2-optimal patterns (1->7 hexagonal in 2D;
    1->5 tetrahedral, 1->9 cubic-centered, or 1->13 FCC-centered in 3D) that
    preserve mass, center of mass, and linear momentum to machine precision,
    and reports fail-closed ``pool_overflow`` when inactive slots are exhausted.
    Coalescing merges disjoint mutual-nearest-neighbor pairs (or explicit
    disjoint pairs) with exact mass, center-of-mass, and linear-momentum
    conservation and Vacondio's closed-form L2-optimal smoothing length.
    """

    kernel: AbstractSPHSmoothingKernel
    outer_directions: tuple[tuple[float, ...], ...] = eqx.field(static=True)
    dimension: int = eqx.field(static=True)
    daughter_count: int = eqx.field(static=True)
    smoothing_ratio: float = eqx.field(static=True)
    split_distance_factor: float = eqx.field(static=True)
    pattern_3d: SplitPattern3D = eqx.field(static=True)
    max_coalesce_distance: float = eqx.field(static=True)
    orientation_angle: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        dimension: int,
        /,
        *,
        kernel: AbstractSPHSmoothingKernel | None = None,
        smoothing_ratio: float = 0.9,
        split_distance_factor: float | None = None,
        pattern_3d: SplitPattern3D = "cubic-9",
        max_coalesce_distance: float = 1.5,
        orientation_angle: float = 0.0,
    ) -> None:
        dim = int(dimension)
        if dim not in (2, 3):
            raise ValueError("VacondioAdaptiveParticlePlan supports dimensions 2 and 3.")
        pattern_3d = parse(pattern_3d, SplitPattern3D, "pattern_3d")
        kernel_ = WendlandC2SPHKernel(dim) if kernel is None else kernel
        if not isinstance(kernel_, AbstractSPHSmoothingKernel):
            raise TypeError("kernel must be an AbstractSPHSmoothingKernel or None.")
        if kernel_.dimension != dim:
            raise ValueError("kernel dimension must match plan dimension.")
        alpha_s = float(smoothing_ratio)
        max_dist = float(max_coalesce_distance)
        angle = float(orientation_angle)
        if not np.isfinite(alpha_s) or not 0.0 < alpha_s <= 1.0:
            raise ValueError("smoothing_ratio must be in (0, 1].")
        if not np.isfinite(max_dist) or max_dist <= 0.0:
            raise ValueError("max_coalesce_distance must be finite and positive.")
        if not np.isfinite(angle):
            raise ValueError("orientation_angle must be finite.")
        dirs_host, default_eps = _split_unit_offsets_host(dim, pattern_3d, angle)
        eps = (
            default_eps if split_distance_factor is None else float(split_distance_factor)
        )
        if not np.isfinite(eps) or eps <= 0.0:
            raise ValueError("split_distance_factor must be finite and positive.")
        self.kernel = kernel_
        self.outer_directions = tuple(
            tuple(float(coord) for coord in row) for row in dirs_host
        )
        self.dimension = dim
        self.daughter_count = dirs_host.shape[0] + 1
        self.smoothing_ratio = alpha_s
        self.split_distance_factor = eps
        self.pattern_3d = pattern_3d
        self.max_coalesce_distance = max_dist
        self.orientation_angle = angle
        self.plan_id = canonical_fingerprint(
            {
                "kind": "vacondio-adaptive-particle-plan",
                "dimension": dim,
                "kernel": kernel_.kernel_id,
                "daughter_count": dirs_host.shape[0] + 1,
                "smoothing_ratio": alpha_s,
                "split_distance_factor": eps,
                "pattern_3d": pattern_3d,
                "max_coalesce_distance": max_dist,
                "orientation_angle": angle,
            }
        )

    def _validate_state(self, state: AdaptiveParticleState) -> None:
        if state.positions.shape[1] != self.dimension:
            raise ValueError("AdaptiveParticleState dimension must match plan dimension.")

    def _l2_merged_smoothing_length(
        self,
        m_a: Array,
        m_b: Array,
        x_a: Array,
        x_b: Array,
        x_star: Array,
        h_a: Array,
        h_b: Array,
    ) -> Array:
        """Vacondio (2013) closed-form L2-optimal merged smoothing length h*."""
        dtype = m_a.dtype
        m_star = m_a + m_b
        safe_m = jnp.where(m_star > 0.0, m_star, 1.0)
        d_a = _safe_norm(x_star - x_a)
        d_b = _safe_norm(x_star - x_b)
        safe_ha = jnp.where(h_a > 0.0, h_a, 1.0)
        safe_hb = jnp.where(h_b > 0.0, h_b, 1.0)
        w_a = self.kernel.value(d_a, safe_ha)
        w_b = self.kernel.value(d_b, safe_hb)
        denom = m_a * w_a + m_b * w_b
        w0_unit = self.kernel.value(jnp.zeros((), dtype=dtype), jnp.ones((), dtype=dtype))
        power = jnp.asarray(1.0 / self.dimension, dtype=dtype)
        fallback_h = (
            jnp.asarray(0.5, dtype=dtype)
            * (safe_ha**self.dimension + safe_hb**self.dimension)
        ) ** power
        safe_denom = jnp.where(denom > 0.0, denom, 1.0)
        h_l2 = ((safe_m * w0_unit) / safe_denom) ** power
        return jnp.where((m_star > 0.0) & (denom > 0.0), h_l2, fallback_h)

    def split(
        self,
        state: AdaptiveParticleState,
        split_mask: ArrayLike,
        /,
    ) -> AdaptiveParticleResult:
        """Split selected active particles using fixed-capacity free-slot allocation."""
        self._validate_state(state)
        capacity = state.positions.shape[0]
        dtype = state.positions.dtype
        mask = jnp.asarray(split_mask, dtype=jnp.bool_)
        if mask.shape != (capacity,):
            raise ValueError("split_mask must have shape (capacity,).")

        eligible = state.active_mask & mask
        num_outer = self.daughter_count - 1
        num_parents = jnp.sum(eligible, dtype=jnp.int32)
        needed_slots = num_parents * jnp.asarray(num_outer, dtype=jnp.int32)
        free_mask = ~state.active_mask
        available_slots = jnp.sum(free_mask, dtype=jnp.int32)
        pool_overflow = needed_slots > available_slots
        can_split = ~pool_overflow
        apply_parent = eligible & can_split

        parent_rank = jnp.cumsum(eligible.astype(jnp.int32)) - jnp.asarray(
            1, dtype=jnp.int32
        )
        free_slots = jnp.nonzero(free_mask, size=capacity, fill_value=0)[0]

        daughter_weight = jnp.asarray(1.0 / self.daughter_count, dtype=dtype)
        alpha_s = jnp.asarray(self.smoothing_ratio, dtype=dtype)
        eps = jnp.asarray(self.split_distance_factor, dtype=dtype)
        directions = jnp.asarray(self.outer_directions, dtype=dtype)

        new_active = state.active_mask
        new_pos = state.positions
        new_vel = state.velocities
        new_mass = jnp.where(apply_parent, daughter_weight * state.masses, state.masses)
        new_h = jnp.where(
            apply_parent, alpha_s * state.smoothing_lengths, state.smoothing_lengths
        )

        delta_active = jnp.zeros((capacity,), dtype=jnp.bool_)
        delta_pos = jnp.zeros_like(state.positions)
        delta_vel = jnp.zeros_like(state.velocities)
        delta_mass = jnp.zeros_like(state.masses)
        delta_h = jnp.zeros_like(state.smoothing_lengths)
        max_index = jnp.asarray(max(capacity - 1, 0), dtype=jnp.int32)
        zero_index = jnp.asarray(0, dtype=jnp.int32)

        for k in range(num_outer):
            slot_pos = parent_rank * jnp.asarray(
                num_outer, dtype=jnp.int32
            ) + jnp.asarray(k, dtype=jnp.int32)
            target = free_slots[jnp.clip(slot_pos, zero_index, max_index)]
            offset = (eps * state.smoothing_lengths)[:, None] * directions[k][None, :]
            delta_active = delta_active.at[target].max(apply_parent)
            delta_pos = delta_pos.at[target].add(
                jnp.where(apply_parent[:, None], state.positions + offset, 0.0)
            )
            delta_vel = delta_vel.at[target].add(
                jnp.where(apply_parent[:, None], state.velocities, 0.0)
            )
            delta_mass = delta_mass.at[target].add(
                jnp.where(apply_parent, daughter_weight * state.masses, 0.0)
            )
            delta_h = delta_h.at[target].add(
                jnp.where(apply_parent, alpha_s * state.smoothing_lengths, 0.0)
            )

        out_state = AdaptiveParticleState(
            jnp.where(delta_active[:, None], delta_pos, new_pos),
            jnp.where(delta_active[:, None], delta_vel, new_vel),
            jnp.where(delta_active, delta_mass, new_mass),
            jnp.where(delta_active, delta_h, new_h),
            new_active | delta_active,
        )
        mass_err, mom_err = _conservation_defects(state, out_state)
        split_count = jnp.where(can_split, num_parents, jnp.asarray(0, dtype=jnp.int32))
        active_count = jnp.sum(out_state.active_mask, dtype=jnp.int32)
        successful = (
            can_split
            & jnp.all(jnp.isfinite(out_state.positions))
            & jnp.all(jnp.isfinite(out_state.velocities))
            & jnp.all(jnp.isfinite(out_state.masses))
            & jnp.all(jnp.isfinite(out_state.smoothing_lengths))
        )
        return AdaptiveParticleResult(
            state=out_state,
            split_count=split_count,
            coalesce_count=jnp.asarray(0, dtype=jnp.int32),
            active_count=active_count,
            pool_overflow=pool_overflow,
            needed_slots=needed_slots,
            available_slots=available_slots,
            mass_conservation_error=mass_err,
            momentum_conservation_error=mom_err,
            successful=successful,
        )

    def _coalesce_mutual_nearest(
        self,
        state: AdaptiveParticleState,
        eligible: Array,
    ) -> tuple[AdaptiveParticleState, Array, Array]:
        capacity = state.positions.shape[0]
        dtype = state.positions.dtype
        disp = state.positions[:, None, :] - state.positions[None, :, :]
        dist_sq = jnp.sum(disp * disp, axis=-1)
        safe_dist_sq = jnp.where(dist_sq > 0.0, dist_sq, 1.0)
        dist = jnp.where(dist_sq > 0.0, jnp.sqrt(safe_dist_sq), 0.0)
        max_pair_dist = jnp.asarray(
            self.max_coalesce_distance, dtype=dtype
        ) * jnp.minimum(
            state.smoothing_lengths[:, None], state.smoothing_lengths[None, :]
        )
        idx = jnp.arange(capacity, dtype=jnp.int32)
        pair_ok = (
            eligible[:, None]
            & eligible[None, :]
            & (idx[:, None] != idx[None, :])
            & (dist <= max_pair_dist)
        )
        inf_val = jnp.asarray(jnp.inf, dtype=dtype)
        masked_dist = jnp.where(pair_ok, dist, inf_val)
        nearest = jnp.argmin(masked_dist, axis=1).astype(jnp.int32)
        nearest_dist = jnp.min(masked_dist, axis=1)
        has_partner = jnp.isfinite(nearest_dist)
        is_keeper = eligible & has_partner & (nearest[nearest] == idx) & (idx < nearest)
        absorbed = jnp.zeros((capacity,), dtype=jnp.bool_).at[nearest].max(is_keeper)

        m_a = state.masses
        m_b = state.masses[nearest]
        m_star = m_a + m_b
        safe_m = jnp.where(m_star > 0.0, m_star, 1.0)
        x_a = state.positions
        x_b = state.positions[nearest]
        v_a = state.velocities
        v_b = state.velocities[nearest]
        h_a = state.smoothing_lengths
        h_b = state.smoothing_lengths[nearest]
        x_star = (m_a[:, None] * x_a + m_b[:, None] * x_b) / safe_m[:, None]
        v_star = (m_a[:, None] * v_a + m_b[:, None] * v_b) / safe_m[:, None]
        h_star = self._l2_merged_smoothing_length(m_a, m_b, x_a, x_b, x_star, h_a, h_b)

        out_pos = jnp.where(is_keeper[:, None], x_star, state.positions)
        out_vel = jnp.where(
            absorbed[:, None],
            0.0,
            jnp.where(is_keeper[:, None], v_star, state.velocities),
        )
        out_mass = jnp.where(absorbed, 0.0, jnp.where(is_keeper, m_star, state.masses))
        out_h = jnp.where(is_keeper, h_star, state.smoothing_lengths)
        out_active = state.active_mask & ~absorbed
        out_state = AdaptiveParticleState(out_pos, out_vel, out_mass, out_h, out_active)
        count = jnp.sum(is_keeper, dtype=jnp.int32)
        return out_state, count, jnp.asarray(True, dtype=jnp.bool_)

    def _coalesce_explicit_pairs(
        self,
        state: AdaptiveParticleState,
        left_indices: ArrayLike,
        right_indices: ArrayLike,
    ) -> tuple[AdaptiveParticleState, Array, Array]:
        capacity = state.positions.shape[0]
        left = jnp.asarray(left_indices, dtype=jnp.int32)
        right = jnp.asarray(right_indices, dtype=jnp.int32)
        if left.ndim != 1 or right.shape != left.shape:
            raise ValueError(
                "Explicit coalescing pair indices must be matching rank-1 arrays."
            )
        in_bounds = (
            (left >= 0)
            & (left < capacity)
            & (right >= 0)
            & (right < capacity)
            & (left != right)
        )
        safe_l = jnp.clip(left, 0, max(capacity - 1, 0))
        safe_r = jnp.clip(right, 0, max(capacity - 1, 0))
        both_active = in_bounds & state.active_mask[safe_l] & state.active_mask[safe_r]
        ones = both_active.astype(jnp.int32)
        touches = (
            jnp.zeros((capacity,), dtype=jnp.int32)
            .at[safe_l]
            .add(ones)
            .at[safe_r]
            .add(ones)
        )
        disjoint_ok = jnp.all(in_bounds) & jnp.all(both_active) & jnp.all(touches <= 1)

        m_a = state.masses[safe_l]
        m_b = state.masses[safe_r]
        m_star = m_a + m_b
        safe_m = jnp.where(m_star > 0.0, m_star, 1.0)
        x_a = state.positions[safe_l]
        x_b = state.positions[safe_r]
        v_a = state.velocities[safe_l]
        v_b = state.velocities[safe_r]
        h_a = state.smoothing_lengths[safe_l]
        h_b = state.smoothing_lengths[safe_r]
        x_star = (m_a[:, None] * x_a + m_b[:, None] * x_b) / safe_m[:, None]
        v_star = (m_a[:, None] * v_a + m_b[:, None] * v_b) / safe_m[:, None]
        h_star = self._l2_merged_smoothing_length(m_a, m_b, x_a, x_b, x_star, h_a, h_b)

        apply_pair = both_active & disjoint_ok
        keeper_mask = jnp.zeros((capacity,), dtype=jnp.bool_).at[safe_l].max(apply_pair)
        absorbed_mask = jnp.zeros((capacity,), dtype=jnp.bool_).at[safe_r].max(apply_pair)
        keeper_pos = (
            jnp.zeros_like(state.positions)
            .at[safe_l]
            .add(jnp.where(apply_pair[:, None], x_star, 0.0))
        )
        keeper_vel = (
            jnp.zeros_like(state.velocities)
            .at[safe_l]
            .add(jnp.where(apply_pair[:, None], v_star, 0.0))
        )
        keeper_mass = (
            jnp.zeros_like(state.masses)
            .at[safe_l]
            .add(jnp.where(apply_pair, m_star, 0.0))
        )
        keeper_h = (
            jnp.zeros_like(state.smoothing_lengths)
            .at[safe_l]
            .add(jnp.where(apply_pair, h_star, 0.0))
        )

        out_state = AdaptiveParticleState(
            jnp.where(keeper_mask[:, None], keeper_pos, state.positions),
            jnp.where(
                absorbed_mask[:, None],
                0.0,
                jnp.where(keeper_mask[:, None], keeper_vel, state.velocities),
            ),
            jnp.where(
                absorbed_mask, 0.0, jnp.where(keeper_mask, keeper_mass, state.masses)
            ),
            jnp.where(keeper_mask, keeper_h, state.smoothing_lengths),
            state.active_mask & ~absorbed_mask,
        )
        count = jnp.sum(apply_pair, dtype=jnp.int32)
        return out_state, count, disjoint_ok

    def coalesce(
        self,
        state: AdaptiveParticleState,
        coalesce_mask: ArrayLike | None = None,
        /,
        *,
        pair_indices: tuple[ArrayLike, ArrayLike] | None = None,
    ) -> AdaptiveParticleResult:
        """Coalesce disjoint particle pairs (2->1) with exact mass and momentum conservation."""
        self._validate_state(state)
        capacity = state.positions.shape[0]
        if pair_indices is not None:
            left_idx, right_idx = pair_indices
            out_state, count, pairs_ok = self._coalesce_explicit_pairs(
                state, left_idx, right_idx
            )
        else:
            if coalesce_mask is None:
                raise ValueError("Provide either coalesce_mask or pair_indices.")
            mask = jnp.asarray(coalesce_mask, dtype=jnp.bool_)
            if mask.shape != (capacity,):
                raise ValueError("coalesce_mask must have shape (capacity,).")
            out_state, count, pairs_ok = self._coalesce_mutual_nearest(
                state, state.active_mask & mask
            )
        mass_err, mom_err = _conservation_defects(state, out_state)
        active_count = jnp.sum(out_state.active_mask, dtype=jnp.int32)
        available_slots = jnp.sum(~out_state.active_mask, dtype=jnp.int32)
        successful = (
            pairs_ok
            & jnp.all(jnp.isfinite(out_state.positions))
            & jnp.all(jnp.isfinite(out_state.velocities))
            & jnp.all(jnp.isfinite(out_state.masses))
            & jnp.all(jnp.isfinite(out_state.smoothing_lengths))
        )
        return AdaptiveParticleResult(
            state=out_state,
            split_count=jnp.asarray(0, dtype=jnp.int32),
            coalesce_count=count,
            active_count=active_count,
            pool_overflow=jnp.asarray(False, dtype=jnp.bool_),
            needed_slots=jnp.asarray(0, dtype=jnp.int32),
            available_slots=available_slots,
            mass_conservation_error=mass_err,
            momentum_conservation_error=mom_err,
            successful=successful,
        )

    def adapt(
        self,
        state: AdaptiveParticleState,
        split_mask: ArrayLike,
        coalesce_mask: ArrayLike,
        /,
    ) -> AdaptiveParticleResult:
        """Coalesce first to reclaim inactive slots, then split eligible particles."""
        self._validate_state(state)
        split_m = jnp.asarray(split_mask, dtype=jnp.bool_)
        coal_m = jnp.asarray(coalesce_mask, dtype=jnp.bool_)
        if (
            split_m.shape != state.active_mask.shape
            or coal_m.shape != state.active_mask.shape
        ):
            raise ValueError("split_mask and coalesce_mask must have shape (capacity,).")
        # Do not simultaneously split and coalesce the same slot.
        coal_result = self.coalesce(state, coal_m & ~split_m)
        split_result = self.split(
            coal_result.state, split_m & coal_result.state.active_mask
        )
        mass_err, mom_err = _conservation_defects(state, split_result.state)
        return AdaptiveParticleResult(
            state=split_result.state,
            split_count=split_result.split_count,
            coalesce_count=coal_result.coalesce_count,
            active_count=split_result.active_count,
            pool_overflow=split_result.pool_overflow,
            needed_slots=split_result.needed_slots,
            available_slots=split_result.available_slots,
            mass_conservation_error=mass_err,
            momentum_conservation_error=mom_err,
            successful=coal_result.successful & split_result.successful,
        )


__all__ = [
    "AdaptiveParticleResult",
    "AdaptiveParticleState",
    "HybridCharacteristicOutletPlan",
    "HybridCharacteristicOutletResult",
    "SplitPattern3D",
    "VacondioAdaptiveParticlePlan",
    "WaveAbsorptionMode",
    "WaveRelaxationResult",
    "WaveRelaxationZonePlan",
]
