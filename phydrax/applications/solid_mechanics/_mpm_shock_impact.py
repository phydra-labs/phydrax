#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Orthogonal high-rate shock/impact MPM constitutive stack.

Decomposes high-rate finite-strain response into four orthogonal components:
  EOS (+) DeviatoricStrength (+) Damage (+) Thermal
plus an auditable Monaghan/von Neumann artificial shock viscosity plan.

All deviatoric strength laws are integrated implicitly in principal elastic
Hencky space using ``phydrax.nonlinear.LocalRootPlan``. Strain-rate scaling
evaluates ``1 + C * ln(max(eps_p_dot / eps_dot_0, 1))`` so static/low-rate
yield at ``eps_p_dot <= eps_dot_0`` is exact with factor ``1.0``.
Damage applies a single ``(1 - D)`` degradation factor to deviatoric and
tensile volumetric stresses (unilateral crack closure in compression).
"""

from __future__ import annotations

import abc
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.core import Tracer
from jax.typing import ArrayLike, DTypeLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...equations import (
    AbstractImplicitMPMConstitutivePlan,
    MPMConstitutiveCapabilities,
    MPMConstitutiveResponse,
    MPMKinematics,
    MPMLinearizedConstitutiveResponse,
)
from ...linalg import hermitian_spectral_map, SmallLinearSolvePlan, solve_small_linear
from ...nonlinear import LocalRootPlan
from ...typing import checked
from ._principal_hencky import _positive_metric, pack_metric, unpack_metric


_SOLVE3 = SmallLinearSolvePlan(3)
_STRENGTH_ROOT_F64 = LocalRootPlan(
    maximum_steps=32,
    tolerance=1.0e-11,
    minimum_derivative=1.0e-14,
    plan_id="shock-impact-deviatoric-return-f64",
)
_STRENGTH_ROOT_F32 = LocalRootPlan(
    maximum_steps=32,
    tolerance=1.0e-5,
    minimum_derivative=1.0e-12,
    plan_id="shock-impact-deviatoric-return-f32",
)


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


@final
class MieGruneisenEOSResponse(StrictModule):
    """Evaluated Mie-Gruneisen equation-of-state response and admissibility."""

    pressure: Array
    hugoniot_pressure: Array
    sound_speed: Array
    compression_ratio: Array
    hugoniot_denominator: Array
    tension_cutoff_active: Array
    admissible: Array


@final
class MieGruneisenShockEOS(StrictModule, NonTrainableState):
    """Shock-Hugoniot Mie-Gruneisen equation of state with tension cutoff.

    For compression ``mu_c = rho / rho_0 - 1 = 1 / J - 1 >= 0``:
      ``p_H = rho_0 * c_0^2 * mu_c * (1 + (1 - Gamma_0 / 2) * mu_c)
              / (1 - (s - 1) * mu_c)^2``
      ``p = p_H + Gamma_0 * rho_0 * e_int``
    Fail-closed admission requires ``J > 0`` and ``1 - (s - 1) * mu_c > 0``.
    """

    reference_density: Array
    bulk_sound_speed: Array
    hugoniot_slope: Array
    gruneisen_gamma: Array
    minimum_pressure: Array | None
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        reference_density: ArrayLike,
        bulk_sound_speed: ArrayLike,
        hugoniot_slope: ArrayLike,
        gruneisen_gamma: ArrayLike,
        /,
        *,
        minimum_pressure: ArrayLike | None = None,
    ) -> None:
        rho0 = _scalar_real(reference_density, "reference_density")
        c0 = _scalar_real(bulk_sound_speed, "bulk_sound_speed")
        slope = _scalar_real(hugoniot_slope, "hugoniot_slope")
        gamma0 = _scalar_real(gruneisen_gamma, "gruneisen_gamma")
        rho0, c0, slope, gamma0 = _validate_admissible(
            (rho0, c0, slope, gamma0),
            (rho0 <= 0.0) | (c0 <= 0.0) | (slope < 0.0) | (gamma0 < 0.0),
            "Mie-Gruneisen EOS parameters are outside physical bounds.",
        )
        p_min = (
            None
            if minimum_pressure is None
            else _validate_admissible(
                (p_val := _scalar_real(minimum_pressure, "minimum_pressure")),
                p_val > 0.0,
                "minimum_pressure tension cutoff must be non-positive.",
            )
        )
        self.reference_density = rho0
        self.bulk_sound_speed = c0
        self.hugoniot_slope = slope
        self.gruneisen_gamma = gamma0
        self.minimum_pressure = p_min
        self.plan_id = canonical_fingerprint(
            {
                "kind": "mie-gruneisen-shock-eos",
                "has_tension_cutoff": p_min is not None,
            }
        )

    def evaluate(
        self,
        jacobian: ArrayLike,
        specific_internal_energy: ArrayLike = 0.0,
        /,
    ) -> MieGruneisenEOSResponse:
        jac = jnp.asarray(jacobian)
        if not jnp.issubdtype(jac.dtype, jnp.inexact):
            jac = jac.astype(jnp.float64)
        dtype = jac.dtype
        energy = jnp.broadcast_to(
            jnp.asarray(specific_internal_energy, dtype=dtype), jac.shape
        )
        rho0 = self.reference_density.astype(dtype)
        c0 = self.bulk_sound_speed.astype(dtype)
        s = self.hugoniot_slope.astype(dtype)
        gamma0 = self.gruneisen_gamma.astype(dtype)

        jac_positive = jnp.isfinite(jac) & (jac > 0.0)
        safe_jac = jnp.where(jac_positive, jac, jnp.ones_like(jac))
        mu_c = 1.0 / safe_jac - 1.0
        compressed = mu_c >= 0.0
        denom = 1.0 - (s - 1.0) * mu_c
        denom_ok = jnp.where(compressed, denom > 0.0, jnp.ones_like(compressed))
        safe_denom = jnp.where(compressed & denom_ok, denom, jnp.ones_like(denom))

        a_coeff = 1.0 - 0.5 * gamma0
        p_h_comp = (
            rho0 * c0 * c0 * mu_c * (1.0 + a_coeff * mu_c) / (safe_denom * safe_denom)
        )
        p_h_exp = rho0 * c0 * c0 * mu_c
        p_h = jnp.where(compressed, p_h_comp, p_h_exp)
        p_raw = p_h + gamma0 * rho0 * energy

        if self.minimum_pressure is None:
            pressure = p_raw
            cutoff_active = jnp.zeros_like(compressed)
        else:
            p_min = self.minimum_pressure.astype(dtype)
            cutoff_active = p_raw < p_min
            pressure = jnp.maximum(p_raw, p_min)

        dp_dmu_over_rho0 = jnp.where(
            compressed,
            c0
            * c0
            * (1.0 + (2.0 * a_coeff + (s - 1.0)) * mu_c)
            / (safe_denom * safe_denom * safe_denom),
            c0 * c0,
        )
        one_plus_mu = 1.0 + mu_c
        c_sq = dp_dmu_over_rho0 + gamma0 * jnp.maximum(pressure, 0.0) / (
            rho0 * one_plus_mu * one_plus_mu
        )
        sound_speed = jnp.sqrt(jnp.maximum(c_sq, 0.01 * c0 * c0))

        admissible = (
            jac_positive
            & jnp.isfinite(energy)
            & denom_ok
            & jnp.isfinite(pressure)
            & jnp.isfinite(sound_speed)
            & (sound_speed > 0.0)
        )
        return MieGruneisenEOSResponse(
            pressure=jnp.where(admissible, pressure, jnp.zeros_like(pressure)),
            hugoniot_pressure=jnp.where(admissible, p_h, jnp.zeros_like(p_h)),
            sound_speed=jnp.where(admissible, sound_speed, jnp.zeros_like(sound_speed)),
            compression_ratio=jnp.where(admissible, mu_c, jnp.zeros_like(mu_c)),
            hugoniot_denominator=denom,
            tension_cutoff_active=cutoff_active & admissible,
            admissible=admissible,
        )


class AbstractDeviatoricStrengthLaw(StrictModule, NonTrainableState):
    """Rate-, pressure-, and temperature-dependent deviatoric yield law."""

    plan_id: eqx.AbstractVar[str]

    @abc.abstractmethod
    def shear_modulus(self, pressure: Array, temperature: Array, /) -> Array:
        raise NotImplementedError

    @abc.abstractmethod
    def yield_stress(
        self,
        equivalent_plastic_strain: Array,
        plastic_strain_rate: Array,
        temperature: Array,
        pressure: Array,
        /,
    ) -> Array:
        raise NotImplementedError


def _rate_factor(rate: Array, reference_rate: Array, sensitivity: Array) -> Array:
    """Smoothly exact static-yield strain-rate multiplier ``1 + C ln(max(r/r0, 1))``."""
    ratio = rate / reference_rate
    active = ratio > 1.0
    safe_ratio = jnp.where(active, ratio, jnp.ones_like(ratio))
    return 1.0 + sensitivity * jnp.where(
        active, jnp.log(safe_ratio), jnp.zeros_like(ratio)
    )


def _safe_power(base: Array, exponent: Array) -> Array:
    """Evaluate ``max(base, 0)^exponent`` with finite zero-branch derivative."""
    positive = base > 0.0
    safe_base = jnp.where(positive, base, jnp.ones_like(base))
    return jnp.where(positive, safe_base**exponent, jnp.zeros_like(base))


def _homologous_temperature(
    temperature: Array, reference_temperature: Array, melt_temperature: Array
) -> Array:
    return jnp.clip(
        (temperature - reference_temperature)
        / (melt_temperature - reference_temperature),
        0.0,
        1.0,
    )


@final
class JohnsonCookStrengthLaw(AbstractDeviatoricStrengthLaw):
    """Johnson-Cook strength law with exact static yield at ``eps_p_dot <= eps_dot_0``."""

    shear_modulus_ref: Array
    initial_yield: Array
    hardening_coefficient: Array
    hardening_exponent: Array
    rate_sensitivity: Array
    reference_strain_rate: Array
    thermal_exponent: Array
    reference_temperature: Array
    melt_temperature: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        shear_modulus: ArrayLike,
        initial_yield: ArrayLike,
        hardening_coefficient: ArrayLike,
        hardening_exponent: ArrayLike,
        rate_sensitivity: ArrayLike,
        reference_strain_rate: ArrayLike,
        thermal_exponent: ArrayLike,
        reference_temperature: ArrayLike,
        melt_temperature: ArrayLike,
        /,
    ) -> None:
        g0 = _scalar_real(shear_modulus, "shear_modulus")
        a = _scalar_real(initial_yield, "initial_yield")
        b = _scalar_real(hardening_coefficient, "hardening_coefficient")
        n = _scalar_real(hardening_exponent, "hardening_exponent")
        c = _scalar_real(rate_sensitivity, "rate_sensitivity")
        eps0 = _scalar_real(reference_strain_rate, "reference_strain_rate")
        m = _scalar_real(thermal_exponent, "thermal_exponent")
        t_ref = _scalar_real(reference_temperature, "reference_temperature")
        t_melt = _scalar_real(melt_temperature, "melt_temperature")
        g0, a, b, n, c, eps0, m, t_ref, t_melt = _validate_admissible(
            (g0, a, b, n, c, eps0, m, t_ref, t_melt),
            (g0 <= 0.0)
            | (a <= 0.0)
            | (b < 0.0)
            | (n <= 0.0)
            | (c < 0.0)
            | (eps0 <= 0.0)
            | (m <= 0.0)
            | (t_melt <= t_ref),
            "Johnson-Cook strength parameters are inadmissible.",
        )
        self.shear_modulus_ref = g0
        self.initial_yield = a
        self.hardening_coefficient = b
        self.hardening_exponent = n
        self.rate_sensitivity = c
        self.reference_strain_rate = eps0
        self.thermal_exponent = m
        self.reference_temperature = t_ref
        self.melt_temperature = t_melt
        self.plan_id = canonical_fingerprint({"kind": "johnson-cook-strength-law"})

    def shear_modulus(self, pressure: Array, temperature: Array, /) -> Array:
        del pressure
        return self.shear_modulus_ref.astype(temperature.dtype)

    def yield_stress(
        self,
        equivalent_plastic_strain: Array,
        plastic_strain_rate: Array,
        temperature: Array,
        pressure: Array,
        /,
    ) -> Array:
        del pressure
        dtype = equivalent_plastic_strain.dtype
        eps_p = jnp.maximum(equivalent_plastic_strain, 0.0)
        hardening = self.initial_yield.astype(dtype) + self.hardening_coefficient.astype(
            dtype
        ) * _safe_power(eps_p, self.hardening_exponent.astype(dtype))
        rate_term = _rate_factor(
            plastic_strain_rate,
            self.reference_strain_rate.astype(dtype),
            self.rate_sensitivity.astype(dtype),
        )
        t_star = _homologous_temperature(
            temperature,
            self.reference_temperature.astype(dtype),
            self.melt_temperature.astype(dtype),
        )
        thermal_term = 1.0 - _safe_power(t_star, self.thermal_exponent.astype(dtype))
        return hardening * rate_term * thermal_term


@final
class SwiftHardeningLaw(AbstractDeviatoricStrengthLaw):
    """Swift power-law isotropic hardening ``A * (eps_0 + eps_p)^n``."""

    shear_modulus_ref: Array
    strength_coefficient: Array
    prestrain: Array
    hardening_exponent: Array
    rate_sensitivity: Array
    reference_strain_rate: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        shear_modulus: ArrayLike,
        strength_coefficient: ArrayLike,
        prestrain: ArrayLike,
        hardening_exponent: ArrayLike,
        /,
        *,
        rate_sensitivity: ArrayLike = 0.0,
        reference_strain_rate: ArrayLike = 1.0,
    ) -> None:
        g0 = _scalar_real(shear_modulus, "shear_modulus")
        a = _scalar_real(strength_coefficient, "strength_coefficient")
        eps0 = _scalar_real(prestrain, "prestrain")
        n = _scalar_real(hardening_exponent, "hardening_exponent")
        c = _scalar_real(rate_sensitivity, "rate_sensitivity")
        edot0 = _scalar_real(reference_strain_rate, "reference_strain_rate")
        g0, a, eps0, n, c, edot0 = _validate_admissible(
            (g0, a, eps0, n, c, edot0),
            (g0 <= 0.0)
            | (a <= 0.0)
            | (eps0 <= 0.0)
            | (n < 0.0)
            | (c < 0.0)
            | (edot0 <= 0.0),
            "Swift hardening parameters are inadmissible.",
        )
        self.shear_modulus_ref = g0
        self.strength_coefficient = a
        self.prestrain = eps0
        self.hardening_exponent = n
        self.rate_sensitivity = c
        self.reference_strain_rate = edot0
        self.plan_id = canonical_fingerprint({"kind": "swift-hardening-law"})

    def shear_modulus(self, pressure: Array, temperature: Array, /) -> Array:
        del pressure
        return self.shear_modulus_ref.astype(temperature.dtype)

    def yield_stress(
        self,
        equivalent_plastic_strain: Array,
        plastic_strain_rate: Array,
        temperature: Array,
        pressure: Array,
        /,
    ) -> Array:
        del temperature, pressure
        dtype = equivalent_plastic_strain.dtype
        eps_p = jnp.maximum(equivalent_plastic_strain, 0.0)
        hardening = self.strength_coefficient.astype(dtype) * (
            self.prestrain.astype(dtype) + eps_p
        ) ** self.hardening_exponent.astype(dtype)
        rate_term = _rate_factor(
            plastic_strain_rate,
            self.reference_strain_rate.astype(dtype),
            self.rate_sensitivity.astype(dtype),
        )
        return hardening * rate_term


@final
class SteinbergGuinanStrengthLaw(AbstractDeviatoricStrengthLaw):
    """Pressure- and temperature-dependent Steinberg-Guinan strength law."""

    shear_modulus_ref: Array
    initial_yield: Array
    maximum_yield: Array
    hardening_beta: Array
    hardening_exponent: Array
    initial_plastic_strain: Array
    pressure_modulus_slope: Array
    temperature_modulus_slope: Array
    reference_temperature: Array
    melt_temperature: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        shear_modulus: ArrayLike,
        initial_yield: ArrayLike,
        maximum_yield: ArrayLike,
        hardening_beta: ArrayLike,
        hardening_exponent: ArrayLike,
        pressure_modulus_slope: ArrayLike,
        temperature_modulus_slope: ArrayLike,
        /,
        *,
        initial_plastic_strain: ArrayLike = 0.0,
        reference_temperature: ArrayLike = 300.0,
        melt_temperature: ArrayLike = 1800.0,
    ) -> None:
        g0 = _scalar_real(shear_modulus, "shear_modulus")
        y0 = _scalar_real(initial_yield, "initial_yield")
        y_max = _scalar_real(maximum_yield, "maximum_yield")
        beta = _scalar_real(hardening_beta, "hardening_beta")
        n = _scalar_real(hardening_exponent, "hardening_exponent")
        eps_i = _scalar_real(initial_plastic_strain, "initial_plastic_strain")
        b_p = _scalar_real(pressure_modulus_slope, "pressure_modulus_slope")
        h_t = _scalar_real(temperature_modulus_slope, "temperature_modulus_slope")
        t_ref = _scalar_real(reference_temperature, "reference_temperature")
        t_melt = _scalar_real(melt_temperature, "melt_temperature")
        g0, y0, y_max, beta, n, eps_i, b_p, h_t, t_ref, t_melt = _validate_admissible(
            (g0, y0, y_max, beta, n, eps_i, b_p, h_t, t_ref, t_melt),
            (g0 <= 0.0)
            | (y0 <= 0.0)
            | (y_max < y0)
            | (beta < 0.0)
            | (n <= 0.0)
            | (eps_i < 0.0)
            | (b_p < 0.0)
            | (h_t < 0.0)
            | (t_melt <= t_ref),
            "Steinberg-Guinan strength parameters are inadmissible.",
        )
        self.shear_modulus_ref = g0
        self.initial_yield = y0
        self.maximum_yield = y_max
        self.hardening_beta = beta
        self.hardening_exponent = n
        self.initial_plastic_strain = eps_i
        self.pressure_modulus_slope = b_p
        self.temperature_modulus_slope = h_t
        self.reference_temperature = t_ref
        self.melt_temperature = t_melt
        self.plan_id = canonical_fingerprint({"kind": "steinberg-guinan-strength-law"})

    def _modulus_factor(self, pressure: Array, temperature: Array) -> Array:
        dtype = temperature.dtype
        raw = (
            1.0
            + self.pressure_modulus_slope.astype(dtype) * pressure
            - self.temperature_modulus_slope.astype(dtype)
            * (temperature - self.reference_temperature.astype(dtype))
        )
        return jnp.maximum(raw, 1.0e-6)

    def shear_modulus(self, pressure: Array, temperature: Array, /) -> Array:
        dtype = temperature.dtype
        return self.shear_modulus_ref.astype(dtype) * self._modulus_factor(
            pressure, temperature
        )

    def yield_stress(
        self,
        equivalent_plastic_strain: Array,
        plastic_strain_rate: Array,
        temperature: Array,
        pressure: Array,
        /,
    ) -> Array:
        del plastic_strain_rate
        dtype = equivalent_plastic_strain.dtype
        eps_total = jnp.maximum(
            equivalent_plastic_strain, 0.0
        ) + self.initial_plastic_strain.astype(dtype)
        work_hardened = self.initial_yield.astype(dtype) * (
            1.0 + self.hardening_beta.astype(dtype) * eps_total
        ) ** self.hardening_exponent.astype(dtype)
        capped = jnp.minimum(work_hardened, self.maximum_yield.astype(dtype))
        melted = temperature >= self.melt_temperature.astype(dtype)
        return jnp.where(
            melted,
            jnp.zeros_like(capped),
            capped * self._modulus_factor(pressure, temperature),
        )


@final
class JohnsonCookDamageEvaluation(StrictModule):
    """Updated scalar damage, fracture strain, triaxiality, and degradation factor."""

    damage: Array
    damage_increment: Array
    fracture_strain: Array
    triaxiality: Array
    degradation_factor: Array


@final
class MeshObjectiveJohnsonCookDamage(StrictModule, NonTrainableState):
    """Crack-band regularized Johnson-Cook damage with single ``(1 - D)`` degradation."""

    d1: Array
    d2: Array
    d3: Array
    d4: Array
    d5: Array
    reference_strain_rate: Array
    reference_temperature: Array
    melt_temperature: Array
    characteristic_length: Array
    cell_size: Array
    maximum_damage: Array
    minimum_fracture_strain: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        d1: ArrayLike,
        d2: ArrayLike,
        d3: ArrayLike,
        d4: ArrayLike,
        d5: ArrayLike,
        /,
        *,
        reference_strain_rate: ArrayLike = 1.0,
        reference_temperature: ArrayLike = 300.0,
        melt_temperature: ArrayLike = 1800.0,
        characteristic_length: ArrayLike = 1.0,
        cell_size: ArrayLike = 1.0,
        maximum_damage: ArrayLike = 1.0,
        minimum_fracture_strain: ArrayLike = 1.0e-6,
    ) -> None:
        vals = tuple(
            _scalar_real(v, name)
            for v, name in (
                (d1, "d1"),
                (d2, "d2"),
                (d3, "d3"),
                (d4, "d4"),
                (d5, "d5"),
                (reference_strain_rate, "reference_strain_rate"),
                (reference_temperature, "reference_temperature"),
                (melt_temperature, "melt_temperature"),
                (characteristic_length, "characteristic_length"),
                (cell_size, "cell_size"),
                (maximum_damage, "maximum_damage"),
                (minimum_fracture_strain, "minimum_fracture_strain"),
            )
        )
        vals = _validate_admissible(
            vals,
            (vals[5] <= 0.0)
            | (vals[7] <= vals[6])
            | (vals[8] <= 0.0)
            | (vals[9] <= 0.0)
            | (vals[10] <= 0.0)
            | (vals[10] > 1.0)
            | (vals[11] <= 0.0),
            "Johnson-Cook damage parameters are inadmissible.",
        )
        (
            self.d1,
            self.d2,
            self.d3,
            self.d4,
            self.d5,
            self.reference_strain_rate,
            self.reference_temperature,
            self.melt_temperature,
            self.characteristic_length,
            self.cell_size,
            self.maximum_damage,
            self.minimum_fracture_strain,
        ) = vals
        self.plan_id = canonical_fingerprint(
            {
                "kind": "mesh-objective-johnson-cook-damage",
                "degradation": "single-1-minus-D",
            }
        )

    def fracture_strain(
        self,
        triaxiality: Array,
        plastic_strain_rate: Array,
        temperature: Array,
        /,
    ) -> Array:
        dtype = triaxiality.dtype
        exponent = jnp.clip(self.d3.astype(dtype) * triaxiality, -50.0, 50.0)
        triax_term = self.d1.astype(dtype) + self.d2.astype(dtype) * jnp.exp(exponent)
        rate_term = _rate_factor(
            plastic_strain_rate,
            self.reference_strain_rate.astype(dtype),
            self.d4.astype(dtype),
        )
        t_star = _homologous_temperature(
            temperature,
            self.reference_temperature.astype(dtype),
            self.melt_temperature.astype(dtype),
        )
        thermal_term = 1.0 + self.d5.astype(dtype) * t_star
        return jnp.maximum(
            triax_term * rate_term * thermal_term,
            self.minimum_fracture_strain.astype(dtype),
        )

    def advance(
        self,
        damage: Array,
        plastic_strain_increment: Array,
        plastic_strain_rate: Array,
        temperature: Array,
        pressure: Array,
        equivalent_stress: Array,
        /,
        *,
        cell_size: Array | None = None,
    ) -> JohnsonCookDamageEvaluation:
        dtype = damage.dtype
        positive_q = equivalent_stress > 0.0
        safe_q = jnp.where(
            positive_q, equivalent_stress, jnp.ones_like(equivalent_stress)
        )
        triaxiality = jnp.where(
            positive_q, -pressure / safe_q, jnp.zeros_like(equivalent_stress)
        )
        eps_f = self.fracture_strain(triaxiality, plastic_strain_rate, temperature)
        h_cell = (
            self.cell_size.astype(dtype) if cell_size is None else cell_size.astype(dtype)
        )
        regularization = h_cell / self.characteristic_length.astype(dtype)
        increment = regularization * jnp.maximum(plastic_strain_increment, 0.0) / eps_f
        next_damage = jnp.clip(damage + increment, 0.0, self.maximum_damage.astype(dtype))
        degradation = 1.0 - next_damage
        return JohnsonCookDamageEvaluation(
            damage=next_damage,
            damage_increment=next_damage - damage,
            fracture_strain=eps_f,
            triaxiality=triaxiality,
            degradation_factor=degradation,
        )


@final
class ThermalConductionStepResult(StrictModule):
    """Conservative explicit P2G/G2P nodal thermal conduction step result."""

    particle_temperature: Array
    nodal_temperature: Array
    nodal_heat_rate: Array
    thermal_energy_before: Array
    thermal_energy_after: Array
    energy_conservation_defect: Array
    successful: Array


@final
class TaylorQuinneyThermalCoupling(StrictModule, NonTrainableState):
    """Adiabatic Taylor-Quinney plastic heating and conductive thermal properties."""

    taylor_quinney_beta: Array
    specific_heat: Array
    thermal_conductivity: Array
    initial_temperature: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        taylor_quinney_beta: ArrayLike = 0.9,
        specific_heat: ArrayLike = 460.0,
        thermal_conductivity: ArrayLike = 0.0,
        initial_temperature: ArrayLike = 300.0,
    ) -> None:
        beta = _scalar_real(taylor_quinney_beta, "taylor_quinney_beta")
        cp = _scalar_real(specific_heat, "specific_heat")
        k_cond = _scalar_real(thermal_conductivity, "thermal_conductivity")
        t0 = _scalar_real(initial_temperature, "initial_temperature")
        beta, cp, k_cond, t0 = _validate_admissible(
            (beta, cp, k_cond, t0),
            (beta < 0.0) | (beta > 1.0) | (cp <= 0.0) | (k_cond < 0.0) | (t0 <= 0.0),
            "Taylor-Quinney thermal parameters are inadmissible.",
        )
        self.taylor_quinney_beta = beta
        self.specific_heat = cp
        self.thermal_conductivity = k_cond
        self.initial_temperature = t0
        self.plan_id = canonical_fingerprint({"kind": "taylor-quinney-thermal-coupling"})

    def adiabatic_temperature_increment(
        self,
        plastic_work_density: ArrayLike,
        reference_density: ArrayLike,
        /,
    ) -> Array:
        work = jnp.asarray(plastic_work_density)
        rho = jnp.asarray(reference_density, dtype=work.dtype)
        safe_rho = jnp.where(rho > 0.0, rho, jnp.ones_like(rho))
        return (
            self.taylor_quinney_beta.astype(work.dtype)
            * work
            / (safe_rho * self.specific_heat.astype(work.dtype))
        )


def step_thermal_conduction_p2g_g2p(
    particle_temperature: ArrayLike,
    particle_mass: ArrayLike,
    particle_volume: ArrayLike,
    weights: ArrayLike,
    weight_gradients: ArrayLike,
    specific_heat: ArrayLike,
    thermal_conductivity: ArrayLike,
    step_size: ArrayLike,
    /,
    *,
    prescribed_node_mask: ArrayLike | None = None,
    prescribed_node_temperature: ArrayLike | None = None,
) -> ThermalConductionStepResult:
    """Explicit P2G/G2P nodal heat conduction conserving total thermal energy.

    ``weights`` has shape ``(n_particles, n_nodes)`` with partition of unity
    ``sum_i w_{pi} = 1`` and ``weight_gradients`` has shape
    ``(n_particles, n_nodes, dim)`` with ``sum_i grad_w_{pi} = 0``.
    FLIP-style nodal increment gathering ensures exact discrete conservation of
    ``sum_p m_p c_p T_p`` in the absence of prescribed Dirichlet boundary nodes.
    """
    t_p = jnp.asarray(particle_temperature)
    if not jnp.issubdtype(t_p.dtype, jnp.inexact):
        t_p = t_p.astype(jnp.float64)
    dtype = t_p.dtype
    m_p = jnp.asarray(particle_mass, dtype=dtype)
    v_p = jnp.asarray(particle_volume, dtype=dtype)
    w = jnp.asarray(weights, dtype=dtype)
    grad_w = jnp.asarray(weight_gradients, dtype=dtype)
    cp = jnp.asarray(specific_heat, dtype=dtype)
    k_cond = jnp.asarray(thermal_conductivity, dtype=dtype)
    dt = jnp.asarray(step_size, dtype=dtype)

    if w.ndim != 2 or grad_w.ndim != 3 or grad_w.shape[:2] != w.shape:
        raise ValueError("weights (P, N) and weight_gradients (P, N, D) must align.")
    n_particles, n_nodes = w.shape
    if (
        t_p.shape != (n_particles,)
        or m_p.shape != (n_particles,)
        or v_p.shape != (n_particles,)
    ):
        raise ValueError("Particle thermal arrays must share particle count.")

    cap_p = m_p * cp
    energy_before = jnp.sum(cap_p * t_p)
    nodal_cap = jnp.sum(w * cap_p[:, None], axis=0)
    active_nodes = nodal_cap > 0.0
    safe_cap = jnp.where(active_nodes, nodal_cap, jnp.ones_like(nodal_cap))
    nodal_temp = jnp.where(
        active_nodes,
        jnp.sum(w * (cap_p * t_p)[:, None], axis=0) / safe_cap,
        jnp.zeros((n_nodes,), dtype=dtype),
    )

    grad_t_p = jnp.sum(grad_w * nodal_temp[None, :, None], axis=1)
    heat_flux_p = -k_cond * grad_t_p
    # Weak form: Q_i = sum_p V_p * (grad_w_{pi} . q_p) => sum_i Q_i = 0 identically.
    nodal_heat_rate = jnp.sum(
        v_p[:, None] * jnp.sum(grad_w * heat_flux_p[:, None, :], axis=-1), axis=0
    )
    delta_t_node = jnp.where(
        active_nodes, dt * nodal_heat_rate / safe_cap, jnp.zeros_like(nodal_temp)
    )
    next_nodal_temp = nodal_temp + delta_t_node

    if prescribed_node_mask is not None:
        mask = jnp.asarray(prescribed_node_mask, dtype=jnp.bool_)
        if mask.shape != (n_nodes,):
            raise ValueError("prescribed_node_mask must match nodal count.")
        target = (
            nodal_temp
            if prescribed_node_temperature is None
            else jnp.broadcast_to(
                jnp.asarray(prescribed_node_temperature, dtype=dtype), (n_nodes,)
            )
        )
        next_nodal_temp = jnp.where(mask, target, next_nodal_temp)
        delta_t_node = next_nodal_temp - nodal_temp

    next_t_p = t_p + jnp.sum(w * delta_t_node[None, :], axis=1)
    energy_after = jnp.sum(cap_p * next_t_p)
    defect = jnp.abs(energy_after - energy_before)
    successful = (
        jnp.isfinite(dt)
        & (dt >= 0.0)
        & jnp.all(jnp.isfinite(next_t_p))
        & jnp.all(jnp.isfinite(next_nodal_temp))
        & jnp.all(jnp.isfinite(nodal_heat_rate))
    )
    return ThermalConductionStepResult(
        particle_temperature=next_t_p,
        nodal_temperature=next_nodal_temp,
        nodal_heat_rate=nodal_heat_rate,
        thermal_energy_before=energy_before,
        thermal_energy_after=energy_after,
        energy_conservation_defect=defect,
        successful=successful,
    )


@final
class MPMArtificialViscosityResponse(StrictModule):
    """Bulk shock artificial viscosity stress and audited non-negative dissipation."""

    viscous_pressure: Array
    dissipation_increment: Array
    active: Array
    successful: Array


@final
class MPMArtificialViscosityPlan(StrictModule, NonTrainableState):
    """Monaghan/von Neumann linear + quadratic bulk shock artificial viscosity."""

    linear_coefficient: Array
    quadratic_coefficient: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        linear_coefficient: ArrayLike = 0.06,
        quadratic_coefficient: ArrayLike = 1.5,
    ) -> None:
        c1 = _scalar_real(linear_coefficient, "linear_coefficient")
        c2 = _scalar_real(quadratic_coefficient, "quadratic_coefficient")
        c1, c2 = _validate_admissible(
            (c1, c2),
            (c1 < 0.0) | (c2 < 0.0),
            "Artificial viscosity coefficients must be nonnegative.",
        )
        self.linear_coefficient = c1
        self.quadratic_coefficient = c2
        self.plan_id = canonical_fingerprint(
            {"kind": "mpm-artificial-viscosity", "form": "linear-quadratic-bulk"}
        )

    def evaluate(
        self,
        current_density: ArrayLike,
        sound_speed: ArrayLike,
        cell_size: ArrayLike,
        velocity_divergence: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMArtificialViscosityResponse:
        div_v = jnp.asarray(velocity_divergence)
        if not jnp.issubdtype(div_v.dtype, jnp.inexact):
            div_v = div_v.astype(jnp.float64)
        dtype = div_v.dtype
        rho = jnp.broadcast_to(jnp.asarray(current_density, dtype=dtype), div_v.shape)
        c_s = jnp.broadcast_to(jnp.asarray(sound_speed, dtype=dtype), div_v.shape)
        h = jnp.broadcast_to(jnp.asarray(cell_size, dtype=dtype), div_v.shape)
        dt = jnp.asarray(step_size, dtype=dtype)

        compressive = div_v < 0.0
        abs_div = jnp.where(compressive, -div_v, jnp.zeros_like(div_v))
        c1 = self.linear_coefficient.astype(dtype)
        c2 = self.quadratic_coefficient.astype(dtype)
        q_av = jnp.where(
            compressive,
            rho * (c1 * c_s * h * abs_div + c2 * h * h * abs_div * abs_div),
            jnp.zeros_like(div_v),
        )
        dissipation = q_av * abs_div * jnp.maximum(dt, 0.0)
        successful = (
            jnp.all(jnp.isfinite(rho) & (rho > 0.0))
            & jnp.all(jnp.isfinite(c_s) & (c_s >= 0.0))
            & jnp.all(jnp.isfinite(h) & (h > 0.0))
            & jnp.all(jnp.isfinite(div_v))
            & jnp.isfinite(dt)
            & (dt >= 0.0)
            & jnp.all(jnp.isfinite(q_av))
            & jnp.all(dissipation >= 0.0)
        )
        return MPMArtificialViscosityResponse(
            viscous_pressure=jnp.where(successful, q_av, jnp.zeros_like(q_av)),
            dissipation_increment=jnp.where(
                successful, dissipation, jnp.zeros_like(dissipation)
            ),
            active=compressive & successful,
            successful=successful,
        )


@final
class ShockImpactParameters(StrictModule, NonTrainableState):
    """Optional runtime geometric/kinematic overrides for shock-impact evaluation."""

    cell_size: Array
    velocity_divergence: Array | None

    def __init__(
        self,
        *,
        cell_size: ArrayLike = 1.0,
        velocity_divergence: ArrayLike | None = None,
    ) -> None:
        h = _scalar_real(cell_size, "cell_size")
        h = _validate_admissible(h, h <= 0.0, "cell_size must be strictly positive.")
        self.cell_size = h
        self.velocity_divergence = (
            None if velocity_divergence is None else jnp.asarray(velocity_divergence)
        )


def _deviatoric_return_principal(
    eigenvalues: Array,
    context: tuple[
        AbstractDeviatoricStrengthLaw,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
    ],
) -> tuple[Array, dict[str, Array]]:
    """Permutation-equivariant principal deviatoric return using LocalRootPlan."""
    strength, eps_p_old, temperature, pressure, dt, log_jac, g_eff = context
    dtype = eigenvalues.dtype
    root_plan = (
        _STRENGTH_ROOT_F32 if dtype == jnp.dtype(jnp.float32) else _STRENGTH_ROOT_F64
    )
    jac = jnp.exp(log_jac)
    strain = 0.5 * jnp.log(eigenvalues)
    dev_strain = strain - jnp.mean(strain)
    s_trial = 2.0 * g_eff * dev_strain
    sq_q = 1.5 * jnp.sum(s_trial * s_trial)
    pos_q = sq_q > 0.0
    q_trial = jnp.where(pos_q, jnp.sqrt(jnp.where(pos_q, sq_q, 1.0)), 0.0)
    zero = jnp.zeros_like(q_trial)
    # Strength laws return Cauchy yield stress; scale by J to compare in Kirchhoff space.
    static_yield_tau = jac * strength.yield_stress(eps_p_old, zero, temperature, pressure)
    yielding = (q_trial > static_yield_tau) & (dt > 0.0) & (g_eff > 0.0)

    def solve_plastic(_: None) -> tuple[Array, Array, Array]:
        safe_dt = jnp.where(dt > 0.0, dt, jnp.ones_like(dt))
        dg_max = q_trial / (3.0 * g_eff)
        guess = jax.lax.stop_gradient(
            jnp.clip(0.5 * (q_trial - static_yield_tau) / (3.0 * g_eff), 1.0e-12, dg_max)
        )

        def residual(dg: Array) -> Array:
            dg_pos = jnp.maximum(dg, 0.0)
            sig_y_tau = jac * strength.yield_stress(
                eps_p_old + dg_pos, dg_pos / safe_dt, temperature, pressure
            )
            return (q_trial - 3.0 * g_eff * dg - sig_y_tau) / q_trial

        dg_root, evidence = root_plan.solve_with_diagnostics(residual, guess)
        dg_clamped = jnp.maximum(dg_root, 0.0)
        q_ret_tau = jnp.maximum(q_trial - 3.0 * g_eff * dg_clamped, 0.0)
        return dg_clamped, q_ret_tau, evidence.converged & evidence.finite

    dg, q_ret_tau, root_ok = jax.lax.cond(
        yielding,
        solve_plastic,
        lambda _: (zero, q_trial, jnp.asarray(True)),
        None,
    )
    scale = jnp.where(pos_q, q_ret_tau / jnp.where(pos_q, q_trial, 1.0), 1.0)
    s_ret = scale * s_trial
    corrected_strain = scale * dev_strain + log_jac / 3.0
    corrected_metric = jnp.exp(2.0 * corrected_strain)
    eps_p_rate = jnp.where(dt > 0.0, dg / jnp.where(dt > 0.0, dt, 1.0), zero)
    yield_now = strength.yield_stress(eps_p_old + dg, eps_p_rate, temperature, pressure)
    elastic_dev_energy = jnp.sum(s_ret * s_ret) / (4.0 * g_eff)
    return jnp.stack((s_ret, corrected_metric)), {
        "plastic_increment": dg,
        "equivalent_stress": q_ret_tau / jac,
        "kirchhoff_equivalent_stress": q_ret_tau,
        "yield_stress": yield_now,
        "plastic_strain_rate": eps_p_rate,
        "elastic_dev_energy": elastic_dev_energy,
        "root_converged": root_ok,
        "branch_code": jnp.where(yielding, 1, 0).astype(jnp.int32),
    }


@final
class ShockImpactMPMConstitutivePlan(
    AbstractImplicitMPMConstitutivePlan,
    NonTrainableState,
):
    """Orthogonal 4-part high-rate shock/impact MPM constitutive plan.

    History vector (width 11):
      - ``0:6``: packed inverse plastic metric ``C_p^-1`` (identity at rest)
      - ``6``: equivalent plastic strain ``eps_p``
      - ``7``: scalar damage ``D in [0, 1]``
      - ``8``: temperature ``T`` (K)
      - ``9``: specific internal energy ``e_int`` (J/kg)
      - ``10``: previous Jacobian ``J_old`` (1.0 at rest)
    """

    eos: MieGruneisenShockEOS
    strength: AbstractDeviatoricStrengthLaw
    damage: MeshObjectiveJohnsonCookDamage | None
    thermal: TaylorQuinneyThermalCoupling | None
    artificial_viscosity: MPMArtificialViscosityPlan | None
    dimension: int = eqx.field(static=True)
    kinematics: MPMKinematics = eqx.field(static=True)
    state_shape: tuple[int, ...] = eqx.field(static=True)
    capabilities: MPMConstitutiveCapabilities
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        eos: MieGruneisenShockEOS,
        strength: AbstractDeviatoricStrengthLaw,
        /,
        *,
        damage: MeshObjectiveJohnsonCookDamage | None = None,
        thermal: TaylorQuinneyThermalCoupling | None = None,
        artificial_viscosity: MPMArtificialViscosityPlan | None = None,
    ) -> None:
        self.eos = eos
        self.strength = strength
        self.damage = damage
        self.thermal = thermal
        self.artificial_viscosity = artificial_viscosity
        self.dimension = 3
        self.kinematics = "three_dimensional"
        self.state_shape = (11,)
        self.capabilities = MPMConstitutiveCapabilities(
            stateful=True,
            has_free_energy=True,
            has_algorithmic_tangent=True,
            has_dissipation=True,
            has_tension_compression_split=damage is not None,
            supports_implicit=True,
        )
        self.plan_id = canonical_fingerprint(
            {
                "kind": "shock-impact-mpm-constitutive",
                "eos": eos.plan_id,
                "strength": strength.plan_id,
                "damage": None if damage is None else damage.plan_id,
                "thermal": None if thermal is None else thermal.plan_id,
                "artificial_viscosity": (
                    None if artificial_viscosity is None else artificial_viscosity.plan_id
                ),
            }
        )

    def initialize_state(
        self, batch_shape: tuple[int, ...], dtype: DTypeLike, /
    ) -> Array:
        base = jnp.asarray(
            (1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 300.0, 0.0, 1.0),
            dtype=dtype,
        )
        initial = (
            base
            if self.thermal is None
            else base.at[8].set(self.thermal.initial_temperature.astype(dtype))
        )
        return jnp.broadcast_to(initial, tuple(batch_shape) + (11,))

    def _evaluate_damage(
        self,
        damage_old: Array,
        dg: Array,
        eps_p_rate: Array,
        temp_old: Array,
        p_eos: Array,
        q_cauchy: Array,
        parameters: ShockImpactParameters | None,
        dtype: jnp.dtype,
    ) -> tuple[Array, Array, Array, Array]:
        if self.damage is None:
            return (
                damage_old,
                jnp.ones_like(damage_old),
                jnp.zeros_like(damage_old),
                jnp.asarray(jnp.inf, dtype=dtype),
            )
        h_cell = None if parameters is None else parameters.cell_size.astype(dtype)
        dmg_eval = self.damage.advance(
            damage_old,
            dg,
            eps_p_rate,
            temp_old,
            p_eos,
            q_cauchy,
            cell_size=h_cell,
        )
        return (
            dmg_eval.damage,
            dmg_eval.degradation_factor,
            dmg_eval.triaxiality,
            dmg_eval.fracture_strain,
        )

    def _evaluate_artificial_viscosity(
        self,
        current_rho: Array,
        sound_speed: Array,
        safe_jac: Array,
        safe_jac_old: Array,
        step_size: Array,
        explicit_div_v: Array | None,
        parameters: ShockImpactParameters | None,
        dtype: jnp.dtype,
    ) -> tuple[Array, Array, Array]:
        if self.artificial_viscosity is None:
            zero = jnp.zeros_like(safe_jac)
            return zero, zero, jnp.asarray(True)
        if explicit_div_v is not None:
            div_v = explicit_div_v.astype(dtype)
        else:
            safe_dt = jnp.where(step_size > 0.0, step_size, jnp.ones_like(step_size))
            div_v = jnp.where(
                step_size > 0.0,
                jnp.log(safe_jac / safe_jac_old) / safe_dt,
                jnp.zeros_like(safe_jac),
            )
        h_av = (
            jnp.ones_like(safe_jac)
            if parameters is None
            else parameters.cell_size.astype(dtype)
        )
        av_resp = self.artificial_viscosity.evaluate(
            current_rho, sound_speed, h_av, div_v, step_size
        )
        return (
            av_resp.viscous_pressure,
            safe_jac * av_resp.dissipation_increment,
            av_resp.successful,
        )

    def _update_thermal_energy(
        self,
        temp_old: Array,
        e_int_old: Array,
        plastic_work_density: Array,
        p_degraded: Array,
        safe_jac: Array,
        safe_jac_old: Array,
        av_dissipation: Array,
        density: Array,
        dtype: jnp.dtype,
    ) -> tuple[Array, Array]:
        if self.thermal is not None:
            beta = self.thermal.taylor_quinney_beta.astype(dtype)
            d_temp = self.thermal.adiabatic_temperature_increment(
                plastic_work_density, density
            )
            temp_new = temp_old + d_temp
        else:
            beta = jnp.ones((), dtype=dtype)
            temp_new = temp_old
        vol_work_density = -p_degraded * (safe_jac - safe_jac_old)
        safe_rho = jnp.where(density > 0.0, density, jnp.ones_like(density))
        e_int_new = (
            e_int_old
            + (vol_work_density + av_dissipation + beta * plastic_work_density) / safe_rho
        )
        return temp_new, e_int_new

    def _point(
        self,
        deformation: Array,
        history: Array,
        density: Array,
        parameters: ShockImpactParameters | None,
        step_size: Array,
        explicit_div_v: Array | None,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, dict[str, Array]]:
        dtype = deformation.dtype
        identity = jnp.eye(3, dtype=dtype)
        metric = unpack_metric(history[:6])
        eps_p_old, damage_old, temp_old, e_int_old, jac_old = (
            history[6],
            history[7],
            history[8],
            history[9],
            history[10],
        )
        kin_solve = solve_small_linear(_SOLVE3, deformation, jnp.zeros_like(deformation))
        jac = kin_solve.determinant
        admitted = (
            kin_solve.successful
            & (jac > 0.0)
            & (jac_old > 0.0)
            & _positive_metric(metric)
            & jnp.all(jnp.isfinite(history))
            & (eps_p_old >= 0.0)
            & (damage_old >= 0.0)
            & (damage_old <= 1.0)
            & (density > 0.0)
            & jnp.isfinite(density)
            & jnp.isfinite(step_size)
            & (step_size >= 0.0)
        )
        safe_jac = jnp.where(admitted, jac, jnp.ones_like(jac))
        safe_jac_old = jnp.where(admitted, jac_old, jnp.ones_like(jac_old))
        eos_resp = self.eos.evaluate(safe_jac, jnp.where(admitted, e_int_old, 0.0))
        p_eos = eos_resp.pressure
        g_eff = self.strength.shear_modulus(p_eos, temp_old)

        trial_be = deformation @ metric @ deformation.T
        mapped = hermitian_spectral_map(
            jnp.where(admitted, trial_be, identity),
            _deviatoric_return_principal,
            (
                self.strength,
                jnp.where(admitted, eps_p_old, 0.0),
                temp_old,
                p_eos,
                step_size,
                jnp.log(safe_jac),
                jnp.where(g_eff > 0.0, g_eff, jnp.ones_like(g_eff)),
            ),
            function_id="shock-impact-deviatoric",
        )
        s_undamaged, corrected_be = mapped.values[0], mapped.values[1]
        inv = mapped.invariants
        dg = inv["plastic_increment"]
        q_cauchy = inv["equivalent_stress"]
        q_kirchhoff = inv["kirchhoff_equivalent_stress"]
        eps_p_rate = inv["plastic_strain_rate"]
        eps_p_new = eps_p_old + dg

        damage_new, degradation, triaxiality, fracture_strain = self._evaluate_damage(
            damage_old, dg, eps_p_rate, temp_old, p_eos, q_cauchy, parameters, dtype
        )
        current_rho = density / safe_jac
        q_av, av_dissipation, av_ok = self._evaluate_artificial_viscosity(
            current_rho,
            eos_resp.sound_speed,
            safe_jac,
            safe_jac_old,
            step_size,
            explicit_div_v,
            parameters,
            dtype,
        )

        # Single (1 - D) degradation on deviatoric stress and tensile pressure only.
        p_degraded = jnp.where(p_eos < 0.0, degradation * p_eos, p_eos)
        p_total = p_degraded + q_av
        s_final = degradation * s_undamaged
        tau = s_final - safe_jac * p_total * identity

        # Degraded plastic work density per unit reference volume.
        plastic_work_density = degradation * q_kirchhoff * dg
        temp_new, e_int_new = self._update_thermal_energy(
            temp_old,
            e_int_old,
            plastic_work_density,
            p_degraded,
            safe_jac,
            safe_jac_old,
            av_dissipation,
            density,
            dtype,
        )

        stress_solve = solve_small_linear(_SOLVE3, deformation, tau.T)
        left_solve = solve_small_linear(_SOLVE3, deformation, corrected_be)
        right_solve = solve_small_linear(_SOLVE3, deformation, left_solve.value.T)
        next_metric = right_solve.value.T
        next_state = jnp.concatenate(
            (
                pack_metric(next_metric),
                jnp.stack((eps_p_new, damage_new, temp_new, e_int_new, safe_jac)),
            )
        )

        # Effective longitudinal wave speed combining EOS and deviatoric shear stiffness.
        c_sq = eos_resp.sound_speed * eos_resp.sound_speed + (4.0 / 3.0) * jnp.maximum(
            g_eff, 0.0
        ) / jnp.where(current_rho > 0.0, current_rho, 1.0)
        c_sq_pos = c_sq > 0.0
        c_eff = jnp.where(c_sq_pos, jnp.sqrt(jnp.where(c_sq_pos, c_sq, 1.0)), 0.0)
        norm_bound = jnp.sum(deformation * deformation) / (2.0 * safe_jac)
        speed = c_eff * jnp.maximum(norm_bound, 1.0)
        energy = degradation * inv["elastic_dev_energy"] + density * jnp.maximum(
            e_int_new, 0.0
        )
        dissipation = plastic_work_density + av_dissipation

        valid = (
            admitted
            & eos_resp.admissible
            & mapped.valid
            & jnp.all(mapped.spectrum.eigenvalues > 0.0)
            & inv["root_converged"]
            & av_ok
            & (g_eff > 0.0)
            & stress_solve.successful
            & left_solve.successful
            & right_solve.successful
            & _positive_metric(next_metric)
            & jnp.all(jnp.isfinite(next_state))
            & jnp.isfinite(speed)
        )
        diagnostics = {
            "pressure": p_total,
            "eos_pressure": p_eos,
            "hugoniot_pressure": eos_resp.hugoniot_pressure,
            "hugoniot_denominator": eos_resp.hugoniot_denominator,
            "eos_sound_speed": eos_resp.sound_speed,
            "shear_modulus": g_eff,
            "equivalent_stress": degradation * q_cauchy,
            "undamaged_equivalent_stress": q_cauchy,
            "yield_stress": inv["yield_stress"],
            "equivalent_plastic_strain": eps_p_new,
            "plastic_strain_rate": eps_p_rate,
            "damage": damage_new,
            "degradation_factor": degradation,
            "triaxiality": triaxiality,
            "fracture_strain": fracture_strain,
            "temperature": temp_new,
            "specific_internal_energy": e_int_new,
            "artificial_viscosity_pressure": q_av,
            "artificial_viscosity_dissipation": av_dissipation,
            "plastic_work_density": plastic_work_density,
            "root_converged": inv["root_converged"],
            "tangent_successful": valid & mapped.derivative_valid,
        }
        return (
            jnp.where(valid, stress_solve.value.T, jnp.zeros((3, 3), dtype=dtype)),
            jnp.where(valid, next_state, history),
            jnp.where(valid, energy, jnp.zeros((), dtype=dtype)),
            jnp.where(valid, speed, jnp.zeros((), dtype=dtype)),
            jnp.where(valid, dissipation, jnp.zeros((), dtype=dtype)),
            jnp.where(valid, inv["branch_code"], -1).astype(jnp.int32),
            valid,
            diagnostics,
        )

    def evaluate(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: ShockImpactParameters | None,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMConstitutiveResponse:
        del time
        if parameters is not None and not isinstance(parameters, ShockImpactParameters):
            raise TypeError("parameters must be ShockImpactParameters or None.")
        deformation = jnp.asarray(deformation_gradient)
        if deformation.shape[-2:] != (3, 3):
            raise ValueError("Shock-impact deformation must end in 3x3.")
        batch_shape = deformation.shape[:-2]
        history = jnp.asarray(committed_state, dtype=deformation.dtype)
        if history.shape != batch_shape + self.state_shape:
            raise ValueError(
                f"Shock-impact history must have shape {batch_shape + self.state_shape}."
            )
        density = jnp.broadcast_to(
            jnp.asarray(reference_density, dtype=deformation.dtype), batch_shape
        )
        dt = jnp.asarray(step_size, dtype=deformation.dtype)
        flat_f = deformation.reshape((-1, 3, 3))
        flat_h = history.reshape((-1, 11))
        flat_rho = density.reshape((-1,))
        if parameters is not None and parameters.velocity_divergence is not None:
            div_v = jnp.broadcast_to(
                parameters.velocity_divergence.astype(deformation.dtype), batch_shape
            ).reshape((-1,))
            outputs = jax.vmap(
                lambda f, h, rho, dv: self._point(f, h, rho, parameters, dt, dv)
            )(flat_f, flat_h, flat_rho, div_v)
        else:
            outputs = jax.vmap(
                lambda f, h, rho: self._point(f, h, rho, parameters, dt, None)
            )(flat_f, flat_h, flat_rho)
        stress, state, energy, speed, dissipation, branch, valid, diagnostics = outputs
        suggested = jnp.where(
            valid, jnp.asarray(jnp.inf, dtype=deformation.dtype), 0.5 * dt
        )
        return MPMConstitutiveResponse(
            stress.reshape(batch_shape + (3, 3)),
            state.reshape(batch_shape + self.state_shape),
            energy.reshape(batch_shape),
            speed.reshape(batch_shape),
            dissipation_increment=dissipation.reshape(batch_shape),
            branch_code=branch.reshape(batch_shape),
            suggested_step=suggested.reshape(batch_shape),
            successful=valid.reshape(batch_shape),
            admissible=valid.reshape(batch_shape),
            diagnostics={
                name: value.reshape(batch_shape) for name, value in diagnostics.items()
            },
        )

    def evaluate_linearized(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: ShockImpactParameters | None,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMLinearizedConstitutiveResponse:
        response = self.evaluate(
            deformation_gradient,
            committed_state,
            reference_density,
            parameters,
            time,
            step_size,
        )
        deformation = jnp.asarray(deformation_gradient)
        batch_shape = deformation.shape[:-2]
        history = jnp.asarray(committed_state, dtype=deformation.dtype)
        density = jnp.broadcast_to(
            jnp.asarray(reference_density, dtype=deformation.dtype), batch_shape
        )
        dt = jnp.asarray(step_size, dtype=deformation.dtype)

        if parameters is not None and parameters.velocity_divergence is not None:
            div_v = jnp.broadcast_to(
                parameters.velocity_divergence.astype(deformation.dtype), batch_shape
            ).reshape((-1,))

            def point_stress_dv(f: Array, h: Array, rho: Array, dv: Array) -> Array:
                return self._point(f, h, rho, parameters, dt, dv)[0]

            tangent = jax.vmap(jax.jacfwd(point_stress_dv, argnums=0))(
                deformation.reshape((-1, 3, 3)),
                history.reshape((-1, 11)),
                density.reshape((-1,)),
                div_v,
            ).reshape(batch_shape + (3, 3, 3, 3))
        else:

            def point_stress(f: Array, h: Array, rho: Array) -> Array:
                return self._point(f, h, rho, parameters, dt, None)[0]

            tangent = jax.vmap(jax.jacfwd(point_stress))(
                deformation.reshape((-1, 3, 3)),
                history.reshape((-1, 11)),
                density.reshape((-1,)),
            ).reshape(batch_shape + (3, 3, 3, 3))
        successful = (
            response.successful
            & response.diagnostics["tangent_successful"]
            & jnp.all(jnp.isfinite(tangent), axis=(-4, -3, -2, -1))
        )
        return MPMLinearizedConstitutiveResponse(response, tangent, successful)


__all__ = [
    "AbstractDeviatoricStrengthLaw",
    "JohnsonCookDamageEvaluation",
    "JohnsonCookStrengthLaw",
    "MPMArtificialViscosityPlan",
    "MPMArtificialViscosityResponse",
    "MeshObjectiveJohnsonCookDamage",
    "MieGruneisenEOSResponse",
    "MieGruneisenShockEOS",
    "ShockImpactMPMConstitutivePlan",
    "ShockImpactParameters",
    "SteinbergGuinanStrengthLaw",
    "SwiftHardeningLaw",
    "TaylorQuinneyThermalCoupling",
    "ThermalConductionStepResult",
    "step_thermal_conduction_p2g_g2p",
]
