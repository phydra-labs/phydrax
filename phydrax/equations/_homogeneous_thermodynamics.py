#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import abc
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.ein import contract

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..typing import checked
from ._chemical_species import ChemicalPhaseKind, ChemicalSpeciesSchema
from ._chemical_thermodynamics import (
    AbstractSpeciesThermodynamicsPlan,
    PolynomialSpeciesThermodynamicsPlan,
    UNIVERSAL_GAS_CONSTANT,
)


def _common_inexact_dtype(*arrays: Array) -> np.dtype[Any]:
    """Resolve one explicit common JAX dtype across mixed-precision public inputs."""
    return jax.dtypes.canonicalize_dtype(
        np.result_type(*(array.dtype for array in arrays))
    )


def _clamp_inclusive(value: Array, lower: float, upper: float, /) -> Array:
    """Clamp into [lower, upper] while preserving unit derivative at endpoints."""
    low = jnp.full_like(value, lower)
    high = jnp.full_like(value, upper)
    return jnp.where(value < low, low, jnp.where(value > high, high, value))


def _normalize_composition(composition: Array, /) -> Array:
    """Project nonnegative mole fractions without tie-breaking subgradients at 0 or 1."""
    clipped = jnp.where(composition >= 0.0, composition, jnp.zeros_like(composition))
    composition_sum = jnp.sum(clipped, axis=-1, keepdims=True)
    scale = jnp.where(
        composition_sum > 1.0, composition_sum, jnp.ones_like(composition_sum)
    )
    return clipped / scale


@final
class ThermodynamicDomainEvidence(StrictModule):
    temperature_margin: Array
    composition_margin: Array
    density_margin: Array
    heat_capacity_margin: Array
    mechanical_stability_margin: Array
    sound_speed_squared_margin: Array
    successful: Array
    model_id: str = eqx.field(static=True)


@final
class HomogeneousThermodynamicEvaluation(StrictModule):
    temperature: Array
    molar_density: Array
    mole_fraction: Array
    mass_density: Array
    molar_mass: Array
    molar_helmholtz_energy: Array
    molar_internal_energy: Array
    molar_enthalpy: Array
    molar_entropy: Array
    molar_gibbs_energy: Array
    molar_heat_capacity_volume: Array
    molar_heat_capacity_pressure: Array
    pressure: Array
    pressure_temperature_derivative: Array
    pressure_molar_density_derivative: Array
    isothermal_compressibility: Array
    thermal_expansion: Array
    frozen_sound_speed_squared: Array
    evidence: ThermodynamicDomainEvidence
    model_id: str = eqx.field(static=True)


@final
class HomogeneousChemicalEvaluation(StrictModule):
    state: HomogeneousThermodynamicEvaluation
    chemical_potential: Array
    log_fugacity_coefficient: Array
    successful: Array
    model_id: str = eqx.field(static=True)


@final
class DensityEnergyStateResult(StrictModule):
    state: HomogeneousThermodynamicEvaluation
    species_mass_density: Array
    internal_energy_density: Array
    energy_residual: Array
    temperature_bracket_margin: Array
    iteration_count: Array
    successful: Array
    model_id: str = eqx.field(static=True)


class AbstractMolarHelmholtzTerm(StrictModule, NonTrainableState, abc.ABC):
    schema: ChemicalSpeciesSchema
    term_id: str = eqx.field(static=True)

    @abc.abstractmethod
    def molar_helmholtz_energy(
        self,
        temperature: ArrayLike,
        molar_density: ArrayLike,
        mole_fraction: ArrayLike,
        /,
    ) -> Array:
        raise NotImplementedError


@final
class IdealGasReferenceHelmholtzTerm(AbstractMolarHelmholtzTerm):
    """Ideal-gas species reference calorics plus ideal mixing."""

    thermodynamics: AbstractSpeciesThermodynamicsPlan
    standard_pressure: float = eqx.field(static=True)

    @checked
    def __init__(
        self,
        schema: ChemicalSpeciesSchema,
        thermodynamics: AbstractSpeciesThermodynamicsPlan,
        /,
    ) -> None:
        if thermodynamics.schema.schema_id != schema.schema_id:
            raise ValueError("Species thermodynamics and schema must match exactly.")
        if any(phase is not ChemicalPhaseKind.GAS for phase in schema.phases):
            raise ValueError(
                "Ideal gas mixture thermodynamics requires only gas species."
            )
        if len(set(int(value) for value in np.asarray(schema.phase_ids))) != 1:
            raise ValueError(
                "Ideal gas mixture species must share one gas phase instance."
            )
        if schema.species_count != schema.component_count or not np.array_equal(
            np.asarray(schema.species_component_indices),
            np.arange(schema.species_count),
        ):
            raise ValueError(
                "Ideal gas mixture thermodynamics requires one species occurrence per component in catalog order."
            )
        phase = schema.phase_specs[int(np.asarray(schema.phase_ids)[0])]
        if phase.standard_pressure is None:
            raise ValueError("Gas phase standard pressure is required.")
        generated = canonical_fingerprint(
            {
                "kind": "ideal-gas-reference-helmholtz",
                "schema": schema.schema_id,
                "thermodynamics": thermodynamics.thermodynamics_id,
                "standard_pressure": phase.standard_pressure,
            }
        )
        self.schema = schema
        self.thermodynamics = thermodynamics
        self.standard_pressure = phase.standard_pressure
        self.term_id = generated

    def molar_helmholtz_energy(
        self,
        temperature: ArrayLike,
        molar_density: ArrayLike,
        mole_fraction: ArrayLike,
        /,
    ) -> Array:
        temperature_value, density, composition = _broadcast_state(
            temperature,
            molar_density,
            mole_fraction,
            self.schema.species_count,
        )
        thermo = self.thermodynamics.evaluate(temperature_value)
        rt = UNIVERSAL_GAS_CONSTANT * temperature_value[..., None]
        density_pressure_ratio = density[..., None] * rt / self.standard_pressure
        base_term = thermo.molar_gibbs_energy - rt + rt * jnp.log(density_pressure_ratio)
        positive = composition > 0.0
        safe_fraction = jnp.where(positive, composition, jnp.ones_like(composition))
        mixing = jnp.where(
            positive,
            composition * jnp.log(safe_fraction),
            jnp.zeros_like(composition),
        )
        return jnp.sum(composition * base_term + rt * mixing, axis=-1)

    def standard_gibbs_energy(self, temperature: ArrayLike, /) -> Array:
        return self.thermodynamics.evaluate(temperature).molar_gibbs_energy


@final
class ZeroResidualHelmholtzTerm(AbstractMolarHelmholtzTerm):
    """Zero residual term for ideal mixtures."""

    @checked
    def __init__(self, schema: ChemicalSpeciesSchema, /) -> None:
        self.schema = schema
        self.term_id = canonical_fingerprint(
            {"kind": "zero-residual-helmholtz", "schema": schema.schema_id}
        )

    def molar_helmholtz_energy(
        self,
        temperature: ArrayLike,
        molar_density: ArrayLike,
        mole_fraction: ArrayLike,
        /,
    ) -> Array:
        temperature_value = jnp.asarray(temperature)
        density = jnp.asarray(molar_density)
        composition = jnp.asarray(mole_fraction)
        return jnp.zeros(
            jnp.broadcast_shapes(
                temperature_value.shape,
                density.shape,
                composition.shape[:-1],
            ),
            dtype=_common_inexact_dtype(temperature_value, density, composition),
        )


@final
class HomogeneousHelmholtzPlan(StrictModule, NonTrainableState):
    """Complete homogeneous phase thermodynamics derived from Helmholtz energy."""

    ideal: IdealGasReferenceHelmholtzTerm
    residual: AbstractMolarHelmholtzTerm
    minimum_molar_density: float = eqx.field(static=True)
    maximum_molar_density: float = eqx.field(static=True)
    composition_tolerance: float = eqx.field(static=True)
    model_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        ideal: IdealGasReferenceHelmholtzTerm,
        residual: AbstractMolarHelmholtzTerm,
        /,
        *,
        minimum_molar_density: float = 1.0e-12,
        maximum_molar_density: float = 1.0e8,
        composition_tolerance: float = 1.0e-10,
    ) -> None:
        if ideal.schema.schema_id != residual.schema.schema_id:
            raise ValueError("Ideal and residual Helmholtz schemas must match exactly.")
        lower = float(minimum_molar_density)
        upper = float(maximum_molar_density)
        tolerance = float(composition_tolerance)
        if not 0.0 < lower < upper or not np.isfinite(upper):
            raise ValueError(
                "Molar-density bounds must be finite, positive, and ordered."
            )
        if not np.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("composition_tolerance must be finite and positive.")
        generated = canonical_fingerprint(
            {
                "kind": "homogeneous-helmholtz",
                "ideal": ideal.term_id,
                "residual": residual.term_id,
                "density_bounds": [lower, upper],
                "composition_tolerance": tolerance,
            }
        )
        self.ideal = ideal
        self.residual = residual
        self.minimum_molar_density = lower
        self.maximum_molar_density = upper
        self.composition_tolerance = tolerance
        self.model_id = generated

    @property
    def schema(self) -> ChemicalSpeciesSchema:
        return self.ideal.schema

    @property
    def thermodynamics(self) -> AbstractSpeciesThermodynamicsPlan:
        return self.ideal.thermodynamics

    def molar_helmholtz_energy(
        self,
        temperature: ArrayLike,
        molar_density: ArrayLike,
        mole_fraction: ArrayLike,
        /,
    ) -> Array:
        return self.ideal.molar_helmholtz_energy(
            temperature, molar_density, mole_fraction
        ) + self.residual.molar_helmholtz_energy(
            temperature, molar_density, mole_fraction
        )

    def evaluate(
        self,
        temperature: ArrayLike,
        molar_density: ArrayLike,
        mole_fraction: ArrayLike,
        /,
    ) -> HomogeneousThermodynamicEvaluation:
        temperature_value, density, composition = _broadcast_state(
            temperature,
            molar_density,
            mole_fraction,
            self.schema.species_count,
        )
        if isinstance(self.residual, ZeroResidualHelmholtzTerm):
            return self._evaluate_ideal_gas(temperature_value, density, composition)
        shape = temperature_value.shape
        flat_temperature = temperature_value.reshape((-1,))
        flat_density = density.reshape((-1,))
        flat_composition = composition.reshape((-1, self.schema.species_count))
        outputs = jax.vmap(self._evaluate_scalar)(
            flat_temperature,
            flat_density,
            flat_composition,
        )
        return jax.tree_util.tree_map(
            lambda value: value.reshape(shape + value.shape[1:]),
            outputs,
        )

    def _assemble_evaluation(
        self,
        temperature: Array,
        density: Array,
        composition: Array,
        safe_temperature: Array,
        safe_density: Array,
        safe_composition: Array,
        a: Array,
        internal_energy: Array,
        entropy: Array,
        cv: Array,
        pressure: Array,
        pressure_t: Array,
        pressure_c: Array,
        thermo_successful: Array,
        /,
    ) -> HomogeneousThermodynamicEvaluation:
        dtype = safe_temperature.dtype
        enthalpy = internal_energy + pressure / safe_density
        gibbs = a + pressure / safe_density
        safe_pressure_c = jnp.where(
            pressure_c > 0.0, pressure_c, jnp.ones_like(pressure_c)
        )
        cp = cv + safe_temperature * pressure_t**2 / (safe_density**2 * safe_pressure_c)
        molar_mass = contract(
            "...s,s->...",
            safe_composition,
            self.schema.molar_masses.astype(dtype),
        )
        sound_numerator = pressure_c + safe_temperature * pressure_t**2 / (
            safe_density**2 * jnp.where(cv > 0.0, cv, jnp.ones_like(cv))
        )
        sound_squared = sound_numerator / jnp.where(
            molar_mass > 0.0, molar_mass, jnp.ones_like(molar_mass)
        )
        tolerance = jnp.maximum(
            jnp.asarray(self.composition_tolerance, dtype=dtype),
            16.0 * jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype),
        )
        temperature_margin = jnp.minimum(
            safe_temperature - self.thermodynamics.minimum_temperature,
            self.thermodynamics.maximum_temperature - safe_temperature,
        )
        composition_margin = jnp.min(safe_composition, axis=-1)
        density_margin = jnp.minimum(
            safe_density - self.minimum_molar_density,
            self.maximum_molar_density - safe_density,
        )
        successful = (
            jnp.isfinite(temperature)
            & jnp.isfinite(density)
            & jnp.all(jnp.isfinite(composition), axis=-1)
            & (temperature >= self.thermodynamics.minimum_temperature)
            & (temperature <= self.thermodynamics.maximum_temperature)
            & (density >= self.minimum_molar_density)
            & (density <= self.maximum_molar_density)
            & jnp.all(composition >= 0.0, axis=-1)
            & (jnp.abs(jnp.sum(composition, axis=-1) - 1.0) <= tolerance)
            & thermo_successful
            & jnp.isfinite(a)
            & jnp.isfinite(pressure)
            & (cv > 0.0)
            & (pressure_c > 0.0)
            & (sound_squared > 0.0)
        )
        evidence = ThermodynamicDomainEvidence(
            temperature_margin,
            composition_margin,
            density_margin,
            cv,
            pressure_c,
            sound_squared,
            successful,
            self.model_id,
        )
        return HomogeneousThermodynamicEvaluation(
            safe_temperature,
            safe_density,
            safe_composition,
            safe_density * molar_mass,
            molar_mass,
            a,
            internal_energy,
            enthalpy,
            entropy,
            gibbs,
            cv,
            cp,
            pressure,
            pressure_t,
            pressure_c,
            1.0 / (safe_density * safe_pressure_c),
            pressure_t / (safe_density * safe_pressure_c),
            sound_squared,
            evidence,
            self.model_id,
        )

    def _evaluate_ideal_gas(
        self,
        temperature: Array,
        density: Array,
        composition: Array,
    ) -> HomogeneousThermodynamicEvaluation:
        """Exact closed-form ideal-gas evaluation matching Helmholtz derivatives."""
        safe_temperature = _clamp_inclusive(
            temperature,
            self.thermodynamics.minimum_temperature,
            self.thermodynamics.maximum_temperature,
        )
        safe_density = _clamp_inclusive(
            density,
            self.minimum_molar_density,
            self.maximum_molar_density,
        )
        safe_composition = _normalize_composition(composition)
        x_sum = jnp.sum(safe_composition, axis=-1)
        thermo = self.thermodynamics.evaluate(safe_temperature)
        rt = UNIVERSAL_GAS_CONSTANT * safe_temperature[..., None]
        log_density_ratio = jnp.log(
            safe_density[..., None] * rt / self.ideal.standard_pressure
        )
        positive = safe_composition > 0.0
        safe_fraction = jnp.where(
            positive, safe_composition, jnp.ones_like(safe_composition)
        )
        x_log_x = jnp.where(
            positive,
            safe_composition * jnp.log(safe_fraction),
            jnp.zeros_like(safe_composition),
        )
        a = jnp.sum(
            safe_composition * (thermo.molar_gibbs_energy - rt + rt * log_density_ratio)
            + rt * x_log_x,
            axis=-1,
        )
        entropy = jnp.sum(
            safe_composition
            * (thermo.molar_entropy - UNIVERSAL_GAS_CONSTANT * log_density_ratio)
            - UNIVERSAL_GAS_CONSTANT * x_log_x,
            axis=-1,
        )
        internal_energy = jnp.sum(
            safe_composition * thermo.molar_internal_energy, axis=-1
        )
        cv = jnp.sum(safe_composition * thermo.molar_heat_capacity_volume, axis=-1)
        pressure = x_sum * safe_density * UNIVERSAL_GAS_CONSTANT * safe_temperature
        pressure_t = x_sum * safe_density * UNIVERSAL_GAS_CONSTANT
        pressure_c = x_sum * UNIVERSAL_GAS_CONSTANT * safe_temperature
        return self._assemble_evaluation(
            temperature,
            density,
            composition,
            safe_temperature,
            safe_density,
            safe_composition,
            a,
            internal_energy,
            entropy,
            cv,
            pressure,
            pressure_t,
            pressure_c,
            thermo.successful,
        )

    def evaluate_chemical(
        self,
        temperature: ArrayLike,
        molar_density: ArrayLike,
        mole_fraction: ArrayLike,
        /,
    ) -> HomogeneousChemicalEvaluation:
        state = self.evaluate(temperature, molar_density, mole_fraction)
        temperature_value = state.temperature
        density = state.molar_density
        composition = state.mole_fraction
        shape = temperature_value.shape
        flat_temperature = temperature_value.reshape((-1,))
        flat_density = density.reshape((-1,))
        flat_composition = composition.reshape((-1, self.schema.species_count))
        chemical_potential = jax.vmap(self._chemical_potential_scalar)(
            flat_temperature,
            flat_density,
            flat_composition,
        ).reshape(shape + (self.schema.species_count,))
        standard_gibbs = self.ideal.standard_gibbs_energy(temperature_value)
        safe_fraction = jnp.where(
            composition > 0.0, composition, jnp.ones_like(composition)
        )
        ideal_pressure_potential = standard_gibbs + (
            UNIVERSAL_GAS_CONSTANT
            * temperature_value[..., None]
            * jnp.log(
                safe_fraction * state.pressure[..., None] / self.ideal.standard_pressure
            )
        )
        log_fugacity = (chemical_potential - ideal_pressure_potential) / (
            UNIVERSAL_GAS_CONSTANT * temperature_value[..., None]
        )
        log_fugacity = jnp.where(
            composition > 0.0, log_fugacity, jnp.full_like(log_fugacity, jnp.inf)
        )
        successful = state.evidence.successful & jnp.all(
            jnp.isfinite(chemical_potential), axis=-1
        )
        return HomogeneousChemicalEvaluation(
            state,
            chemical_potential,
            log_fugacity,
            successful,
            self.model_id,
        )

    def evaluate_density_temperature(
        self,
        species_mass_density: ArrayLike,
        temperature: ArrayLike,
        /,
    ) -> HomogeneousThermodynamicEvaluation:
        density = jnp.asarray(species_mass_density)
        temperature_value = jnp.asarray(temperature)
        if density.ndim < 1 or density.shape[-1] != self.schema.species_count:
            raise ValueError("species_mass_density must end in the species axis.")
        if not (
            jnp.issubdtype(density.dtype, jnp.inexact)
            and jnp.issubdtype(temperature_value.dtype, jnp.inexact)
        ):
            raise TypeError(
                "species_mass_density and temperature must have inexact dtype."
            )
        dtype = _common_inexact_dtype(density, temperature_value)
        density = density.astype(dtype)
        temperature_value = temperature_value.astype(dtype)
        masses = self.schema.molar_masses.astype(dtype).reshape(
            (1,) * (density.ndim - 1) + (self.schema.species_count,)
        )
        concentration = density / masses
        molar_density = jnp.sum(concentration, axis=-1)
        safe_density = jnp.maximum(
            molar_density,
            jnp.asarray(self.minimum_molar_density, dtype=dtype),
        )
        composition = concentration / safe_density[..., None]
        return self.evaluate(temperature_value, safe_density, composition)

    def _solve_density_energy_constant_cv(
        self,
        calorics: PolynomialSpeciesThermodynamicsPlan,
        density: Array,
        target: Array,
        molar_density: Array,
        composition: Array,
        lower: Array,
        upper: Array,
        tolerance: Array,
        /,
    ) -> DensityEnergyStateResult:
        dtype = target.dtype
        cv_species = calorics.heat_capacity_volume_coefficients[:, 0].astype(dtype)
        u_ref_species = calorics.reference_molar_internal_energy.astype(dtype)
        cv_mix = contract("...s,s->...", composition, cv_species)
        u_ref_mix = contract("...s,s->...", composition, u_ref_species)
        t_ref = jnp.asarray(calorics.reference_temperature, dtype=dtype)
        denom = molar_density * cv_mix
        lower_res = molar_density * (u_ref_mix + cv_mix * (lower - t_ref)) - target
        upper_res = molar_density * (u_ref_mix + cv_mix * (upper - t_ref)) - target
        bracketed = (
            jnp.isfinite(lower_res)
            & jnp.isfinite(upper_res)
            & (lower_res <= tolerance)
            & (upper_res >= -tolerance)
            & (denom > 0.0)
        )
        safe_denom = jnp.where(denom > 0.0, denom, jnp.ones_like(denom))
        t_exact = t_ref + (target - molar_density * u_ref_mix) / safe_denom
        t_clamped = jnp.clip(t_exact, lower, upper)
        t_bracketed = jax.lax.stop_gradient(t_clamped) + (
            t_exact - jax.lax.stop_gradient(t_exact)
        )
        temperature_value = jnp.where(
            bracketed,
            t_bracketed,
            jax.lax.stop_gradient(t_clamped),
        )
        state = self.evaluate_density_temperature(density, temperature_value)
        energy_residual = (
            molar_density * (u_ref_mix + cv_mix * (temperature_value - t_ref)) - target
        )
        successful = (
            bracketed
            & state.evidence.successful
            & jnp.isfinite(energy_residual)
            & (jnp.abs(energy_residual) <= tolerance)
        )
        return DensityEnergyStateResult(
            state,
            density,
            target,
            energy_residual,
            jnp.zeros_like(target),
            jnp.ones(target.shape, dtype=jnp.int32),
            successful,
            self.model_id,
        )

    def _solve_density_energy_bisection(
        self,
        density: Array,
        target: Array,
        molar_density: Array,
        safe_molar_density: Array,
        composition: Array,
        lower: Array,
        upper: Array,
        tolerance: Array,
        iterations: int,
        /,
    ) -> DensityEnergyStateResult:
        def residual(temperature_value: Array) -> Array:
            def total_molar_helmholtz(temperature_argument: Array) -> Array:
                return jnp.sum(
                    self.molar_helmholtz_energy(
                        temperature_argument,
                        safe_molar_density,
                        composition,
                    )
                )

            molar_helmholtz = self.molar_helmholtz_energy(
                temperature_value,
                safe_molar_density,
                composition,
            )
            temperature_derivative = jax.grad(total_molar_helmholtz)(temperature_value)
            molar_internal_energy = (
                molar_helmholtz - temperature_value * temperature_derivative
            )
            return molar_density * molar_internal_energy - target

        lower_residual = residual(lower)
        upper_residual = residual(upper)
        bracketed = (
            jnp.isfinite(lower_residual)
            & jnp.isfinite(upper_residual)
            & (lower_residual <= tolerance)
            & (upper_residual >= -tolerance)
        )

        def body(_: Array, bounds: tuple[Array, Array]) -> tuple[Array, Array]:
            low, high = bounds
            midpoint = 0.5 * (low + high)
            value = residual(midpoint)
            use_upper = value >= 0.0
            return (
                jnp.where(use_upper, low, midpoint),
                jnp.where(use_upper, midpoint, high),
            )

        lower_final, upper_final = jax.lax.fori_loop(0, iterations, body, (lower, upper))
        lower_stopped = jax.lax.stop_gradient(lower_final)
        upper_stopped = jax.lax.stop_gradient(upper_final)
        t_mid = 0.5 * (lower_stopped + upper_stopped)
        res_mid = jax.lax.stop_gradient(residual(t_mid))
        _, slope_mid = jax.jvp(residual, (t_mid,), (jnp.ones_like(t_mid),))
        slope_mid_stopped = jax.lax.stop_gradient(slope_mid)
        safe_slope_mid = jnp.where(
            slope_mid_stopped > 0.0, slope_mid_stopped, jnp.ones_like(slope_mid_stopped)
        )
        t_primal = jax.lax.stop_gradient(
            jnp.where(
                bracketed & (slope_mid_stopped > 0.0),
                jnp.clip(t_mid - res_mid / safe_slope_mid, lower_stopped, upper_stopped),
                t_mid,
            )
        )
        res_star = residual(t_primal)
        _, d_res_dt = jax.jvp(residual, (t_primal,), (jnp.ones_like(t_primal),))
        slope_stopped = jax.lax.stop_gradient(d_res_dt)
        safe_slope = jnp.where(
            slope_stopped > 0.0, slope_stopped, jnp.ones_like(slope_stopped)
        )
        ift_tangent = -(res_star - jax.lax.stop_gradient(res_star)) / safe_slope
        temperature_value = jnp.where(
            bracketed & (slope_stopped > 0.0),
            t_primal + ift_tangent,
            t_primal,
        )
        state = self.evaluate_density_temperature(density, temperature_value)
        energy_residual = residual(temperature_value)
        successful = (
            bracketed
            & state.evidence.successful
            & jnp.isfinite(energy_residual)
            & (jnp.abs(energy_residual) <= tolerance)
        )
        return DensityEnergyStateResult(
            state,
            density,
            target,
            energy_residual,
            0.5 * (upper_stopped - lower_stopped),
            jnp.full(target.shape, iterations, dtype=jnp.int32),
            successful,
            self.model_id,
        )

    def solve_density_energy(
        self,
        species_mass_density: ArrayLike,
        internal_energy_density: ArrayLike,
        /,
        *,
        maximum_iterations: int = 80,
    ) -> DensityEnergyStateResult:
        density = jnp.asarray(species_mass_density)
        target = jnp.asarray(internal_energy_density)
        if density.ndim < 1 or density.shape[-1] != self.schema.species_count:
            raise ValueError("species_mass_density must end in the species axis.")
        if target.shape != density.shape[:-1]:
            raise ValueError(
                "internal_energy_density must match the leading state shape."
            )
        if not (
            jnp.issubdtype(density.dtype, jnp.inexact)
            and jnp.issubdtype(target.dtype, jnp.inexact)
        ):
            raise TypeError(
                "species_mass_density and internal_energy_density must have inexact dtype."
            )
        iterations = int(maximum_iterations)
        if iterations <= 0:
            raise ValueError("maximum_iterations must be positive.")
        dtype = _common_inexact_dtype(density, target)
        density = density.astype(dtype)
        target = target.astype(dtype)
        lower = jnp.full_like(target, self.thermodynamics.minimum_temperature)
        upper = jnp.full_like(target, self.thermodynamics.maximum_temperature)
        masses = self.schema.molar_masses.astype(dtype).reshape(
            (1,) * (density.ndim - 1) + (self.schema.species_count,)
        )
        concentration = density / masses
        molar_density = jnp.sum(concentration, axis=-1)
        safe_molar_density = jnp.maximum(
            molar_density,
            jnp.asarray(self.minimum_molar_density, dtype=dtype),
        )
        composition = _normalize_composition(
            concentration / safe_molar_density[..., None]
        )
        tolerance = (
            256.0
            * jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
            * jnp.maximum(jnp.abs(target), jnp.ones_like(target))
        )
        if (
            isinstance(self.residual, ZeroResidualHelmholtzTerm)
            and isinstance(self.ideal.thermodynamics, PolynomialSpeciesThermodynamicsPlan)
            and self.ideal.thermodynamics.heat_capacity_volume_coefficients.shape[1] == 1
        ):
            return self._solve_density_energy_constant_cv(
                self.ideal.thermodynamics,
                density,
                target,
                molar_density,
                composition,
                lower,
                upper,
                tolerance,
            )
        return self._solve_density_energy_bisection(
            density,
            target,
            molar_density,
            safe_molar_density,
            composition,
            lower,
            upper,
            tolerance,
            iterations,
        )

    def _evaluate_scalar(
        self, temperature: Array, density: Array, composition: Array
    ) -> HomogeneousThermodynamicEvaluation:
        safe_temperature = _clamp_inclusive(
            temperature,
            self.thermodynamics.minimum_temperature,
            self.thermodynamics.maximum_temperature,
        )
        safe_density = _clamp_inclusive(
            density,
            self.minimum_molar_density,
            self.maximum_molar_density,
        )
        safe_composition = _normalize_composition(composition)

        def energy(t: Array, c: Array) -> Array:
            return self.molar_helmholtz_energy(t, c, safe_composition)

        a = energy(safe_temperature, safe_density)
        a_t = jax.grad(energy, argnums=0)(safe_temperature, safe_density)
        a_c = jax.grad(energy, argnums=1)(safe_temperature, safe_density)
        a_tt = jax.grad(jax.grad(energy, argnums=0), argnums=0)(
            safe_temperature, safe_density
        )
        a_ct = jax.grad(jax.grad(energy, argnums=1), argnums=0)(
            safe_temperature, safe_density
        )
        a_cc = jax.grad(jax.grad(energy, argnums=1), argnums=1)(
            safe_temperature, safe_density
        )
        pressure = safe_density**2 * a_c
        pressure_t = safe_density**2 * a_ct
        pressure_c = 2.0 * safe_density * a_c + safe_density**2 * a_cc
        entropy = -a_t
        internal_energy = a - safe_temperature * a_t
        cv = -safe_temperature * a_tt
        thermo_success = self.thermodynamics.evaluate(safe_temperature).successful
        return self._assemble_evaluation(
            temperature,
            density,
            composition,
            safe_temperature,
            safe_density,
            safe_composition,
            a,
            internal_energy,
            entropy,
            cv,
            pressure,
            pressure_t,
            pressure_c,
            thermo_success,
        )

    def _chemical_potential_scalar(
        self, temperature: Array, density: Array, composition: Array
    ) -> Array:
        def energy(c: Array, x: Array) -> Array:
            return self.molar_helmholtz_energy(temperature, c, x)

        molar_energy = energy(density, composition)
        density_derivative = jax.grad(energy, argnums=0)(density, composition)
        composition_derivative = jax.grad(energy, argnums=1)(density, composition)
        mean_composition_derivative = contract(
            "s,s->", composition, composition_derivative
        )
        return (
            molar_energy
            + density * density_derivative
            + composition_derivative
            - mean_composition_derivative
        )


def _broadcast_state(
    temperature: ArrayLike,
    molar_density: ArrayLike,
    mole_fraction: ArrayLike,
    species_count: int,
) -> tuple[Array, Array, Array]:
    temperature_value = jnp.asarray(temperature)
    density = jnp.asarray(molar_density)
    composition = jnp.asarray(mole_fraction)
    if composition.ndim < 1 or composition.shape[-1] != species_count:
        raise ValueError("mole_fraction must end in the species axis.")
    if not jnp.issubdtype(temperature_value.dtype, jnp.inexact):
        raise TypeError("temperature must have inexact dtype.")
    dtype = _common_inexact_dtype(temperature_value, density, composition)
    shape = jnp.broadcast_shapes(
        temperature_value.shape,
        density.shape,
        composition.shape[:-1],
    )
    return (
        jnp.broadcast_to(temperature_value, shape).astype(dtype),
        jnp.broadcast_to(density, shape).astype(dtype),
        jnp.broadcast_to(composition, shape + (species_count,)).astype(dtype),
    )


__all__ = [
    "AbstractMolarHelmholtzTerm",
    "DensityEnergyStateResult",
    "HomogeneousChemicalEvaluation",
    "HomogeneousHelmholtzPlan",
    "HomogeneousThermodynamicEvaluation",
    "IdealGasReferenceHelmholtzTerm",
    "ThermodynamicDomainEvidence",
    "ZeroResidualHelmholtzTerm",
]
