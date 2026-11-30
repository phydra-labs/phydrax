#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import Any, assert_never, final, Literal, TypeAlias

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
from ..typing import checked, parse
from ._gas_dynamics import HomogeneousMixtureCompressibleNavierStokesSystem
from ._homogeneous_thermodynamics import (
    DensityEnergyStateResult,
    HomogeneousHelmholtzPlan,
)
from ._hyperbolic_systems import (
    AbstractAdmissibleSystem,
    AbstractCharacteristicSystem,
    AbstractEntropyDiffusionSystem,
    AbstractNormalCharacteristicSystem,
    AbstractNormalFrameSystem,
    AbstractNormalReflectionSystem,
    ConservationDiffusionEvaluation,
)


SpalartAllmarasVariant: TypeAlias = Literal["sa-negative-noft2", "sa-negative"]


def _as_real_float(value: float, name: str, /) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real float, not {type(value).__name__}.")
    return float(value)


def _signed_floor(value: Array, floor: Array, /) -> Array:
    sign = jnp.where(value < 0.0, -1.0, 1.0)
    return jnp.where(jnp.abs(value) < floor, sign * floor, value)


def _safe_sqrt(value: Array, /) -> Array:
    positive = value > 0.0
    return jnp.where(
        positive,
        jnp.sqrt(jnp.where(positive, value, jnp.ones_like(value))),
        jnp.zeros_like(value),
    )


def _denominator_floor(dtype: jnp.dtype[Any], /) -> Array:
    # Guarantees 1 / d**2 cannot overflow in JAX reverse-mode division.
    return jnp.asarray(16.0 * np.sqrt(float(np.finfo(dtype).tiny)), dtype=dtype)


def _bounded_positive_ratio(
    numerator: Array,
    denominator: Array,
    cap: Array,
    /,
) -> Array:
    denom_floor = _denominator_floor(numerator.dtype)
    active = (
        (numerator > 0.0) & (denominator > denom_floor) & (numerator < cap * denominator)
    )
    safe_denominator = jnp.where(active, denominator, jnp.ones_like(denominator))
    ratio = numerator / safe_denominator
    return jnp.where(
        numerator <= 0.0,
        jnp.zeros_like(numerator),
        jnp.where(active, ratio, cap),
    )


def _validate_sa_inputs(
    density: ArrayLike,
    molecular_kinematic_viscosity: ArrayLike,
    working_variable: ArrayLike,
    velocity_gradient: ArrayLike,
    working_variable_gradient: ArrayLike,
    wall_distance: ArrayLike,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    density_ = jnp.asarray(density)
    dtype = density_.dtype
    molecular = jnp.asarray(molecular_kinematic_viscosity, dtype=dtype)
    working = jnp.asarray(working_variable, dtype=dtype)
    velocity_gradient_ = jnp.asarray(velocity_gradient, dtype=dtype)
    gradient = jnp.asarray(working_variable_gradient, dtype=dtype)
    distance = jnp.asarray(wall_distance, dtype=dtype)
    if velocity_gradient_.ndim < 2:
        raise ValueError("SA-neg velocity_gradient must have at least two axes.")
    cell_shape = density_.shape
    dimension = velocity_gradient_.shape[-1]
    if (
        molecular.shape != cell_shape
        or working.shape != cell_shape
        or distance.shape not in ((), cell_shape)
        or velocity_gradient_.shape != cell_shape + (dimension, dimension)
        or gradient.shape != cell_shape + (dimension,)
    ):
        raise ValueError("SA-neg inputs have incompatible cell shapes.")
    return (
        density_,
        molecular,
        working,
        velocity_gradient_,
        gradient,
        jnp.broadcast_to(distance, cell_shape),
    )


@final
class SpalartAllmarasArguments(StrictModule):
    """Runtime wall distance and base-transport arguments."""

    wall_distance: Array
    transport_args: Any

    def __init__(self, wall_distance: ArrayLike, transport_args: Any = None, /) -> None:
        self.wall_distance = jnp.asarray(wall_distance)
        self.transport_args = transport_args


@final
class SpalartAllmarasEvaluation(StrictModule):
    eddy_viscosity: Array
    modified_strain: Array
    production: Array
    destruction: Array
    cross_diffusion: Array
    source: Array
    diffusion_coefficient: Array
    working_variable_ratio: Array
    finite: Array
    successful: Array


@final
class SpalartAllmarasNegativePlan(StrictModule, NonTrainableState):
    """NASA-TMR SA-neg and SA-neg-noft2 closures with explicit model identity."""

    variant: SpalartAllmarasVariant = eqx.field(static=True)
    sigma: float = eqx.field(static=True)
    cb1: float = eqx.field(static=True)
    cb2: float = eqx.field(static=True)
    kappa: float = eqx.field(static=True)
    cw1: float = eqx.field(static=True)
    cw2: float = eqx.field(static=True)
    cw3: float = eqx.field(static=True)
    cv1: float = eqx.field(static=True)
    cv2: float = eqx.field(static=True)
    cv3: float = eqx.field(static=True)
    ct3: float = eqx.field(static=True)
    ct4: float = eqx.field(static=True)
    cn1: float = eqx.field(static=True)
    turbulent_prandtl: float = eqx.field(static=True)
    minimum_working_ratio: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        variant: SpalartAllmarasVariant = "sa-negative-noft2",
        *,
        sigma: float = 2.0 / 3.0,
        cb1: float = 0.1355,
        cb2: float = 0.622,
        kappa: float = 0.41,
        cw2: float = 0.3,
        cw3: float = 2.0,
        cv1: float = 7.1,
        cv2: float = 0.7,
        cv3: float = 0.9,
        ct3: float | None = None,
        ct4: float = 0.5,
        cn1: float = 16.0,
        turbulent_prandtl: float = 0.9,
        minimum_working_ratio: float = -10.0,
    ) -> None:
        variant_ = parse(variant, SpalartAllmarasVariant, "variant")
        match variant_:
            case "sa-negative-noft2":
                ct3_value = 0.0 if ct3 is None else _as_real_float(ct3, "ct3")
                ct3_valid = np.isfinite(ct3_value) and ct3_value == 0.0
            case "sa-negative":
                ct3_value = 1.2 if ct3 is None else _as_real_float(ct3, "ct3")
                ct3_valid = np.isfinite(ct3_value) and ct3_value > 0.0
            case _:
                assert_never(variant_)
        named_positive = (
            ("sigma", sigma),
            ("cb1", cb1),
            ("cb2", cb2),
            ("kappa", kappa),
            ("cw2", cw2),
            ("cw3", cw3),
            ("cv1", cv1),
            ("cv2", cv2),
            ("cv3", cv3),
            ("ct4", ct4),
            ("cn1", cn1),
            ("turbulent_prandtl", turbulent_prandtl),
        )
        positive_values = tuple(
            _as_real_float(value, name) for name, value in named_positive
        )
        minimum_ratio = _as_real_float(minimum_working_ratio, "minimum_working_ratio")
        cv2_value = positive_values[7]
        cv3_value = positive_values[8]
        if (
            any(not np.isfinite(value) or value <= 0.0 for value in positive_values)
            or not cv2_value < cv3_value < 1.0
            or not ct3_valid
            or not np.isfinite(minimum_ratio)
            or minimum_ratio >= 0.0
        ):
            raise ValueError("SA-neg constants or admissibility ratio are invalid.")
        self.variant = variant_
        self.sigma = positive_values[0]
        self.cb1 = positive_values[1]
        self.cb2 = positive_values[2]
        self.kappa = positive_values[3]
        self.cw2 = positive_values[4]
        self.cw3 = positive_values[5]
        self.cv1 = positive_values[6]
        self.cv2 = cv2_value
        self.cv3 = cv3_value
        self.ct3 = ct3_value
        self.ct4 = positive_values[9]
        self.cn1 = positive_values[10]
        self.turbulent_prandtl = positive_values[11]
        self.minimum_working_ratio = minimum_ratio
        self.cw1 = self.cb1 / self.kappa**2 + (1.0 + self.cb2) / self.sigma
        self.plan_id = canonical_fingerprint(
            {
                "kind": "spalart-allmaras-negative",
                "variant": self.variant,
                "sigma": self.sigma,
                "cb1": self.cb1,
                "cb2": self.cb2,
                "kappa": self.kappa,
                "cw1": self.cw1,
                "cw2": self.cw2,
                "cw3": self.cw3,
                "cv1": self.cv1,
                "cv2": self.cv2,
                "cv3": self.cv3,
                "ct3": self.ct3,
                "ct4": self.ct4,
                "cn1": self.cn1,
                "turbulent_prandtl": self.turbulent_prandtl,
                "minimum_working_ratio": self.minimum_working_ratio,
            }
        )

    def diffusion_coefficient(
        self,
        molecular_kinematic_viscosity: ArrayLike,
        working_variable: ArrayLike,
        /,
    ) -> Array:
        molecular = jnp.asarray(molecular_kinematic_viscosity)
        dtype = molecular.dtype
        working = jnp.asarray(working_variable, dtype=dtype)
        denom_floor = _denominator_floor(dtype)
        zero = jnp.zeros_like(working)
        one = jnp.ones_like(working)
        negative = working < 0.0
        positive_molecular = jnp.where(molecular > 0.0, molecular, zero)
        a = (self.cn1 ** (1.0 / 3.0)) * positive_molecular
        b = -jnp.where(negative, working, zero)
        peak = jnp.maximum(a, b)
        active = negative & (peak > denom_floor)
        scale = jax.lax.stop_gradient(jnp.where(active, peak, one))
        a_scaled = a / scale
        b_scaled = b / scale
        a_cubed = a_scaled**3
        b_cubed = b_scaled**3
        negative_factor = jnp.where(
            active,
            (a_cubed - b_cubed) / jnp.where(active, a_cubed + b_cubed, one),
            one,
        )
        return molecular + jnp.where(negative, negative_factor * working, working)

    def _modified_strain_and_fw(
        self,
        strain: Array,
        positive: Array,
        positive_working: Array,
        fv2: Array,
        distance: Array,
        denom_floor: Array,
        /,
    ) -> tuple[Array, Array]:
        dtype = strain.dtype
        epsilon = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
        zero = jnp.zeros_like(positive_working)
        one = jnp.ones_like(positive_working)
        kappa_d = self.kappa * distance
        kappa_d_sq = kappa_d * kappa_d
        s_bar_active = positive & (kappa_d_sq > denom_floor)
        s_bar = jnp.where(
            s_bar_active,
            positive_working * fv2 / jnp.where(s_bar_active, kappa_d_sq, one),
            zero,
        )
        ordinary = strain + s_bar
        use_corrected = s_bar < -self.cv2 * strain
        denominator = (self.cv3 - 2.0 * self.cv2) * strain - s_bar
        safe_denominator = jnp.where(
            use_corrected, _signed_floor(denominator, epsilon), one
        )
        corrected = (
            strain + strain * (self.cv2**2 * strain + self.cv3 * s_bar) / safe_denominator
        )
        modified_strain = jnp.maximum(jnp.where(use_corrected, corrected, ordinary), zero)
        r = _bounded_positive_ratio(
            positive_working,
            modified_strain * kappa_d_sq,
            jnp.full_like(positive_working, 10.0),
        )
        g = r + self.cw2 * (r**6 - r)
        cw3 = jnp.asarray(self.cw3, dtype=dtype)
        fw_scale = jax.lax.stop_gradient(jnp.maximum(g, cw3))
        g_scaled = g / fw_scale
        cw3_scaled = cw3 / fw_scale
        fw = g_scaled * ((1.0 + self.cw3**6) / (g_scaled**6 + cw3_scaled**6)) ** (
            1.0 / 6.0
        )
        return modified_strain, fw

    def evaluate(
        self,
        density: ArrayLike,
        molecular_kinematic_viscosity: ArrayLike,
        working_variable: ArrayLike,
        velocity_gradient: ArrayLike,
        working_variable_gradient: ArrayLike,
        wall_distance: ArrayLike,
        /,
    ) -> SpalartAllmarasEvaluation:
        density_, molecular, working, velocity_gradient_, gradient, distance = (
            _validate_sa_inputs(
                density,
                molecular_kinematic_viscosity,
                working_variable,
                velocity_gradient,
                working_variable_gradient,
                wall_distance,
            )
        )
        denom_floor = _denominator_floor(density_.dtype)
        zero = jnp.zeros_like(working)
        one = jnp.ones_like(working)
        positive = working >= 0.0
        positive_working = jnp.where(positive, working, zero)
        positive_molecular = jnp.where(molecular > 0.0, molecular, zero)
        molecular_active = molecular > denom_floor
        ratio = jnp.where(
            molecular_active,
            working / jnp.where(molecular_active, molecular, one),
            zero,
        )
        cv1_nu = self.cv1 * positive_molecular
        fv1_peak = jnp.maximum(positive_working, cv1_nu)
        fv1_active = (positive_working > 0.0) & (fv1_peak > denom_floor)
        fv1_scale = jax.lax.stop_gradient(jnp.where(fv1_active, fv1_peak, one))
        w_cubed = (positive_working / fv1_scale) ** 3
        nu_cubed = (cv1_nu / fv1_scale) ** 3
        fv1 = jnp.where(
            fv1_active,
            w_cubed / jnp.where(fv1_active, w_cubed + nu_cubed, one),
            zero,
        )
        eddy_viscosity = density_ * (positive_working * fv1)
        rotation = 0.5 * (velocity_gradient_ - jnp.swapaxes(velocity_gradient_, -1, -2))
        strain = _safe_sqrt(2.0 * jnp.sum(rotation * rotation, axis=(-2, -1)))
        fv2_denom = positive_molecular + positive_working * fv1
        fv2_active = fv2_denom > denom_floor
        fv2 = jnp.where(
            fv2_active,
            1.0 - positive_working / jnp.where(fv2_active, fv2_denom, one),
            one,
        )
        modified_strain, fw = self._modified_strain_and_fw(
            strain, positive, positive_working, fv2, distance, denom_floor
        )
        match self.variant:
            case "sa-negative-noft2":
                ft2 = zero
            case "sa-negative":
                ft2_ratio = _bounded_positive_ratio(
                    positive_working, positive_molecular, jnp.full_like(working, 40.0)
                )
                ft2 = self.ct3 * jnp.exp(-self.ct4 * ft2_ratio**2)
            case _:
                assert_never(self.variant)
        production = jnp.where(
            positive,
            self.cb1 * (1.0 - ft2) * modified_strain * positive_working,
            self.cb1 * (1.0 - self.ct3) * strain * working,
        )
        dist_active = distance > denom_floor
        scaled_working = jnp.where(
            dist_active,
            working / jnp.where(dist_active, distance, one),
            zero,
        )
        scaled_working_squared = scaled_working * scaled_working
        destruction = jnp.where(
            positive,
            (self.cw1 * fw - (self.cb1 / self.kappa**2) * ft2) * scaled_working_squared,
            -self.cw1 * scaled_working_squared,
        )
        cross_diffusion = self.cb2 / self.sigma * jnp.sum(gradient * gradient, axis=-1)
        source = production - destruction + cross_diffusion
        diffusion = self.diffusion_coefficient(molecular, working)
        finite = (
            jnp.isfinite(density_)
            & jnp.isfinite(molecular)
            & jnp.isfinite(working)
            & jnp.isfinite(distance)
            & jnp.isfinite(eddy_viscosity)
            & jnp.isfinite(modified_strain)
            & jnp.isfinite(source)
            & jnp.isfinite(diffusion)
            & jnp.all(jnp.isfinite(velocity_gradient_), axis=(-2, -1))
            & jnp.all(jnp.isfinite(gradient), axis=-1)
        )
        successful = (
            finite
            & (density_ > 0.0)
            & (molecular > 0.0)
            & (distance > 0.0)
            & (ratio >= self.minimum_working_ratio)
            & (diffusion > 0.0)
        )
        return SpalartAllmarasEvaluation(
            eddy_viscosity,
            modified_strain,
            production,
            destruction,
            cross_diffusion,
            source,
            diffusion,
            ratio,
            finite,
            successful,
        )


@final
class SpalartAllmarasCompressibleSystem(
    AbstractCharacteristicSystem,
    AbstractAdmissibleSystem,
    AbstractNormalReflectionSystem,
    AbstractNormalCharacteristicSystem,
    AbstractNormalFrameSystem,
    AbstractEntropyDiffusionSystem,
):
    """Canonical homogeneous-mixture Navier-Stokes plus one SA-neg density."""

    base: HomogeneousMixtureCompressibleNavierStokesSystem
    model: SpalartAllmarasNegativePlan

    @checked
    def __init__(
        self,
        base: HomogeneousMixtureCompressibleNavierStokesSystem,
        model: SpalartAllmarasNegativePlan | None = None,
        /,
    ) -> None:
        model_ = SpalartAllmarasNegativePlan() if model is None else model
        if base.favre_les is not None:
            raise ValueError("SA-neg and Favre LES cannot share one canonical state.")
        self.base = base
        self.model = model_
        self.dimension = base.dimension
        self.component_names = (*base.component_names, "spalart_allmaras_density")
        self.system_id = canonical_fingerprint(
            {
                "kind": "spalart-allmaras-compressible-system",
                "base": base.system_id,
                "model": model_.plan_id,
            }
        )

    @property
    def thermodynamics(self) -> HomogeneousHelmholtzPlan:
        return self.base.thermodynamics

    @property
    def species_count(self) -> int:
        return self.base.species_count

    @property
    def momentum_slice(self) -> slice:
        return self.base.momentum_slice

    @property
    def energy_index(self) -> int:
        return self.base.energy_index

    @property
    def turbulence_index(self) -> int:
        return self.base.component_count

    @property
    def density_floor(self) -> float:
        return self.base.density_floor

    @property
    def pressure_floor(self) -> float:
        return self.base.pressure_floor

    @property
    def maximum_thermal_iterations(self) -> int:
        return self.base.maximum_thermal_iterations

    @property
    def transports_sgs_kinetic_energy(self) -> bool:
        return False

    def _check_state(self, state: ArrayLike, name: str, /) -> Array:
        value = jnp.asarray(state)
        if value.ndim < 1 or value.shape[-1] != self.component_count:
            raise ValueError(f"{name} must end in {self.component_count} components.")
        return value

    def gas_state(self, state: ArrayLike, /) -> Array:
        return self._check_state(state, "SA-neg state")[..., : self.base.component_count]

    def density(self, state: ArrayLike, /) -> Array:
        return self.base.density(self.gas_state(state))

    def pressure(self, state: ArrayLike, /) -> Array:
        return self.base.pressure(self.gas_state(state))

    def temperature(self, state: ArrayLike, /) -> Array:
        return self.base.temperature(self.gas_state(state))

    def recover_thermodynamics(self, state: ArrayLike, /) -> DensityEnergyStateResult:
        return self.base.recover_thermodynamics(self.gas_state(state))

    def working_variable(self, state: ArrayLike, /) -> Array:
        value = self._check_state(state, "SA-neg state")
        return value[..., self.turbulence_index] / jnp.maximum(
            self.density(value), self.density_floor
        )

    def conserved_to_primitive(self, state: Array, /) -> Array:
        value = self._check_state(state, "SA-neg state")
        return jnp.concatenate(
            (
                self.base.conserved_to_primitive(self.gas_state(value)),
                self.working_variable(value)[..., None],
            ),
            axis=-1,
        )

    def primitive_to_conserved(self, primitive: Array, /) -> Array:
        value = self._check_state(primitive, "SA-neg primitive state")
        gas = self.base.primitive_to_conserved(value[..., : self.base.component_count])
        density = self.base.density(gas)
        turbulence = density * value[..., self.turbulence_index]
        return jnp.concatenate((gas, turbulence[..., None]), axis=-1)

    def primitive_velocity(self, primitive: Array, /) -> Array:
        value = self._check_state(primitive, "SA-neg primitive state")
        return self.base.primitive_velocity(value[..., : self.base.component_count])

    def with_primitive_velocity(self, primitive: Array, velocity: Array, /) -> Array:
        value = self._check_state(primitive, "SA-neg primitive state")
        gas = self.base.with_primitive_velocity(
            value[..., : self.base.component_count], velocity
        )
        return value.at[..., : self.base.component_count].set(gas)

    def with_primitive_temperature(
        self, primitive: Array, temperature: Array, /
    ) -> Array:
        value = self._check_state(primitive, "SA-neg primitive state")
        gas = self.base.with_primitive_temperature(
            value[..., : self.base.component_count], temperature
        )
        return value.at[..., : self.base.component_count].set(gas)

    def physical_flux(self, state: Array, axis: int, args: Any = None, /) -> Array:
        value = self._check_state(state, "SA-neg state")
        gas = self.gas_state(value)
        base_flux = self.base.physical_flux(gas, axis, args)
        velocity = gas[..., self.momentum_slice] / jnp.maximum(
            self.density(value)[..., None], self.density_floor
        )
        scalar_flux = value[..., self.turbulence_index] * velocity[..., int(axis)]
        return jnp.concatenate((base_flux, scalar_flux[..., None]), axis=-1)

    def max_wave_speed(
        self,
        left: Array,
        right: Array,
        axis: int,
        args: Any = None,
        /,
    ) -> Array:
        return self.base.max_wave_speed(
            self.gas_state(left), self.gas_state(right), axis, args
        )

    def signal_bounds(
        self,
        left: Array,
        right: Array,
        axis: int,
        args: Any = None,
        /,
    ) -> tuple[Array, Array]:
        return self.base.signal_bounds(
            self.gas_state(left), self.gas_state(right), axis, args
        )

    def normal_signal_bounds(
        self,
        left: Array,
        right: Array,
        normal: Array,
        args: Any = None,
        /,
    ) -> tuple[Array, Array]:
        return self.base.normal_signal_bounds(
            self.gas_state(left), self.gas_state(right), normal, args
        )

    def reflect_state(self, state: Array, axis: int, /) -> Array:
        value = self._check_state(state, "SA-neg state")
        gas = self.base.reflect_state(self.gas_state(value), axis)
        return value.at[..., : self.base.component_count].set(gas)

    def reflect_normal_state(self, state: Array, normal: Array, /) -> Array:
        value = self._check_state(state, "SA-neg state")
        gas = self.base.reflect_normal_state(self.gas_state(value), normal)
        return value.at[..., : self.base.component_count].set(gas)

    def rotate_state_to_normal_frame(self, state: Array, normal: Array, /) -> Array:
        value = self._check_state(state, "SA-neg state")
        gas = self.base.rotate_state_to_normal_frame(self.gas_state(value), normal)
        return value.at[..., : self.base.component_count].set(gas)

    def rotate_flux_to_normal_frame(self, flux: Array, normal: Array, /) -> Array:
        value = self._check_state(flux, "SA-neg normal flux")
        gas = self.base.rotate_flux_to_normal_frame(self.gas_state(value), normal)
        return value.at[..., : self.base.component_count].set(gas)

    def rotate_flux_from_normal_frame(self, flux: Array, normal: Array, /) -> Array:
        value = self._check_state(flux, "SA-neg normal flux")
        gas = self.base.rotate_flux_from_normal_frame(self.gas_state(value), normal)
        return value.at[..., : self.base.component_count].set(gas)

    def normal_eigensystem(
        self,
        left: Array,
        right: Array,
        normal: Array,
        args: Any = None,
        /,
    ) -> tuple[Array, Array, Array]:
        left_value = self._check_state(left, "Left state")
        right_value = self._check_state(right, "Right state")
        if left_value.shape != right_value.shape:
            raise ValueError("Characteristic states must have matching shapes.")
        left_gas_state = self.gas_state(left_value)
        right_gas_state = self.gas_state(right_value)
        left_gas, right_gas, speeds_gas = self.base.normal_eigensystem(
            left_gas_state, right_gas_state, normal, args
        )
        normal_value = jnp.asarray(normal, dtype=left_value.dtype)
        expected_normal_shape = left_value.shape[:-1] + (self.dimension,)
        if normal_value.shape != expected_normal_shape:
            normal_value = jnp.broadcast_to(normal_value, expected_normal_shape)
        left_velocity = left_gas_state[..., self.momentum_slice] / jnp.maximum(
            self.density(left_value)[..., None], self.density_floor
        )
        right_velocity = right_gas_state[..., self.momentum_slice] / jnp.maximum(
            self.density(right_value)[..., None], self.density_floor
        )
        average_velocity = 0.5 * (left_velocity + right_velocity)
        normal_velocity = contract(
            "...d,...d->...", average_velocity, normal_value, backend="jax"
        )
        nu_average = 0.5 * (
            self.working_variable(left_value) + self.working_variable(right_value)
        )
        batch_shape = left_value.shape[:-1]
        n_base = self.base.component_count
        n_full = self.component_count
        species_count = self.species_count
        right_full = jnp.zeros(batch_shape + (n_full, n_full), dtype=right_gas.dtype)
        right_full = right_full.at[..., :n_base, :n_base].set(right_gas)
        right_full = right_full.at[..., n_base, :n_base].set(
            nu_average[..., None] * jnp.sum(right_gas[..., :species_count, :], axis=-2)
        )
        right_full = right_full.at[..., n_base, n_base].set(1.0)
        left_full = jnp.zeros(batch_shape + (n_full, n_full), dtype=left_gas.dtype)
        left_full = left_full.at[..., :n_base, :n_base].set(left_gas)
        left_full = left_full.at[..., n_base, :species_count].set(-nu_average[..., None])
        left_full = left_full.at[..., n_base, n_base].set(1.0)
        speeds_full = jnp.concatenate((speeds_gas, normal_velocity[..., None]), axis=-1)
        return left_full, right_full, speeds_full

    def eigensystem(
        self,
        left: Array,
        right: Array,
        axis: int,
        args: Any = None,
        /,
    ) -> tuple[Array, Array, Array]:
        axis_value = int(axis)
        if axis_value < 0 or axis_value >= self.dimension:
            raise ValueError("axis is outside the physical dimension.")
        left_value = self._check_state(left, "Left state")
        normal = jax.nn.one_hot(axis_value, self.dimension, dtype=left_value.dtype)
        normal = jnp.broadcast_to(normal, left_value.shape[:-1] + (self.dimension,))
        return self.normal_eigensystem(left_value, right, normal, args)

    def admissible(self, state: Array, /) -> Array:
        value = self._check_state(state, "SA-neg state")
        gas = self.gas_state(value)
        density = self.density(value)
        properties = self.base.transport_properties(gas)
        molecular = properties.dynamic_viscosity / jnp.maximum(
            density, self.density_floor
        )
        ratio = self.working_variable(value) / jnp.maximum(
            molecular, jnp.finfo(value.dtype).tiny
        )
        return (
            self.base.admissible(gas)
            & jnp.isfinite(value[..., self.turbulence_index])
            & (ratio >= self.model.minimum_working_ratio)
            & (
                self.model.diffusion_coefficient(molecular, self.working_variable(value))
                > 0.0
            )
        )

    def diffusion_evaluation(
        self,
        state: Array,
        conserved_gradient: Array,
        args: Any = None,
        /,
    ) -> ConservationDiffusionEvaluation:
        if not isinstance(args, SpalartAllmarasArguments):
            raise TypeError("SA-neg diffusion requires SpalartAllmarasArguments.")
        value = self._check_state(state, "SA-neg state")
        gradient = jnp.asarray(conserved_gradient)
        if gradient.shape != value.shape + (self.dimension,):
            raise ValueError("SA-neg conserved gradients have the wrong shape.")
        gas = self.gas_state(value)
        gas_gradient = gradient[..., : self.base.component_count, :]
        base = self.base.diffusion_evaluation(gas, gas_gradient, args.transport_args)
        recovered = self.base.recover_thermodynamics(gas).state
        velocity_gradient, temperature_gradient, species_gradient = (
            self.base.primitive_gradients(gas, gas_gradient)
        )
        del species_gradient
        density = self.density(value)
        density_gradient = jnp.sum(gas_gradient[..., : self.species_count, :], axis=-2)
        working = self.working_variable(value)
        working_density_gradient = gradient[..., self.turbulence_index, :]
        working_gradient = (
            working_density_gradient - working[..., None] * density_gradient
        ) / jnp.maximum(density[..., None], self.density_floor)
        properties = self.base.transport_properties(gas, args.transport_args)
        molecular = properties.dynamic_viscosity / jnp.maximum(
            density, self.density_floor
        )
        closure = self.model.evaluate(
            density,
            molecular,
            working,
            velocity_gradient,
            working_gradient,
            args.wall_distance,
        )
        divergence = jnp.trace(velocity_gradient, axis1=-2, axis2=-1)
        identity = jnp.eye(self.dimension, dtype=value.dtype).reshape(
            (1,) * (value.ndim - 1) + (self.dimension, self.dimension)
        )
        deviatoric = (
            velocity_gradient
            + jnp.swapaxes(velocity_gradient, -1, -2)
            - (2.0 / 3.0) * divergence[..., None, None] * identity
        )
        turbulent_stress = closure.eddy_viscosity[..., None, None] * deviatoric
        velocity = gas[..., self.momentum_slice] / jnp.maximum(
            density[..., None], self.density_floor
        )
        specific_cp = (
            recovered.molar_density * recovered.molar_heat_capacity_pressure
        ) / jnp.maximum(density, self.density_floor)
        turbulent_conductivity = (
            closure.eddy_viscosity * specific_cp / self.model.turbulent_prandtl
        )
        gas_flux = base.flux.at[..., self.momentum_slice, :].add(turbulent_stress)
        turbulent_energy = (
            contract("...i,...ij->...j", velocity, turbulent_stress, backend="jax")
            + turbulent_conductivity[..., None] * temperature_gradient
        )
        gas_flux = gas_flux.at[..., self.energy_index, :].add(turbulent_energy)
        scalar_flux = (
            density[..., None]
            * closure.diffusion_coefficient[..., None]
            * working_gradient
            / self.model.sigma
        )
        flux = jnp.concatenate((gas_flux, scalar_flux[..., None, :]), axis=-2)
        scalar_source = density * closure.source
        source = jnp.concatenate((base.source, scalar_source[..., None]), axis=-1)
        scalar_density = value[..., self.turbulence_index]
        scalar_step = jnp.where(
            (scalar_source < 0.0) & (scalar_density > 0.0),
            0.5
            * scalar_density
            / jnp.maximum(-scalar_source, jnp.finfo(value.dtype).tiny),
            jnp.inf,
        )
        source_step = jnp.minimum(base.source_step, jnp.min(scalar_step))
        finite = (
            base.finite
            & jnp.all(closure.finite)
            & jnp.all(jnp.isfinite(flux))
            & jnp.all(jnp.isfinite(source))
        )
        successful = base.successful & jnp.all(closure.successful) & finite
        return ConservationDiffusionEvaluation(
            flux, source, source_step, finite, successful
        )

    def viscous_flux(
        self,
        state: Array,
        conserved_gradient: Array,
        args: Any = None,
        /,
    ) -> Array:
        return self.diffusion_evaluation(state, conserved_gradient, args).flux

    def maximum_diffusivity(self, state: Array, args: Any = None, /) -> Array:
        transport_args = (
            args.transport_args if isinstance(args, SpalartAllmarasArguments) else args
        )
        value = self._check_state(state, "SA-neg state")
        gas = self.gas_state(value)
        density = self.density(value)
        properties = self.base.transport_properties(gas, transport_args)
        molecular = properties.dynamic_viscosity / jnp.maximum(
            density, self.density_floor
        )
        working = self.working_variable(value)
        sa_diffusion = (
            self.model.diffusion_coefficient(molecular, working) / self.model.sigma
        )
        turbulent_heat = jnp.maximum(working, 0.0) / self.model.turbulent_prandtl
        return jnp.maximum(
            self.base.maximum_diffusivity(gas, transport_args),
            jnp.maximum(sa_diffusion, turbulent_heat),
        )

    def entropy_viscous_production(
        self,
        state: Array,
        conserved_gradient: Array,
        args: Any = None,
        /,
    ) -> Array:
        transport_args = (
            args.transport_args if isinstance(args, SpalartAllmarasArguments) else args
        )
        value = self._check_state(state, "SA-neg state")
        gradient = jnp.asarray(conserved_gradient)
        gas = self.gas_state(value)
        gas_gradient = gradient[..., : self.base.component_count, :]
        density = self.density(value)
        density_gradient = jnp.sum(gas_gradient[..., : self.species_count, :], axis=-2)
        working = self.working_variable(value)
        working_gradient = (
            gradient[..., self.turbulence_index, :]
            - working[..., None] * density_gradient
        ) / jnp.maximum(density[..., None], self.density_floor)
        properties = self.base.transport_properties(gas, transport_args)
        molecular = properties.dynamic_viscosity / jnp.maximum(
            density, self.density_floor
        )
        scalar_production = (
            density
            * self.model.diffusion_coefficient(molecular, working)
            * jnp.sum(working_gradient * working_gradient, axis=-1)
            / self.model.sigma
        )
        return (
            self.base.entropy_viscous_production(gas, gas_gradient, transport_args)
            + scalar_production
        )


__all__ = [
    "SpalartAllmarasArguments",
    "SpalartAllmarasCompressibleSystem",
    "SpalartAllmarasEvaluation",
    "SpalartAllmarasNegativePlan",
    "SpalartAllmarasVariant",
]
