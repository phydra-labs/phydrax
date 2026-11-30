#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import Any, assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.ein import contract

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..typing import parse


SSTVariant: TypeAlias = Literal["sst-1994-m", "sst-2003-m", "sst-2003-v"]


def _as_real_float(value: float, name: str, /) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real float, not {type(value).__name__}.")
    return float(value)


def _safe_sqrt(value: Array, /) -> Array:
    positive = value > 0.0
    return jnp.where(
        positive,
        jnp.sqrt(jnp.where(positive, value, jnp.ones_like(value))),
        jnp.zeros_like(value),
    )


def _denominator_floor(dtype: jnp.dtype[Any], /) -> Array:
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


def _strain_and_vorticity_magnitudes(gradient: Array, /) -> tuple[Array, Array]:
    strain = 0.5 * (gradient + jnp.swapaxes(gradient, -1, -2))
    vorticity = 0.5 * (gradient - jnp.swapaxes(gradient, -1, -2))
    return (
        _safe_sqrt(2.0 * jnp.sum(strain * strain, axis=(-2, -1))),
        _safe_sqrt(2.0 * jnp.sum(vorticity * vorticity, axis=(-2, -1))),
    )


def _sst_variant_parameters(
    variant: SSTVariant,
    strain_magnitude: Array,
    vorticity_magnitude: Array,
    /,
) -> tuple[Array, Array, float, float]:
    """Return (eddy_limiter_measure, production_measure, production_clip, cross_floor)."""
    match variant:
        case "sst-1994-m":
            return vorticity_magnitude, strain_magnitude, 20.0, 1.0e-20
        case "sst-2003-m":
            return strain_magnitude, strain_magnitude, 10.0, 1.0e-10
        case "sst-2003-v":
            return strain_magnitude, vorticity_magnitude, 10.0, 1.0e-10
        case _:
            assert_never(variant)


def _validate_sst_inputs(
    density: ArrayLike,
    molecular_viscosity: ArrayLike,
    turbulent_kinetic_energy: ArrayLike,
    specific_dissipation_rate: ArrayLike,
    velocity_gradient: ArrayLike,
    kinetic_energy_gradient: ArrayLike,
    dissipation_gradient: ArrayLike,
    wall_distance: ArrayLike,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    density_ = jnp.asarray(density)
    dtype = density_.dtype
    viscosity = jnp.asarray(molecular_viscosity, dtype=dtype)
    kinetic = jnp.asarray(turbulent_kinetic_energy, dtype=dtype)
    omega = jnp.asarray(specific_dissipation_rate, dtype=dtype)
    gradient = jnp.asarray(velocity_gradient, dtype=dtype)
    kinetic_gradient = jnp.asarray(kinetic_energy_gradient, dtype=dtype)
    omega_gradient = jnp.asarray(dissipation_gradient, dtype=dtype)
    distance = jnp.asarray(wall_distance, dtype=dtype)
    if gradient.ndim < 2:
        raise ValueError("SST velocity_gradient must have at least two axes.")
    dimension = gradient.shape[-1]
    shape = density_.shape
    if (
        viscosity.shape != shape
        or kinetic.shape != shape
        or omega.shape != shape
        or distance.shape not in ((), shape)
        or gradient.shape != shape + (dimension, dimension)
        or kinetic_gradient.shape != shape + (dimension,)
        or omega_gradient.shape != shape + (dimension,)
    ):
        raise ValueError("SST state, gradient, or wall-distance shapes are invalid.")
    return (
        density_,
        viscosity,
        kinetic,
        omega,
        gradient,
        kinetic_gradient,
        omega_gradient,
        jnp.broadcast_to(distance, shape),
    )


def _sst_blending_functions(
    density: Array,
    nu: Array,
    kinetic: Array,
    omega: Array,
    kinetic_gradient: Array,
    omega_gradient: Array,
    distance: Array,
    beta_star: float,
    cross_floor: float,
    denom_floor: Array,
    /,
) -> tuple[Array, Array, Array]:
    dtype = density.dtype
    zero = jnp.zeros_like(kinetic)
    one = jnp.ones_like(kinetic)
    omega_active = omega > denom_floor
    cross_raw = jnp.where(
        omega_active,
        2.0
        * density
        * 0.856
        / jnp.where(omega_active, omega, one)
        * contract("...i,...i->...", kinetic_gradient, omega_gradient, backend="jax"),
        zero,
    )
    cross_denominator = jnp.maximum(cross_raw, jnp.asarray(cross_floor, dtype=dtype))
    sqrt_kinetic = _safe_sqrt(kinetic)
    first_cap = jnp.full_like(kinetic, 10.0)
    second_cap = jnp.full_like(kinetic, 20.0)
    dist_sq = distance * distance
    beta_omega_d = beta_star * omega * distance
    viscous_num = 500.0 * nu
    first_argument = jnp.minimum(
        jnp.maximum(
            _bounded_positive_ratio(sqrt_kinetic, beta_omega_d, first_cap),
            _bounded_positive_ratio(viscous_num, dist_sq * omega, first_cap),
        ),
        _bounded_positive_ratio(
            4.0 * density * 0.856 * kinetic,
            cross_denominator * dist_sq,
            first_cap,
        ),
    )
    f1 = jnp.tanh(first_argument**4)
    second_argument = jnp.maximum(
        _bounded_positive_ratio(2.0 * sqrt_kinetic, beta_omega_d, second_cap),
        _bounded_positive_ratio(viscous_num, dist_sq * omega, second_cap),
    )
    f2 = jnp.tanh(second_argument**2)
    return f1, f2, cross_raw


@final
class SSTEvaluation(StrictModule):
    eddy_viscosity: Array
    blending_f1: Array
    blending_f2: Array
    turbulent_kinetic_energy_source: Array
    specific_dissipation_source: Array
    turbulent_kinetic_energy_diffusivity: Array
    specific_dissipation_diffusivity: Array
    production: Array
    cross_diffusion: Array
    finite: Array
    successful: Array
    plan_id: str = eqx.field(static=True)


@final
class SSTTurbulencePlan(StrictModule, NonTrainableState):
    """Named NASA-TMR SST-m/v variants with complete k-omega source closure."""

    variant: SSTVariant = eqx.field(static=True)
    beta_star: float = eqx.field(static=True)
    a1: float = eqx.field(static=True)
    turbulent_prandtl: float = eqx.field(static=True)
    turbulent_schmidt: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        variant: SSTVariant,
        /,
        *,
        turbulent_prandtl: float = 0.9,
        turbulent_schmidt: float = 0.9,
    ) -> None:
        variant_ = parse(variant, SSTVariant, "variant")
        prandtl = _as_real_float(turbulent_prandtl, "turbulent_prandtl")
        schmidt = _as_real_float(turbulent_schmidt, "turbulent_schmidt")
        if (
            not np.isfinite(prandtl)
            or prandtl <= 0.0
            or not np.isfinite(schmidt)
            or schmidt <= 0.0
        ):
            raise ValueError("SST turbulent transport numbers are invalid.")
        self.variant = variant_
        self.beta_star = 0.09
        self.a1 = 0.31
        self.turbulent_prandtl = prandtl
        self.turbulent_schmidt = schmidt
        self.plan_id = canonical_fingerprint(
            {
                "kind": "sst-turbulence",
                "variant": variant_,
                "beta_star": self.beta_star,
                "a1": self.a1,
                "turbulent_prandtl": prandtl,
                "turbulent_schmidt": schmidt,
            }
        )

    def evaluate(
        self,
        density: ArrayLike,
        molecular_viscosity: ArrayLike,
        turbulent_kinetic_energy: ArrayLike,
        specific_dissipation_rate: ArrayLike,
        velocity_gradient: ArrayLike,
        kinetic_energy_gradient: ArrayLike,
        dissipation_gradient: ArrayLike,
        wall_distance: ArrayLike,
        /,
    ) -> SSTEvaluation:
        (
            density_,
            viscosity,
            kinetic,
            omega,
            gradient,
            kinetic_gradient,
            omega_gradient,
            distance,
        ) = _validate_sst_inputs(
            density,
            molecular_viscosity,
            turbulent_kinetic_energy,
            specific_dissipation_rate,
            velocity_gradient,
            kinetic_energy_gradient,
            dissipation_gradient,
            wall_distance,
        )
        denom_floor = _denominator_floor(density_.dtype)
        zero = jnp.zeros_like(kinetic)
        one = jnp.ones_like(kinetic)
        density_active = density_ > denom_floor
        nu = jnp.where(
            density_active,
            viscosity / jnp.where(density_active, density_, one),
            zero,
        )
        strain_magnitude, vorticity_magnitude = _strain_and_vorticity_magnitudes(gradient)
        (
            eddy_limiter_measure,
            production_measure,
            production_limit_factor,
            cross_floor,
        ) = _sst_variant_parameters(self.variant, strain_magnitude, vorticity_magnitude)
        f1, f2, cross_raw = _sst_blending_functions(
            density_,
            nu,
            kinetic,
            omega,
            kinetic_gradient,
            omega_gradient,
            distance,
            self.beta_star,
            cross_floor,
            denom_floor,
        )
        eddy_denom = jnp.maximum(self.a1 * omega, eddy_limiter_measure * f2)
        eddy_active = eddy_denom > denom_floor
        eddy = jnp.where(
            eddy_active,
            density_ * self.a1 * kinetic / jnp.where(eddy_active, eddy_denom, one),
            zero,
        )
        production_rate_sq = production_measure * production_measure
        production = jnp.minimum(
            eddy * production_rate_sq,
            production_limit_factor * self.beta_star * density_ * kinetic * omega,
        )
        beta = f1 * 0.075 + (1.0 - f1) * 0.0828
        gamma = f1 * (5.0 / 9.0) + (1.0 - f1) * 0.44
        sigma_k = f1 * 0.85 + (1.0 - f1) * 1.0
        sigma_w = f1 * 0.5 + (1.0 - f1) * 0.856
        cross_diffusion = (1.0 - f1) * cross_raw
        kinetic_source = production - self.beta_star * density_ * kinetic * omega
        omega_source = (
            gamma * density_ * production_rate_sq
            - beta * density_ * omega**2
            + cross_diffusion
        )
        kinetic_diffusivity = viscosity + sigma_k * eddy
        omega_diffusivity = viscosity + sigma_w * eddy
        finite = (
            jnp.isfinite(eddy)
            & jnp.isfinite(kinetic_source)
            & jnp.isfinite(omega_source)
            & jnp.isfinite(kinetic_diffusivity)
            & jnp.isfinite(omega_diffusivity)
        )
        successful = (
            finite
            & (density_ > 0.0)
            & (viscosity > 0.0)
            & (kinetic >= 0.0)
            & (omega > 0.0)
            & (distance > 0.0)
            & (eddy >= 0.0)
            & (kinetic_diffusivity > 0.0)
            & (omega_diffusivity > 0.0)
        )
        return SSTEvaluation(
            eddy,
            f1,
            f2,
            kinetic_source,
            omega_source,
            kinetic_diffusivity,
            omega_diffusivity,
            production,
            cross_diffusion,
            finite,
            successful,
            self.plan_id,
        )


__all__ = ["SSTEvaluation", "SSTTurbulencePlan", "SSTVariant"]
