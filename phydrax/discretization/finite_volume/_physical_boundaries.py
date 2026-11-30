#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from phydrax import ein

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._conservation_boundary import (
    _boundary_value,
    _static_ale_exterior_state,
    _validate_ale_boundary_context,
    AbstractConservationBoundary,
    ALEBoundaryContext,
)


PrimitiveBoundaryTarget = Callable[[Array, Array, Array, Array, Any], ArrayLike]
ScalarBoundaryTarget = Callable[[Array, Array, Array, Array, Any], ArrayLike]
WallVelocityProvider = Callable[[Array, Array, Array, Any], ArrayLike]


def _normal_velocity(velocity: Array, normal: Array, /) -> Array:
    return ein.contract("...i,...i->...", velocity, normal)


def _primitive_velocity(system: Any, primitive: Array, /) -> Array:
    from ...equations._hyperbolic_systems import PrimitiveVelocityCapability

    if not isinstance(system, PrimitiveVelocityCapability):
        raise TypeError("Boundary system does not expose primitive velocity.")
    return system.primitive_velocity(primitive)


def _with_primitive_velocity(system: Any, primitive: Array, velocity: Array, /) -> Array:
    from ...equations._hyperbolic_systems import PrimitiveVelocityCapability

    if not isinstance(system, PrimitiveVelocityCapability):
        raise TypeError("Boundary system does not expose primitive velocity replacement.")
    return system.with_primitive_velocity(primitive, velocity)


def _replace_normal_velocity(
    velocity: Array,
    normal: Array,
    value: Array,
    /,
) -> Array:
    current = _normal_velocity(velocity, normal)
    return velocity + (value - current)[..., None] * normal


def _wall_velocity_value(
    value: ArrayLike,
    shape: tuple[int, ...],
    /,
) -> Array:
    velocity = jnp.asarray(value)
    if velocity.shape == (shape[-1],):
        return jnp.broadcast_to(velocity, shape)
    if velocity.shape != shape:
        raise ValueError(
            "Wall velocity provider must return one vector or one vector per boundary quadrature point."
        )
    return velocity


def _reject_unsupported_ale_wall(
    system: Any,
    interior: Array,
    context: ALEBoundaryContext,
    axis: int,
    /,
) -> Array:
    _validate_ale_boundary_context(system, interior, context, axis)
    raise ValueError(
        "ALE no-slip and thermal wall combinations are unsupported; "
        "use MovingSlipWallBoundary with an Euler-compatible system."
    )


class SlipWallBoundary(AbstractConservationBoundary):
    """Impermeable inviscid wall for Cartesian or mapped normals."""

    def __init__(self) -> None:
        self.boundary_id = canonical_fingerprint({"kind": "fv-slip-wall"})

    def exterior_state(
        self,
        system: Any,
        time: Array,
        interior: Array,
        coordinates: Array,
        outward_normal: Array,
        axis: int,
        args: Any,
        /,
    ) -> Array:
        del time, coordinates, axis, args
        primitive = system.conserved_to_primitive(interior)
        velocity = _primitive_velocity(system, primitive)
        reflected = (
            velocity
            - 2.0 * _normal_velocity(velocity, outward_normal)[..., None] * outward_normal
        )
        return system.primitive_to_conserved(
            _with_primitive_velocity(system, primitive, reflected)
        )

    def ale_exterior_state(
        self,
        system: Any,
        interior: Array,
        context: ALEBoundaryContext,
        axis: int,
        /,
    ) -> Array:
        return _static_ale_exterior_state(self, system, interior, context, axis)


class MovingSlipWallBoundary(AbstractConservationBoundary):
    """Inviscid moving wall with explicit wall/grid kinematic certification."""

    wall_velocity_provider: WallVelocityProvider = eqx.field(static=True)
    wall_velocity_provider_id: str = eqx.field(static=True)
    absolute_tolerance: float = eqx.field(static=True)
    relative_tolerance: float = eqx.field(static=True)

    def __init__(
        self,
        wall_velocity_provider: WallVelocityProvider,
        /,
        *,
        wall_velocity_provider_id: str,
        absolute_tolerance: float = 1.0e-12,
        relative_tolerance: float = 1.0e-10,
    ) -> None:
        provider_id = str(wall_velocity_provider_id)
        absolute = float(absolute_tolerance)
        relative = float(relative_tolerance)
        if not callable(wall_velocity_provider):
            raise TypeError("wall_velocity_provider must be callable.")
        if not provider_id:
            raise ValueError("wall_velocity_provider_id must be non-empty.")
        if (
            not math.isfinite(absolute)
            or not math.isfinite(relative)
            or absolute < 0.0
            or relative < 0.0
        ):
            raise ValueError("Moving-wall tolerances must be finite and nonnegative.")
        self.wall_velocity_provider = wall_velocity_provider
        self.wall_velocity_provider_id = provider_id
        self.absolute_tolerance = absolute
        self.relative_tolerance = relative
        self.boundary_id = canonical_fingerprint(
            {
                "kind": "fv-moving-slip-wall",
                "wall_velocity_provider_id": provider_id,
                "absolute_tolerance": absolute,
                "relative_tolerance": relative,
            }
        )

    def make_context(
        self,
        time: ArrayLike,
        face_point: ArrayLike,
        outward_normal: ArrayLike,
        quadrature_grid_velocity: ArrayLike,
        args: Any,
        /,
        *,
        topology_epoch_id: str,
        geometry_layout_id: str,
        geometry_version: ArrayLike,
        face_block_id: str,
        motion_plan_id: str,
        flux_grid_normal_velocity: ArrayLike | None = None,
    ) -> ALEBoundaryContext:
        point = jnp.asarray(face_point)
        wall_velocity = _wall_velocity_value(
            self.wall_velocity_provider(
                jnp.asarray(time),
                point,
                jnp.asarray(outward_normal),
                args,
            ),
            point.shape,
        )
        return ALEBoundaryContext(
            face_point=point,
            outward_normal=outward_normal,
            quadrature_grid_velocity=quadrature_grid_velocity,
            wall_velocity=wall_velocity,
            time=time,
            args=args,
            topology_epoch_id=topology_epoch_id,
            geometry_layout_id=geometry_layout_id,
            geometry_version=geometry_version,
            face_block_id=face_block_id,
            motion_plan_id=motion_plan_id,
            absolute_tolerance=self.absolute_tolerance,
            relative_tolerance=self.relative_tolerance,
            flux_grid_normal_velocity=flux_grid_normal_velocity,
        )

    def exterior_state(
        self,
        system: Any,
        time: Array,
        interior: Array,
        coordinates: Array,
        outward_normal: Array,
        axis: int,
        args: Any,
        /,
    ) -> Array:
        del system, time, interior, coordinates, outward_normal, axis, args
        raise ValueError(
            "MovingSlipWallBoundary requires ale_exterior_state and explicit wall/grid kinematics."
        )

    def ale_exterior_state(
        self,
        system: Any,
        interior: Array,
        context: ALEBoundaryContext,
        axis: int,
        /,
    ) -> Array:
        _validate_ale_boundary_context(system, interior, context, axis)
        dimension = int(system.dimension)
        expected_components = (
            "density",
            *(f"momentum_{index}" for index in range(dimension)),
            "total_energy",
        )
        if (
            tuple(system.component_names) != expected_components
            or jnp.asarray(interior).shape[-1] != dimension + 2
        ):
            raise TypeError(
                "MovingSlipWallBoundary requires an Euler-compatible conservative system."
            )
        if (
            context.absolute_tolerance != self.absolute_tolerance
            or context.relative_tolerance != self.relative_tolerance
        ):
            raise ValueError(
                "ALE boundary context tolerances do not match the moving wall."
            )
        expected_wall_velocity = _wall_velocity_value(
            self.wall_velocity_provider(
                context.time,
                context.face_point,
                context.outward_normal,
                context.args,
            ),
            context.wall_velocity.shape,
        )
        flux_normal = eqx.error_if(
            context.flux_grid_normal_velocity,
            jnp.any(context.wall_velocity != expected_wall_velocity),
            "ALE boundary context wall velocity does not match its provider.",
        )
        flux_normal = eqx.error_if(
            flux_normal,
            jnp.any(context.kinematic_defect > context.kinematic_tolerance),
            "Moving wall normal velocity does not match grid normal velocity.",
        )
        primitive = system.conserved_to_primitive(interior)
        if primitive.shape != jnp.asarray(interior).shape:
            raise TypeError(
                "Euler-compatible primitive and conservative states must align."
            )
        velocity = _primitive_velocity(system, primitive)
        # The certified wall moves with the face's swept-volume velocity in the
        # discrete scheme: reflecting about it closes the wall to volume flux.
        relative_normal = _normal_velocity(velocity, context.outward_normal) - flux_normal
        reflected_velocity = (
            velocity - 2.0 * relative_normal[..., None] * context.outward_normal
        )
        exterior_primitive = _with_primitive_velocity(
            system, primitive, reflected_velocity
        )
        return system.primitive_to_conserved(exterior_primitive)


class NoSlipAdiabaticWallBoundary(AbstractConservationBoundary):
    """No-slip wall with zero normal temperature gradient."""

    wall_velocity: Array

    def __init__(self, wall_velocity: ArrayLike, /) -> None:
        velocity = jnp.asarray(wall_velocity)
        if velocity.ndim != 1 or velocity.size == 0:
            raise ValueError("wall_velocity must be a non-empty component vector.")
        self.wall_velocity = velocity
        self.boundary_id = canonical_fingerprint(
            {
                "kind": "fv-no-slip-adiabatic-wall",
                "wall_velocity": array_tree_fingerprint(velocity),
            }
        )

    def exterior_state(
        self,
        system: Any,
        time: Array,
        interior: Array,
        coordinates: Array,
        outward_normal: Array,
        axis: int,
        args: Any,
        /,
    ) -> Array:
        del time, coordinates, outward_normal, axis, args
        primitive = system.conserved_to_primitive(interior)
        if self.wall_velocity.shape != (system.dimension,):
            raise ValueError("Wall velocity must match the system dimension.")
        exterior_velocity = 2.0 * self.wall_velocity - _primitive_velocity(
            system, primitive
        )
        return system.primitive_to_conserved(
            _with_primitive_velocity(system, primitive, exterior_velocity)
        )

    def heat_flux(self, interior: Array, /) -> Array:
        return jnp.zeros(interior.shape[:-1], dtype=interior.dtype)

    def ale_exterior_state(
        self,
        system: Any,
        interior: Array,
        context: ALEBoundaryContext,
        axis: int,
        /,
    ) -> Array:
        return _reject_unsupported_ale_wall(system, interior, context, axis)


class NoSlipIsothermalWallBoundary(AbstractConservationBoundary):
    """No-slip wall with a prescribed face temperature."""

    wall_velocity: Array
    wall_temperature: Array

    def __init__(
        self,
        wall_velocity: ArrayLike,
        wall_temperature: ArrayLike,
        /,
    ) -> None:
        velocity = jnp.asarray(wall_velocity)
        temperature = jnp.asarray(wall_temperature).reshape(())
        if velocity.ndim != 1 or velocity.size == 0:
            raise ValueError("wall_velocity must be a non-empty component vector.")
        temperature = eqx.error_if(
            temperature,
            ~jnp.isfinite(temperature) | (temperature <= 0.0),
            "Wall temperature must be finite and positive.",
        )
        self.wall_velocity = velocity
        self.wall_temperature = temperature
        self.boundary_id = canonical_fingerprint(
            {
                "kind": "fv-no-slip-isothermal-wall",
                "wall_velocity": array_tree_fingerprint(velocity),
                "wall_temperature": array_tree_fingerprint(temperature),
            }
        )

    def exterior_state(
        self,
        system: Any,
        time: Array,
        interior: Array,
        coordinates: Array,
        outward_normal: Array,
        axis: int,
        args: Any,
        /,
    ) -> Array:
        del time, coordinates, outward_normal, axis, args
        primitive = system.conserved_to_primitive(interior)
        if self.wall_velocity.shape != (system.dimension,):
            raise ValueError("Wall velocity must match the system dimension.")
        interior_temperature = system.temperature(interior)
        exterior_temperature = 2.0 * self.wall_temperature - interior_temperature
        exterior_temperature = eqx.error_if(
            exterior_temperature,
            jnp.any(exterior_temperature <= 0.0),
            "Isothermal ghost temperature became non-positive.",
        )
        from ...equations._hyperbolic_systems import PrimitiveTemperatureCapability

        if not isinstance(system, PrimitiveTemperatureCapability):
            raise TypeError("Isothermal wall requires primitive temperature replacement.")
        exterior_velocity = 2.0 * self.wall_velocity - _primitive_velocity(
            system, primitive
        )
        exterior_primitive = _with_primitive_velocity(
            system, primitive, exterior_velocity
        )
        exterior_primitive = system.with_primitive_temperature(
            exterior_primitive, exterior_temperature
        )
        return system.primitive_to_conserved(exterior_primitive)

    def ale_exterior_state(
        self,
        system: Any,
        interior: Array,
        context: ALEBoundaryContext,
        axis: int,
        /,
    ) -> Array:
        return _reject_unsupported_ale_wall(system, interior, context, axis)


class PrescribedHeatFluxWallBoundary(AbstractConservationBoundary):
    """No-slip wall with prescribed outward thermal heat flux."""

    wall_velocity: Array
    heat_flux_target: ScalarBoundaryTarget = eqx.field(static=True)

    def __init__(
        self,
        wall_velocity: ArrayLike,
        heat_flux_target: ScalarBoundaryTarget,
        /,
        *,
        boundary_id: str,
    ) -> None:
        velocity = jnp.asarray(wall_velocity)
        if (
            velocity.ndim != 1
            or velocity.size == 0
            or not callable(heat_flux_target)
            or not str(boundary_id)
        ):
            raise ValueError("Heat-flux wall requires velocity, target, and boundary_id.")
        self.wall_velocity = velocity
        self.heat_flux_target = heat_flux_target
        self.boundary_id = str(boundary_id)

    def exterior_state(
        self,
        system: Any,
        time: Array,
        interior: Array,
        coordinates: Array,
        outward_normal: Array,
        axis: int,
        args: Any,
        /,
    ) -> Array:
        del time, coordinates, outward_normal, axis, args
        primitive = system.conserved_to_primitive(interior)
        if self.wall_velocity.shape != (system.dimension,):
            raise ValueError("Wall velocity must match the system dimension.")
        exterior_velocity = 2.0 * self.wall_velocity - _primitive_velocity(
            system, primitive
        )
        return system.primitive_to_conserved(
            _with_primitive_velocity(system, primitive, exterior_velocity)
        )

    def normal_heat_flux(
        self,
        time: Array,
        interior: Array,
        coordinates: Array,
        outward_normal: Array,
        args: Any,
        /,
    ) -> Array:
        value = self.heat_flux_target(
            time,
            interior,
            coordinates,
            outward_normal,
            args,
        )
        return jnp.broadcast_to(jnp.asarray(value), interior.shape[:-1])

    def ale_exterior_state(
        self,
        system: Any,
        interior: Array,
        context: ALEBoundaryContext,
        axis: int,
        /,
    ) -> Array:
        return _reject_unsupported_ale_wall(system, interior, context, axis)


class SupersonicInflowBoundary(AbstractConservationBoundary):
    """Prescribed full primitive inflow state."""

    target: PrimitiveBoundaryTarget = eqx.field(static=True)

    def __init__(self, target: PrimitiveBoundaryTarget, /, *, boundary_id: str) -> None:
        if not callable(target) or not str(boundary_id):
            raise ValueError("Supersonic inflow requires a target and boundary_id.")
        self.target = target
        self.boundary_id = str(boundary_id)

    def exterior_state(
        self,
        system: Any,
        time: Array,
        interior: Array,
        coordinates: Array,
        outward_normal: Array,
        axis: int,
        args: Any,
        /,
    ) -> Array:
        primitive = self.target(
            time,
            system.conserved_to_primitive(interior),
            coordinates,
            outward_normal,
            args,
        )
        del axis
        return system.primitive_to_conserved(_boundary_value(primitive, interior.shape))

    def ale_exterior_state(
        self,
        system: Any,
        interior: Array,
        context: ALEBoundaryContext,
        axis: int,
        /,
    ) -> Array:
        return _static_ale_exterior_state(self, system, interior, context, axis)


class SupersonicOutflowBoundary(AbstractConservationBoundary):
    """Pure extrapolation when every characteristic leaves the domain."""

    def __init__(self) -> None:
        self.boundary_id = canonical_fingerprint({"kind": "fv-supersonic-outflow"})

    def exterior_state(
        self,
        system: Any,
        time: Array,
        interior: Array,
        coordinates: Array,
        outward_normal: Array,
        axis: int,
        args: Any,
        /,
    ) -> Array:
        del system, time, coordinates, outward_normal, axis, args
        return jnp.asarray(interior)

    def ale_exterior_state(
        self,
        system: Any,
        interior: Array,
        context: ALEBoundaryContext,
        axis: int,
        /,
    ) -> Array:
        return _static_ale_exterior_state(self, system, interior, context, axis)


class CharacteristicInflowBoundary(AbstractConservationBoundary):
    """Linearized characteristic projection of a target primitive state."""

    target: PrimitiveBoundaryTarget = eqx.field(static=True)

    def __init__(self, target: PrimitiveBoundaryTarget, /, *, boundary_id: str) -> None:
        if not callable(target) or not str(boundary_id):
            raise ValueError("Characteristic inflow requires target and boundary_id.")
        self.target = target
        self.boundary_id = str(boundary_id)

    def exterior_state(
        self,
        system: Any,
        time: Array,
        interior: Array,
        coordinates: Array,
        outward_normal: Array,
        axis: int,
        args: Any,
        /,
    ) -> Array:
        del axis
        primitive = self.target(
            time,
            system.conserved_to_primitive(interior),
            coordinates,
            outward_normal,
            args,
        )
        target = system.primitive_to_conserved(_boundary_value(primitive, interior.shape))
        left_matrix, right_matrix, speeds = system.normal_eigensystem(
            interior, target, outward_normal, args
        )
        amplitudes = ein.contract("...ij,...j->...i", left_matrix, target - interior)
        incoming = speeds < 0.0
        correction = ein.contract(
            "...ij,...j->...i",
            right_matrix,
            jnp.where(incoming, amplitudes, 0.0),
        )
        return interior + correction

    def ale_exterior_state(
        self,
        system: Any,
        interior: Array,
        context: ALEBoundaryContext,
        axis: int,
        /,
    ) -> Array:
        return _static_ale_exterior_state(self, system, interior, context, axis)


def _refine_isentropic_helmholtz_target(
    thermo_plan: Any,
    initial_temperature: Array,
    initial_molar_density: Array,
    mole_fraction: Array,
    target_pressure: Array,
    target_entropy: Array,
    /,
) -> tuple[Array, Array]:
    dtype = initial_temperature.dtype
    finfo = jnp.finfo(dtype)
    margin = jnp.asarray(1.0 + 1e-9, dtype=dtype)
    upper_margin = jnp.asarray(1.0 - 1e-9, dtype=dtype)
    t_lo = (
        jnp.asarray(thermo_plan.thermodynamics.minimum_temperature, dtype=dtype) * margin
    )
    t_hi = (
        jnp.asarray(thermo_plan.thermodynamics.maximum_temperature, dtype=dtype)
        * upper_margin
    )
    c_lo = jnp.asarray(thermo_plan.minimum_molar_density, dtype=dtype) * margin
    c_hi = jnp.asarray(thermo_plan.maximum_molar_density, dtype=dtype) * upper_margin
    t_start = jnp.clip(initial_temperature, t_lo, t_hi)
    c_start = jnp.clip(initial_molar_density, c_lo, c_hi)
    det_eps = jnp.asarray(finfo.tiny, dtype=dtype) * jnp.asarray(1e6, dtype=dtype)
    tiny = jnp.asarray(finfo.tiny, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)

    def _step(_: Array, carry: tuple[Array, Array]) -> tuple[Array, Array]:
        temperature, molar_density = carry
        state = thermo_plan.evaluate(temperature, molar_density, mole_fraction)
        dp = state.pressure - target_pressure
        ds = state.molar_entropy - target_entropy
        p_t = state.pressure_temperature_derivative
        p_c = state.pressure_molar_density_derivative
        s_t = state.molar_heat_capacity_volume / temperature
        s_c = -p_t / (molar_density * molar_density)
        det = p_t * s_c - p_c * s_t
        valid = jnp.abs(det) > det_eps
        safe_det = jnp.where(valid, det, one)
        dt = jnp.where(valid, -(s_c * dp - p_c * ds) / safe_det, zero)
        dc = jnp.where(valid, -(-s_t * dp + p_t * ds) / safe_det, zero)
        step_t = half * temperature / jnp.maximum(jnp.abs(dt), tiny)
        step_c = half * molar_density / jnp.maximum(jnp.abs(dc), tiny)
        alpha = jnp.minimum(one, jnp.minimum(step_t, step_c))
        return (
            jnp.clip(temperature + alpha * dt, t_lo, t_hi),
            jnp.clip(molar_density + alpha * dc, c_lo, c_hi),
        )

    return jax.lax.fori_loop(0, 10, _step, (t_start, c_start))


def _outflow_pressure_target_state(
    system: Any,
    interior: Array,
    primitive: Array,
    pressure: ArrayLike,
    /,
) -> Array:
    from ...equations._chemical_thermodynamics import (
        PolynomialSpeciesThermodynamicsPlan,
    )
    from ...equations._gas_dynamics import (
        HomogeneousMixtureCompressibleNavierStokesSystem,
        HomogeneousMixtureEulerSystem,
    )
    from ...equations._homogeneous_thermodynamics import ZeroResidualHelmholtzTerm
    from ...equations._spalart_allmaras import SpalartAllmarasCompressibleSystem

    target_pressure = jnp.broadcast_to(
        jnp.asarray(pressure, dtype=primitive.dtype),
        primitive.shape[:-1],
    )
    if isinstance(
        system,
        (
            HomogeneousMixtureEulerSystem,
            HomogeneousMixtureCompressibleNavierStokesSystem,
            SpalartAllmarasCompressibleSystem,
        ),
    ):
        target_pressure = eqx.error_if(
            target_pressure,
            jnp.any(~jnp.isfinite(target_pressure) | (target_pressure <= 0.0)),
            "Characteristic outflow target pressure must be finite and positive.",
        )
        thermo = system.recover_thermodynamics(interior).state
        gamma = thermo.molar_heat_capacity_pressure / thermo.molar_heat_capacity_volume
        pressure_ratio = target_pressure / thermo.pressure
        density_scale = pressure_ratio ** (1.0 / gamma)
        target_temperature = thermo.temperature * pressure_ratio ** (
            (gamma - 1.0) / gamma
        )
        thermo_plan = system.thermodynamics
        is_constant_cv_ideal = (
            isinstance(thermo_plan.residual, ZeroResidualHelmholtzTerm)
            and isinstance(
                thermo_plan.ideal.thermodynamics,
                PolynomialSpeciesThermodynamicsPlan,
            )
            and thermo_plan.ideal.thermodynamics.heat_capacity_volume_coefficients.shape[
                1
            ]
            == 1
        )
        if not is_constant_cv_ideal:
            target_temperature, target_molar_density = (
                _refine_isentropic_helmholtz_target(
                    thermo_plan,
                    target_temperature,
                    thermo.molar_density * density_scale,
                    thermo.mole_fraction,
                    target_pressure,
                    thermo.molar_entropy,
                )
            )
            density_scale = target_molar_density / thermo.molar_density
        target_primitive = primitive.at[..., : system.species_count].set(
            primitive[..., : system.species_count] * density_scale[..., None]
        )
        target_primitive = target_primitive.at[..., system.energy_index].set(
            target_temperature
        )
        return system.primitive_to_conserved(target_primitive)
    target_primitive = primitive.at[..., -1].set(target_pressure)
    return system.primitive_to_conserved(target_primitive)


class CharacteristicOutflowBoundary(AbstractConservationBoundary):
    """Pressure-controlled linearized characteristic outflow."""

    pressure_target: ScalarBoundaryTarget = eqx.field(static=True)

    def __init__(
        self,
        pressure_target: ScalarBoundaryTarget,
        /,
        *,
        boundary_id: str,
    ) -> None:
        if not callable(pressure_target) or not str(boundary_id):
            raise ValueError("Characteristic outflow requires pressure and boundary_id.")
        self.pressure_target = pressure_target
        self.boundary_id = str(boundary_id)

    def exterior_state(
        self,
        system: Any,
        time: Array,
        interior: Array,
        coordinates: Array,
        outward_normal: Array,
        axis: int,
        args: Any,
        /,
    ) -> Array:
        del axis
        primitive = system.conserved_to_primitive(interior)
        pressure = self.pressure_target(
            time, primitive, coordinates, outward_normal, args
        )
        target = _outflow_pressure_target_state(system, interior, primitive, pressure)
        left_matrix, right_matrix, speeds = system.normal_eigensystem(
            interior, target, outward_normal, args
        )
        amplitudes = ein.contract("...ij,...j->...i", left_matrix, target - interior)
        incoming = speeds < 0.0
        correction = ein.contract(
            "...ij,...j->...i",
            right_matrix,
            jnp.where(incoming, amplitudes, 0.0),
        )
        return interior + correction

    def ale_exterior_state(
        self,
        system: Any,
        interior: Array,
        context: ALEBoundaryContext,
        axis: int,
        /,
    ) -> Array:
        return _static_ale_exterior_state(self, system, interior, context, axis)


class FarFieldBoundary(AbstractConservationBoundary):
    """Characteristic far-field state with incoming-wave replacement."""

    projector: CharacteristicInflowBoundary

    def __init__(self, target: PrimitiveBoundaryTarget, /, *, boundary_id: str) -> None:
        projector = CharacteristicInflowBoundary(target, boundary_id=boundary_id)
        self.projector = projector
        self.boundary_id = projector.boundary_id

    def exterior_state(
        self,
        system: Any,
        time: Array,
        interior: Array,
        coordinates: Array,
        outward_normal: Array,
        axis: int,
        args: Any,
        /,
    ) -> Array:
        return self.projector.exterior_state(
            system,
            time,
            interior,
            coordinates,
            outward_normal,
            axis,
            args,
        )

    def ale_exterior_state(
        self,
        system: Any,
        interior: Array,
        context: ALEBoundaryContext,
        axis: int,
        /,
    ) -> Array:
        return _static_ale_exterior_state(self, system, interior, context, axis)


__all__ = [
    "CharacteristicInflowBoundary",
    "CharacteristicOutflowBoundary",
    "FarFieldBoundary",
    "NoSlipAdiabaticWallBoundary",
    "MovingSlipWallBoundary",
    "NoSlipIsothermalWallBoundary",
    "PrescribedHeatFluxWallBoundary",
    "SlipWallBoundary",
    "SupersonicInflowBoundary",
    "SupersonicOutflowBoundary",
]
