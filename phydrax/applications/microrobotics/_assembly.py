#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Microrobot body and fluid-environment assembly specifications."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import final, Literal

import equinox as eqx
import jax.core as jax_core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import canonical_identifier, positive_finite_float
from ...discretization.particle._core import ParticleSetPlan
from ...discretization.particle._rigid_body import (
    PreparedRigidBodySet,
    RigidBodySetPlan,
)
from ...electromagnetics._magnetostatics_response import (
    PermanentMagnetResponsePlan,
    SuperparamagneticResponsePlan,
)
from ...equations._lattice_boltzmann_profiles import (
    WomersleyVelocityParameters,
    WomersleyVelocityProfilePlan,
)
from ...geometry._capabilities import GeometryCapability
from ...geometry._contracts import CompiledGeometry
from ...geometry.analytic._microrobot_shapes import _VesselLumenKernel
from ...materials._record import MaterialRecord
from ...typing import checked, ConvertibleToArray, Float64, Identifier, Scalar
from ...units import (
    convert_value,
    KELVIN,
    KILOGRAM_PER_CUBIC_METER,
    PASCAL,
    PASCAL_SECOND,
    UnitDefinition,
)


type MagneticResponsePlan = PermanentMagnetResponsePlan | SuperparamagneticResponsePlan
type BackgroundVelocityFn = Callable[[Array, Array], Array]


def _as_real_float64(value: ConvertibleToArray, name: str, /) -> Array:
    arr = jnp.asarray(value)
    if (
        arr.dtype == jnp.bool_
        or jnp.issubdtype(arr.dtype, jnp.complexfloating)
        or not jnp.issubdtype(arr.dtype, jnp.number)
    ):
        raise TypeError(f"{name} must be real-valued, got dtype {arr.dtype}.")
    return arr.astype(jnp.float64)


def _positive_scalar_float64(value: ConvertibleToArray, name: str, /) -> Array:
    arr = _as_real_float64(value, name)
    if arr.shape != ():
        raise ValueError(f"{name} must be a scalar, got shape {arr.shape}.")
    if not isinstance(arr, jax_core.Tracer):
        scalar = float(np.asarray(arr, dtype=np.float64))
        if not math.isfinite(scalar) or scalar <= 0.0:
            raise ValueError(f"{name} must be finite and strictly positive.")
    return arr


def _finite_vec3_float64(value: ConvertibleToArray, name: str, /) -> Array:
    arr = _as_real_float64(value, name)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {arr.shape}.")
    if not isinstance(arr, jax_core.Tracer):
        host = np.asarray(arr, dtype=np.float64)
        if not bool(np.all(np.isfinite(host))):
            raise ValueError(f"{name} must be finite.")
    return arr


def _derive_reference_length(
    geometry: CompiledGeometry,
    reference_length_m: float | None,
    /,
) -> float:
    if reference_length_m is not None:
        return positive_finite_float(reference_length_m, "reference_length_m")
    bounds = geometry.bounds
    if isinstance(bounds, jax_core.Tracer):
        raise TypeError(
            "reference_length_m must be provided explicitly when geometry is traced."
        )
    bounds_host = np.asarray(bounds, dtype=np.float64)
    if bounds_host.shape != (2, 3) or not bool(np.all(np.isfinite(bounds_host))):
        raise ValueError(
            "Geometry bounds must be finite with shape (2, 3) to derive "
            "reference_length_m."
        )
    extent = float(np.max(bounds_host[1] - bounds_host[0]))
    if not math.isfinite(extent) or extent <= 0.0:
        raise ValueError("Derived geometry reference length must be finite and positive.")
    return extent


def _build_single_rigid_body(
    mass_kg: Array,
    inertia_com_kg_m2: Array,
    material_id: str,
    /,
) -> PreparedRigidBodySet:
    if isinstance(mass_kg, jax_core.Tracer) or isinstance(
        inertia_com_kg_m2, jax_core.Tracer
    ):
        raise TypeError(
            "Automatic PreparedRigidBodySet derivation requires concrete geometry and "
            "material density; pass bodies explicitly when tracing."
        )
    mass_f = float(np.asarray(mass_kg, dtype=np.float64))
    inertia_np = np.asarray(inertia_com_kg_m2, dtype=np.float64)
    inertia_sym = 0.5 * (inertia_np + inertia_np.T)
    particles = ParticleSetPlan(
        np.asarray([0], dtype=np.int64),
        np.asarray([mass_f], dtype=np.float64),
        ambient_dimension=3,
        name=f"microrobot-{material_id}-particles",
        coordinate_dtype="float64",
    ).prepare()
    body_plan = RigidBodySetPlan(
        np.asarray([0], dtype=np.int32),
        inertia_sym[None, :, :],
        name=f"microrobot-{material_id}-body",
    )
    return body_plan.prepare(particles)


def _check_material_validity(
    medium: MaterialRecord,
    temperature_k: Array,
    pressure_pa: Array,
    /,
) -> None:
    validity = medium.validity
    if validity is None or validity.exceedance != "refuse":
        return
    if isinstance(temperature_k, jax_core.Tracer) or isinstance(
        pressure_pa, jax_core.Tracer
    ):
        return
    known: dict[str, tuple[float, UnitDefinition]] = {
        "temperature": (float(np.asarray(temperature_k, dtype=np.float64)), KELVIN),
        "pressure": (float(np.asarray(pressure_pa, dtype=np.float64)), PASCAL),
    }
    if not all(name in known for name in validity.variables):
        return
    query: dict[str, Array] = {}
    for var_name, unit in zip(validity.variables, validity.units, strict=True):
        val, expected_unit = known[var_name]
        converted = convert_value(
            jnp.asarray(val, dtype=jnp.float64),
            source=expected_unit,
            target=unit,
        )
        query[var_name] = converted.astype(jnp.float64)
    if not bool(np.asarray(validity.contains(**query))):
        t_val = known["temperature"][0]
        p_val = known["pressure"][0]
        raise ValueError(
            f"Operating state (T={t_val} K, p={p_val} Pa) "
            f"lies outside declared validity range of medium {medium.material_id!r}."
        )


def _extract_medium_viscosity(
    medium: MaterialRecord,
    temperature_k: Array,
    /,
) -> Array:
    prop_names = {name for name, _ in medium.properties}
    if "dynamic_viscosity" in prop_names:
        prop_name = "dynamic_viscosity"
    elif "viscosity" in prop_names:
        prop_name = "viscosity"
    else:
        raise KeyError(
            f"Medium MaterialRecord {medium.material_id!r} must declare "
            "'dynamic_viscosity' or 'viscosity'."
        )
    raw = medium.get_property(
        prop_name,
        target_unit=PASCAL_SECOND,
        argument=temperature_k,
    )
    return _positive_scalar_float64(raw, f"{medium.material_id}.{prop_name}")


@final
class MicrorobotBodySpec(StrictModule, NonTrainableState):
    """Physical, geometric, inertial, and magnetic specification of one microrobot."""

    __strict_contract__ = True

    geometry: CompiledGeometry
    material: MaterialRecord
    magnetic_response: MagneticResponsePlan
    bodies: PreparedRigidBodySet
    body_density_kg_m3: Float64[Scalar]
    body_volume_m3: Float64[Scalar]
    body_mass_kg: Float64[Scalar]
    reference_length_m: float = eqx.field(static=True)
    spec_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        geometry: CompiledGeometry,
        material: MaterialRecord,
        magnetic_response: MagneticResponsePlan,
        *,
        bodies: PreparedRigidBodySet | None = None,
        reference_length_m: float | None = None,
        temperature_k: ArrayLike | None = None,
        spec_id: str | None = None,
    ) -> None:
        if geometry.ambient_dimension != 3:
            raise ValueError("MicrorobotBodySpec requires a 3-D CompiledGeometry.")
        geometry.require(GeometryCapability.MASS_PROPERTIES)

        density = _positive_scalar_float64(
            material.get_property(
                "density",
                target_unit=KILOGRAM_PER_CUBIC_METER,
                argument=temperature_k,
            ),
            f"{material.material_id}.density",
        )
        mass_props = geometry.mass_properties()
        volume = _positive_scalar_float64(mass_props.volume, "geometry.volume")
        mass = density * volume
        inertia_com = density * mass_props.inertia_unit_density.astype(jnp.float64)

        if bodies is None:
            resolved_bodies = _build_single_rigid_body(
                mass, inertia_com, material.material_id
            )
        else:
            if bodies.ambient_dimension != 3 or bodies.capacity != 1:
                raise ValueError(
                    "MicrorobotBodySpec requires a single-body 3-D PreparedRigidBodySet."
                )
            resolved_bodies = bodies

        ref_length = _derive_reference_length(geometry, reference_length_m)
        generated_id = canonical_fingerprint(
            {
                "kind": "microrobot-body-spec",
                "geometry_schema": geometry.schema.schema_id,
                "material": material.record_id,
                "magnetic_response": magnetic_response.plan_id,
                "bodies": resolved_bodies.prepared_id,
                "reference_length_m": ref_length,
            }
        )
        self.geometry = geometry
        self.material = material
        self.magnetic_response = magnetic_response
        self.bodies = resolved_bodies
        self.body_density_kg_m3 = density
        self.body_volume_m3 = volume
        self.body_mass_kg = mass
        self.reference_length_m = ref_length
        self.spec_id = (
            generated_id if spec_id is None else canonical_identifier(spec_id, "spec_id")
        )


@final
class MicrorobotEnvironmentSpec(StrictModule, NonTrainableState):
    """Fluid medium, optional confining vessel lumen, background flow, and gravity."""

    __strict_contract__ = True

    medium: MaterialRecord
    vessel: CompiledGeometry | None
    background_velocity_fn: BackgroundVelocityFn | None
    gravity: Float64[Literal[3]]
    fluid_density_kg_m3: Float64[Scalar]
    viscosity_pa_s: Float64[Scalar]
    temperature_k: Float64[Scalar]
    pressure_pa: Float64[Scalar]
    spec_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        medium: MaterialRecord,
        *,
        vessel: CompiledGeometry | None = None,
        background_velocity_fn: BackgroundVelocityFn | None = None,
        gravity: ConvertibleToArray = (0.0, 0.0, 0.0),
        temperature_k: ConvertibleToArray = 310.15,
        pressure_pa: ConvertibleToArray = 101325.0,
        spec_id: str | None = None,
    ) -> None:
        if vessel is not None:
            if not isinstance(vessel.kernel, _VesselLumenKernel):
                raise TypeError(
                    "MicrorobotEnvironmentSpec.vessel must be a compiled VesselLumen."
                )
            if vessel.ambient_dimension != 3:
                raise ValueError("MicrorobotEnvironmentSpec.vessel must be 3-D.")

        temp = _positive_scalar_float64(temperature_k, "temperature_k")
        press = _positive_scalar_float64(pressure_pa, "pressure_pa")
        _check_material_validity(medium, temp, press)

        fluid_density = _positive_scalar_float64(
            medium.get_property(
                "density",
                target_unit=KILOGRAM_PER_CUBIC_METER,
                argument=temp,
            ),
            f"{medium.material_id}.density",
        )
        viscosity = _extract_medium_viscosity(medium, temp)
        grav = _finite_vec3_float64(gravity, "gravity")

        gravity_fp: object = (
            array_tree_fingerprint(np.asarray(grav, dtype=np.float64))
            if not isinstance(grav, jax_core.Tracer)
            else "traced"
        )
        temp_fp: object = (
            float(np.asarray(temp, dtype=np.float64))
            if not isinstance(temp, jax_core.Tracer)
            else "traced"
        )
        press_fp: object = (
            float(np.asarray(press, dtype=np.float64))
            if not isinstance(press, jax_core.Tracer)
            else "traced"
        )
        bg_fp = (
            None
            if background_velocity_fn is None
            else (
                background_velocity_fn.velocity_id
                if isinstance(background_velocity_fn, WomersleyBackgroundVelocity)
                else f"{type(background_velocity_fn).__module__}."
                f"{type(background_velocity_fn).__qualname__}"
            )
        )
        generated_id = canonical_fingerprint(
            {
                "kind": "microrobot-environment-spec",
                "medium": medium.record_id,
                "vessel_schema": None if vessel is None else vessel.schema.schema_id,
                "background_velocity": bg_fp,
                "gravity": gravity_fp,
                "temperature_k": temp_fp,
                "pressure_pa": press_fp,
            }
        )
        self.medium = medium
        self.vessel = vessel
        self.background_velocity_fn = background_velocity_fn
        self.gravity = grav
        self.fluid_density_kg_m3 = fluid_density
        self.viscosity_pa_s = viscosity
        self.temperature_k = temp
        self.pressure_pa = press
        self.spec_id = (
            generated_id if spec_id is None else canonical_identifier(spec_id, "spec_id")
        )


@final
class WomersleyBackgroundVelocity(StrictModule, NonTrainableState):
    """Pure-JAX callable binding ``WomersleyVelocityProfilePlan`` and parameters."""

    __strict_contract__ = True

    profile_plan: WomersleyVelocityProfilePlan
    parameters: WomersleyVelocityParameters
    velocity_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        profile_plan: WomersleyVelocityProfilePlan,
        parameters: WomersleyVelocityParameters,
    ) -> None:
        if profile_plan.dimension != 3:
            raise ValueError("WomersleyBackgroundVelocity requires a 3-D profile plan.")
        if parameters.center.shape != (3,):
            raise ValueError(
                "WomersleyVelocityParameters.center must have shape (3,) for 3-D flow."
            )
        self.profile_plan = profile_plan
        self.parameters = parameters
        self.velocity_id = canonical_fingerprint(
            {
                "kind": "womersley-background-velocity",
                "profile_id": profile_plan.profile_id,
                "center_dtype": str(parameters.center.dtype),
            }
        )

    def __call__(self, time: Array, position: Array) -> Array:
        """Evaluate pulsatile 3-D Womersley velocity ``u(time, position)``."""
        dtype = jnp.result_type(self.parameters.center.dtype, position.dtype)
        pos = jnp.asarray(position, dtype=dtype)
        t_val = jnp.asarray(time, dtype=dtype)
        return self.profile_plan(t_val, pos, self.parameters)


@checked
def make_womersley_background_velocity(
    profile_plan: WomersleyVelocityProfilePlan,
    parameters: WomersleyVelocityParameters,
    /,
) -> WomersleyBackgroundVelocity:
    """Build a pure-JAX ``(time, position) -> velocity`` Womersley flow callable."""
    return WomersleyBackgroundVelocity(profile_plan, parameters)


__all__ = [
    "BackgroundVelocityFn",
    "MagneticResponsePlan",
    "MicrorobotBodySpec",
    "MicrorobotEnvironmentSpec",
    "WomersleyBackgroundVelocity",
    "make_womersley_background_velocity",
]
