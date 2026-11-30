#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import Any, assert_never, final, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._dtype_names import inexact_result_type
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import (
    canonical_identifier,
    finite_real_scalar,
    integer,
    optional_identifier,
)
from ...discretization.finite_volume._dynamics import (
    FiniteVolumeBoundaryTrace,
    PreparedFiniteVolumeDynamics,
)
from ...geometry.brep._nurbs_quadrature import NURBSQuadratureState
from ...geometry.design._schema import DesignState
from ...nn.operator.data import OperatorPrediction
from ...typing import checked, parse


type SurfaceNormalOrientation = Literal["body_outward", "fluid_outward"]


class CompressibleAerodynamicReference(StrictModule, NonTrainableState):
    """Dimensional reference state and aerodynamic force basis."""

    moment_origin: Array
    aerodynamic_basis: Array
    reference_pressure: float = eqx.field(static=True)
    reference_density: float = eqx.field(static=True)
    reference_velocity: float = eqx.field(static=True)
    reference_area: float = eqx.field(static=True)
    reference_length: float = eqx.field(static=True)
    reference_id: str = eqx.field(static=True)

    def __init__(
        self,
        reference_pressure: float,
        reference_density: float,
        reference_velocity: float,
        reference_area: float,
        reference_length: float,
        moment_origin: ArrayLike,
        aerodynamic_basis: ArrayLike,
        /,
    ) -> None:
        pressure = float(reference_pressure)
        density = float(reference_density)
        velocity = float(reference_velocity)
        area = float(reference_area)
        length = float(reference_length)
        origin = jnp.asarray(moment_origin)
        basis = jnp.asarray(aerodynamic_basis)
        dimension = origin.size
        if (
            not np.isfinite(pressure)
            or any(
                not np.isfinite(value) or value <= 0.0
                for value in (density, velocity, area, length)
            )
            or origin.ndim != 1
            or dimension not in (2, 3)
            or basis.shape != (dimension, dimension)
            or not np.all(np.isfinite(np.asarray(origin)))
            or not np.all(np.isfinite(np.asarray(basis)))
            or not np.allclose(
                np.asarray(basis) @ np.asarray(basis).T,
                np.eye(dimension),
                rtol=0.0,
                atol=1.0e-10,
            )
        ):
            raise ValueError("Aerodynamic reference values or basis are invalid.")
        self.reference_pressure = pressure
        self.reference_density = density
        self.reference_velocity = velocity
        self.reference_area = area
        self.reference_length = length
        self.moment_origin = origin
        self.aerodynamic_basis = basis
        self.reference_id = canonical_fingerprint(
            {
                "kind": "compressible-aerodynamic-reference",
                "pressure": pressure,
                "density": density,
                "velocity": velocity,
                "area": area,
                "length": length,
                "origin": array_tree_fingerprint(origin),
                "basis": array_tree_fingerprint(basis),
            }
        )

    @property
    def dynamic_pressure(self) -> float:
        return 0.5 * self.reference_density * self.reference_velocity**2


@final
class AerodynamicSurfaceLoads(StrictModule, NonTrainableState):
    """Integrated aerodynamic forces, moments, and coefficients on a surface."""

    pressure_force: Array
    viscous_force: Array
    total_force: Array
    moment: Array
    force_coefficients: Array
    moment_coefficients: Array
    surface_area: Array
    finite: Array


def _validate_surface_load_inputs(
    coordinates: Array,
    normals: Array,
    area_weights: Array,
    pressure: Array,
    viscous_traction: Array,
    dimension: int,
    /,
) -> tuple[Array, Array, Array, Array, Array, np.dtype]:
    if dimension not in (2, 3):
        raise ValueError(
            "Aerodynamic surface integration requires spatial dimension 2 or 3; "
            f"got {dimension}."
        )
    for name, array in (
        ("coordinates", coordinates),
        ("normals", normals),
        ("area_weights", area_weights),
        ("pressure", pressure),
        ("viscous_traction", viscous_traction),
    ):
        if jnp.issubdtype(array.dtype, jnp.complexfloating) or array.dtype == jnp.bool_:
            raise TypeError(
                f"{name} must be a real numeric array; got dtype {array.dtype}."
            )
    if coordinates.ndim < 1 or coordinates.shape[-1] != dimension:
        raise ValueError(
            f"coordinates must have shape (..., {dimension}); got {coordinates.shape}."
        )
    sample_shape = coordinates.shape[:-1]
    expected_vector_shape = (*sample_shape, dimension)
    if normals.shape != expected_vector_shape:
        raise ValueError(
            f"normals must have shape {expected_vector_shape}; got {normals.shape}."
        )
    if viscous_traction.shape != expected_vector_shape:
        raise ValueError(
            f"viscous_traction must have shape {expected_vector_shape}; "
            f"got {viscous_traction.shape}."
        )
    if area_weights.shape != sample_shape:
        raise ValueError(
            f"area_weights must have shape {sample_shape}; got {area_weights.shape}."
        )
    if pressure.shape != sample_shape:
        raise ValueError(
            f"pressure must have shape {sample_shape}; got {pressure.shape}."
        )
    dtype = inexact_result_type(
        coordinates, normals, area_weights, pressure, viscous_traction
    )
    return (
        coordinates.astype(dtype),
        normals.astype(dtype),
        area_weights.astype(dtype),
        pressure.astype(dtype),
        viscous_traction.astype(dtype),
        dtype,
    )


@checked
def integrate_aerodynamic_surface_loads(
    coordinates: ArrayLike,
    normals: ArrayLike,
    area_weights: ArrayLike,
    pressure: ArrayLike,
    viscous_traction: ArrayLike,
    reference: CompressibleAerodynamicReference,
    /,
    *,
    normal_orientation: SurfaceNormalOrientation = "body_outward",
    subtract_reference_pressure: bool = True,
    project_moment_to_aerodynamic_basis: bool = False,
) -> AerodynamicSurfaceLoads:
    """Integrate pressure and viscous aerodynamic loads on an arbitrary surface.

    Supports arbitrary leading sample axes in 2D or 3D and shares exact force
    and moment sign conventions with `CompressibleSurfaceObservationPlan`.
    """
    orientation = parse(
        normal_orientation, SurfaceNormalOrientation, "normal_orientation"
    )
    if not isinstance(subtract_reference_pressure, bool):
        raise TypeError("subtract_reference_pressure must be a bool.")
    if not isinstance(project_moment_to_aerodynamic_basis, bool):
        raise TypeError("project_moment_to_aerodynamic_basis must be a bool.")

    dimension = reference.aerodynamic_basis.shape[0]
    coords, normals_, weights, pressure_, traction, dtype = _validate_surface_load_inputs(
        jnp.asarray(coordinates),
        jnp.asarray(normals),
        jnp.asarray(area_weights),
        jnp.asarray(pressure),
        jnp.asarray(viscous_traction),
        dimension,
    )

    match orientation:
        case "body_outward":
            body_normal = normals_
        case "fluid_outward":
            body_normal = -normals_
        case _:
            assert_never(orientation)

    if subtract_reference_pressure:
        effective_pressure = pressure_ - jnp.asarray(
            reference.reference_pressure, dtype=dtype
        )
    else:
        effective_pressure = pressure_

    pressure_force_density = -effective_pressure[..., None] * body_normal
    viscous_force_density = traction
    total_force_density = pressure_force_density + viscous_force_density

    sample_ndim = weights.ndim
    sample_axes = tuple(range(sample_ndim))
    weight_column = weights[..., None]

    pressure_force = jnp.sum(pressure_force_density * weight_column, axis=sample_axes)
    viscous_force = jnp.sum(viscous_force_density * weight_column, axis=sample_axes)
    force_element = total_force_density * weight_column
    total_force = jnp.sum(force_element, axis=sample_axes)

    origin = jnp.reshape(
        reference.moment_origin.astype(dtype), (1,) * sample_ndim + (dimension,)
    )
    basis = reference.aerodynamic_basis.astype(dtype)
    arm = coords - origin
    if dimension == 2:
        moment_density = (
            arm[..., 0] * force_element[..., 1] - arm[..., 1] * force_element[..., 0]
        )
        moment = jnp.sum(moment_density, axis=sample_axes)
    else:
        moment = jnp.sum(jnp.cross(arm, force_element), axis=sample_axes)
        if project_moment_to_aerodynamic_basis:
            moment = basis @ moment

    denominator = reference.dynamic_pressure * reference.reference_area
    force_denominator = jnp.asarray(denominator, dtype=dtype)
    moment_denominator = jnp.asarray(
        denominator * reference.reference_length, dtype=dtype
    )
    force_coefficients = (basis @ total_force) / force_denominator
    moment_coefficients = moment / moment_denominator
    surface_area = jnp.sum(weights, axis=sample_axes)
    finite = jnp.all(
        jnp.stack(
            (
                jnp.all(jnp.isfinite(coords)),
                jnp.all(jnp.isfinite(normals_)),
                jnp.all(jnp.isfinite(weights)),
                jnp.all(jnp.isfinite(pressure_)),
                jnp.all(jnp.isfinite(traction)),
                jnp.all(jnp.isfinite(pressure_force)),
                jnp.all(jnp.isfinite(viscous_force)),
                jnp.all(jnp.isfinite(total_force)),
                jnp.all(jnp.isfinite(moment)),
                jnp.all(jnp.isfinite(force_coefficients)),
                jnp.all(jnp.isfinite(moment_coefficients)),
                jnp.isfinite(surface_area),
            )
        )
    )
    return AerodynamicSurfaceLoads(
        pressure_force,
        viscous_force,
        total_force,
        moment,
        force_coefficients,
        moment_coefficients,
        surface_area,
        finite,
    )


class CompressibleSurfacePatchPlan(StrictModule, NonTrainableState):
    """One axis-aligned structured or mapped boundary surface selection."""

    mask: Array | None
    axis: int = eqx.field(static=True)
    side: Literal["lower", "upper"] = eqx.field(static=True)
    name: str = eqx.field(static=True)
    patch_id: str = eqx.field(static=True)

    def __init__(
        self,
        axis: int,
        side: Literal["lower", "upper"],
        /,
        *,
        name: str,
        mask: ArrayLike | None = None,
    ) -> None:
        axis_ = int(axis)
        name_ = str(name)
        mask_ = None if mask is None else jnp.asarray(mask, dtype=jnp.bool_)
        if axis_ < 0 or side not in ("lower", "upper") or not name_:
            raise ValueError("Surface patch axis, side, and name are required.")
        if mask_ is not None and mask_.ndim == 0:
            raise ValueError("Surface patch mask must describe boundary faces.")
        self.axis = axis_
        self.side = side
        self.name = name_
        self.mask = mask_
        self.patch_id = canonical_fingerprint(
            {
                "kind": "compressible-surface-patch",
                "axis": axis_,
                "side": side,
                "name": name_,
                "mask": None
                if mask_ is None
                else array_tree_fingerprint(mask_.astype(jnp.int8)),
            }
        )


class CompressibleSurfacePatchObservation(StrictModule):
    trace: FiniteVolumeBoundaryTrace
    mask: Array
    pressure: Array
    temperature: Array
    pressure_coefficient: Array
    pressure_force_density: Array
    viscous_force_density: Array
    total_force_density: Array
    wall_heat_flux_to_body: Array
    integrated_pressure_force: Array
    integrated_viscous_force: Array
    integrated_total_force: Array
    integrated_moment: Array
    force_balance_defect: Array
    finite: Array
    successful: Array
    name: str = eqx.field(static=True)


class CompressibleSurfaceObservation(StrictModule):
    patches: tuple[CompressibleSurfacePatchObservation, ...]
    integrated_pressure_force: Array
    integrated_viscous_force: Array
    integrated_total_force: Array
    integrated_moment: Array
    force_coefficients: Array
    moment_coefficients: Array
    force_balance_defect: Array
    finite: Array
    successful: Array


class CompressibleSurfaceObservationPlan(StrictModule):
    """Discrete aerodynamic loads from the same face traces used by FV."""

    dynamics: PreparedFiniteVolumeDynamics
    patches: tuple[CompressibleSurfacePatchPlan, ...]
    reference: CompressibleAerodynamicReference
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        dynamics: PreparedFiniteVolumeDynamics,
        patches: tuple[CompressibleSurfacePatchPlan, ...],
        reference: CompressibleAerodynamicReference,
        /,
    ) -> None:
        if (
            not isinstance(dynamics, PreparedFiniteVolumeDynamics)
            or not patches
            or any(
                not isinstance(patch, CompressibleSurfacePatchPlan) for patch in patches
            )
            or len({patch.patch_id for patch in patches}) != len(patches)
            or not isinstance(reference, CompressibleAerodynamicReference)
            or reference.moment_origin.shape != (dynamics.system.dimension,)
        ):
            raise ValueError("Compressible surface observation inputs are invalid.")
        for patch in patches:
            if (
                patch.axis >= dynamics.system.dimension
                or dynamics.discretization.grid.structured_axes[patch.axis].periodic
            ):
                raise ValueError("Surface patches must identify nonperiodic boundaries.")
        self.dynamics = dynamics
        self.patches = tuple(patches)
        self.reference = reference
        self.plan_id = canonical_fingerprint(
            {
                "kind": "compressible-surface-observation",
                "dynamics": dynamics.dynamics_id,
                "patches": tuple(patch.patch_id for patch in patches),
                "reference": reference.reference_id,
            }
        )

    def _patch_observation(
        self,
        patch: CompressibleSurfacePatchPlan,
        time: Array,
        state: Array,
        args: Any,
        /,
    ) -> CompressibleSurfacePatchObservation:
        trace = self.dynamics.boundary_trace(time, state, patch.axis, patch.side, args)
        mask = (
            jnp.ones(trace.face_measure.shape, dtype=jnp.bool_)
            if patch.mask is None
            else jnp.broadcast_to(patch.mask, trace.face_measure.shape)
        )
        system = self.dynamics.system
        pressure = system.pressure(trace.interior_state)
        temperature = system.temperature(trace.interior_state)
        pressure_coefficient = (
            pressure - self.reference.reference_pressure
        ) / self.reference.dynamic_pressure
        outward_normal = jnp.broadcast_to(
            trace.outward_normal, trace.face_coordinates.shape
        )
        pressure_force_density = pressure[..., None] * outward_normal
        viscous_force_density = -trace.outward_diffusive_flux[..., system.momentum_slice]
        total_force_density = trace.outward_total_flux[..., system.momentum_slice]
        weight = jnp.where(mask, trace.face_measure, jnp.zeros_like(trace.face_measure))
        surface_loads = integrate_aerodynamic_surface_loads(
            trace.face_coordinates,
            outward_normal,
            weight,
            pressure,
            viscous_force_density,
            self.reference,
            normal_orientation="fluid_outward",
            subtract_reference_pressure=False,
            project_moment_to_aerodynamic_basis=False,
        )
        total_loads = integrate_aerodynamic_surface_loads(
            trace.face_coordinates,
            outward_normal,
            weight,
            jnp.zeros_like(pressure),
            total_force_density,
            self.reference,
            normal_orientation="fluid_outward",
            subtract_reference_pressure=False,
            project_moment_to_aerodynamic_basis=False,
        )
        pressure_force = surface_loads.pressure_force
        viscous_force = surface_loads.viscous_force
        total_force = total_loads.total_force
        moment = total_loads.moment
        wall_heat = -trace.outward_diffusive_flux[..., system.energy_index]
        defect = total_force - pressure_force - viscous_force
        finite = jnp.all(
            jnp.stack(
                (
                    jnp.all(jnp.isfinite(pressure)),
                    jnp.all(jnp.isfinite(temperature)),
                    surface_loads.finite,
                    total_loads.finite,
                )
            )
        )
        successful = finite & jnp.all(system.admissible(trace.interior_state))
        return CompressibleSurfacePatchObservation(
            trace,
            mask,
            pressure,
            temperature,
            pressure_coefficient,
            pressure_force_density,
            viscous_force_density,
            total_force_density,
            wall_heat,
            pressure_force,
            viscous_force,
            total_force,
            moment,
            defect,
            finite,
            successful,
            patch.name,
        )

    def evaluate(
        self,
        time: ArrayLike,
        state: ArrayLike,
        args: Any = None,
        /,
    ) -> CompressibleSurfaceObservation:
        time_ = jnp.asarray(time)
        value = jnp.asarray(state)
        observations = tuple(
            self._patch_observation(patch, time_, value, args) for patch in self.patches
        )
        dimension = self.dynamics.system.dimension
        coordinates = jnp.concatenate(
            tuple(
                item.trace.face_coordinates.reshape((-1, dimension))
                for item in observations
            ),
            axis=0,
        )
        normals = jnp.concatenate(
            tuple(
                jnp.broadcast_to(
                    item.trace.outward_normal, item.trace.face_coordinates.shape
                ).reshape((-1, dimension))
                for item in observations
            ),
            axis=0,
        )
        weights = jnp.concatenate(
            tuple(
                jnp.where(
                    item.mask,
                    item.trace.face_measure,
                    jnp.zeros_like(item.trace.face_measure),
                ).reshape((-1,))
                for item in observations
            ),
            axis=0,
        )
        pressure = jnp.concatenate(
            tuple(item.pressure.reshape((-1,)) for item in observations),
            axis=0,
        )
        viscous_traction = jnp.concatenate(
            tuple(
                item.viscous_force_density.reshape((-1, dimension))
                for item in observations
            ),
            axis=0,
        )
        total_traction = jnp.concatenate(
            tuple(
                item.total_force_density.reshape((-1, dimension)) for item in observations
            ),
            axis=0,
        )
        surface_loads = integrate_aerodynamic_surface_loads(
            coordinates,
            normals,
            weights,
            pressure,
            viscous_traction,
            self.reference,
            normal_orientation="fluid_outward",
            subtract_reference_pressure=False,
            project_moment_to_aerodynamic_basis=False,
        )
        total_loads = integrate_aerodynamic_surface_loads(
            coordinates,
            normals,
            weights,
            jnp.zeros_like(pressure),
            total_traction,
            self.reference,
            normal_orientation="fluid_outward",
            subtract_reference_pressure=False,
            project_moment_to_aerodynamic_basis=False,
        )
        pressure_force = surface_loads.pressure_force
        viscous_force = surface_loads.viscous_force
        total_force = total_loads.total_force
        moment = total_loads.moment
        force_coefficients = total_loads.force_coefficients
        moment_coefficients = total_loads.moment_coefficients
        defect = total_force - pressure_force - viscous_force
        finite = (
            jnp.all(jnp.stack(tuple(item.finite for item in observations)))
            & surface_loads.finite
            & total_loads.finite
        )
        successful = finite & jnp.all(
            jnp.stack(tuple(item.successful for item in observations))
        )
        return CompressibleSurfaceObservation(
            observations,
            pressure_force,
            viscous_force,
            total_force,
            moment,
            force_coefficients,
            moment_coefficients,
            defect,
            finite,
            successful,
        )


def _validate_aero_axis(axis: int, name: str, dimension: int, /) -> int:
    index = integer(axis, name)
    if index < 0 or index >= dimension:
        raise ValueError(f"{name} must lie in [0, {dimension}); got {index}.")
    return index


@final
class AerodynamicCADSurfaceFunctional(StrictModule, NonTrainableState):
    """Differentiable aerodynamic drag objective and optional lift constraint over CAD quadrature."""

    reference: CompressibleAerodynamicReference
    drag_axis: int = eqx.field(static=True)
    lift_axis: int = eqx.field(static=True)
    maximum_lift: float | None = eqx.field(static=True)
    pressure_field_name: str = eqx.field(static=True)
    viscous_field_name: str | None = eqx.field(static=True)
    normal_orientation: SurfaceNormalOrientation = eqx.field(static=True)
    subtract_reference_pressure: bool = eqx.field(static=True)

    @checked
    def __init__(
        self,
        reference: CompressibleAerodynamicReference,
        /,
        *,
        drag_axis: int = 0,
        lift_axis: int = 2,
        maximum_lift: float | None = None,
        pressure_field_name: str = "surface_pressure",
        viscous_field_name: str | None = "wall_shear",
        normal_orientation: SurfaceNormalOrientation = "body_outward",
        subtract_reference_pressure: bool = True,
    ) -> None:
        dimension = reference.aerodynamic_basis.shape[0]
        drag_ax = _validate_aero_axis(drag_axis, "drag_axis", dimension)
        lift_ax = _validate_aero_axis(lift_axis, "lift_axis", dimension)
        if drag_ax == lift_ax:
            raise ValueError("drag_axis and lift_axis must be distinct.")
        max_lift = (
            None
            if maximum_lift is None
            else finite_real_scalar(maximum_lift, "maximum_lift")
        )
        p_name = canonical_identifier(pressure_field_name, "pressure_field_name")
        v_name = optional_identifier(viscous_field_name, "viscous_field_name")
        orientation = parse(
            normal_orientation, SurfaceNormalOrientation, "normal_orientation"
        )
        if not isinstance(subtract_reference_pressure, bool):
            raise TypeError("subtract_reference_pressure must be a bool.")
        self.reference = reference
        self.drag_axis = drag_ax
        self.lift_axis = lift_ax
        self.maximum_lift = max_lift
        self.pressure_field_name = p_name
        self.viscous_field_name = v_name
        self.normal_orientation = orientation
        self.subtract_reference_pressure = subtract_reference_pressure

    def _extract_scalar_pressure(
        self,
        coordinates: Array,
        prediction: OperatorPrediction,
        /,
    ) -> Array:
        raw_p = prediction.field(self.pressure_field_name).values
        if raw_p.ndim == coordinates.ndim and raw_p.shape[-1] == 1:
            return raw_p[..., 0]
        if raw_p.ndim == coordinates.ndim - 1:
            return raw_p
        raise ValueError(
            f"Pressure field {self.pressure_field_name!r} must have shape "
            f"{coordinates.shape[:-1]} or {(*coordinates.shape[:-1], 1)}; got {raw_p.shape}."
        )

    def _extract_surface_tractions(
        self,
        coordinates: Array,
        prediction: OperatorPrediction,
        /,
    ) -> tuple[Array, Array]:
        dimension = self.reference.aerodynamic_basis.shape[0]
        if self.viscous_field_name is None:
            pressure = self._extract_scalar_pressure(coordinates, prediction)
            return pressure, jnp.zeros_like(coordinates, dtype=pressure.dtype)

        if self.viscous_field_name == self.pressure_field_name:
            packed = prediction.field(self.pressure_field_name).values
            if packed.ndim != coordinates.ndim or packed.shape[-1] != 1 + dimension:
                raise ValueError(
                    f"Packed surface field {self.pressure_field_name!r} must have "
                    f"{1 + dimension} channels (pressure + viscous traction); got {packed.shape}."
                )
            return packed[..., 0], packed[..., 1:]

        pressure = self._extract_scalar_pressure(coordinates, prediction)
        viscous = prediction.field(self.viscous_field_name).values
        return pressure, viscous

    @checked
    def loads(
        self,
        quadrature_state: NURBSQuadratureState,
        prediction: OperatorPrediction,
        /,
    ) -> AerodynamicSurfaceLoads:
        """Integrate predicted surface pressure and wall shear into aerodynamic loads."""
        pressure, viscous = self._extract_surface_tractions(
            quadrature_state.coordinates, prediction
        )
        return integrate_aerodynamic_surface_loads(
            quadrature_state.coordinates,
            quadrature_state.normals,
            quadrature_state.area_weights,
            pressure,
            viscous,
            self.reference,
            normal_orientation=self.normal_orientation,
            subtract_reference_pressure=self.subtract_reference_pressure,
        )

    @checked
    def __call__(
        self,
        quadrature_state: NURBSQuadratureState,
        prediction: OperatorPrediction,
        state: DesignState,
        /,
    ) -> tuple[Array, Array, Array]:
        """Return ``(C_D, empty_equalities, [C_L - maximum_lift])`` for surrogate design."""
        del state
        surface_loads = self.loads(quadrature_state, prediction)
        drag_coeff = surface_loads.force_coefficients[self.drag_axis]
        equalities = jnp.zeros((0,), dtype=drag_coeff.dtype)
        if self.maximum_lift is None:
            inequalities = jnp.zeros((0,), dtype=drag_coeff.dtype)
        else:
            lift_coeff = surface_loads.force_coefficients[self.lift_axis]
            inequalities = (
                lift_coeff - jnp.asarray(self.maximum_lift, dtype=drag_coeff.dtype)
            ).reshape((1,))
        return drag_coeff, equalities, inequalities


__all__ = [
    "AerodynamicCADSurfaceFunctional",
    "AerodynamicSurfaceLoads",
    "CompressibleAerodynamicReference",
    "CompressibleSurfaceObservation",
    "CompressibleSurfaceObservationPlan",
    "CompressibleSurfacePatchObservation",
    "CompressibleSurfacePatchPlan",
    "SurfaceNormalOrientation",
    "integrate_aerodynamic_surface_loads",
]
