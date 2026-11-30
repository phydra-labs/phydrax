#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from math import isfinite
from typing import assert_never, final, Literal, NamedTuple, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._admissibility import AdmissibilityHeader
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import positive_finite_float
from ...electromagnetics._magnetostatics_core import (
    AbstractMagneticFieldProvider,
    MagneticActuationState,
    MagneticFieldSample,
)
from ...electromagnetics._magnetostatics_emns import EMNSFieldProvider
from ...electromagnetics._magnetostatics_providers import (
    AffineCoilFieldProvider,
    BiotSavartCoilFieldProvider,
)
from ...electromagnetics._magnetostatics_response import (
    DipoleDipoleEvaluation,
    DipoleDipoleInteractionPlan,
    MagneticWrenchEvaluation,
    PermanentMagnetResponsePlan,
    SuperparamagneticResponsePlan,
)
from ...linalg import ArraySpace, FunctionLinearOperator
from ...typing import checked
from ._rod_dynamics import PreparedRod, RodState
from ._rod_floating import (
    FloatingReducedRodDirectLoad,
    FloatingReducedRodState,
    PreparedFloatingReducedRod,
)
from ._rod_materials import (
    RodConstitutiveControl,
    RodConstitutiveResult,
    RodConstitutiveTrial,
)
from ._rod_reduced_dynamics import ReducedRodDirectLoad
from ._rod_reduction import PreparedReducedRod, ReducedRodState
from ._rod_tendon import _rotation_matrices


PressureExclusion: TypeAlias = str
MagneticExclusion: TypeAlias = str
ConstitutiveExclusion: TypeAlias = str

_PRESSURE_EXCLUSIONS = (
    "deformable_cross_sections",
    "interacting_chambers",
    "valves",
    "compressors",
    "leakage",
    "mass_flow_networks",
    "thermal_networks",
    "vacuum",
    "volumetric_bodies",
)
_INTRINSIC_EXCLUSIONS = (
    "hysteresis",
    "shape_memory_phase_change",
    "dielectric_field_solve",
    "thermal_networks",
    "swelling_transport",
)
_STIFFNESS_EXCLUSIONS = (
    "jamming",
    "hysteresis",
    "phase_change",
    "rate_dependent_modulus",
    "damping_modulation",
    "topology_change",
)
_MAGNETIC_EXCLUSIONS = (
    "hysteresis",
    "maxwell_solves",
    "coupled_rl_circuits",
)
_MAGNETIC_PRECISION = jax.lax.Precision.HIGHEST
type MagneticRodTargetKind = Literal["native", "reduced", "floating"]


def _identifier(value: str, owner: str, /) -> str:
    identifier = str(value).strip()
    if not identifier:
        raise ValueError(f"{owner} must be nonempty.")
    return identifier


def _finite_pair(value: tuple[float, float], owner: str, /) -> tuple[float, float]:
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError(f"{owner} must be a pair.")
    lower, upper = float(value[0]), float(value[1])
    if not isfinite(lower) or not isfinite(upper) or lower > upper:
        raise ValueError(f"{owner} must be finite and ordered.")
    return lower, upper


def _real_array(name: str, value: ArrayLike, rank: int, /) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != rank:
        raise ValueError(f"{name} must have rank {rank}.")
    if not np.issubdtype(array.dtype, np.inexact) or np.iscomplexobj(array):
        raise TypeError(f"{name} must be a real inexact array.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


def _vector_parameter(
    name: str, value: ArrayLike | float, size: int, dtype: np.dtype, /
) -> np.ndarray:
    array = np.asarray(value, dtype=dtype)
    if array.shape == ():
        array = np.full((size,), array, dtype=dtype)
    if array.shape != (size,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite and scalar or have shape ({size},).")
    return array


def _validate_psd(name: str, matrices: np.ndarray, /) -> None:
    if matrices.shape[0] == 0:
        return
    tolerance = 500.0 * np.finfo(matrices.dtype).eps
    scale = max(1.0, float(np.max(np.abs(matrices))))
    if not np.allclose(
        matrices,
        np.swapaxes(matrices, -1, -2),
        rtol=tolerance,
        atol=tolerance * scale,
    ):
        raise ValueError(f"{name} must be symmetric.")
    if np.any(np.linalg.eigvalsh(matrices) < -tolerance * scale):
        raise ValueError(f"{name} must be positive semidefinite.")


def _reject_requested_exclusions(owner: str, **requested: bool) -> None:
    selected = tuple(name for name, enabled in requested.items() if bool(enabled))
    if selected:
        joined = ", ".join(selected)
        raise ValueError(f"{owner} explicitly excludes: {joined}.")


def _all_finite(*values: Array) -> Array:
    result = jnp.asarray(True)
    for value in values:
        result = result & jnp.all(jnp.isfinite(value))
    return result


def _power_balanced(residual: Array, *powers: Array, tolerance: float) -> Array:
    scale = jnp.asarray(1.0, dtype=residual.dtype)
    for power in powers:
        scale = jnp.maximum(scale, jnp.abs(power))
    return jnp.abs(residual) <= jnp.asarray(tolerance, dtype=residual.dtype) * scale


def _transition(
    source: Array,
    target: Array,
    lower: Array,
    upper: Array,
    rise_rate: Array,
    fall_rate: Array,
    time_step: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    positive_step = jnp.isfinite(time_step) & (time_step > 0.0)
    safe_step = jnp.where(positive_step, time_step, jnp.ones_like(time_step))
    requested_rate = (target - source) / safe_step
    limited_rate = jnp.clip(requested_rate, -fall_rate, rise_rate)
    unconstrained = source + time_step * limited_rate
    candidate = jnp.clip(unconstrained, lower, upper)
    applied_rate = (candidate - source) / safe_step
    source_margin = jnp.min(jnp.minimum(source - lower, upper - source))
    candidate_margin = jnp.min(jnp.minimum(candidate - lower, upper - candidate))
    saturated = jnp.any(candidate != target)
    finite = _all_finite(
        source, target, candidate, requested_rate, applied_rate, time_step
    )
    valid = finite & positive_step & (source_margin >= 0.0) & (candidate_margin >= 0.0)
    return (
        candidate,
        requested_rate,
        applied_rate,
        source_margin,
        candidate_margin,
        saturated,
        valid,
    )


class RodTubeStation(StrictModule, NonTrainableState):
    """Fixed eccentric chamber centerline station in a segment material frame."""

    offset_material: Array
    segment_id: int = eqx.field(static=True)
    xi: float = eqx.field(static=True)
    station_id: str = eqx.field(static=True)

    def __init__(self, segment_id: int, xi: float, offset_material: ArrayLike, /) -> None:
        if isinstance(segment_id, bool) or int(segment_id) != segment_id:
            raise TypeError("segment_id must be an integer.")
        segment = int(segment_id)
        coordinate = float(xi)
        offset = _real_array("offset_material", offset_material, 1)
        if segment < 0:
            raise ValueError("segment_id must be nonnegative.")
        if not isfinite(coordinate) or coordinate < 0.0 or coordinate > 1.0:
            raise ValueError("xi must lie in [0, 1].")
        if offset.shape != (3,):
            raise ValueError("Reduced tube offsets must be spatial three-vectors.")
        self.offset_material = jnp.asarray(offset)
        self.segment_id = segment
        self.xi = coordinate
        self.station_id = canonical_fingerprint(
            {
                "kind": "reduced-rod-tube-material-station",
                "segment": segment,
                "xi": coordinate,
                "offset_material_m": array_tree_fingerprint(offset),
            }
        )


class ReducedTubeChamberPlan(StrictModule, NonTrainableState):
    """Rigid-cross-section eccentric tube reduction with closed end caps.

    The calibrated volume is ``dead_volume + sum(area[j] * span_length[j])``.
    It is deliberately not a deformable chamber or volumetric-body model.
    """

    stations: tuple[RodTubeStation, ...]
    cross_section_areas: Array
    dead_volume: float = eqx.field(static=True)
    minimum_volume: float = eqx.field(static=True)
    maximum_volume: float = eqx.field(static=True)
    ambient_pressure: float = eqx.field(static=True)
    minimum_span_length: float = eqx.field(static=True)
    source_manifest_id: str = eqx.field(static=True)
    calibration_id: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    unit_system: str = eqx.field(static=True)
    excluded_capabilities: tuple[PressureExclusion, ...] = eqx.field(static=True)

    def __init__(
        self,
        stations: tuple[RodTubeStation, ...],
        cross_section_areas: ArrayLike,
        dead_volume: float,
        /,
        *,
        volume_bounds: tuple[float, float],
        ambient_pressure: float,
        source_manifest_id: str,
        calibration_id: str,
        minimum_span_length: float = 1.0e-9,
        closed_caps: bool = True,
        deformable_cross_sections: bool = False,
        interacting_chambers: bool = False,
        valves: bool = False,
        compressors: bool = False,
        leakage: bool = False,
        mass_flow_networks: bool = False,
        thermal_networks: bool = False,
        vacuum: bool = False,
        volumetric_bodies: bool = False,
    ) -> None:
        if not isinstance(stations, tuple) or len(stations) < 2:
            raise ValueError("stations must contain at least two RodTubeStation values.")
        if not all(isinstance(station, RodTubeStation) for station in stations):
            raise TypeError("Every chamber station must be a RodTubeStation.")
        if not closed_caps:
            raise ValueError("Reduced tube pressure requires the closed-cap convention.")
        _reject_requested_exclusions(
            "ReducedTubeChamberPlan",
            deformable_cross_sections=deformable_cross_sections,
            interacting_chambers=interacting_chambers,
            valves=valves,
            compressors=compressors,
            leakage=leakage,
            mass_flow_networks=mass_flow_networks,
            thermal_networks=thermal_networks,
            vacuum=vacuum,
            volumetric_bodies=volumetric_bodies,
        )
        areas = _real_array("cross_section_areas", cross_section_areas, 1)
        if areas.shape != (len(stations) - 1,) or np.any(areas <= 0.0):
            raise ValueError("Every chamber span must have one positive area.")
        if any(station.offset_material.dtype != areas.dtype for station in stations):
            raise TypeError("Chamber stations and areas must share a dtype.")
        dead = positive_finite_float(dead_volume, "dead_volume")
        minimum, maximum = _finite_pair(volume_bounds, "volume_bounds")
        ambient = float(ambient_pressure)
        if minimum <= 0.0 or not isfinite(ambient) or ambient < 0.0:
            raise ValueError(
                "Volume bounds must be positive and ambient pressure nonnegative."
            )
        minimum_span = positive_finite_float(minimum_span_length, "minimum_span_length")
        manifest = _identifier(source_manifest_id, "source_manifest_id")
        calibration = _identifier(calibration_id, "calibration_id")
        self.stations = stations
        self.cross_section_areas = jnp.asarray(areas)
        self.dead_volume = dead
        self.minimum_volume = minimum
        self.maximum_volume = maximum
        self.ambient_pressure = ambient
        self.minimum_span_length = minimum_span
        self.source_manifest_id = manifest
        self.calibration_id = calibration
        self.unit_system = "SI:m,m^2,m^3,Pa,N,N*m,W"
        self.excluded_capabilities = _PRESSURE_EXCLUSIONS
        self.plan_id = canonical_fingerprint(
            {
                "kind": "rigid-cross-section-reduced-tube-chamber-plan",
                "stations": tuple(station.station_id for station in stations),
                "areas_m2": array_tree_fingerprint(areas),
                "dead_volume_m3": dead,
                "volume_bounds_m3": (minimum, maximum),
                "ambient_pressure_pa": ambient,
                "minimum_span_length_m": minimum_span,
                "closed_caps": True,
                "source_manifest": manifest,
                "calibration": calibration,
                "units": self.unit_system,
                "exclusions": self.excluded_capabilities,
            }
        )

    def prepare(self, rod: PreparedReducedRod, /) -> "PreparedReducedTubeChamber":
        return PreparedReducedTubeChamber(self, rod)


class PreparedReducedTubeChamber(StrictModule, NonTrainableState):
    """Prepared tube volume coordinate and exact native/reduced dual actions."""

    plan: ReducedTubeChamberPlan
    reduction: PreparedReducedRod
    segment_ids: Array
    start_node_ids: Array
    end_node_ids: Array
    xis: Array
    offsets: Array
    volume_rate_space: ArraySpace
    workset_id: str = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(self, plan: ReducedTubeChamberPlan, rod: PreparedReducedRod, /) -> None:
        if rod.rod.plan.dimension != 3:
            raise ValueError("Reduced tube pressure supports spatial rods only.")
        segment_ids = np.asarray(
            tuple(station.segment_id for station in plan.stations), dtype=np.int32
        )
        if np.any(segment_ids >= rod.rod.plan.segment_count):
            raise ValueError("A chamber station references an absent rod segment.")
        topology = np.asarray(rod.rod.plan.segment_node_ids)
        dtype = np.dtype(rod.rod.plan.rest_positions.dtype)
        if np.dtype(plan.cross_section_areas.dtype) != dtype:
            raise TypeError(
                "Chamber calibration dtype must match the prepared rod dtype."
            )
        xis = np.asarray(tuple(station.xi for station in plan.stations), dtype=dtype)
        offsets = np.stack(
            tuple(np.asarray(station.offset_material) for station in plan.stations)
        )
        workset_id = canonical_fingerprint(
            {
                "kind": "prepared-reduced-tube-volume-workset",
                "rod": rod.prepared_id,
                "chamber": plan.plan_id,
                "segments": array_tree_fingerprint(segment_ids),
                "topology": array_tree_fingerprint(topology[segment_ids]),
            }
        )
        self.plan = plan
        self.reduction = rod
        self.segment_ids = jnp.asarray(segment_ids)
        self.start_node_ids = jnp.asarray(topology[segment_ids, 0])
        self.end_node_ids = jnp.asarray(topology[segment_ids, 1])
        self.xis = jnp.asarray(xis)
        self.offsets = jnp.asarray(offsets)
        self.volume_rate_space = ArraySpace(
            (),
            dtype=dtype,
            space_id=canonical_fingerprint(
                {"kind": "reduced-tube-volume-rate-space", "workset": workset_id}
            ),
        )
        self.workset_id = workset_id
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-rigid-cross-section-reduced-tube-chamber",
                "rod": rod.prepared_id,
                "plan": plan.plan_id,
                "workset": workset_id,
                "coefficient_space": rod.coefficient_space.space_id,
                "native_effort_space": rod.native_effort_space.space_id,
                "reduced_effort_space": rod.reduced_effort_space.space_id,
            }
        )

    def _native_state(self, state: ReducedRodState, /) -> RodState:
        self.reduction.validate_state(state)
        return self.reduction.lift(state)

    def _points_frames(self, native: RodState, /) -> tuple[Array, Array]:
        positions, orientations = self.reduction.rod.configuration_from_state(native)
        frames = _rotation_matrices(orientations, 3)[self.segment_ids]
        centers = (1.0 - self.xis)[:, None] * positions[self.start_node_ids] + self.xis[
            :, None
        ] * positions[self.end_node_ids]
        offsets_world = ein.contract("sij,sj->si", frames, self.offsets)
        return centers + offsets_world, frames

    def geometry(self, state: ReducedRodState, /) -> tuple[Array, Array, Array, Array]:
        native = self._native_state(state)
        points, frames = self._points_frames(native)
        spans = points[1:] - points[:-1]
        lengths = jnp.sqrt(jnp.sum(spans * spans, axis=-1))
        directions = spans / jnp.where(lengths > 0.0, lengths, 1.0)[:, None]
        return points, frames, lengths, directions

    def volume(self, state: ReducedRodState, /) -> Array:
        _, _, lengths, _ = self.geometry(state)
        return jnp.asarray(self.plan.dead_volume, dtype=lengths.dtype) + jnp.sum(
            self.plan.cross_section_areas * lengths
        )

    def native_volume_rate_operator(
        self, state: ReducedRodState, /
    ) -> FunctionLinearOperator:
        native = self._native_state(state)
        points, frames = self._points_frames(native)
        spans = points[1:] - points[:-1]
        lengths = jnp.sqrt(jnp.sum(spans * spans, axis=-1))
        directions = spans / jnp.where(lengths > 0.0, lengths, 1.0)[:, None]
        areas = self.plan.cross_section_areas
        xis = self.xis
        start_ids = self.start_node_ids
        end_ids = self.end_node_ids
        segment_ids = self.segment_ids
        offsets = self.offsets
        node_count = self.reduction.rod.plan.node_count
        segment_count = self.reduction.rod.plan.segment_count

        def station_velocity(velocity: tuple[Array, Array]) -> Array:
            linear, angular = velocity
            centers = (1.0 - xis)[:, None] * linear[start_ids] + xis[:, None] * linear[
                end_ids
            ]
            offsets_world = ein.contract("sij,sj->si", frames, offsets)
            angular_world = ein.contract("sij,sj->si", frames, angular[segment_ids])
            return centers + jnp.cross(angular_world, offsets_world)

        def action(velocity: tuple[Array, Array]) -> Array:
            velocities = station_velocity(velocity)
            span_rates = jnp.sum(directions * (velocities[1:] - velocities[:-1]), axis=-1)
            return jnp.sum(areas * span_rates)

        def transpose_action(covector: Array) -> tuple[Array, Array]:
            pressure = jnp.asarray(covector)
            span_efforts = pressure * areas[:, None] * directions
            station_efforts = jnp.zeros_like(points)
            station_efforts = station_efforts.at[:-1].add(-span_efforts)
            station_efforts = station_efforts.at[1:].add(span_efforts)
            forces = jnp.zeros((node_count, 3), dtype=points.dtype)
            forces = forces.at[start_ids].add((1.0 - xis)[:, None] * station_efforts)
            forces = forces.at[end_ids].add(xis[:, None] * station_efforts)
            material_efforts = ein.contract("sji,sj->si", frames, station_efforts)
            station_moments = jnp.cross(offsets, material_efforts)
            moments = jnp.zeros((segment_count, 3), dtype=points.dtype)
            moments = moments.at[segment_ids].add(station_moments)
            return forces, moments

        return FunctionLinearOperator(
            action,
            source=self.reduction.native_velocity_space,
            target=self.volume_rate_space,
            transpose_action=transpose_action,
            operator_id=canonical_fingerprint(
                {
                    "kind": "native-reduced-tube-volume-rate-operator",
                    "chamber": self.prepared_id,
                }
            ),
        )

    def reduced_volume_rate_operator(
        self, state: ReducedRodState, /
    ) -> FunctionLinearOperator:
        native_operator = self.native_volume_rate_operator(state)
        lift = self.reduction.lift_velocity_operator(state.coefficients)

        def action(rate: Array) -> Array:
            return native_operator.mv(lift.mv(rate))

        def transpose_action(covector: Array) -> Array:
            return lift.transpose_mv(native_operator.transpose_mv(covector))

        return FunctionLinearOperator(
            action,
            source=self.reduction.coefficient_space,
            target=self.volume_rate_space,
            transpose_action=transpose_action,
            operator_id=canonical_fingerprint(
                {
                    "kind": "reduced-tube-volume-rate-operator",
                    "chamber": self.prepared_id,
                }
            ),
        )

    def evaluate_mechanics(
        self, state: ReducedRodState, gauge_pressure: Array, /
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array]:
        native = self._native_state(state)
        operator = self.native_volume_rate_operator(state)
        volume_rate = operator.mv(self.reduction.rod.velocity_from_state(native))
        forces, moments = self.reduction.native_effort_space.validate(
            operator.transpose_mv(gauge_pressure)
        )
        reduced_operator = self.reduced_volume_rate_operator(state)
        reduced_effort = self.reduction.reduced_effort_space.validate(
            reduced_operator.transpose_mv(gauge_pressure)
        )
        native_power = self.reduction.native_effort_space.pair(
            (forces, moments), self.reduction.rod.velocity_from_state(native)
        ).real
        reduced_power = self.reduction.reduced_effort_space.pair(
            reduced_effort, state.coefficient_velocities
        ).real
        mechanical_power = gauge_pressure * volume_rate
        native_residual = native_power - mechanical_power
        reduced_residual = reduced_power - mechanical_power
        return (
            self.volume(state),
            volume_rate,
            forces,
            moments,
            reduced_effort,
            native_power,
            reduced_power,
            native_residual,
            reduced_residual,
        )


class RegulatedTubePressureState(StrictModule):
    """Accepted scalar gauge pressure in pascals."""

    gauge_pressure: Array

    def __init__(self, gauge_pressure: ArrayLike, /) -> None:
        value = jnp.asarray(gauge_pressure)
        if value.shape != () or not jnp.issubdtype(value.dtype, jnp.inexact):
            raise TypeError("gauge_pressure must be a real inexact scalar.")
        self.gauge_pressure = value


class RegulatedTubePressureCommand(StrictModule):
    """Requested scalar gauge-pressure target in pascals."""

    target_gauge_pressure: Array

    def __init__(self, target_gauge_pressure: ArrayLike, /) -> None:
        value = jnp.asarray(target_gauge_pressure)
        if value.shape != () or not jnp.issubdtype(value.dtype, jnp.inexact):
            raise TypeError("target_gauge_pressure must be a real inexact scalar.")
        self.target_gauge_pressure = value


class RegulatedTubePressureEvaluation(StrictModule):
    """Regulator candidate, exact tube effort, and boundary-parameter power."""

    candidate_state: RegulatedTubePressureState
    requested_gauge_pressure: Array
    applied_gauge_pressure: Array
    requested_pressure_rate: Array
    applied_pressure_rate: Array
    volume: Array
    volume_rate: Array
    native_forces: Array
    native_moments: Array
    reduced_effort: Array
    interaction_energy: Array
    stored_power: Array
    source_power: Array
    mechanical_power: Array
    native_mechanical_power: Array
    reduced_mechanical_power: Array
    power_residual: Array
    native_virtual_work_residual: Array
    reduced_virtual_work_residual: Array
    pressure_margin: Array
    candidate_pressure_margin: Array
    volume_margin: Array
    span_margin: Array
    saturated: Array
    finite: Array
    within_domain: Array
    power_balanced: Array
    valid: Array
    electrical_power_available: bool = eqx.field(static=True)
    actuation_id: str = eqx.field(static=True)
    provenance_id: str = eqx.field(static=True)


class RegulatedReducedTubePressurePlan(StrictModule, NonTrainableState):
    """Rate- and magnitude-bounded prescribed gauge-pressure capability."""

    chamber: ReducedTubeChamberPlan
    minimum_pressure: float = eqx.field(static=True)
    maximum_pressure: float = eqx.field(static=True)
    maximum_rise_rate: float = eqx.field(static=True)
    maximum_fall_rate: float = eqx.field(static=True)
    power_tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    excluded_capabilities: tuple[PressureExclusion, ...] = eqx.field(static=True)

    @checked
    def __init__(
        self,
        chamber: ReducedTubeChamberPlan,
        /,
        *,
        pressure_bounds: tuple[float, float],
        maximum_rise_rate: float,
        maximum_fall_rate: float,
        power_tolerance: float = 1.0e-6,
        valves: bool = False,
        compressors: bool = False,
        leakage: bool = False,
        thermal_networks: bool = False,
    ) -> None:
        _reject_requested_exclusions(
            "RegulatedReducedTubePressurePlan",
            valves=valves,
            compressors=compressors,
            leakage=leakage,
            thermal_networks=thermal_networks,
        )
        minimum, maximum = _finite_pair(pressure_bounds, "pressure_bounds")
        if minimum < 0.0:
            raise ValueError("Regulated tube pressure does not support vacuum.")
        rise = positive_finite_float(maximum_rise_rate, "maximum_rise_rate")
        fall = positive_finite_float(maximum_fall_rate, "maximum_fall_rate")
        tolerance = positive_finite_float(power_tolerance, "power_tolerance")
        self.chamber = chamber
        self.minimum_pressure = minimum
        self.maximum_pressure = maximum
        self.maximum_rise_rate = rise
        self.maximum_fall_rate = fall
        self.power_tolerance = tolerance
        self.excluded_capabilities = _PRESSURE_EXCLUSIONS
        self.plan_id = canonical_fingerprint(
            {
                "kind": "regulated-reduced-tube-gauge-pressure-plan",
                "chamber": chamber.plan_id,
                "pressure_bounds_pa": (minimum, maximum),
                "pressure_rates_pa_per_s": (fall, rise),
                "power_tolerance": tolerance,
                "exclusions": self.excluded_capabilities,
            }
        )

    def prepare(
        self, rod: PreparedReducedRod, /
    ) -> "PreparedRegulatedReducedTubePressureActuation":
        return PreparedRegulatedReducedTubePressureActuation(
            self, self.chamber.prepare(rod)
        )


class PreparedRegulatedReducedTubePressureActuation(StrictModule, NonTrainableState):
    """Prepared prescribed-pressure actuator; no valve/compressor power claim."""

    plan: RegulatedReducedTubePressurePlan
    chamber: PreparedReducedTubeChamber
    actuation_id: str = eqx.field(static=True)
    provenance_id: str = eqx.field(static=True)

    def __init__(
        self,
        plan: RegulatedReducedTubePressurePlan,
        chamber: PreparedReducedTubeChamber,
        /,
    ) -> None:
        if chamber.plan.plan_id != plan.chamber.plan_id:
            raise ValueError("Prepared chamber does not belong to the pressure plan.")
        provenance = canonical_fingerprint(
            {
                "kind": "regulated-reduced-tube-pressure-provenance",
                "plan": plan.plan_id,
                "chamber": chamber.prepared_id,
                "rod": chamber.reduction.prepared_id,
                "source_manifest": plan.chamber.source_manifest_id,
                "calibration": plan.chamber.calibration_id,
                "units": plan.chamber.unit_system,
                "exclusions": plan.excluded_capabilities,
            }
        )
        self.plan = plan
        self.chamber = chamber
        self.provenance_id = provenance
        self.actuation_id = canonical_fingerprint(
            {"kind": "prepared-regulated-reduced-tube-pressure", "provenance": provenance}
        )

    def initialize_state(self, gauge_pressure: ArrayLike) -> RegulatedTubePressureState:
        state = RegulatedTubePressureState(gauge_pressure)
        if (
            np.dtype(state.gauge_pressure.dtype)
            != self.chamber.reduction.coefficient_space.dtype
        ):
            raise TypeError("Pressure state dtype must match the reduced rod dtype.")
        return state

    @checked
    def evaluate(
        self,
        rod_state: ReducedRodState,
        state: RegulatedTubePressureState,
        command: RegulatedTubePressureCommand,
        time_step: ArrayLike,
        /,
    ) -> RegulatedTubePressureEvaluation:
        dtype = self.chamber.reduction.coefficient_space.dtype
        if (
            np.dtype(state.gauge_pressure.dtype) != dtype
            or np.dtype(command.target_gauge_pressure.dtype) != dtype
        ):
            raise TypeError(
                "Pressure state and command must match the reduced rod dtype."
            )
        step = jnp.asarray(time_step, dtype=dtype)
        if step.shape != ():
            raise ValueError("time_step must be scalar.")
        lower = jnp.asarray(self.plan.minimum_pressure, dtype=dtype)
        upper = jnp.asarray(self.plan.maximum_pressure, dtype=dtype)
        transition = _transition(
            state.gauge_pressure[None],
            command.target_gauge_pressure[None],
            lower[None],
            upper[None],
            jnp.asarray((self.plan.maximum_rise_rate,), dtype=dtype),
            jnp.asarray((self.plan.maximum_fall_rate,), dtype=dtype),
            step,
        )
        candidate_value = transition[0][0]
        requested_rate = transition[1][0]
        pressure_rate = transition[2][0]
        candidate_state = RegulatedTubePressureState(candidate_value)
        mechanics = self.chamber.evaluate_mechanics(rod_state, candidate_value)
        (
            volume,
            volume_rate,
            forces,
            moments,
            reduced_effort,
            native_power,
            reduced_power,
            native_residual,
            reduced_residual,
        ) = mechanics
        interaction_energy = -candidate_value * volume
        stored_power = -candidate_value * volume_rate - volume * pressure_rate
        source_power = -volume * pressure_rate
        mechanical_power = candidate_value * volume_rate
        power_residual = stored_power + mechanical_power - source_power
        pressure_margin = transition[3]
        candidate_pressure_margin = transition[4]
        _, _, span_lengths, _ = self.chamber.geometry(rod_state)
        volume_margin = jnp.minimum(
            volume - self.plan.chamber.minimum_volume,
            self.plan.chamber.maximum_volume - volume,
        )
        span_margin = jnp.min(span_lengths - self.plan.chamber.minimum_span_length)
        finite = _all_finite(
            state.gauge_pressure,
            command.target_gauge_pressure,
            candidate_value,
            requested_rate,
            pressure_rate,
            volume,
            volume_rate,
            forces,
            moments,
            reduced_effort,
            interaction_energy,
            stored_power,
            source_power,
            mechanical_power,
            native_power,
            reduced_power,
            power_residual,
        )
        within_domain = transition[6] & (volume_margin >= 0.0) & (span_margin >= 0.0)
        balanced = (
            _power_balanced(
                power_residual,
                stored_power,
                source_power,
                mechanical_power,
                tolerance=self.plan.power_tolerance,
            )
            & _power_balanced(
                native_residual,
                native_power,
                mechanical_power,
                tolerance=self.plan.power_tolerance,
            )
            & _power_balanced(
                reduced_residual,
                reduced_power,
                mechanical_power,
                tolerance=self.plan.power_tolerance,
            )
        )
        return RegulatedTubePressureEvaluation(
            candidate_state,
            command.target_gauge_pressure,
            candidate_value,
            requested_rate,
            pressure_rate,
            volume,
            volume_rate,
            forces,
            moments,
            reduced_effort,
            interaction_energy,
            stored_power,
            source_power,
            mechanical_power,
            native_power,
            reduced_power,
            power_residual,
            native_residual,
            reduced_residual,
            pressure_margin,
            candidate_pressure_margin,
            volume_margin,
            span_margin,
            transition[5],
            finite,
            within_domain,
            balanced,
            finite & within_domain & balanced,
            False,
            self.actuation_id,
            self.provenance_id,
        )


class SealedTubePressureState(StrictModule):
    """Accepted dimensionless fixed-gas-charge scale; no mass-flow state."""

    charge_scale: Array

    def __init__(self, charge_scale: ArrayLike, /) -> None:
        value = jnp.asarray(charge_scale)
        if value.shape != () or not jnp.issubdtype(value.dtype, jnp.inexact):
            raise TypeError("charge_scale must be a real inexact scalar.")
        self.charge_scale = value


class SealedTubePressureEvaluation(StrictModule):
    """Sealed polytropic gas mechanics and exact stored-energy derivative."""

    candidate_state: SealedTubePressureState
    absolute_pressure: Array
    gauge_pressure: Array
    volume: Array
    volume_rate: Array
    native_forces: Array
    native_moments: Array
    reduced_effort: Array
    stored_energy: Array
    stored_power: Array
    source_power: Array
    mechanical_power: Array
    native_mechanical_power: Array
    reduced_mechanical_power: Array
    power_residual: Array
    native_virtual_work_residual: Array
    reduced_virtual_work_residual: Array
    volume_margin: Array
    span_margin: Array
    finite: Array
    within_domain: Array
    pressure_nonnegative: Array
    power_balanced: Array
    valid: Array
    actuation_id: str = eqx.field(static=True)
    provenance_id: str = eqx.field(static=True)


class SealedReducedTubePressurePlan(StrictModule, NonTrainableState):
    """Fixed-charge polytropic gas law over one reduced tube coordinate."""

    chamber: ReducedTubeChamberPlan
    reference_absolute_pressure: float = eqx.field(static=True)
    reference_volume: float = eqx.field(static=True)
    exponent: float = eqx.field(static=True)
    power_tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    excluded_capabilities: tuple[PressureExclusion, ...] = eqx.field(static=True)

    @checked
    def __init__(
        self,
        chamber: ReducedTubeChamberPlan,
        reference_absolute_pressure: float,
        reference_volume: float,
        /,
        *,
        exponent: float = 1.0,
        power_tolerance: float = 1.0e-6,
        valves: bool = False,
        compressors: bool = False,
        leakage: bool = False,
        thermal_networks: bool = False,
    ) -> None:
        _reject_requested_exclusions(
            "SealedReducedTubePressurePlan",
            valves=valves,
            compressors=compressors,
            leakage=leakage,
            thermal_networks=thermal_networks,
        )
        pressure = positive_finite_float(
            reference_absolute_pressure, "reference_absolute_pressure"
        )
        volume = positive_finite_float(reference_volume, "reference_volume")
        exponent_ = float(exponent)
        if pressure <= chamber.ambient_pressure:
            raise ValueError("Reference gas pressure must exceed ambient pressure.")
        if not isfinite(exponent_) or exponent_ < 0.0:
            raise ValueError("exponent must be finite and nonnegative.")
        tolerance = positive_finite_float(power_tolerance, "power_tolerance")
        self.chamber = chamber
        self.reference_absolute_pressure = pressure
        self.reference_volume = volume
        self.exponent = exponent_
        self.power_tolerance = tolerance
        self.excluded_capabilities = _PRESSURE_EXCLUSIONS
        self.plan_id = canonical_fingerprint(
            {
                "kind": "sealed-polytropic-reduced-tube-pressure-plan",
                "chamber": chamber.plan_id,
                "reference_absolute_pressure_pa": pressure,
                "reference_volume_m3": volume,
                "exponent": exponent_,
                "power_tolerance": tolerance,
                "exclusions": self.excluded_capabilities,
            }
        )

    def prepare(
        self, rod: PreparedReducedRod, /
    ) -> "PreparedSealedReducedTubePressureActuation":
        return PreparedSealedReducedTubePressureActuation(self, self.chamber.prepare(rod))


class PreparedSealedReducedTubePressureActuation(StrictModule, NonTrainableState):
    """Prepared autonomous sealed-gas actuator with no command channel."""

    plan: SealedReducedTubePressurePlan
    chamber: PreparedReducedTubeChamber
    actuation_id: str = eqx.field(static=True)
    provenance_id: str = eqx.field(static=True)

    def __init__(
        self,
        plan: SealedReducedTubePressurePlan,
        chamber: PreparedReducedTubeChamber,
        /,
    ) -> None:
        if chamber.plan.plan_id != plan.chamber.plan_id:
            raise ValueError("Prepared chamber does not belong to the sealed plan.")
        provenance = canonical_fingerprint(
            {
                "kind": "sealed-reduced-tube-pressure-provenance",
                "plan": plan.plan_id,
                "chamber": chamber.prepared_id,
                "rod": chamber.reduction.prepared_id,
                "source_manifest": plan.chamber.source_manifest_id,
                "calibration": plan.chamber.calibration_id,
                "units": plan.chamber.unit_system,
                "exclusions": plan.excluded_capabilities,
            }
        )
        self.plan = plan
        self.chamber = chamber
        self.provenance_id = provenance
        self.actuation_id = canonical_fingerprint(
            {"kind": "prepared-sealed-reduced-tube-pressure", "provenance": provenance}
        )

    def initialize_state(self, charge_scale: ArrayLike = 1.0) -> SealedTubePressureState:
        state = SealedTubePressureState(charge_scale)
        if (
            np.dtype(state.charge_scale.dtype)
            != self.chamber.reduction.coefficient_space.dtype
        ):
            raise TypeError("Sealed gas state dtype must match the reduced rod dtype.")
        return state

    @checked
    def evaluate(
        self, rod_state: ReducedRodState, state: SealedTubePressureState, /
    ) -> SealedTubePressureEvaluation:
        dtype = self.chamber.reduction.coefficient_space.dtype
        if np.dtype(state.charge_scale.dtype) != dtype:
            raise TypeError("Sealed gas state dtype must match the reduced rod dtype.")
        volume = self.chamber.volume(rod_state)
        reference_volume = jnp.asarray(self.plan.reference_volume, dtype=dtype)
        reference_pressure = jnp.asarray(
            self.plan.reference_absolute_pressure, dtype=dtype
        )
        ambient = jnp.asarray(self.plan.chamber.ambient_pressure, dtype=dtype)
        ratio = volume / reference_volume
        absolute_pressure = (
            state.charge_scale * reference_pressure * ratio ** (-self.plan.exponent)
        )
        gauge_pressure = absolute_pressure - ambient
        mechanics = self.chamber.evaluate_mechanics(rod_state, gauge_pressure)
        (
            _,
            volume_rate,
            forces,
            moments,
            reduced_effort,
            native_power,
            reduced_power,
            native_residual,
            reduced_residual,
        ) = mechanics
        if self.plan.exponent == 1.0:
            gas_energy = (
                -state.charge_scale
                * reference_pressure
                * reference_volume
                * jnp.log(ratio)
            )
        else:
            gas_energy = (
                state.charge_scale
                * reference_pressure
                * reference_volume
                * (ratio ** (1.0 - self.plan.exponent) - 1.0)
                / (self.plan.exponent - 1.0)
            )
        stored_energy = gas_energy + ambient * (volume - reference_volume)
        stored_power = -gauge_pressure * volume_rate
        source_power = jnp.asarray(0.0, dtype=dtype)
        mechanical_power = gauge_pressure * volume_rate
        power_residual = stored_power + mechanical_power - source_power
        _, _, span_lengths, _ = self.chamber.geometry(rod_state)
        volume_margin = jnp.minimum(
            volume - self.plan.chamber.minimum_volume,
            self.plan.chamber.maximum_volume - volume,
        )
        span_margin = jnp.min(span_lengths - self.plan.chamber.minimum_span_length)
        finite = _all_finite(
            state.charge_scale,
            absolute_pressure,
            gauge_pressure,
            volume,
            volume_rate,
            forces,
            moments,
            reduced_effort,
            stored_energy,
            stored_power,
            mechanical_power,
            native_power,
            reduced_power,
            power_residual,
        )
        within_domain = (
            (state.charge_scale > 0.0) & (volume_margin >= 0.0) & (span_margin >= 0.0)
        )
        pressure_nonnegative = gauge_pressure >= 0.0
        balanced = (
            _power_balanced(
                power_residual,
                stored_power,
                mechanical_power,
                tolerance=self.plan.power_tolerance,
            )
            & _power_balanced(
                native_residual,
                native_power,
                mechanical_power,
                tolerance=self.plan.power_tolerance,
            )
            & _power_balanced(
                reduced_residual,
                reduced_power,
                mechanical_power,
                tolerance=self.plan.power_tolerance,
            )
        )
        return SealedTubePressureEvaluation(
            state,
            absolute_pressure,
            gauge_pressure,
            volume,
            volume_rate,
            forces,
            moments,
            reduced_effort,
            stored_energy,
            stored_power,
            source_power,
            mechanical_power,
            native_power,
            reduced_power,
            power_residual,
            native_residual,
            reduced_residual,
            volume_margin,
            span_margin,
            finite,
            within_domain,
            pressure_nonnegative,
            balanced,
            finite & within_domain & pressure_nonnegative & balanced,
            self.actuation_id,
            self.provenance_id,
        )


class IntrinsicStrainActuationState(StrictModule):
    """Accepted fixed-shape intrinsic-strain activation vector."""

    activation: Array

    def __init__(self, activation: ArrayLike, /) -> None:
        value = jnp.asarray(activation)
        if value.ndim != 1 or not jnp.issubdtype(value.dtype, jnp.inexact):
            raise TypeError("activation must be a real inexact rank-one array.")
        self.activation = value


class IntrinsicStrainCommand(StrictModule):
    """Requested fixed-shape intrinsic-strain activation target."""

    target_activation: Array

    def __init__(self, target_activation: ArrayLike, /) -> None:
        value = jnp.asarray(target_activation)
        if value.ndim != 1 or not jnp.issubdtype(value.dtype, jnp.inexact):
            raise TypeError("target_activation must be a real inexact rank-one array.")
        self.target_activation = value


class IntrinsicStrainCandidate(StrictModule):
    candidate_state: IntrinsicStrainActuationState
    requested_rate: Array
    applied_rate: Array
    intrinsic_strain: Array
    intrinsic_strain_rate: Array
    control: RodConstitutiveControl
    source_margin: Array
    candidate_margin: Array
    saturated: Array
    finite: Array
    valid: Array
    actuation_id: str = eqx.field(static=True)
    provenance_id: str = eqx.field(static=True)


class IntrinsicStrainEvaluation(StrictModule):
    """One controlled material trial; candidate state remains uncommitted."""

    candidate: IntrinsicStrainCandidate
    material_result: RodConstitutiveResult
    stored_energy: Array
    stored_power: Array
    source_power: Array
    mechanical_power: Array
    dissipation_power: Array
    power_residual: Array
    finite: Array
    power_balanced: Array
    valid: Array
    actuation_id: str = eqx.field(static=True)
    provenance_id: str = eqx.field(static=True)


class IntrinsicStrainActuationPlan(StrictModule, NonTrainableState):
    """Calibrated sitewise intrinsic-strain modes with bounded activation."""

    mode_shapes: Array
    lower_activation: Array
    upper_activation: Array
    maximum_rise_rate: Array
    maximum_fall_rate: Array
    channel_count: int = eqx.field(static=True)
    source_manifest_id: str = eqx.field(static=True)
    calibration_id: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    excluded_capabilities: tuple[ConstitutiveExclusion, ...] = eqx.field(static=True)

    def __init__(
        self,
        mode_shapes: ArrayLike,
        /,
        *,
        activation_bounds: tuple[ArrayLike | float, ArrayLike | float] = (0.0, 1.0),
        maximum_rise_rate: ArrayLike | float,
        maximum_fall_rate: ArrayLike | float,
        source_manifest_id: str,
        calibration_id: str,
        hysteresis: bool = False,
        shape_memory_phase_change: bool = False,
        dielectric_field_solve: bool = False,
        thermal_networks: bool = False,
        swelling_transport: bool = False,
    ) -> None:
        _reject_requested_exclusions(
            "IntrinsicStrainActuationPlan",
            hysteresis=hysteresis,
            shape_memory_phase_change=shape_memory_phase_change,
            dielectric_field_solve=dielectric_field_solve,
            thermal_networks=thermal_networks,
            swelling_transport=swelling_transport,
        )
        modes = _real_array("mode_shapes", mode_shapes, 3)
        channels = modes.shape[2]
        if channels < 1:
            raise ValueError("Intrinsic strain requires at least one control channel.")
        dtype = modes.dtype
        lower = _vector_parameter(
            "lower activation", activation_bounds[0], channels, dtype
        )
        upper = _vector_parameter(
            "upper activation", activation_bounds[1], channels, dtype
        )
        rise = _vector_parameter("maximum_rise_rate", maximum_rise_rate, channels, dtype)
        fall = _vector_parameter("maximum_fall_rate", maximum_fall_rate, channels, dtype)
        if np.any(lower > upper) or np.any(rise <= 0.0) or np.any(fall <= 0.0):
            raise ValueError("Activation bounds and rate limits are invalid.")
        manifest = _identifier(source_manifest_id, "source_manifest_id")
        calibration = _identifier(calibration_id, "calibration_id")
        self.mode_shapes = jnp.asarray(modes)
        self.lower_activation = jnp.asarray(lower)
        self.upper_activation = jnp.asarray(upper)
        self.maximum_rise_rate = jnp.asarray(rise)
        self.maximum_fall_rate = jnp.asarray(fall)
        self.channel_count = channels
        self.source_manifest_id = manifest
        self.calibration_id = calibration
        self.excluded_capabilities = _INTRINSIC_EXCLUSIONS
        self.plan_id = canonical_fingerprint(
            {
                "kind": "distributed-intrinsic-rod-strain-plan",
                "mode_shapes": array_tree_fingerprint(modes),
                "activation_bounds": array_tree_fingerprint(
                    {"lower": lower, "upper": upper}
                ),
                "rate_limits": array_tree_fingerprint({"rise": rise, "fall": fall}),
                "source_manifest": manifest,
                "calibration": calibration,
                "units": "activation:1;stretch/shear:1;bend/twist:m^-1;s^-1",
                "exclusions": self.excluded_capabilities,
            }
        )

    def prepare(
        self, material: RodConstitutiveTrial, /
    ) -> "PreparedIntrinsicStrainActuation":
        return PreparedIntrinsicStrainActuation(self, material)


class PreparedIntrinsicStrainActuation(StrictModule, NonTrainableState):
    plan: IntrinsicStrainActuationPlan
    material: RodConstitutiveTrial
    actuation_id: str = eqx.field(static=True)
    provenance_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self, plan: IntrinsicStrainActuationPlan, material: RodConstitutiveTrial, /
    ) -> None:
        expected = (
            material.workset.site_count,
            material.workset.component_count,
            plan.channel_count,
        )
        if plan.mode_shapes.shape != expected:
            raise ValueError(f"Intrinsic mode_shapes must have shape {expected}.")
        if plan.mode_shapes.dtype != material.workset.reference_strains.dtype:
            raise TypeError("Intrinsic modes must match the material workset dtype.")
        provenance = canonical_fingerprint(
            {
                "kind": "intrinsic-strain-actuation-provenance",
                "plan": plan.plan_id,
                "material": material.material_id,
                "workset": material.workset.workset_id,
                "source_manifest": plan.source_manifest_id,
                "calibration": plan.calibration_id,
                "exclusions": plan.excluded_capabilities,
            }
        )
        self.plan = plan
        self.material = material
        self.provenance_id = provenance
        self.actuation_id = canonical_fingerprint(
            {"kind": "prepared-intrinsic-strain-actuation", "provenance": provenance}
        )

    def initialize_state(
        self, activation: ArrayLike | None = None
    ) -> IntrinsicStrainActuationState:
        value = (
            self.plan.lower_activation if activation is None else jnp.asarray(activation)
        )
        state = IntrinsicStrainActuationState(value)
        self._validate_state_command(state.activation, "activation")
        return state

    def _validate_state_command(self, value: Array, owner: str) -> None:
        if value.shape != (self.plan.channel_count,):
            raise ValueError(f"{owner} must have shape ({self.plan.channel_count},).")
        if value.dtype != self.plan.mode_shapes.dtype:
            raise TypeError(f"{owner} must match the intrinsic mode dtype.")

    @checked
    def candidate_control(
        self,
        state: IntrinsicStrainActuationState,
        command: IntrinsicStrainCommand,
        time_step: ArrayLike,
        /,
    ) -> IntrinsicStrainCandidate:
        self._validate_state_command(state.activation, "activation")
        self._validate_state_command(command.target_activation, "target_activation")
        step = jnp.asarray(time_step, dtype=self.plan.mode_shapes.dtype)
        if step.shape != ():
            raise ValueError("time_step must be scalar.")
        transition = _transition(
            state.activation,
            command.target_activation,
            self.plan.lower_activation,
            self.plan.upper_activation,
            self.plan.maximum_rise_rate,
            self.plan.maximum_fall_rate,
            step,
        )
        candidate_state = IntrinsicStrainActuationState(transition[0])
        intrinsic = ein.contract("sdc,c->sd", self.plan.mode_shapes, transition[0])
        intrinsic_rate = ein.contract("sdc,c->sd", self.plan.mode_shapes, transition[2])
        passive = self.material.initialize_control()
        control = RodConstitutiveControl(
            intrinsic,
            intrinsic_rate,
            passive.stiffness,
            passive.stiffness_rate,
            material_id=self.material.material_id,
            workset_id=self.material.workset.workset_id,
            control_id=canonical_fingerprint(
                {
                    "kind": "intrinsic-strain-rod-constitutive-control",
                    "actuation": self.actuation_id,
                    "workset": self.material.workset.workset_id,
                }
            ),
            intrinsic_owner_id=self.actuation_id,
        )
        finite = _all_finite(intrinsic, intrinsic_rate)
        return IntrinsicStrainCandidate(
            candidate_state,
            transition[1],
            transition[2],
            intrinsic,
            intrinsic_rate,
            control,
            transition[3],
            transition[4],
            transition[5],
            finite,
            finite & transition[6],
            self.actuation_id,
            self.provenance_id,
        )

    def evaluate(
        self,
        source_strain: ArrayLike,
        candidate_strain: ArrayLike,
        strain_rate: ArrayLike,
        source_history: ArrayLike,
        state: IntrinsicStrainActuationState,
        command: IntrinsicStrainCommand,
        time: ArrayLike,
        time_step: ArrayLike,
        /,
    ) -> IntrinsicStrainEvaluation:
        candidate = self.candidate_control(state, command, time_step)
        result = self.material(
            source_strain,
            candidate_strain,
            strain_rate,
            source_history,
            candidate.control,
            time,
            time_step,
        )
        finite = candidate.finite & result.evidence.finite
        return IntrinsicStrainEvaluation(
            candidate,
            result,
            result.stored_energy,
            result.stored_energy_rate,
            result.control_source_power,
            result.mechanical_power,
            result.viscous_dissipation_power,
            result.power_residual,
            finite,
            result.evidence.power_balanced,
            candidate.valid & result.evidence.valid,
            self.actuation_id,
            self.provenance_id,
        )


class VariableStiffnessState(StrictModule):
    """Accepted scalar interpolation activation."""

    activation: Array

    def __init__(self, activation: ArrayLike, /) -> None:
        value = jnp.asarray(activation)
        if value.shape != () or not jnp.issubdtype(value.dtype, jnp.inexact):
            raise TypeError("activation must be a real inexact scalar.")
        self.activation = value


class VariableStiffnessCommand(StrictModule):
    """Requested scalar stiffness interpolation target."""

    target_activation: Array

    def __init__(self, target_activation: ArrayLike, /) -> None:
        value = jnp.asarray(target_activation)
        if value.shape != () or not jnp.issubdtype(value.dtype, jnp.inexact):
            raise TypeError("target_activation must be a real inexact scalar.")
        self.target_activation = value


class VariableStiffnessCandidate(StrictModule):
    candidate_state: VariableStiffnessState
    requested_rate: Array
    applied_rate: Array
    effective_stiffness: Array
    stiffness_rate: Array
    control: RodConstitutiveControl
    source_margin: Array
    candidate_margin: Array
    minimum_eigenvalue: Array
    saturated: Array
    finite: Array
    psd: Array
    valid: Array
    actuation_id: str = eqx.field(static=True)
    provenance_id: str = eqx.field(static=True)


class VariableStiffnessEvaluation(StrictModule):
    """One bounded PSD material trial; candidate state remains uncommitted."""

    candidate: VariableStiffnessCandidate
    material_result: RodConstitutiveResult
    stored_energy: Array
    stored_power: Array
    source_power: Array
    mechanical_power: Array
    dissipation_power: Array
    power_residual: Array
    finite: Array
    power_balanced: Array
    valid: Array
    actuation_id: str = eqx.field(static=True)
    provenance_id: str = eqx.field(static=True)


class VariableStiffnessActuationPlan(StrictModule, NonTrainableState):
    """Reversible bounded interpolation between calibrated PSD tensors."""

    minimum_stiffness: Array
    maximum_stiffness: Array
    maximum_rise_rate: float = eqx.field(static=True)
    maximum_fall_rate: float = eqx.field(static=True)
    source_manifest_id: str = eqx.field(static=True)
    calibration_id: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    excluded_capabilities: tuple[ConstitutiveExclusion, ...] = eqx.field(static=True)

    def __init__(
        self,
        minimum_stiffness: ArrayLike,
        maximum_stiffness: ArrayLike,
        /,
        *,
        maximum_rise_rate: float,
        maximum_fall_rate: float,
        source_manifest_id: str,
        calibration_id: str,
        jamming: bool = False,
        hysteresis: bool = False,
        phase_change: bool = False,
        rate_dependent_modulus: bool = False,
        damping_modulation: bool = False,
        topology_change: bool = False,
    ) -> None:
        _reject_requested_exclusions(
            "VariableStiffnessActuationPlan",
            jamming=jamming,
            hysteresis=hysteresis,
            phase_change=phase_change,
            rate_dependent_modulus=rate_dependent_modulus,
            damping_modulation=damping_modulation,
            topology_change=topology_change,
        )
        minimum = _real_array("minimum_stiffness", minimum_stiffness, 3)
        maximum = _real_array("maximum_stiffness", maximum_stiffness, 3)
        if minimum.shape != maximum.shape or minimum.shape[1] != minimum.shape[2]:
            raise ValueError("Stiffness endpoints must be equal-shaped square tensors.")
        if minimum.dtype != maximum.dtype:
            raise TypeError("Stiffness endpoints must share a dtype.")
        _validate_psd("minimum_stiffness", minimum)
        _validate_psd("maximum_stiffness", maximum)
        _validate_psd("maximum_stiffness - minimum_stiffness", maximum - minimum)
        rise = positive_finite_float(maximum_rise_rate, "maximum_rise_rate")
        fall = positive_finite_float(maximum_fall_rate, "maximum_fall_rate")
        manifest = _identifier(source_manifest_id, "source_manifest_id")
        calibration = _identifier(calibration_id, "calibration_id")
        self.minimum_stiffness = jnp.asarray(minimum)
        self.maximum_stiffness = jnp.asarray(maximum)
        self.maximum_rise_rate = rise
        self.maximum_fall_rate = fall
        self.source_manifest_id = manifest
        self.calibration_id = calibration
        self.excluded_capabilities = _STIFFNESS_EXCLUSIONS
        self.plan_id = canonical_fingerprint(
            {
                "kind": "bounded-psd-variable-rod-stiffness-plan",
                "endpoints": array_tree_fingerprint(
                    {"minimum": minimum, "maximum": maximum}
                ),
                "rate_limits": (fall, rise),
                "source_manifest": manifest,
                "calibration": calibration,
                "units": "stretch/shear:N;bend/twist:N*m^2;activation:1",
                "exclusions": self.excluded_capabilities,
            }
        )

    def prepare(
        self, material: RodConstitutiveTrial, /
    ) -> "PreparedVariableStiffnessActuation":
        return PreparedVariableStiffnessActuation(self, material)


class PreparedVariableStiffnessActuation(StrictModule, NonTrainableState):
    plan: VariableStiffnessActuationPlan
    material: RodConstitutiveTrial
    actuation_id: str = eqx.field(static=True)
    provenance_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self, plan: VariableStiffnessActuationPlan, material: RodConstitutiveTrial, /
    ) -> None:
        expected = (
            material.workset.site_count,
            material.workset.component_count,
            material.workset.component_count,
        )
        if plan.minimum_stiffness.shape != expected:
            raise ValueError(f"Stiffness endpoints must have shape {expected}.")
        if plan.minimum_stiffness.dtype != material.workset.reference_strains.dtype:
            raise TypeError("Stiffness endpoints must match the material workset dtype.")
        provenance = canonical_fingerprint(
            {
                "kind": "variable-stiffness-actuation-provenance",
                "plan": plan.plan_id,
                "material": material.material_id,
                "workset": material.workset.workset_id,
                "source_manifest": plan.source_manifest_id,
                "calibration": plan.calibration_id,
                "exclusions": plan.excluded_capabilities,
            }
        )
        self.plan = plan
        self.material = material
        self.provenance_id = provenance
        self.actuation_id = canonical_fingerprint(
            {"kind": "prepared-variable-stiffness-actuation", "provenance": provenance}
        )

    def initialize_state(self, activation: ArrayLike = 0.0) -> VariableStiffnessState:
        state = VariableStiffnessState(activation)
        if state.activation.dtype != self.plan.minimum_stiffness.dtype:
            raise TypeError("Variable stiffness state must match the calibration dtype.")
        return state

    @checked
    def candidate_control(
        self,
        state: VariableStiffnessState,
        command: VariableStiffnessCommand,
        time_step: ArrayLike,
        /,
    ) -> VariableStiffnessCandidate:
        dtype = self.plan.minimum_stiffness.dtype
        if state.activation.dtype != dtype or command.target_activation.dtype != dtype:
            raise TypeError("Variable stiffness state and command must match plan dtype.")
        step = jnp.asarray(time_step, dtype=dtype)
        if step.shape != ():
            raise ValueError("time_step must be scalar.")
        transition = _transition(
            state.activation[None],
            command.target_activation[None],
            jnp.asarray((0.0,), dtype=dtype),
            jnp.asarray((1.0,), dtype=dtype),
            jnp.asarray((self.plan.maximum_rise_rate,), dtype=dtype),
            jnp.asarray((self.plan.maximum_fall_rate,), dtype=dtype),
            step,
        )
        activation = transition[0][0]
        activation_rate = transition[2][0]
        delta = self.plan.maximum_stiffness - self.plan.minimum_stiffness
        stiffness = self.plan.minimum_stiffness + activation * delta
        stiffness_rate = activation_rate * delta
        passive = self.material.initialize_control()
        control = RodConstitutiveControl(
            passive.intrinsic_strain,
            passive.intrinsic_strain_rate,
            stiffness,
            stiffness_rate,
            material_id=self.material.material_id,
            workset_id=self.material.workset.workset_id,
            control_id=canonical_fingerprint(
                {
                    "kind": "variable-stiffness-rod-constitutive-control",
                    "actuation": self.actuation_id,
                    "workset": self.material.workset.workset_id,
                }
            ),
            stiffness_owner_id=self.actuation_id,
        )
        minimum_eigenvalue = jnp.min(jnp.linalg.eigvalsh(stiffness))
        tolerance = (
            500.0 * jnp.finfo(dtype).eps * jnp.maximum(1.0, jnp.max(jnp.abs(stiffness)))
        )
        psd = minimum_eigenvalue >= -tolerance
        finite = _all_finite(stiffness, stiffness_rate, minimum_eigenvalue)
        candidate_state = VariableStiffnessState(activation)
        return VariableStiffnessCandidate(
            candidate_state,
            transition[1][0],
            activation_rate,
            stiffness,
            stiffness_rate,
            control,
            transition[3],
            transition[4],
            minimum_eigenvalue,
            transition[5],
            finite,
            psd,
            finite & psd & transition[6],
            self.actuation_id,
            self.provenance_id,
        )

    def evaluate(
        self,
        source_strain: ArrayLike,
        candidate_strain: ArrayLike,
        strain_rate: ArrayLike,
        source_history: ArrayLike,
        state: VariableStiffnessState,
        command: VariableStiffnessCommand,
        time: ArrayLike,
        time_step: ArrayLike,
        /,
    ) -> VariableStiffnessEvaluation:
        candidate = self.candidate_control(state, command, time_step)
        result = self.material(
            source_strain,
            candidate_strain,
            strain_rate,
            source_history,
            candidate.control,
            time,
            time_step,
        )
        finite = candidate.finite & result.evidence.finite
        return VariableStiffnessEvaluation(
            candidate,
            result,
            result.stored_energy,
            result.stored_energy_rate,
            result.control_source_power,
            result.mechanical_power,
            result.viscous_dissipation_power,
            result.power_residual,
            finite,
            result.evidence.power_balanced,
            candidate.valid & result.evidence.valid,
            self.actuation_id,
            self.provenance_id,
        )


def combine_rod_constitutive_controls(
    first: RodConstitutiveControl,
    second: RodConstitutiveControl,
    /,
) -> RodConstitutiveControl:
    """Compose orthogonal control owners without evaluating material twice."""
    if not isinstance(first, RodConstitutiveControl) or not isinstance(
        second, RodConstitutiveControl
    ):
        raise TypeError("Both values must be RodConstitutiveControl instances.")
    if first.workset_id != second.workset_id or first.material_id != second.material_id:
        raise ValueError("Constitutive controls belong to different materials/worksets.")
    if first.intrinsic_owner_id is not None and second.intrinsic_owner_id is not None:
        raise ValueError("Overlapping intrinsic-strain owners require an explicit rule.")
    if first.stiffness_owner_id is not None and second.stiffness_owner_id is not None:
        raise ValueError("Overlapping stiffness owners require an explicit rule.")
    intrinsic_owner = first.intrinsic_owner_id or second.intrinsic_owner_id
    stiffness_owner = first.stiffness_owner_id or second.stiffness_owner_id
    intrinsic_source = first if first.intrinsic_owner_id is not None else second
    stiffness_source = first if first.stiffness_owner_id is not None else second
    return RodConstitutiveControl(
        intrinsic_source.intrinsic_strain,
        intrinsic_source.intrinsic_strain_rate,
        stiffness_source.stiffness,
        stiffness_source.stiffness_rate,
        material_id=first.material_id,
        workset_id=first.workset_id,
        control_id=canonical_fingerprint(
            {
                "kind": "composed-rod-constitutive-control",
                "workset": first.workset_id,
                "intrinsic_owner": intrinsic_owner,
                "stiffness_owner": stiffness_owner,
            }
        ),
        intrinsic_owner_id=intrinsic_owner,
        stiffness_owner_id=stiffness_owner,
    )


class MagneticCurrentState(StrictModule):
    """Accepted fixed-shape coil-current vector in amperes."""

    currents: Array

    def __init__(self, currents: ArrayLike, /) -> None:
        value = jnp.asarray(currents)
        if value.ndim != 1 or not jnp.issubdtype(value.dtype, jnp.inexact):
            raise TypeError("currents must be a real inexact rank-one array.")
        self.currents = value


class MagneticCurrentCommand(StrictModule):
    """Requested fixed-shape coil-current target in amperes."""

    target_currents: Array

    def __init__(self, target_currents: ArrayLike, /) -> None:
        value = jnp.asarray(target_currents)
        if value.ndim != 1 or not jnp.issubdtype(value.dtype, jnp.inexact):
            raise TypeError("target_currents must be a real inexact rank-one array.")
        self.target_currents = value


@final
class MagneticActuationEvaluation(StrictModule):
    """Differentiable 3-D magnetic rod actuation mechanics and power evidence."""

    candidate_state: MagneticActuationState
    requested_current_rate: Array | None
    applied_current_rate: Array | None
    segment_centers: Array
    segment_moments_world: Array
    magnetic_field: Array
    magnetic_gradient: Array
    field_sample: MagneticFieldSample
    dipole_dipole_evaluation: DipoleDipoleEvaluation | None
    segment_forces_world: Array
    segment_torques_world: Array
    native_forces: Array
    native_moments: Array
    reduced_effort: Array | None
    stored_energy: Array
    stored_power: Array
    source_power: Array
    mechanical_power: Array
    native_mechanical_power: Array
    reduced_mechanical_power: Array | None
    power_residual: Array
    native_virtual_work_residual: Array
    reduced_virtual_work_residual: Array | None
    source_margin: Array
    candidate_margin: Array
    position_margin: Array
    saturated: Array
    finite: Array
    within_domain: Array
    power_balanced: Array
    valid: Array
    electrical_power_available: bool = eqx.field(static=True)
    actuation_id: str = eqx.field(static=True)
    provenance_id: str = eqx.field(static=True)


def _infer_provider_channels(provider: AbstractMagneticFieldProvider, /) -> int | None:
    if isinstance(provider, (AffineCoilFieldProvider, BiotSavartCoilFieldProvider)):
        return provider.channel_count
    if isinstance(provider, EMNSFieldProvider):
        return provider.coil_count
    return None


def _infer_provider_dtype(provider: AbstractMagneticFieldProvider, /) -> np.dtype:
    if isinstance(provider, AffineCoilFieldProvider):
        return np.dtype(provider.uniform_field_per_current.dtype)
    if isinstance(provider, BiotSavartCoilFieldProvider):
        return np.dtype(provider.coil_positions_m.dtype)
    if isinstance(provider, EMNSFieldProvider):
        if provider.source_positions_m is not None:
            return np.dtype(provider.source_positions_m.dtype)
        if provider.harmonic_coeffs is not None:
            return np.dtype(provider.harmonic_coeffs.dtype)
    return np.dtype(np.float64)


def _resolve_magnetic_metadata(
    provider: AbstractMagneticFieldProvider,
    source_manifest_id: str | None,
    calibration_id: str | None,
    /,
) -> tuple[str, str]:
    default_manifest = (
        provider.source_manifest_id
        if isinstance(provider, AffineCoilFieldProvider)
        else provider.provider_id
    )
    default_calibration = (
        provider.calibration_id
        if isinstance(provider, (AffineCoilFieldProvider, EMNSFieldProvider))
        else provider.provider_id
    )
    manifest = _identifier(
        default_manifest if source_manifest_id is None else source_manifest_id,
        "source_manifest_id",
    )
    calibration = _identifier(
        default_calibration if calibration_id is None else calibration_id,
        "calibration_id",
    )
    return manifest, calibration


def _validate_current_limits(
    provider: AbstractMagneticFieldProvider,
    current_bounds: tuple[ArrayLike | float, ArrayLike | float] | None,
    maximum_rise_rate: ArrayLike | float | None,
    maximum_fall_rate: ArrayLike | float | None,
    dtype: np.dtype,
    /,
) -> tuple[Array | None, Array | None, Array | None, Array | None, int | None, object]:
    inferred_channels = _infer_provider_channels(provider)
    provided = (
        current_bounds is not None,
        maximum_rise_rate is not None,
        maximum_fall_rate is not None,
    )
    if not any(provided):
        return None, None, None, None, inferred_channels, None
    if not all(provided):
        raise ValueError(
            "current_bounds, maximum_rise_rate, and maximum_fall_rate must either "
            "all be supplied or all be omitted."
        )
    if current_bounds is None or maximum_rise_rate is None or maximum_fall_rate is None:
        raise RuntimeError("Missing current-limit parameters after validation.")
    if not isinstance(current_bounds, tuple) or len(current_bounds) != 2:
        raise TypeError("current_bounds must be a (lower, upper) 2-tuple.")
    channels = inferred_channels
    if channels is None:
        probe = np.asarray(current_bounds[0])
        if probe.ndim != 1 or probe.shape[0] < 1:
            raise ValueError(
                "current_bounds must be rank-one vectors when provider does not "
                "declare channel_count."
            )
        channels = probe.shape[0]
    lower = _vector_parameter("current lower bound", current_bounds[0], channels, dtype)
    upper = _vector_parameter("current upper bound", current_bounds[1], channels, dtype)
    rise = _vector_parameter("maximum_rise_rate", maximum_rise_rate, channels, dtype)
    fall = _vector_parameter("maximum_fall_rate", maximum_fall_rate, channels, dtype)
    if np.any(lower > upper) or np.any(rise <= 0.0) or np.any(fall <= 0.0):
        raise ValueError("Current bounds and slew limits are invalid.")
    fingerprint: object = {
        "bounds_a": array_tree_fingerprint({"lower": lower, "upper": upper}),
        "slew_a_per_s": array_tree_fingerprint({"rise": rise, "fall": fall}),
    }
    return (
        jnp.asarray(lower),
        jnp.asarray(upper),
        jnp.asarray(rise),
        jnp.asarray(fall),
        channels,
        fingerprint,
    )


def _evaluate_permanent_segments(
    dipoles_material: Array,
    orientations: Array,
    centers: Array,
    field_sample: MagneticFieldSample,
    source_position: Array | None,
    /,
) -> MagneticWrenchEvaluation:
    """Delegate per-segment permanent dipole wrenches to PermanentMagnetResponsePlan."""
    adm = field_sample.admissibility
    model_id = adm.model_id
    evidence_id = adm.evidence_id

    def eval_one(
        m_body: Array,
        quat: Array,
        center: Array,
        b_vec: Array,
        grad_b: Array,
        div_res: Array,
        curl_res: Array,
        status: Array,
        margin: Array,
        reason: Array,
    ) -> MagneticWrenchEvaluation:
        single_sample = MagneticFieldSample(
            field_t=b_vec[None, :],
            gradient_t_per_m=grad_b[None, :, :],
            hessian_t_per_m2=None,
            divergence_residual=div_res[None],
            curl_residual=curl_res[None],
            field_cancellation_ratio=None,
            status_bits=status[None],
            admissibility=AdmissibilityHeader(
                margin[None], reason[None], model_id, evidence_id
            ),
        )
        return PermanentMagnetResponsePlan(m_body).evaluate(
            quat[None, :],
            single_sample,
            body_position_m=center[None, :],
            source_position_m=source_position,
        )

    batched = jax.vmap(eval_one)(
        dipoles_material,
        orientations,
        centers,
        field_sample.field_t,
        field_sample.gradient_t_per_m,
        field_sample.divergence_residual,
        field_sample.curl_residual,
        field_sample.status_bits,
        adm.margin,
        adm.reason_bits,
    )
    return MagneticWrenchEvaluation(
        moment_world_a_m2=batched.moment_world_a_m2[:, 0, :],
        force_n=batched.force_n[:, 0, :],
        torque_nm=batched.torque_nm[:, 0, :],
        reaction_force_n=batched.reaction_force_n[:, 0, :],
        reaction_torque_about_source_nm=(
            None
            if batched.reaction_torque_about_source_nm is None
            else batched.reaction_torque_about_source_nm[:, 0, :]
        ),
        zeeman_energy_j=batched.zeeman_energy_j[:, 0],
        coenergy_j=batched.coenergy_j[:, 0],
        converged=batched.converged[:, 0],
        residual_norm=batched.residual_norm[:, 0],
        admissibility=AdmissibilityHeader(
            batched.admissibility.margin[:, 0],
            batched.admissibility.reason_bits[:, 0],
            batched.admissibility.model_id,
            batched.admissibility.evidence_id,
        ),
    )


@final
class MagneticRodActuationPlan(StrictModule, NonTrainableState):
    """Differentiable 3-D magnetic actuation plan for native, reduced, and floating rods.

    Delegates all field evaluations to ``provider`` and all segment wrench
    arithmetic to :class:`~phydrax.electromagnetics.PermanentMagnetResponsePlan`,
    :class:`~phydrax.electromagnetics.SuperparamagneticResponsePlan`, and optional
    :class:`~phydrax.electromagnetics.DipoleDipoleInteractionPlan`.
    """

    provider: AbstractMagneticFieldProvider
    segment_dipoles_material: Array | None
    segment_response: SuperparamagneticResponsePlan | None
    dipole_dipole: DipoleDipoleInteractionPlan | None
    current_lower: Array | None
    current_upper: Array | None
    maximum_rise_rate: Array | None
    maximum_fall_rate: Array | None
    channel_count: int | None = eqx.field(static=True)
    source_manifest_id: str = eqx.field(static=True)
    calibration_id: str = eqx.field(static=True)
    power_tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    excluded_capabilities: tuple[MagneticExclusion, ...] = eqx.field(static=True)

    @checked
    def __init__(
        self,
        provider: AbstractMagneticFieldProvider,
        /,
        segment_dipoles_material: ArrayLike | None = None,
        *,
        segment_response: SuperparamagneticResponsePlan | None = None,
        dipole_dipole: DipoleDipoleInteractionPlan | None = None,
        current_bounds: tuple[ArrayLike | float, ArrayLike | float] | None = None,
        maximum_rise_rate: ArrayLike | float | None = None,
        maximum_fall_rate: ArrayLike | float | None = None,
        source_manifest_id: str | None = None,
        calibration_id: str | None = None,
        power_tolerance: float = 1.0e-6,
        hysteresis: bool = False,
        maxwell_solves: bool = False,
        coupled_rl_circuits: bool = False,
    ) -> None:
        _reject_requested_exclusions(
            "MagneticRodActuationPlan",
            hysteresis=hysteresis,
            maxwell_solves=maxwell_solves,
            coupled_rl_circuits=coupled_rl_circuits,
        )
        if (segment_dipoles_material is None) == (segment_response is None):
            raise ValueError(
                "Specify exactly one of segment_dipoles_material or segment_response."
            )
        if segment_response is not None and dipole_dipole is not None:
            raise ValueError(
                "Combining superparamagnetic segment_response with dipole_dipole is not "
                "supported: coupled mutual-field superparamagnetic equilibrium is not implemented."
            )
        dipoles_arr: Array | None = None
        response_fp: object
        if segment_dipoles_material is not None:
            dipoles_np = _real_array(
                "segment_dipoles_material", segment_dipoles_material, 2
            )
            if dipoles_np.shape[0] < 1 or dipoles_np.shape[1] != 3:
                raise ValueError(
                    "segment_dipoles_material must have shape (segment_count, 3)."
                )
            dipoles_arr = jnp.asarray(dipoles_np)
            param_dtype = dipoles_np.dtype
            response_fp = {
                "kind": "permanent",
                "dipoles_a_m2": array_tree_fingerprint(dipoles_np),
            }
        elif segment_response is not None:
            param_dtype = _infer_provider_dtype(provider)
            response_fp = {
                "kind": "superparamagnetic",
                "response_plan": segment_response.plan_id,
            }
        else:
            raise RuntimeError("Missing segment magnetic response specification.")

        (
            current_lower,
            current_upper,
            rise,
            fall,
            channels,
            current_fp,
        ) = _validate_current_limits(
            provider,
            current_bounds,
            maximum_rise_rate,
            maximum_fall_rate,
            param_dtype,
        )
        manifest, calibration = _resolve_magnetic_metadata(
            provider, source_manifest_id, calibration_id
        )
        power_tolerance_ = positive_finite_float(power_tolerance, "power_tolerance")

        self.provider = provider
        self.segment_dipoles_material = dipoles_arr
        self.segment_response = segment_response
        self.dipole_dipole = dipole_dipole
        self.current_lower = current_lower
        self.current_upper = current_upper
        self.maximum_rise_rate = rise
        self.maximum_fall_rate = fall
        self.channel_count = channels
        self.source_manifest_id = manifest
        self.calibration_id = calibration
        self.power_tolerance = power_tolerance_
        self.excluded_capabilities = _MAGNETIC_EXCLUSIONS
        self.plan_id = canonical_fingerprint(
            {
                "kind": "magnetic-rod-actuation-plan",
                "provider_id": provider.provider_id,
                "segment_response": response_fp,
                "dipole_dipole": (
                    None if dipole_dipole is None else dipole_dipole.plan_id
                ),
                "current_limits": current_fp,
                "source_manifest": manifest,
                "calibration": calibration,
                "units": "A,T,T/m,A*m^2,N,N*m,W",
                "exclusions": self.excluded_capabilities,
            }
        )

    def prepare(
        self,
        target: PreparedRod | PreparedReducedRod | PreparedFloatingReducedRod,
        /,
    ) -> PreparedMagneticRodActuation:
        return PreparedMagneticRodActuation(self, target)


def _unpack_rod_target(
    target: PreparedRod | PreparedReducedRod | PreparedFloatingReducedRod, /
) -> tuple[PreparedRod, np.dtype, MagneticRodTargetKind, str, str | None]:
    if isinstance(target, PreparedRod):
        return (
            target,
            np.dtype(target.plan.rest_positions.dtype),
            "native",
            target.effort_space.space_id,
            None,
        )
    if isinstance(target, PreparedReducedRod):
        return (
            target.rod,
            target.coefficient_space.dtype,
            "reduced",
            target.native_effort_space.space_id,
            target.reduced_effort_space.space_id,
        )
    if isinstance(target, PreparedFloatingReducedRod):
        return (
            target.reduction.rod,
            target.reduction.coefficient_space.dtype,
            "floating",
            target.reduction.native_effort_space.space_id,
            target.effort_space.space_id,
        )
    raise TypeError(
        "target must be PreparedRod, PreparedReducedRod, or PreparedFloatingReducedRod."
    )


class _MagneticLoadBundle(NamedTuple):
    field_sample: MagneticFieldSample
    wrench_eval: MagneticWrenchEvaluation
    dd_eval: DipoleDipoleEvaluation | None
    field: Array
    gradient: Array
    dipoles_world: Array
    segment_forces: Array
    torques_world: Array
    stored_energy: Array


class _ActuationTransitionBundle(NamedTuple):
    candidate_state: MagneticActuationState
    raw_actuation: MagneticActuationState
    requested_rate: Array | None
    applied_rate: Array | None
    source_margin: Array
    candidate_margin: Array
    saturated: Array
    transition_valid: Array


def _quaternion_body_rate(orientations: Array, omega_body: Array, /) -> Array:
    """Compute scalar-first quaternion time derivative ``dq/dt = 0.5 * q * (0, omega_body)``."""
    w = orientations[:, 0]
    x = orientations[:, 1]
    y = orientations[:, 2]
    z = orientations[:, 3]
    ox = omega_body[:, 0]
    oy = omega_body[:, 1]
    oz = omega_body[:, 2]
    half = jnp.asarray(0.5, dtype=orientations.dtype)
    return half * jnp.stack(
        (
            -(x * ox + y * oy + z * oz),
            w * ox + y * oz - z * oy,
            w * oy + z * ox - x * oz,
            w * oz + x * oy - y * ox,
        ),
        axis=-1,
    )


@final
class PreparedMagneticRodActuation(StrictModule, NonTrainableState):
    """Prepared magnetic rod actuation bound to a native, reduced, or floating rod."""

    plan: MagneticRodActuationPlan
    target: PreparedRod | PreparedReducedRod | PreparedFloatingReducedRod
    rod: PreparedRod
    target_kind: MagneticRodTargetKind = eqx.field(static=True)
    actuation_id: str = eqx.field(static=True)
    provenance_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: MagneticRodActuationPlan,
        target: PreparedRod | PreparedReducedRod | PreparedFloatingReducedRod,
        /,
    ) -> None:
        rod, rod_dtype, target_kind, native_effort_id, reduced_effort_id = (
            _unpack_rod_target(target)
        )
        if rod.plan.dimension != 3:
            raise ValueError("Magnetic rod actuation supports spatial 3-D rods only.")
        if plan.segment_dipoles_material is not None:
            if plan.segment_dipoles_material.shape != (rod.plan.segment_count, 3):
                raise ValueError("There must be one material dipole per rod segment.")
            if np.dtype(plan.segment_dipoles_material.dtype) != rod_dtype:
                raise TypeError("Magnetic segment dipole dtype must match the rod dtype.")
        provenance = canonical_fingerprint(
            {
                "kind": "magnetic-rod-actuation-provenance",
                "plan": plan.plan_id,
                "target": target.prepared_id,
                "target_kind": target_kind,
                "native_effort_space": native_effort_id,
                "reduced_effort_space": reduced_effort_id,
                "provider": plan.provider.provider_id,
                "source_manifest": plan.source_manifest_id,
                "calibration": plan.calibration_id,
                "exclusions": plan.excluded_capabilities,
            }
        )
        self.plan = plan
        self.target = target
        self.rod = rod
        self.target_kind = target_kind
        self.provenance_id = provenance
        self.actuation_id = canonical_fingerprint(
            {"kind": "prepared-magnetic-rod-actuation", "provenance": provenance}
        )

    @property
    def _rod_dtype(self) -> np.dtype:
        return np.dtype(self.rod.plan.rest_positions.dtype)

    def initialize_state(
        self, currents: ArrayLike | None = None, /
    ) -> MagneticCurrentState:
        if self.plan.channel_count is None:
            raise ValueError(
                "initialize_state requires a current-driven magnetic actuation plan."
            )
        value = (
            jnp.zeros((self.plan.channel_count,), dtype=self._rod_dtype)
            if currents is None
            else currents
        )
        state = MagneticCurrentState(value)
        self._validate_currents(state.currents, "currents")
        return state

    def _validate_currents(self, currents: Array, owner: str) -> None:
        if self.plan.channel_count is None:
            raise ValueError("Plan does not define current channels.")
        if currents.shape != (self.plan.channel_count,):
            raise ValueError(f"{owner} must have shape ({self.plan.channel_count},).")
        if np.dtype(currents.dtype) != self._rod_dtype:
            raise TypeError(f"{owner} must match the rod dtype.")

    @checked
    def direct_load(
        self,
        evaluation: MagneticActuationEvaluation,
        /,
        *,
        power_channel: str = "magnetic",
    ) -> ReducedRodDirectLoad | FloatingReducedRodDirectLoad:
        """Convert a magnetic actuation evaluation into a reduced or floating direct load."""
        if evaluation.actuation_id != self.actuation_id:
            raise ValueError(
                "MagneticActuationEvaluation belongs to a different prepared actuation."
            )
        if evaluation.reduced_effort is None:
            raise ValueError(
                "direct_load is only defined for reduced and floating reduced rod targets."
            )
        if isinstance(self.target, PreparedReducedRod):
            return ReducedRodDirectLoad(
                evaluation.reduced_effort,
                source_id=self.actuation_id,
                power_channel=power_channel,
            )
        if isinstance(self.target, PreparedFloatingReducedRod):
            return FloatingReducedRodDirectLoad(
                evaluation.reduced_effort,
                source_id=self.actuation_id,
                power_channel=power_channel,
            )
        raise ValueError(
            "direct_load is only defined for reduced and floating reduced rod targets."
        )

    def _resolve_actuation(
        self,
        actuation_state: MagneticActuationState,
        command: MagneticCurrentCommand | None,
        time_step: ArrayLike | None,
        dtype: np.dtype,
        /,
    ) -> tuple[
        MagneticActuationState,
        MagneticActuationState,
        Array | None,
        Array | None,
        Array,
        Array,
        Array,
        Array,
    ]:
        inf_margin = jnp.asarray(jnp.inf, dtype=dtype)
        if command is not None:
            if not isinstance(actuation_state, MagneticCurrentState):
                raise TypeError(
                    "Current-commanded magnetic actuation requires a MagneticCurrentState."
                )
            if (
                self.plan.current_lower is None
                or self.plan.current_upper is None
                or self.plan.maximum_rise_rate is None
                or self.plan.maximum_fall_rate is None
            ):
                raise ValueError(
                    "MagneticCurrentCommand requires current_bounds and slew limits on the plan."
                )
            if time_step is None:
                raise ValueError("time_step is required when command is provided.")
            self._validate_currents(actuation_state.currents, "currents")
            self._validate_currents(command.target_currents, "target_currents")
            step = jnp.asarray(time_step, dtype=dtype)
            if step.shape != ():
                raise ValueError("time_step must be scalar.")
            transition = _transition(
                actuation_state.currents,
                command.target_currents,
                self.plan.current_lower.astype(dtype),
                self.plan.current_upper.astype(dtype),
                self.plan.maximum_rise_rate.astype(dtype),
                self.plan.maximum_fall_rate.astype(dtype),
                step,
            )
            currents = transition[0]
            return (
                MagneticCurrentState(currents),
                currents,
                transition[1],
                transition[2],
                transition[3],
                transition[4],
                transition[5],
                transition[6],
            )
        if isinstance(actuation_state, MagneticCurrentState):
            if self.plan.channel_count is not None:
                self._validate_currents(actuation_state.currents, "currents")
            currents = actuation_state.currents
            if (
                self.plan.current_lower is not None
                and self.plan.current_upper is not None
            ):
                margin = jnp.min(
                    jnp.minimum(
                        currents - self.plan.current_lower.astype(dtype),
                        self.plan.current_upper.astype(dtype) - currents,
                    )
                )
                valid = jnp.all(jnp.isfinite(currents)) & (
                    margin >= jnp.asarray(0.0, dtype=dtype)
                )
            else:
                margin = inf_margin
                valid = jnp.all(jnp.isfinite(currents))
            zeros = jnp.zeros_like(currents)
            return (
                actuation_state,
                currents,
                zeros,
                zeros,
                margin,
                margin,
                jnp.asarray(False, dtype=jnp.bool_),
                valid,
            )
        return (
            actuation_state,
            actuation_state,
            None,
            None,
            inf_margin,
            inf_margin,
            jnp.asarray(False, dtype=jnp.bool_),
            jnp.asarray(True, dtype=jnp.bool_),
        )

    def _extract_rod_kinematics(
        self,
        rod_state: RodState | ReducedRodState | FloatingReducedRodState,
        /,
    ) -> tuple[Array, Array, tuple[Array, Array]]:
        if isinstance(self.target, PreparedRod):
            if not isinstance(rod_state, RodState):
                raise TypeError("PreparedRod target requires a RodState.")
            native = rod_state
        elif isinstance(self.target, PreparedReducedRod):
            if not isinstance(rod_state, ReducedRodState):
                raise TypeError("PreparedReducedRod target requires a ReducedRodState.")
            self.target.validate_state(rod_state)
            native = self.target.lift(rod_state)
        elif isinstance(self.target, PreparedFloatingReducedRod):
            if not isinstance(rod_state, FloatingReducedRodState):
                raise TypeError(
                    "PreparedFloatingReducedRod target requires a FloatingReducedRodState."
                )
            self.target.validate_state(rod_state)
            native = self.target.lift(rod_state)
        else:
            assert_never(self.target)
        positions, orientations = self.rod.configuration_from_state(native)
        native_velocity = self.rod.velocity_from_state(native)
        return positions, orientations, native_velocity

    def _evaluate_wrenches(
        self,
        centers: Array,
        orientations: Array,
        field_sample: MagneticFieldSample,
        raw_actuation: MagneticActuationState,
        /,
    ) -> tuple[MagneticWrenchEvaluation, DipoleDipoleEvaluation | None]:
        source_pos = self.plan.provider.source_positions(raw_actuation)
        if self.plan.segment_dipoles_material is not None:
            wrench_eval = _evaluate_permanent_segments(
                self.plan.segment_dipoles_material,
                orientations,
                centers,
                field_sample,
                source_pos,
            )
        elif self.plan.segment_response is not None:
            wrench_eval = self.plan.segment_response.evaluate(
                orientations,
                field_sample,
                body_position_m=centers,
                source_position_m=source_pos,
            )
        else:
            raise RuntimeError(
                "Missing segment response model on MagneticRodActuationPlan."
            )
        dd_eval: DipoleDipoleEvaluation | None = None
        if self.plan.dipole_dipole is not None:
            dd_eval = self.plan.dipole_dipole.evaluate(
                centers, wrench_eval.moment_world_a_m2
            )
        return wrench_eval, dd_eval

    def _stored_energy_at(
        self,
        centers: Array,
        orientations: Array,
        raw_actuation: MagneticActuationState,
        time_arr: Array,
        dtype: np.dtype,
        /,
    ) -> Array:
        field_sample = self.plan.provider.evaluate(centers, raw_actuation, time_arr)
        wrench_eval, dd_eval = self._evaluate_wrenches(
            centers, orientations, field_sample, raw_actuation
        )
        energy = jnp.sum(wrench_eval.zeeman_energy_j.astype(dtype))
        if dd_eval is not None:
            energy = energy + dd_eval.energy_j.astype(dtype)
        return energy

    def _compute_stored_power(
        self,
        centers: Array,
        orientations: Array,
        segment_vel: Array,
        omega_body: Array,
        raw_actuation: MagneticActuationState,
        applied_rate: Array | None,
        time_arr: Array,
        dtype: np.dtype,
        /,
    ) -> Array:
        quat_rate = _quaternion_body_rate(orientations, omega_body)
        one_t = jnp.asarray(1.0, dtype=dtype)
        if applied_rate is not None:
            _, stored_power = jax.jvp(
                lambda c, q, act, t: self._stored_energy_at(c, q, act, t, dtype),
                (centers, orientations, raw_actuation, time_arr),
                (segment_vel, quat_rate, applied_rate, one_t),
            )
        else:
            _, stored_power = jax.jvp(
                lambda c, q, t: self._stored_energy_at(c, q, raw_actuation, t, dtype),
                (centers, orientations, time_arr),
                (segment_vel, quat_rate, one_t),
            )
        return stored_power

    def _compute_source_power(
        self,
        centers: Array,
        dipoles_world: Array,
        raw_actuation: MagneticActuationState,
        applied_rate: Array | None,
        time_arr: Array,
        dtype: np.dtype,
        /,
    ) -> Array:
        one_t = jnp.asarray(1.0, dtype=dtype)
        if applied_rate is not None:
            _, db_dt = jax.jvp(
                lambda cur, t: self.plan.provider.evaluate(
                    centers, cur, t
                ).field_t.astype(dtype),
                (raw_actuation, time_arr),
                (applied_rate, one_t),
            )
        else:
            _, db_dt = jax.jvp(
                lambda t: self.plan.provider.evaluate(
                    centers, raw_actuation, t
                ).field_t.astype(dtype),
                (time_arr,),
                (one_t,),
            )
        return -jnp.sum(dipoles_world * db_dt)

    def _pullback_and_power(
        self,
        rod_state: RodState | ReducedRodState | FloatingReducedRodState,
        native_velocity: tuple[Array, Array],
        forces: Array,
        moments: Array,
        mechanical_power: Array,
        /,
    ) -> tuple[
        tuple[Array, Array],
        Array | None,
        Array,
        Array | None,
        Array,
        Array | None,
    ]:
        if isinstance(self.target, PreparedRod):
            native_effort = self.target.effort_space.validate((forces, moments))
            native_power = self.target.effort_space.pair(
                native_effort, native_velocity
            ).real
            return (
                native_effort,
                None,
                native_power,
                None,
                native_power - mechanical_power,
                None,
            )
        if isinstance(self.target, PreparedReducedRod):
            if not isinstance(rod_state, ReducedRodState):
                raise TypeError("PreparedReducedRod target requires a ReducedRodState.")
            native_effort = self.target.native_effort_space.validate((forces, moments))
            reduced_effort = self.target.lift_effort_pullback_operator(
                rod_state.coefficients
            ).mv(native_effort)
            native_power = self.target.native_effort_space.pair(
                native_effort, native_velocity
            ).real
            reduced_power = self.target.reduced_effort_space.pair(
                reduced_effort, rod_state.coefficient_velocities
            ).real
            return (
                native_effort,
                reduced_effort,
                native_power,
                reduced_power,
                native_power - mechanical_power,
                reduced_power - mechanical_power,
            )
        if isinstance(self.target, PreparedFloatingReducedRod):
            if not isinstance(rod_state, FloatingReducedRodState):
                raise TypeError(
                    "PreparedFloatingReducedRod target requires a FloatingReducedRodState."
                )
            native_effort = self.target.reduction.native_effort_space.validate(
                (forces, moments)
            )
            reduced_effort = self.target.effort_pullback_operator(rod_state).mv(
                native_effort
            )
            native_power = self.target.reduction.native_effort_space.pair(
                native_effort, native_velocity
            ).real
            reduced_power = self.target.effort_space.pair(
                reduced_effort, rod_state.velocity
            ).real
            return (
                native_effort,
                reduced_effort,
                native_power,
                reduced_power,
                native_power - mechanical_power,
                reduced_power - mechanical_power,
            )
        assert_never(self.target)

    def _accumulate_native_efforts_and_power(
        self,
        positions: Array,
        frames: Array,
        native_velocity: tuple[Array, Array],
        segment_forces: Array,
        torques_world: Array,
        dtype: np.dtype,
        /,
    ) -> tuple[Array, Array, Array, Array]:
        topology = self.rod.plan.segment_node_ids
        half = jnp.asarray(0.5, dtype=dtype)
        forces = jnp.zeros_like(positions)
        forces = forces.at[topology[:, 0]].add(half * segment_forces)
        forces = forces.at[topology[:, 1]].add(half * segment_forces)
        moments = ein.contract(
            "sji,sj->si",
            frames,
            torques_world,
            use_blas=False,
            precision=_MAGNETIC_PRECISION,
        )
        segment_vel = half * (
            native_velocity[0][topology[:, 0]] + native_velocity[0][topology[:, 1]]
        )
        segment_omega_world = ein.contract(
            "sij,sj->si",
            frames,
            native_velocity[1],
            use_blas=False,
            precision=_MAGNETIC_PRECISION,
        )
        mechanical_power = jnp.sum(segment_forces * segment_vel) + jnp.sum(
            torques_world * segment_omega_world
        )
        return forces, moments, segment_vel, mechanical_power

    def _evaluate_magnetic_status(
        self,
        field_sample: MagneticFieldSample,
        wrench_eval: MagneticWrenchEvaluation,
        dd_eval: DipoleDipoleEvaluation | None,
        transition_valid: Array,
        finite_leaves: tuple[Array | None, ...],
        power_terms: tuple[Array, Array, Array, Array],
        virtual_work: tuple[Array, Array, Array | None, Array | None],
        dtype: np.dtype,
        /,
    ) -> tuple[Array, Array, Array, Array]:
        stored_power, source_power, mechanical_power, power_residual = power_terms
        native_power, native_residual, reduced_power, reduced_residual = virtual_work
        position_margin = jnp.min(field_sample.admissibility.margin.astype(dtype))
        zero_u32 = jnp.asarray(0, dtype=jnp.uint32)
        field_ok = (
            jnp.all(field_sample.status_bits == zero_u32)
            & jnp.all(wrench_eval.admissibility.reason_bits == zero_u32)
            & jnp.all(wrench_eval.converged)
        )
        if dd_eval is not None:
            position_margin = jnp.minimum(
                position_margin, jnp.min(dd_eval.admissibility.margin.astype(dtype))
            )
            field_ok = field_ok & jnp.all(dd_eval.status_bits == zero_u32)
        present_leaves = tuple(leaf for leaf in finite_leaves if leaf is not None)
        finite = _all_finite(*present_leaves)
        within_domain = (
            transition_valid
            & field_ok
            & (position_margin >= jnp.asarray(0.0, dtype=dtype))
        )
        balanced = _power_balanced(
            power_residual,
            stored_power,
            source_power,
            mechanical_power,
            tolerance=self.plan.power_tolerance,
        ) & _power_balanced(
            native_residual,
            native_power,
            mechanical_power,
            tolerance=self.plan.power_tolerance,
        )
        if reduced_residual is not None and reduced_power is not None:
            balanced = balanced & _power_balanced(
                reduced_residual,
                reduced_power,
                mechanical_power,
                tolerance=self.plan.power_tolerance,
            )
        return position_margin, finite, within_domain, balanced

    def _evaluate_field_and_loads(
        self,
        centers: Array,
        orientations: Array,
        raw_actuation: MagneticActuationState,
        time_arr: Array,
        dtype: np.dtype,
        /,
    ) -> _MagneticLoadBundle:
        field_sample = self.plan.provider.evaluate(centers, raw_actuation, time_arr)
        wrench_eval, dd_eval = self._evaluate_wrenches(
            centers, orientations, field_sample, raw_actuation
        )
        field = field_sample.field_t.astype(dtype)
        gradient = field_sample.gradient_t_per_m.astype(dtype)
        dipoles_world = wrench_eval.moment_world_a_m2.astype(dtype)
        segment_forces = wrench_eval.force_n.astype(dtype)
        torques_world = wrench_eval.torque_nm.astype(dtype)
        stored_energy = jnp.sum(wrench_eval.zeeman_energy_j.astype(dtype))
        if dd_eval is not None:
            segment_forces = segment_forces + dd_eval.forces_n.astype(dtype)
            torques_world = torques_world + dd_eval.torques_nm.astype(dtype)
            stored_energy = stored_energy + dd_eval.energy_j.astype(dtype)
        return _MagneticLoadBundle(
            field_sample,
            wrench_eval,
            dd_eval,
            field,
            gradient,
            dipoles_world,
            segment_forces,
            torques_world,
            stored_energy,
        )

    def _assemble_evaluation(
        self,
        act: _ActuationTransitionBundle,
        centers: Array,
        loads: _MagneticLoadBundle,
        efforts: tuple[Array, Array, Array | None],
        powers: tuple[Array, Array, Array, Array],
        virtual_work: tuple[Array, Array, Array | None, Array | None],
        dtype: np.dtype,
        /,
    ) -> MagneticActuationEvaluation:
        forces, moments, reduced_effort = efforts
        stored_power, source_power, mechanical_power, power_residual = powers
        native_power, native_residual, reduced_power, reduced_residual = virtual_work
        leaves = (
            centers,
            loads.dipoles_world,
            loads.field,
            loads.gradient,
            loads.segment_forces,
            loads.torques_world,
            forces,
            moments,
            loads.stored_energy,
            stored_power,
            source_power,
            mechanical_power,
            native_power,
            power_residual,
            native_residual,
            act.requested_rate,
            act.applied_rate,
            reduced_effort,
            reduced_power,
            reduced_residual,
        )
        position_margin, finite, within_domain, balanced = self._evaluate_magnetic_status(
            loads.field_sample,
            loads.wrench_eval,
            loads.dd_eval,
            act.transition_valid,
            leaves,
            powers,
            virtual_work,
            dtype,
        )
        return MagneticActuationEvaluation(
            candidate_state=act.candidate_state,
            requested_current_rate=act.requested_rate,
            applied_current_rate=act.applied_rate,
            segment_centers=centers,
            segment_moments_world=loads.dipoles_world,
            magnetic_field=loads.field,
            magnetic_gradient=loads.gradient,
            field_sample=loads.field_sample,
            dipole_dipole_evaluation=loads.dd_eval,
            segment_forces_world=loads.segment_forces,
            segment_torques_world=loads.torques_world,
            native_forces=forces,
            native_moments=moments,
            reduced_effort=reduced_effort,
            stored_energy=loads.stored_energy,
            stored_power=stored_power,
            source_power=source_power,
            mechanical_power=mechanical_power,
            native_mechanical_power=native_power,
            reduced_mechanical_power=reduced_power,
            power_residual=power_residual,
            native_virtual_work_residual=native_residual,
            reduced_virtual_work_residual=reduced_residual,
            source_margin=act.source_margin,
            candidate_margin=act.candidate_margin,
            position_margin=position_margin,
            saturated=act.saturated,
            finite=finite,
            within_domain=within_domain,
            power_balanced=balanced,
            valid=finite & within_domain & balanced,
            electrical_power_available=False,
            actuation_id=self.actuation_id,
            provenance_id=self.provenance_id,
        )

    @checked
    def evaluate(
        self,
        rod_state: RodState | ReducedRodState | FloatingReducedRodState,
        actuation_state: MagneticActuationState = None,
        command: MagneticCurrentCommand | None = None,
        time_step: ArrayLike | None = None,
        /,
        *,
        time_s: ArrayLike = 0.0,
    ) -> MagneticActuationEvaluation:
        dtype = self._rod_dtype
        time_arr = jnp.asarray(time_s, dtype=dtype)
        if time_arr.shape != ():
            raise ValueError("time_s must be scalar.")
        act = _ActuationTransitionBundle(
            *self._resolve_actuation(actuation_state, command, time_step, dtype)
        )
        positions, orientations, native_velocity = self._extract_rod_kinematics(rod_state)
        frames = _rotation_matrices(orientations, 3)
        topology = self.rod.plan.segment_node_ids
        half = jnp.asarray(0.5, dtype=dtype)
        centers = half * (positions[topology[:, 0]] + positions[topology[:, 1]])
        loads = self._evaluate_field_and_loads(
            centers, orientations, act.raw_actuation, time_arr, dtype
        )
        forces, moments, segment_vel, mechanical_power = (
            self._accumulate_native_efforts_and_power(
                positions,
                frames,
                native_velocity,
                loads.segment_forces,
                loads.torques_world,
                dtype,
            )
        )
        (
            _,
            reduced_effort,
            native_power,
            reduced_power,
            native_residual,
            reduced_residual,
        ) = self._pullback_and_power(
            rod_state, native_velocity, forces, moments, mechanical_power
        )
        source_power = self._compute_source_power(
            centers,
            loads.dipoles_world,
            act.raw_actuation,
            act.applied_rate,
            time_arr,
            dtype,
        )
        stored_power = self._compute_stored_power(
            centers,
            orientations,
            segment_vel,
            native_velocity[1],
            act.raw_actuation,
            act.applied_rate,
            time_arr,
            dtype,
        )
        power_residual = stored_power + mechanical_power - source_power
        return self._assemble_evaluation(
            act,
            centers,
            loads,
            (forces, moments, reduced_effort),
            (stored_power, source_power, mechanical_power, power_residual),
            (native_power, native_residual, reduced_power, reduced_residual),
            dtype,
        )


__all__ = [
    "IntrinsicStrainActuationPlan",
    "IntrinsicStrainActuationState",
    "IntrinsicStrainCandidate",
    "IntrinsicStrainCommand",
    "IntrinsicStrainEvaluation",
    "MagneticActuationEvaluation",
    "MagneticCurrentCommand",
    "MagneticCurrentState",
    "MagneticRodActuationPlan",
    "MagneticRodTargetKind",
    "PreparedIntrinsicStrainActuation",
    "PreparedMagneticRodActuation",
    "PreparedReducedTubeChamber",
    "PreparedRegulatedReducedTubePressureActuation",
    "PreparedSealedReducedTubePressureActuation",
    "PreparedVariableStiffnessActuation",
    "ReducedTubeChamberPlan",
    "RegulatedReducedTubePressurePlan",
    "RegulatedTubePressureCommand",
    "RegulatedTubePressureEvaluation",
    "RegulatedTubePressureState",
    "RodTubeStation",
    "SealedReducedTubePressurePlan",
    "SealedTubePressureEvaluation",
    "SealedTubePressureState",
    "VariableStiffnessActuationPlan",
    "VariableStiffnessCandidate",
    "VariableStiffnessCommand",
    "VariableStiffnessEvaluation",
    "VariableStiffnessState",
    "combine_rod_constitutive_controls",
]
