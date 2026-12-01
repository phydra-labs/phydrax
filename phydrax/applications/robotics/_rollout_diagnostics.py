#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Offline and diagnostic rollout health probes for native articulated robotics.

This module inspects model rest-pose conditioning, multi-step rollout evidence
(acceptance rates, status histograms, capacity utilization, penetration over
characteristic half-extents, travel-over-margin, energy ledger drift, velocity
bursts, frozen frames, and grasp-hold SE(3) relative slip), and empirical
timestep-refinement convergence.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, assert_never, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...discretization.particle._reduced_articulation import (
    PreparedReducedArticulation,
)
from ...dynamics._plant import (
    PlantParameters,
    PlantRuntimeState,
    PlantStepContext,
    PlantStepResult,
)
from ...typing import checked
from ..contact._articulated_step import (
    ArticulatedContactSource,
    ArticulatedContactStepPolicy,
    ArticulatedContactStepResult,
)
from ..contact._tgs_step import (
    PreparedTGSArticulatedStep,
    TemporalGaussSeidelPolicy,
    TGSArticulatedStepResult,
)
from ..contact._velocity_step import (
    VelocityArticulatedStepResult,
    VelocityLevelArticulatedStepPolicy,
)
from ._articulated_plant import (
    _tgs_admissibility,
    ArticulatedPlantState,
    ArticulatedPlantStepEvidence,
    ArticulatedPlantStepResult,
    PreparedArticulatedPlant,
)
from ._environment import RobotEnvironmentTransition


def _positive_float(value: float, name: str, /) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return number


def _nonnegative_float(value: float, name: str, /) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return number


@final
class RolloutHealthPolicy(StrictModule, NonTrainableState):
    """Explicit physical and numerical thresholds for rollout health diagnosis."""

    max_mass_ratio_warning: float = eqx.field(static=True)
    max_inertia_aspect_warning: float = eqx.field(static=True)
    capacity_utilization_warning: float = eqx.field(static=True)
    max_penetration_over_half_extent: float = eqx.field(static=True)
    max_travel_over_margin: float = eqx.field(static=True)
    max_velocity_burst_ratio: float = eqx.field(static=True)
    frozen_position_tolerance: float = eqx.field(static=True)
    grasp_position_slip_warning_m: float = eqx.field(static=True)
    grasp_rotation_slip_warning_rad: float = eqx.field(static=True)
    energy_surplus_warning_j: float = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        max_mass_ratio_warning: float = 100.0,
        max_inertia_aspect_warning: float = 100.0,
        capacity_utilization_warning: float = 0.85,
        max_penetration_over_half_extent: float = 0.05,
        max_travel_over_margin: float = 0.5,
        max_velocity_burst_ratio: float = 10.0,
        frozen_position_tolerance: float = 1.0e-12,
        grasp_position_slip_warning_m: float = 5.0e-3,
        grasp_rotation_slip_warning_rad: float = 5.0e-2,
        energy_surplus_warning_j: float = 1.0e-4,
    ) -> None:
        mass_ratio = _positive_float(max_mass_ratio_warning, "max_mass_ratio_warning")
        inertia_aspect = _positive_float(
            max_inertia_aspect_warning, "max_inertia_aspect_warning"
        )
        util = _positive_float(
            capacity_utilization_warning, "capacity_utilization_warning"
        )
        pen = _positive_float(
            max_penetration_over_half_extent, "max_penetration_over_half_extent"
        )
        travel = _positive_float(max_travel_over_margin, "max_travel_over_margin")
        burst = _positive_float(max_velocity_burst_ratio, "max_velocity_burst_ratio")
        frozen = _nonnegative_float(
            frozen_position_tolerance, "frozen_position_tolerance"
        )
        grasp_pos = _nonnegative_float(
            grasp_position_slip_warning_m, "grasp_position_slip_warning_m"
        )
        grasp_rot = _nonnegative_float(
            grasp_rotation_slip_warning_rad, "grasp_rotation_slip_warning_rad"
        )
        surplus = _nonnegative_float(energy_surplus_warning_j, "energy_surplus_warning_j")
        self.max_mass_ratio_warning = mass_ratio
        self.max_inertia_aspect_warning = inertia_aspect
        self.capacity_utilization_warning = util
        self.max_penetration_over_half_extent = pen
        self.max_travel_over_margin = travel
        self.max_velocity_burst_ratio = burst
        self.frozen_position_tolerance = frozen
        self.grasp_position_slip_warning_m = grasp_pos
        self.grasp_rotation_slip_warning_rad = grasp_rot
        self.energy_surplus_warning_j = surplus
        self.policy_id = canonical_fingerprint(
            {
                "kind": "rollout-health-policy",
                "mass_ratio": float(mass_ratio).hex(),
                "inertia_aspect": float(inertia_aspect).hex(),
                "capacity_utilization": float(util).hex(),
                "penetration_over_half_extent": float(pen).hex(),
                "travel_over_margin": float(travel).hex(),
                "velocity_burst_ratio": float(burst).hex(),
                "frozen_position_tolerance": float(frozen).hex(),
                "grasp_pos_slip": float(grasp_pos).hex(),
                "grasp_rot_slip": float(grasp_rot).hex(),
                "energy_surplus": float(surplus).hex(),
            }
        )


@final
class InitialModelHealthReport(StrictModule):
    """Rest-pose geometry, mass-conditioning, and initial capacity diagnostics."""

    minimum_contact_gap: Array
    minimum_stop_gap: Array
    mass_ratio: Array
    maximum_inertia_aspect: Array
    initial_admissible: Array
    initial_contact_utilization: Array
    healthy: Array
    warnings: tuple[str, ...] = eqx.field(static=True)
    plant_id: str = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)


@final
class RolloutHealthReport(StrictModule):
    """Aggregated physical, numerical, capacity, and stability diagnostics."""

    step_count: int = eqx.field(static=True)
    accepted_rate: Array
    rollback_rate: Array
    maximum_penetration: Array
    penetration_over_half_extent: Array
    travel_over_margin: Array
    maximum_capacity_utilization: Array
    maximum_momentum_residual_energy: Array
    cumulative_energy_surplus: Array
    cumulative_positive_contact_work: Array
    maximum_velocity_burst_ratio: Array
    maximum_grasp_position_slip_m: Array
    maximum_grasp_rotation_slip_rad: Array
    frozen_frame_detected: Array
    status_histogram: tuple[tuple[int, int], ...] = eqx.field(static=True)
    warnings: tuple[str, ...] = eqx.field(static=True)
    healthy: Array
    policy_id: str = eqx.field(static=True)


@final
class TimestepScalingReport(StrictModule):
    """Empirical trajectory and energy-defect scaling across step refinements."""

    step_sizes: tuple[float, ...] = eqx.field(static=True)
    endpoint_configuration_errors: Array
    endpoint_velocity_errors: Array
    cumulative_energy_surpluses: Array
    all_successful: Array
    estimated_order: Array
    plant_id: str = eqx.field(static=True)


def _rotation_geodesic_angle(rotation: np.ndarray, /) -> float:
    trace_val = float(np.trace(rotation))
    cosine = max(-1.0, min(1.0, 0.5 * (trace_val - 1.0)))
    return float(math.acos(cosine))


def _se3_inverse(transform: np.ndarray, /) -> np.ndarray:
    rot_t = transform[:3, :3].T
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rot_t
    out[:3, 3] = -(rot_t @ transform[:3, 3])
    return out


def _relative_se3_error(
    initial_left: np.ndarray,
    initial_right: np.ndarray,
    current_left: np.ndarray,
    current_right: np.ndarray,
    /,
) -> tuple[float, float]:
    rel_init = _se3_inverse(initial_left) @ initial_right
    rel_curr = _se3_inverse(current_left) @ current_right
    delta = _se3_inverse(rel_init) @ rel_curr
    pos_err = float(np.linalg.norm(delta[:3, 3]))
    rot_err = _rotation_geodesic_angle(delta[:3, :3])
    return pos_err, rot_err


def _body_conditioning(plant: PreparedArticulatedPlant, /) -> tuple[float, float]:
    bodies = plant.model.articulation.graph.bodies
    active = np.asarray(bodies.particles.active_mask, dtype=np.bool_)
    mobile = active & ~np.asarray(bodies.fixed_mask, dtype=np.bool_)
    selected = mobile if np.any(mobile) else active
    masses = np.asarray(bodies.mass_properties.masses, dtype=np.float64)[selected]
    inertias = np.asarray(bodies.mass_properties.inertia_com, dtype=np.float64)[selected]
    if masses.size == 0:
        return 1.0, 1.0
    min_mass = float(np.min(masses))
    max_mass = float(np.max(masses))
    mass_ratio = max_mass / min_mass if min_mass > 0.0 else math.inf
    max_aspect = 1.0
    for tensor in inertias:
        eigvals = np.linalg.eigvalsh(0.5 * (tensor + tensor.T))
        lam_min = float(np.min(eigvals))
        lam_max = float(np.max(eigvals))
        aspect = lam_max / lam_min if lam_min > 0.0 else math.inf
        max_aspect = max(max_aspect, aspect)
    return mass_ratio, max_aspect


def _resolve_initial_payload(
    plant: PreparedArticulatedPlant,
    initial_state: PlantRuntimeState | ArticulatedPlantState | None,
    /,
) -> ArticulatedPlantState:
    if initial_state is None:
        return plant.initial_state
    if isinstance(initial_state, PlantRuntimeState):
        if not isinstance(initial_state.payload, ArticulatedPlantState):
            raise TypeError("initial_state payload must be ArticulatedPlantState.")
        return initial_state.payload
    return initial_state


def _evaluate_initial_admissibility(
    plant: PreparedArticulatedPlant,
    payload: ArticulatedPlantState,
    /,
) -> tuple[float, float, bool, float]:
    def eval_single(
        mechanics: ArticulatedContactSource,
    ) -> tuple[Array, Array, Array, Array]:
        if isinstance(plant.contact_step, PreparedTGSArticulatedStep):
            adm = _tgs_admissibility(plant.contact_step, mechanics)
        else:
            adm = plant.contact_step.admissibility(mechanics)
        util = (
            jnp.asarray(0.0, dtype=adm.minimum_contact_gap.dtype)
            if adm.epoch is None
            else adm.epoch.watermarks.maximum_utilization
        )
        return adm.minimum_contact_gap, adm.minimum_stop_gap, adm.successful, util

    case_shape = payload.configuration.shape[:-1]
    if case_shape == ():
        c_gap, s_gap, ok_flag, util_val = eval_single(payload.mechanics)
        return (
            float(np.asarray(c_gap)),
            float(np.asarray(s_gap)),
            bool(np.asarray(ok_flag)),
            float(np.asarray(util_val)),
        )
    count = math.prod(case_shape)
    if count == 0:
        raise ValueError("initial_state batch must contain at least one case.")
    ndim = len(case_shape)
    flat_mechanics = jax.tree.map(
        lambda leaf: jnp.reshape(leaf, (count,) + jnp.shape(leaf)[ndim:]),
        payload.mechanics,
    )
    c_gaps, s_gaps, ok_flags, utils = jax.vmap(eval_single)(flat_mechanics)
    return (
        float(np.min(np.asarray(c_gaps, dtype=np.float64))),
        float(np.min(np.asarray(s_gaps, dtype=np.float64))),
        bool(np.all(np.asarray(ok_flags, dtype=np.bool_))),
        float(np.max(np.asarray(utils, dtype=np.float64))),
    )


def _initial_gap_tolerance(plant: PreparedArticulatedPlant, /) -> float:
    match plant.plan.step_policy:
        case ArticulatedContactStepPolicy() as certified_policy:
            return float(np.asarray(certified_policy.certificate.contact_gap_tolerance))
        case VelocityLevelArticulatedStepPolicy() as velocity_policy:
            return float(velocity_policy.distance_tolerance)
        case TemporalGaussSeidelPolicy() as tgs_policy:
            return float(tgs_policy.distance_tolerance)
        case unknown:
            assert_never(unknown)


def _collect_initial_health_warnings(
    plant: PreparedArticulatedPlant,
    policy: RolloutHealthPolicy,
    *,
    admissible: bool,
    min_contact_gap: float,
    min_stop_gap: float,
    mass_ratio: float,
    inertia_aspect: float,
    utilization: float,
) -> tuple[str, ...]:
    warnings: list[str] = []
    if not admissible:
        warnings.append("initial-configuration-inadmissible")
    gap_tolerance = _initial_gap_tolerance(plant)
    if math.isfinite(min_contact_gap) and min_contact_gap < -gap_tolerance:
        warnings.append("initial-rest-pose-self-overlap")
    if math.isfinite(min_stop_gap) and min_stop_gap < 0.0:
        warnings.append("initial-joint-limit-violation")
    if mass_ratio > policy.max_mass_ratio_warning:
        warnings.append("extreme-body-mass-ratio")
    if inertia_aspect > policy.max_inertia_aspect_warning:
        warnings.append("extreme-inertia-aspect-ratio")
    if utilization >= policy.capacity_utilization_warning:
        warnings.append("high-initial-capacity-utilization")
    return tuple(warnings)


@checked
def diagnose_initial_model_health(
    plant: PreparedArticulatedPlant,
    initial_state: PlantRuntimeState | ArticulatedPlantState | None = None,
    /,
    *,
    policy: RolloutHealthPolicy | None = None,
) -> InitialModelHealthReport:
    """Inspect rest-pose overlap, inertia/mass conditioning, and capacity headroom."""
    policy_ = RolloutHealthPolicy() if policy is None else policy
    if not isinstance(policy_, RolloutHealthPolicy):
        raise TypeError("policy must be RolloutHealthPolicy or None.")
    payload = _resolve_initial_payload(plant, initial_state)
    min_contact_gap, min_stop_gap, admissible, utilization = (
        _evaluate_initial_admissibility(plant, payload)
    )
    mass_ratio, inertia_aspect = _body_conditioning(plant)
    warnings = _collect_initial_health_warnings(
        plant,
        policy_,
        admissible=admissible,
        min_contact_gap=min_contact_gap,
        min_stop_gap=min_stop_gap,
        mass_ratio=mass_ratio,
        inertia_aspect=inertia_aspect,
        utilization=utilization,
    )
    healthy = len(warnings) == 0
    return InitialModelHealthReport(
        minimum_contact_gap=jnp.asarray(min_contact_gap, dtype=jnp.float64),
        minimum_stop_gap=jnp.asarray(min_stop_gap, dtype=jnp.float64),
        mass_ratio=jnp.asarray(mass_ratio, dtype=jnp.float64),
        maximum_inertia_aspect=jnp.asarray(inertia_aspect, dtype=jnp.float64),
        initial_admissible=jnp.asarray(admissible, dtype=jnp.bool_),
        initial_contact_utilization=jnp.asarray(utilization, dtype=jnp.float64),
        healthy=jnp.asarray(healthy, dtype=jnp.bool_),
        warnings=warnings,
        plant_id=plant.plant_id,
        policy_id=policy_.policy_id,
    )


def _step_actuated(
    step: ArticulatedPlantStepResult,
    case_count: int,
    payload: ArticulatedPlantState | None = None,
    /,
) -> np.ndarray:
    if case_count == 0:
        return np.zeros((0,), dtype=np.bool_)
    if isinstance(step, ArticulatedContactStepResult):
        act = np.asarray(step.binding.actuation, dtype=np.float64).reshape(
            (case_count, -1)
        )
        grav = np.asarray(step.binding.gravity, dtype=np.float64).reshape(
            (case_count, -1)
        )
        return np.any(np.abs(act) > 0.0, axis=-1) | np.any(np.abs(grav) > 0.0, axis=-1)
    if payload is not None:
        cmd = np.asarray(payload.command, dtype=np.float64).reshape((case_count, -1))
        return np.any(np.abs(cmd) > 0.0, axis=-1)
    return np.zeros((case_count,), dtype=np.bool_)


def _append_env_transition_records(
    entry: RobotEnvironmentTransition,
    steps: list[ArticulatedPlantStepResult],
    accepted_flags: list[np.ndarray],
    status_codes: list[np.ndarray],
    configs: list[np.ndarray],
    vels: list[np.ndarray],
    frames: list[np.ndarray | None],
    actuated: list[np.ndarray],
    /,
) -> None:
    env_ok = np.asarray(entry.evidence.accepted, dtype=np.bool_).reshape(-1)
    mech_status = np.asarray(entry.evidence.mechanics_status, dtype=np.int32).reshape(-1)
    repeat_status = np.asarray(entry.evidence.repeat_status, dtype=np.int32)
    payload = entry.accepted_state.plant_state.payload
    for rep_idx, sub_ev in enumerate(entry.evidence.plant_evidence):
        if not isinstance(sub_ev, ArticulatedPlantStepEvidence):
            continue
        step = sub_ev.step
        steps.append(step)
        step_ok = np.asarray(step.successful, dtype=np.bool_).reshape(-1)
        step_status = np.asarray(step.status, dtype=np.int32).reshape(-1)
        rep_st = repeat_status[rep_idx].reshape(-1)
        env_fail_code = np.where(
            rep_st != 0,
            rep_st,
            np.where(mech_status != 0, mech_status, -1),
        )
        combined_ok = env_ok & step_ok
        accepted_flags.append(combined_ok)
        status_codes.append(
            np.where(
                combined_ok,
                step_status,
                np.where(step_status != 0, step_status, env_fail_code),
            )
        )
        configs.append(np.asarray(step.accepted.configuration, dtype=np.float64))
        vels.append(np.asarray(step.accepted.velocity, dtype=np.float64))
        case_count = combined_ok.size
        if isinstance(payload, ArticulatedPlantState):
            frames.append(np.asarray(payload.sensors.frame_transforms, dtype=np.float64))
            actuated.append(_step_actuated(step, case_count, payload))
        else:
            frames.append(None)
            actuated.append(_step_actuated(step, case_count))


def _extract_step_records(
    entries: Sequence[
        ArticulatedContactStepResult
        | VelocityArticulatedStepResult
        | TGSArticulatedStepResult
        | ArticulatedPlantStepEvidence
        | PlantStepResult
        | RobotEnvironmentTransition
    ],
    /,
) -> tuple[
    list[ArticulatedPlantStepResult],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray | None],
    list[np.ndarray],
]:
    steps: list[ArticulatedPlantStepResult] = []
    accepted_flags: list[np.ndarray] = []
    status_codes: list[np.ndarray] = []
    configs: list[np.ndarray] = []
    vels: list[np.ndarray] = []
    frames: list[np.ndarray | None] = []
    actuated: list[np.ndarray] = []
    for entry in entries:
        if isinstance(
            entry,
            (
                ArticulatedContactStepResult,
                VelocityArticulatedStepResult,
                TGSArticulatedStepResult,
            ),
        ):
            steps.append(entry)
            ok = np.asarray(entry.successful, dtype=np.bool_).reshape(-1)
            accepted_flags.append(ok)
            status_codes.append(np.asarray(entry.status, dtype=np.int32).reshape(-1))
            configs.append(np.asarray(entry.accepted.configuration, dtype=np.float64))
            vels.append(np.asarray(entry.accepted.velocity, dtype=np.float64))
            frames.append(None)
            actuated.append(_step_actuated(entry, ok.size))
        elif isinstance(entry, ArticulatedPlantStepEvidence):
            step = entry.step
            steps.append(step)
            ok = np.asarray(step.successful, dtype=np.bool_).reshape(-1)
            accepted_flags.append(ok)
            status_codes.append(np.asarray(step.status, dtype=np.int32).reshape(-1))
            configs.append(np.asarray(step.accepted.configuration, dtype=np.float64))
            vels.append(np.asarray(step.accepted.velocity, dtype=np.float64))
            frames.append(None)
            actuated.append(_step_actuated(step, ok.size))
        elif isinstance(entry, PlantStepResult):
            if not isinstance(entry.evidence, ArticulatedPlantStepEvidence):
                raise TypeError(
                    "PlantStepResult evidence must be ArticulatedPlantStepEvidence."
                )
            step = entry.evidence.step
            steps.append(step)
            plant_ok = np.asarray(entry.successful, dtype=np.bool_).reshape(-1)
            step_ok = np.asarray(step.successful, dtype=np.bool_).reshape(-1)
            accepted_flags.append(plant_ok & step_ok)
            plant_status = np.asarray(entry.status, dtype=np.int32).reshape(-1)
            step_status = np.asarray(step.status, dtype=np.int32).reshape(-1)
            status_codes.append(np.where(plant_ok, step_status, plant_status))
            payload = entry.accepted_state.payload
            if isinstance(payload, ArticulatedPlantState):
                configs.append(np.asarray(payload.configuration, dtype=np.float64))
                vels.append(np.asarray(payload.velocity, dtype=np.float64))
                frames.append(
                    np.asarray(payload.sensors.frame_transforms, dtype=np.float64)
                )
                actuated.append(_step_actuated(step, plant_ok.size, payload))
            else:
                configs.append(np.asarray(step.accepted.configuration, dtype=np.float64))
                vels.append(np.asarray(step.accepted.velocity, dtype=np.float64))
                frames.append(None)
                actuated.append(_step_actuated(step, plant_ok.size))
        elif isinstance(entry, RobotEnvironmentTransition):
            _append_env_transition_records(
                entry,
                steps,
                accepted_flags,
                status_codes,
                configs,
                vels,
                frames,
                actuated,
            )
        else:
            raise TypeError(
                "Rollout entries must be ArticulatedContactStepResult, "
                "VelocityArticulatedStepResult, TGSArticulatedStepResult, "
                "ArticulatedPlantStepEvidence, PlantStepResult, or "
                "RobotEnvironmentTransition."
            )
    return steps, accepted_flags, status_codes, configs, vels, frames, actuated


def _grasp_slip_metrics(
    frames: Sequence[np.ndarray | None],
    grasp_frame_pairs: Sequence[tuple[int, int]],
    /,
) -> tuple[float, float]:
    if not grasp_frame_pairs or len(frames) < 2 or frames[0] is None:
        return 0.0, 0.0
    init_raw = frames[0]
    if init_raw.ndim < 3 or init_raw.shape[-2:] != (4, 4):
        raise ValueError("Frame transforms must have trailing shape (frames, 4, 4).")
    n_frames = init_raw.shape[-3]
    initial = init_raw.reshape((-1, n_frames, 4, 4))
    max_pos = 0.0
    max_rot = 0.0
    for current_raw in frames[1:]:
        if current_raw is None:
            continue
        current = current_raw.reshape((-1, n_frames, 4, 4))
        for case_idx in range(initial.shape[0]):
            for left_idx, right_idx in grasp_frame_pairs:
                pos_err, rot_err = _relative_se3_error(
                    initial[case_idx, left_idx],
                    initial[case_idx, right_idx],
                    current[case_idx, left_idx],
                    current[case_idx, right_idx],
                )
                max_pos = max(max_pos, pos_err)
                max_rot = max(max_rot, rot_err)
    return max_pos, max_rot


def _collect_rollout_warnings(
    policy: RolloutHealthPolicy,
    *,
    rollback_rate: float,
    characteristic_half_extent: float | None,
    pen_ratio: float,
    activation_distance: float | None,
    travel_ratio: float,
    max_utilization: float,
    cum_surplus: float,
    max_burst: float,
    frozen_detected: bool,
    grasp_pos_slip: float,
    grasp_rot_slip: float,
) -> tuple[str, ...]:
    warnings: list[str] = []
    if rollback_rate > 0.0:
        warnings.append("step-rollbacks-detected")
    if (
        characteristic_half_extent is not None
        and pen_ratio > policy.max_penetration_over_half_extent
    ):
        warnings.append("excessive-penetration-depth")
    if activation_distance is not None and travel_ratio > policy.max_travel_over_margin:
        warnings.append("travel-exceeds-activation-margin")
    if max_utilization >= policy.capacity_utilization_warning:
        warnings.append("capacity-near-or-over-limit")
    if cum_surplus > policy.energy_surplus_warning_j:
        warnings.append("positive-energy-surplus")
    if max_burst > policy.max_velocity_burst_ratio:
        warnings.append("velocity-burst-detected")
    if frozen_detected:
        warnings.append("frozen-frames-detected")
    if grasp_pos_slip > policy.grasp_position_slip_warning_m:
        warnings.append("grasp-position-slip")
    if grasp_rot_slip > policy.grasp_rotation_slip_warning_rad:
        warnings.append("grasp-rotation-slip")
    return tuple(warnings)


def _velocity_and_freeze_metrics(
    configs: Sequence[np.ndarray],
    vels: Sequence[np.ndarray],
    actuated: Sequence[np.ndarray],
    frozen_tolerance: float,
    /,
) -> tuple[float, bool]:
    if len(vels) < 2:
        return 0.0, False
    nv = vels[0].shape[-1]
    nq = configs[0].shape[-1]
    batch_size = math.prod(vels[0].shape[:-1]) if vels[0].ndim > 1 else 1
    if batch_size == 0:
        return 0.0, False
    v_stack = np.stack([v.reshape((batch_size, nv)) for v in vels], axis=0)
    v_norms = np.linalg.norm(v_stack, axis=-1)
    scales = np.maximum(np.median(v_norms, axis=0), 1.0e-3)
    dv_norms = np.linalg.norm(v_stack[1:] - v_stack[:-1], axis=-1)
    max_burst = float(np.max(dv_norms / scales[None, :]))
    q_stack = np.stack([q.reshape((batch_size, nq)) for q in configs], axis=0)
    if nq > 0:
        max_pos_change = np.max(np.abs(q_stack[1:] - q_stack[:-1]), axis=(0, 2))
    else:
        max_pos_change = np.zeros((batch_size,), dtype=np.float64)
    act_any = np.any(
        np.stack([flag.reshape((batch_size,)) for flag in actuated], axis=0), axis=0
    )
    frozen = bool(np.any(act_any & (max_pos_change <= frozen_tolerance)))
    return max_burst, frozen


def _step_health_metrics(
    step: ArticulatedPlantStepResult, /
) -> tuple[float, float, float, float, float]:
    """Return ``(penetration, utilization, momentum_energy, surplus, contact_work)``."""
    match step:
        case ArticulatedContactStepResult() as certified:
            seg = certified.last_segment
            gap = np.asarray(seg.gap, dtype=np.float64)
            valid = np.asarray(seg.block_valid, dtype=np.bool_)
            penetration = max(0.0, -float(np.min(gap[valid]))) if np.any(valid) else 0.0
            momentum_energy = float(
                np.max(np.asarray(seg.momentum_residual_energy, dtype=np.float64))
            )
            utilization = 0.0
            if certified.peak_watermarks is not None:
                utilization = float(
                    np.max(
                        np.asarray(
                            certified.peak_watermarks.utilization_per_kind,
                            dtype=np.float64,
                        )
                    )
                )
            else:
                for epoch in (seg.route_epoch, seg.coverage_epoch):
                    if epoch is not None:
                        wm = epoch.watermarks
                        utilization = max(
                            utilization,
                            float(
                                np.max(
                                    np.asarray(wm.utilization_per_kind, dtype=np.float64)
                                )
                            ),
                        )
            surplus = float(
                np.max(
                    np.asarray(certified.ledger.positive_energy_surplus, dtype=np.float64)
                )
            )
            contact_work = float(
                np.max(
                    np.asarray(certified.ledger.positive_contact_work, dtype=np.float64)
                )
            )
            return penetration, utilization, momentum_energy, surplus, contact_work
        case VelocityArticulatedStepResult() | TGSArticulatedStepResult() as step_res:
            ev = step_res.evidence
            penetration = float(
                np.max(np.asarray(ev.maximum_penetration, dtype=np.float64))
            )
            momentum_energy = float(
                np.max(np.asarray(ev.momentum_residual_energy, dtype=np.float64))
            )
            utilization = (
                0.0
                if ev.peak_watermarks is None
                else float(
                    np.max(
                        np.asarray(
                            ev.peak_watermarks.utilization_per_kind, dtype=np.float64
                        )
                    )
                )
            )
            surplus = max(
                0.0, float(np.max(np.asarray(ev.energy_defect, dtype=np.float64)))
            )
            contact_work = float(
                np.max(np.asarray(ev.positive_contact_work, dtype=np.float64))
            )
            return penetration, utilization, momentum_energy, surplus, contact_work
        case unknown:
            assert_never(unknown)


def analyze_rollout_health(
    entries: Sequence[
        ArticulatedContactStepResult
        | VelocityArticulatedStepResult
        | TGSArticulatedStepResult
        | ArticulatedPlantStepEvidence
        | PlantStepResult
        | RobotEnvironmentTransition
    ],
    /,
    *,
    step_size: float,
    activation_distance: float | None = None,
    characteristic_half_extent: float | None = None,
    grasp_frame_pairs: Sequence[tuple[int, int]] = (),
    policy: RolloutHealthPolicy | None = None,
) -> RolloutHealthReport:
    """Aggregate rollout stability, penetration, capacity, energy, and slip health."""
    dt = _positive_float(step_size, "step_size")
    policy_ = RolloutHealthPolicy() if policy is None else policy
    if not isinstance(policy_, RolloutHealthPolicy):
        raise TypeError("policy must be RolloutHealthPolicy or None.")
    if activation_distance is not None:
        _positive_float(activation_distance, "activation_distance")
    if characteristic_half_extent is not None:
        _positive_float(characteristic_half_extent, "characteristic_half_extent")

    steps, accepted_flags, status_codes, configs, vels, frames, actuated = (
        _extract_step_records(entries)
    )
    if not steps:
        raise ValueError("analyze_rollout_health requires at least one step entry.")

    status_counts: dict[int, int] = {}
    accepted_total = 0
    case_total = 0
    max_penetration = 0.0
    max_utilization = 0.0
    max_momentum_energy = 0.0
    cum_surplus = 0.0
    cum_contact_work = 0.0
    max_speed = 0.0

    for step, ok_arr, status_arr, vel in zip(
        steps, accepted_flags, status_codes, vels, strict=True
    ):
        accepted_total += int(np.sum(ok_arr))
        case_total += ok_arr.size
        for code in status_arr.tolist():
            status_counts[code] = status_counts.get(code, 0) + 1
        pen, util, mom_energy, step_surplus, step_work = _step_health_metrics(step)
        max_penetration = max(max_penetration, pen)
        max_utilization = max(max_utilization, util)
        max_momentum_energy = max(max_momentum_energy, mom_energy)
        cum_surplus += step_surplus
        cum_contact_work += step_work
        if vel.size:
            max_speed = max(max_speed, float(np.max(np.abs(vel))))

    accepted_rate = accepted_total / max(case_total, 1)
    rollback_rate = 1.0 - accepted_rate
    pen_ratio = (
        max_penetration / characteristic_half_extent
        if characteristic_half_extent is not None
        else 0.0
    )
    travel_ratio = (
        (max_speed * dt) / activation_distance if activation_distance is not None else 0.0
    )
    max_burst, frozen_detected = _velocity_and_freeze_metrics(
        configs, vels, actuated, policy_.frozen_position_tolerance
    )
    grasp_pos_slip, grasp_rot_slip = _grasp_slip_metrics(frames, grasp_frame_pairs)
    warnings = _collect_rollout_warnings(
        policy_,
        rollback_rate=rollback_rate,
        characteristic_half_extent=characteristic_half_extent,
        pen_ratio=pen_ratio,
        activation_distance=activation_distance,
        travel_ratio=travel_ratio,
        max_utilization=max_utilization,
        cum_surplus=cum_surplus,
        max_burst=max_burst,
        frozen_detected=frozen_detected,
        grasp_pos_slip=grasp_pos_slip,
        grasp_rot_slip=grasp_rot_slip,
    )
    histogram = tuple(sorted(status_counts.items()))
    return RolloutHealthReport(
        step_count=len(steps),
        accepted_rate=jnp.asarray(accepted_rate, dtype=jnp.float64),
        rollback_rate=jnp.asarray(rollback_rate, dtype=jnp.float64),
        maximum_penetration=jnp.asarray(max_penetration, dtype=jnp.float64),
        penetration_over_half_extent=jnp.asarray(pen_ratio, dtype=jnp.float64),
        travel_over_margin=jnp.asarray(travel_ratio, dtype=jnp.float64),
        maximum_capacity_utilization=jnp.asarray(max_utilization, dtype=jnp.float64),
        maximum_momentum_residual_energy=jnp.asarray(
            max_momentum_energy, dtype=jnp.float64
        ),
        cumulative_energy_surplus=jnp.asarray(cum_surplus, dtype=jnp.float64),
        cumulative_positive_contact_work=jnp.asarray(cum_contact_work, dtype=jnp.float64),
        maximum_velocity_burst_ratio=jnp.asarray(max_burst, dtype=jnp.float64),
        maximum_grasp_position_slip_m=jnp.asarray(grasp_pos_slip, dtype=jnp.float64),
        maximum_grasp_rotation_slip_rad=jnp.asarray(grasp_rot_slip, dtype=jnp.float64),
        frozen_frame_detected=jnp.asarray(frozen_detected, dtype=jnp.bool_),
        status_histogram=histogram,
        warnings=warnings,
        healthy=jnp.asarray(len(warnings) == 0, dtype=jnp.bool_),
        policy_id=policy_.policy_id,
    )


def _lifted_tangent_delta(
    articulation: PreparedReducedArticulation,
    reference: Array,
    point: Array,
    /,
) -> Array:
    if articulation.nq == articulation.nv and not articulation.quaternion_q_slices:
        return point - reference
    delta = articulation.configuration_difference(reference, point)
    hinge_pairs = tuple(
        (q_sl.start, v_sl.start)
        for q_sl, v_sl in zip(
            articulation.joint_configuration_slices,
            articulation.joint_velocity_slices,
            strict=True,
        )
        if (q_sl.stop - q_sl.start == 1)
        and (v_sl.stop - v_sl.start == 1)
        and (q_sl.start in articulation.hinge_dof_indices)
    )
    if hinge_pairs:
        q_idx = jnp.asarray([pair[0] for pair in hinge_pairs], dtype=jnp.int32)
        v_idx = jnp.asarray([pair[1] for pair in hinge_pairs], dtype=jnp.int32)
        delta = delta.at[v_idx].set(point[q_idx] - reference[q_idx])
    return delta


def _endpoint_configuration_error(
    articulation: PreparedReducedArticulation,
    reference: np.ndarray,
    point: np.ndarray,
    /,
) -> float:
    nq = articulation.nq
    if reference.ndim == 1:
        delta = _lifted_tangent_delta(
            articulation,
            jnp.asarray(reference, dtype=articulation.reference_position.dtype),
            jnp.asarray(point, dtype=articulation.reference_position.dtype),
        )
        return float(np.linalg.norm(np.asarray(delta, dtype=np.float64)))
    batch_size = math.prod(reference.shape[:-1])
    if batch_size == 0:
        raise ValueError("Timestep scaling state batch must contain at least one case.")
    dtype = articulation.reference_position.dtype
    ref_flat = jnp.asarray(reference.reshape((batch_size, nq)), dtype=dtype)
    pt_flat = jnp.asarray(point.reshape((batch_size, nq)), dtype=dtype)
    deltas = jax.vmap(
        lambda r, p: _lifted_tangent_delta(articulation, r, p),
    )(ref_flat, pt_flat)
    norms = np.linalg.norm(np.asarray(deltas, dtype=np.float64), axis=-1)
    return float(np.max(norms))


def _endpoint_velocity_error(reference: np.ndarray, point: np.ndarray, /) -> float:
    if reference.ndim == 1:
        return float(np.linalg.norm(point - reference))
    batch_size = math.prod(reference.shape[:-1])
    if batch_size == 0:
        raise ValueError("Timestep scaling state batch must contain at least one case.")
    nv = reference.shape[-1]
    diff = point.reshape((batch_size, nv)) - reference.reshape((batch_size, nv))
    return float(np.max(np.linalg.norm(diff, axis=-1)))


def _rollout_horizon(
    plant: PreparedArticulatedPlant,
    initial_state: PlantRuntimeState,
    command_fn: Callable[[Array, int], Any],
    parameters: PlantParameters,
    duration: float,
    step_size: float,
    /,
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    steps = round(duration / step_size)
    if steps < 1 or not math.isclose(
        steps * step_size, duration, rel_tol=1.0e-9, abs_tol=1.0e-12
    ):
        raise ValueError(
            "duration must be an exact positive integer multiple of each step_size."
        )
    state = initial_state
    all_ok = True
    surplus = 0.0
    for idx in range(steps):
        context = PlantStepContext(
            state.time,
            state.time + jnp.asarray(step_size, dtype=state.time.dtype),
            state.step_index,
        )
        command = command_fn(state.time, idx)
        result = plant.step(context, state, command, parameters)
        all_ok = all_ok and bool(jnp.all(result.successful))
        if isinstance(result.evidence, ArticulatedPlantStepEvidence):
            _, _, _, step_surplus, _ = _step_health_metrics(result.evidence.step)
            surplus += step_surplus
        state = result.accepted_state
    obs = plant.observe(state)
    return (
        np.asarray(obs.lifted_configuration, dtype=np.float64),
        np.asarray(obs.velocity, dtype=np.float64),
        surplus,
        all_ok,
    )


@checked
def diagnose_timestep_scaling(
    plant: PreparedArticulatedPlant,
    initial_state: PlantRuntimeState,
    command_fn: Callable[[Array, int], Any],
    parameters: PlantParameters,
    /,
    *,
    duration: float,
    step_sizes: Sequence[float],
) -> TimestepScalingReport:
    """Measure endpoint error and energy-surplus scaling under timestep refinement."""
    horizon = _positive_float(duration, "duration")
    ordered_steps = tuple(
        sorted((_positive_float(h, "step_size") for h in step_sizes), reverse=True)
    )
    if len(ordered_steps) < 2 or len(set(ordered_steps)) != len(ordered_steps):
        raise ValueError(
            "step_sizes must contain at least two distinct positive step sizes."
        )
    configs: list[np.ndarray] = []
    vels: list[np.ndarray] = []
    surpluses: list[float] = []
    all_ok = True
    for dt in ordered_steps:
        q_end, v_end, surplus, ok = _rollout_horizon(
            plant, initial_state, command_fn, parameters, horizon, dt
        )
        configs.append(q_end)
        vels.append(v_end)
        surpluses.append(surplus)
        all_ok = all_ok and ok

    articulation = plant.model.articulation
    ref_q = configs[-1]
    ref_v = vels[-1]
    q_errors = np.asarray(
        [_endpoint_configuration_error(articulation, ref_q, q) for q in configs[:-1]],
        dtype=np.float64,
    )
    v_errors = np.asarray(
        [_endpoint_velocity_error(ref_v, v) for v in vels[:-1]],
        dtype=np.float64,
    )
    if q_errors.size >= 2 and q_errors[0] > 0.0 and q_errors[-1] > 0.0:
        ratio_h = ordered_steps[0] / ordered_steps[-2]
        order = math.log(q_errors[0] / q_errors[-1]) / math.log(ratio_h)
    else:
        order = math.nan
    return TimestepScalingReport(
        step_sizes=ordered_steps,
        endpoint_configuration_errors=jnp.asarray(q_errors, dtype=jnp.float64),
        endpoint_velocity_errors=jnp.asarray(v_errors, dtype=jnp.float64),
        cumulative_energy_surpluses=jnp.asarray(surpluses, dtype=jnp.float64),
        all_successful=jnp.asarray(all_ok, dtype=jnp.bool_),
        estimated_order=jnp.asarray(order, dtype=jnp.float64),
        plant_id=plant.plant_id,
    )


__all__ = [
    "InitialModelHealthReport",
    "RolloutHealthPolicy",
    "RolloutHealthReport",
    "TimestepScalingReport",
    "analyze_rollout_health",
    "diagnose_initial_model_health",
    "diagnose_timestep_scaling",
]
