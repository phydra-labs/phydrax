#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unified microrobot multiphysics stepper, rollout, and regime-validity monitoring."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..._admissibility import (
    AdmissibilityHeader,
    combine_admissibility,
    domain_guard,
    evaluate_regime_watch,
    RegimeWatchEvaluation,
    RegimeWatchSpec,
    safe_norm,
    ValidityReport,
)
from ..._fingerprint import canonical_fingerprint
from ..._numerics._checkpointed_scan import checkpointed_scan
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import (
    canonical_identifier,
    finite_real_scalar,
    positive_finite_float,
    positive_integer,
)
from ...discretization.particle._rigid_body import (
    quaternion_rotation_matrix,
    RigidBodyKinematics,
    RigidBodyLoad,
)
from ...discretization.particle._rigid_implicit import (
    RigidImplicitResistanceStepPlan,
    RigidImplicitStepResult,
)
from ...electromagnetics._magnetostatics_core import (
    AbstractMagneticFieldProvider,
    MagneticFieldSample,
)
from ...electromagnetics._magnetostatics_providers import (
    FinitePermanentMagnetFieldProvider,
    MovingMagnetState,
    PointDipoleMagneticFieldProvider,
    UniformWaveformMagneticFieldProvider,
    UniformWaveformState,
)
from ...electromagnetics._magnetostatics_response import (
    MagneticWrenchEvaluation,
    PermanentMagnetResponsePlan,
)
from ...geometry._contracts import CompiledGeometry
from ...solver._stokes_hydrodynamics import (
    AbstractHydrodynamicResistancePlan,
    GrandResistanceResult,
    LubricatedHydrodynamicResistancePlan,
    MRSHydrodynamicResistancePlan,
)
from ...typing import (
    AnyDim,
    Bool,
    checked,
    ConvertibleToArray,
    Dim,
    Float,
    Float64,
    Identifier,
    parse,
    PRNGKey,
    Scalar,
)
from ...units import ONE, RADIAN
from ..contact._implicit_confinement import (
    ImplicitConfinementContactPlan,
    ImplicitConfinementStepResult,
)
from ._actuation_rig import _magnet_characteristic_radius, PreparedRoboticMagnetRig
from ._assembly import (
    MagneticResponsePlan,
    MicrorobotBodySpec,
    MicrorobotEnvironmentSpec,
)


type MagneticPhaseRegime = Literal["permanent", "superparamagnetic"]
type MagneticSource = AbstractMagneticFieldProvider | PreparedRoboticMagnetRig

_HIGHEST = jax.lax.Precision.HIGHEST
_TWO_PI = 2.0 * math.pi
_SAFE_UNBOUNDED_RATIO = 1.0e6


def _nonnegative_finite_float(value: object, name: str, /) -> float:
    result = finite_real_scalar(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return result


class RolloutStepDim(Dim, minimum=1):
    """Time-step axis of a microrobot rollout trajectory."""


# ---------------------------------------------------------------------------
# Phase tracking observation (smooth AD via safe_norm + arctan2)
# ---------------------------------------------------------------------------


def _as_real_float(value: ConvertibleToArray, name: str, /) -> Array:
    arr = jnp.asarray(value)
    if (
        arr.dtype == jnp.bool_
        or jnp.issubdtype(arr.dtype, jnp.complexfloating)
        or not jnp.issubdtype(arr.dtype, jnp.number)
    ):
        raise TypeError(f"{name} must be real-valued, got dtype {arr.dtype}.")
    if not jnp.issubdtype(arr.dtype, jnp.floating):
        arr = arr.astype(jnp.float64)
    return arr


def _orientation_to_rotation_3x3(orientation: ConvertibleToArray, /) -> Array:
    arr = _as_real_float(orientation, "orientation")
    if arr.shape == (3, 3):
        return arr
    if arr.shape == (1, 4):
        return quaternion_rotation_matrix(arr[0]).astype(arr.dtype)
    if arr.shape == (4,):
        return quaternion_rotation_matrix(arr).astype(arr.dtype)
    raise ValueError(
        f"orientation must have shape (4,), (1, 4), or (3, 3); got {arr.shape}."
    )


@final
class PhaseTrackingObservation(StrictModule, NonTrainableState):
    """Instantaneous magnetic phase-lag and step-out observation."""

    __strict_contract__ = True

    cos_phase_error: Float[Scalar]
    phase_error_rad: Float[Scalar]
    stepped_out: Bool[Scalar]
    regime: MagneticPhaseRegime = eqx.field(static=True)


def _normalize_physical_vec3(vec: Array, /) -> tuple[Array, Array]:
    """Scale-safely normalize a 3-vector down to ``finfo(dtype).tiny``."""
    dtype = vec.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    max_abs = jnp.max(jnp.abs(vec))
    valid = max_abs > tiny
    scale = jax.lax.stop_gradient(domain_guard(valid, max_abs, one))
    scaled = vec / scale
    norm_scaled = safe_norm(scaled)
    norm_valid = valid & (norm_scaled > tiny)
    unit = scaled / domain_guard(norm_valid, norm_scaled, one)
    return unit, norm_valid


def observe_magnetic_phase(
    orientation: ConvertibleToArray,
    moment_body: ConvertibleToArray,
    field_vector: ConvertibleToArray,
    /,
    *,
    regime: MagneticPhaseRegime = "permanent",
) -> PhaseTrackingObservation:
    """Observe magnetic dipole/easy-axis phase lag and synchronous step-out state.

    Uses ``safe_norm`` and ``arctan2(||m x B||, m . B)`` (or ``|m . B|`` for
    head-tail symmetric superparamagnetic shape anisotropy) so ``cos_phase_error``
    and ``phase_error_rad`` retain finite, smooth gradients at alignment.
    """
    regime_ = parse(regime, MagneticPhaseRegime, "regime")
    rot = _orientation_to_rotation_3x3(orientation)
    m_body = _as_real_float(moment_body, "moment_body")
    b_vec = _as_real_float(field_vector, "field_vector")
    if m_body.shape != (3,):
        raise ValueError(f"moment_body must have shape (3,), got {m_body.shape}.")
    if b_vec.shape != (3,):
        raise ValueError(f"field_vector must have shape (3,), got {b_vec.shape}.")

    dtype = jnp.result_type(rot.dtype, m_body.dtype, b_vec.dtype)
    rot = rot.astype(dtype)
    m_body = m_body.astype(dtype)
    b_vec = b_vec.astype(dtype)

    m_world = jnp.matmul(rot, m_body, precision=_HIGHEST)
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)

    m_hat, m_valid = _normalize_physical_vec3(m_world)
    b_hat, b_valid = _normalize_physical_vec3(b_vec)
    both_nonzero = m_valid & b_valid

    raw_dot = jnp.sum(m_hat * b_hat)
    sin_err = safe_norm(jnp.cross(m_hat, b_hat))

    match regime_:
        case "permanent":
            cos_err = jnp.where(both_nonzero, jnp.clip(raw_dot, -one, one), one)
            angle = jnp.where(both_nonzero, jnp.arctan2(sin_err, raw_dot), zero)
            stepped_out = both_nonzero & (angle > jnp.asarray(0.5 * math.pi, dtype=dtype))
        case "superparamagnetic":
            abs_dot = jnp.abs(raw_dot)
            cos_err = jnp.where(both_nonzero, jnp.clip(abs_dot, zero, one), one)
            angle = jnp.where(both_nonzero, jnp.arctan2(sin_err, abs_dot), zero)
            stepped_out = both_nonzero & (
                angle > jnp.asarray(0.25 * math.pi, dtype=dtype)
            )
        case _ as unreachable:
            assert_never(unreachable)

    return PhaseTrackingObservation(
        cos_phase_error=cos_err,
        phase_error_rad=angle,
        stepped_out=stepped_out,
        regime=regime_,
    )


def _observe_body_magnetic_phase(
    response: MagneticResponsePlan,
    orientation_quat: Array,
    field_vec: Array,
    /,
) -> PhaseTrackingObservation:
    if isinstance(response, PermanentMagnetResponsePlan):
        return observe_magnetic_phase(
            orientation_quat,
            response.moment_body_a_m2,
            field_vec,
            regime="permanent",
        )
    dtype = field_vec.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    if response.is_isotropic_sphere:
        return PhaseTrackingObservation(
            cos_phase_error=one,
            phase_error_rad=zero,
            stepped_out=jnp.asarray(False, dtype=jnp.bool_),
            regime="superparamagnetic",
        )
    demag = response.demagnetization_factors.astype(dtype)
    n_sorted = jnp.sort(demag)
    tol = jnp.maximum(
        jnp.asarray(1.0e-12, dtype=dtype),
        jnp.asarray(16.0, dtype=dtype) * jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype),
    )
    is_isotropic = (n_sorted[2] - n_sorted[0]) <= tol
    is_oblate = ((n_sorted[1] - n_sorted[0]) <= tol) & ~is_isotropic

    easy_idx = jnp.argmin(demag)
    easy_axis = jnp.eye(3, dtype=dtype)[easy_idx]
    prolate_obs = observe_magnetic_phase(
        orientation_quat,
        easy_axis,
        field_vec,
        regime="superparamagnetic",
    )

    hard_idx = jnp.argmax(demag)
    hard_axis = jnp.eye(3, dtype=dtype)[hard_idx]
    rot = _orientation_to_rotation_3x3(orientation_quat).astype(dtype)
    hard_world = jnp.matmul(rot, hard_axis, precision=_HIGHEST)
    b_hat, b_valid = _normalize_physical_vec3(field_vec.astype(dtype))
    b_hard = jnp.sum(hard_world * b_hat)
    sin_plane = jnp.abs(b_hard)
    cos_plane = safe_norm(b_hat - b_hard * hard_world)
    oblate_angle = jnp.where(b_valid, jnp.arctan2(sin_plane, cos_plane), zero)
    oblate_cos = jnp.where(b_valid, jnp.clip(cos_plane, zero, one), one)
    oblate_stepped = b_valid & (oblate_angle > jnp.asarray(0.25 * math.pi, dtype=dtype))

    cos_err = jnp.where(
        is_isotropic, one, jnp.where(is_oblate, oblate_cos, prolate_obs.cos_phase_error)
    )
    angle = jnp.where(
        is_isotropic,
        zero,
        jnp.where(is_oblate, oblate_angle, prolate_obs.phase_error_rad),
    )
    stepped = jnp.where(
        is_isotropic,
        jnp.asarray(False, dtype=jnp.bool_),
        jnp.where(is_oblate, oblate_stepped, prolate_obs.stepped_out),
    )
    return PhaseTrackingObservation(
        cos_phase_error=cos_err,
        phase_error_rad=angle,
        stepped_out=stepped,
        regime="superparamagnetic",
    )


# ---------------------------------------------------------------------------
# State, command, thresholds, and result containers
# ---------------------------------------------------------------------------


def _normalize_single_body_kinematics(
    kinematics: RigidBodyKinematics, /
) -> RigidBodyKinematics:
    pos = _as_real_float(kinematics.position, "kinematics.position")
    vel = _as_real_float(kinematics.velocity, "kinematics.velocity")
    ori = _as_real_float(kinematics.orientation, "kinematics.orientation")
    ang = _as_real_float(kinematics.angular_velocity, "kinematics.angular_velocity")
    dtype = jnp.result_type(pos.dtype, vel.dtype, ori.dtype, ang.dtype)
    pos, vel, ori, ang = (
        pos.astype(dtype),
        vel.astype(dtype),
        ori.astype(dtype),
        ang.astype(dtype),
    )
    if (
        pos.shape == (3,)
        and vel.shape == (3,)
        and ori.shape == (4,)
        and ang.shape == (3,)
    ):
        return RigidBodyKinematics(pos[None, :], vel[None, :], ori[None, :], ang[None, :])
    if (
        pos.shape == (1, 3)
        and vel.shape == (1, 3)
        and ori.shape == (1, 4)
        and ang.shape == (1, 3)
    ):
        return RigidBodyKinematics(pos, vel, ori, ang)
    raise ValueError(
        "MicrorobotState kinematics must represent a single 3-D rigid body with "
        f"shapes (1, 3)/(1, 4) or (3,)/(4,); got position {pos.shape}."
    )


@final
class MicrorobotState(StrictModule):
    """Dynamic microrobot simulation state carried across steps and rollouts."""

    __strict_contract__ = True

    time: Float[Scalar]
    kinematics: RigidBodyKinematics
    field_phase: Float64[Scalar]

    @checked
    def __init__(
        self,
        time: ConvertibleToArray,
        kinematics: RigidBodyKinematics,
        field_phase: ConvertibleToArray = 0.0,
    ) -> None:
        t_arr = _as_real_float(time, "time")
        if t_arr.shape != ():
            raise ValueError(f"time must be scalar, got shape {t_arr.shape}.")
        phase_arr = _as_real_float(field_phase, "field_phase").astype(jnp.float64)
        if phase_arr.shape != ():
            raise ValueError(f"field_phase must be scalar, got shape {phase_arr.shape}.")
        self.time = t_arr
        self.kinematics = _normalize_single_body_kinematics(kinematics)
        self.field_phase = phase_arr


@final
class MicrorobotCommand(StrictModule):
    """Actuation and external wrench command for one microrobot step."""

    __strict_contract__ = True

    actuation: Any
    field_amplitude_t: Float[Scalar] | None
    field_frequency_hz: Float[Scalar] | None
    arm_configuration: Float[AnyDim] | None
    coil_currents: Float[AnyDim] | None
    external_wrench_6: Float[Literal[6]] | None

    def __init__(
        self,
        *,
        actuation: Any = None,
        field_amplitude_t: ConvertibleToArray | None = None,
        field_frequency_hz: ConvertibleToArray | None = None,
        arm_configuration: ConvertibleToArray | None = None,
        coil_currents: ConvertibleToArray | None = None,
        external_wrench_6: ConvertibleToArray | None = None,
    ) -> None:
        amp = None
        if field_amplitude_t is not None:
            amp = _as_real_float(field_amplitude_t, "field_amplitude_t")
            if amp.shape != ():
                raise ValueError(
                    f"field_amplitude_t must be scalar, got shape {amp.shape}."
                )
        freq = None
        if field_frequency_hz is not None:
            freq = _as_real_float(field_frequency_hz, "field_frequency_hz")
            if freq.shape != ():
                raise ValueError(
                    f"field_frequency_hz must be scalar, got shape {freq.shape}."
                )
        q_arm = None
        if arm_configuration is not None:
            q_arm = _as_real_float(arm_configuration, "arm_configuration")
            if q_arm.ndim != 1 or q_arm.shape[0] < 1:
                raise ValueError(
                    "arm_configuration must be a non-empty 1-D vector, "
                    f"got {q_arm.shape}."
                )
        currents = None
        if coil_currents is not None:
            currents = _as_real_float(coil_currents, "coil_currents")
            if currents.ndim != 1 or currents.shape[0] < 1:
                raise ValueError(
                    f"coil_currents must be a non-empty 1-D vector, got {currents.shape}."
                )
        wrench = None
        if external_wrench_6 is not None:
            wrench = _as_real_float(external_wrench_6, "external_wrench_6")
            if wrench.shape != (6,):
                raise ValueError(
                    f"external_wrench_6 must have shape (6,), got {wrench.shape}."
                )
        self.actuation = actuation
        self.field_amplitude_t = amp
        self.field_frequency_hz = freq
        self.arm_configuration = q_arm
        self.coil_currents = currents
        self.external_wrench_6 = wrench


@final
class MicrorobotValidityThresholds(StrictModule, NonTrainableState):
    """Configurable thresholds for the 9 standardized microrobotics regime watches."""

    __strict_contract__ = True

    max_reynolds_number: float = eqx.field(static=True)
    min_wall_gap_over_spacing: float = eqx.field(static=True)
    max_phase_lag_rad: float = eqx.field(static=True)
    max_field_cancellation_ratio: float = eqx.field(static=True)
    min_dipole_near_field_ratio: float = eqx.field(static=True)
    min_resistance_eigenvalue: float = eqx.field(static=True)
    thresholds_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        *,
        max_reynolds_number: float = 0.1,
        min_wall_gap_over_spacing: float = 0.5,
        max_phase_lag_rad: float = 0.5 * math.pi,
        max_field_cancellation_ratio: float = 1.0e6,
        min_dipole_near_field_ratio: float = 1.5,
        min_resistance_eigenvalue: float = 1.0e-30,
    ) -> None:
        max_re = positive_finite_float(max_reynolds_number, "max_reynolds_number")
        min_gap = _nonnegative_finite_float(
            min_wall_gap_over_spacing, "min_wall_gap_over_spacing"
        )
        max_lag = positive_finite_float(max_phase_lag_rad, "max_phase_lag_rad")
        max_cancel = positive_finite_float(
            max_field_cancellation_ratio, "max_field_cancellation_ratio"
        )
        if max_cancel < 1.0:
            raise ValueError("max_field_cancellation_ratio must be >= 1.0.")
        min_dipole = positive_finite_float(
            min_dipole_near_field_ratio, "min_dipole_near_field_ratio"
        )
        min_eig = positive_finite_float(
            min_resistance_eigenvalue, "min_resistance_eigenvalue"
        )
        self.max_reynolds_number = max_re
        self.min_wall_gap_over_spacing = min_gap
        self.max_phase_lag_rad = max_lag
        self.max_field_cancellation_ratio = max_cancel
        self.min_dipole_near_field_ratio = min_dipole
        self.min_resistance_eigenvalue = min_eig
        self.thresholds_id = canonical_fingerprint(
            {
                "kind": "microrobot-validity-thresholds",
                "max_reynolds_number": max_re,
                "min_wall_gap_over_spacing": min_gap,
                "max_phase_lag_rad": max_lag,
                "max_field_cancellation_ratio": max_cancel,
                "min_dipole_near_field_ratio": min_dipole,
                "min_resistance_eigenvalue": min_eig,
            }
        )


@final
class MicrorobotStepResult(StrictModule):
    """Complete physical state, subsystem evidence, and validity for one step."""

    state: MicrorobotState
    field_sample: MagneticFieldSample
    magnetic_wrench: MagneticWrenchEvaluation
    hydrodynamics: GrandResistanceResult
    rigid_step: RigidImplicitStepResult
    confinement_contact: ImplicitConfinementStepResult | None
    phase_observation: PhaseTrackingObservation
    reciprocal_arm_load: RigidBodyLoad | None
    validity: ValidityReport


@final
class MicrorobotRolloutResult(StrictModule):
    """Stacked trajectory outputs and aggregated validity report from a rollout."""

    __strict_contract__ = True

    final_state: MicrorobotState
    times: Float[RolloutStepDim]
    positions: Float[RolloutStepDim, Literal[3]]
    velocities: Float[RolloutStepDim, Literal[3]]
    orientations: Float[RolloutStepDim, Literal[4]]
    angular_velocities: Float[RolloutStepDim, Literal[3]]
    phase_errors_rad: Float[RolloutStepDim]
    stepped_out: Bool[RolloutStepDim]
    contact_touching: Bool[RolloutStepDim]
    min_gaps_m: Float[RolloutStepDim]
    validity: ValidityReport


# ---------------------------------------------------------------------------
# Internal helpers for watches, source sampling, and rollout command batching
# ---------------------------------------------------------------------------


def _build_watch_specs(
    thresholds: MicrorobotValidityThresholds, /
) -> tuple[RegimeWatchSpec, ...]:
    return (
        RegimeWatchSpec(
            "max_reynolds_number",
            "Low-Reynolds-number Stokes flow regime limit",
            "le",
            upper=thresholds.max_reynolds_number,
            unit=ONE,
            severity="warning",
            remediation="Reduce actuation frequency/field or switch to finite-Re IB-LBM.",
        ),
        RegimeWatchSpec(
            "min_wall_gap_over_spacing",
            "Minimum wall gap normalized by surface discretization spacing",
            "ge",
            lower=thresholds.min_wall_gap_over_spacing,
            unit=ONE,
            severity="warning",
            remediation=(
                "Refine surface spacing or enable Goldman-Cox-Brenner lubrication."
            ),
        ),
        RegimeWatchSpec(
            "max_phase_lag_rad",
            "Magnetic moment to field phase lag bound",
            "le",
            upper=thresholds.max_phase_lag_rad,
            unit=RADIAN,
            severity="warning",
            remediation=(
                "Lower rotating field frequency or increase magnetic field amplitude."
            ),
        ),
        RegimeWatchSpec(
            "stepped_out",
            "Synchronous magnetic rotation step-out indicator",
            "le",
            upper=0.5,
            unit=ONE,
            severity="warning",
            remediation=(
                "Reduce drive frequency below step-out via StepOutAvoidanceController."
            ),
        ),
        RegimeWatchSpec(
            "field_cancellation_ratio",
            "Reciprocal multi-source magnetic field cancellation ratio",
            "le",
            upper=thresholds.max_field_cancellation_ratio,
            unit=ONE,
            severity="warning",
            remediation="Inspect coil current allocation conditioning and damping.",
        ),
        RegimeWatchSpec(
            "dipole_near_field_ratio",
            "Observer-to-magnet distance divided by magnet characteristic radius",
            "ge",
            lower=thresholds.min_dipole_near_field_ratio,
            unit=ONE,
            severity="warning",
            remediation=(
                "Increase magnet standoff distance or use "
                "FinitePermanentMagnetFieldProvider."
            ),
        ),
        RegimeWatchSpec(
            "contact_touching",
            "Informational vessel-wall contact engagement indicator",
            "eq-zero",
            upper=0.0,
            unit=ONE,
            severity="info",
            remediation="Wall contact is active; monitor wall friction and gap.",
        ),
        RegimeWatchSpec(
            "contact_unconverged",
            "Implicit vessel-confinement contact solver convergence indicator",
            "le",
            upper=0.5,
            unit=ONE,
            severity="error",
            remediation=(
                "Reduce step size or increase confinement cone/projection iterations."
            ),
        ),
        RegimeWatchSpec(
            "resistance_min_eigenvalue",
            "Minimum eigenvalue of 6x6 hydrodynamic grand resistance matrix",
            "ge",
            lower=thresholds.min_resistance_eigenvalue,
            unit=ONE,
            severity="error",
            remediation=(
                "Check hydrodynamic quadrature resolution and wall admissibility."
            ),
        ),
    )


def _infer_surface_spacing(
    surface_spacing_m: float | None,
    hydrodynamics: AbstractHydrodynamicResistancePlan,
    confinement_contact: ImplicitConfinementContactPlan | None,
    /,
) -> float | None:
    if surface_spacing_m is not None:
        return positive_finite_float(surface_spacing_m, "surface_spacing_m")
    if confinement_contact is not None:
        return float(confinement_contact.witness_plan.discretization.plan.spacing)
    if isinstance(hydrodynamics, MRSHydrodynamicResistancePlan):
        return float(hydrodynamics.discretization.plan.spacing)
    if isinstance(hydrodynamics, LubricatedHydrodynamicResistancePlan) and isinstance(
        hydrodynamics.base, MRSHydrodynamicResistancePlan
    ):
        return float(hydrodynamics.base.discretization.plan.spacing)
    return None


def _reduce_admissibility_scalar(
    header: AdmissibilityHeader,
    dtype: jnp.dtype,
    /,
) -> AdmissibilityHeader:
    margin_arr = header.margin.astype(dtype)
    if margin_arr.shape == ():
        return AdmissibilityHeader(
            margin_arr, header.reason_bits, header.model_id, header.evidence_id
        )
    return AdmissibilityHeader(
        jnp.min(margin_arr),
        jnp.bitwise_or.reduce(header.reason_bits.reshape((-1,))),
        header.model_id,
        header.evidence_id,
    )


def _provider_characteristic_radius(
    provider: AbstractMagneticFieldProvider, /
) -> Array | None:
    if isinstance(
        provider, (PointDipoleMagneticFieldProvider, FinitePermanentMagnetFieldProvider)
    ):
        return _magnet_characteristic_radius(provider)
    return None


def _is_batched_command(command: MicrorobotCommand, /) -> bool:
    if command.field_amplitude_t is not None and command.field_amplitude_t.ndim >= 1:
        return True
    if command.field_frequency_hz is not None and command.field_frequency_hz.ndim >= 1:
        return True
    if command.arm_configuration is not None and command.arm_configuration.ndim >= 2:
        return True
    if command.coil_currents is not None and command.coil_currents.ndim >= 2:
        return True
    if command.external_wrench_6 is not None and command.external_wrench_6.ndim >= 2:
        return True
    act = command.actuation
    if isinstance(act, UniformWaveformState):
        return act.amplitude_t.ndim >= 1
    if isinstance(act, MovingMagnetState):
        return act.position_m.ndim >= 2
    if isinstance(act, Array):
        return act.ndim >= 2
    return False


def _prepare_rollout_commands(
    commands: MicrorobotCommand | Sequence[MicrorobotCommand],
    num_steps: int,
    /,
) -> MicrorobotCommand:
    if isinstance(commands, MicrorobotCommand):
        if _is_batched_command(commands):
            leaves = jax.tree.leaves(commands)
            if any(
                len(shape) < 1 or shape[0] != num_steps
                for shape in (jnp.shape(leaf) for leaf in leaves)
            ):
                raise ValueError(
                    f"Batched command leaves must all have ndim >= 1 and leading axis {num_steps}."
                )
            return commands
        return jax.tree.map(
            lambda leaf: jnp.broadcast_to(
                jnp.asarray(leaf)[None, ...],
                (num_steps, *jnp.shape(leaf)),
            ),
            commands,
        )
    items = tuple(commands)
    if len(items) != num_steps:
        raise ValueError(
            f"Command sequence length ({len(items)}) must equal num_steps ({num_steps})."
        )
    if any(not isinstance(item, MicrorobotCommand) for item in items):
        raise TypeError("Every rollout command entry must be a MicrorobotCommand.")
    return jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *items)


def _safe_peak(values: Array, mode: Literal["max", "min"], /) -> Array:
    all_fin = jnp.all(jnp.isfinite(values))
    reduced = jnp.max(values) if mode == "max" else jnp.min(values)
    return jnp.where(all_fin, reduced, jnp.asarray(jnp.nan, dtype=values.dtype))


def _aggregate_rollout_validity(
    stepper_id: str,
    watch_specs: tuple[RegimeWatchSpec, ...],
    stacked_obs: tuple[Array, ...],
    stacked_margins: Array,
    stacked_reasons: Array,
    declared_assumptions: tuple[str, ...],
    neglected_terms: tuple[str, ...],
    /,
) -> ValidityReport:
    reduced_watches: list[RegimeWatchEvaluation] = []
    for spec, obs_series in zip(watch_specs, stacked_obs, strict=True):
        match spec.comparison:
            case "le" | "lt":
                agg_val = _safe_peak(obs_series, "max")
            case "ge" | "gt":
                agg_val = _safe_peak(obs_series, "min")
            case "between" | "eq-zero":
                agg_val = _safe_peak(obs_series, "max")
            case _ as unreachable:
                assert_never(unreachable)
        reduced_watches.append(evaluate_regime_watch(spec, agg_val))
    agg_margin = _safe_peak(stacked_margins, "min")
    agg_reasons = jnp.bitwise_or.reduce(stacked_reasons.reshape((-1,)))
    agg_adm = AdmissibilityHeader(
        agg_margin,
        agg_reasons,
        stepper_id,
        "microrobot-rollout-admissibility",
    )
    return ValidityReport(
        stepper_id,
        tuple(reduced_watches),
        agg_adm,
        declared_assumptions=declared_assumptions,
        neglected_terms=neglected_terms,
    )


# ---------------------------------------------------------------------------
# Simulation plan and prepared stepper
# ---------------------------------------------------------------------------


@final
class MicrorobotSimulationPlan(StrictModule, NonTrainableState):
    """Composition of body, environment, hydrodynamics, magnetics, and contact."""

    __strict_contract__ = True

    body: MicrorobotBodySpec
    environment: MicrorobotEnvironmentSpec
    hydrodynamics: AbstractHydrodynamicResistancePlan
    magnetic_source: MagneticSource
    rigid_stepper: RigidImplicitResistanceStepPlan
    confinement_contact: ImplicitConfinementContactPlan | None
    validity_thresholds: MicrorobotValidityThresholds
    surface_spacing_m: float | None = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        body: MicrorobotBodySpec,
        environment: MicrorobotEnvironmentSpec,
        hydrodynamics: AbstractHydrodynamicResistancePlan,
        magnetic_source: MagneticSource,
        *,
        rigid_stepper: RigidImplicitResistanceStepPlan | None = None,
        confinement_contact: ImplicitConfinementContactPlan | None = None,
        validity_thresholds: MicrorobotValidityThresholds | None = None,
        surface_spacing_m: float | None = None,
        plan_id: str | None = None,
    ) -> None:
        stepper_plan = (
            RigidImplicitResistanceStepPlan(body.bodies, regime="overdamped")
            if rigid_stepper is None
            else rigid_stepper
        )
        if (
            stepper_plan.bodies.ambient_dimension != 3
            or stepper_plan.bodies.capacity != 1
        ):
            raise ValueError(
                "MicrorobotSimulationPlan requires a single-body 3-D rigid stepper."
            )
        thresholds = (
            MicrorobotValidityThresholds()
            if validity_thresholds is None
            else validity_thresholds
        )
        spacing = _infer_surface_spacing(
            surface_spacing_m, hydrodynamics, confinement_contact
        )
        source_id = (
            magnetic_source.rig_id
            if isinstance(magnetic_source, PreparedRoboticMagnetRig)
            else magnetic_source.provider_id
        )
        generated_id = canonical_fingerprint(
            {
                "kind": "microrobot-simulation-plan",
                "body": body.spec_id,
                "environment": environment.spec_id,
                "hydrodynamics": hydrodynamics.plan_id,
                "magnetic_source": source_id,
                "rigid_stepper": stepper_plan.plan_id,
                "confinement_contact": (
                    None if confinement_contact is None else confinement_contact.plan_id
                ),
                "validity_thresholds": thresholds.thresholds_id,
                "surface_spacing_m": spacing,
            }
        )
        self.body = body
        self.environment = environment
        self.hydrodynamics = hydrodynamics
        self.magnetic_source = magnetic_source
        self.rigid_stepper = stepper_plan
        self.confinement_contact = confinement_contact
        self.validity_thresholds = thresholds
        self.surface_spacing_m = spacing
        self.plan_id = (
            generated_id if plan_id is None else canonical_identifier(plan_id, "plan_id")
        )

    def prepare(self) -> PreparedMicrorobotStepper:
        """Prepare static regime watch specs and executable multiphysics stepper."""
        return PreparedMicrorobotStepper(self)


@final
class PreparedMicrorobotStepper(StrictModule, NonTrainableState):
    """Pure-JAX differentiable single-step and rollout multiphysics microrobot stepper."""

    __strict_contract__ = True

    body: MicrorobotBodySpec
    environment: MicrorobotEnvironmentSpec
    hydrodynamics: AbstractHydrodynamicResistancePlan
    magnetic_source: MagneticSource
    rigid_stepper: RigidImplicitResistanceStepPlan
    confinement_contact: ImplicitConfinementContactPlan | None
    validity_thresholds: MicrorobotValidityThresholds
    surface_spacing_m: float | None = eqx.field(static=True)
    watch_specs: tuple[RegimeWatchSpec, ...] = eqx.field(static=True)
    declared_assumptions: tuple[str, ...] = eqx.field(static=True)
    neglected_terms: tuple[str, ...] = eqx.field(static=True)
    stepper_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(self, plan: MicrorobotSimulationPlan, /) -> None:
        watch_specs = _build_watch_specs(plan.validity_thresholds)
        assumptions = (
            "Quasi-steady low-Reynolds-number Stokes hydrodynamics",
            "Quasi-static magnetostatics without eddy currents or hysteresis",
            "Rigid single-body microrobot dynamics",
        )
        neglected = (
            "Fluid convective inertia (O(Re))",
            "Electromagnetic radiation and displacement currents",
        )
        self.body = plan.body
        self.environment = plan.environment
        self.hydrodynamics = plan.hydrodynamics
        self.magnetic_source = plan.magnetic_source
        self.rigid_stepper = plan.rigid_stepper
        self.confinement_contact = plan.confinement_contact
        self.validity_thresholds = plan.validity_thresholds
        self.surface_spacing_m = plan.surface_spacing_m
        self.watch_specs = watch_specs
        self.declared_assumptions = assumptions
        self.neglected_terms = neglected
        self.stepper_id = canonical_fingerprint(
            {
                "kind": "prepared-microrobot-stepper",
                "plan_id": plan.plan_id,
                "watch_specs": [spec.spec_id for spec in watch_specs],
            }
        )

    def initial_state(
        self,
        *,
        position: ConvertibleToArray = (0.0, 0.0, 0.0),
        velocity: ConvertibleToArray = (0.0, 0.0, 0.0),
        orientation: ConvertibleToArray = (1.0, 0.0, 0.0, 0.0),
        angular_velocity: ConvertibleToArray = (0.0, 0.0, 0.0),
        time: ConvertibleToArray = 0.0,
        field_phase: ConvertibleToArray = 0.0,
    ) -> MicrorobotState:
        """Construct a canonical single-body ``MicrorobotState``."""
        pos = _as_real_float(position, "position")
        vel = _as_real_float(velocity, "velocity")
        ori = _as_real_float(orientation, "orientation")
        ang = _as_real_float(angular_velocity, "angular_velocity")
        kin = RigidBodyKinematics(pos, vel, ori, ang)
        return MicrorobotState(time, kin, field_phase=field_phase)

    def _sample_magnetic_source(
        self,
        state: MicrorobotState,
        command: MicrorobotCommand,
        dt_arr: Array,
        pos: Array,
        /,
    ) -> tuple[MagneticFieldSample, Array | None, Array | None, Array | None, Array]:
        """Evaluate field and return ``(sample, src_pos, r_mag, q_arm, next_phase)``."""
        next_phase = state.field_phase
        if isinstance(self.magnetic_source, PreparedRoboticMagnetRig):
            q_arm = (
                command.arm_configuration
                if command.arm_configuration is not None
                else command.actuation
            )
            if q_arm is None:
                raise ValueError(
                    "PreparedRoboticMagnetRig requires command.arm_configuration "
                    "or command.actuation."
                )
            sample = self.magnetic_source.evaluate_field_at_target(
                q_arm, pos, time_s=state.time
            )
            src_pos, _, _ = self.magnetic_source.magnet_world_pose(q_arm)
            return (
                sample,
                src_pos,
                self.magnetic_source.characteristic_radius_m,
                jnp.asarray(q_arm),
                next_phase,
            )

        provider = self.magnetic_source
        if isinstance(provider, UniformWaveformMagneticFieldProvider):
            if command.actuation is not None:
                act_state = command.actuation
                if (
                    isinstance(act_state, UniformWaveformState)
                    and act_state.frequency_hz is not None
                ):
                    next_phase = state.field_phase + jnp.asarray(
                        _TWO_PI, dtype=jnp.float64
                    ) * act_state.frequency_hz.astype(jnp.float64) * dt_arr.astype(
                        jnp.float64
                    )
                sample = provider.evaluate(pos[None, :], act_state, state.time)
                return sample, None, None, None, next_phase
            if command.field_amplitude_t is None:
                raise ValueError(
                    "UniformWaveformMagneticFieldProvider requires "
                    "command.field_amplitude_t or command.actuation."
                )
            freq_hz = (
                jnp.asarray(0.0, dtype=jnp.float64)
                if command.field_frequency_hz is None
                else command.field_frequency_hz.astype(jnp.float64)
            )
            wf_state = UniformWaveformState(
                command.field_amplitude_t,
                state.field_phase,
                frequency_hz=jnp.asarray(0.0, dtype=command.field_amplitude_t.dtype),
            )
            sample = provider.evaluate(
                pos[None, :], wf_state, jnp.asarray(0.0, dtype=state.time.dtype)
            )
            next_phase = state.field_phase + jnp.asarray(
                _TWO_PI, dtype=jnp.float64
            ) * freq_hz * dt_arr.astype(jnp.float64)
            return sample, None, None, None, next_phase

        act_state = (
            command.coil_currents
            if command.coil_currents is not None
            else command.actuation
        )
        sample = provider.evaluate(pos[None, :], act_state, state.time)
        src_pos = provider.source_positions(act_state)
        r_mag = _provider_characteristic_radius(provider)
        return sample, src_pos, r_mag, None, next_phase

    def _compute_wall_gap(
        self,
        pos_next: Array,
        contact_res: ImplicitConfinementStepResult | None,
        dtype: jnp.dtype,
        /,
    ) -> tuple[Array, Array]:
        """Return ``(min_gap_m, gap_over_spacing)`` with fallback when unconfined."""
        safe_ratio = jnp.asarray(
            max(
                self.validity_thresholds.min_wall_gap_over_spacing * 10.0,
                _SAFE_UNBOUNDED_RATIO,
            ),
            dtype=dtype,
        )
        if contact_res is not None:
            gap = contact_res.min_gap_m.astype(dtype)
            if self.surface_spacing_m is not None:
                return gap, gap / jnp.asarray(self.surface_spacing_m, dtype=dtype)
            return gap, safe_ratio
        if self.environment.vessel is not None:
            clearance = (
                -self.environment.vessel.signed_distance(pos_next[None, :])[0]
            ).astype(dtype)
            gap = clearance - jnp.asarray(0.5 * self.body.reference_length_m, dtype=dtype)
            if self.surface_spacing_m is not None:
                return gap, gap / jnp.asarray(self.surface_spacing_m, dtype=dtype)
            return gap, safe_ratio
        return jnp.asarray(_SAFE_UNBOUNDED_RATIO, dtype=dtype), safe_ratio

    def _build_step_validity(
        self,
        *,
        state_time: Array,
        next_kin: RigidBodyKinematics,
        field_sample: MagneticFieldSample,
        wrench_eval: MagneticWrenchEvaluation,
        hydro_res: GrandResistanceResult,
        rigid_res: RigidImplicitStepResult,
        contact_res: ImplicitConfinementStepResult | None,
        phase_obs: PhaseTrackingObservation,
        src_pos: Array | None,
        magnet_radius: Array | None,
        dtype: jnp.dtype,
    ) -> tuple[ValidityReport, Array]:
        pos_next = next_kin.position[0]
        vel_next = next_kin.velocity[0]
        omega_next = next_kin.angular_velocity[0]
        if self.environment.background_velocity_fn is not None:
            u_bg = self.environment.background_velocity_fn(state_time, pos_next).astype(
                dtype
            )
            v_rel = vel_next - u_bg
        else:
            v_rel = vel_next

        l_ref = jnp.asarray(self.body.reference_length_m, dtype=dtype)
        char_speed = jnp.maximum(
            safe_norm(v_rel),
            jnp.asarray(0.5, dtype=dtype) * l_ref * safe_norm(omega_next),
        )
        reynolds = (
            self.environment.fluid_density_kg_m3.astype(dtype)
            * char_speed
            * l_ref
            / self.environment.viscosity_pa_s.astype(dtype)
        )

        min_gap_m, gap_over_spacing = self._compute_wall_gap(pos_next, contact_res, dtype)

        one = jnp.asarray(1.0, dtype=dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        if field_sample.field_cancellation_ratio is not None:
            raw_ratio = field_sample.field_cancellation_ratio[0].astype(dtype)
            safe_r = jnp.maximum(raw_ratio, jnp.asarray(1.0e-30, dtype=dtype))
            cancel_ratio = one / safe_r
        else:
            cancel_ratio = one

        safe_dipole = jnp.asarray(
            max(
                self.validity_thresholds.min_dipole_near_field_ratio * 10.0,
                _SAFE_UNBOUNDED_RATIO,
            ),
            dtype=dtype,
        )
        if src_pos is not None and magnet_radius is not None:
            r_mag = magnet_radius.astype(dtype)
            dipole_ratio = safe_norm(pos_next - src_pos.astype(dtype)) / jnp.maximum(
                r_mag, jnp.asarray(1.0e-30, dtype=dtype)
            )
        else:
            dipole_ratio = safe_dipole

        touching_val = (
            zero if contact_res is None else jnp.where(contact_res.touching, one, zero)
        )
        unconverged_val = (
            zero if contact_res is None else jnp.where(contact_res.unconverged, one, zero)
        )
        stepped_out_val = jnp.where(phase_obs.stepped_out, one, zero)
        min_eig = hydro_res.min_eigenvalue.astype(dtype)

        observed_values = (
            reynolds,
            gap_over_spacing,
            phase_obs.phase_error_rad.astype(dtype),
            stepped_out_val,
            cancel_ratio,
            dipole_ratio,
            touching_val,
            unconverged_val,
            min_eig,
        )
        watches = tuple(
            evaluate_regime_watch(spec, value)
            for spec, value in zip(self.watch_specs, observed_values, strict=True)
        )
        headers: list[AdmissibilityHeader] = [
            _reduce_admissibility_scalar(field_sample.admissibility, dtype),
            _reduce_admissibility_scalar(wrench_eval.admissibility, dtype),
            _reduce_admissibility_scalar(hydro_res.admissibility, dtype),
            _reduce_admissibility_scalar(rigid_res.admissibility, dtype),
        ]
        if contact_res is not None:
            headers.append(_reduce_admissibility_scalar(contact_res.admissibility, dtype))
        combined_adm = combine_admissibility(headers, self.stepper_id)
        report = ValidityReport(
            self.stepper_id,
            watches,
            combined_adm,
            declared_assumptions=self.declared_assumptions,
            neglected_terms=self.neglected_terms,
        )
        return report, min_gap_m

    def _assemble_external_load(
        self,
        f_mag: Array,
        tau_mag: Array,
        command: MicrorobotCommand,
        body_geometry: CompiledGeometry | None,
        dtype: jnp.dtype,
        /,
    ) -> RigidBodyLoad:
        if body_geometry is not None:
            if self.rigid_stepper.regime == "inertial-implicit":
                raise ValueError(
                    "Live body_geometry override is supported only when "
                    "rigid_stepper.regime == 'overdamped'; under 'inertial-implicit', "
                    "static mass and inertia on rigid_stepper.bodies would desynchronize "
                    "from live body_geometry."
                )
            vol = body_geometry.mass_properties().volume.astype(dtype)
            body_mass = self.body.body_density_kg_m3.astype(dtype) * vol
        else:
            vol = self.body.body_volume_m3.astype(dtype)
            body_mass = self.body.body_mass_kg.astype(dtype)
        f_buoy = (
            body_mass - self.environment.fluid_density_kg_m3.astype(dtype) * vol
        ) * self.environment.gravity.astype(dtype)
        f_ext = f_mag + f_buoy
        tau_ext = tau_mag
        if command.external_wrench_6 is not None:
            extra = command.external_wrench_6.astype(dtype)
            f_ext = f_ext + extra[:3]
            tau_ext = tau_ext + extra[3:]
        return RigidBodyLoad(f_ext[None, :], tau_ext[None, :])

    def _resolve_confinement_step(
        self,
        state: MicrorobotState,
        hydro_res: GrandResistanceResult,
        rigid_res: RigidImplicitStepResult,
        dt_arr: Array,
        body_geometry: CompiledGeometry | None,
        /,
    ) -> tuple[RigidBodyKinematics, ImplicitConfinementStepResult | None]:
        if self.confinement_contact is None:
            return rigid_res.kinematics, None
        compliance_op = self.rigid_stepper.effective_compliance_operator(
            state.kinematics,
            hydro_res.resistance_6x6,
            dt_arr,
        )
        v_free_6 = jnp.concatenate(
            (
                rigid_res.kinematics.velocity[0],
                rigid_res.kinematics.angular_velocity[0],
            ),
            axis=0,
        )
        contact_res = self.confinement_contact.resolve_step(
            state.kinematics,
            v_free_6,
            compliance_op,
            dt_arr,
            body_geometry=body_geometry,
        )
        return contact_res.kinematics, contact_res

    @checked
    def step(
        self,
        state: MicrorobotState,
        command: MicrorobotCommand,
        dt: ArrayLike,
        /,
        *,
        key: PRNGKey | None = None,
        body_geometry: CompiledGeometry | None = None,
    ) -> MicrorobotStepResult:
        """Advance the microrobot by one coupled multiphysics time step.

        Live ``body_geometry`` override for shape differentiation is supported in
        ``"overdamped"`` hydrodynamic mode; passing ``body_geometry`` under
        ``"inertial-implicit"`` fails closed with ``ValueError`` because static
        rigid-body mass/inertia would desynchronize from the live geometry.
        """
        dtype = state.kinematics.position.dtype
        dt_arr = _as_real_float(dt, "dt").astype(dtype)
        if dt_arr.shape != ():
            raise ValueError(f"dt must be scalar, got shape {dt_arr.shape}.")

        pos = state.kinematics.position[0]
        quat = state.kinematics.orientation[0]

        field_sample, src_pos, magnet_radius, q_arm, next_phase = (
            self._sample_magnetic_source(state, command, dt_arr, pos)
        )
        wrench_eval = self.body.magnetic_response.evaluate(
            quat,
            field_sample,
            body_position_m=pos,
            source_position_m=src_pos,
        )
        f_mag = wrench_eval.force_n[0].astype(dtype)
        tau_mag = wrench_eval.torque_nm[0].astype(dtype)
        ext_load = self._assemble_external_load(
            f_mag, tau_mag, command, body_geometry, dtype
        )

        bg_fn = self.environment.background_velocity_fn
        bg_at_t = None if bg_fn is None else (lambda x: bg_fn(state.time, x))
        hydro_res = self.hydrodynamics.evaluate(
            pos,
            quat,
            background_velocity_fn=bg_at_t,
            geometry=body_geometry,
        )
        rigid_res = self.rigid_stepper.step(
            state.kinematics,
            hydro_res.resistance_6x6,
            dt_arr,
            external_load=ext_load,
            background_wrench=hydro_res.background_wrench_6,
            key=key,
        )
        next_kin, contact_res = self._resolve_confinement_step(
            state, hydro_res, rigid_res, dt_arr, body_geometry
        )

        phase_obs = _observe_body_magnetic_phase(
            self.body.magnetic_response,
            next_kin.orientation[0],
            field_sample.field_t[0].astype(dtype),
        )
        reciprocal_load: RigidBodyLoad | None = None
        if (
            isinstance(self.magnetic_source, PreparedRoboticMagnetRig)
            and q_arm is not None
        ):
            swimmer_mag_wrench = jnp.concatenate((f_mag, tau_mag), axis=0)
            reciprocal_load = self.magnetic_source.reciprocal_arm_load(
                q_arm, pos, swimmer_mag_wrench
            )

        validity, _ = self._build_step_validity(
            state_time=state.time,
            next_kin=next_kin,
            field_sample=field_sample,
            wrench_eval=wrench_eval,
            hydro_res=hydro_res,
            rigid_res=rigid_res,
            contact_res=contact_res,
            phase_obs=phase_obs,
            src_pos=src_pos,
            magnet_radius=magnet_radius,
            dtype=dtype,
        )
        next_state = MicrorobotState(
            state.time.astype(dtype) + dt_arr,
            next_kin,
            field_phase=next_phase,
        )
        return MicrorobotStepResult(
            state=next_state,
            field_sample=field_sample,
            magnetic_wrench=wrench_eval,
            hydrodynamics=hydro_res,
            rigid_step=rigid_res,
            confinement_contact=contact_res,
            phase_observation=phase_obs,
            reciprocal_arm_load=reciprocal_load,
            validity=validity,
        )

    @checked
    def rollout(
        self,
        initial_state: MicrorobotState,
        commands: MicrorobotCommand | Sequence[MicrorobotCommand],
        dt: ArrayLike,
        num_steps: int,
        /,
        *,
        checkpointed: bool = False,
        checkpoint_block_size: int | None = None,
        key: PRNGKey | None = None,
        body_geometry: CompiledGeometry | None = None,
    ) -> MicrorobotRolloutResult:
        """Roll out ``num_steps`` via ``lax.scan`` or block ``checkpointed_scan``."""
        count = positive_integer(num_steps, "num_steps")
        if not isinstance(checkpointed, bool):
            raise TypeError("checkpointed must be a bool.")
        batched_commands = _prepare_rollout_commands(commands, count)
        step_indices = jnp.arange(count, dtype=jnp.int32)
        step_keys = None if key is None else jax.random.split(key, count)

        def scan_body(
            carry: MicrorobotState,
            step_input: tuple[Array, MicrorobotCommand, PRNGKey | None],
        ) -> tuple[
            MicrorobotState,
            tuple[
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                tuple[Array, ...],
                Array,
                Array,
            ],
        ]:
            _, step_cmd, step_key = step_input
            res = self.step(
                carry,
                step_cmd,
                dt,
                key=step_key,
                body_geometry=body_geometry,
            )
            dtype = res.state.kinematics.position.dtype
            min_gap, _ = self._compute_wall_gap(
                res.state.kinematics.position[0],
                res.confinement_contact,
                dtype,
            )
            touching = (
                jnp.asarray(False, dtype=jnp.bool_)
                if res.confinement_contact is None
                else res.confinement_contact.touching
            )
            watch_obs = tuple(watch.observed_value for watch in res.validity.watches)
            record = (
                res.state.time,
                res.state.kinematics.position[0],
                res.state.kinematics.velocity[0],
                res.state.kinematics.orientation[0],
                res.state.kinematics.angular_velocity[0],
                res.phase_observation.phase_error_rad,
                res.phase_observation.stepped_out,
                touching,
                min_gap,
                watch_obs,
                res.validity.admissibility.margin,
                res.validity.admissibility.reason_bits,
            )
            return res.state, record

        xs = (step_indices, batched_commands, step_keys)
        if checkpointed:
            block = (
                max(1, int(math.isqrt(count)))
                if checkpoint_block_size is None
                else positive_integer(checkpoint_block_size, "checkpoint_block_size")
            )
            final_state, stacked = checkpointed_scan(
                scan_body,
                initial_state,
                xs,
                length=count,
                mode="block",
                block_size=block,
            )
        else:
            final_state, stacked = jax.lax.scan(
                scan_body, initial_state, xs, length=count
            )

        (
            times,
            positions,
            velocities,
            orientations,
            angular_velocities,
            phase_errors,
            stepped_out,
            touching,
            min_gaps,
            stacked_watch_obs,
            stacked_margins,
            stacked_reasons,
        ) = stacked
        summary_validity = _aggregate_rollout_validity(
            self.stepper_id,
            self.watch_specs,
            stacked_watch_obs,
            stacked_margins,
            stacked_reasons,
            self.declared_assumptions,
            self.neglected_terms,
        )
        return MicrorobotRolloutResult(
            final_state=final_state,
            times=times,
            positions=positions,
            velocities=velocities,
            orientations=orientations,
            angular_velocities=angular_velocities,
            phase_errors_rad=phase_errors,
            stepped_out=stepped_out,
            contact_touching=touching,
            min_gaps_m=min_gaps,
            validity=summary_validity,
        )


__all__ = [
    "MagneticPhaseRegime",
    "MagneticSource",
    "MicrorobotCommand",
    "MicrorobotRolloutResult",
    "MicrorobotSimulationPlan",
    "MicrorobotState",
    "MicrorobotStepResult",
    "MicrorobotValidityThresholds",
    "PhaseTrackingObservation",
    "PreparedMicrorobotStepper",
    "RolloutStepDim",
    "observe_magnetic_phase",
]
