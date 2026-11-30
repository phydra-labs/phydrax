#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Microrobotics step-out analysis, closed-loop control, and discrete-plant adapter."""

from __future__ import annotations

import math
from typing import Any, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._admissibility import AdmissibilityHeader, domain_guard, safe_norm
from ..._array_tree import ArrayPyTreeSchema
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._identity import ExecutableSignature, NumericRevision, SemanticProvenance
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import (
    canonical_identifier,
    finite_real_scalar,
    positive_finite_float,
    positive_integer,
)
from ...dynamics._plant import (
    AbstractDiscretePlant,
    PlantParameters,
    PlantProposal,
    PlantStepContext,
)
from ...electromagnetics._magnetostatics_core import MagneticFieldSample
from ...electromagnetics._magnetostatics_emns import EMNSFieldProvider
from ...electromagnetics._magnetostatics_providers import (
    AffineCoilFieldProvider,
    BiotSavartCoilFieldProvider,
    FinitePermanentMagnetFieldProvider,
    MovingMagnetState,
    PointDipoleMagneticFieldProvider,
    UniformWaveformMagneticFieldProvider,
)
from ...electromagnetics._magnetostatics_response import (
    PermanentMagnetResponsePlan,
)
from ...linalg import (
    DenseCholesky,
    DenseLinearOperator,
    DenseLU,
    DifferentiationPolicy,
    FailurePolicy,
    LinearDerivativeSolvePolicy,
    LinearSolvePolicy,
    LinearSystem,
    OperatorProperties,
    solve,
)
from ...typing import (
    AnyDim,
    Bool,
    checked,
    ConvertibleToArray,
    Float,
    Float64,
    Identifier,
    parse,
    Scalar,
)
from ._actuation_rig import PreparedRoboticMagnetRig
from ._assembly import MagneticResponsePlan
from ._step import (
    MagneticPhaseRegime,
    MicrorobotCommand,
    MicrorobotState,
    observe_magnetic_phase,
    PhaseTrackingObservation,
    PreparedMicrorobotStepper,
)


type ObservationSource = Literal["ground-truth", "estimated-imaging"]

_HIGHEST = jax.lax.Precision.HIGHEST
_TWO_PI = 2.0 * math.pi
_SPD_PROPERTIES = OperatorProperties(
    self_adjoint=True,
    positive_definite=True,
    evidence={"self_adjoint": "construction", "positive_definite": "construction"},
)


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


def _normalize_unit_vec3(
    value: ConvertibleToArray, name: str, dtype: jnp.dtype, /
) -> Array:
    vec = _as_real_float(value, name).astype(dtype)
    if vec.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {vec.shape}.")
    norm = safe_norm(vec)
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    safe_n = jnp.where(norm > eps, norm, jnp.asarray(1.0, dtype=dtype))
    return vec / safe_n


def _transverse_orthonormal_pair(axis: Array, /) -> tuple[Array, Array]:
    """Build deterministic orthonormal ``(u1, u2)`` orthogonal to ``axis``."""
    dtype = axis.dtype
    eye3 = jnp.eye(3, dtype=dtype)
    min_idx = jnp.argmin(jnp.abs(axis))
    ref = eye3[min_idx]
    proj = ref - jnp.sum(ref * axis) * axis
    u1 = proj / safe_norm(proj)
    u2 = jnp.cross(axis, u1)
    return u1, u2


def _solve_dense_lu(matrix: Array, rhs: Array, problem_id: str, /) -> Array:
    policy = LinearSolvePolicy(
        DenseLU(),
        differentiation=DifferentiationPolicy("mathematical"),
        derivative_solve=LinearDerivativeSolvePolicy(route="primal-factors"),
        failure=FailurePolicy("status"),
    )
    res = solve(
        LinearSystem(
            DenseLinearOperator(matrix, operator_id=problem_id), problem_id=problem_id
        ),
        rhs,
        policy=policy,
    )
    return jnp.asarray(res.value, dtype=matrix.dtype)


def _max_magnetic_torque_about_axis(
    magnetic_response: MagneticResponsePlan,
    field_amplitude_t: Array,
    spin_axis: Array,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array, MagneticPhaseRegime]:
    """Return ``(tau_max_nm, axial_moment, regime)`` for transverse rotating field."""
    zero = jnp.asarray(0.0, dtype=dtype)
    if isinstance(magnetic_response, PermanentMagnetResponsePlan):
        moment = magnetic_response.moment_body_a_m2.astype(dtype)
        m_par = jnp.sum(moment * spin_axis)
        m_perp = moment - m_par * spin_axis
        tau_max = safe_norm(m_perp) * field_amplitude_t
        return tau_max, m_par, "permanent"

    if magnetic_response.is_isotropic_sphere:
        return zero, zero, "superparamagnetic"

    u1, u2 = _transverse_orthonormal_pair(spin_axis)
    num_angles = 32
    thetas = jnp.linspace(
        zero, jnp.asarray(math.pi, dtype=dtype), num_angles, endpoint=False
    )
    b_vecs = field_amplitude_t * (
        jnp.cos(thetas)[:, None] * u1[None, :] + jnp.sin(thetas)[:, None] * u2[None, :]
    )
    grad_zeros = jnp.zeros((num_angles, 3, 3), dtype=dtype)
    zeros_n = jnp.zeros((num_angles,), dtype=dtype)
    status_zeros = jnp.zeros((num_angles,), dtype=jnp.uint32)
    adm = AdmissibilityHeader(
        jnp.ones((num_angles,), dtype=dtype),
        status_zeros,
        magnetic_response.plan_id,
        "step-out-superparamagnetic-probe",
    )
    sample = MagneticFieldSample(
        field_t=b_vecs,
        gradient_t_per_m=grad_zeros,
        hessian_t_per_m2=None,
        divergence_residual=zeros_n,
        curl_residual=zeros_n,
        field_cancellation_ratio=None,
        status_bits=status_zeros,
        admissibility=adm,
    )
    id_quat = jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=dtype)
    wrench = magnetic_response.evaluate(id_quat, sample)
    axial_torques = jnp.abs(
        jnp.sum(wrench.torque_nm.astype(dtype) * spin_axis[None, :], axis=-1)
    )
    return jnp.max(axial_torques), zero, "superparamagnetic"


# ---------------------------------------------------------------------------
# 1. Step-out frequency analysis
# ---------------------------------------------------------------------------


@final
class StepOutAnalysis(StrictModule, NonTrainableState):
    """Closed-form synchronous step-out frequency and Adler speed/wobble sweep."""

    __strict_contract__ = True

    step_out_frequency_hz: Float[Scalar]
    optimal_frequency_hz: Float[Scalar]
    max_magnetic_torque_nm: Float[Scalar]
    effective_rotational_drag: Float[Scalar]
    frequencies_hz: Float[AnyDim]
    forward_speeds_m_s: Float[AnyDim]
    wobble_angles_rad: Float[AnyDim]
    regime: MagneticPhaseRegime = eqx.field(static=True)


@checked
def analyze_step_out(
    resistance_6x6: ConvertibleToArray,
    magnetic_response: MagneticResponsePlan,
    field_amplitude_t: ConvertibleToArray,
    /,
    *,
    spin_axis: ConvertibleToArray = (1.0, 0.0, 0.0),
    frequencies_hz: ConvertibleToArray | None = None,
) -> StepOutAnalysis:
    """Compute exact Schur-complement synchronous step-out and asynchronous speed curve.

    Uses ``R_RR_eff = R_RR - R_RT R_TT^{-1} R_TR`` (solved via ``phydrax.linalg.solve``),
    ``omega_so = tau_max / (e_s^T R_RR_eff e_s)``, synchronous speed
    ``v_sync(omega) = |(-R_TT^{-1} R_TR e_s) . e_s| * omega`` for ``omega <= omega_so``,
    and exact time-averaged asynchronous spin rate
    ``omega_avg = omega - sqrt(omega^2 - omega_so^2)`` for ``omega > omega_so``.
    """
    r_mat = _as_real_float(resistance_6x6, "resistance_6x6")
    if r_mat.shape != (6, 6):
        raise ValueError(f"resistance_6x6 must have shape (6, 6), got {r_mat.shape}.")
    b0 = _as_real_float(field_amplitude_t, "field_amplitude_t")
    if b0.shape != ():
        raise ValueError(f"field_amplitude_t must be scalar, got shape {b0.shape}.")

    dtype = jnp.result_type(r_mat.dtype, b0.dtype)
    r_mat = r_mat.astype(dtype)
    b0 = jnp.maximum(b0.astype(dtype), jnp.asarray(0.0, dtype=dtype))
    e_s = _normalize_unit_vec3(spin_axis, "spin_axis", dtype)

    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    two_pi = jnp.asarray(_TWO_PI, dtype=dtype)

    r_tt = r_mat[:3, :3]
    r_tr = r_mat[:3, 3:]
    r_rt = r_mat[3:, :3]
    r_rr = r_mat[3:, 3:]

    max_tt = jnp.max(jnp.abs(r_tt))
    s_tt = jax.lax.stop_gradient(jnp.where(max_tt > tiny, max_tt, one))
    x_tr = _solve_dense_lu(r_tt / s_tt, r_tr / s_tt, "step-out-schur-tt")
    r_rr_eff = r_rr - jnp.matmul(r_rt, x_tr, precision=_HIGHEST)
    r_spin_eff = jnp.sum(e_s * jnp.matmul(r_rr_eff, e_s, precision=_HIGHEST))

    tau_max, m_par, regime = _max_magnetic_torque_about_axis(
        magnetic_response, b0, e_s, dtype
    )

    valid_drag = r_spin_eff > tiny
    safe_drag = domain_guard(valid_drag, r_spin_eff, one)
    omega_so = jnp.where(valid_drag, tau_max / safe_drag, zero)
    f_so = omega_so / two_pi

    if frequencies_hz is None:
        f_max = jnp.where(f_so > zero, jnp.asarray(2.0, dtype=dtype) * f_so, one)
        freqs = jnp.linspace(zero, f_max, 64, dtype=dtype)
    else:
        freqs = _as_real_float(frequencies_hz, "frequencies_hz").astype(dtype)
        if freqs.ndim != 1 or freqs.shape[0] < 1:
            raise ValueError(
                f"frequencies_hz must be a non-empty 1-D array, got shape {freqs.shape}."
            )

    omegas = two_pi * jnp.maximum(freqs, zero)
    above = omegas > omega_so
    diff_sq = jnp.where(above, omegas * omegas - omega_so * omega_so, one)
    omega_avg = jnp.where(above, omegas - jnp.sqrt(diff_sq), omegas)

    v_per_omega = jnp.sum((-jnp.matmul(x_tr, e_s, precision=_HIGHEST)) * e_s)
    forward_speeds = jnp.abs(v_per_omega) * omega_avg

    max_rr = jnp.max(jnp.abs(r_rr_eff))
    s_rr = jax.lax.stop_gradient(jnp.where(max_rr > tiny, max_rr, one))
    u_rot = _solve_dense_lu(r_rr_eff / s_rr, e_s, "step-out-wobble-axis")
    axis_tilt = jnp.arctan2(
        safe_norm(jnp.cross(u_rot, e_s)), jnp.abs(jnp.sum(u_rot * e_s))
    )
    r_trans = jnp.maximum(
        jnp.asarray(0.5, dtype=dtype) * (jnp.trace(r_rr_eff) - r_spin_eff),
        zero,
    )
    abs_m_par = jnp.abs(m_par)
    has_axial_moment = abs_m_par > tiny
    wobble_num = abs_m_par * b0
    wobble_den = r_trans * omega_avg
    wobble_max = jnp.maximum(wobble_num, wobble_den)
    wobble_nonzero = wobble_max > tiny
    wobble_scale = jax.lax.stop_gradient(jnp.where(wobble_nonzero, wobble_max, one))
    wobble_prec = jnp.where(
        wobble_nonzero,
        jnp.arctan2(
            jnp.where(wobble_nonzero, wobble_num / wobble_scale, zero),
            jnp.where(wobble_nonzero, wobble_den / wobble_scale, one),
        ),
        zero,
    )
    half_pi = jnp.asarray(0.5 * math.pi, dtype=dtype)
    wobble_angles = jnp.where(
        has_axial_moment,
        jnp.minimum(axis_tilt + wobble_prec, half_pi),
        jnp.broadcast_to(axis_tilt, freqs.shape),
    )

    return StepOutAnalysis(
        step_out_frequency_hz=f_so,
        optimal_frequency_hz=f_so,
        max_magnetic_torque_nm=tau_max,
        effective_rotational_drag=r_spin_eff,
        frequencies_hz=freqs,
        forward_speeds_m_s=forward_speeds,
        wobble_angles_rad=wobble_angles,
        regime=regime,
    )


# ---------------------------------------------------------------------------
# 2. Closed-loop step-out avoidance governor
# ---------------------------------------------------------------------------


def _nonnegative_finite_float(value: object, name: str, /) -> float:
    result = finite_real_scalar(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return result


@final
class StepOutGovernorCommand(StrictModule):
    """Governed magnetic drive frequency and amplitude with phase-margin evidence."""

    __strict_contract__ = True

    frequency_hz: Float[Scalar]
    amplitude_t: Float[Scalar]
    throttled: Bool[Scalar]
    phase_margin_rad: Float[Scalar]


@final
class StepOutAvoidanceController(StrictModule, NonTrainableState):
    """Closed-loop frequency/amplitude governor maintaining synchronous phase margin."""

    __strict_contract__ = True

    step_out_frequency_hz: Float[Scalar]
    safety_margin: float = eqx.field(static=True)
    target_phase_lag_rad: float = eqx.field(static=True)
    min_frequency_hz: float = eqx.field(static=True)
    throttle_gain: float = eqx.field(static=True)
    max_field_amplitude_t: float | None = eqx.field(static=True)
    controller_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        step_out_frequency_hz: ConvertibleToArray,
        *,
        safety_margin: float = 0.85,
        target_phase_lag_rad: float = 0.35 * math.pi,
        min_frequency_hz: float = 0.0,
        throttle_gain: float = 0.5,
        max_field_amplitude_t: float | None = None,
        controller_id: str | None = None,
    ) -> None:
        f_so = _as_real_float(step_out_frequency_hz, "step_out_frequency_hz")
        if f_so.shape != ():
            raise ValueError(
                f"step_out_frequency_hz must be scalar, got shape {f_so.shape}."
            )
        margin = positive_finite_float(safety_margin, "safety_margin")
        if margin >= 1.0:
            raise ValueError("safety_margin must lie strictly in (0, 1).")
        target_lag = positive_finite_float(target_phase_lag_rad, "target_phase_lag_rad")
        if target_lag >= 0.5 * math.pi:
            raise ValueError("target_phase_lag_rad must be strictly less than pi/2.")
        min_freq = _nonnegative_finite_float(min_frequency_hz, "min_frequency_hz")
        gain = _nonnegative_finite_float(throttle_gain, "throttle_gain")
        max_amp = (
            None
            if max_field_amplitude_t is None
            else positive_finite_float(max_field_amplitude_t, "max_field_amplitude_t")
        )
        generated_id = canonical_fingerprint(
            {
                "kind": "step-out-avoidance-controller",
                "safety_margin": margin,
                "target_phase_lag_rad": target_lag,
                "min_frequency_hz": min_freq,
                "throttle_gain": gain,
                "max_field_amplitude_t": max_amp,
            }
        )
        self.step_out_frequency_hz = f_so
        self.safety_margin = margin
        self.target_phase_lag_rad = target_lag
        self.min_frequency_hz = min_freq
        self.throttle_gain = gain
        self.max_field_amplitude_t = max_amp
        self.controller_id = (
            generated_id
            if controller_id is None
            else canonical_identifier(controller_id, "controller_id")
        )

    @checked
    def compute_command(
        self,
        desired_frequency_hz: ConvertibleToArray,
        phase_observation: PhaseTrackingObservation,
        /,
        *,
        desired_amplitude_t: ConvertibleToArray,
    ) -> StepOutGovernorCommand:
        """Compute governed frequency and field amplitude from observed phase lag."""
        f_des = _as_real_float(desired_frequency_hz, "desired_frequency_hz")
        b_des = _as_real_float(desired_amplitude_t, "desired_amplitude_t")
        if f_des.shape != () or b_des.shape != ():
            raise ValueError(
                "desired_frequency_hz and desired_amplitude_t must be scalar."
            )

        dtype = jnp.result_type(
            f_des.dtype,
            b_des.dtype,
            self.step_out_frequency_hz.dtype,
            phase_observation.phase_error_rad.dtype,
        )
        f_des = f_des.astype(dtype)
        b_des = jnp.maximum(b_des.astype(dtype), jnp.asarray(0.0, dtype=dtype))
        f_so = self.step_out_frequency_hz.astype(dtype)
        phase_err = phase_observation.phase_error_rad.astype(dtype)

        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        lag_limit_val = (
            0.5 * math.pi if phase_observation.regime == "permanent" else 0.25 * math.pi
        )
        lag_limit = jnp.asarray(lag_limit_val, dtype=dtype)
        target_lag = jnp.asarray(
            min(self.target_phase_lag_rad, 0.85 * lag_limit_val), dtype=dtype
        )
        margin_band = jnp.maximum(
            lag_limit - target_lag, jnp.asarray(1.0e-6, dtype=dtype)
        )

        f_ceiling = jnp.asarray(self.safety_margin, dtype=dtype) * f_so
        f_min = jnp.asarray(self.min_frequency_hz, dtype=dtype)
        f_clamped = jnp.clip(f_des, f_min, jnp.maximum(f_ceiling, f_min))

        excess_lag = jnp.maximum(phase_err - target_lag, zero)
        norm_excess = excess_lag / margin_band
        throttle_scale = one / (
            one + jnp.asarray(self.throttle_gain, dtype=dtype) * norm_excess
        )
        throttle_scale = jnp.where(
            phase_observation.stepped_out,
            jnp.minimum(throttle_scale, jnp.asarray(0.5, dtype=dtype)),
            throttle_scale,
        )
        f_cmd = jnp.maximum(f_min, f_clamped * throttle_scale)

        if self.max_field_amplitude_t is not None:
            b_cap = jnp.asarray(self.max_field_amplitude_t, dtype=dtype)
            boost = one + jnp.asarray(0.5, dtype=dtype) * norm_excess
            b_cmd = jnp.minimum(b_des * boost, b_cap)
        else:
            b_cmd = b_des

        throttled = (f_cmd < f_des) | phase_observation.stepped_out
        phase_margin = lag_limit - phase_err
        return StepOutGovernorCommand(
            frequency_hz=f_cmd,
            amplitude_t=b_cmd,
            throttled=throttled,
            phase_margin_rad=phase_margin,
        )


# ---------------------------------------------------------------------------
# 3. Operational-space damped-least-squares + S^2 axial-dipole arm controller
# ---------------------------------------------------------------------------


@final
class ArmMagnetTrackingResult(StrictModule):
    """Tracking update, pose/alignment errors, and declared observation provenance."""

    __strict_contract__ = True

    arm_configuration: Float[AnyDim]
    joint_delta: Float[AnyDim]
    magnet_position_m: Float[Literal[3]]
    dipole_axis_world: Float[Literal[3]]
    position_error_m: Float[Scalar]
    alignment_error_rad: Float[Scalar]
    observation_source: ObservationSource = eqx.field(static=True)
    converged: Bool[Scalar]


@final
class ArmMagnetTrackingController(StrictModule, NonTrainableState):
    """Operational-space DLS + ``S^2`` axial-dipole alignment tracking controller."""

    __strict_contract__ = True

    rig: PreparedRoboticMagnetRig
    observation_source: ObservationSource = eqx.field(static=True)
    standoff_distance_m: float = eqx.field(static=True)
    standoff_direction: Float64[Literal[3]]
    position_weight: float = eqx.field(static=True)
    alignment_weight: float = eqx.field(static=True)
    damping: float = eqx.field(static=True)
    max_step_rad: float = eqx.field(static=True)
    iterations: int = eqx.field(static=True)
    position_tolerance_m: float = eqx.field(static=True)
    alignment_tolerance_rad: float = eqx.field(static=True)
    controller_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        rig: PreparedRoboticMagnetRig,
        *,
        observation_source: ObservationSource,
        standoff_distance_m: float = 0.05,
        standoff_direction: ConvertibleToArray = (0.0, 0.0, 1.0),
        position_weight: float = 1.0,
        alignment_weight: float = 0.1,
        damping: float = 1.0e-3,
        max_step_rad: float = 0.5,
        iterations: int = 12,
        position_tolerance_m: float = 1.0e-3,
        alignment_tolerance_rad: float = 0.05,
        controller_id: str | None = None,
    ) -> None:
        obs_src = parse(observation_source, ObservationSource, "observation_source")
        standoff = positive_finite_float(standoff_distance_m, "standoff_distance_m")
        dir_np = np.asarray(standoff_direction, dtype=np.float64)
        if dir_np.shape != (3,) or not bool(np.all(np.isfinite(dir_np))):
            raise ValueError("standoff_direction must be a finite three-vector.")
        dir_norm = float(np.linalg.norm(dir_np))
        if not math.isfinite(dir_norm) or dir_norm <= 0.0:
            raise ValueError("standoff_direction must have positive length.")
        unit_dir_np = dir_np / dir_norm

        pos_w = positive_finite_float(position_weight, "position_weight")
        align_w = positive_finite_float(alignment_weight, "alignment_weight")
        damp = positive_finite_float(damping, "damping")
        max_step = positive_finite_float(max_step_rad, "max_step_rad")
        iters = positive_integer(iterations, "iterations")
        pos_tol = positive_finite_float(position_tolerance_m, "position_tolerance_m")
        align_tol = positive_finite_float(
            alignment_tolerance_rad, "alignment_tolerance_rad"
        )

        generated_id = canonical_fingerprint(
            {
                "kind": "arm-magnet-tracking-controller",
                "rig_id": rig.rig_id,
                "observation_source": obs_src,
                "standoff_distance_m": standoff,
                "standoff_direction": array_tree_fingerprint(unit_dir_np),
                "position_weight": pos_w,
                "alignment_weight": align_w,
                "damping": damp,
                "max_step_rad": max_step,
                "iterations": iters,
                "position_tolerance_m": pos_tol,
                "alignment_tolerance_rad": align_tol,
            }
        )
        self.rig = rig
        self.observation_source = obs_src
        self.standoff_distance_m = standoff
        self.standoff_direction = jnp.asarray(unit_dir_np, dtype=jnp.float64)
        self.position_weight = pos_w
        self.alignment_weight = align_w
        self.damping = damp
        self.max_step_rad = max_step
        self.iterations = iters
        self.position_tolerance_m = pos_tol
        self.alignment_tolerance_rad = align_tol
        self.controller_id = (
            generated_id
            if controller_id is None
            else canonical_identifier(controller_id, "controller_id")
        )

    def track(
        self,
        q_arm: ArrayLike,
        observed_target_pos_m: ConvertibleToArray,
        desired_dipole_axis: ConvertibleToArray,
        /,
        *,
        standoff_direction: ConvertibleToArray | None = None,
    ) -> ArmMagnetTrackingResult:
        """Compute joint update aligning magnet standoff and ``S^2`` dipole axis."""
        articulation = self.rig.robot.articulation
        dtype = articulation.reference_position.dtype
        q0 = jnp.asarray(q_arm, dtype=dtype)
        if q0.shape != (articulation.nq,):
            raise ValueError(
                f"q_arm must have shape ({articulation.nq},); got {q0.shape}."
            )
        target = _as_real_float(observed_target_pos_m, "observed_target_pos_m").astype(
            dtype
        )
        if target.shape != (3,):
            raise ValueError(
                f"observed_target_pos_m must have shape (3,), got {target.shape}."
            )
        d_des = _normalize_unit_vec3(desired_dipole_axis, "desired_dipole_axis", dtype)
        s_dir = (
            self.standoff_direction.astype(dtype)
            if standoff_direction is None
            else _normalize_unit_vec3(standoff_direction, "standoff_direction", dtype)
        )
        p_des = target + jnp.asarray(self.standoff_distance_m, dtype=dtype) * s_dir
        m_local = self.rig.dipole_axis_local.astype(dtype)
        w_p = jnp.asarray(math.sqrt(self.position_weight), dtype=dtype)
        w_a = jnp.asarray(math.sqrt(self.alignment_weight), dtype=dtype)
        damp_eye = jnp.asarray(self.damping, dtype=dtype) * jnp.eye(
            articulation.nq, dtype=dtype
        )
        max_step = jnp.asarray(self.max_step_rad, dtype=dtype)
        eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)

        def residual_fn(q: Array) -> Array:
            p_wm, _, r_wm = self.rig.magnet_world_pose(q)
            m_world = jnp.matmul(r_wm, m_local, precision=_HIGHEST)
            e_pos = w_p * (p_wm - p_des)
            e_dir = w_a * (m_world - d_des)
            return jnp.concatenate((e_pos, e_dir), axis=0)

        chol_policy = LinearSolvePolicy(
            DenseCholesky(),
            differentiation=DifferentiationPolicy("mathematical"),
            derivative_solve=LinearDerivativeSolvePolicy(route="primal-factors"),
            failure=FailurePolicy("status"),
        )

        def dls_step(_idx: int, q_curr: Array) -> Array:
            res = residual_fn(q_curr)
            jac = jax.jacfwd(residual_fn)(q_curr)
            jt = jnp.swapaxes(jac, -1, -2)
            normal_mat = jnp.matmul(jt, jac, precision=_HIGHEST) + damp_eye
            rhs = -jnp.matmul(jt, res, precision=_HIGHEST)
            op = DenseLinearOperator(
                normal_mat,
                properties=_SPD_PROPERTIES,
                operator_id=f"{self.controller_id}:dls",
            )
            solved = solve(
                LinearSystem(op, problem_id=f"{self.controller_id}:dls"),
                rhs,
                policy=chol_policy,
            )
            dq = jnp.asarray(solved.value, dtype=dtype)
            dq_norm = safe_norm(dq)
            scale = jnp.where(
                dq_norm > max_step,
                max_step / jnp.maximum(dq_norm, eps),
                one,
            )
            dq_clamped = jnp.where(
                jnp.all(solved.successful), scale * dq, jnp.zeros_like(dq)
            )
            return articulation.integrate_configuration(q_curr, dq_clamped, one)

        q_final = jax.lax.fori_loop(0, self.iterations, dls_step, q0)
        p_final, _, r_final = self.rig.magnet_world_pose(q_final)
        m_final = jnp.matmul(r_final, m_local, precision=_HIGHEST)
        pos_err = safe_norm(p_final - p_des)
        align_err = jnp.arctan2(
            safe_norm(jnp.cross(m_final, d_des)),
            jnp.sum(m_final * d_des),
        )
        converged = (
            jnp.isfinite(pos_err)
            & jnp.isfinite(align_err)
            & (pos_err <= jnp.asarray(self.position_tolerance_m, dtype=dtype))
            & (align_err <= jnp.asarray(self.alignment_tolerance_rad, dtype=dtype))
        )
        return ArmMagnetTrackingResult(
            arm_configuration=q_final,
            joint_delta=articulation.configuration_difference(q0, q_final),
            magnet_position_m=p_final,
            dipole_axis_world=m_final,
            position_error_m=pos_err,
            alignment_error_rad=align_err,
            observation_source=self.observation_source,
            converged=converged,
        )


# ---------------------------------------------------------------------------
# 4. Canonical AbstractDiscretePlant adapter
# ---------------------------------------------------------------------------


@final
class MicrorobotPlantParameters(StrictModule):
    """Dynamic parameters exposed through ``MicrorobotPlantAdapter``."""

    __strict_contract__ = True

    gravity: Float64[Literal[3]]

    def __init__(self, gravity: ConvertibleToArray = (0.0, 0.0, 0.0)) -> None:
        arr = _as_real_float(gravity, "gravity").astype(jnp.float64)
        if arr.shape != (3,):
            raise ValueError(f"gravity must have shape (3,), got {arr.shape}.")
        self.gravity = arr


@final
class MicrorobotPlantResetEvidence(StrictModule, NonTrainableState):
    """Reset evidence payload for ``MicrorobotPlantAdapter``."""

    __strict_contract__ = True

    plant_id: Identifier = eqx.field(static=True)


def _default_command_template(stepper: PreparedMicrorobotStepper, /) -> MicrorobotCommand:
    src = stepper.magnetic_source
    if isinstance(src, PreparedRoboticMagnetRig):
        return MicrorobotCommand(
            arm_configuration=src.robot.articulation.zero_configuration()
        )
    if isinstance(src, UniformWaveformMagneticFieldProvider):
        return MicrorobotCommand(
            field_amplitude_t=jnp.asarray(0.0, dtype=jnp.float64),
            field_frequency_hz=jnp.asarray(0.0, dtype=jnp.float64),
        )
    if isinstance(
        src, (EMNSFieldProvider, AffineCoilFieldProvider, BiotSavartCoilFieldProvider)
    ):
        return MicrorobotCommand(
            coil_currents=jnp.zeros((src.channel_count,), dtype=jnp.float64)
        )
    if isinstance(
        src, (PointDipoleMagneticFieldProvider, FinitePermanentMagnetFieldProvider)
    ):
        return MicrorobotCommand(
            actuation=MovingMagnetState(
                jnp.zeros((3,), dtype=jnp.float64),
                jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=jnp.float64),
            )
        )
    raise ValueError(
        "Provide an explicit command_template for custom AbstractMagneticFieldProvider "
        f"of type {type(src).__name__}."
    )


@final
class MicrorobotPlantAdapter(AbstractDiscretePlant, NonTrainableState):
    """Canonical ``phydrax.dynamics.AbstractDiscretePlant`` wrapper for microrobots."""

    __strict_contract__ = True

    stepper: PreparedMicrorobotStepper
    initial_state: MicrorobotState
    default_parameters: MicrorobotPlantParameters
    state_schema: ArrayPyTreeSchema
    control_schema: ArrayPyTreeSchema | None
    parameter_schema: ArrayPyTreeSchema
    reset_fallback: MicrorobotState
    semantic_provenance: SemanticProvenance
    numeric_revision: NumericRevision
    execution_signature: ExecutableSignature
    require_finite_state: bool = eqx.field(static=True)
    require_finite_controls: bool = eqx.field(static=True)
    require_finite_parameters: bool = eqx.field(static=True)
    plant_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        stepper: PreparedMicrorobotStepper,
        *,
        initial_state: MicrorobotState | None = None,
        command_template: MicrorobotCommand | None = None,
        plant_id: str | None = None,
    ) -> None:
        init_state = stepper.initial_state() if initial_state is None else initial_state
        cmd_template = (
            _default_command_template(stepper)
            if command_template is None
            else command_template
        )
        params = MicrorobotPlantParameters(stepper.environment.gravity)

        state_schema = ArrayPyTreeSchema.from_tree(init_state, case_ndim=0)
        control_schema = (
            None
            if not jax.tree.leaves(cmd_template)
            else ArrayPyTreeSchema.from_tree(cmd_template, case_ndim=0)
        )
        parameter_schema = ArrayPyTreeSchema.from_tree(params, case_ndim=0)

        semantic = SemanticProvenance(
            {
                "kind": "microrobot-discrete-plant",
                "regime": stepper.rigid_stepper.regime,
                "has_confinement_contact": stepper.confinement_contact is not None,
                "state_schema": state_schema.content_id,
                "control_schema": (
                    None if control_schema is None else control_schema.content_id
                ),
                "parameter_schema": parameter_schema.content_id,
            }
        )
        numeric = NumericRevision(
            semantic,
            {
                "stepper": stepper.stepper_id,
                "initial_state": init_state,
                "gravity": params.gravity,
            },
        )
        dtype = np.dtype(init_state.kinematics.position.dtype)
        signature = ExecutableSignature(
            shapes={
                "position": tuple(init_state.kinematics.position.shape),
                "orientation": tuple(init_state.kinematics.orientation.shape),
                "gravity": tuple(params.gravity.shape),
            },
            dtypes={"mechanics": dtype, "field_phase": np.dtype(np.float64)},
            space_ids={"stepper": stepper.stepper_id},
            topology_ids={
                "body": stepper.body.spec_id,
                "env": stepper.environment.spec_id,
            },
            capacities={"body_count": 1, "watch_count": len(stepper.watch_specs)},
            algorithm_facts={
                "hydrodynamics": stepper.hydrodynamics.plan_id,
                "rigid_stepper": stepper.rigid_stepper.plan_id,
            },
        )
        generated_id = canonical_fingerprint(
            {
                "kind": "microrobot-plant-adapter",
                "semantic": semantic.semantic_id,
                "numeric": numeric.revision_id,
                "execution": signature.signature_id,
            }
        )
        self.stepper = stepper
        self.initial_state = init_state
        self.default_parameters = params
        self.state_schema = state_schema
        self.control_schema = control_schema
        self.parameter_schema = parameter_schema
        self.reset_fallback = init_state
        self.semantic_provenance = semantic
        self.numeric_revision = numeric
        self.execution_signature = signature
        self.require_finite_state = True
        self.require_finite_controls = True
        self.require_finite_parameters = True
        self.plant_id = (
            generated_id
            if plant_id is None
            else canonical_identifier(plant_id, "plant_id")
        )

    def bind_parameters(
        self, values: MicrorobotPlantParameters | None = None, /
    ) -> PlantParameters:
        """Bind validated dynamic parameters to this plant's schema and revision."""
        resolved = self.default_parameters if values is None else values
        if not isinstance(resolved, MicrorobotPlantParameters):
            raise TypeError("values must be MicrorobotPlantParameters or None.")
        self.parameter_schema.validate(resolved)
        return PlantParameters(
            resolved, self.parameter_schema.schema_id, self.numeric_revision
        )

    def propose_reset(
        self,
        keys: Array,
        parameters: Any,
        /,
        *,
        case_shape: tuple[int, ...],
        initial_time: Array,
    ) -> PlantProposal:
        del keys, parameters
        if case_shape != ():
            raise ValueError("MicrorobotPlantAdapter supports scalar case_shape=() only.")
        t_init = initial_time.astype(self.initial_state.time.dtype)
        payload = MicrorobotState(
            t_init,
            self.initial_state.kinematics,
            field_phase=self.initial_state.field_phase,
        )
        return PlantProposal(
            candidate_payload=payload,
            accepted_payload=payload,
            attempted=jnp.asarray(True, dtype=jnp.bool_),
            successful=jnp.asarray(True, dtype=jnp.bool_),
            status=jnp.asarray(0, dtype=jnp.int32),
            backend_status=jnp.asarray(0, dtype=jnp.int32),
            evidence=MicrorobotPlantResetEvidence(self.plant_id),
        )

    def propose_step(
        self,
        context: PlantStepContext,
        source: Any,
        commands: Any | None,
        parameters: Any,
        keys: Array,
        /,
    ) -> PlantProposal:
        if not isinstance(source, MicrorobotState):
            raise TypeError("source payload must be a MicrorobotState.")
        if not isinstance(parameters, MicrorobotPlantParameters):
            raise TypeError("parameters must be MicrorobotPlantParameters.")
        cmd = MicrorobotCommand() if commands is None else commands
        if not isinstance(cmd, MicrorobotCommand):
            raise TypeError("commands must be a MicrorobotCommand or None.")

        stepper = eqx.tree_at(
            lambda item: item.environment.gravity,
            self.stepper,
            parameters.gravity,
        )
        step_key = (
            keys
            if (
                stepper.rigid_stepper.thermal_energy_j > 0.0
                and jax.dtypes.issubdtype(keys.dtype, jax.dtypes.prng_key)
            )
            else None
        )
        dt = context.duration.astype(source.time.dtype)
        result = stepper.step(source, cmd, dt, key=step_key)
        successful = (
            result.rigid_step.successful
            & result.validity.admissibility.globally_eligible
            & result.validity.finite
        )
        status = jnp.where(
            successful,
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(1, dtype=jnp.int32),
        )
        accepted_payload = jax.tree.map(
            lambda candidate, previous: jnp.where(
                successful, candidate, previous.astype(candidate.dtype)
            ),
            result.state,
            source,
        )
        return PlantProposal(
            candidate_payload=result.state,
            accepted_payload=accepted_payload,
            attempted=jnp.asarray(True, dtype=jnp.bool_),
            successful=successful,
            status=status,
            backend_status=status,
            evidence=result,
        )


__all__ = [
    "ArmMagnetTrackingController",
    "ArmMagnetTrackingResult",
    "MagneticPhaseRegime",
    "MicrorobotPlantAdapter",
    "MicrorobotPlantParameters",
    "MicrorobotPlantResetEvidence",
    "ObservationSource",
    "PhaseTrackingObservation",
    "StepOutAnalysis",
    "StepOutAvoidanceController",
    "StepOutGovernorCommand",
    "analyze_step_out",
    "observe_magnetic_phase",
]
