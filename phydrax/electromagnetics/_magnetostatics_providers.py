#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Differentiable 3D magnetostatic field providers."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.core as jax_core
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._admissibility import combine_admissibility, safe_norm
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._strict import StrictModule
from .._validation import (
    canonical_identifier,
    finite_real_scalar,
    positive_finite_float,
    positive_integer,
)
from ..special import ellipe, ellipk, elliprd, elliprf, elliprj
from ..typing import (
    AnyDim,
    checked,
    ConvertibleToArray,
    Float,
    Float64,
    Identifier,
    parse,
    Scalar,
    Scope,
)
from ._magnetostatics_core import (
    _array_fingerprint,
    _as_real_float_actuation,
    _as_real_float_array,
    _box_margin,
    _build_field_sample,
    _divergence_and_curl_residuals,
    _guard_singular_field_outputs,
    _normalize_bounds3,
    _normalize_observer_positions,
    _normalize_scalar,
    _normalize_unit_axis,
    _normalize_vec3,
    _orthonormal_frame_from_z,
    _PRECISION,
    _quaternion_to_rotation_matrix,
    _status_bit_mask,
    AbstractMagneticFieldProvider,
    compute_field_and_derivatives,
    MagneticActuationState,
    MagneticChannelDim,
    MagneticFieldSample,
    MagnetostaticStatus,
    VACUUM_PERMEABILITY_SI,
)


type MagneticWaveformKind = Literal[
    "constant", "rotating", "conical-precessing", "oscillating", "chirp"
]
type FiniteMagnetShape = Literal["sphere", "cylinder", "cuboid"]
type CoilGeometryKind = Literal["polygonal-segments", "circular-loop", "thick-solenoid"]

_TWO_PI: float = 2.0 * math.pi
_AXIS_SERIES_TOL_SQ: float = 1.0e-6


# ---------------------------------------------------------------------------
# 1. Uniform time-varying waveform field provider
# ---------------------------------------------------------------------------


@final
class UniformWaveformState(StrictModule):
    """Dynamic state of a spatially uniform magnetic waveform.

    ``phase_rad`` is always stored in float64 to prevent single-precision
    unwrapped-angle drift during long trajectories or frequency sweeps.
    """

    __strict_contract__ = True

    amplitude_t: Float[Scalar]
    phase_rad: Float64[Scalar]
    frequency_hz: Float[Scalar] | None

    def __init__(
        self,
        amplitude_t: ConvertibleToArray,
        phase_rad: ConvertibleToArray = 0.0,
        frequency_hz: ConvertibleToArray | None = None,
    ) -> None:
        self.amplitude_t = _normalize_scalar(amplitude_t, "amplitude_t")
        self.phase_rad = _normalize_scalar(
            phase_rad, "phase_rad", dtype=jnp.dtype(jnp.float64)
        )
        self.frequency_hz = (
            None
            if frequency_hz is None
            else _normalize_scalar(frequency_hz, "frequency_hz")
        )


@checked
def advance_phase(
    state: UniformWaveformState,
    frequency_hz: ConvertibleToArray,
    dt_s: ConvertibleToArray,
    /,
) -> UniformWaveformState:
    """Integrate continuous waveform phase ``phi_{k+1} = phi_k + 2 pi f dt`` in float64."""
    freq_arr = _normalize_scalar(frequency_hz, "frequency_hz")
    dt_arr = _normalize_scalar(dt_s, "dt_s")
    two_pi = jnp.asarray(_TWO_PI, dtype=jnp.float64)
    freq64 = freq_arr.astype(jnp.float64)
    dt64 = dt_arr.astype(jnp.float64)
    next_phase = state.phase_rad + two_pi * freq64 * dt64
    freq_dtype = (
        state.frequency_hz.dtype
        if state.frequency_hz is not None
        else state.amplitude_t.dtype
    )
    return UniformWaveformState(
        state.amplitude_t,
        next_phase,
        frequency_hz=freq_arr.astype(freq_dtype),
    )


def _uniform_waveform_direction(
    kind: MagneticWaveformKind,
    basis: Array,
    cone_angle_rad: float,
    chirp_rate_hz_per_s: float,
    state: UniformWaveformState,
    time_s: Array,
    dtype: jnp.dtype,
    /,
) -> Array:
    """Return dimensionless unit/modulated waveform vector in world coordinates."""
    e1 = basis[:, 0].astype(dtype)
    e2 = basis[:, 1].astype(dtype)
    e3 = basis[:, 2].astype(dtype)
    t64 = time_s.astype(jnp.float64)
    freq64 = (
        jnp.asarray(0.0, dtype=jnp.float64)
        if state.frequency_hz is None
        else state.frequency_hz.astype(jnp.float64)
    )
    two_pi = jnp.asarray(_TWO_PI, dtype=jnp.float64)
    half = jnp.asarray(0.5, dtype=jnp.float64)
    chirp64 = jnp.asarray(chirp_rate_hz_per_s, dtype=jnp.float64)

    match kind:
        case "constant":
            return e3
        case "rotating":
            phi = state.phase_rad + two_pi * freq64 * t64
            cos_p = jnp.cos(phi).astype(dtype)
            sin_p = jnp.sin(phi).astype(dtype)
            return cos_p * e1 + sin_p * e2
        case "conical-precessing":
            phi = state.phase_rad + two_pi * freq64 * t64
            cos_p = jnp.cos(phi).astype(dtype)
            sin_p = jnp.sin(phi).astype(dtype)
            cos_a = jnp.asarray(math.cos(cone_angle_rad), dtype=dtype)
            sin_a = jnp.asarray(math.sin(cone_angle_rad), dtype=dtype)
            return cos_a * e3 + sin_a * (cos_p * e1 + sin_p * e2)
        case "oscillating":
            phi = state.phase_rad + two_pi * freq64 * t64
            return jnp.cos(phi).astype(dtype) * e3
        case "chirp":
            phi = state.phase_rad + two_pi * (freq64 * t64 + half * chirp64 * t64 * t64)
            cos_p = jnp.cos(phi).astype(dtype)
            sin_p = jnp.sin(phi).astype(dtype)
            return cos_p * e1 + sin_p * e2
        case _:
            assert_never(kind)


@final
class UniformWaveformMagneticFieldProvider(AbstractMagneticFieldProvider):
    """Spatially uniform magnetic waveform provider with exact zero gradient/Hessian."""

    __strict_contract__ = True

    kind: MagneticWaveformKind = eqx.field(static=True)
    basis: Float64[Literal[3], Literal[3]]
    cone_angle_rad: float = eqx.field(static=True)
    chirp_rate_hz_per_s: float = eqx.field(static=True)
    provider_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        kind: MagneticWaveformKind,
        /,
        *,
        axis: ConvertibleToArray = (0.0, 0.0, 1.0),
        reference_axis: ConvertibleToArray | None = None,
        cone_angle_rad: float = 0.0,
        chirp_rate_hz_per_s: float = 0.0,
    ) -> None:
        kind_ = parse(kind, MagneticWaveformKind, "kind")
        _, axis_np = _normalize_unit_axis(axis, "axis")
        ref_np = (
            None
            if reference_axis is None
            else _normalize_unit_axis(reference_axis, "reference_axis")[1]
        )
        basis_np = _orthonormal_frame_from_z(axis_np, ref_np)
        cone = finite_real_scalar(cone_angle_rad, "cone_angle_rad")
        if cone < 0.0 or cone > math.pi:
            raise ValueError("cone_angle_rad must lie in [0, pi].")
        chirp = finite_real_scalar(chirp_rate_hz_per_s, "chirp_rate_hz_per_s")
        self.kind = kind_
        self.basis = jnp.asarray(basis_np, dtype=jnp.float64)
        self.cone_angle_rad = cone
        self.chirp_rate_hz_per_s = chirp
        self.provider_id = canonical_fingerprint(
            {
                "kind": "uniform-waveform-magnetic-field-provider",
                "waveform_kind": kind_,
                "basis": array_tree_fingerprint(basis_np),
                "cone_angle_rad": cone,
                "chirp_rate_hz_per_s": chirp,
            }
        )

    def evaluate(
        self,
        positions_m: ConvertibleToArray,
        actuation_state: MagneticActuationState = None,
        time_s: ConvertibleToArray = 0.0,
        /,
        *,
        include_hessian: bool = False,
    ) -> MagneticFieldSample:
        if not isinstance(include_hessian, bool):
            raise TypeError("include_hessian must be a bool.")
        if actuation_state is None:
            raise ValueError(
                "UniformWaveformMagneticFieldProvider requires a UniformWaveformState."
            )
        if not isinstance(actuation_state, UniformWaveformState):
            raise TypeError(
                "actuation_state must be a UniformWaveformState for "
                "UniformWaveformMagneticFieldProvider."
            )
        pts = _normalize_observer_positions(positions_m)
        t_arr = _normalize_scalar(time_s, "time_s")
        dtype = jnp.result_type(pts.dtype, actuation_state.amplitude_t.dtype)
        pts = pts.astype(dtype)
        direction = _uniform_waveform_direction(
            self.kind,
            self.basis,
            self.cone_angle_rad,
            self.chirp_rate_hz_per_s,
            actuation_state,
            t_arr,
            dtype,
        )
        amp = actuation_state.amplitude_t.astype(dtype)
        b_vec = amp * direction
        n_obs = pts.shape[0]
        # Keep a zero-weight dependence on pts so nonfinite observer positions propagate.
        zero_pts = jnp.asarray(0.0, dtype=dtype) * pts
        field_t = jnp.broadcast_to(b_vec[None, :], (n_obs, 3)) + zero_pts
        grad_t = jnp.zeros((n_obs, 3, 3), dtype=dtype)
        hess_t = jnp.zeros((n_obs, 3, 3, 3), dtype=dtype) if include_hessian else None
        zeros_n = jnp.zeros((n_obs,), dtype=dtype)
        status = jnp.zeros((n_obs,), dtype=jnp.uint32)
        margin = jnp.ones((n_obs,), dtype=dtype)
        return _build_field_sample(
            field_t,
            grad_t,
            hess_t,
            zeros_n,
            zeros_n,
            status,
            margin,
            self.provider_id,
        )


# ---------------------------------------------------------------------------
# 2. Moving point-dipole permanent magnet provider
# ---------------------------------------------------------------------------


@final
class MovingMagnetState(StrictModule):
    """Rigid-body pose of a moving permanent magnet source."""

    __strict_contract__ = True

    position_m: Float[Literal[3]]
    orientation_quat: Float[Literal[4]]

    def __init__(
        self,
        position_m: ConvertibleToArray,
        orientation_quat: ConvertibleToArray = (1.0, 0.0, 0.0, 0.0),
    ) -> None:
        pos = _normalize_vec3(position_m, "position_m")
        quat = _as_real_float_array(orientation_quat, "orientation_quat")
        if quat.shape != (4,):
            raise ValueError(f"orientation_quat must have shape (4,); got {quat.shape}.")
        dtype = jnp.result_type(pos.dtype, quat.dtype)
        self.position_m = pos.astype(dtype)
        self.orientation_quat = quat.astype(dtype)


def _resolve_moving_magnet_state(
    actuation_state: MagneticActuationState,
    dtype: jnp.dtype,
    /,
) -> MovingMagnetState:
    if actuation_state is None:
        return MovingMagnetState(
            jnp.zeros((3,), dtype=dtype),
            jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=dtype),
        )
    if not isinstance(actuation_state, MovingMagnetState):
        raise TypeError("actuation_state must be a MovingMagnetState or None.")
    return actuation_state


@final
class PointDipoleMagneticFieldProvider(AbstractMagneticFieldProvider):
    """Analytic 3D point magnetic dipole field with near-field singularity guard."""

    __strict_contract__ = True

    moment_body_a_m2: Float[Literal[3]]
    minimum_radius_m: float = eqx.field(static=True)
    vacuum_permeability: float = eqx.field(static=True)
    provider_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        moment_body_a_m2: ConvertibleToArray,
        minimum_radius_m: float,
        *,
        vacuum_permeability: float = VACUUM_PERMEABILITY_SI,
    ) -> None:
        moment = _normalize_vec3(moment_body_a_m2, "moment_body_a_m2")
        min_r = positive_finite_float(minimum_radius_m, "minimum_radius_m")
        mu0 = positive_finite_float(vacuum_permeability, "vacuum_permeability")
        if not isinstance(moment, jax_core.Tracer):
            moment_np = np.asarray(moment, dtype=np.float64)
            if not bool(np.all(np.isfinite(moment_np))):
                raise ValueError("moment_body_a_m2 must be finite.")
            moment_fp: object = array_tree_fingerprint(moment_np)
        else:
            moment_fp = {"shape": list(moment.shape), "dtype": str(moment.dtype)}
        self.moment_body_a_m2 = moment
        self.minimum_radius_m = min_r
        self.vacuum_permeability = mu0
        self.provider_id = canonical_fingerprint(
            {
                "kind": "point-dipole-magnetic-field-provider",
                "moment_body_a_m2": moment_fp,
                "minimum_radius_m": min_r,
                "vacuum_permeability": mu0,
            }
        )

    def source_positions(
        self, actuation_state: MagneticActuationState = None
    ) -> Array | None:
        if actuation_state is None:
            return None
        if not isinstance(actuation_state, MovingMagnetState):
            raise TypeError("actuation_state must be a MovingMagnetState or None.")
        return actuation_state.position_m

    def evaluate(
        self,
        positions_m: ConvertibleToArray,
        actuation_state: MagneticActuationState = None,
        time_s: ConvertibleToArray = 0.0,
        /,
        *,
        include_hessian: bool = False,
    ) -> MagneticFieldSample:
        del time_s
        if not isinstance(include_hessian, bool):
            raise TypeError("include_hessian must be a bool.")
        pts = _normalize_observer_positions(positions_m)
        state = _resolve_moving_magnet_state(actuation_state, pts.dtype)
        dtype = jnp.result_type(
            pts.dtype,
            state.position_m.dtype,
            state.orientation_quat.dtype,
            self.moment_body_a_m2.dtype,
        )
        pts = pts.astype(dtype)
        src_pos = state.position_m.astype(dtype)
        quat = state.orientation_quat.astype(dtype)
        rot = _quaternion_to_rotation_matrix(quat)
        m_body = self.moment_body_a_m2.astype(dtype)
        m_world = jnp.matmul(rot, m_body, precision=_PRECISION)
        prefactor = jnp.asarray(self.vacuum_permeability / (4.0 * math.pi), dtype=dtype)
        r_min = jnp.asarray(self.minimum_radius_m, dtype=dtype)
        fallback_r = jnp.asarray((self.minimum_radius_m, 0.0, 0.0), dtype=dtype)
        zero3 = jnp.zeros((3,), dtype=dtype)
        three = jnp.asarray(3.0, dtype=dtype)

        def field_fn(point: Array) -> Array:
            disp = point - src_pos
            dist = safe_norm(disp, axis=-1)
            outside = dist >= r_min
            safe_disp = jnp.where(outside, disp, fallback_r)
            safe_dist = jnp.where(outside, dist, r_min)
            inv_r = jnp.asarray(1.0, dtype=dtype) / safe_dist
            r_hat = safe_disp * inv_r
            m_dot_r = jnp.sum(m_world * r_hat, axis=-1)
            b_raw = (
                prefactor * (three * m_dot_r * r_hat - m_world) * (inv_r * inv_r * inv_r)
            )
            return jnp.where(outside, b_raw, zero3)

        field_t, grad_t, hess_t, div_res, curl_res = compute_field_and_derivatives(
            field_fn, pts, include_hessian=include_hessian
        )
        dists = safe_norm(pts - src_pos[None, :], axis=-1)
        singular = dists < r_min
        field_t, grad_t, hess_t = _guard_singular_field_outputs(
            field_t,
            grad_t,
            hess_t,
            singular,
            pts,
            extra_dependencies=(src_pos, quat, m_body),
            message="PointDipoleMagneticFieldProvider derivative is undefined inside exclusion sphere.",
        )
        status = _status_bit_mask(singular, MagnetostaticStatus.SINGULAR_NEAR_FIELD)
        margin = dists - r_min
        return _build_field_sample(
            field_t,
            grad_t,
            hess_t,
            div_res,
            curl_res,
            status,
            margin,
            self.provider_id,
        )


# ---------------------------------------------------------------------------
# 3. Finite-volume permanent magnet provider (sphere, cylinder, cuboid)
# ---------------------------------------------------------------------------


def _cylinder_axis_f_derivs(z: Array, radius: Array, /) -> tuple[Array, ...]:
    """Derivatives 0..5 of ``f(z) = z / sqrt(z^2 + a^2)`` for smooth on-axis expansion."""
    dtype = z.dtype
    a2 = radius * radius
    r2 = z * z + a2
    inv_r = jnp.asarray(1.0, dtype=dtype) / jnp.sqrt(r2)
    inv_r2 = jnp.asarray(1.0, dtype=dtype) / r2
    inv_r4 = inv_r2 * inv_r2
    z2 = z * z
    f0 = z * inv_r
    f1 = a2 * inv_r * inv_r2
    f2 = jnp.asarray(-3.0, dtype=dtype) * a2 * z * inv_r * inv_r4
    f3 = (
        jnp.asarray(3.0, dtype=dtype)
        * a2
        * (jnp.asarray(4.0, dtype=dtype) * z2 - a2)
        * inv_r
        * inv_r4
        * inv_r2
    )
    f4 = (
        jnp.asarray(-15.0, dtype=dtype)
        * a2
        * z
        * (jnp.asarray(4.0, dtype=dtype) * z2 - jnp.asarray(3.0, dtype=dtype) * a2)
        * inv_r
        * inv_r4
        * inv_r4
    )
    f5 = (
        jnp.asarray(45.0, dtype=dtype)
        * a2
        * (
            jnp.asarray(8.0, dtype=dtype) * z2 * z2
            - jnp.asarray(12.0, dtype=dtype) * a2 * z2
            + a2 * a2
        )
        * inv_r
        * inv_r4
        * inv_r4
        * inv_r2
    )
    return f0, f1, f2, f3, f4, f5


def _cylinder_off_axis_term(
    zeta: Array,
    safe_rho: Array,
    radius: Array,
    /,
) -> tuple[Array, Array]:
    """Evaluate one Derby-Olbert axial/radial end-cap term via Carlson integrals.

    Switches smoothly at ``|zeta| >= |a - rho|`` between ``Pi(n | m)`` and its
    exact complementary identity ``Pi(m/n | m)`` so ``rho = a`` above or below
    the cylinder stays nonsingular and infinitely differentiable.
    """
    dtype = zeta.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    third = jnp.asarray(1.0 / 3.0, dtype=dtype)
    two_thirds = jnp.asarray(2.0 / 3.0, dtype=dtype)
    quarter_pi = jnp.asarray(0.25 * math.pi, dtype=dtype)

    sum_r = safe_rho + radius
    diff_r = safe_rho - radius
    rp_sq = zeta * zeta + sum_r * sum_r
    rp = jnp.sqrt(rp_sq)
    kc2 = (zeta * zeta + diff_r * diff_r) / rp_sq
    safe_kc2 = jnp.maximum(kc2, jnp.asarray(1.0e-30, dtype=dtype))
    rf = elliprf(zero, safe_kc2, one)
    rd = elliprd(zero, safe_kc2, one)
    brho_term = (rf - two_thirds * rd) / rp

    gamma = (radius - safe_rho) / sum_r
    use_tilde = jnp.abs(zeta) >= jnp.abs(radius - safe_rho)

    # Share a single elliprj(0, kc^2, 1, p) evaluation across both complementary branches.
    p_a = gamma * gamma
    p_b = (zeta * zeta) / rp_sq
    p_selected = jnp.maximum(
        jnp.where(use_tilde, p_b, p_a), jnp.asarray(1.0e-30, dtype=dtype)
    )
    rj_val = elliprj(zero, safe_kc2, one, p_selected)
    bz_a = (radius / sum_r) * (zeta / rp) * (rf + (gamma - p_a) * third * rj_val)

    n_tilde = (sum_r * sum_r) / rp_sq
    pi_tilde = rf + n_tilde * third * rj_val
    sign_zeta = jnp.where(zeta >= zero, one, -one)
    sign_gamma = jnp.where(radius >= safe_rho, one, -one)
    bz_b = (
        half * (zeta / rp) * ((one + gamma) * rf - gamma * pi_tilde)
        + quarter_pi * sign_zeta * sign_gamma
    )
    return brho_term, jnp.where(use_tilde, bz_b, bz_a)


def _cylinder_field_local(
    point: Array,
    radius: Array,
    half_length: Array,
    remanence_t: Array,
    /,
) -> Array:
    """Exact magnetic field of an axially magnetized finite cylinder in local frame."""
    dtype = point.dtype
    x, y, z = point[0], point[1], point[2]
    rho2 = x * x + y * y
    axis_tol_sq = jnp.asarray(_AXIS_SERIES_TOL_SQ, dtype=dtype) * radius * radius
    near_axis = rho2 < axis_tol_sq
    safe_rho = jnp.sqrt(jnp.where(near_axis, axis_tol_sq, rho2))

    zp = z + half_length
    zm = z - half_length
    fp = _cylinder_axis_f_derivs(zp, radius)
    fm = _cylinder_axis_f_derivs(zm, radius)
    half_br = jnp.asarray(0.5, dtype=dtype) * remanence_t
    d0 = half_br * (fp[0] - fm[0])
    d1 = half_br * (fp[1] - fm[1])
    d2 = half_br * (fp[2] - fm[2])
    d3 = half_br * (fp[3] - fm[3])
    d4 = half_br * (fp[4] - fm[4])
    d5 = half_br * (fp[5] - fm[5])
    rho4 = rho2 * rho2
    bz_axis = (
        d0
        - jnp.asarray(0.25, dtype=dtype) * d2 * rho2
        + jnp.asarray(1.0 / 64.0, dtype=dtype) * d4 * rho4
    )
    brho_over_rho_axis = (
        jnp.asarray(-0.5, dtype=dtype) * d1
        + jnp.asarray(1.0 / 16.0, dtype=dtype) * d3 * rho2
        - jnp.asarray(1.0 / 384.0, dtype=dtype) * d5 * rho4
    )

    brho_p, bz_p = _cylinder_off_axis_term(zp, safe_rho, radius)
    brho_m, bz_m = _cylinder_off_axis_term(zm, safe_rho, radius)
    inv_pi = jnp.asarray(1.0 / math.pi, dtype=dtype)
    brho_over_rho_off = remanence_t * radius * inv_pi * (brho_p - brho_m) / safe_rho
    bz_off = remanence_t * inv_pi * (bz_p - bz_m)

    brho_over_rho = jnp.where(near_axis, brho_over_rho_axis, brho_over_rho_off)
    bz = jnp.where(near_axis, bz_axis, bz_off)
    return jnp.stack((brho_over_rho * x, brho_over_rho * y, bz), axis=-1)


def _cuboid_asinh_diff(v1: Array, v2: Array, rho_sq: Array, tol_sq: Array, /) -> Array:
    """Cancellation-free ``asinh(v2/rho) - asinh(v1/rho)`` safe on edge extensions."""
    dtype = v1.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    r1 = jnp.sqrt(v1 * v1 + rho_sq)
    r2 = jnp.sqrt(v2 * v2 + rho_sq)
    both_pos = (v1 > zero) & (v2 > zero)
    both_neg = (v1 < zero) & (v2 < zero)
    safe_pos_num = jnp.where(both_pos, v2 + r2, one)
    safe_pos_den = jnp.where(both_pos, v1 + r1, one)
    safe_neg_num = jnp.where(both_neg, r1 - v1, one)
    safe_neg_den = jnp.where(both_neg, r2 - v2, one)
    safe_rho = jnp.sqrt(jnp.maximum(rho_sq, tol_sq))
    straddle = jnp.arcsinh(v2 / safe_rho) - jnp.arcsinh(v1 / safe_rho)
    val = jnp.where(both_neg, jnp.log(safe_neg_num / safe_neg_den), straddle)
    return jnp.where(both_pos, jnp.log(safe_pos_num / safe_pos_den), val)


def _triangle_solid_angle(r1: Array, r2: Array, r3: Array, /) -> Array:
    """Signed solid angle of triangle ``(r1, r2, r3)`` via Van Oosterom-Strackee.

    Smooth (``C^inf``) everywhere in ``R^3`` off the triangle itself, including
    on all coplanar edge and face extensions where the numerator vanishes while
    the denominator remains strictly positive.
    """
    dtype = r1.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    n1 = safe_norm(r1, axis=-1)
    n2 = safe_norm(r2, axis=-1)
    n3 = safe_norm(r3, axis=-1)
    num = jnp.sum(r1 * jnp.cross(r2, r3), axis=-1)
    den = (
        n1 * n2 * n3
        + jnp.sum(r1 * r2, axis=-1) * n3
        + jnp.sum(r2 * r3, axis=-1) * n1
        + jnp.sum(r3 * r1, axis=-1) * n2
    )
    degenerate = (num == zero) & (den <= zero)
    safe_den = jnp.where(degenerate, one, den)
    return jnp.asarray(2.0, dtype=dtype) * jnp.where(
        degenerate, zero, jnp.arctan2(num, safe_den)
    )


def _rect_face_solid_angle(
    x: Array, y: Array, dz: Array, hx: Array, hy: Array, /
) -> Array:
    """Signed solid angle of rectangle ``[-hx, hx] x [-hy, hy]`` at offset ``dz = z_face - z``."""
    v0 = jnp.stack((-hx - x, -hy - y, dz), axis=-1)
    v1 = jnp.stack((hx - x, -hy - y, dz), axis=-1)
    v2 = jnp.stack((hx - x, hy - y, dz), axis=-1)
    v3 = jnp.stack((-hx - x, hy - y, dz), axis=-1)
    return _triangle_solid_angle(v0, v1, v2) + _triangle_solid_angle(v0, v2, v3)


def _cuboid_field_z_magnetized(
    x: Array,
    y: Array,
    z: Array,
    hx: Array,
    hy: Array,
    hz: Array,
    remanence_z: Array,
    tol_sq: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Exact field of a cuboid ``[-hx,hx] x [-hy,hy] x [-hz,hz]`` magnetized along +z."""
    dtype = x.dtype
    x1, x2 = x - hx, x + hx
    y1, y2 = y - hy, y + hy
    z1, z2 = z - hz, z + hz
    bx = (
        _cuboid_asinh_diff(y1, y2, x1 * x1 + z1 * z1, tol_sq)
        - _cuboid_asinh_diff(y1, y2, x1 * x1 + z2 * z2, tol_sq)
        - _cuboid_asinh_diff(y1, y2, x2 * x2 + z1 * z1, tol_sq)
        + _cuboid_asinh_diff(y1, y2, x2 * x2 + z2 * z2, tol_sq)
    )
    by = (
        _cuboid_asinh_diff(x1, x2, y1 * y1 + z1 * z1, tol_sq)
        - _cuboid_asinh_diff(x1, x2, y1 * y1 + z2 * z2, tol_sq)
        - _cuboid_asinh_diff(x1, x2, y2 * y2 + z1 * z1, tol_sq)
        + _cuboid_asinh_diff(x1, x2, y2 * y2 + z2 * z2, tol_sq)
    )
    omega_pos = _rect_face_solid_angle(x, y, hz - z, hx, hy)
    omega_neg = _rect_face_solid_angle(x, y, -hz - z, hx, hy)
    inside = (jnp.abs(x) < hx) & (jnp.abs(y) < hy) & (jnp.abs(z) < hz)
    four_pi = jnp.asarray(4.0 * math.pi, dtype=dtype)
    bz = (omega_neg - omega_pos) + jnp.where(
        inside, four_pi, jnp.asarray(0.0, dtype=dtype)
    )
    scale = remanence_z * jnp.asarray(1.0 / (4.0 * math.pi), dtype=dtype)
    return scale * bx, scale * by, scale * bz


def _cuboid_field_local(
    point: Array,
    half_extents: Array,
    remanence_vec: Array,
    tol_sq: Array,
    /,
) -> Array:
    """Exact field of a cuboid with arbitrary body-frame magnetization via cyclic sum."""
    x, y, z = point[0], point[1], point[2]
    hx, hy, hz = half_extents[0], half_extents[1], half_extents[2]
    bx_z, by_z, bz_z = _cuboid_field_z_magnetized(
        x, y, z, hx, hy, hz, remanence_vec[2], tol_sq
    )
    # Cyclic permutation (x, y, z) -> (y, z, x) maps M_x to the 3rd axis.
    by_x, bz_x, bx_x = _cuboid_field_z_magnetized(
        y, z, x, hy, hz, hx, remanence_vec[0], tol_sq
    )
    # Cyclic permutation (x, y, z) -> (z, x, y) maps M_y to the 3rd axis.
    bz_y, bx_y, by_y = _cuboid_field_z_magnetized(
        z, x, y, hz, hx, hy, remanence_vec[1], tol_sq
    )
    return jnp.stack(
        (bx_x + bx_y + bx_z, by_x + by_y + by_z, bz_x + bz_y + bz_z), axis=-1
    )


def _validate_finite_magnet_dimensions(
    shape: FiniteMagnetShape, dimensions_m: ConvertibleToArray, /
) -> Array:
    arr = _as_real_float_array(dimensions_m, "dimensions_m")
    match shape:
        case "sphere":
            if arr.shape == ():
                dims = arr[None]
            elif arr.shape == (1,):
                dims = arr
            else:
                raise ValueError(
                    f"Sphere dimensions_m must be scalar or (1,); got {arr.shape}."
                )
        case "cylinder":
            if arr.shape != (2,):
                raise ValueError(
                    f"Cylinder dimensions_m must be (radius_m, length_m) of shape (2,); got {arr.shape}."
                )
            dims = arr
        case "cuboid":
            if arr.shape != (3,):
                raise ValueError(
                    f"Cuboid dimensions_m must be (lx_m, ly_m, lz_m) of shape (3,); got {arr.shape}."
                )
            dims = arr
        case _:
            assert_never(shape)
    if not isinstance(dims, jax_core.Tracer):
        dims_np = np.asarray(dims, dtype=np.float64)
        if not bool(np.all(np.isfinite(dims_np))) or bool(np.any(dims_np <= 0.0)):
            raise ValueError("dimensions_m entries must be finite and strictly positive.")
    return dims


@final
class FinitePermanentMagnetFieldProvider(AbstractMagneticFieldProvider):
    """Exact closed-form 3D magnetostatic field of finite-volume permanent magnets.

    Dimension conventions:
    - ``"sphere"``: ``dimensions_m = (radius_m,)`` or scalar ``radius_m``.
    - ``"cylinder"``: ``dimensions_m = (radius_m, length_m)`` (full axial length
      ``L = 2 b`` along ``dipole_axis_body``).
    - ``"cuboid"``: ``dimensions_m = (length_x_m, length_y_m, length_z_m)``
      (full side lengths centered at the magnet origin).
    """

    __strict_contract__ = True

    shape: FiniteMagnetShape = eqx.field(static=True)
    remanence_t: Float[Scalar]
    dimensions_m: Float[AnyDim]
    dipole_axis_body: Float64[Literal[3]]
    local_frame: Float64[Literal[3], Literal[3]]
    boundary_tolerance_m: float = eqx.field(static=True)
    vacuum_permeability: float = eqx.field(static=True)
    provider_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        shape: FiniteMagnetShape,
        remanence_t: ConvertibleToArray,
        dimensions_m: ConvertibleToArray,
        *,
        dipole_axis_body: ConvertibleToArray = (0.0, 0.0, 1.0),
        boundary_tolerance_m: float = 1.0e-9,
        vacuum_permeability: float = VACUUM_PERMEABILITY_SI,
    ) -> None:
        shape_ = parse(shape, FiniteMagnetShape, "shape")
        rem = _normalize_scalar(remanence_t, "remanence_t")
        if not isinstance(rem, jax_core.Tracer):
            rem_f = float(np.asarray(rem, dtype=np.float64))
            if not math.isfinite(rem_f) or rem_f <= 0.0:
                raise ValueError("remanence_t must be finite and strictly positive.")
        dims = _validate_finite_magnet_dimensions(shape_, dimensions_m)
        axis_arr, axis_np = _normalize_unit_axis(dipole_axis_body, "dipole_axis_body")
        frame_np = _orthonormal_frame_from_z(axis_np)
        tol = positive_finite_float(boundary_tolerance_m, "boundary_tolerance_m")
        mu0 = positive_finite_float(vacuum_permeability, "vacuum_permeability")
        rem_fp: object = (
            float(np.asarray(rem, dtype=np.float64))
            if not isinstance(rem, jax_core.Tracer)
            else str(rem.dtype)
        )
        dims_fp: object = (
            array_tree_fingerprint(np.asarray(dims, dtype=np.float64))
            if not isinstance(dims, jax_core.Tracer)
            else list(dims.shape)
        )
        self.shape = shape_
        self.remanence_t = rem
        self.dimensions_m = dims
        self.dipole_axis_body = axis_arr
        self.local_frame = jnp.asarray(frame_np, dtype=jnp.float64)
        self.boundary_tolerance_m = tol
        self.vacuum_permeability = mu0
        self.provider_id = canonical_fingerprint(
            {
                "kind": "finite-permanent-magnet-field-provider",
                "shape": shape_,
                "remanence_t": rem_fp,
                "dimensions_m": dims_fp,
                "dipole_axis_body": array_tree_fingerprint(axis_np),
                "boundary_tolerance_m": tol,
                "vacuum_permeability": mu0,
            }
        )

    @property
    def volume_m3(self) -> Array:
        """Magnet volume in cubic meters."""
        dtype = self.dimensions_m.dtype
        match self.shape:
            case "sphere":
                r = self.dimensions_m[0]
                return jnp.asarray((4.0 / 3.0) * math.pi, dtype=dtype) * r * r * r
            case "cylinder":
                r = self.dimensions_m[0]
                length = self.dimensions_m[1]
                return jnp.asarray(math.pi, dtype=dtype) * r * r * length
            case "cuboid":
                return self.dimensions_m[0] * self.dimensions_m[1] * self.dimensions_m[2]
            case _:
                assert_never(self.shape)

    @property
    def dipole_moment_body_a_m2(self) -> Array:
        """Total magnetic dipole moment ``(V B_r / mu_0) m_hat`` in the body frame."""
        dtype = jnp.result_type(self.remanence_t.dtype, self.dimensions_m.dtype)
        mag = (
            self.volume_m3.astype(dtype)
            * self.remanence_t.astype(dtype)
            / jnp.asarray(self.vacuum_permeability, dtype=dtype)
        )
        return mag * self.dipole_axis_body.astype(dtype)

    def source_positions(
        self, actuation_state: MagneticActuationState = None
    ) -> Array | None:
        if actuation_state is None:
            return None
        if not isinstance(actuation_state, MovingMagnetState):
            raise TypeError("actuation_state must be a MovingMagnetState or None.")
        return actuation_state.position_m

    def _build_shape_evaluator(
        self,
        pts: Array,
        src_pos: Array,
        rot_body: Array,
        rem: Array,
        dims: Array,
        axis_d: Array,
        frame_d: Array,
        tol: Array,
        /,
    ) -> tuple[Callable[[Array], Array], Array]:
        dtype = pts.dtype
        match self.shape:
            case "sphere":
                radius = dims[0]
                m_hat = jnp.matmul(rot_body, axis_d, precision=_PRECISION)
                b_int = jnp.asarray(2.0 / 3.0, dtype=dtype) * rem * m_hat
                third_rem = jnp.asarray(1.0 / 3.0, dtype=dtype) * rem
                three = jnp.asarray(3.0, dtype=dtype)
                fallback = jnp.asarray((1.0, 0.0, 0.0), dtype=dtype) * radius

                def field_fn(point: Array) -> Array:
                    disp = point - src_pos
                    dist = safe_norm(disp, axis=-1)
                    outside = dist > radius
                    safe_disp = jnp.where(outside, disp, fallback)
                    safe_dist = jnp.where(outside, dist, radius)
                    r_hat = safe_disp / safe_dist
                    ratio = radius / safe_dist
                    m_dot_r = jnp.sum(m_hat * r_hat, axis=-1)
                    b_ext = (
                        third_rem
                        * (ratio * ratio * ratio)
                        * (three * m_dot_r * r_hat - m_hat)
                    )
                    return jnp.where(outside, b_ext, b_int)

                dists = safe_norm(pts - src_pos[None, :], axis=-1)
                return field_fn, jnp.abs(dists - radius)
            case "cylinder":
                radius = dims[0]
                half_len = jnp.asarray(0.5, dtype=dtype) * dims[1]
                rot_eff = jnp.matmul(rot_body, frame_d, precision=_PRECISION)

                def field_fn(point: Array) -> Array:
                    local_pt = jnp.matmul(
                        rot_eff.T, point - src_pos, precision=_PRECISION
                    )
                    b_local = _cylinder_field_local(local_pt, radius, half_len, rem)
                    return jnp.matmul(rot_eff, b_local, precision=_PRECISION)

                local_pts = jnp.matmul(
                    pts - src_pos[None, :], rot_eff, precision=_PRECISION
                )
                rho = safe_norm(local_pts[:, :2], axis=-1)
                abs_z = jnp.abs(local_pts[:, 2])
                dz_wall = jnp.maximum(abs_z - half_len, jnp.asarray(0.0, dtype=dtype))
                boundary_dist = safe_norm(
                    jnp.stack((rho - radius, dz_wall), axis=-1), axis=-1
                )
                return field_fn, boundary_dist
            case "cuboid":
                half_ext = jnp.asarray(0.5, dtype=dtype) * dims
                rem_vec = rem * axis_d
                tol_sq = tol * tol

                def field_fn(point: Array) -> Array:
                    local_pt = jnp.matmul(
                        rot_body.T, point - src_pos, precision=_PRECISION
                    )
                    b_local = _cuboid_field_local(local_pt, half_ext, rem_vec, tol_sq)
                    return jnp.matmul(rot_body, b_local, precision=_PRECISION)

                local_pts = jnp.matmul(
                    pts - src_pos[None, :], rot_body, precision=_PRECISION
                )
                q = jnp.abs(local_pts) - half_ext[None, :]
                zero = jnp.asarray(0.0, dtype=dtype)
                outside_d = safe_norm(jnp.maximum(q, zero), axis=-1)
                inside_d = jnp.minimum(jnp.max(q, axis=-1), zero)
                return field_fn, jnp.abs(outside_d + inside_d)
            case _:
                assert_never(self.shape)

    def evaluate(
        self,
        positions_m: ConvertibleToArray,
        actuation_state: MagneticActuationState = None,
        time_s: ConvertibleToArray = 0.0,
        /,
        *,
        include_hessian: bool = False,
    ) -> MagneticFieldSample:
        del time_s
        if not isinstance(include_hessian, bool):
            raise TypeError("include_hessian must be a bool.")
        pts = _normalize_observer_positions(positions_m)
        state = _resolve_moving_magnet_state(actuation_state, pts.dtype)
        dtype = jnp.result_type(
            pts.dtype,
            state.position_m.dtype,
            state.orientation_quat.dtype,
            self.remanence_t.dtype,
            self.dimensions_m.dtype,
        )
        pts = pts.astype(dtype)
        src_pos = state.position_m.astype(dtype)
        quat = state.orientation_quat.astype(dtype)
        rot_body = _quaternion_to_rotation_matrix(quat)
        rem = self.remanence_t.astype(dtype)
        dims = self.dimensions_m.astype(dtype)
        axis_d = self.dipole_axis_body.astype(dtype)
        frame_d = self.local_frame.astype(dtype)
        tol = jnp.asarray(self.boundary_tolerance_m, dtype=dtype)
        field_fn, boundary_dist = self._build_shape_evaluator(
            pts, src_pos, rot_body, rem, dims, axis_d, frame_d, tol
        )
        field_t, grad_t, hess_t, div_res, curl_res = compute_field_and_derivatives(
            field_fn, pts, include_hessian=include_hessian
        )
        singular = boundary_dist <= tol
        field_t, grad_t, hess_t = _guard_singular_field_outputs(
            field_t,
            grad_t,
            hess_t,
            singular,
            pts,
            extra_dependencies=(src_pos, quat, rem, dims, axis_d, frame_d),
            message="FinitePermanentMagnetFieldProvider derivative is undefined on magnet surface.",
        )
        status = _status_bit_mask(singular, MagnetostaticStatus.SINGULAR_NEAR_FIELD)
        margin = boundary_dist - tol
        return _build_field_sample(
            field_t,
            grad_t,
            hess_t,
            div_res,
            curl_res,
            status,
            margin,
            self.provider_id,
            check_maxwell_residuals=True,
        )


# ---------------------------------------------------------------------------
# 4. Biot-Savart coil provider (polygonal, circular loop, thick solenoid)
# ---------------------------------------------------------------------------


def _circular_loop_axis_derivs(z: Array, radius: Array, /) -> tuple[Array, ...]:
    """Derivatives 0..5 of ``g(z) = a^2 / (a^2 + z^2)^(3/2)`` for smooth on-axis loop."""
    dtype = z.dtype
    a2 = radius * radius
    r2 = z * z + a2
    inv_r = jnp.asarray(1.0, dtype=dtype) / jnp.sqrt(r2)
    inv_r2 = jnp.asarray(1.0, dtype=dtype) / r2
    inv_r4 = inv_r2 * inv_r2
    z2 = z * z
    g0 = a2 * inv_r * inv_r2
    g1 = jnp.asarray(-3.0, dtype=dtype) * a2 * z * inv_r * inv_r4
    g2 = (
        jnp.asarray(3.0, dtype=dtype)
        * a2
        * (jnp.asarray(4.0, dtype=dtype) * z2 - a2)
        * inv_r
        * inv_r4
        * inv_r2
    )
    g3 = (
        jnp.asarray(-15.0, dtype=dtype)
        * a2
        * z
        * (jnp.asarray(4.0, dtype=dtype) * z2 - jnp.asarray(3.0, dtype=dtype) * a2)
        * inv_r
        * inv_r4
        * inv_r4
    )
    g4 = (
        jnp.asarray(45.0, dtype=dtype)
        * a2
        * (
            jnp.asarray(8.0, dtype=dtype) * z2 * z2
            - jnp.asarray(12.0, dtype=dtype) * a2 * z2
            + a2 * a2
        )
        * inv_r
        * inv_r4
        * inv_r4
        * inv_r2
    )
    g5 = (
        jnp.asarray(-315.0, dtype=dtype)
        * a2
        * z
        * (
            jnp.asarray(8.0, dtype=dtype) * z2 * z2
            - jnp.asarray(20.0, dtype=dtype) * a2 * z2
            + jnp.asarray(5.0, dtype=dtype) * a2 * a2
        )
        * inv_r
        * inv_r4
        * inv_r4
        * inv_r4
    )
    return g0, g1, g2, g3, g4, g5


def _circular_loop_unit_field_local(
    point: Array,
    radius: Array,
    wire_radius: Array,
    mu0: Array,
    /,
) -> Array:
    """Magnetic field per unit current of a circular loop of ``radius`` in ``z = 0``."""
    dtype = point.dtype
    x, y, z = point[0], point[1], point[2]
    rho2 = x * x + y * y
    axis_tol_sq = jnp.asarray(_AXIS_SERIES_TOL_SQ, dtype=dtype) * radius * radius
    near_axis = rho2 < axis_tol_sq
    safe_rho = jnp.sqrt(jnp.where(near_axis, axis_tol_sq, rho2))

    # Smooth on-axis harmonic expansion in rho^2 = x^2 + y^2.
    g = _circular_loop_axis_derivs(z, radius)
    half_mu0 = jnp.asarray(0.5, dtype=dtype) * mu0
    rho4 = rho2 * rho2
    bz_axis = half_mu0 * (
        g[0]
        - jnp.asarray(0.25, dtype=dtype) * g[2] * rho2
        + jnp.asarray(1.0 / 64.0, dtype=dtype) * g[4] * rho4
    )
    brho_over_rho_axis = half_mu0 * (
        jnp.asarray(-0.5, dtype=dtype) * g[1]
        + jnp.asarray(1.0 / 16.0, dtype=dtype) * g[3] * rho2
        - jnp.asarray(1.0 / 384.0, dtype=dtype) * g[5] * rho4
    )

    # Off-axis exact elliptic-integral formula with wire-core guard.
    a2 = radius * radius
    z2 = z * z
    alpha_sq = (radius - safe_rho) ** 2 + z2
    wire_sq = wire_radius * wire_radius
    outside_wire = alpha_sq >= wire_sq
    safe_alpha_sq = jnp.where(outside_wire, alpha_sq, wire_sq)
    beta_sq = (radius + safe_rho) ** 2 + z2
    beta = jnp.sqrt(beta_sq)
    m = jnp.where(
        outside_wire,
        jnp.asarray(4.0, dtype=dtype) * radius * safe_rho / beta_sq,
        jnp.maximum(
            jnp.asarray(0.0, dtype=dtype),
            jnp.asarray(1.0, dtype=dtype) - wire_sq / beta_sq,
        ),
    )
    k_val = ellipk(m)
    e_val = ellipe(m)
    pref = mu0 / (jnp.asarray(2.0 * math.pi, dtype=dtype) * beta)
    bz_off = pref * (k_val + (a2 - safe_rho * safe_rho - z2) / safe_alpha_sq * e_val)
    brho_over_rho_off = (
        pref
        * z
        / (safe_rho * safe_rho)
        * (-k_val + (a2 + safe_rho * safe_rho + z2) / safe_alpha_sq * e_val)
    )
    brho_over_rho = jnp.where(near_axis, brho_over_rho_axis, brho_over_rho_off)
    bz = jnp.where(near_axis, bz_axis, bz_off)
    field_local = jnp.stack((brho_over_rho * x, brho_over_rho * y, bz), axis=-1)
    return jnp.where(outside_wire | near_axis, field_local, jnp.zeros((3,), dtype=dtype))


def _segment_unit_field(
    point: Array,
    start: Array,
    end: Array,
    weight: Array,
    wire_radius: Array,
    prefactor: Array,
    /,
) -> tuple[Array, Array]:
    """Hanson-Hirshman cancellation-free Biot-Savart field of one straight segment."""
    dtype = point.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    seg = end - start
    seg_sq = jnp.sum(seg * seg, axis=-1)
    active = (seg_sq > zero) & (weight != zero)
    safe_seg_sq = jnp.where(active, seg_sq, one)
    r1_vec = point - start
    r2_vec = point - end
    t = jnp.clip(jnp.sum(r1_vec * seg, axis=-1) / safe_seg_sq, zero, one)
    dist = safe_norm(r1_vec - t * seg, axis=-1)
    outside = dist >= wire_radius
    valid = active & outside
    r1 = safe_norm(r1_vec, axis=-1)
    r2 = safe_norm(r2_vec, axis=-1)
    denom = r1 * r2 * (r1 * r2 + jnp.sum(r1_vec * r2_vec, axis=-1))
    safe_denom = jnp.where(valid & (denom > zero), denom, one)
    b_seg = prefactor * weight * ((r1 + r2) / safe_denom) * jnp.cross(seg, r1_vec)
    b_out = jnp.where(valid, b_seg, jnp.zeros((3,), dtype=dtype))
    eff_dist = jnp.where(active, dist, jnp.asarray(jnp.inf, dtype=dtype))
    return b_out, eff_dist


def _normalize_coil_poses(
    channel_count: int,
    coil_positions_m: ConvertibleToArray | None,
    coil_orientations_quat: ConvertibleToArray | None,
    /,
) -> tuple[Array, Array]:
    if coil_positions_m is None:
        positions = jnp.zeros((channel_count, 3), dtype=jnp.float64)
    else:
        pos = _as_real_float_array(coil_positions_m, "coil_positions_m")
        if pos.shape == (3,) and channel_count == 1:
            positions = pos[None, :]
        elif pos.shape == (channel_count, 3):
            positions = pos
        else:
            raise ValueError(
                f"coil_positions_m must have shape ({channel_count}, 3); got {pos.shape}."
            )
    if coil_orientations_quat is None:
        identity = jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=positions.dtype)
        orientations = jnp.broadcast_to(identity[None, :], (channel_count, 4))
    else:
        quat = _as_real_float_array(coil_orientations_quat, "coil_orientations_quat")
        if quat.shape == (4,) and channel_count == 1:
            orientations = quat[None, :]
        elif quat.shape == (channel_count, 4):
            orientations = quat
        else:
            raise ValueError(
                f"coil_orientations_quat must have shape ({channel_count}, 4); got {quat.shape}."
            )
    return positions, orientations


def _normalize_turns(
    channel_count: int, turns: ConvertibleToArray | None, dtype: jnp.dtype
) -> Array:
    if turns is None:
        return jnp.ones((channel_count,), dtype=dtype)
    arr = _as_real_float_array(turns, "turns", dtype=dtype)
    if arr.shape == () and channel_count == 1:
        return arr[None]
    if arr.shape != (channel_count,):
        raise ValueError(f"turns must have shape ({channel_count},); got {arr.shape}.")
    return arr


def _prepare_polygonal_segments(
    segment_starts_m: ConvertibleToArray | None,
    segment_ends_m: ConvertibleToArray | None,
    segment_weights: ConvertibleToArray | None,
    /,
) -> tuple[Array, Array, Array]:
    if segment_starts_m is None or segment_ends_m is None:
        raise ValueError(
            "polygonal-segments requires segment_starts_m and segment_ends_m."
        )
    s0 = _as_real_float_array(segment_starts_m, "segment_starts_m")
    s1 = _as_real_float_array(segment_ends_m, "segment_ends_m")
    if s0.ndim == 2:
        s0 = s0[None, :, :]
    if s1.ndim == 2:
        s1 = s1[None, :, :]
    if (
        s0.ndim != 3
        or s0.shape != s1.shape
        or s0.shape[2] != 3
        or s0.shape[0] < 1
        or s0.shape[1] < 1
    ):
        raise ValueError(
            "segment_starts_m and segment_ends_m must share shape (K, S, 3) with K, S >= 1."
        )
    dtype = jnp.result_type(s0.dtype, s1.dtype)
    seg_starts = s0.astype(dtype)
    seg_ends = s1.astype(dtype)
    channel_count, seg_count = seg_starts.shape[0], seg_starts.shape[1]
    if segment_weights is None:
        seg_weights = jnp.ones((channel_count, seg_count), dtype=dtype)
    else:
        sw = _as_real_float_array(segment_weights, "segment_weights", dtype=dtype)
        if sw.ndim == 1 and channel_count == 1:
            sw = sw[None, :]
        if sw.shape != (channel_count, seg_count):
            raise ValueError(
                f"segment_weights must have shape {(channel_count, seg_count)}; got {sw.shape}."
            )
        seg_weights = sw
    return seg_starts, seg_ends, seg_weights


def _prepare_circular_loops(loop_radii_m: ConvertibleToArray | None, /) -> Array:
    if loop_radii_m is None:
        raise ValueError("circular-loop requires loop_radii_m.")
    r_arr = _as_real_float_array(loop_radii_m, "loop_radii_m")
    if r_arr.ndim == 0:
        r_arr = r_arr[None]
    if r_arr.ndim != 1 or r_arr.shape[0] < 1:
        raise ValueError("loop_radii_m must have shape (K,) with K >= 1.")
    if not isinstance(r_arr, jax_core.Tracer):
        r_np = np.asarray(r_arr, dtype=np.float64)
        if not bool(np.all(np.isfinite(r_np))) or bool(np.any(r_np <= 0.0)):
            raise ValueError("loop_radii_m must be finite and strictly positive.")
    return r_arr


def _normalize_1d_channel_array(value: ConvertibleToArray, name: str, /) -> Array:
    arr = _as_real_float_array(value, name)
    return arr[None] if arr.ndim == 0 else arr


def _validate_thick_solenoid_dims(r_in: Array, r_out: Array, lengths: Array, /) -> None:
    if any(isinstance(v, jax_core.Tracer) for v in (r_in, r_out, lengths)):
        return
    rin_np = np.asarray(r_in, dtype=np.float64)
    rout_np = np.asarray(r_out, dtype=np.float64)
    len_np = np.asarray(lengths, dtype=np.float64)
    if not (
        bool(np.all(np.isfinite(rin_np)))
        and bool(np.all(np.isfinite(rout_np)))
        and bool(np.all(np.isfinite(len_np)))
    ):
        raise ValueError("Solenoid radii and lengths must be finite.")
    if (
        bool(np.any(rin_np <= 0.0))
        or bool(np.any(rout_np <= rin_np))
        or bool(np.any(len_np <= 0.0))
    ):
        raise ValueError(
            "Solenoid requires 0 < inner_radii_m < outer_radii_m and lengths_m > 0."
        )


def _prepare_thick_solenoid_quadrature(
    inner_radii_m: ConvertibleToArray,
    outer_radii_m: ConvertibleToArray,
    lengths_m: ConvertibleToArray,
    radial_order: int,
    axial_order: int,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    r_in = _normalize_1d_channel_array(inner_radii_m, "inner_radii_m")
    r_out = _normalize_1d_channel_array(outer_radii_m, "outer_radii_m")
    lengths = _normalize_1d_channel_array(lengths_m, "lengths_m")
    if r_in.ndim != 1 or r_out.shape != r_in.shape or lengths.shape != r_in.shape:
        raise ValueError(
            "inner_radii_m, outer_radii_m, and lengths_m must share shape (K,)."
        )
    if r_in.shape[0] < 1:
        raise ValueError("thick-solenoid requires at least one coil.")
    dtype = jnp.result_type(r_in.dtype, r_out.dtype, lengths.dtype)
    r_in = r_in.astype(dtype)
    r_out = r_out.astype(dtype)
    lengths = lengths.astype(dtype)
    _validate_thick_solenoid_dims(r_in, r_out, lengths)
    xi_r, w_r = np.polynomial.legendre.leggauss(radial_order)
    xi_z, w_z = np.polynomial.legendre.leggauss(axial_order)
    # Map [-1, 1] -> [0, 1] for radial and [-0.5, 0.5] for axial; weights sum to 1.
    u_r = jnp.asarray(0.5 * (xi_r + 1.0), dtype=dtype)
    u_z = jnp.asarray(0.5 * xi_z, dtype=dtype)
    wt = jnp.asarray(np.outer(0.5 * w_r, 0.5 * w_z).reshape(-1), dtype=dtype)
    ring_radii = (
        r_in[:, None, None]
        + (r_out - r_in)[:, None, None] * u_r[None, :, None]
        + jnp.zeros((1, 1, axial_order), dtype=dtype)
    ).reshape((r_in.shape[0], radial_order * axial_order))
    ring_z = (
        lengths[:, None, None] * u_z[None, None, :]
        + jnp.zeros((1, radial_order, 1), dtype=dtype)
    ).reshape((r_in.shape[0], radial_order * axial_order))
    return r_in, r_out, lengths, ring_radii, ring_z, wt


def _polygonal_field_and_distances(
    pts: Array,
    eff_currents: Array,
    coil_pos: Array,
    coil_rot: Array,
    starts: Array,
    ends: Array,
    weights: Array,
    wire_r: Array,
    mu0: Array,
    /,
) -> tuple[Callable[[Array], Array], Array]:
    dtype = pts.dtype
    pref = mu0 / jnp.asarray(4.0 * math.pi, dtype=dtype)

    def eval_point(point: Array) -> tuple[Array, Array]:
        def one_coil(
            pos_k: Array,
            rot_k: Array,
            s0_k: Array,
            s1_k: Array,
            w_k: Array,
        ) -> tuple[Array, Array]:
            local_pt = jnp.matmul(rot_k.T, point - pos_k, precision=_PRECISION)
            b_segs, dists = jax.vmap(
                lambda a, b, w: _segment_unit_field(local_pt, a, b, w, wire_r, pref)
            )(s0_k, s1_k, w_k)
            b_local = jnp.sum(b_segs, axis=0)
            return jnp.matmul(rot_k, b_local, precision=_PRECISION), jnp.min(dists)

        b_coils, min_dists = jax.vmap(one_coil)(coil_pos, coil_rot, starts, ends, weights)
        return jnp.matmul(eff_currents, b_coils, precision=_PRECISION), jnp.min(min_dists)

    def field_fn(point: Array) -> Array:
        return eval_point(point)[0]

    def dist_fn(point: Array) -> Array:
        return eval_point(point)[1]

    return field_fn, jax.vmap(dist_fn)(pts)


def _circular_loop_field_and_distances(
    pts: Array,
    eff_currents: Array,
    coil_pos: Array,
    coil_rot: Array,
    radii: Array,
    wire_r: Array,
    mu0: Array,
    /,
) -> tuple[Callable[[Array], Array], Array]:
    def field_fn(point: Array) -> Array:
        def one_loop(pos_k: Array, rot_k: Array, rad_k: Array) -> Array:
            local_pt = jnp.matmul(rot_k.T, point - pos_k, precision=_PRECISION)
            b_loc = _circular_loop_unit_field_local(local_pt, rad_k, wire_r, mu0)
            return jnp.matmul(rot_k, b_loc, precision=_PRECISION)

        b_coils = jax.vmap(one_loop)(coil_pos, coil_rot, radii)
        return jnp.matmul(eff_currents, b_coils, precision=_PRECISION)

    def dist_fn(point: Array) -> Array:
        def one_dist(pos_k: Array, rot_k: Array, rad_k: Array) -> Array:
            local_pt = jnp.matmul(rot_k.T, point - pos_k, precision=_PRECISION)
            rho = safe_norm(local_pt[:2], axis=-1)
            return safe_norm(jnp.stack((rho - rad_k, local_pt[2]), axis=-1), axis=-1)

        return jnp.min(jax.vmap(one_dist)(coil_pos, coil_rot, radii))

    return field_fn, jax.vmap(dist_fn)(pts)


def _thick_solenoid_field_and_distances(
    pts: Array,
    eff_currents: Array,
    coil_pos: Array,
    coil_rot: Array,
    r_in: Array,
    r_out: Array,
    half_len: Array,
    q_rad: Array,
    q_z: Array,
    q_w: Array,
    wire_r: Array,
    mu0: Array,
    /,
) -> tuple[Callable[[Array], Array], Array]:
    dtype = pts.dtype
    zero = jnp.asarray(0.0, dtype=dtype)

    def field_fn(point: Array) -> Array:
        def one_solenoid(pos_k: Array, rot_k: Array, rads_k: Array, zs_k: Array) -> Array:
            local_pt = jnp.matmul(rot_k.T, point - pos_k, precision=_PRECISION)

            def one_ring(rad_q: Array, z_q: Array) -> Array:
                shifted = jnp.stack(
                    (local_pt[0], local_pt[1], local_pt[2] - z_q), axis=-1
                )
                return _circular_loop_unit_field_local(shifted, rad_q, wire_r, mu0)

            b_rings = jax.vmap(one_ring)(rads_k, zs_k)
            b_loc = jnp.matmul(q_w, b_rings, precision=_PRECISION)
            return jnp.matmul(rot_k, b_loc, precision=_PRECISION)

        b_coils = jax.vmap(one_solenoid)(coil_pos, coil_rot, q_rad, q_z)
        return jnp.matmul(eff_currents, b_coils, precision=_PRECISION)

    def dist_fn(point: Array) -> Array:
        def one_dist(
            pos_k: Array,
            rot_k: Array,
            rin_k: Array,
            rout_k: Array,
            hl_k: Array,
        ) -> Array:
            local_pt = jnp.matmul(rot_k.T, point - pos_k, precision=_PRECISION)
            rho = safe_norm(local_pt[:2], axis=-1)
            d_rho = jnp.maximum(zero, jnp.maximum(rin_k - rho, rho - rout_k))
            d_z = jnp.maximum(zero, jnp.abs(local_pt[2]) - hl_k)
            return safe_norm(jnp.stack((d_rho, d_z), axis=-1), axis=-1)

        return jnp.min(jax.vmap(one_dist)(coil_pos, coil_rot, r_in, r_out, half_len))

    return field_fn, jax.vmap(dist_fn)(pts)


@final
class BiotSavartCoilFieldProvider(AbstractMagneticFieldProvider):
    """Exact Biot-Savart magnetic field provider linear in coil currents ``I (K,)``."""

    __strict_contract__ = True

    kind: CoilGeometryKind = eqx.field(static=True)
    coil_positions_m: Float[MagneticChannelDim, Literal[3]]
    coil_orientations_quat: Float[MagneticChannelDim, Literal[4]]
    turns: Float[MagneticChannelDim]
    wire_radius_m: float = eqx.field(static=True)
    vacuum_permeability: float = eqx.field(static=True)
    segment_starts_m: Float[MagneticChannelDim, AnyDim, Literal[3]] | None
    segment_ends_m: Float[MagneticChannelDim, AnyDim, Literal[3]] | None
    segment_weights: Float[MagneticChannelDim, AnyDim] | None
    loop_radii_m: Float[MagneticChannelDim] | None
    inner_radii_m: Float[MagneticChannelDim] | None
    outer_radii_m: Float[MagneticChannelDim] | None
    lengths_m: Float[MagneticChannelDim] | None
    quadrature_radii_m: Float[MagneticChannelDim, AnyDim] | None
    quadrature_z_m: Float[MagneticChannelDim, AnyDim] | None
    quadrature_weights: Float[AnyDim] | None
    provider_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        kind: CoilGeometryKind,
        *,
        segment_starts_m: ConvertibleToArray | None = None,
        segment_ends_m: ConvertibleToArray | None = None,
        segment_weights: ConvertibleToArray | None = None,
        loop_radii_m: ConvertibleToArray | None = None,
        inner_radii_m: ConvertibleToArray | None = None,
        outer_radii_m: ConvertibleToArray | None = None,
        lengths_m: ConvertibleToArray | None = None,
        coil_positions_m: ConvertibleToArray | None = None,
        coil_orientations_quat: ConvertibleToArray | None = None,
        turns: ConvertibleToArray | None = None,
        wire_radius_m: float = 1.0e-4,
        radial_quadrature_order: int = 8,
        axial_quadrature_order: int = 8,
        vacuum_permeability: float = VACUUM_PERMEABILITY_SI,
    ) -> None:
        kind_ = parse(kind, CoilGeometryKind, "kind")
        r_wire = positive_finite_float(wire_radius_m, "wire_radius_m")
        mu0 = positive_finite_float(vacuum_permeability, "vacuum_permeability")
        seg_starts: Array | None = None
        seg_ends: Array | None = None
        seg_weights: Array | None = None
        radii: Array | None = None
        r_in: Array | None = None
        r_out: Array | None = None
        lengths: Array | None = None
        q_radii: Array | None = None
        q_z: Array | None = None
        q_weights: Array | None = None
        payload: dict[str, object] = {
            "kind": "biot-savart-coil-field-provider",
            "geometry_kind": kind_,
            "wire_radius_m": r_wire,
            "vacuum_permeability": mu0,
        }
        match kind_:
            case "polygonal-segments":
                seg_starts, seg_ends, seg_weights = _prepare_polygonal_segments(
                    segment_starts_m, segment_ends_m, segment_weights
                )
                channel_count = seg_starts.shape[0]
                dtype = seg_starts.dtype
                payload["channel_count"] = channel_count
                payload["segment_count"] = seg_starts.shape[1]
                payload["segment_starts_m"] = _array_fingerprint(seg_starts)
                payload["segment_ends_m"] = _array_fingerprint(seg_ends)
                payload["segment_weights"] = _array_fingerprint(seg_weights)
            case "circular-loop":
                radii = _prepare_circular_loops(loop_radii_m)
                channel_count = radii.shape[0]
                dtype = radii.dtype
                payload["channel_count"] = channel_count
                payload["loop_radii_m"] = _array_fingerprint(radii)
            case "thick-solenoid":
                if inner_radii_m is None or outer_radii_m is None or lengths_m is None:
                    raise ValueError(
                        "thick-solenoid requires inner_radii_m, outer_radii_m, and lengths_m."
                    )
                nr = positive_integer(radial_quadrature_order, "radial_quadrature_order")
                nz = positive_integer(axial_quadrature_order, "axial_quadrature_order")
                r_in, r_out, lengths, q_radii, q_z, q_weights = (
                    _prepare_thick_solenoid_quadrature(
                        inner_radii_m, outer_radii_m, lengths_m, nr, nz
                    )
                )
                channel_count = r_in.shape[0]
                dtype = r_in.dtype
                payload["channel_count"] = channel_count
                payload["radial_quadrature_order"] = nr
                payload["axial_quadrature_order"] = nz
                payload["inner_radii_m"] = _array_fingerprint(r_in)
                payload["outer_radii_m"] = _array_fingerprint(r_out)
                payload["lengths_m"] = _array_fingerprint(lengths)
            case _:
                assert_never(kind_)

        positions, orientations = _normalize_coil_poses(
            channel_count, coil_positions_m, coil_orientations_quat
        )
        positions_d = positions.astype(dtype)
        orientations_d = orientations.astype(dtype)
        turns_arr = _normalize_turns(channel_count, turns, dtype)
        payload["coil_positions_m"] = _array_fingerprint(positions_d)
        payload["coil_orientations_quat"] = _array_fingerprint(orientations_d)
        payload["turns"] = _array_fingerprint(turns_arr)
        self.kind = kind_
        self.coil_positions_m = positions_d
        self.coil_orientations_quat = orientations_d
        self.turns = turns_arr
        self.wire_radius_m = r_wire
        self.vacuum_permeability = mu0
        self.segment_starts_m = seg_starts
        self.segment_ends_m = seg_ends
        self.segment_weights = seg_weights
        self.loop_radii_m = radii
        self.inner_radii_m = r_in
        self.outer_radii_m = r_out
        self.lengths_m = lengths
        self.quadrature_radii_m = q_radii
        self.quadrature_z_m = q_z
        self.quadrature_weights = q_weights
        self.provider_id = canonical_fingerprint(payload)

    @property
    def channel_count(self) -> int:
        """Number of independent current channels ``K``."""
        return self.coil_positions_m.shape[0]

    def _normalize_currents(
        self,
        actuation_state: MagneticActuationState,
        dtype: jnp.dtype | None = None,
    ) -> Array:
        if actuation_state is None:
            raise ValueError(
                "BiotSavartCoilFieldProvider requires a current vector I of shape (K,)."
            )
        currents = _as_real_float_actuation(
            actuation_state, "actuation_state", dtype=dtype
        )
        if currents.shape == () and self.channel_count == 1:
            return currents[None]
        if currents.shape != (self.channel_count,):
            raise ValueError(
                f"actuation_state currents must have shape ({self.channel_count},); "
                f"got {currents.shape}."
            )
        return currents

    def _build_geometry_evaluator(
        self,
        pts: Array,
        eff_currents: Array,
        coil_pos: Array,
        coil_rot: Array,
        wire_r: Array,
        mu0: Array,
        dtype: jnp.dtype,
        /,
    ) -> tuple[Callable[[Array], Array], Array, tuple[Array, ...]]:
        match self.kind:
            case "polygonal-segments":
                if (
                    self.segment_starts_m is None
                    or self.segment_ends_m is None
                    or self.segment_weights is None
                ):
                    raise RuntimeError("Missing polygonal segment data.")
                starts_d = self.segment_starts_m.astype(dtype)
                ends_d = self.segment_ends_m.astype(dtype)
                weights_d = self.segment_weights.astype(dtype)
                field_fn, min_dist = _polygonal_field_and_distances(
                    pts,
                    eff_currents,
                    coil_pos,
                    coil_rot,
                    starts_d,
                    ends_d,
                    weights_d,
                    wire_r,
                    mu0,
                )
                return field_fn, min_dist, (starts_d, ends_d, weights_d)
            case "circular-loop":
                if self.loop_radii_m is None:
                    raise RuntimeError("Missing circular loop radii.")
                radii_d = self.loop_radii_m.astype(dtype)
                field_fn, min_dist = _circular_loop_field_and_distances(
                    pts,
                    eff_currents,
                    coil_pos,
                    coil_rot,
                    radii_d,
                    wire_r,
                    mu0,
                )
                return field_fn, min_dist, (radii_d,)
            case "thick-solenoid":
                if (
                    self.inner_radii_m is None
                    or self.outer_radii_m is None
                    or self.lengths_m is None
                    or self.quadrature_radii_m is None
                    or self.quadrature_z_m is None
                    or self.quadrature_weights is None
                ):
                    raise RuntimeError("Missing thick solenoid data.")
                r_in_d = self.inner_radii_m.astype(dtype)
                r_out_d = self.outer_radii_m.astype(dtype)
                lengths_d = self.lengths_m.astype(dtype)
                q_rad_d = self.quadrature_radii_m.astype(dtype)
                q_z_d = self.quadrature_z_m.astype(dtype)
                q_w_d = self.quadrature_weights.astype(dtype)
                field_fn, min_dist = _thick_solenoid_field_and_distances(
                    pts,
                    eff_currents,
                    coil_pos,
                    coil_rot,
                    r_in_d,
                    r_out_d,
                    jnp.asarray(0.5, dtype=dtype) * lengths_d,
                    q_rad_d,
                    q_z_d,
                    q_w_d,
                    wire_r,
                    mu0,
                )
                return (
                    field_fn,
                    min_dist,
                    (r_in_d, r_out_d, lengths_d, q_rad_d, q_z_d, q_w_d),
                )
            case _:
                assert_never(self.kind)

    def evaluate(
        self,
        positions_m: ConvertibleToArray,
        actuation_state: MagneticActuationState = None,
        time_s: ConvertibleToArray = 0.0,
        /,
        *,
        include_hessian: bool = False,
    ) -> MagneticFieldSample:
        del time_s
        if not isinstance(include_hessian, bool):
            raise TypeError("include_hessian must be a bool.")
        pts = _normalize_observer_positions(positions_m)
        raw_currents = self._normalize_currents(actuation_state)
        dtype = jnp.result_type(
            pts.dtype, raw_currents.dtype, self.coil_positions_m.dtype
        )
        pts = pts.astype(dtype)
        currents = raw_currents.astype(dtype)
        turns_d = self.turns.astype(dtype)
        eff_currents = currents * turns_d
        coil_pos = self.coil_positions_m.astype(dtype)
        coil_quat = self.coil_orientations_quat.astype(dtype)
        coil_rot = _quaternion_to_rotation_matrix(coil_quat)
        wire_r = jnp.asarray(self.wire_radius_m, dtype=dtype)
        mu0 = jnp.asarray(self.vacuum_permeability, dtype=dtype)
        field_fn, min_wire_dist, geom_deps = self._build_geometry_evaluator(
            pts, eff_currents, coil_pos, coil_rot, wire_r, mu0, dtype
        )
        field_t, grad_t, hess_t, div_res, curl_res = compute_field_and_derivatives(
            field_fn, pts, include_hessian=include_hessian
        )
        singular = min_wire_dist < wire_r
        field_t, grad_t, hess_t = _guard_singular_field_outputs(
            field_t,
            grad_t,
            hess_t,
            singular,
            pts,
            extra_dependencies=(currents, turns_d, coil_pos, coil_quat, *geom_deps),
            message="BiotSavartCoilFieldProvider derivative is undefined inside wire core.",
        )
        status = _status_bit_mask(singular, MagnetostaticStatus.SINGULAR_NEAR_FIELD)
        margin = min_wire_dist - wire_r
        return _build_field_sample(
            field_t,
            grad_t,
            hess_t,
            div_res,
            curl_res,
            status,
            margin,
            self.provider_id,
        )


# ---------------------------------------------------------------------------
# 5. Affine calibrated coil field provider
# ---------------------------------------------------------------------------


@final
class AffineCoilFieldProvider(AbstractMagneticFieldProvider):
    """Calibrated linear-in-current, affine-in-position coil field model.

    Evaluates ``B(x, I) = sum_c I_c (B0_c + G_c (x - x0))`` with validated
    symmetric trace-free per-channel gradient tensors ``G_c``.
    """

    __strict_contract__ = True

    uniform_field_per_current: Float[MagneticChannelDim, Literal[3]]
    field_gradient_per_current: Float[MagneticChannelDim, Literal[3], Literal[3]]
    field_origin: Float[Literal[3]]
    position_bounds: tuple[Float[Literal[3]], Float[Literal[3]]]
    calibration_id: Identifier = eqx.field(static=True)
    source_manifest_id: Identifier = eqx.field(static=True)
    provider_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        uniform_field_per_current: ConvertibleToArray,
        field_gradient_per_current: ConvertibleToArray,
        field_origin: ConvertibleToArray,
        *,
        position_bounds: tuple[ConvertibleToArray, ConvertibleToArray],
        calibration_id: str,
        source_manifest_id: str = "native-affine",
        symmetry_tolerance: float = 1.0e-10,
    ) -> None:
        scope = Scope()
        b0 = parse(
            _as_real_float_array(uniform_field_per_current, "uniform_field_per_current"),
            Float[MagneticChannelDim, Literal[3]],
            "uniform_field_per_current",
            scope=scope,
        )
        g0 = parse(
            _as_real_float_array(
                field_gradient_per_current, "field_gradient_per_current"
            ),
            Float[MagneticChannelDim, Literal[3], Literal[3]],
            "field_gradient_per_current",
            scope=scope,
        )
        origin = _normalize_vec3(field_origin, "field_origin")
        dtype = jnp.result_type(b0.dtype, g0.dtype, origin.dtype)
        b0 = b0.astype(dtype)
        g0 = g0.astype(dtype)
        origin = origin.astype(dtype)
        bounds = _normalize_bounds3(position_bounds, "position_bounds", dtype=dtype)
        cal_id = canonical_identifier(calibration_id, "calibration_id")
        manifest_id = canonical_identifier(source_manifest_id, "source_manifest_id")
        sym_tol = positive_finite_float(symmetry_tolerance, "symmetry_tolerance")

        if not any(isinstance(v, jax_core.Tracer) for v in (b0, g0, origin)):
            b0_np = np.asarray(b0, dtype=np.float64)
            g0_np = np.asarray(g0, dtype=np.float64)
            origin_np = np.asarray(origin, dtype=np.float64)
            if not (
                bool(np.all(np.isfinite(b0_np)))
                and bool(np.all(np.isfinite(g0_np)))
                and bool(np.all(np.isfinite(origin_np)))
            ):
                raise ValueError("AffineCoilFieldProvider parameters must be finite.")
            scale = np.maximum(1.0, np.max(np.abs(g0_np), axis=(-2, -1)))
            asym = np.max(np.abs(g0_np - np.swapaxes(g0_np, -1, -2)), axis=(-2, -1))
            if bool(np.any(asym > sym_tol * scale)):
                raise ValueError(
                    "field_gradient_per_current must be symmetric (curl B = 0) for every channel."
                )
            trace_err = np.abs(np.trace(g0_np, axis1=-2, axis2=-1))
            if bool(np.any(trace_err > sym_tol * scale)):
                raise ValueError(
                    "field_gradient_per_current must be trace-free (div B = 0) for every channel."
                )
            data_fp: object = {
                "b0": array_tree_fingerprint(b0_np),
                "g0": array_tree_fingerprint(g0_np),
                "origin": array_tree_fingerprint(origin_np),
            }
        else:
            data_fp = {"channels": b0.shape[0], "dtype": str(dtype)}

        self.uniform_field_per_current = b0
        self.field_gradient_per_current = g0
        self.field_origin = origin
        self.position_bounds = bounds
        self.calibration_id = cal_id
        self.source_manifest_id = manifest_id
        self.provider_id = canonical_fingerprint(
            {
                "kind": "affine-coil-field-provider",
                "calibration_id": cal_id,
                "source_manifest_id": manifest_id,
                "data": data_fp,
            }
        )

    @property
    def channel_count(self) -> int:
        """Number of independent coil current channels ``K``."""
        return self.uniform_field_per_current.shape[0]

    def evaluate(
        self,
        positions_m: ConvertibleToArray,
        actuation_state: MagneticActuationState = None,
        time_s: ConvertibleToArray = 0.0,
        /,
        *,
        include_hessian: bool = False,
    ) -> MagneticFieldSample:
        del time_s
        if not isinstance(include_hessian, bool):
            raise TypeError("include_hessian must be a bool.")
        if actuation_state is None:
            raise ValueError(
                "AffineCoilFieldProvider requires a current vector I of shape (K,)."
            )
        pts = _normalize_observer_positions(positions_m)
        raw_i = _as_real_float_actuation(actuation_state, "actuation_state")
        if raw_i.shape != (self.channel_count,):
            raise ValueError(
                f"actuation_state currents must have shape ({self.channel_count},); "
                f"got {raw_i.shape}."
            )
        dtype = jnp.result_type(
            pts.dtype, raw_i.dtype, self.uniform_field_per_current.dtype
        )
        pts = pts.astype(dtype)
        currents = raw_i.astype(dtype)
        b0_total = jnp.matmul(
            currents,
            self.uniform_field_per_current.astype(dtype),
            precision=_PRECISION,
        )
        g_total = jnp.tensordot(
            currents,
            self.field_gradient_per_current.astype(dtype),
            axes=([0], [0]),
            precision=_PRECISION,
        )
        dx = pts - self.field_origin.astype(dtype)[None, :]
        field_t = b0_total[None, :] + jnp.matmul(dx, g_total.T, precision=_PRECISION)
        n_obs = pts.shape[0]
        grad_t = jnp.broadcast_to(g_total[None, :, :], (n_obs, 3, 3))
        hess_t = jnp.zeros((n_obs, 3, 3, 3), dtype=dtype) if include_hessian else None
        div_res, curl_res = _divergence_and_curl_residuals(grad_t)
        roi_margin = _box_margin(
            pts,
            self.position_bounds[0].astype(dtype),
            self.position_bounds[1].astype(dtype),
        )
        outside_roi = roi_margin < jnp.asarray(0.0, dtype=dtype)
        status = _status_bit_mask(outside_roi, MagnetostaticStatus.OUTSIDE_ROI)
        return _build_field_sample(
            field_t,
            grad_t,
            hess_t,
            div_res,
            curl_res,
            status,
            roi_margin,
            self.provider_id,
            check_maxwell_residuals=True,
        )


# ---------------------------------------------------------------------------
# 6. Linear superposition provider
# ---------------------------------------------------------------------------


def _unpack_superposed_states(
    providers: tuple[AbstractMagneticFieldProvider, ...],
    actuation_state: MagneticActuationState,
    /,
) -> tuple[MagneticActuationState, ...]:
    if actuation_state is None:
        return (None,) * len(providers)
    if isinstance(actuation_state, Mapping):
        missing = [
            provider.provider_id
            for provider in providers
            if provider.provider_id not in actuation_state
        ]
        if missing:
            raise KeyError(
                f"SuperposedMagneticFieldProvider actuation_state missing keys: {missing}."
            )
        return tuple(actuation_state[provider.provider_id] for provider in providers)
    if isinstance(actuation_state, (tuple, list)):
        if len(actuation_state) != len(providers):
            raise ValueError(
                f"SuperposedMagneticFieldProvider expects {len(providers)} actuation states; "
                f"got {len(actuation_state)}."
            )
        return tuple(actuation_state)
    raise TypeError(
        "SuperposedMagneticFieldProvider actuation_state must be None, a sequence "
        "matching providers, or a mapping keyed by provider_id."
    )


@final
class SuperposedMagneticFieldProvider(AbstractMagneticFieldProvider):
    """Exact linear superposition of multiple magnetostatic field providers."""

    __strict_contract__ = True

    providers: tuple[AbstractMagneticFieldProvider, ...]
    provider_id: Identifier = eqx.field(static=True)

    def __init__(self, providers: Sequence[AbstractMagneticFieldProvider], /) -> None:
        if isinstance(providers, (str, bytes)):
            raise TypeError(
                "providers must be a sequence of AbstractMagneticFieldProvider values."
            )
        items = tuple(providers)
        if not items:
            raise ValueError(
                "SuperposedMagneticFieldProvider requires at least one provider."
            )
        if any(not isinstance(item, AbstractMagneticFieldProvider) for item in items):
            raise TypeError("Every provider must be an AbstractMagneticFieldProvider.")
        self.providers = items
        self.provider_id = canonical_fingerprint(
            {
                "kind": "superposed-magnetic-field-provider",
                "providers": [item.provider_id for item in items],
            }
        )

    def source_positions(
        self, actuation_state: MagneticActuationState = None
    ) -> Array | None:
        states = _unpack_superposed_states(self.providers, actuation_state)
        positions = [
            pos
            for provider, state in zip(self.providers, states, strict=True)
            if (pos := provider.source_positions(state)) is not None
        ]
        if len(positions) == 1:
            return positions[0]
        return None

    def evaluate(
        self,
        positions_m: ConvertibleToArray,
        actuation_state: MagneticActuationState = None,
        time_s: ConvertibleToArray = 0.0,
        /,
        *,
        include_hessian: bool = False,
    ) -> MagneticFieldSample:
        if not isinstance(include_hessian, bool):
            raise TypeError("include_hessian must be a bool.")
        states = _unpack_superposed_states(self.providers, actuation_state)
        samples = tuple(
            provider.evaluate(positions_m, state, time_s, include_hessian=include_hessian)
            for provider, state in zip(self.providers, states, strict=True)
        )
        dtype = jnp.result_type(*(sample.field_t.dtype for sample in samples))
        field_t = sum(
            (sample.field_t.astype(dtype) for sample in samples[1:]),
            start=samples[0].field_t.astype(dtype),
        )
        grad_t = sum(
            (sample.gradient_t_per_m.astype(dtype) for sample in samples[1:]),
            start=samples[0].gradient_t_per_m.astype(dtype),
        )
        hess_t: Array | None = None
        if include_hessian:
            hessians = [
                sample.hessian_t_per_m2.astype(dtype)
                for sample in samples
                if sample.hessian_t_per_m2 is not None
            ]
            hess_t = sum(hessians[1:], start=hessians[0])
        div_res, curl_res = _divergence_and_curl_residuals(grad_t)
        status = samples[0].status_bits
        for sample in samples[1:]:
            status = status | sample.status_bits
        ratios = [
            sample.field_cancellation_ratio.astype(dtype)
            for sample in samples
            if sample.field_cancellation_ratio is not None
        ]
        cancellation: Array | None = (
            None if not ratios else jnp.minimum.reduce(jnp.stack(ratios, axis=0), axis=0)
        )
        admissibility = combine_admissibility(
            tuple(sample.admissibility for sample in samples),
            self.provider_id,
        )
        return MagneticFieldSample(
            field_t=field_t,
            gradient_t_per_m=grad_t,
            hessian_t_per_m2=hess_t,
            divergence_residual=div_res,
            curl_residual=curl_res,
            field_cancellation_ratio=cancellation,
            status_bits=status,
            admissibility=admissibility,
        )


__all__ = [
    "AffineCoilFieldProvider",
    "BiotSavartCoilFieldProvider",
    "CoilGeometryKind",
    "FiniteMagnetShape",
    "FinitePermanentMagnetFieldProvider",
    "MagneticWaveformKind",
    "MovingMagnetState",
    "PointDipoleMagneticFieldProvider",
    "SuperposedMagneticFieldProvider",
    "UniformWaveformMagneticFieldProvider",
    "UniformWaveformState",
    "advance_phase",
]
