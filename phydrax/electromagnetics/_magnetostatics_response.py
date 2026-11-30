#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Magnetic body wrench responses, demagnetization, and dipole-dipole interactions."""

from __future__ import annotations

import math
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.core as jax_core
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._admissibility import (
    AdmissibilityHeader,
    AdmissibilityReason,
    combine_admissibility,
    guard_derivative_validity,
    safe_norm,
)
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import positive_finite_float, positive_integer
from ..linalg import (
    DenseLinearOperator,
    DenseLU,
    DifferentiationPolicy,
    FailurePolicy,
    LinearSolvePolicy,
    LinearSystem,
    solve,
)
from ..nonlinear import LocalRootPlan, VectorLocalRootPlan
from ..special import elliprd, langevin
from ..typing import (
    Bool,
    checked,
    ConvertibleToArray,
    Float,
    Identifier,
    parse,
    Scalar,
    UInt32,
)
from ._magnetostatics_core import (
    _admissibility_reasons_from_status,
    _as_real_float_array,
    _normalize_scalar,
    _normalize_vec3,
    _PRECISION,
    _quaternion_to_rotation_matrix,
    _status_bit_mask,
    MagneticBodyDim,
    MagneticFieldSample,
    MagnetostaticStatus,
    VACUUM_PERMEABILITY_SI,
)


type MagnetizationLaw = Literal["langevin", "frohlich-kennelly", "linear-saturated"]

# Exact Maclaurin coefficients for L(x)/x = sum c_n x^{2n} (matching phydrax.special._langevin).
_LANGEVIN_OVER_X_COEFFS: tuple[float, ...] = (
    1.0 / 3.0,
    -1.0 / 45.0,
    2.0 / 945.0,
    -1.0 / 4725.0,
    2.0 / 93555.0,
    -1382.0 / 638512875.0,
    4.0 / 18243225.0,
    -2.2214608789979678e-08,
    2.2507846516808994e-09,
    -2.2805151204592183e-10,
    2.3106432599002624e-11,
    -2.3411706819824882e-12,
    2.3721017400233653e-13,
)

# Exact Maclaurin coefficients for int_0^x L(t) dt = ln(sinh(x)/x) = x^2 * sum a_n x^{2n}.
_LANGEVIN_POTENTIAL_COEFFS: tuple[float, ...] = (
    1.0 / 6.0,
    -1.0 / 180.0,
    1.0 / 2835.0,
    -1.0 / 37800.0,
    1.0 / 467775.0,
    -691.0 / 3831077250.0,
    1.0 / 63851287.5,
)


# ---------------------------------------------------------------------------
# 1. Triaxial ellipsoid demagnetization factors via Carlson R_D
# ---------------------------------------------------------------------------


def ellipsoid_demagnetization_factors(semi_axes: ConvertibleToArray, /) -> Array:
    """Compute exact demagnetization factors ``(N_x, N_y, N_z)`` of a triaxial ellipsoid.

    Uses ``N_i = (a b c / 3) * elliprd(a_j^2, a_k^2, a_i^2)`` (Osborn 1945),
    which evaluates spheres ``(1/3, 1/3, 1/3)``, prolate/oblate spheroids, and
    general triaxial ellipsoids smoothly and differentiably with ``sum(N) == 1``.
    """
    axes = _as_real_float_array(semi_axes, "semi_axes")
    if axes.ndim < 1 or axes.shape[-1] != 3:
        raise ValueError(f"semi_axes must have trailing shape (3,); got {axes.shape}.")
    if not isinstance(axes, jax_core.Tracer):
        axes_np = np.asarray(axes, dtype=np.float64)
        if not bool(np.all(np.isfinite(axes_np))) or bool(np.any(axes_np <= 0.0)):
            raise ValueError("semi_axes must be finite and strictly positive.")
    dtype = axes.dtype
    scale = jax.lax.stop_gradient(jnp.max(axes, axis=-1, keepdims=True))
    safe_scale = jnp.where(
        scale > jnp.asarray(0.0, dtype=dtype), scale, jnp.asarray(1.0, dtype=dtype)
    )
    norm_axes = axes / safe_scale
    a = norm_axes[..., 0]
    b = norm_axes[..., 1]
    c = norm_axes[..., 2]
    a2, b2, c2 = a * a, b * b, c * c
    pref = (a * b * c) * jnp.asarray(1.0 / 3.0, dtype=dtype)
    n_x = pref * elliprd(b2, c2, a2)
    n_y = pref * elliprd(c2, a2, b2)
    n_z = pref * elliprd(a2, b2, c2)
    return jnp.stack((n_x, n_y, n_z), axis=-1)


# ---------------------------------------------------------------------------
# 2. Shared wrench evaluation container and input normalization
# ---------------------------------------------------------------------------


@final
class MagneticWrenchEvaluation(StrictModule):
    """Magnetic dipole moment, wrench, reciprocal source reaction, and energy."""

    __strict_contract__ = True

    moment_world_a_m2: Float[MagneticBodyDim, Literal[3]]
    force_n: Float[MagneticBodyDim, Literal[3]]
    torque_nm: Float[MagneticBodyDim, Literal[3]]
    reaction_force_n: Float[MagneticBodyDim, Literal[3]]
    reaction_torque_about_source_nm: Float[MagneticBodyDim, Literal[3]] | None
    zeeman_energy_j: Float[MagneticBodyDim]
    coenergy_j: Float[MagneticBodyDim]
    converged: Bool[MagneticBodyDim]
    residual_norm: Float[MagneticBodyDim]
    admissibility: AdmissibilityHeader


def _normalize_batched_quaternions(
    orientation_quat: ConvertibleToArray, body_count: int, dtype: jnp.dtype, /
) -> Array:
    quat = _as_real_float_array(orientation_quat, "orientation_quat", dtype=dtype)
    if quat.shape == (4,):
        return jnp.broadcast_to(quat[None, :], (body_count, 4))
    if quat.shape == (body_count, 4):
        return quat
    raise ValueError(
        f"orientation_quat must have shape (4,) or ({body_count}, 4); got {quat.shape}."
    )


def _normalize_optional_batched_vec3(
    value: ConvertibleToArray | None, name: str, body_count: int, dtype: jnp.dtype, /
) -> Array | None:
    if value is None:
        return None
    arr = _as_real_float_array(value, name, dtype=dtype)
    if arr.shape == (3,):
        return jnp.broadcast_to(arr[None, :], (body_count, 3))
    if arr.shape == (body_count, 3):
        return arr
    raise ValueError(
        f"{name} must have shape (3,) or ({body_count}, 3); got {arr.shape}."
    )


def _compute_reciprocal_reaction(
    force_n: Array,
    torque_nm: Array,
    body_position_m: ConvertibleToArray | None,
    source_position_m: ConvertibleToArray | None,
    /,
) -> tuple[Array, Array | None]:
    reaction_force = -force_n
    if body_position_m is None or source_position_m is None:
        return reaction_force, None
    body_count = force_n.shape[0]
    dtype = force_n.dtype
    body_pos = _normalize_optional_batched_vec3(
        body_position_m, "body_position_m", body_count, dtype
    )
    src_pos = _normalize_optional_batched_vec3(
        source_position_m, "source_position_m", body_count, dtype
    )
    if body_pos is None or src_pos is None:
        return reaction_force, None
    lever = body_pos - src_pos
    reaction_torque = -torque_nm - jnp.cross(lever, force_n)
    return reaction_force, reaction_torque


# ---------------------------------------------------------------------------
# 3. Permanent magnet response plan
# ---------------------------------------------------------------------------


@final
class PermanentMagnetResponsePlan(StrictModule, NonTrainableState):
    """Rigid permanent-magnet wrench response with exact reciprocal reaction routing."""

    __strict_contract__ = True

    moment_body_a_m2: Float[Literal[3]]
    plan_id: Identifier = eqx.field(static=True)

    def __init__(self, moment_body_a_m2: ConvertibleToArray) -> None:
        moment = _normalize_vec3(moment_body_a_m2, "moment_body_a_m2")
        if not isinstance(moment, jax_core.Tracer):
            m_np = np.asarray(moment, dtype=np.float64)
            if not bool(np.all(np.isfinite(m_np))):
                raise ValueError("moment_body_a_m2 must be finite.")
            m_fp: object = array_tree_fingerprint(m_np)
        else:
            m_fp = {"shape": list(moment.shape), "dtype": str(moment.dtype)}
        self.moment_body_a_m2 = moment
        self.plan_id = canonical_fingerprint(
            {"kind": "permanent-magnet-response-plan", "moment_body_a_m2": m_fp}
        )

    @checked
    def evaluate(
        self,
        orientation_quat: ConvertibleToArray,
        field_sample: MagneticFieldSample,
        /,
        *,
        body_position_m: ConvertibleToArray | None = None,
        source_position_m: ConvertibleToArray | None = None,
    ) -> MagneticWrenchEvaluation:
        """Compute ``m_world``, ``tau = m x B``, ``F = (grad B)^T m``, and reaction."""
        b_field = field_sample.field_t
        grad_b = field_sample.gradient_t_per_m
        body_count = b_field.shape[0]
        raw_q = _as_real_float_array(orientation_quat, "orientation_quat")
        dtype = jnp.result_type(b_field.dtype, raw_q.dtype, self.moment_body_a_m2.dtype)
        b_field = b_field.astype(dtype)
        grad_b = grad_b.astype(dtype)
        quats = _normalize_batched_quaternions(raw_q, body_count, dtype)
        rots = _quaternion_to_rotation_matrix(quats)
        m_body = self.moment_body_a_m2.astype(dtype)
        m_world = jnp.matmul(rots, m_body[None, :, None], precision=_PRECISION)[:, :, 0]
        torque_nm = jnp.cross(m_world, b_field)
        force_n = jnp.matmul(
            jnp.swapaxes(grad_b, -1, -2),
            m_world[:, :, None],
            precision=_PRECISION,
        )[:, :, 0]
        reaction_force, reaction_torque = _compute_reciprocal_reaction(
            force_n, torque_nm, body_position_m, source_position_m
        )
        m_dot_b = jnp.sum(m_world * b_field, axis=-1)
        zeeman_energy = -m_dot_b
        coenergy = m_dot_b

        q_norms = safe_norm(quats, axis=-1)
        q_valid = jnp.all(jnp.isfinite(quats), axis=-1) & (
            q_norms > jnp.asarray(0.0, dtype=dtype)
        )
        finite_out = (
            q_valid
            & jnp.all(jnp.isfinite(force_n), axis=-1)
            & jnp.all(jnp.isfinite(torque_nm), axis=-1)
            & jnp.isfinite(zeeman_energy)
        )
        zero_u32 = jnp.asarray(0, dtype=jnp.uint32)
        reasons = jnp.where(
            finite_out,
            zero_u32,
            jnp.asarray(int(AdmissibilityReason.NONFINITE), dtype=jnp.uint32),
        )
        margin = jnp.where(
            finite_out,
            jnp.ones((body_count,), dtype=dtype),
            jnp.asarray(-1.0, dtype=dtype),
        )
        evidence_id = canonical_fingerprint(
            {"kind": "permanent-magnet-wrench-eval", "plan_id": self.plan_id}
        )
        local_adm = AdmissibilityHeader(margin, reasons, self.plan_id, evidence_id)
        admissibility = combine_admissibility(
            (field_sample.admissibility, local_adm), self.plan_id
        )
        return MagneticWrenchEvaluation(
            moment_world_a_m2=m_world,
            force_n=force_n,
            torque_nm=torque_nm,
            reaction_force_n=reaction_force,
            reaction_torque_about_source_nm=reaction_torque,
            zeeman_energy_j=zeeman_energy,
            coenergy_j=coenergy,
            converged=jnp.ones((body_count,), dtype=jnp.bool_),
            residual_norm=jnp.zeros((body_count,), dtype=dtype),
            admissibility=admissibility,
        )


# ---------------------------------------------------------------------------
# 4. Superparamagnetic response plan (isotropic sphere + anisotropic ellipsoid)
# ---------------------------------------------------------------------------


def _horner_eval(coeffs: tuple[float, ...], x: Array, /) -> Array:
    dtype = x.dtype
    acc = jnp.full_like(x, coeffs[-1])
    for coeff in reversed(coeffs[:-1]):
        acc = acc * x + jnp.asarray(coeff, dtype=dtype)
    return acc


def _langevin_over_x_from_sq(x_sq: Array, /) -> Array:
    """Evaluate ``L(x)/x`` smoothly from ``x^2 >= 0`` with exact ``C^inf`` AD at ``0``."""
    dtype = x_sq.dtype
    threshold = jnp.asarray(0.49, dtype=dtype)
    small = x_sq < threshold
    safe_small = jnp.where(small, x_sq, jnp.zeros_like(x_sq))
    series = _horner_eval(_LANGEVIN_OVER_X_COEFFS, safe_small)
    safe_large_sq = jnp.where(small, jnp.ones_like(x_sq), x_sq)
    x_large = jnp.sqrt(safe_large_sq)
    direct = langevin(x_large) / x_large
    return jnp.where(small, series, direct)


def _langevin_potential_from_sq(x_sq: Array, /) -> Array:
    """Evaluate ``int_0^x L(t) dt = ln(sinh(x)/x)`` overflow-safely from ``x^2 >= 0``."""
    dtype = x_sq.dtype
    threshold = jnp.asarray(0.04, dtype=dtype)
    small = x_sq < threshold
    safe_small = jnp.where(small, x_sq, jnp.zeros_like(x_sq))
    series = safe_small * _horner_eval(_LANGEVIN_POTENTIAL_COEFFS, safe_small)
    safe_large_sq = jnp.where(small, jnp.ones_like(x_sq), x_sq)
    x_large = jnp.sqrt(safe_large_sq)
    two = jnp.asarray(2.0, dtype=dtype)
    direct = x_large - jnp.log(two * x_large) + jnp.log1p(-jnp.exp(-two * x_large))
    return jnp.where(small, series, direct)


def _fk_potential(u: Array, /) -> Array:
    """Evaluate ``int_0^u t/(1+t) dt = u - log1p(u)`` accurately for small and large ``u >= 0``."""
    dtype = u.dtype
    small = u < jnp.asarray(1.0e-3, dtype=dtype)
    safe_u = jnp.where(small, u, jnp.zeros_like(u))
    u2 = safe_u * safe_u
    series = u2 * (
        jnp.asarray(0.5, dtype=dtype)
        + safe_u
        * (
            jnp.asarray(-1.0 / 3.0, dtype=dtype)
            + safe_u
            * (
                jnp.asarray(0.25, dtype=dtype)
                + safe_u
                * (
                    jnp.asarray(-0.2, dtype=dtype)
                    + safe_u * jnp.asarray(1.0 / 6.0, dtype=dtype)
                )
            )
        )
    )
    direct = u - jnp.log1p(jnp.where(small, jnp.zeros_like(u), u))
    return jnp.where(small, series, direct)


def _material_psi_and_law(
    law: MagnetizationLaw,
    h_int: Array,
    m_sat: Array,
    chi0: Array,
    /,
) -> tuple[Array, Array]:
    """Return ``(M_law(H_int), psi(||H_int||))`` where ``grad_{H_int} psi = M_law``."""
    dtype = h_int.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    h_sq = jnp.sum(h_int * h_int, axis=-1)
    match law:
        case "langevin":
            alpha = jnp.asarray(3.0, dtype=dtype) * chi0 / m_sat
            x_sq = (alpha * alpha) * h_sq
            secant = (m_sat * alpha) * _langevin_over_x_from_sq(x_sq)
            m_vec = secant * h_int
            psi = (m_sat / alpha) * _langevin_potential_from_sq(x_sq)
            return m_vec, psi
        case "frohlich-kennelly":
            beta = chi0 / m_sat
            h_norm = safe_norm(h_int, axis=-1)
            u = beta * h_norm
            secant = chi0 / (one + u)
            m_vec = secant * h_int
            psi = (m_sat / beta) * _fk_potential(u)
            return m_vec, psi
        case "linear-saturated":
            h_norm = safe_norm(h_int, axis=-1)
            h_sat = m_sat / chi0
            in_lin = h_norm <= h_sat
            safe_h = jnp.where(in_lin, one, h_norm)
            secant = jnp.where(in_lin, chi0, m_sat / safe_h)
            m_vec = secant * h_int
            half = jnp.asarray(0.5, dtype=dtype)
            psi_lin = half * chi0 * h_sq
            psi_sat = m_sat * h_norm - half * m_sat * h_sat
            psi = jnp.where(in_lin, psi_lin, psi_sat)
            return m_vec, psi
        case _:
            assert_never(law)


def _resolve_initial_susceptibility(
    law_: MagnetizationLaw,
    vol: Array,
    m_sat: Array,
    demag: Array,
    mu0: float,
    reference_field_t: ConvertibleToArray | None,
    initial_susceptibility: ConvertibleToArray | None,
    /,
) -> tuple[Array, Array, Array, Array, jnp.dtype]:
    if reference_field_t is not None:
        b_ref = _normalize_scalar(reference_field_t, "reference_field_t")
        dtype = jnp.result_type(vol.dtype, m_sat.dtype, demag.dtype, b_ref.dtype)
        vol, m_sat, demag, b_ref = (
            vol.astype(dtype),
            m_sat.astype(dtype),
            demag.astype(dtype),
            b_ref.astype(dtype),
        )
        mu0_arr = jnp.asarray(mu0, dtype=dtype)
        match law_:
            case "langevin":
                chi0 = (mu0_arr * m_sat) / (jnp.asarray(3.0, dtype=dtype) * b_ref)
            case "frohlich-kennelly" | "linear-saturated":
                chi0 = (mu0_arr * m_sat) / b_ref
            case _:
                assert_never(law_)
        return vol, m_sat, demag, chi0, dtype
    if initial_susceptibility is not None:
        chi_in = _normalize_scalar(initial_susceptibility, "initial_susceptibility")
        dtype = jnp.result_type(vol.dtype, m_sat.dtype, demag.dtype, chi_in.dtype)
        return (
            vol.astype(dtype),
            m_sat.astype(dtype),
            demag.astype(dtype),
            chi_in.astype(dtype),
            dtype,
        )
    raise ValueError(
        "Specify exactly one of reference_field_t or initial_susceptibility."
    )


def _validate_superparamagnetic_host_params(
    vol: Array,
    m_sat: Array,
    chi0: Array,
    demag: Array,
    dtype: jnp.dtype,
    /,
) -> tuple[bool, object]:
    if any(isinstance(v, jax_core.Tracer) for v in (vol, m_sat, chi0, demag)):
        return False, {"traced": True, "dtype": str(dtype)}
    vol_f = float(np.asarray(vol, dtype=np.float64))
    ms_f = float(np.asarray(m_sat, dtype=np.float64))
    chi_f = float(np.asarray(chi0, dtype=np.float64))
    demag_np = np.asarray(demag, dtype=np.float64)
    if not (math.isfinite(vol_f) and vol_f > 0.0):
        raise ValueError("volume_m3 must be finite and strictly positive.")
    if not (math.isfinite(ms_f) and ms_f > 0.0):
        raise ValueError(
            "saturation_magnetization_a_per_m must be finite and strictly positive."
        )
    if not (math.isfinite(chi_f) and chi_f > 0.0):
        raise ValueError(
            "initial_susceptibility / reference_field_t must be finite and positive."
        )
    if not bool(np.all(np.isfinite(demag_np))) or bool(np.any(demag_np < 0.0)):
        raise ValueError("demagnetization_factors must be finite and nonnegative.")
    if abs(float(np.sum(demag_np)) - 1.0) > 1.0e-6:
        raise ValueError(
            f"demagnetization_factors must sum to 1; got sum={float(np.sum(demag_np))}."
        )
    isotropic = bool(np.all(np.abs(demag_np - (1.0 / 3.0)) <= 1.0e-12))
    data_fp: object = {
        "volume_m3": vol_f,
        "m_sat": ms_f,
        "chi0": chi_f,
        "demag": array_tree_fingerprint(demag_np),
    }
    return isotropic, data_fp


@final
class SuperparamagneticResponsePlan(StrictModule, NonTrainableState):
    """Differentiable superparamagnetic/soft-magnetic body wrench response.

    Supports isotropic spheres (exact zero torque, fast path) and general
    triaxial ellipsoids with diagonal body-frame demagnetization tensor
    ``N = diag(N_x, N_y, N_z)`` across ``"langevin"``, ``"frohlich-kennelly"``,
    and ``"linear-saturated"`` constitutive laws.

    Force is always the exact thermodynamic gradient ``F = (grad B)^T m_world``
    with coenergy ``U* = mu_0 V [psi(||H_int||) + (1/2) M^T N M]`` satisfying
    ``nabla_x U* = F`` across linear, nonlinear, and saturated regimes.
    """

    __strict_contract__ = True

    volume_m3: Float[Scalar]
    law: MagnetizationLaw = eqx.field(static=True)
    saturation_magnetization_a_per_m: Float[Scalar]
    initial_susceptibility: Float[Scalar]
    demagnetization_factors: Float[Literal[3]]
    is_isotropic_sphere: bool = eqx.field(static=True)
    vacuum_permeability: float = eqx.field(static=True)
    root_maximum_steps: int = eqx.field(static=True)
    root_tolerance: float = eqx.field(static=True)
    scalar_root_plan: LocalRootPlan
    vector_root_plan: VectorLocalRootPlan
    plan_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        volume_m3: ConvertibleToArray,
        law: MagnetizationLaw,
        *,
        saturation_magnetization_a_per_m: ConvertibleToArray,
        reference_field_t: ConvertibleToArray | None = None,
        initial_susceptibility: ConvertibleToArray | None = None,
        demagnetization_factors: ConvertibleToArray = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        vacuum_permeability: float = VACUUM_PERMEABILITY_SI,
        root_maximum_steps: int = 30,
        root_tolerance: float = 1.0e-11,
    ) -> None:
        law_ = parse(law, MagnetizationLaw, "law")
        if (reference_field_t is None) == (initial_susceptibility is None):
            raise ValueError(
                "Specify exactly one of reference_field_t or initial_susceptibility."
            )
        vol = _normalize_scalar(volume_m3, "volume_m3")
        m_sat = _normalize_scalar(
            saturation_magnetization_a_per_m, "saturation_magnetization_a_per_m"
        )
        demag = _normalize_vec3(demagnetization_factors, "demagnetization_factors")
        mu0 = positive_finite_float(vacuum_permeability, "vacuum_permeability")
        max_steps = positive_integer(root_maximum_steps, "root_maximum_steps")
        tol = positive_finite_float(root_tolerance, "root_tolerance")
        vol, m_sat, demag, chi0, dtype = _resolve_initial_susceptibility(
            law_, vol, m_sat, demag, mu0, reference_field_t, initial_susceptibility
        )
        isotropic, data_fp = _validate_superparamagnetic_host_params(
            vol, m_sat, chi0, demag, dtype
        )
        plan_id = canonical_fingerprint(
            {
                "kind": "superparamagnetic-response-plan",
                "law": law_,
                "isotropic_sphere": isotropic,
                "vacuum_permeability": mu0,
                "root_maximum_steps": max_steps,
                "root_tolerance": tol,
                "data": data_fp,
            }
        )
        self.volume_m3 = vol
        self.law = law_
        self.saturation_magnetization_a_per_m = m_sat
        self.initial_susceptibility = chi0
        self.demagnetization_factors = demag
        self.is_isotropic_sphere = isotropic
        self.vacuum_permeability = mu0
        self.root_maximum_steps = max_steps
        self.root_tolerance = tol
        self.scalar_root_plan = LocalRootPlan(
            maximum_steps=max_steps,
            tolerance=tol,
            plan_id=f"{plan_id}:iso",
        )
        self.vector_root_plan = VectorLocalRootPlan(
            3,
            maximum_steps=max_steps,
            tolerance=tol,
            plan_id=f"{plan_id}:aniso",
        )
        self.plan_id = plan_id

    def _solve_isotropic_sphere_one(
        self,
        h_ext: Array,
        m_sat: Array,
        chi0: Array,
        /,
    ) -> tuple[Array, Array, Array, Array]:
        """Solve isotropic sphere ``N = (1/3, 1/3, 1/3)`` with exact ``M || H`` and ``C^inf`` AD at 0."""
        dtype = h_ext.dtype
        one = jnp.asarray(1.0, dtype=dtype)
        third = jnp.asarray(1.0 / 3.0, dtype=dtype)
        h_sq = jnp.sum(h_ext * h_ext, axis=-1)
        h_norm = safe_norm(h_ext, axis=-1)
        n_chi = third * chi0

        match self.law:
            case "linear-saturated":
                chi_eff = chi0 / (one + n_chi)
                h_sat_ext = m_sat / chi_eff
                in_lin = h_norm <= h_sat_ext
                safe_h = jnp.where(in_lin, one, h_norm)
                chi_sec = jnp.where(in_lin, chi_eff, m_sat / safe_h)
                m_vec = chi_sec * h_ext
                h_int = h_ext - third * m_vec
                _, psi = _material_psi_and_law(self.law, h_int, m_sat, chi0)
                demag_term = (
                    jnp.asarray(0.5, dtype=dtype)
                    * third
                    * jnp.sum(m_vec * m_vec, axis=-1)
                )
                return (
                    m_vec,
                    psi + demag_term,
                    jnp.asarray(True, dtype=jnp.bool_),
                    jnp.asarray(0.0, dtype=dtype),
                )
            case "frohlich-kennelly":
                # Exact quadratic solution: gamma m^2 - (1 + gamma + u) m + u = 0.
                beta = chi0 / m_sat
                u = beta * h_norm
                gamma = n_chi
                s_term = one + gamma + u
                disc = (one + gamma - u) ** 2 + jnp.asarray(4.0, dtype=dtype) * u
                chi_sec = jnp.asarray(2.0, dtype=dtype) * chi0 / (s_term + jnp.sqrt(disc))
                m_vec = chi_sec * h_ext
                h_int = h_ext - third * m_vec
                _, psi = _material_psi_and_law(self.law, h_int, m_sat, chi0)
                demag_term = (
                    jnp.asarray(0.5, dtype=dtype)
                    * third
                    * jnp.sum(m_vec * m_vec, axis=-1)
                )
                return (
                    m_vec,
                    psi + demag_term,
                    jnp.asarray(True, dtype=jnp.bool_),
                    jnp.asarray(0.0, dtype=dtype),
                )
            case "langevin":
                # Solve t * (1 + chi0 * L(u t)/(u t)) - 1 = 0 where u = alpha ||H_ext||.
                # Strictly smooth in u^2 = alpha^2 ||H_ext||^2 at H_ext = 0!
                alpha = jnp.asarray(3.0, dtype=dtype) * chi0 / m_sat
                u_sq = (alpha * alpha) * h_sq
                gamma = chi0  # 3 * (1/3) * chi0
                three = jnp.asarray(3.0, dtype=dtype)
                t0 = one / (one + gamma / (three + alpha * h_norm))

                def residual(t: Array) -> Array:
                    return (
                        t * (one + gamma * _langevin_over_x_from_sq(u_sq * t * t)) - one
                    )

                t_sol, diag = self.scalar_root_plan.solve_with_diagnostics(residual, t0)
                chi_sec = (
                    (m_sat * alpha)
                    * t_sol
                    * _langevin_over_x_from_sq(u_sq * t_sol * t_sol)
                )
                m_vec = chi_sec * h_ext
                h_int = h_ext - third * m_vec
                _, psi = _material_psi_and_law(self.law, h_int, m_sat, chi0)
                demag_term = (
                    jnp.asarray(0.5, dtype=dtype)
                    * third
                    * jnp.sum(m_vec * m_vec, axis=-1)
                )
                return m_vec, psi + demag_term, diag.converged, jnp.abs(diag.residual)
            case _:
                assert_never(self.law)

    def _solve_anisotropic_one(
        self,
        h_body: Array,
        m_sat: Array,
        chi0: Array,
        demag: Array,
        /,
    ) -> tuple[Array, Array, Array, Array]:
        """Solve anisotropic body-frame equilibrium ``M - M_law(H_body - N M) = 0``."""
        dtype = h_body.dtype
        one = jnp.asarray(1.0, dtype=dtype)
        half = jnp.asarray(0.5, dtype=dtype)

        # Solve linear demagnetization system (I + chi0 * diag(N)) M_lin = chi0 * H_body via DenseLU.
        # Algorithmic differentiation preserves scale-invariant reverse-mode gradients for microscale volumes.
        lin_mat = jnp.eye(3, dtype=dtype) + chi0 * jnp.diag(demag)
        lin_policy = LinearSolvePolicy(
            DenseLU(),
            differentiation=DifferentiationPolicy("algorithmic"),
            failure=FailurePolicy("status"),
        )
        lin_res = solve(
            LinearSystem(DenseLinearOperator(lin_mat, operator_id=self.plan_id)),
            chi0 * h_body,
            policy=lin_policy,
        )
        m_lin = lin_res.value
        m_lin_norm = safe_norm(m_lin, axis=-1)

        match self.law:
            case "linear-saturated":
                in_lin = m_lin_norm <= m_sat
                # Safe nonzero field for saturated root branch when in_lin is True.
                fallback_h = jnp.asarray((2.0, 0.0, 0.0), dtype=dtype) * (m_sat / chi0)
                h_sat_arg = jnp.where(in_lin, fallback_h, h_body)
                safe_lin_norm = jnp.where(
                    m_lin_norm > jnp.asarray(0.0, dtype=dtype), m_lin_norm, one
                )
                m0_sat = jnp.where(
                    in_lin,
                    jnp.asarray((1.0, 0.0, 0.0), dtype=dtype),
                    m_lin / safe_lin_norm,
                )

                def sat_residual(m_unit: Array) -> Array:
                    h_int_trial = h_sat_arg - m_sat * demag * m_unit
                    h_int_norm = safe_norm(h_int_trial, axis=-1)
                    safe_hn = jnp.where(
                        h_int_norm > jnp.asarray(0.0, dtype=dtype), h_int_norm, one
                    )
                    return m_unit - h_int_trial / safe_hn

                m_unit_sol, diag = self.vector_root_plan.solve_with_diagnostics(
                    sat_residual, m0_sat
                )
                m_sat_vec = m_sat * m_unit_sol
                m_body = jnp.where(in_lin, m_lin, m_sat_vec)
                h_int = h_body - demag * m_body
                _, psi = _material_psi_and_law(self.law, h_int, m_sat, chi0)
                demag_term = half * jnp.sum(demag * m_body * m_body, axis=-1)
                converged = jnp.where(in_lin, lin_res.successful, diag.converged)
                residual_norm = jnp.where(
                    in_lin, jnp.asarray(0.0, dtype=dtype), diag.residual_norm
                )
                return m_body, psi + demag_term, converged, residual_norm
            case "langevin" | "frohlich-kennelly":
                # Dimensionless unknown m_norm = M_body / M_s keeps residual O(1).
                m0_norm = m_lin / (m_sat + m_lin_norm)

                def nl_residual(m_norm: Array) -> Array:
                    h_int_trial = h_body - m_sat * demag * m_norm
                    m_law, _ = _material_psi_and_law(self.law, h_int_trial, m_sat, chi0)
                    return m_norm - m_law / m_sat

                m_norm_sol, diag = self.vector_root_plan.solve_with_diagnostics(
                    nl_residual, m0_norm
                )
                m_body = m_sat * m_norm_sol
                h_int = h_body - demag * m_body
                _, psi = _material_psi_and_law(self.law, h_int, m_sat, chi0)
                demag_term = half * jnp.sum(demag * m_body * m_body, axis=-1)
                return m_body, psi + demag_term, diag.converged, diag.residual_norm
            case _:
                assert_never(self.law)

    @checked
    def evaluate(
        self,
        orientation_quat: ConvertibleToArray,
        field_sample: MagneticFieldSample,
        /,
        *,
        body_position_m: ConvertibleToArray | None = None,
        source_position_m: ConvertibleToArray | None = None,
    ) -> MagneticWrenchEvaluation:
        """Compute induced moment, exact force ``(grad B)^T m``, shape torque, and energy."""
        b_field = field_sample.field_t
        grad_b = field_sample.gradient_t_per_m
        body_count = b_field.shape[0]
        raw_q = _as_real_float_array(orientation_quat, "orientation_quat")
        dtype = jnp.result_type(
            b_field.dtype,
            raw_q.dtype,
            self.volume_m3.dtype,
            self.saturation_magnetization_a_per_m.dtype,
            self.initial_susceptibility.dtype,
            self.demagnetization_factors.dtype,
        )
        b_field = b_field.astype(dtype)
        grad_b = grad_b.astype(dtype)
        quats = _normalize_batched_quaternions(raw_q, body_count, dtype)
        vol = self.volume_m3.astype(dtype)
        m_sat = self.saturation_magnetization_a_per_m.astype(dtype)
        chi0 = self.initial_susceptibility.astype(dtype)
        demag = self.demagnetization_factors.astype(dtype)
        mu0 = jnp.asarray(self.vacuum_permeability, dtype=dtype)
        h_ext_world = b_field / mu0

        if self.is_isotropic_sphere:
            m_world_density, coenergy_density, converged, res_norm = jax.vmap(
                lambda h_vec: self._solve_isotropic_sphere_one(h_vec, m_sat, chi0)
            )(h_ext_world)
            m_world = vol * m_world_density
            torque_nm = jnp.zeros((body_count, 3), dtype=dtype)
        else:
            rots = _quaternion_to_rotation_matrix(quats)
            h_body = jnp.matmul(
                jnp.swapaxes(rots, -1, -2),
                h_ext_world[:, :, None],
                precision=_PRECISION,
            )[:, :, 0]
            m_body_density, coenergy_density, converged, res_norm = jax.vmap(
                lambda hb: self._solve_anisotropic_one(hb, m_sat, chi0, demag)
            )(h_body)
            m_world_density = jnp.matmul(
                rots, m_body_density[:, :, None], precision=_PRECISION
            )[:, :, 0]
            m_world = vol * m_world_density
            torque_nm = jnp.cross(m_world, b_field)

        # Exact induced force: F = (grad B)^T m_world (NO spurious 1/2 factor!).
        force_n = jnp.matmul(
            jnp.swapaxes(grad_b, -1, -2),
            m_world[:, :, None],
            precision=_PRECISION,
        )[:, :, 0]
        reaction_force, reaction_torque = _compute_reciprocal_reaction(
            force_n, torque_nm, body_position_m, source_position_m
        )
        coenergy_j = mu0 * vol * coenergy_density
        zeeman_energy_j = -coenergy_j

        q_valid = jnp.all(jnp.isfinite(quats), axis=-1) & (
            safe_norm(quats, axis=-1) > jnp.asarray(0.0, dtype=dtype)
        )
        finite_out = (
            q_valid
            & jnp.all(jnp.isfinite(m_world), axis=-1)
            & jnp.all(jnp.isfinite(force_n), axis=-1)
            & jnp.all(jnp.isfinite(torque_nm), axis=-1)
            & jnp.isfinite(coenergy_j)
            & jnp.isfinite(res_norm)
        )
        zero_u32 = jnp.asarray(0, dtype=jnp.uint32)
        reasons = jnp.where(
            finite_out,
            zero_u32,
            jnp.asarray(int(AdmissibilityReason.NONFINITE), dtype=jnp.uint32),
        )
        reasons = reasons | jnp.where(
            converged,
            zero_u32,
            jnp.asarray(
                int(AdmissibilityReason.UNCERTAINTY_UNRESOLVED), dtype=jnp.uint32
            ),
        )
        margin = jnp.where(
            finite_out & converged,
            jnp.asarray(self.root_tolerance, dtype=dtype) - res_norm,
            jnp.asarray(-1.0, dtype=dtype),
        )
        # Keep positive margin when exact closed-form residual is 0.
        margin = jnp.where(
            finite_out & converged & (res_norm == jnp.asarray(0.0, dtype=dtype)),
            jnp.ones((body_count,), dtype=dtype),
            margin,
        )
        evidence_id = canonical_fingerprint(
            {"kind": "superparamagnetic-wrench-eval", "plan_id": self.plan_id}
        )
        local_adm = AdmissibilityHeader(margin, reasons, self.plan_id, evidence_id)
        admissibility = combine_admissibility(
            (field_sample.admissibility, local_adm), self.plan_id
        )
        return MagneticWrenchEvaluation(
            moment_world_a_m2=m_world,
            force_n=force_n,
            torque_nm=torque_nm,
            reaction_force_n=reaction_force,
            reaction_torque_about_source_nm=reaction_torque,
            zeeman_energy_j=zeeman_energy_j,
            coenergy_j=coenergy_j,
            converged=converged,
            residual_norm=res_norm,
            admissibility=admissibility,
        )


# ---------------------------------------------------------------------------
# 5. Pairwise dipole-dipole swarm interaction plan
# ---------------------------------------------------------------------------


@final
class DipoleDipoleEvaluation(StrictModule):
    """Exact pairwise magnetic dipole-dipole interaction energy, forces, and torques."""

    __strict_contract__ = True

    energy_j: Float[Scalar]
    forces_n: Float[MagneticBodyDim, Literal[3]]
    torques_nm: Float[MagneticBodyDim, Literal[3]]
    local_field_t: Float[MagneticBodyDim, Literal[3]]
    minimum_observed_separation_m: Float[Scalar]
    status_bits: UInt32[MagneticBodyDim]
    admissibility: AdmissibilityHeader


def _dipole_pair_interaction(
    pos_i: Array,
    pos_j: Array,
    m_i: Array,
    m_j: Array,
    min_sep: Array,
    prefactor: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    """Exact mutual interaction between dipole ``i`` and dipole ``j``.

    Returns ``(energy_ij, force_on_i, torque_on_i, torque_on_j, b_j_at_i, b_i_at_j, dist, singular)``.
    """
    dtype = pos_i.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    three = jnp.asarray(3.0, dtype=dtype)
    five = jnp.asarray(5.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    zero3 = jnp.zeros((3,), dtype=dtype)

    disp = pos_i - pos_j  # vector from j to i
    dist = safe_norm(disp, axis=-1)
    singular = dist < min_sep
    safe_dist = jnp.where(singular, min_sep, dist)
    fallback_rhat = jnp.asarray((1.0, 0.0, 0.0), dtype=dtype)
    r_hat = jnp.where(singular, fallback_rhat, disp / safe_dist)
    inv_r = one / safe_dist
    inv_r3 = inv_r * inv_r * inv_r
    inv_r4 = inv_r3 * inv_r

    mi_dot_r = jnp.sum(m_i * r_hat, axis=-1)
    mj_dot_r = jnp.sum(m_j * r_hat, axis=-1)
    mi_dot_mj = jnp.sum(m_i * m_j, axis=-1)

    b_j_at_i = prefactor * inv_r3 * (three * mj_dot_r * r_hat - m_j)
    b_i_at_j = prefactor * inv_r3 * (three * mi_dot_r * r_hat - m_i)
    energy_ij = prefactor * inv_r3 * (mi_dot_mj - three * mi_dot_r * mj_dot_r)
    force_i = (
        three
        * prefactor
        * inv_r4
        * (
            mi_dot_r * m_j
            + mj_dot_r * m_i
            + (mi_dot_mj - five * mi_dot_r * mj_dot_r) * r_hat
        )
    )
    torque_i = jnp.cross(m_i, b_j_at_i)
    torque_j = jnp.cross(m_j, b_i_at_j)

    ok = ~singular
    return (
        jnp.where(ok, energy_ij, zero),
        jnp.where(ok, force_i, zero3),
        jnp.where(ok, torque_i, zero3),
        jnp.where(ok, torque_j, zero3),
        jnp.where(ok, b_j_at_i, zero3),
        jnp.where(ok, b_i_at_j, zero3),
        dist,
        singular,
    )


def _normalize_pair_indices(
    pair_indices: ConvertibleToArray | None,
    body_count: int,
    max_dense_bodies: int,
    /,
) -> tuple[Array, Array]:
    if pair_indices is None:
        if body_count > max_dense_bodies:
            raise ValueError(
                f"Dense dipole-dipole evaluation supports at most {max_dense_bodies} bodies; "
                f"got {body_count}. Supply explicit pair_indices or raise max_dense_bodies."
            )
        idx_i_np, idx_j_np = np.triu_indices(body_count, k=1)
        return jnp.asarray(idx_i_np, dtype=jnp.int32), jnp.asarray(
            idx_j_np, dtype=jnp.int32
        )
    pairs = jnp.asarray(pair_indices)
    if pairs.dtype == jnp.bool_ or not jnp.issubdtype(pairs.dtype, jnp.integer):
        raise TypeError("pair_indices must be an integer array of shape (P, 2).")
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError(f"pair_indices must have shape (P, 2); got {pairs.shape}.")
    pairs_i32 = pairs.astype(jnp.int32)
    if not isinstance(pairs_i32, jax_core.Tracer):
        pairs_np = np.asarray(pairs_i32, dtype=np.int32)
        if pairs_np.shape[0] > 0:
            if bool(np.any(pairs_np < 0)) or bool(np.any(pairs_np >= body_count)):
                raise ValueError(f"pair_indices must lie in [0, {body_count - 1}].")
            if bool(np.any(pairs_np[:, 0] == pairs_np[:, 1])):
                raise ValueError("pair_indices must not include self-pairs (i == j).")
    return pairs_i32[:, 0], pairs_i32[:, 1]


def _evaluate_dipole_pairs(
    pos: Array,
    mom: Array,
    idx_i: Array,
    idx_j: Array,
    min_sep: Array,
    prefactor: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    dtype = pos.dtype
    body_count = pos.shape[0]
    forces = jnp.zeros((body_count, 3), dtype=dtype)
    torques = jnp.zeros((body_count, 3), dtype=dtype)
    local_field = jnp.zeros((body_count, 3), dtype=dtype)
    body_singular = jnp.zeros((body_count,), dtype=jnp.bool_)
    body_min_sep = jnp.full((body_count,), jnp.inf, dtype=dtype)
    if idx_i.shape[0] == 0:
        return (
            jnp.asarray(0.0, dtype=dtype),
            forces,
            torques,
            local_field,
            body_singular,
            body_min_sep,
            jnp.asarray(jnp.inf, dtype=dtype),
        )
    (
        pair_energy,
        pair_f_i,
        pair_tau_i,
        pair_tau_j,
        pair_b_at_i,
        pair_b_at_j,
        pair_dist,
        pair_sing,
    ) = jax.vmap(
        lambda pi, pj, mi, mj: _dipole_pair_interaction(
            pi, pj, mi, mj, min_sep, prefactor
        )
    )(pos[idx_i], pos[idx_j], mom[idx_i], mom[idx_j])
    energy = jnp.sum(pair_energy)
    forces = forces.at[idx_i].add(pair_f_i).at[idx_j].add(-pair_f_i)
    torques = torques.at[idx_i].add(pair_tau_i).at[idx_j].add(pair_tau_j)
    local_field = local_field.at[idx_i].add(pair_b_at_i).at[idx_j].add(pair_b_at_j)
    pair_sing_i32 = pair_sing.astype(jnp.int32)
    sing_counts = (
        jnp.zeros((body_count,), dtype=jnp.int32)
        .at[idx_i]
        .add(pair_sing_i32)
        .at[idx_j]
        .add(pair_sing_i32)
    )
    body_singular = sing_counts > jnp.asarray(0, dtype=jnp.int32)
    body_min_sep = body_min_sep.at[idx_i].min(pair_dist).at[idx_j].min(pair_dist)
    return (
        energy,
        forces,
        torques,
        local_field,
        body_singular,
        body_min_sep,
        jnp.min(pair_dist),
    )


def _guard_dipole_outputs(
    energy: Array,
    forces: Array,
    torques: Array,
    local_field: Array,
    body_singular: Array,
    pos: Array,
    mom: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    any_singular = jnp.any(body_singular)
    energy = guard_derivative_validity(
        energy,
        ~any_singular,
        dependencies=(pos, mom),
        failure="status",
        message="DipoleDipoleInteractionPlan energy derivative is undefined below minimum_separation_m.",
    )

    def guard_body(val: Array, is_sing: Array, pos_i: Array, mom_i: Array) -> Array:
        guarded: Array = guard_derivative_validity(
            val,
            ~is_sing,
            dependencies=(pos_i, mom_i),
            failure="status",
            message="DipoleDipoleInteractionPlan body derivative is undefined below minimum_separation_m.",
        )
        return guarded

    forces = jax.vmap(guard_body)(forces, body_singular, pos, mom)
    torques = jax.vmap(guard_body)(torques, body_singular, pos, mom)
    local_field = jax.vmap(guard_body)(local_field, body_singular, pos, mom)
    return energy, forces, torques, local_field


def _build_dipole_evaluation(
    plan_id: str,
    pos: Array,
    mom: Array,
    energy: Array,
    forces: Array,
    torques: Array,
    local_field: Array,
    body_singular: Array,
    body_min_sep: Array,
    min_obs_sep: Array,
    min_sep: Array,
    pair_count: int,
    /,
) -> DipoleDipoleEvaluation:
    dtype = pos.dtype
    body_count = pos.shape[0]
    finite_body = (
        jnp.all(jnp.isfinite(pos), axis=-1)
        & jnp.all(jnp.isfinite(mom), axis=-1)
        & jnp.all(jnp.isfinite(forces), axis=-1)
        & jnp.all(jnp.isfinite(torques), axis=-1)
        & jnp.all(jnp.isfinite(local_field), axis=-1)
        & jnp.isfinite(energy)
    )
    status = _status_bit_mask(
        body_singular, MagnetostaticStatus.SINGULAR_NEAR_FIELD
    ) | _status_bit_mask(~finite_body, MagnetostaticStatus.NONFINITE)
    reasons = _admissibility_reasons_from_status(status)
    margin = jnp.where(
        jnp.isfinite(body_min_sep),
        body_min_sep - min_sep,
        jnp.ones((body_count,), dtype=dtype),
    )
    margin = jnp.where(finite_body, margin, jnp.asarray(-jnp.inf, dtype=dtype))
    evidence_id = canonical_fingerprint(
        {
            "kind": "dipole-dipole-evaluation",
            "plan_id": plan_id,
            "body_count": body_count,
            "pair_count": pair_count,
        }
    )
    admissibility = AdmissibilityHeader(margin, reasons, plan_id, evidence_id)
    return DipoleDipoleEvaluation(
        energy_j=energy,
        forces_n=forces,
        torques_nm=torques,
        local_field_t=local_field,
        minimum_observed_separation_m=min_obs_sep,
        status_bits=status,
        admissibility=admissibility,
    )


@final
class DipoleDipoleInteractionPlan(StrictModule, NonTrainableState):
    """Exact pairwise magnetic dipole-dipole interaction plan for microrobot swarms."""

    __strict_contract__ = True

    minimum_separation_m: float = eqx.field(static=True)
    max_dense_bodies: int = eqx.field(static=True)
    vacuum_permeability: float = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        minimum_separation_m: float,
        max_dense_bodies: int = 64,
        *,
        vacuum_permeability: float = VACUUM_PERMEABILITY_SI,
    ) -> None:
        min_sep = positive_finite_float(minimum_separation_m, "minimum_separation_m")
        max_dense = positive_integer(max_dense_bodies, "max_dense_bodies")
        mu0 = positive_finite_float(vacuum_permeability, "vacuum_permeability")
        self.minimum_separation_m = min_sep
        self.max_dense_bodies = max_dense
        self.vacuum_permeability = mu0
        self.plan_id = canonical_fingerprint(
            {
                "kind": "dipole-dipole-interaction-plan",
                "minimum_separation_m": min_sep,
                "max_dense_bodies": max_dense,
                "vacuum_permeability": mu0,
            }
        )

    def evaluate(
        self,
        positions_m: ConvertibleToArray,
        moments_world_a_m2: ConvertibleToArray,
        /,
        *,
        pair_indices: ConvertibleToArray | None = None,
    ) -> DipoleDipoleEvaluation:
        """Compute exact pairwise energy, forces, torques, and local fields."""
        pos = _as_real_float_array(positions_m, "positions_m")
        mom = _as_real_float_array(moments_world_a_m2, "moments_world_a_m2")
        if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] < 1:
            raise ValueError(
                f"positions_m must have shape (M, 3) with M >= 1; got {pos.shape}."
            )
        if mom.shape != pos.shape:
            raise ValueError(
                f"moments_world_a_m2 must match positions_m shape {pos.shape}; got {mom.shape}."
            )
        dtype = jnp.result_type(pos.dtype, mom.dtype)
        pos = pos.astype(dtype)
        mom = mom.astype(dtype)
        idx_i, idx_j = _normalize_pair_indices(
            pair_indices, pos.shape[0], self.max_dense_bodies
        )
        min_sep = jnp.asarray(self.minimum_separation_m, dtype=dtype)
        prefactor = jnp.asarray(self.vacuum_permeability / (4.0 * math.pi), dtype=dtype)
        (
            energy,
            forces,
            torques,
            local_field,
            body_singular,
            body_min_sep,
            min_obs_sep,
        ) = _evaluate_dipole_pairs(pos, mom, idx_i, idx_j, min_sep, prefactor)
        energy, forces, torques, local_field = _guard_dipole_outputs(
            energy, forces, torques, local_field, body_singular, pos, mom
        )
        return _build_dipole_evaluation(
            self.plan_id,
            pos,
            mom,
            energy,
            forces,
            torques,
            local_field,
            body_singular,
            body_min_sep,
            min_obs_sep,
            min_sep,
            idx_i.shape[0],
        )


__all__ = [
    "DipoleDipoleEvaluation",
    "DipoleDipoleInteractionPlan",
    "MagneticWrenchEvaluation",
    "MagnetizationLaw",
    "PermanentMagnetResponsePlan",
    "SuperparamagneticResponsePlan",
    "ellipsoid_demagnetization_factors",
]
