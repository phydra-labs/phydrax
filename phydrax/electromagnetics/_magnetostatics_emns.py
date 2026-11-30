#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Calibrated electromagnetic navigation systems (eMNS), allocation, and RL circuits."""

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
    safe_norm,
)
from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import (
    canonical_identifier,
    nonnegative_integer,
    positive_finite_float,
    positive_integer,
)
from ..circuit._coupled_inductance import (
    CoupledInductanceStepResult,
    PreparedCoupledInductance,
)
from ..linalg import (
    DenseCholesky,
    DenseLinearOperator,
    DenseSVD,
    DifferentiationPolicy,
    FailurePolicy,
    LeastSquaresProblem,
    LinearSolvePolicy,
    LinearSystem,
    OperatorProperties,
    solve,
    svd as linalg_svd,
)
from ..special import RealCartesianHarmonics
from ..typing import (
    AnyDim,
    Bool,
    checked,
    ConvertibleToArray,
    Float,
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
    _guard_singular_field_outputs,
    _normalize_bounds3,
    _normalize_observer_positions,
    _normalize_scalar,
    _normalize_vec3,
    _PRECISION,
    _status_bit_mask,
    AbstractMagneticFieldProvider,
    compute_field_and_derivatives,
    MagneticActuationState,
    MagneticChannelDim,
    MagneticFieldSample,
    MagneticSourceDim,
    MagnetostaticStatus,
    pack_symmetric_traceless_gradient,
)
from ._magnetostatics_providers import (
    AffineCoilFieldProvider,
    BiotSavartCoilFieldProvider,
)


type EMNSBasisKind = Literal["mpem-multipole", "regular-solid-harmonic"]
type EMNSAllocationMethod = Literal["dense-svd", "dense-cholesky"]


# ---------------------------------------------------------------------------
# 1. Calibrated eMNS field provider (MPEM multipole & regular solid harmonics)
# ---------------------------------------------------------------------------


def _mpem_source_field(
    point: Array,
    source_pos: Array,
    source_dir: Array,
    coeffs: Array,
    active: Array,
    min_dist: Array,
    /,
) -> tuple[Array, Array]:
    """Evaluate one axisymmetric exterior multipole source ``sum_{l>=1} b_l grad(P_l(u)/r^{l+1})``.

    Uses the exact Legendre identity ``u P_l'(u) + (l + 1) P_l(u) = P_{l+1}'(u)``
    so ``grad_x (P_l(u) / r^{l+1}) = (P_l'(u) d_hat - P_{l+1}'(u) r_hat) / r^{l+2}``,
    which is free of polar coordinate singularities at ``u = +-1`` and satisfies
    ``div B = 0`` and ``curl B = 0`` identically for every multipole degree ``l >= 1``.
    """
    dtype = point.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    disp = point - source_pos
    dist = safe_norm(disp, axis=-1)
    outside = dist >= min_dist
    valid = active & outside
    safe_dist = jnp.where(valid, dist, one)
    fallback_dir = jnp.asarray((1.0, 0.0, 0.0), dtype=dtype)
    r_hat = jnp.where(valid, disp / safe_dist, fallback_dir)
    u = jnp.sum(r_hat * source_dir, axis=-1)
    inv_r = one / safe_dist

    max_order = coeffs.shape[0]
    p_prev = one  # P_0(u)
    p_curr = u  # P_1(u)
    dp_prev = zero  # P_0'(u)
    dp_curr = one  # P_1'(u)
    inv_r_pow = inv_r * inv_r * inv_r  # r^{-3} for l = 1
    total = jnp.zeros((3,), dtype=dtype)

    for order in range(1, max_order + 1):
        two_n_plus_1 = jnp.asarray(float(2 * order + 1), dtype=dtype)
        n_float = jnp.asarray(float(order), dtype=dtype)
        n_plus_1 = jnp.asarray(float(order + 1), dtype=dtype)
        p_next = (two_n_plus_1 * u * p_curr - n_float * p_prev) / n_plus_1
        dp_next = two_n_plus_1 * p_curr + dp_prev
        grad_phi = inv_r_pow * (dp_curr * source_dir - dp_next * r_hat)
        total = total + coeffs[order - 1] * grad_phi
        p_prev, p_curr = p_curr, p_next
        dp_prev, dp_curr = dp_curr, dp_next
        inv_r_pow = inv_r_pow * inv_r

    b_out = jnp.where(valid, total, jnp.zeros((3,), dtype=dtype))
    eff_dist = jnp.where(active, dist, jnp.asarray(jnp.inf, dtype=dtype))
    return b_out, eff_dist


def _real_regular_solid_harmonics(dx_scaled: Array, max_degree: int, /) -> Array:
    """Evaluate real regular solid harmonics ``R_l^m`` for ``l = 1..max_degree``.

    Uses ``phydrax.special.RealCartesianHarmonics(..., argument="regular_solid")``
    which evaluates the exact real orthonormal regular solid-harmonic polynomials
    entirely in real arithmetic without mixed float/complex promotion.
    """
    basis = RealCartesianHarmonics(
        max_degree,
        normalization="orthonormal",
        argument="regular_solid",
    )
    # Drop degree l = 0 (constant potential whose gradient is identically zero).
    return basis(dx_scaled)[..., 1:]


def _prepare_mpem_arrays(
    source_positions_m: ConvertibleToArray,
    source_directions: ConvertibleToArray,
    b_coeffs: ConvertibleToArray,
    coil_count: int | None,
    padding_position_m: float,
    /,
) -> tuple[int, Array, Array, Array, Array]:
    scope = Scope()
    pos = parse(
        _as_real_float_array(source_positions_m, "source_positions_m"),
        Float[MagneticChannelDim, MagneticSourceDim, Literal[3]],
        "source_positions_m",
        scope=scope,
    )
    dirs_raw = parse(
        _as_real_float_array(source_directions, "source_directions"),
        Float[MagneticChannelDim, MagneticSourceDim, Literal[3]],
        "source_directions",
        scope=scope,
    )
    coeffs = parse(
        _as_real_float_array(b_coeffs, "b_coeffs"),
        Float[MagneticChannelDim, MagneticSourceDim, AnyDim],
        "b_coeffs",
        scope=scope,
    )
    if coeffs.shape[2] < 1:
        raise ValueError("b_coeffs must have at least one multipole order (L_max >= 1).")
    k_count = pos.shape[0]
    if coil_count is not None:
        declared_k = positive_integer(coil_count, "coil_count")
        if declared_k != k_count:
            raise ValueError(
                f"coil_count ({declared_k}) does not match source array leading axis ({k_count})."
            )
    dtype = jnp.result_type(pos.dtype, dirs_raw.dtype, coeffs.dtype)
    pos = pos.astype(dtype)
    dirs_raw = dirs_raw.astype(dtype)
    coeffs = coeffs.astype(dtype)

    active = jnp.any(coeffs != jnp.asarray(0.0, dtype=dtype), axis=-1)
    dir_norms = safe_norm(dirs_raw, axis=-1, keepdims=True)
    nonzero_dir = dir_norms > jnp.asarray(0.0, dtype=dtype)
    if not isinstance(dirs_raw, jax_core.Tracer) and not isinstance(
        active, jax_core.Tracer
    ):
        if bool(np.any(np.asarray(active) & ~np.asarray(nonzero_dir[..., 0]))):
            raise ValueError(
                "Every active MPEM source must have a nonzero source_direction."
            )
    safe_dir_norms = jnp.where(nonzero_dir, dir_norms, jnp.asarray(1.0, dtype=dtype))
    fallback_dir = jnp.broadcast_to(
        jnp.asarray((0.0, 0.0, 1.0), dtype=dtype)[None, None, :], dirs_raw.shape
    )
    unit_dirs = jnp.where(nonzero_dir, dirs_raw / safe_dir_norms, fallback_dir)
    pad_vec = jnp.broadcast_to(
        jnp.asarray((padding_position_m, 0.0, 0.0), dtype=dtype)[None, None, :],
        pos.shape,
    )
    clean_pos = jnp.where(active[:, :, None], pos, pad_vec)
    return k_count, clean_pos, unit_dirs, coeffs, active


def _prepare_harmonic_arrays(
    harmonic_coeffs: ConvertibleToArray,
    maximum_degree: int,
    expansion_center_m: ConvertibleToArray,
    coil_count: int | None,
    /,
) -> tuple[int, Array, Array]:
    coeffs = _as_real_float_array(harmonic_coeffs, "harmonic_coeffs")
    expected_modes = (maximum_degree + 1) ** 2 - 1
    if coeffs.ndim != 2 or coeffs.shape[0] < 1 or coeffs.shape[1] != expected_modes:
        raise ValueError(
            f"harmonic_coeffs must have shape (K, {expected_modes}) for maximum_degree={maximum_degree}; "
            f"got {coeffs.shape}."
        )
    k_count = coeffs.shape[0]
    if coil_count is not None:
        declared_k = positive_integer(coil_count, "coil_count")
        if declared_k != k_count:
            raise ValueError(
                f"coil_count ({declared_k}) does not match harmonic_coeffs axis 0 ({k_count})."
            )
    center = _normalize_vec3(expansion_center_m, "expansion_center_m")
    dtype = jnp.result_type(coeffs.dtype, center.dtype)
    return k_count, coeffs.astype(dtype), center.astype(dtype)


def _prepare_emns_basis(
    basis: EMNSBasisKind,
    *,
    source_positions_m: ConvertibleToArray | None,
    source_directions: ConvertibleToArray | None,
    b_coeffs: ConvertibleToArray | None,
    coil_count: int | None,
    pad_pos: float,
    min_src_dist: float,
    harmonic_coeffs: ConvertibleToArray | None,
    maximum_degree: int | None,
    expansion_center_m: ConvertibleToArray,
    ref_rad: float,
) -> tuple[
    int,
    jnp.dtype,
    int,
    Array | None,
    Array | None,
    Array | None,
    Array | None,
    Array | None,
    Array | None,
    dict[str, object],
]:
    match basis:
        case "mpem-multipole":
            if (
                source_positions_m is None
                or source_directions is None
                or b_coeffs is None
            ):
                raise ValueError(
                    "mpem-multipole requires source_positions_m, source_directions, and b_coeffs."
                )
            k_count, src_pos, src_dir, coeffs_mpem, active_mask = _prepare_mpem_arrays(
                source_positions_m, source_directions, b_coeffs, coil_count, pad_pos
            )
            basis_payload: dict[str, object] = {
                "coil_count": k_count,
                "source_capacity": src_pos.shape[1],
                "max_multipole_order": coeffs_mpem.shape[2],
                "padding_position_m": pad_pos,
                "minimum_source_distance_m": min_src_dist,
                "source_positions_m": _array_fingerprint(src_pos),
                "source_directions": _array_fingerprint(src_dir),
                "b_coeffs": _array_fingerprint(coeffs_mpem),
            }
            return (
                k_count,
                src_pos.dtype,
                0,
                src_pos,
                src_dir,
                coeffs_mpem,
                active_mask,
                None,
                None,
                basis_payload,
            )
        case "regular-solid-harmonic":
            if harmonic_coeffs is None or maximum_degree is None:
                raise ValueError(
                    "regular-solid-harmonic requires harmonic_coeffs and maximum_degree."
                )
            max_deg = positive_integer(maximum_degree, "maximum_degree")
            k_count, coeffs_harm, center_harm = _prepare_harmonic_arrays(
                harmonic_coeffs, max_deg, expansion_center_m, coil_count
            )
            basis_payload = {
                "coil_count": k_count,
                "maximum_degree": max_deg,
                "reference_radius_m": ref_rad,
                "harmonic_coeffs": _array_fingerprint(coeffs_harm),
                "expansion_center_m": _array_fingerprint(center_harm),
            }
            return (
                k_count,
                coeffs_harm.dtype,
                max_deg,
                None,
                None,
                None,
                None,
                coeffs_harm,
                center_harm,
                basis_payload,
            )
        case _:
            assert_never(basis)


@final
class EMNSFieldProvider(AbstractMagneticFieldProvider):
    """Calibrated multi-coil electromagnetic navigation system (eMNS) field model.

    Supports two curl-free, divergence-free physical bases:
    - ``"mpem-multipole"``: exterior axisymmetric Legendre multipole sources
      padded to rectangular ``(K, S_max, L_max)`` arrays.
    - ``"regular-solid-harmonic"``: interior regular solid-harmonic scalar
      potential expansion via
      ``phydrax.special.RealCartesianHarmonics(..., argument="regular_solid")``.

    Separately tracks ``declared_roi_bounds`` (``OUTSIDE_ROI``) and optional
    ``validated_envelope_bounds`` (``OUTSIDE_VALIDATED_ENVELOPE``), and monitors
    catastrophic source cancellation via ``field_cancellation_ratio``.
    """

    __strict_contract__ = True

    basis_kind: EMNSBasisKind = eqx.field(static=True)
    coil_count: int = eqx.field(static=True)
    declared_roi_bounds: tuple[Float[Literal[3]], Float[Literal[3]]]
    validated_envelope_bounds: tuple[Float[Literal[3]], Float[Literal[3]]] | None
    relative_error_budget: float = eqx.field(static=True)
    padding_position_m: float = eqx.field(static=True)
    minimum_source_distance_m: float = eqx.field(static=True)
    maximum_degree: int = eqx.field(static=True)
    reference_radius_m: float = eqx.field(static=True)
    source_positions_m: Float[MagneticChannelDim, MagneticSourceDim, Literal[3]] | None
    source_directions: Float[MagneticChannelDim, MagneticSourceDim, Literal[3]] | None
    b_coeffs: Float[MagneticChannelDim, MagneticSourceDim, AnyDim] | None
    source_active_mask: Bool[MagneticChannelDim, MagneticSourceDim] | None
    harmonic_coeffs: Float[MagneticChannelDim, AnyDim] | None
    expansion_center_m: Float[Literal[3]] | None
    calibration_id: Identifier = eqx.field(static=True)
    provider_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        basis_kind: EMNSBasisKind,
        /,
        *,
        declared_roi_bounds: tuple[ConvertibleToArray, ConvertibleToArray],
        validated_envelope_bounds: tuple[ConvertibleToArray, ConvertibleToArray]
        | None = None,
        source_positions_m: ConvertibleToArray | None = None,
        source_directions: ConvertibleToArray | None = None,
        b_coeffs: ConvertibleToArray | None = None,
        coil_count: int | None = None,
        padding_position_m: float = 1.0e3,
        minimum_source_distance_m: float = 1.0e-6,
        harmonic_coeffs: ConvertibleToArray | None = None,
        maximum_degree: int | None = None,
        expansion_center_m: ConvertibleToArray = (0.0, 0.0, 0.0),
        reference_radius_m: float = 1.0,
        relative_error_budget: float = 1.0e-4,
        calibration_id: str = "emns-calibrated",
    ) -> None:
        basis = parse(basis_kind, EMNSBasisKind, "basis_kind")
        cal_id = canonical_identifier(calibration_id, "calibration_id")
        err_budget = positive_finite_float(relative_error_budget, "relative_error_budget")
        pad_pos = positive_finite_float(padding_position_m, "padding_position_m")
        min_src_dist = positive_finite_float(
            minimum_source_distance_m, "minimum_source_distance_m"
        )
        ref_rad = positive_finite_float(reference_radius_m, "reference_radius_m")

        (
            k_count,
            basis_dtype,
            max_deg,
            src_pos,
            src_dir,
            coeffs_mpem,
            active_mask,
            coeffs_harm,
            center_harm,
            basis_payload,
        ) = _prepare_emns_basis(
            basis,
            source_positions_m=source_positions_m,
            source_directions=source_directions,
            b_coeffs=b_coeffs,
            coil_count=coil_count,
            pad_pos=pad_pos,
            min_src_dist=min_src_dist,
            harmonic_coeffs=harmonic_coeffs,
            maximum_degree=maximum_degree,
            expansion_center_m=expansion_center_m,
            ref_rad=ref_rad,
        )
        payload: dict[str, object] = {
            "kind": "emns-field-provider",
            "basis_kind": basis,
            "calibration_id": cal_id,
            "relative_error_budget": err_budget,
            **basis_payload,
        }

        roi = _normalize_bounds3(
            declared_roi_bounds, "declared_roi_bounds", dtype=basis_dtype
        )
        envelope = (
            None
            if validated_envelope_bounds is None
            else _normalize_bounds3(
                validated_envelope_bounds,
                "validated_envelope_bounds",
                dtype=basis_dtype,
            )
        )
        payload["declared_roi_bounds"] = (
            _array_fingerprint(roi[0]),
            _array_fingerprint(roi[1]),
        )
        payload["validated_envelope_bounds"] = (
            None
            if envelope is None
            else (_array_fingerprint(envelope[0]), _array_fingerprint(envelope[1]))
        )
        self.basis_kind = basis
        self.coil_count = k_count
        self.declared_roi_bounds = roi
        self.validated_envelope_bounds = envelope
        self.relative_error_budget = err_budget
        self.padding_position_m = pad_pos
        self.minimum_source_distance_m = min_src_dist
        self.maximum_degree = max_deg
        self.reference_radius_m = ref_rad
        self.source_positions_m = src_pos
        self.source_directions = src_dir
        self.b_coeffs = coeffs_mpem
        self.source_active_mask = active_mask
        self.harmonic_coeffs = coeffs_harm
        self.expansion_center_m = center_harm
        self.calibration_id = cal_id
        self.provider_id = canonical_fingerprint(payload)

    @property
    def channel_count(self) -> int:
        """Number of independent coil current channels ``K``."""
        return self.coil_count

    def _evaluate_mpem(
        self,
        pts: Array,
        currents: Array,
        dtype: jnp.dtype,
        include_hessian: bool,
        /,
    ) -> tuple[Array, Array, Array | None, Array, Array, Array, Array, Array]:
        src_pos = self.source_positions_m
        src_dir = self.source_directions
        b_coeffs = self.b_coeffs
        active = self.source_active_mask
        if src_pos is None or src_dir is None or b_coeffs is None or active is None:
            raise RuntimeError("Missing MPEM source arrays.")
        src_pos_d = src_pos.astype(dtype)
        src_dir_d = src_dir.astype(dtype)
        b_coeffs_d = b_coeffs.astype(dtype)
        min_d = jnp.asarray(self.minimum_source_distance_m, dtype=dtype)

        def source_contributions(point: Array) -> tuple[Array, Array]:
            def one_coil(
                curr_k: Array,
                pos_k: Array,
                dir_k: Array,
                coeff_k: Array,
                act_k: Array,
            ) -> tuple[Array, Array]:
                def one_src(
                    p_s: Array, d_s: Array, c_s: Array, a_s: Array
                ) -> tuple[Array, Array]:
                    b_s, dist_s = _mpem_source_field(point, p_s, d_s, c_s, a_s, min_d)
                    return curr_k * b_s, dist_s

                return jax.vmap(one_src)(pos_k, dir_k, coeff_k, act_k)

            return jax.vmap(one_coil)(currents, src_pos_d, src_dir_d, b_coeffs_d, active)

        def field_fn(point: Array) -> Array:
            contribs, _ = source_contributions(point)
            return jnp.sum(contribs, axis=(0, 1))

        field_t, grad_t, hess_t, div_res, curl_res = compute_field_and_derivatives(
            field_fn, pts, include_hessian=include_hessian
        )
        all_contribs, all_dists = jax.vmap(source_contributions)(pts)
        min_dists = jnp.min(all_dists, axis=(1, 2))
        num = safe_norm(field_t, axis=-1)
        den = jnp.sum(safe_norm(all_contribs, axis=-1), axis=(1, 2))
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        safe_den = jnp.where(den > zero, den, one)
        ratio = jnp.where(den > zero, num / safe_den, one)
        near_singular = min_dists < min_d
        near_margin = min_dists - min_d
        return (
            field_t,
            grad_t,
            hess_t,
            div_res,
            curl_res,
            ratio,
            near_singular,
            near_margin,
        )

    def _evaluate_regular_harmonics(
        self,
        pts: Array,
        currents: Array,
        dtype: jnp.dtype,
        include_hessian: bool,
        /,
    ) -> tuple[Array, Array, Array | None, Array, Array, Array, Array, Array]:
        coeffs = self.harmonic_coeffs
        center = self.expansion_center_m
        if coeffs is None or center is None:
            raise RuntimeError("Missing regular solid harmonic arrays.")
        coeffs_d = coeffs.astype(dtype)
        center_d = center.astype(dtype)
        inv_ref = jnp.asarray(1.0 / self.reference_radius_m, dtype=dtype)
        max_deg = self.maximum_degree
        weighted_coeffs = currents[:, None] * coeffs_d  # (K, M)
        total_mode_coeffs = jnp.sum(weighted_coeffs, axis=0)  # (M,)

        def basis_potential(point: Array) -> Array:
            dx_scaled = (point - center_d) * inv_ref
            return _real_regular_solid_harmonics(dx_scaled, max_deg)

        basis_field_fn = jax.jacfwd(basis_potential)  # (3,) -> (M, 3)

        def field_fn(point: Array) -> Array:
            basis_fields = basis_field_fn(point)
            return jnp.matmul(total_mode_coeffs, basis_fields, precision=_PRECISION)

        field_t, grad_t, hess_t, div_res, curl_res = compute_field_and_derivatives(
            field_fn, pts, include_hessian=include_hessian
        )
        basis_fields_all = jax.vmap(basis_field_fn)(pts)  # (N, M, 3)
        basis_norms = safe_norm(basis_fields_all, axis=-1)  # (N, M)
        # Sum over (k, m) of ||I_k c_{k,m} grad R_m(x)|| = sum_m (sum_k |I_k c_{k,m}|) ||grad R_m(x)||
        abs_mode_weights = jnp.sum(jnp.abs(weighted_coeffs), axis=0)  # (M,)
        den = jnp.matmul(basis_norms, abs_mode_weights, precision=_PRECISION)
        num = safe_norm(field_t, axis=-1)
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        safe_den = jnp.where(den > zero, den, one)
        ratio = jnp.where(den > zero, num / safe_den, one)
        near_singular = jnp.zeros((pts.shape[0],), dtype=jnp.bool_)
        near_margin = jnp.full((pts.shape[0],), jnp.inf, dtype=dtype)
        return (
            field_t,
            grad_t,
            hess_t,
            div_res,
            curl_res,
            ratio,
            near_singular,
            near_margin,
        )

    def _finalize_field_sample(
        self,
        pts: Array,
        field_t: Array,
        grad_t: Array,
        hess_t: Array | None,
        div_res: Array,
        curl_res: Array,
        ratio: Array,
        near_singular: Array,
        near_margin: Array,
        dtype: jnp.dtype,
        /,
    ) -> MagneticFieldSample:
        zero = jnp.asarray(0.0, dtype=dtype)
        roi_margin = _box_margin(
            pts,
            self.declared_roi_bounds[0].astype(dtype),
            self.declared_roi_bounds[1].astype(dtype),
        )
        outside_roi = roi_margin < zero
        status = _status_bit_mask(
            near_singular, MagnetostaticStatus.SINGULAR_NEAR_FIELD
        ) | _status_bit_mask(outside_roi, MagnetostaticStatus.OUTSIDE_ROI)
        spatial_margin = roi_margin
        if self.validated_envelope_bounds is not None:
            env_margin = _box_margin(
                pts,
                self.validated_envelope_bounds[0].astype(dtype),
                self.validated_envelope_bounds[1].astype(dtype),
            )
            outside_env = env_margin < zero
            status = status | _status_bit_mask(
                outside_env, MagnetostaticStatus.OUTSIDE_VALIDATED_ENVELOPE
            )
            spatial_margin = jnp.minimum(spatial_margin, env_margin)
        eps = jnp.asarray(float(np.finfo(np.dtype(dtype)).eps), dtype=dtype)
        budget = jnp.asarray(self.relative_error_budget, dtype=dtype)
        ill_cond = eps > budget * ratio
        status = status | _status_bit_mask(
            ill_cond, MagnetostaticStatus.ILL_CONDITIONED_CANCELLATION
        )
        cancel_margin = ratio - eps / budget
        margin = jnp.minimum(jnp.minimum(spatial_margin, near_margin), cancel_margin)
        return _build_field_sample(
            field_t,
            grad_t,
            hess_t,
            div_res,
            curl_res,
            status,
            margin,
            self.provider_id,
            field_cancellation_ratio=ratio,
            check_maxwell_residuals=True,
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
        del time_s
        if not isinstance(include_hessian, bool):
            raise TypeError("include_hessian must be a bool.")
        if actuation_state is None:
            raise ValueError(
                "EMNSFieldProvider requires a current vector I of shape (K,)."
            )
        pts = _normalize_observer_positions(positions_m)
        raw_i = _as_real_float_actuation(actuation_state, "actuation_state")
        if raw_i.shape != (self.coil_count,):
            raise ValueError(
                f"actuation_state currents must have shape ({self.coil_count},); "
                f"got {raw_i.shape}."
            )
        base_dtype = (
            self.source_positions_m.dtype
            if self.source_positions_m is not None
            else (
                self.harmonic_coeffs.dtype
                if self.harmonic_coeffs is not None
                else jnp.dtype(jnp.float64)
            )
        )
        dtype = jnp.result_type(pts.dtype, raw_i.dtype, base_dtype)
        pts = pts.astype(dtype)
        currents = raw_i.astype(dtype)

        match self.basis_kind:
            case "mpem-multipole":
                (
                    field_t,
                    grad_t,
                    hess_t,
                    div_res,
                    curl_res,
                    ratio,
                    near_singular,
                    near_margin,
                ) = self._evaluate_mpem(pts, currents, dtype, include_hessian)
                if (
                    self.source_positions_m is None
                    or self.source_directions is None
                    or self.b_coeffs is None
                ):
                    raise RuntimeError("Missing MPEM source arrays.")
                extra_deps = (
                    currents,
                    self.source_positions_m.astype(dtype),
                    self.source_directions.astype(dtype),
                    self.b_coeffs.astype(dtype),
                )
                field_t, grad_t, hess_t = _guard_singular_field_outputs(
                    field_t,
                    grad_t,
                    hess_t,
                    near_singular,
                    pts,
                    extra_dependencies=extra_deps,
                    message="EMNSFieldProvider derivative is undefined inside source exclusion radius.",
                )
            case "regular-solid-harmonic":
                (
                    field_t,
                    grad_t,
                    hess_t,
                    div_res,
                    curl_res,
                    ratio,
                    near_singular,
                    near_margin,
                ) = self._evaluate_regular_harmonics(
                    pts, currents, dtype, include_hessian
                )
            case _:
                assert_never(self.basis_kind)

        return self._finalize_field_sample(
            pts,
            field_t,
            grad_t,
            hess_t,
            div_res,
            curl_res,
            ratio,
            near_singular,
            near_margin,
            dtype,
        )


# ---------------------------------------------------------------------------
# 2. Field and wrench actuation matrices
# ---------------------------------------------------------------------------


def _provider_channel_count(provider: AbstractMagneticFieldProvider, /) -> int:
    if isinstance(
        provider,
        (EMNSFieldProvider, AffineCoilFieldProvider, BiotSavartCoilFieldProvider),
    ):
        return provider.channel_count
    raise TypeError(
        f"Provider {type(provider).__name__} does not define a current-linear coil channel count."
    )


@checked
def emns_field_actuation_matrix(
    provider: AbstractMagneticFieldProvider,
    position_m: ConvertibleToArray,
    /,
    *,
    time_s: ConvertibleToArray = 0.0,
) -> Array:
    """Compute the ``(8, K)`` matrix mapping currents ``I`` to ``[B, g5]`` at ``position_m``."""
    channel_count = _provider_channel_count(provider)
    pos = _normalize_vec3(position_m, "position_m")
    t_arr = _normalize_scalar(time_s, "time_s", dtype=pos.dtype)
    zero_currents = jnp.zeros((channel_count,), dtype=pos.dtype)

    def field_and_g5(currents: Array) -> Array:
        sample = provider.evaluate(pos[None, :], currents, t_arr, include_hessian=False)
        b_vec = sample.field_t[0]
        g5 = pack_symmetric_traceless_gradient(sample.gradient_t_per_m[0])
        return jnp.concatenate((b_vec, g5), axis=0)

    return jax.jacfwd(field_and_g5)(zero_currents)


def _dipole_wrench_from_field_g5_matrix(dipole_world_a_m2: Array, /) -> Array:
    """Exact ``(6, 8)`` linear map from ``[B_x, B_y, B_z, B_xx, B_xy, B_xz, B_yy, B_yz]`` to ``[F, tau]``."""
    dtype = dipole_world_a_m2.dtype
    z = jnp.asarray(0.0, dtype=dtype)
    mx, my, mz = dipole_world_a_m2[0], dipole_world_a_m2[1], dipole_world_a_m2[2]
    return jnp.asarray(
        [
            [z, z, z, mx, my, mz, z, z],
            [z, z, z, z, mx, z, my, mz],
            [z, z, z, -mz, z, mx, -mz, my],
            [z, -mz, my, z, z, z, z, z],
            [mz, z, -mx, z, z, z, z, z],
            [-my, mx, z, z, z, z, z, z],
        ],
        dtype=dtype,
    )


@checked
def emns_wrench_actuation_matrix(
    provider: AbstractMagneticFieldProvider,
    position_m: ConvertibleToArray,
    dipole_world_a_m2: ConvertibleToArray,
    /,
    *,
    time_s: ConvertibleToArray = 0.0,
) -> Array:
    """Compute the ``(6, K)`` matrix mapping currents ``I`` to ``[F, tau]`` on a dipole."""
    a_field = emns_field_actuation_matrix(provider, position_m, time_s=time_s)
    dipole = _normalize_vec3(dipole_world_a_m2, "dipole_world_a_m2", dtype=a_field.dtype)
    wrench_map = _dipole_wrench_from_field_g5_matrix(dipole)
    return jnp.matmul(wrench_map, a_field, precision=_PRECISION)


# ---------------------------------------------------------------------------
# 3. Weighted Tikhonov minimum-norm current allocation with constraints
# ---------------------------------------------------------------------------


def _normalize_optional_positive_weights(
    weights: ConvertibleToArray | None, name: str, /
) -> Array | None:
    if weights is None:
        return None
    arr = _as_real_float_array(weights, name)
    if arr.ndim != 1 or arr.shape[0] < 1:
        raise ValueError(f"{name} must be a non-empty 1D array; got {arr.shape}.")
    if not isinstance(arr, jax_core.Tracer):
        arr_np = np.asarray(arr, dtype=np.float64)
        if not bool(np.all(np.isfinite(arr_np))) or bool(np.any(arr_np <= 0.0)):
            raise ValueError(f"{name} entries must be finite and strictly positive.")
    return arr


def _normalize_current_bounds(
    bounds: tuple[ConvertibleToArray, ConvertibleToArray] | None, name: str, /
) -> tuple[Array, Array] | None:
    if bounds is None:
        return None
    if not isinstance(bounds, tuple) or len(bounds) != 2:
        raise TypeError(f"{name} must be a (lower, upper) 2-tuple or None.")
    lo = _as_real_float_array(bounds[0], f"{name}[0]")
    hi = _as_real_float_array(bounds[1], f"{name}[1]")
    if lo.ndim > 1 or hi.ndim > 1:
        raise ValueError(f"{name} bounds must be scalar or 1D arrays.")
    if lo.ndim == 1 and hi.ndim == 1 and lo.shape != hi.shape:
        raise ValueError(f"{name} lower and upper shapes must match.")
    dtype = jnp.result_type(lo.dtype, hi.dtype)
    lo = lo.astype(dtype)
    hi = hi.astype(dtype)
    if not isinstance(lo, jax_core.Tracer) and not isinstance(hi, jax_core.Tracer):
        lo_np = np.asarray(lo, dtype=np.float64)
        hi_np = np.asarray(hi, dtype=np.float64)
        if not (bool(np.all(np.isfinite(lo_np))) and bool(np.all(np.isfinite(hi_np)))):
            raise ValueError(f"{name} bounds must be finite.")
        if bool(np.any(lo_np >= hi_np)):
            raise ValueError(f"{name} requires lower < upper.")
    return lo, hi


@final
class EMNSCurrentAllocationPlan(StrictModule, NonTrainableState):
    """Static and weighted policy for constrained Tikhonov eMNS current allocation."""

    __strict_contract__ = True

    damping: float = eqx.field(static=True)
    target_weights: Float[AnyDim] | None
    current_weights: Float[AnyDim] | None
    current_bounds_a: tuple[Float[AnyDim], Float[AnyDim]] | None
    max_slew_rate_a_per_s: float | None = eqx.field(static=True)
    max_power_norm_a: float | None = eqx.field(static=True)
    projection_iterations: int = eqx.field(static=True)
    solver_method: EMNSAllocationMethod = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        *,
        damping: float = 1.0e-6,
        target_weights: ConvertibleToArray | None = None,
        current_weights: ConvertibleToArray | None = None,
        current_bounds_a: tuple[ConvertibleToArray, ConvertibleToArray] | None = None,
        max_slew_rate_a_per_s: float | None = None,
        max_power_norm_a: float | None = None,
        projection_iterations: int = 40,
        solver_method: EMNSAllocationMethod = "dense-svd",
    ) -> None:
        damping_f = float(damping)
        if not math.isfinite(damping_f) or damping_f < 0.0:
            raise ValueError("damping must be finite and nonnegative.")
        method = parse(solver_method, EMNSAllocationMethod, "solver_method")
        if method == "dense-cholesky" and damping_f <= 0.0:
            raise ValueError("solver_method='dense-cholesky' requires positive damping.")
        t_weights = _normalize_optional_positive_weights(target_weights, "target_weights")
        c_weights = _normalize_optional_positive_weights(
            current_weights, "current_weights"
        )
        raw_bounds = _normalize_current_bounds(current_bounds_a, "current_bounds_a")
        bounds_1d: tuple[Array, Array] | None = None
        if raw_bounds is not None:
            lo, hi = raw_bounds
            lo_1d = lo[None] if lo.ndim == 0 else lo
            hi_1d = hi[None] if hi.ndim == 0 else hi
            bounds_1d = (lo_1d, hi_1d)
        slew = (
            None
            if max_slew_rate_a_per_s is None
            else positive_finite_float(max_slew_rate_a_per_s, "max_slew_rate_a_per_s")
        )
        p_norm = (
            None
            if max_power_norm_a is None
            else positive_finite_float(max_power_norm_a, "max_power_norm_a")
        )
        proj_iters = nonnegative_integer(projection_iterations, "projection_iterations")

        self.damping = damping_f
        self.target_weights = t_weights
        self.current_weights = c_weights
        self.current_bounds_a = bounds_1d
        self.max_slew_rate_a_per_s = slew
        self.max_power_norm_a = p_norm
        self.projection_iterations = proj_iters
        self.solver_method = method
        self.plan_id = canonical_fingerprint(
            {
                "kind": "emns-current-allocation-plan",
                "damping": damping_f,
                "target_weights": (
                    None if t_weights is None else _array_fingerprint(t_weights)
                ),
                "current_weights": (
                    None if c_weights is None else _array_fingerprint(c_weights)
                ),
                "current_bounds_a": (
                    None
                    if bounds_1d is None
                    else (
                        _array_fingerprint(bounds_1d[0]),
                        _array_fingerprint(bounds_1d[1]),
                    )
                ),
                "max_slew_rate_a_per_s": slew,
                "max_power_norm_a": p_norm,
                "projection_iterations": proj_iters,
                "solver_method": method,
            }
        )


@final
class EMNSCurrentAllocationResult(StrictModule):
    """Allocated eMNS coil currents, achieved target, spectrum, and admissibility.

    For 6D magnetic wrench targets on a rigid dipole, the torque component along
    the dipole axis is physically uncontrollable (rank <= 5). Accordingly,
    ``singular_values`` reports all ``min(m, K)`` singular values while
    ``manipulability`` and ``condition_number`` evaluate the controllable
    subspace of dimension ``min(5, K)`` for wrench targets and ``min(m, K)``
    for field/gradient targets.
    """

    __strict_contract__ = True

    currents_a: Float[MagneticChannelDim]
    achieved_target: Float[AnyDim]
    residual_norm: Float[Scalar]
    singular_values: Float[AnyDim]
    manipulability: Float[Scalar]
    condition_number: Float[Scalar]
    saturated: Bool[Scalar]
    admissibility: AdmissibilityHeader


def _broadcast_channel_bound(bound: Array, channel_count: int, dtype: jnp.dtype) -> Array:
    arr = bound.astype(dtype)
    if arr.shape == (1,):
        return jnp.broadcast_to(arr, (channel_count,))
    if arr.shape != (channel_count,):
        raise ValueError(
            f"Current bound shape {arr.shape} does not match channel_count {channel_count}."
        )
    return arr


def _project_box_and_euclidean_ball(
    z_vec: Array,
    lower_z: Array,
    upper_z: Array,
    max_power_norm: float | None,
    /,
) -> Array:
    """Exact Euclidean projection onto ``[lower_z, upper_z]`` intersected with ``||z||_2 <= P_max``."""
    if max_power_norm is None:
        return jnp.clip(z_vec, lower_z, upper_z)
    dtype = z_vec.dtype
    p_max = jnp.asarray(max_power_norm, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)

    def project_ball(vec: Array) -> Array:
        norm = safe_norm(vec, axis=-1)
        exceeds = norm > p_max
        safe_norm_val = jnp.where(exceeds, norm, one)
        return jnp.where(exceeds, vec * (p_max / safe_norm_val), vec)

    # 8-step Dykstra projection in whitened coordinates where the power constraint is an exact Euclidean ball.
    def body(_: int, carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        x, p_box, p_ball = carry
        y = jnp.clip(x + p_box, lower_z, upper_z)
        p_box_next = x + p_box - y
        x_next = project_ball(y + p_ball)
        p_ball_next = y + p_ball - x_next
        return x_next, p_box_next, p_ball_next

    zeros_k = jnp.zeros_like(z_vec)
    z_proj, _, _ = jax.lax.fori_loop(0, 8, body, (z_vec, zeros_k, zeros_k))
    z_box = jnp.clip(z_proj, lower_z, upper_z)
    box_norm = safe_norm(z_box, axis=-1)
    return jnp.where(
        box_norm <= p_max + jnp.asarray(1.0e-12, dtype=dtype) * jnp.maximum(p_max, zero),
        z_box,
        z_proj,
    )


def _solve_unconstrained_tikhonov(
    a_tilde: Array,
    b_tilde: Array,
    damping: float,
    method: EMNSAllocationMethod,
    plan_id: str,
    /,
) -> tuple[Array, Array, Array | None]:
    """Solve ``min ||a_tilde z - b_tilde||^2 + damping^2 ||z||^2`` via ``phydrax.linalg``."""
    dtype = a_tilde.dtype
    match method:
        case "dense-svd":
            policy = LinearSolvePolicy(
                DenseSVD(damping=damping),
                differentiation=DifferentiationPolicy("algorithmic"),
                failure=FailurePolicy("status"),
            )
            res = solve(
                LeastSquaresProblem(DenseLinearOperator(a_tilde, operator_id=plan_id)),
                b_tilde,
                policy=policy,
            )
            return res.value, res.successful, res.diagnostics.singular_values
        case "dense-cholesky":
            k_count = a_tilde.shape[1]
            lam2 = jnp.asarray(damping * damping, dtype=dtype)
            gram_raw = jnp.matmul(
                a_tilde.T, a_tilde, precision=_PRECISION
            ) + lam2 * jnp.eye(k_count, dtype=dtype)
            gram = jnp.asarray(0.5, dtype=dtype) * (gram_raw + gram_raw.T)
            rhs = jnp.matmul(a_tilde.T, b_tilde, precision=_PRECISION)
            gram_properties = OperatorProperties(
                self_adjoint=True,
                positive_definite=True,
                evidence={
                    "self_adjoint": "construction",
                    "positive_definite": "construction",
                },
            )
            policy = LinearSolvePolicy(
                DenseCholesky(),
                differentiation=DifferentiationPolicy("algorithmic"),
                failure=FailurePolicy("status"),
            )
            res = solve(
                LinearSystem(
                    DenseLinearOperator(
                        gram,
                        properties=gram_properties,
                        operator_id=plan_id,
                    )
                ),
                rhs,
                policy=policy,
            )
            return res.value, res.successful, None
        case _:
            assert_never(method)


def _matrix_singular_values(matrix: Array, operator_id: str, /) -> Array:
    """Compute all ``min(m, K)`` singular values via ``phydrax.linalg.svd``."""
    rank_cap = min(matrix.shape[0], matrix.shape[1])
    op = DenseLinearOperator(matrix, operator_id=operator_id)
    svd_policy = linalg_svd.SVDSolvePolicy(
        linalg_svd.DenseSVD(),
        count=rank_cap,
        differentiation="singular-values",
        failure=FailurePolicy("status"),
    )
    return linalg_svd.svd(linalg_svd.SVDProblem(op), policy=svd_policy).singular_values


def _projected_qp_refine_whitened(
    z_initial: Array,
    a_tilde: Array,
    b_tilde: Array,
    damping: float,
    lower_z: Array,
    upper_z: Array,
    max_power_norm: float | None,
    iterations: int,
    /,
) -> Array:
    """Accelerated projected gradient refinement in whitened coordinates ``z = R^(1/2) I``."""
    dtype = z_initial.dtype
    k_cols = a_tilde.shape[1]
    lam2 = jnp.asarray(damping * damping, dtype=dtype)
    hess = jnp.matmul(a_tilde.T, a_tilde, precision=_PRECISION) + lam2 * jnp.eye(
        k_cols, dtype=dtype
    )
    grad_const = jnp.matmul(a_tilde.T, b_tilde, precision=_PRECISION)
    # Safe upper bound on L = ||H_z||_2 via Frobenius norm of small K x K Hessian.
    lipschitz = safe_norm(hess.reshape((-1,)), axis=-1)
    step = jnp.asarray(1.0, dtype=dtype) / jnp.maximum(
        lipschitz, jnp.asarray(1.0e-15, dtype=dtype)
    )
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    four = jnp.asarray(4.0, dtype=dtype)

    def body(_: int, carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        x_k, y_k, t_k = carry
        grad = jnp.matmul(hess, y_k, precision=_PRECISION) - grad_const
        x_next = _project_box_and_euclidean_ball(
            y_k - step * grad, lower_z, upper_z, max_power_norm
        )
        t_next = half * (one + jnp.sqrt(one + four * t_k * t_k))
        beta = (t_k - one) / t_next
        y_next = x_next + beta * (x_next - x_k)
        return x_next, y_next, t_next

    z_sol, _, _ = jax.lax.fori_loop(0, iterations, body, (z_initial, z_initial, one))
    return z_sol


def _resolve_allocation_actuation_matrix(
    provider: AbstractMagneticFieldProvider,
    position_m: ConvertibleToArray,
    target_vector: ConvertibleToArray,
    dipole_world_a_m2: ConvertibleToArray | None,
    time_s: ConvertibleToArray,
    /,
) -> tuple[Array, Array, int, jnp.dtype]:
    target = _as_real_float_array(target_vector, "target_vector")
    if dipole_world_a_m2 is None:
        a_full = emns_field_actuation_matrix(provider, position_m, time_s=time_s)
        if target.shape == (8,):
            a_mat = a_full
            effective_rank_cap = min(8, a_mat.shape[1])
        elif target.shape == (3,):
            a_mat = a_full[:3, :]
            effective_rank_cap = min(3, a_mat.shape[1])
        else:
            raise ValueError(
                f"Field/gradient target_vector must have shape (8,) or (3,); got {target.shape}."
            )
    else:
        if target.shape != (6,):
            raise ValueError(
                f"Wrench target_vector must have shape (6,); got {target.shape}."
            )
        a_mat = emns_wrench_actuation_matrix(
            provider, position_m, dipole_world_a_m2, time_s=time_s
        )
        effective_rank_cap = min(5, a_mat.shape[1])
    dtype = jnp.result_type(a_mat.dtype, target.dtype)
    return a_mat.astype(dtype), target.astype(dtype), effective_rank_cap, dtype


def _resolve_allocation_weights_and_bounds(
    plan: EMNSCurrentAllocationPlan,
    m_rows: int,
    k_cols: int,
    dtype: jnp.dtype,
    previous_currents_a: ConvertibleToArray | None,
    dt_s: ConvertibleToArray | None,
    /,
) -> tuple[Array, Array, Array, Array, bool]:
    w_diag = (
        jnp.ones((m_rows,), dtype=dtype)
        if plan.target_weights is None
        else plan.target_weights.astype(dtype)
    )
    if w_diag.shape != (m_rows,):
        raise ValueError(
            f"target_weights shape {w_diag.shape} does not match target length {m_rows}."
        )
    r_diag = (
        jnp.ones((k_cols,), dtype=dtype)
        if plan.current_weights is None
        else plan.current_weights.astype(dtype)
    )
    if r_diag.shape != (k_cols,):
        raise ValueError(
            f"current_weights shape {r_diag.shape} does not match channel count {k_cols}."
        )
    inf_vec = jnp.full((k_cols,), jnp.inf, dtype=dtype)
    lower = -inf_vec
    upper = inf_vec
    has_constraints = plan.max_power_norm_a is not None
    if plan.current_bounds_a is not None:
        lower = _broadcast_channel_bound(plan.current_bounds_a[0], k_cols, dtype)
        upper = _broadcast_channel_bound(plan.current_bounds_a[1], k_cols, dtype)
        has_constraints = True
    if plan.max_slew_rate_a_per_s is not None and previous_currents_a is not None:
        if dt_s is None:
            raise ValueError(
                "dt_s must be provided when max_slew_rate_a_per_s and previous_currents_a are set."
            )
        prev = _as_real_float_array(
            previous_currents_a, "previous_currents_a", dtype=dtype
        )
        if prev.shape != (k_cols,):
            raise ValueError(
                f"previous_currents_a must have shape ({k_cols},); got {prev.shape}."
            )
        dt_arr = _normalize_scalar(dt_s, "dt_s", dtype=dtype)
        delta_max = jnp.asarray(plan.max_slew_rate_a_per_s, dtype=dtype) * dt_arr
        lower = jnp.maximum(lower, prev - delta_max)
        upper = jnp.minimum(upper, prev + delta_max)
        has_constraints = True
    return jnp.sqrt(w_diag), jnp.sqrt(r_diag), lower, upper, has_constraints


def _solve_constrained_allocation(
    plan: EMNSCurrentAllocationPlan,
    a_tilde: Array,
    b_tilde: Array,
    sqrt_r: Array,
    lower: Array,
    upper: Array,
    has_constraints: bool,
    /,
) -> tuple[Array, Array, Array | None, Array, Array, Array]:
    dtype = a_tilde.dtype
    k_cols = a_tilde.shape[1]
    z_sol, solve_ok, sv_tilde = _solve_unconstrained_tikhonov(
        a_tilde, b_tilde, plan.damping, plan.solver_method, plan.plan_id
    )
    zero = jnp.asarray(0.0, dtype=dtype)
    box_margin = jnp.min(upper - lower)
    min_box_point = jnp.clip(jnp.zeros((k_cols,), dtype=dtype), lower, upper)
    ball_margin = (
        jnp.asarray(jnp.inf, dtype=dtype)
        if plan.max_power_norm_a is None
        else jnp.asarray(plan.max_power_norm_a, dtype=dtype)
        - safe_norm(sqrt_r * min_box_point, axis=-1)
    )
    feasible_margin = jnp.minimum(box_margin, ball_margin)
    feasible = (box_margin >= zero) & (ball_margin >= zero)
    if not has_constraints:
        return (
            z_sol / sqrt_r,
            solve_ok,
            sv_tilde,
            jnp.asarray(False, dtype=jnp.bool_),
            feasible,
            feasible_margin,
        )
    lower_z = sqrt_r * lower
    upper_z = sqrt_r * upper
    box_violated = jnp.any(z_sol < lower_z) | jnp.any(z_sol > upper_z)
    ball_violated = (
        jnp.asarray(False, dtype=jnp.bool_)
        if plan.max_power_norm_a is None
        else safe_norm(z_sol, axis=-1) > jnp.asarray(plan.max_power_norm_a, dtype=dtype)
    )
    saturated = box_violated | ball_violated
    z_init = _project_box_and_euclidean_ball(
        z_sol, lower_z, upper_z, plan.max_power_norm_a
    )
    z_refined = (
        _projected_qp_refine_whitened(
            z_init,
            a_tilde,
            b_tilde,
            plan.damping,
            lower_z,
            upper_z,
            plan.max_power_norm_a,
            plan.projection_iterations,
        )
        if plan.projection_iterations > 0
        else z_init
    )
    z_final = jnp.where(saturated, z_refined, z_sol)
    return z_final / sqrt_r, solve_ok, sv_tilde, saturated, feasible, feasible_margin


def _build_allocation_result(
    plan: EMNSCurrentAllocationPlan,
    provider: AbstractMagneticFieldProvider,
    a_mat: Array,
    target: Array,
    currents_a: Array,
    sv: Array,
    effective_rank_cap: int,
    solve_ok: Array,
    saturated: Array,
    feasible: Array,
    feasible_margin: Array,
    /,
) -> EMNSCurrentAllocationResult:
    dtype = a_mat.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    achieved = jnp.matmul(a_mat, currents_a, precision=_PRECISION)
    residual_norm = safe_norm(achieved - target, axis=-1)
    active_sv = sv[:effective_rank_cap]
    manipulability = jnp.prod(active_sv)
    sv_max = active_sv[0]
    sv_min = active_sv[-1]
    pos_sv_min = sv_min > zero
    condition_number = jnp.where(
        pos_sv_min,
        sv_max / jnp.where(pos_sv_min, sv_min, jnp.asarray(1.0, dtype=dtype)),
        jnp.asarray(jnp.inf, dtype=dtype),
    )
    finite_all = (
        jnp.all(jnp.isfinite(currents_a))
        & jnp.all(jnp.isfinite(achieved))
        & jnp.isfinite(residual_norm)
        & jnp.all(jnp.isfinite(sv))
    )
    zero_u32 = jnp.asarray(0, dtype=jnp.uint32)
    reasons = jnp.where(
        finite_all,
        zero_u32,
        jnp.asarray(int(AdmissibilityReason.NONFINITE), dtype=jnp.uint32),
    ) | jnp.where(
        feasible & solve_ok,
        zero_u32,
        jnp.asarray(int(AdmissibilityReason.CAPACITY_INSUFFICIENT), dtype=jnp.uint32),
    )
    margin = jnp.where(
        finite_all & solve_ok,
        jnp.minimum(feasible_margin, jnp.asarray(1.0, dtype=dtype)),
        jnp.asarray(-1.0, dtype=dtype),
    )
    evidence_id = canonical_fingerprint(
        {
            "kind": "emns-current-allocation-result",
            "plan_id": plan.plan_id,
            "provider_id": provider.provider_id,
            "target_dim": a_mat.shape[0],
        }
    )
    admissibility = AdmissibilityHeader(margin, reasons, plan.plan_id, evidence_id)
    return EMNSCurrentAllocationResult(
        currents_a=currents_a,
        achieved_target=achieved,
        residual_norm=residual_norm,
        singular_values=sv,
        manipulability=manipulability,
        condition_number=condition_number,
        saturated=saturated,
        admissibility=admissibility,
    )


@checked
def allocate_emns_currents(
    plan: EMNSCurrentAllocationPlan,
    provider: AbstractMagneticFieldProvider,
    position_m: ConvertibleToArray,
    target_vector: ConvertibleToArray,
    /,
    *,
    dipole_world_a_m2: ConvertibleToArray | None = None,
    previous_currents_a: ConvertibleToArray | None = None,
    dt_s: ConvertibleToArray | None = None,
    time_s: ConvertibleToArray = 0.0,
) -> EMNSCurrentAllocationResult:
    """Solve constrained weighted Tikhonov eMNS current allocation."""
    a_mat, target, effective_rank_cap, dtype = _resolve_allocation_actuation_matrix(
        provider, position_m, target_vector, dipole_world_a_m2, time_s
    )
    m_rows, k_cols = a_mat.shape
    sqrt_w, sqrt_r, lower, upper, has_constraints = (
        _resolve_allocation_weights_and_bounds(
            plan, m_rows, k_cols, dtype, previous_currents_a, dt_s
        )
    )
    a_tilde = (sqrt_w[:, None] * a_mat) / sqrt_r[None, :]
    b_tilde = sqrt_w * target
    currents_a, solve_ok, sv_tilde, saturated, feasible, feasible_margin = (
        _solve_constrained_allocation(
            plan, a_tilde, b_tilde, sqrt_r, lower, upper, has_constraints
        )
    )
    if (
        sv_tilde is not None
        and plan.target_weights is None
        and plan.current_weights is None
    ):
        sv = sv_tilde.astype(dtype)
    else:
        sv = _matrix_singular_values(a_mat, plan.plan_id).astype(dtype)
    return _build_allocation_result(
        plan,
        provider,
        a_mat,
        target,
        currents_a,
        sv,
        effective_rank_cap,
        solve_ok,
        saturated,
        feasible,
        feasible_margin,
    )


# ---------------------------------------------------------------------------
# 4. Coupled RL coil circuit dynamics plan
# ---------------------------------------------------------------------------


@final
class EMNSCircuitStepResult(StrictModule):
    """Single implicit-Euler step of coupled eMNS coil RL dynamics and optional field."""

    __strict_contract__ = True

    current_a: Float[MagneticChannelDim]
    applied_voltage_v: Float[MagneticChannelDim]
    voltage_saturated: Bool[Scalar]
    current_saturated: Bool[Scalar]
    circuit_step: CoupledInductanceStepResult
    field_sample: MagneticFieldSample | None
    admissibility: AdmissibilityHeader


@final
class EMNSCircuitDynamicsPlan(StrictModule, NonTrainableState):
    """Coupled RL eMNS coil circuit stepping composing ``PreparedCoupledInductance``."""

    __strict_contract__ = True

    field_provider: AbstractMagneticFieldProvider
    circuit: PreparedCoupledInductance
    voltage_bounds_v: tuple[Float[MagneticChannelDim], Float[MagneticChannelDim]]
    current_bounds_a: tuple[Float[MagneticChannelDim], Float[MagneticChannelDim]]
    plan_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        field_provider: AbstractMagneticFieldProvider,
        circuit: PreparedCoupledInductance,
        voltage_bounds: tuple[ConvertibleToArray, ConvertibleToArray],
        current_bounds: tuple[ConvertibleToArray, ConvertibleToArray],
    ) -> None:
        k_count = circuit.winding_count
        provider_channels = _provider_channel_count(field_provider)
        if provider_channels != k_count:
            raise ValueError(
                f"field_provider channel count ({provider_channels}) must match "
                f"circuit winding_count ({k_count})."
            )
        dtype = circuit.inductance_h.dtype
        v_raw = _normalize_current_bounds(voltage_bounds, "voltage_bounds")
        i_raw = _normalize_current_bounds(current_bounds, "current_bounds")
        if v_raw is None or i_raw is None:
            raise ValueError("voltage_bounds and current_bounds must be provided.")
        v_lo = _broadcast_channel_bound(
            v_raw[0][None] if v_raw[0].ndim == 0 else v_raw[0], k_count, dtype
        )
        v_hi = _broadcast_channel_bound(
            v_raw[1][None] if v_raw[1].ndim == 0 else v_raw[1], k_count, dtype
        )
        i_lo = _broadcast_channel_bound(
            i_raw[0][None] if i_raw[0].ndim == 0 else i_raw[0], k_count, dtype
        )
        i_hi = _broadcast_channel_bound(
            i_raw[1][None] if i_raw[1].ndim == 0 else i_raw[1], k_count, dtype
        )
        self.field_provider = field_provider
        self.circuit = circuit
        self.voltage_bounds_v = (v_lo, v_hi)
        self.current_bounds_a = (i_lo, i_hi)
        self.plan_id = canonical_fingerprint(
            {
                "kind": "emns-circuit-dynamics-plan",
                "provider_id": field_provider.provider_id,
                "circuit_plan_id": circuit.plan_id,
                "voltage_bounds": (
                    _array_fingerprint(v_lo),
                    _array_fingerprint(v_hi),
                ),
                "current_bounds": (
                    _array_fingerprint(i_lo),
                    _array_fingerprint(i_hi),
                ),
            }
        )

    def step(
        self,
        current_a: ConvertibleToArray,
        command_voltage_v: ConvertibleToArray,
        dt_s: ConvertibleToArray,
        /,
        *,
        positions_m: ConvertibleToArray | None = None,
        include_hessian: bool = False,
    ) -> EMNSCircuitStepResult:
        """Advance coil currents by one implicit-Euler step with voltage/current bounds."""
        dtype = self.circuit.inductance_h.dtype
        curr_arr = _as_real_float_array(current_a, "current_a", dtype=dtype)
        dt_arr = _normalize_scalar(dt_s, "dt_s", dtype=dtype)
        v_cmd = _as_real_float_array(command_voltage_v, "command_voltage_v", dtype=dtype)
        if v_cmd.shape != (self.circuit.winding_count,):
            raise ValueError(
                f"command_voltage_v must have shape ({self.circuit.winding_count},); "
                f"got {v_cmd.shape}."
            )
        v_lo, v_hi = self.voltage_bounds_v
        v_applied = jnp.clip(v_cmd, v_lo, v_hi)
        v_saturated = jnp.any(v_cmd < v_lo) | jnp.any(v_cmd > v_hi)

        circuit_step = self.circuit.step_implicit_euler(curr_arr, v_applied, dt_arr)
        i_lo, i_hi = self.current_bounds_a
        i_next_raw = circuit_step.accepted_current_a
        i_saturated = jnp.any(i_next_raw < i_lo) | jnp.any(i_next_raw > i_hi)
        i_next = jnp.clip(i_next_raw, i_lo, i_hi)

        i_margin = jnp.min(jnp.minimum(i_next_raw - i_lo, i_hi - i_next_raw))
        zero_u32 = jnp.asarray(0, dtype=jnp.uint32)
        reasons = jnp.where(
            circuit_step.finite,
            zero_u32,
            jnp.asarray(int(AdmissibilityReason.NONFINITE), dtype=jnp.uint32),
        )
        reasons = reasons | jnp.where(
            circuit_step.successful,
            zero_u32,
            jnp.asarray(int(AdmissibilityReason.OUTSIDE_SUPPORT), dtype=jnp.uint32),
        )
        reasons = reasons | jnp.where(
            ~i_saturated,
            zero_u32,
            jnp.asarray(int(AdmissibilityReason.CAPACITY_INSUFFICIENT), dtype=jnp.uint32),
        )
        step_margin = jnp.where(
            circuit_step.successful,
            i_margin,
            jnp.asarray(-1.0, dtype=dtype),
        )
        evidence_id = canonical_fingerprint(
            {
                "kind": "emns-circuit-step-result",
                "plan_id": self.plan_id,
                "evaluated_field": positions_m is not None,
            }
        )
        step_adm = AdmissibilityHeader(step_margin, reasons, self.plan_id, evidence_id)

        field_sample: MagneticFieldSample | None = None
        admissibility = step_adm
        if positions_m is not None:
            field_sample = self.field_provider.evaluate(
                positions_m, i_next, include_hessian=include_hessian
            )
            field_scalar_adm = AdmissibilityHeader(
                jnp.min(field_sample.admissibility.margin),
                jnp.bitwise_or.reduce(field_sample.admissibility.reason_bits),
                field_sample.admissibility.model_id,
                field_sample.admissibility.evidence_id,
            )
            admissibility = combine_admissibility(
                (step_adm, field_scalar_adm), self.plan_id
            )

        return EMNSCircuitStepResult(
            current_a=i_next,
            applied_voltage_v=v_applied,
            voltage_saturated=v_saturated,
            current_saturated=i_saturated,
            circuit_step=circuit_step,
            field_sample=field_sample,
            admissibility=admissibility,
        )


__all__ = [
    "EMNSAllocationMethod",
    "EMNSBasisKind",
    "EMNSCircuitDynamicsPlan",
    "EMNSCircuitStepResult",
    "EMNSCurrentAllocationPlan",
    "EMNSCurrentAllocationResult",
    "EMNSFieldProvider",
    "allocate_emns_currents",
    "emns_field_actuation_matrix",
    "emns_wrench_actuation_matrix",
]
