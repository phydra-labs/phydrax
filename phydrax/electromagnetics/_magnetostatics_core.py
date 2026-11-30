#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Core contracts, status flags, and derivative utilities for 3D magnetostatics."""

from __future__ import annotations

import abc
import math
from collections.abc import Callable, Mapping, Sequence
from enum import IntFlag
from typing import final, Literal

import equinox as eqx
import jax
import jax.core as jax_core
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._admissibility import (
    AdmissibilityHeader,
    AdmissibilityReason,
    DOMAIN_REASON_SHIFT,
    guard_derivative_validity,
    safe_norm,
)
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._physical import ElectromagneticScaleContract
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import canonical_identifier
from ..typing import ConvertibleToArray, Dim, Float, UInt32


VACUUM_PERMEABILITY_SI: float = float(
    ElectromagneticScaleContract.si().vacuum_permeability
)
_PRECISION = jax.lax.Precision.HIGHEST
_VEC3_DIM: int = 3

type MagneticActuationState = (
    ConvertibleToArray
    | StrictModule
    | Mapping[str, MagneticActuationState]
    | Sequence[MagneticActuationState]
    | None
)


class MagneticObserverDim(Dim, minimum=1):
    """Observer evaluation points in 3D magnetostatics."""


class MagneticChannelDim(Dim, minimum=1):
    """Magnetic actuation channels (coils or current inputs)."""


class MagneticSourceDim(Dim, minimum=1):
    """Magnetic source primitives (multipoles, segments, or windings)."""


class MagneticBodyDim(Dim, minimum=1):
    """Magnetic bodies participating in wrench response or dipole swarms."""


class MagnetostaticStatus(IntFlag):
    """Per-observer status bits for 3D magnetostatic field evaluations."""

    OK = 0
    SINGULAR_NEAR_FIELD = 1 << 0
    OUTSIDE_ROI = 1 << 1
    OUTSIDE_VALIDATED_ENVELOPE = 1 << 2
    ILL_CONDITIONED_CANCELLATION = 1 << 3
    NONFINITE = 1 << 4
    CURL_OR_DIV_VIOLATED = 1 << 5


@final
class MagneticFieldSample(StrictModule):
    """Differentiable 3D magnetostatic field, spatial derivatives, and evidence.

    ``gradient_t_per_m`` uses the Jacobian convention ``G[n, i, j] = dB_i / dx_j``.
    When present, ``hessian_t_per_m2`` satisfies ``H[n, i, j, k] = d^2 B_i / (dx_j dx_k)``.
    """

    __strict_contract__ = True

    field_t: Float[MagneticObserverDim, Literal[3]]
    gradient_t_per_m: Float[MagneticObserverDim, Literal[3], Literal[3]]
    hessian_t_per_m2: (
        Float[MagneticObserverDim, Literal[3], Literal[3], Literal[3]] | None
    )
    divergence_residual: Float[MagneticObserverDim]
    curl_residual: Float[MagneticObserverDim]
    field_cancellation_ratio: Float[MagneticObserverDim] | None
    status_bits: UInt32[MagneticObserverDim]
    admissibility: AdmissibilityHeader


class AbstractMagneticFieldProvider(StrictModule, NonTrainableState):
    """Abstract base for differentiable 3D magnetostatic field providers."""

    __strict_abstract__ = True

    provider_id: eqx.AbstractVar[str]

    @abc.abstractmethod
    def evaluate(
        self,
        positions_m: ConvertibleToArray,
        actuation_state: MagneticActuationState = None,
        time_s: ConvertibleToArray = 0.0,
        /,
        *,
        include_hessian: bool = False,
    ) -> MagneticFieldSample:
        """Evaluate field, spatial gradient, optional Hessian, and evidence."""
        raise NotImplementedError

    def source_positions(
        self, actuation_state: MagneticActuationState = None
    ) -> Array | None:
        """Return moving source world position ``(3,)`` when uniquely defined."""
        del actuation_state
        return None


def _as_real_float_array(
    value: ConvertibleToArray,
    name: str,
    /,
    *,
    dtype: jnp.dtype | None = None,
) -> Array:
    """Convert real numeric input to a JAX floating array without implicit loss."""
    arr = jnp.asarray(value)
    if arr.dtype == jnp.bool_ or jnp.issubdtype(arr.dtype, jnp.complexfloating):
        raise TypeError(f"{name} must be a real numeric array, got {arr.dtype}.")
    if dtype is not None:
        return arr.astype(dtype)
    if not jnp.issubdtype(arr.dtype, jnp.floating):
        return arr.astype(jnp.float64)
    return arr


def _as_real_float_actuation(
    value: MagneticActuationState,
    name: str,
    /,
    *,
    dtype: jnp.dtype | None = None,
) -> Array:
    """Convert a current-like ``MagneticActuationState`` into a real floating array."""
    if value is None or isinstance(value, (StrictModule, Mapping, str, bytes)):
        raise TypeError(
            f"{name} must be a real numeric array, got {type(value).__name__}."
        )
    if isinstance(value, Sequence) and any(
        item is None or isinstance(item, (StrictModule, Mapping, str, bytes))
        for item in value
    ):
        raise TypeError(f"{name} must contain only real numeric values.")
    arr = jnp.asarray(value)
    if arr.dtype == jnp.bool_ or jnp.issubdtype(arr.dtype, jnp.complexfloating):
        raise TypeError(f"{name} must be a real numeric array, got {arr.dtype}.")
    if dtype is not None:
        return arr.astype(dtype)
    if not jnp.issubdtype(arr.dtype, jnp.floating):
        return arr.astype(jnp.float64)
    return arr


def _array_fingerprint(arr: Array, /) -> object:
    """Return a canonical host fingerprint for ``arr``, falling back safely on tracers."""
    if isinstance(arr, jax_core.Tracer):
        return {"traced": True, "shape": list(arr.shape), "dtype": str(arr.dtype)}
    return array_tree_fingerprint(np.asarray(arr, dtype=np.float64))


def _normalize_observer_positions(
    positions_m: ConvertibleToArray,
    /,
    *,
    dtype: jnp.dtype | None = None,
) -> Array:
    """Normalize observer coordinates to shape ``(N, 3)`` with ``N >= 1``."""
    pts = _as_real_float_array(positions_m, "positions_m", dtype=dtype)
    if pts.ndim == 1:
        if pts.shape != (_VEC3_DIM,):
            raise ValueError(
                f"positions_m must have shape (3,) or (N, 3); got {pts.shape}."
            )
        return pts[None, :]
    if pts.ndim == 2 and pts.shape[1] == _VEC3_DIM and pts.shape[0] >= 1:
        return pts
    raise ValueError(
        f"positions_m must have shape (3,) or (N, 3) with N >= 1; got {pts.shape}."
    )


def _normalize_vec3(
    value: ConvertibleToArray,
    name: str,
    /,
    *,
    dtype: jnp.dtype | None = None,
) -> Array:
    vec = _as_real_float_array(value, name, dtype=dtype)
    if vec.shape != (_VEC3_DIM,):
        raise ValueError(f"{name} must have shape (3,); got {vec.shape}.")
    return vec


def _normalize_scalar(
    value: ConvertibleToArray,
    name: str,
    /,
    *,
    dtype: jnp.dtype | None = None,
) -> Array:
    scalar = _as_real_float_array(value, name, dtype=dtype)
    if scalar.shape != ():
        raise ValueError(f"{name} must be scalar; got shape {scalar.shape}.")
    return scalar


def _normalize_bounds3(
    bounds: tuple[ConvertibleToArray, ConvertibleToArray],
    name: str,
    /,
    *,
    dtype: jnp.dtype = jnp.dtype(jnp.float64),
) -> tuple[Array, Array]:
    if not isinstance(bounds, tuple) or len(bounds) != 2:
        raise TypeError(f"{name} must be a (lower, upper) 2-tuple of 3-vectors.")
    lower = _normalize_vec3(bounds[0], f"{name}[0]", dtype=dtype)
    upper = _normalize_vec3(bounds[1], f"{name}[1]", dtype=dtype)
    if not isinstance(lower, jax_core.Tracer) and not isinstance(upper, jax_core.Tracer):
        lo_np = np.asarray(lower, dtype=np.float64)
        hi_np = np.asarray(upper, dtype=np.float64)
        if not (bool(np.all(np.isfinite(lo_np))) and bool(np.all(np.isfinite(hi_np)))):
            raise ValueError(f"{name} bounds must be finite.")
        if bool(np.any(lo_np >= hi_np)):
            raise ValueError(f"{name} requires lower < upper componentwise.")
    return lower, upper


def _normalize_unit_axis(
    axis: ConvertibleToArray, name: str, /
) -> tuple[Array, np.ndarray]:
    vec = _normalize_vec3(axis, name, dtype=jnp.dtype(jnp.float64))
    if isinstance(vec, jax_core.Tracer):
        raise TypeError(f"{name} must be concrete host values at construction.")
    vec_np = np.asarray(vec, dtype=np.float64)
    if not bool(np.all(np.isfinite(vec_np))):
        raise ValueError(f"{name} must be finite.")
    norm = float(np.linalg.norm(vec_np))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError(f"{name} must have positive length.")
    unit_np = vec_np / norm
    return jnp.asarray(unit_np, dtype=jnp.float64), unit_np


def _orthonormal_frame_from_z(
    z_axis_np: np.ndarray,
    reference_axis_np: np.ndarray | None = None,
    /,
) -> np.ndarray:
    """Build right-handed ``3 x 3`` basis ``[e_1, e_2, e_3]`` with ``e_3 = z_axis``."""
    e3 = z_axis_np / float(np.linalg.norm(z_axis_np))
    if reference_axis_np is None:
        # Exact identity frame when z_axis is +z.
        if (
            abs(float(e3[2]) - 1.0) <= 1.0e-15
            and float(np.hypot(e3[0], e3[1])) <= 1.0e-15
        ):
            return np.eye(3, dtype=np.float64)
        abs_e3 = np.abs(e3)
        candidate = np.zeros(3, dtype=np.float64)
        candidate[int(np.argmin(abs_e3))] = 1.0
    else:
        candidate = reference_axis_np.astype(np.float64)
    proj = candidate - float(np.dot(candidate, e3)) * e3
    proj_norm = float(np.linalg.norm(proj))
    if not math.isfinite(proj_norm) or proj_norm <= 1.0e-12:
        raise ValueError("reference_axis must not be collinear with axis.")
    e1 = proj / proj_norm
    e2 = np.cross(e3, e1)
    return np.column_stack((e1, e2, e3))


def _quaternion_to_rotation_matrix(quaternion: Array, /) -> Array:
    """Convert scalar-first quaternion ``(w, x, y, z)`` to ``SO(3)`` matrix ``(..., 3, 3)``."""
    dtype = quaternion.dtype
    norm = safe_norm(quaternion, axis=-1, keepdims=True)
    valid = norm > jnp.asarray(0.0, dtype=dtype)
    safe_norm_val = jnp.where(valid, norm, jnp.asarray(1.0, dtype=dtype))
    identity_q = jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=dtype)
    identity_q = jnp.broadcast_to(identity_q, quaternion.shape)
    q = jnp.where(valid, quaternion / safe_norm_val, identity_q)
    w = q[..., 0]
    x = q[..., 1]
    y = q[..., 2]
    z = q[..., 3]
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    entries = jnp.stack(
        (
            one - two * (y * y + z * z),
            two * (x * y - z * w),
            two * (x * z + y * w),
            two * (x * y + z * w),
            one - two * (x * x + z * z),
            two * (y * z - x * w),
            two * (x * z - y * w),
            two * (y * z + x * w),
            one - two * (x * x + y * y),
        ),
        axis=-1,
    )
    return entries.reshape(q.shape[:-1] + (_VEC3_DIM, _VEC3_DIM))


def pack_symmetric_traceless_gradient(gradient: ConvertibleToArray, /) -> Array:
    """Pack symmetric traceless ``(..., 3, 3)`` gradient into ``[B_xx, B_xy, B_xz, B_yy, B_yz]``."""
    grad = _as_real_float_array(gradient, "gradient")
    if grad.ndim < 2 or grad.shape[-2:] != (_VEC3_DIM, _VEC3_DIM):
        raise ValueError(f"gradient must have trailing shape (3, 3); got {grad.shape}.")
    return jnp.stack(
        (
            grad[..., 0, 0],
            grad[..., 0, 1],
            grad[..., 0, 2],
            grad[..., 1, 1],
            grad[..., 1, 2],
        ),
        axis=-1,
    )


def unpack_symmetric_traceless_gradient(g5: ConvertibleToArray, /) -> Array:
    """Unpack ``(..., 5)`` vector ``[B_xx, B_xy, B_xz, B_yy, B_yz]`` into ``(..., 3, 3)``."""
    packed = _as_real_float_array(g5, "g5")
    if packed.ndim < 1 or packed.shape[-1] != 5:
        raise ValueError(f"g5 must have trailing extent 5; got {packed.shape}.")
    gxx = packed[..., 0]
    gxy = packed[..., 1]
    gxz = packed[..., 2]
    gyy = packed[..., 3]
    gyz = packed[..., 4]
    gzz = -(gxx + gyy)
    entries = jnp.stack(
        (gxx, gxy, gxz, gxy, gyy, gyz, gxz, gyz, gzz),
        axis=-1,
    )
    return entries.reshape(packed.shape[:-1] + (_VEC3_DIM, _VEC3_DIM))


def _divergence_and_curl_residuals(gradient_t_per_m: Array, /) -> tuple[Array, Array]:
    """Compute ``|div B|`` and ``||curl B||_2`` from ``G[n, i, j] = dB_i / dx_j``."""
    div_b = (
        gradient_t_per_m[:, 0, 0] + gradient_t_per_m[:, 1, 1] + gradient_t_per_m[:, 2, 2]
    )
    curl_vec = jnp.stack(
        (
            gradient_t_per_m[:, 2, 1] - gradient_t_per_m[:, 1, 2],
            gradient_t_per_m[:, 0, 2] - gradient_t_per_m[:, 2, 0],
            gradient_t_per_m[:, 1, 0] - gradient_t_per_m[:, 0, 1],
        ),
        axis=-1,
    )
    return jnp.abs(div_b), safe_norm(curl_vec, axis=-1)


def compute_field_and_derivatives(
    field_fn: Callable[[Array], Array],
    positions: ConvertibleToArray,
    /,
    *,
    include_hessian: bool = False,
) -> tuple[Array, Array, Array | None, Array, Array]:
    """Evaluate analytic ``B``, ``grad B``, optional ``grad^2 B``, and Maxwell residuals.

    ``field_fn`` maps a single point ``(3,)`` to ``B(x)`` of shape ``(3,)``.
    Derivatives are computed via exact forward-mode AD (``jax.vmap(jax.jacfwd(...))``).
    """
    if not callable(field_fn):
        raise TypeError("field_fn must be callable.")
    if not isinstance(include_hessian, bool):
        raise TypeError("include_hessian must be a bool.")
    pts = _normalize_observer_positions(positions)
    field_t = jax.vmap(field_fn)(pts)
    grad_fn = jax.jacfwd(field_fn)
    gradient_t_per_m = jax.vmap(grad_fn)(pts)
    hessian_t_per_m2: Array | None = None
    if include_hessian:
        hess_fn = jax.jacfwd(grad_fn)
        hessian_t_per_m2 = jax.vmap(hess_fn)(pts)
    div_res, curl_res = _divergence_and_curl_residuals(gradient_t_per_m)
    return field_t, gradient_t_per_m, hessian_t_per_m2, div_res, curl_res


def _status_bit_mask(condition: Array, flag: MagnetostaticStatus, /) -> Array:
    return jnp.where(
        condition,
        jnp.asarray(int(flag), dtype=jnp.uint32),
        jnp.asarray(0, dtype=jnp.uint32),
    )


def _admissibility_reasons_from_status(status_bits: Array, /) -> Array:
    zero = jnp.asarray(0, dtype=jnp.uint32)
    reasons = status_bits << jnp.asarray(DOMAIN_REASON_SHIFT, dtype=jnp.uint32)
    nonfinite = (
        status_bits & jnp.asarray(int(MagnetostaticStatus.NONFINITE), dtype=jnp.uint32)
    ) != zero
    support_mask = jnp.asarray(
        int(
            MagnetostaticStatus.SINGULAR_NEAR_FIELD
            | MagnetostaticStatus.OUTSIDE_ROI
            | MagnetostaticStatus.OUTSIDE_VALIDATED_ENVELOPE
            | MagnetostaticStatus.CURL_OR_DIV_VIOLATED
        ),
        dtype=jnp.uint32,
    )
    outside_support = (status_bits & support_mask) != zero
    uncertain = (
        status_bits
        & jnp.asarray(
            int(MagnetostaticStatus.ILL_CONDITIONED_CANCELLATION), dtype=jnp.uint32
        )
    ) != zero
    reasons = reasons | jnp.where(
        nonfinite,
        jnp.asarray(int(AdmissibilityReason.NONFINITE), dtype=jnp.uint32),
        zero,
    )
    reasons = reasons | jnp.where(
        outside_support,
        jnp.asarray(int(AdmissibilityReason.OUTSIDE_SUPPORT), dtype=jnp.uint32),
        zero,
    )
    reasons = reasons | jnp.where(
        uncertain,
        jnp.asarray(int(AdmissibilityReason.UNCERTAINTY_UNRESOLVED), dtype=jnp.uint32),
        zero,
    )
    return reasons


def _build_field_sample(
    field_t: Array,
    gradient_t_per_m: Array,
    hessian_t_per_m2: Array | None,
    divergence_residual: Array,
    curl_residual: Array,
    status_bits: Array,
    margin: Array,
    provider_id: str,
    /,
    *,
    field_cancellation_ratio: Array | None = None,
    check_maxwell_residuals: bool = False,
) -> MagneticFieldSample:
    """Finalize status bits, admissibility evidence, and ``MagneticFieldSample``."""
    finite_field = jnp.all(jnp.isfinite(field_t), axis=-1)
    finite_grad = jnp.all(jnp.isfinite(gradient_t_per_m), axis=(-2, -1))
    finite_all = finite_field & finite_grad
    if hessian_t_per_m2 is not None:
        finite_all = finite_all & jnp.all(
            jnp.isfinite(hessian_t_per_m2), axis=(-3, -2, -1)
        )
    if field_cancellation_ratio is not None:
        finite_all = finite_all & jnp.isfinite(field_cancellation_ratio)
    bits = status_bits | _status_bit_mask(~finite_all, MagnetostaticStatus.NONFINITE)
    if check_maxwell_residuals:
        dtype = gradient_t_per_m.dtype
        eps = float(np.finfo(np.dtype(dtype)).eps)
        grad_scale = jnp.maximum(
            safe_norm(gradient_t_per_m.reshape((-1, 9)), axis=-1),
            jnp.asarray(1.0, dtype=dtype),
        )
        maxwell_tol = jnp.asarray(max(1.0e-5, 1.0e4 * eps), dtype=dtype) * grad_scale
        non_singular = (
            bits
            & jnp.asarray(int(MagnetostaticStatus.SINGULAR_NEAR_FIELD), dtype=jnp.uint32)
        ) == jnp.asarray(0, dtype=jnp.uint32)
        violated = (
            finite_all
            & non_singular
            & ((divergence_residual > maxwell_tol) | (curl_residual > maxwell_tol))
        )
        bits = bits | _status_bit_mask(violated, MagnetostaticStatus.CURL_OR_DIV_VIOLATED)
    reasons = _admissibility_reasons_from_status(bits)
    model_id = canonical_identifier(provider_id, "provider_id")
    evidence_id = canonical_fingerprint(
        {
            "kind": "magnetostatic-field-sample",
            "provider_id": model_id,
            "has_hessian": hessian_t_per_m2 is not None,
            "has_cancellation_ratio": field_cancellation_ratio is not None,
        }
    )
    admissibility = AdmissibilityHeader(margin, reasons, model_id, evidence_id)
    return MagneticFieldSample(
        field_t=field_t,
        gradient_t_per_m=gradient_t_per_m,
        hessian_t_per_m2=hessian_t_per_m2,
        divergence_residual=divergence_residual,
        curl_residual=curl_residual,
        field_cancellation_ratio=field_cancellation_ratio,
        status_bits=bits,
        admissibility=admissibility,
    )


def _box_margin(positions: Array, lower: Array, upper: Array, /) -> Array:
    """Signed distance to axis-aligned box interior (nonnegative inside)."""
    low_dist = positions - lower[None, :]
    high_dist = upper[None, :] - positions
    return jnp.min(jnp.minimum(low_dist, high_dist), axis=-1)


def _guard_singular_field_outputs(
    field_t: Array,
    gradient_t_per_m: Array,
    hessian_t_per_m2: Array | None,
    singular: Array,
    pts: Array,
    /,
    *,
    extra_dependencies: tuple[Array, ...] = (),
    message: str,
) -> tuple[Array, Array, Array | None]:
    """Keep primal outputs finite while poisoning derivatives on ``singular`` observers.

    Uses per-observer ``guard_derivative_validity`` with
    ``dependencies=(pts_i, extra_dependencies)`` so constant-clamped exclusion
    branches yield ``NaN`` consistently in both forward and reverse mode with
    respect to observer positions and source/magnet/coil parameters while valid
    observers keep exact derivatives.
    """

    def guard_one(val: Array, is_sing: Array, pt: Array) -> Array:
        guarded: Array = guard_derivative_validity(
            val,
            ~is_sing,
            dependencies=(pt, extra_dependencies),
            failure="status",
            message=message,
        )
        return guarded

    guarded_field = jax.vmap(guard_one)(field_t, singular, pts)
    guarded_grad = jax.vmap(guard_one)(gradient_t_per_m, singular, pts)
    guarded_hess: Array | None = None
    if hessian_t_per_m2 is not None:
        guarded_hess = jax.vmap(guard_one)(hessian_t_per_m2, singular, pts)
    return guarded_field, guarded_grad, guarded_hess


__all__ = [
    "AbstractMagneticFieldProvider",
    "MagneticActuationState",
    "MagneticBodyDim",
    "MagneticChannelDim",
    "MagneticFieldSample",
    "MagneticObserverDim",
    "MagneticSourceDim",
    "MagnetostaticStatus",
    "VACUUM_PERMEABILITY_SI",
    "compute_field_and_derivatives",
    "pack_symmetric_traceless_gradient",
    "unpack_symmetric_traceless_gradient",
]
