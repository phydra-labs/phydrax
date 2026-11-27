#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Native rolling-ball ribbon tracing, radius laws, host B-spline utilities, and G1 edge chains."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from numbers import Real
from typing import (
    assert_never,
    final,
    Literal,
    SupportsFloat,
    TypeAlias,
    TypeGuard,
)

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import Tracer
from jax.typing import ArrayLike

from ..._meshcore import cad_trace_blend_ribbon, CadModel, NativeBlendResult
from ..._strict import StrictModule
from ..._validation import positive_finite_float
from ...discretization._exact_algebraic_geometry import coefficient_endpoint, ExactScalar
from ...ein import contract
from ...meshing.providers._native_cad_bundle import cad_entity_model
from ...typing import checked, parse
from ..surface._g1_multipatch import ExtraordinaryCornerCapResult
from ._bspline_ops import (
    bspline_basis_deriv1_row as _bspline_basis_deriv1_row,
    bspline_basis_derivs,
    bspline_basis_matrix,
    bspline_basis_row as _bspline_basis_row,
    elevate_bezier_1d as _elevate_bezier,
    eval_bspline_curve_host,
    eval_bspline_surface_point_and_normal,
    eval_curve_point_and_tangent_host,
    eval_surface_patch_host,
    eval_surface_patch_jacobian_host,
    insert_knot_1d as _insert_knot_1d,
)
from ._certified_approximation import (
    CertifiedApproximationEvidence,
    CertifiedApproximationPolicy,
    CertifiedApproximationStatus,
)
from ._differentiable import _realized_bspline_basis
from ._edge_classification import brep_edge_classification, BRepEdgeClassification
from ._model import BRepEntityId, BRepModel
from ._patches import (
    AbstractCurve,
    AbstractSurfacePatch,
    BSplineCurve,
    BSplineSurfacePatch,
    CircleCurve,
    ConePatch,
    CylinderPatch,
    EllipseCurve,
    ExactLineCurve,
    LineCurve,
    PlanePatch,
    SpherePatch,
    TorusPatch,
)


BlendProfileMode: TypeAlias = Literal[
    "circular_g1",
    "quintic_g2",
    "chamfer_two_distance",
    "chamfer_distance_angle",
]
BlendRadiusLawKind: TypeAlias = Literal[
    "constant",
    "linear",
    "cubic_hermite",
    "bspline",
]
CornerBlendStrategy: TypeAlias = Literal[
    "analytic_sphere",
    "setback_biquintic_g1",
    "setback_biquintic_g2",
]
RollingBallRibbonStatus: TypeAlias = Literal[
    "certified",
    "curvature_violation",
    "self_intersecting",
    "unresolved",
    "invalid_input",
]

_PROFILE_TO_NATIVE: dict[BlendProfileMode, int] = {
    "circular_g1": 0,
    "quintic_g2": 1,
    "chamfer_two_distance": 2,
    "chamfer_distance_angle": 3,
}
_RADIUS_LAW_TO_NATIVE: dict[BlendRadiusLawKind, int] = {
    "constant": 0,
    "linear": 1,
    "cubic_hermite": 2,
    "bspline": 3,
}
_NATIVE_STATUS_MAP: dict[int, RollingBallRibbonStatus] = {
    0: "certified",
    1: "curvature_violation",
    2: "self_intersecting",
    3: "unresolved",
    4: "invalid_input",
}


def _is_real_scalar(value: object, /) -> TypeGuard[SupportsFloat]:
    """Return True for finite-convertible real scalars, excluding booleans and complex numbers."""
    if isinstance(value, (bool, np.bool_)):
        return False
    if isinstance(value, (Real, np.number, Decimal)):
        return not isinstance(value, (complex, np.complexfloating))
    return False


def _smooth_max_float(a: float, b: float, tau: float, /) -> float:
    """C^inf smooth upper approximation of max(a, b) with zero kink at a == b."""
    return 0.5 * (a + b + math.hypot(a - b, tau))


def _smooth_min_float(a: float, b: float, tau: float, /) -> float:
    """C^inf smooth lower approximation of min(a, b) with zero kink at a == b."""
    return 0.5 * (a + b - math.hypot(a - b, tau))


def _smooth_max_jax(a: Array, b: Array, tau: Array, /) -> Array:
    """Pure-JAX C^inf smooth upper approximation of max(a, b) matching _smooth_max_float."""
    diff = a - b
    return 0.5 * (a + b + jnp.sqrt(diff * diff + tau * tau))


def _smooth_min_jax(a: Array, b: Array, tau: Array, /) -> Array:
    """Pure-JAX C^inf smooth lower approximation of min(a, b) matching _smooth_min_float."""
    diff = a - b
    return 0.5 * (a + b - jnp.sqrt(diff * diff + tau * tau))


def _real_scalar_array(value: ArrayLike, name: str, *, positive: bool) -> Array:
    arr = jnp.asarray(value)
    if jnp.issubdtype(arr.dtype, jnp.complexfloating):
        raise TypeError(f"{name} must be real-valued.")
    scalar = arr.astype(jnp.float64).reshape(())
    if not isinstance(scalar, Tracer):
        host = float(np.asarray(scalar, dtype=np.float64))
        if not math.isfinite(host):
            raise ValueError(f"{name} must be finite; got {host!r}.")
        if positive and not (host > 0.0):
            raise ValueError(f"{name} must be strictly positive; got {host!r}.")
    return scalar


def _real_vector_array(
    value: ArrayLike | Sequence[float], name: str, *, positive: bool
) -> Array:
    arr = jnp.asarray(value)
    if jnp.issubdtype(arr.dtype, jnp.complexfloating):
        raise TypeError(f"{name} must be real-valued.")
    vec = arr.astype(jnp.float64).reshape((-1,))
    if not isinstance(vec, Tracer):
        host = np.asarray(vec, dtype=np.float64)
        if not np.all(np.isfinite(host)):
            raise ValueError(f"{name} must contain finite values.")
        if positive and not np.all(host > 0.0):
            raise ValueError(f"{name} must contain strictly positive values.")
    return vec


@final
class BlendRadiusLaw(StrictModule):
    """Immutable, JAX-differentiable radius law R(s) over normalized s in [0, 1]."""

    kind: BlendRadiusLawKind = eqx.field(static=True)
    r0: Array
    r1: Array
    dr0: Array
    dr1: Array
    degree: int = eqx.field(static=True)
    knots: tuple[float, ...] = eqx.field(static=True)
    control_values: Array

    def __init__(
        self,
        *,
        kind: BlendRadiusLawKind,
        r0: ArrayLike = 0.0,
        r1: ArrayLike = 0.0,
        dr0: ArrayLike = 0.0,
        dr1: ArrayLike = 0.0,
        degree: int = 3,
        knots: Sequence[float] | ArrayLike = (),
        control_values: ArrayLike | Sequence[float] = (),
    ) -> None:
        parsed_kind = parse(kind, BlendRadiusLawKind, "radius_law.kind")
        if isinstance(degree, bool) or not isinstance(degree, int):
            raise TypeError("radius_law.degree must be an integer.")
        knots_arr = np.asarray(knots, dtype=np.float64).reshape((-1,))
        if knots_arr.size and (
            not np.all(np.isfinite(knots_arr)) or np.any(np.diff(knots_arr) < 0.0)
        ):
            raise ValueError("radius_law.knots must be finite and nondecreasing.")
        knots_tuple = tuple(float(k) for k in knots_arr.tolist())
        match parsed_kind:
            case "constant":
                r0_arr = _real_scalar_array(r0, "radius_law.r0", positive=True)
                r1_arr = r0_arr
                dr0_arr = jnp.asarray(0.0, dtype=jnp.float64)
                dr1_arr = jnp.asarray(0.0, dtype=jnp.float64)
                ctrl_arr = jnp.empty((0,), dtype=jnp.float64)
            case "linear":
                r0_arr = _real_scalar_array(r0, "radius_law.r0", positive=True)
                r1_arr = _real_scalar_array(r1, "radius_law.r1", positive=True)
                dr0_arr = jnp.asarray(0.0, dtype=jnp.float64)
                dr1_arr = jnp.asarray(0.0, dtype=jnp.float64)
                ctrl_arr = jnp.empty((0,), dtype=jnp.float64)
            case "cubic_hermite":
                r0_arr = _real_scalar_array(r0, "radius_law.r0", positive=True)
                r1_arr = _real_scalar_array(r1, "radius_law.r1", positive=True)
                dr0_arr = _real_scalar_array(dr0, "radius_law.dr0", positive=False)
                dr1_arr = _real_scalar_array(dr1, "radius_law.dr1", positive=False)
                ctrl_arr = jnp.empty((0,), dtype=jnp.float64)
            case "bspline":
                if degree < 1 or degree > 9:
                    raise ValueError(
                        f"radius_law.degree must lie in [1, 9]; got {degree}."
                    )
                ctrl_arr = _real_vector_array(
                    control_values, "radius_law.control_values", positive=True
                )
                n_ctrl = ctrl_arr.shape[0]
                if n_ctrl <= degree:
                    raise ValueError(
                        "radius_law.control_values count must exceed degree."
                    )
                if len(knots_tuple) != n_ctrl + degree + 1:
                    raise ValueError(
                        "radius_law.knots length must equal len(control_values) + degree + 1."
                    )
                if not (knots_tuple[n_ctrl] > knots_tuple[degree]):
                    raise ValueError(
                        "radius_law.knots must span a strictly positive domain."
                    )
                r0_arr = ctrl_arr[0]
                r1_arr = ctrl_arr[-1]
                dr0_arr = jnp.asarray(0.0, dtype=jnp.float64)
                dr1_arr = jnp.asarray(0.0, dtype=jnp.float64)
            case unreachable:
                assert_never(unreachable)
        self.kind = parsed_kind
        self.r0 = r0_arr
        self.r1 = r1_arr
        self.dr0 = dr0_arr
        self.dr1 = dr1_arr
        self.degree = degree
        self.knots = knots_tuple
        self.control_values = ctrl_arr

    @classmethod
    def constant(cls, r: ArrayLike, /) -> BlendRadiusLaw:
        """Construct a constant positive radius law."""
        return cls(kind="constant", r0=r)

    @classmethod
    def linear(cls, r0: ArrayLike, r1: ArrayLike, /) -> BlendRadiusLaw:
        """Construct a linear radius law interpolating r0 at s=0 to r1 at s=1."""
        return cls(kind="linear", r0=r0, r1=r1)

    @classmethod
    def cubic_hermite(
        cls,
        r0: ArrayLike,
        r1: ArrayLike,
        dr0: ArrayLike = 0.0,
        dr1: ArrayLike = 0.0,
        /,
    ) -> BlendRadiusLaw:
        """Construct a cubic Hermite radius law with end values and slopes."""
        return cls(kind="cubic_hermite", r0=r0, r1=r1, dr0=dr0, dr1=dr1)

    @classmethod
    def bspline(
        cls,
        degree: int,
        knots: Sequence[float] | ArrayLike,
        control_values: ArrayLike | Sequence[float],
        /,
    ) -> BlendRadiusLaw:
        """Construct a positive B-spline radius law over normalized s in [0, 1]."""
        return cls(
            kind="bspline",
            degree=degree,
            knots=knots,
            control_values=control_values,
        )

    def _eval_scalar(self, s: Array, /) -> Array:
        match self.kind:
            case "constant":
                return self.r0
            case "linear":
                return self.r0 + (self.r1 - self.r0) * s
            case "cubic_hermite":
                a0 = self.r0
                a1 = self.dr0
                a2 = 3.0 * (self.r1 - self.r0) - 2.0 * self.dr0 - self.dr1
                a3 = 2.0 * (self.r0 - self.r1) + self.dr0 + self.dr1
                return ((a3 * s + a2) * s + a1) * s + a0
            case "bspline":
                n_ctrl = self.control_values.shape[0]
                knots_arr = jnp.asarray(self.knots, dtype=jnp.float64)
                k_lo = knots_arr[self.degree]
                k_hi = knots_arr[n_ctrl]
                t_raw = k_lo + s * (k_hi - k_lo)
                t = jnp.where(t_raw < k_lo, k_lo, jnp.where(t_raw > k_hi, k_hi, t_raw))
                basis = _realized_bspline_basis(knots_arr, self.degree, n_ctrl, t)
                return jnp.sum(basis * self.control_values)
            case unreachable:
                assert_never(unreachable)

    def _deriv_scalar(self, s: Array, /) -> Array:
        match self.kind:
            case "constant":
                return jnp.zeros_like(self.r0)
            case "linear":
                return self.r1 - self.r0
            case "cubic_hermite":
                a1 = self.dr0
                a2 = 3.0 * (self.r1 - self.r0) - 2.0 * self.dr0 - self.dr1
                a3 = 2.0 * (self.r0 - self.r1) + self.dr0 + self.dr1
                return (3.0 * a3 * s + 2.0 * a2) * s + a1
            case "bspline":
                # Exact analytical B-spline derivative (Piegl & Tiller Eq. 3.4):
                # dR/dt(t) = sum_{i=0}^{n-2} N_{i, p-1}(t) * p * (c_{i+1} - c_i) / (u_{i+p+1} - u_{i+1})
                # Avoids jax.grad(jnp.clip) which halves derivatives at exact endpoints s=0, 1.
                p = self.degree
                n_ctrl = self.control_values.shape[0]
                knots_arr = jnp.asarray(self.knots, dtype=jnp.float64)
                k_lo = knots_arr[p]
                k_hi = knots_arr[n_ctrl]
                span = k_hi - k_lo
                t_raw = k_lo + s * span
                t = jnp.where(t_raw < k_lo, k_lo, jnp.where(t_raw > k_hi, k_hi, t_raw))
                denom = knots_arr[p + 1 : n_ctrl + p] - knots_arr[1:n_ctrl]
                safe_denom = jnp.where(denom > 0.0, denom, 1.0)
                q_ctrl = jnp.where(
                    denom > 0.0,
                    float(p)
                    * (self.control_values[1:] - self.control_values[:-1])
                    / safe_denom,
                    0.0,
                )
                basis_deriv = _realized_bspline_basis(
                    knots_arr[1:-1], p - 1, n_ctrl - 1, t
                )
                return span * jnp.sum(basis_deriv * q_ctrl)
            case unreachable:
                assert_never(unreachable)

    def evaluate(self, s: ArrayLike, /) -> Array:
        """Evaluate R(s) differentiably for scalar or array normalized parameters."""
        values = jnp.asarray(s, dtype=jnp.float64)
        if values.ndim == 0:
            return self._eval_scalar(values)
        flat = values.reshape((-1,))
        out = jax.vmap(self._eval_scalar)(flat)
        return out.reshape(values.shape)

    def derivative(self, s: ArrayLike, /) -> Array:
        """Evaluate dR/ds differentiably for scalar or array normalized parameters."""
        values = jnp.asarray(s, dtype=jnp.float64)
        if values.ndim == 0:
            return self._deriv_scalar(values)
        flat = values.reshape((-1,))
        return jax.vmap(self._deriv_scalar)(flat).reshape(values.shape)

    def reversed(self, /) -> BlendRadiusLaw:
        """Return the law reparameterized by s -> 1 - s."""
        match self.kind:
            case "constant":
                return self
            case "linear":
                return BlendRadiusLaw.linear(self.r1, self.r0)
            case "cubic_hermite":
                return BlendRadiusLaw.cubic_hermite(
                    self.r1, self.r0, -self.dr1, -self.dr0
                )
            case "bspline":
                k_lo = self.knots[self.degree]
                k_hi = self.knots[self.control_values.shape[0]]
                rev_knots = tuple(k_lo + k_hi - k for k in reversed(self.knots))
                return BlendRadiusLaw.bspline(
                    self.degree, rev_knots, self.control_values[::-1]
                )
            case unreachable:
                assert_never(unreachable)

    def subinterval(self, s0: float, s1: float, /) -> BlendRadiusLaw:
        """Return the law restricted to [s0, s1] and reparameterized to [0, 1]."""
        if not (0.0 <= s0 < s1 <= 1.0):
            raise ValueError(f"subinterval requires 0 <= s0 < s1 <= 1; got ({s0}, {s1}).")
        span = s1 - s0
        match self.kind:
            case "constant":
                return self
            case "linear":
                return BlendRadiusLaw.linear(self.evaluate(s0), self.evaluate(s1))
            case "cubic_hermite":
                return BlendRadiusLaw.cubic_hermite(
                    self.evaluate(s0),
                    self.evaluate(s1),
                    span * self.derivative(s0),
                    span * self.derivative(s1),
                )
            case "bspline":
                knots_np = np.asarray(self.knots, dtype=np.float64)
                ctrl_np = np.asarray(self.control_values, dtype=np.float64).reshape(
                    (-1, 1)
                )
                k_lo = float(knots_np[self.degree])
                k_hi = float(knots_np[ctrl_np.shape[0]])
                t0 = k_lo + s0 * (k_hi - k_lo)
                t1 = k_lo + s1 * (k_hi - k_lo)
                sub_ctrl, sub_knots = _extract_bspline_curve_subinterval_raw(
                    ctrl_np, knots_np, self.degree, t0, t1
                )
                norm_knots = (sub_knots - t0) / (t1 - t0)
                norm_knots[: self.degree + 1] = 0.0
                norm_knots[-(self.degree + 1) :] = 1.0
                return BlendRadiusLaw.bspline(
                    self.degree, norm_knots.tolist(), sub_ctrl[:, 0]
                )
            case unreachable:
                assert_never(unreachable)

    def extend_linear(self, pad_lo: float, pad_hi: float, /) -> BlendRadiusLaw:
        """Extend the radius law to [-pad_lo, 1 + pad_hi] mapped onto [0, 1]."""
        if pad_lo < 0.0 or pad_hi < 0.0:
            raise ValueError("Extension pads must be nonnegative.")
        if pad_lo == 0.0 and pad_hi == 0.0:
            return self
        total = 1.0 + pad_lo + pad_hi
        match self.kind:
            case "constant":
                return self
            case "linear":
                r0_v = float(np.asarray(self.r0, dtype=np.float64))
                r1_v = float(np.asarray(self.r1, dtype=np.float64))
                slope = r1_v - r0_v
                new_r0 = max(1.0e-6, r0_v - pad_lo * slope)
                new_r1 = max(1.0e-6, r1_v + pad_hi * slope)
                return BlendRadiusLaw.linear(new_r0, new_r1)
            case "cubic_hermite":
                # Sample extended polynomial + linear clamping outside [0, 1] as cubic B-spline.
                m = 17
                us = np.linspace(0.0, 1.0, m, dtype=np.float64)
                vals = np.empty((m,), dtype=np.float64)
                r0_v = float(np.asarray(self.evaluate(0.0), dtype=np.float64))
                r1_v = float(np.asarray(self.evaluate(1.0), dtype=np.float64))
                d0_v = float(np.asarray(self.derivative(0.0), dtype=np.float64))
                d1_v = float(np.asarray(self.derivative(1.0), dtype=np.float64))
                for idx, u in enumerate(us):
                    s_orig = -pad_lo + float(u) * total
                    if s_orig < 0.0:
                        vals[idx] = max(1.0e-6, r0_v + s_orig * d0_v)
                    elif s_orig > 1.0:
                        vals[idx] = max(1.0e-6, r1_v + (s_orig - 1.0) * d1_v)
                    else:
                        vals[idx] = float(
                            np.asarray(self.evaluate(s_orig), dtype=np.float64)
                        )
                ctrl, knots = _fit_cubic_bspline_1d(us, vals[:, None])
                return BlendRadiusLaw.bspline(
                    3, knots.tolist(), np.maximum(ctrl[:, 0], 1.0e-6)
                )
            case "bspline":
                m = max(17, self.control_values.shape[0] + 6)
                us = np.linspace(0.0, 1.0, m, dtype=np.float64)
                vals = np.empty((m,), dtype=np.float64)
                r0_v = float(np.asarray(self.evaluate(0.0), dtype=np.float64))
                r1_v = float(np.asarray(self.evaluate(1.0), dtype=np.float64))
                d0_v = float(np.asarray(self.derivative(0.0), dtype=np.float64))
                d1_v = float(np.asarray(self.derivative(1.0), dtype=np.float64))
                for idx, u in enumerate(us):
                    s_orig = -pad_lo + float(u) * total
                    if s_orig < 0.0:
                        vals[idx] = max(1.0e-6, r0_v + s_orig * d0_v)
                    elif s_orig > 1.0:
                        vals[idx] = max(1.0e-6, r1_v + (s_orig - 1.0) * d1_v)
                    else:
                        vals[idx] = float(
                            np.asarray(self.evaluate(s_orig), dtype=np.float64)
                        )
                ctrl, knots = _fit_cubic_bspline_1d(us, vals[:, None])
                return BlendRadiusLaw.bspline(
                    3, knots.tolist(), np.maximum(ctrl[:, 0], 1.0e-6)
                )
            case unreachable:
                assert_never(unreachable)


@final
class RollingBallRibbonResult(StrictModule):
    """Result of tracing and continuously certifying a single blend ribbon."""

    status: RollingBallRibbonStatus = eqx.field(static=True)
    reason: str = eqx.field(static=True)
    surface: BSplineSurfacePatch | None
    rail1_curve: BSplineCurve | None
    rail1_pcurve: BSplineCurve | None
    rail2_curve: BSplineCurve | None
    rail2_pcurve: BSplineCurve | None
    spine_curve: BSplineCurve | None
    evidence: CertifiedApproximationEvidence | None = eqx.field(static=True)
    max_radius_curvature_product: float = eqx.field(static=True)
    minimum_jacobian_lower_bound: float = eqx.field(static=True)
    failure_s: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        status: RollingBallRibbonStatus,
        reason: str,
        surface: BSplineSurfacePatch | None = None,
        rail1_curve: BSplineCurve | None = None,
        rail1_pcurve: BSplineCurve | None = None,
        rail2_curve: BSplineCurve | None = None,
        rail2_pcurve: BSplineCurve | None = None,
        spine_curve: BSplineCurve | None = None,
        evidence: CertifiedApproximationEvidence | None = None,
        max_radius_curvature_product: float = 0.0,
        minimum_jacobian_lower_bound: float = 0.0,
        failure_s: float = 0.0,
    ) -> None:
        self.status = parse(status, RollingBallRibbonStatus, "ribbon.status")
        self.reason = str(reason)
        self.surface = surface
        self.rail1_curve = rail1_curve
        self.rail1_pcurve = rail1_pcurve
        self.rail2_curve = rail2_curve
        self.rail2_pcurve = rail2_pcurve
        self.spine_curve = spine_curve
        self.evidence = evidence
        self.max_radius_curvature_product = float(max_radius_curvature_product)
        self.minimum_jacobian_lower_bound = float(minimum_jacobian_lower_bound)
        self.failure_s = float(failure_s)


def _ribbon_refusal(
    *,
    status: RollingBallRibbonStatus,
    reason: str,
    policy: CertifiedApproximationPolicy,
    evidence_status: CertifiedApproximationStatus = "refused",
    position_bound: float = 0.0,
    angular_bound: float = 0.0,
    curvature_bound: float | None = None,
    min_jac_lb: float = 0.0,
    max_rk: float = 0.0,
    failure_s: float = 0.0,
) -> RollingBallRibbonResult:
    ev = CertifiedApproximationEvidence(
        status=evidence_status,
        operation="trace_certified_blend_ribbon",
        source_revisions=(),
        target_revision="",
        policy_id=policy.policy_id,
        position_bound=position_bound if math.isfinite(position_bound) else 1.0e30,
        angular_bound=angular_bound if math.isfinite(angular_bound) else math.pi,
        curvature_bound=curvature_bound
        if curvature_bound is None or math.isfinite(curvature_bound)
        else 1.0e30,
        minimum_jacobian_lower_bound=max(0.0, min_jac_lb)
        if math.isfinite(min_jac_lb)
        else 0.0,
        regularity_certified=False,
        non_self_intersection_certified=False,
        differentiable_fixed_topology=False,
        reason=reason,
    )
    return RollingBallRibbonResult(
        status=status,
        reason=reason,
        evidence=ev,
        max_radius_curvature_product=max_rk,
        minimum_jacobian_lower_bound=max(0.0, min_jac_lb),
        failure_s=failure_s,
    )


def _native_result_to_patches(
    native: NativeBlendResult, /
) -> tuple[
    BSplineSurfacePatch,
    BSplineCurve,
    BSplineCurve,
    BSplineCurve,
    BSplineCurve,
    BSplineCurve,
]:
    surface = BSplineSurfacePatch(
        native.control_points,
        native.weights,
        native.u_knots,
        native.v_knots,
        native.u_degree,
        native.v_degree,
    )
    w1 = np.ones((native.rail1_ctrl_3d.shape[0],), dtype=np.float64)
    w2 = np.ones((native.rail2_ctrl_3d.shape[0],), dtype=np.float64)
    ws = np.ones((native.spine_ctrl_3d.shape[0],), dtype=np.float64)
    rail1_curve = BSplineCurve(
        native.rail1_ctrl_3d, w1, native.rail1_knots, native.rail1_degree
    )
    rail1_pcurve = BSplineCurve(
        native.rail1_ctrl_uv, w1, native.rail1_knots, native.rail1_degree
    )
    rail2_curve = BSplineCurve(
        native.rail2_ctrl_3d, w2, native.rail2_knots, native.rail2_degree
    )
    rail2_pcurve = BSplineCurve(
        native.rail2_ctrl_uv, w2, native.rail2_knots, native.rail2_degree
    )
    spine_curve = BSplineCurve(
        native.spine_ctrl_3d, ws, native.spine_knots, native.spine_degree
    )
    return surface, rail1_curve, rail1_pcurve, rail2_curve, rail2_pcurve, spine_curve


def _primitive_exact_coeffs(
    entity: object, numeric: np.ndarray, /
) -> tuple[ExactScalar, ...] | None:
    """Exact real-bank scalar sequence for loose primitive CAD entities."""
    if isinstance(entity, BSplineCurve):
        return (
            *entity.exact_knots,
            *(val for pt in entity.exact_control_points for val in pt),
            *entity.exact_weights,
        )
    if isinstance(entity, BSplineSurfacePatch):
        return (
            *entity.exact_u_knots,
            *entity.exact_v_knots,
            *(val for row in entity.exact_control_points for pt in row for val in pt),
            *(val for row in entity.exact_weights for val in row),
        )
    if isinstance(entity, CylinderPatch):
        return (
            *entity.origin_exact,
            *entity.first_axis_exact,
            *entity.second_axis_exact,
            *entity.axis_exact,
            entity.radius_exact,
        )
    if isinstance(entity, TorusPatch):
        return (
            *entity.center_exact,
            *entity.first_axis_exact,
            *entity.second_axis_exact,
            *entity.axis_exact,
            entity.major_radius_exact,
            entity.minor_radius_exact,
        )
    if isinstance(entity, LineCurve):
        return (*entity.origin_exact, *entity.direction_exact)
    if isinstance(entity, ExactLineCurve):
        return (*entity.first_exact, *entity.last_exact)
    if isinstance(entity, CircleCurve):
        return (
            *entity.center_exact,
            *entity.first_axis_exact,
            *entity.second_axis_exact,
            entity.radius_exact,
        )
    if isinstance(entity, EllipseCurve):
        return (
            *entity.center_exact,
            *entity.first_axis_exact,
            *entity.second_axis_exact,
            entity.first_radius_exact,
            entity.second_radius_exact,
        )
    if type(entity) in (PlanePatch, SpherePatch, ConePatch):
        return tuple(Fraction.from_float(float(v)) for v in numeric)
    return None


def _entity_model_coeff_bounds(
    cad_model: CadModel,
    surfaces: tuple[AbstractSurfacePatch, ...],
    curves: tuple[AbstractCurve, ...],
    /,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute exact outward coefficient enclosures for a loose cad_entity_model when available."""
    reals = cad_model.node_reals
    offsets = cad_model.node_real_offsets
    if reals.size == 0 or offsets.size == 0:
        return None
    lower = reals.copy()
    upper = reals.copy()
    pairs: list[tuple[int, object]] = [
        (int(cad_model.surface_nodes[idx]), surf) for idx, surf in enumerate(surfaces)
    ]
    pairs.extend((int(cad_model.curve_nodes[idx]), crv) for idx, crv in enumerate(curves))
    assigned_nodes: set[int] = set()
    for node_idx, entity in pairs:
        if node_idx < 0 or node_idx in assigned_nodes:
            continue
        assigned_nodes.add(node_idx)
        first = int(offsets[node_idx])
        last = int(offsets[node_idx + 1])
        exact = _primitive_exact_coeffs(entity, reals[first:last])
        if exact is None or len(exact) != last - first:
            return None
        for off, val in enumerate(exact):
            lower[first + off] = coefficient_endpoint(val, upper=False, saturate=True)
            upper[first + off] = coefficient_endpoint(val, upper=True, saturate=True)
    if len(assigned_nodes) != cad_model.node_kinds.shape[0]:
        return None
    return lower, upper


def _count_knot_spans(knots: ArrayLike, degree: int, /) -> int:
    kn = np.asarray(knots, dtype=np.float64)
    n_ctrl = kn.shape[0] - degree - 1
    active = kn[degree : n_ctrl + 1]
    if active.size < 2:
        return 0
    return int(np.sum(np.diff(active) > 1.0e-14))


def _check_policy_patch_limits(
    patches: Sequence[BSplineSurfacePatch],
    policy: CertifiedApproximationPolicy,
    /,
) -> str | None:
    for patch in patches:
        if patch.u_degree > policy.max_degree or patch.v_degree > policy.max_degree:
            return (
                f"Synthesized patch degree ({patch.u_degree}, {patch.v_degree}) "
                f"exceeds policy.max_degree={policy.max_degree}."
            )
        u_spans = _count_knot_spans(patch.u_knots, patch.u_degree)
        v_spans = _count_knot_spans(patch.v_knots, patch.v_degree)
        if u_spans > policy.max_spans or v_spans > policy.max_spans:
            return (
                f"Synthesized patch span counts ({u_spans}, {v_spans}) "
                f"exceed policy.max_spans={policy.max_spans}."
            )
    return None


def _check_evidence_policy(
    evidence: CertifiedApproximationEvidence,
    policy: CertifiedApproximationPolicy,
    patches: Sequence[BSplineSurfacePatch],
    /,
) -> tuple[bool, str]:
    if not evidence.within_policy(policy):
        return False, "Certified bounds exceeded CertifiedApproximationPolicy."
    if policy.required_continuity == "G2" and evidence.curvature_bound is None:
        return (
            False,
            "Policy requires G2 continuity, but no certified G2 curvature bound was produced.",
        )
    limit_err = _check_policy_patch_limits(patches, policy)
    if limit_err is not None:
        return False, limit_err
    return True, ""


def _trace_native_blend_ribbon(
    surf1: AbstractSurfacePatch,
    surf2: AbstractSurfacePatch,
    edge_curve: AbstractCurve | None,
    edge_range: tuple[float, float],
    *,
    domain1: tuple[tuple[float, float], tuple[float, float]],
    domain2: tuple[tuple[float, float], tuple[float, float]],
    radius_law: BlendRadiusLaw | None,
    profile: BlendProfileMode,
    chamfer_d1: float,
    chamfer_d2: float,
    chamfer_angle: float,
    sign1: int,
    sign2: int,
    seed_uv1_start: tuple[float, float] | None,
    seed_uv2_start: tuple[float, float] | None,
    seed_uv1_end: tuple[float, float] | None,
    seed_uv2_end: tuple[float, float] | None,
    min_samples: int,
    max_samples: int,
    position_tolerance: float,
    angular_tolerance: float,
    curvature_safety_factor: float,
    prebuilt_cad: tuple[CadModel, int, int, int, np.ndarray, np.ndarray] | None = None,
) -> NativeBlendResult:
    if prebuilt_cad is not None:
        cad_model, s1_node, s2_node, e_node, coeff_lo, coeff_hi = prebuilt_cad
    else:
        curves_tuple = () if edge_curve is None else (edge_curve,)
        cad_model = cad_entity_model((surf1, surf2), curves_tuple, ())
        s1_node = int(cad_model.surface_nodes[0])
        s2_node = int(cad_model.surface_nodes[1])
        e_node = -1 if edge_curve is None else int(cad_model.curve_nodes[0])
        cbounds = _entity_model_coeff_bounds(cad_model, (surf1, surf2), curves_tuple)
        coeff_lo = None if cbounds is None else cbounds[0]
        coeff_hi = None if cbounds is None else cbounds[1]

    law_kind_id = 0
    r0_v = 0.0
    r1_v = 0.0
    dr0_v = 0.0
    dr1_v = 0.0
    r_deg = 3
    r_knots: np.ndarray | None = None
    r_ctrl: np.ndarray | None = None
    if radius_law is not None:
        law_kind_id = _RADIUS_LAW_TO_NATIVE[radius_law.kind]
        r0_v = float(np.asarray(radius_law.r0, dtype=np.float64))
        r1_v = float(np.asarray(radius_law.r1, dtype=np.float64))
        dr0_v = float(np.asarray(radius_law.dr0, dtype=np.float64))
        dr1_v = float(np.asarray(radius_law.dr1, dtype=np.float64))
        r_deg = radius_law.degree
        if radius_law.kind == "bspline":
            r_knots = np.asarray(radius_law.knots, dtype=np.float64)
            r_ctrl = np.asarray(radius_law.control_values, dtype=np.float64)

    return cad_trace_blend_ribbon(
        cad_model,
        s1_node,
        s2_node,
        edge_node=e_node,
        edge_t0=float(edge_range[0]),
        edge_t1=float(edge_range[1]),
        domain1_lo=(float(domain1[0][0]), float(domain1[0][1])),
        domain1_hi=(float(domain1[1][0]), float(domain1[1][1])),
        domain2_lo=(float(domain2[0][0]), float(domain2[0][1])),
        domain2_hi=(float(domain2[1][0]), float(domain2[1][1])),
        seed_uv1_start=seed_uv1_start,
        seed_uv2_start=seed_uv2_start,
        seed_uv1_end=seed_uv1_end,
        seed_uv2_end=seed_uv2_end,
        profile_kind=_PROFILE_TO_NATIVE[profile],
        radius_law_kind=law_kind_id,
        r0=r0_v,
        r1=r1_v,
        dr0=dr0_v,
        dr1=dr1_v,
        radius_degree=r_deg,
        radius_knots=r_knots,
        radius_ctrl_values=r_ctrl,
        chamfer_d1=float(chamfer_d1),
        chamfer_d2=float(chamfer_d2),
        chamfer_angle=float(chamfer_angle),
        sign1=int(sign1),
        sign2=int(sign2),
        min_samples=int(min_samples),
        max_samples=int(max_samples),
        position_tolerance=float(position_tolerance),
        angular_tolerance=float(angular_tolerance),
        curvature_safety_factor=float(curvature_safety_factor),
        coeff_lo=coeff_lo,
        coeff_hi=coeff_hi,
    )


@checked
def trace_certified_blend_ribbon(
    surf1: AbstractSurfacePatch,
    surf2: AbstractSurfacePatch,
    edge_curve: AbstractCurve | None,
    edge_range: tuple[float, float],
    /,
    *,
    domain1: tuple[tuple[float, float], tuple[float, float]],
    domain2: tuple[tuple[float, float], tuple[float, float]],
    radius_law: BlendRadiusLaw | None = None,
    profile: BlendProfileMode = "circular_g1",
    chamfer_d1: float = 0.0,
    chamfer_d2: float = 0.0,
    chamfer_angle: float = 0.0,
    sign1: int = 1,
    sign2: int = 1,
    seed_uv1_start: tuple[float, float] | None = None,
    seed_uv2_start: tuple[float, float] | None = None,
    seed_uv1_end: tuple[float, float] | None = None,
    seed_uv2_end: tuple[float, float] | None = None,
    min_samples: int = 17,
    max_samples: int | None = None,
    curvature_safety_factor: float = 0.99,
    approximation_policy: CertifiedApproximationPolicy,
) -> RollingBallRibbonResult:
    """Trace and continuously certify one rolling-ball, G2, or chamfer blend ribbon."""
    parsed_profile = parse(profile, BlendProfileMode, "profile")
    if approximation_policy.mode != "certified_bounded":
        return _ribbon_refusal(
            status="invalid_input",
            reason="trace_certified_blend_ribbon requires CertifiedApproximationPolicy(mode='certified_bounded').",
            policy=approximation_policy,
            evidence_status="refused",
        )
    is_chamfer = parsed_profile in ("chamfer_two_distance", "chamfer_distance_angle")
    if not is_chamfer and radius_law is None:
        return _ribbon_refusal(
            status="invalid_input",
            reason="Rolling-ball ribbon requires a positive BlendRadiusLaw.",
            policy=approximation_policy,
            evidence_status="refused",
        )
    policy_max_samples = max(4, min(1025, approximation_policy.max_spans + 3))
    resolved_max = (
        min(129, policy_max_samples)
        if max_samples is None
        else min(max_samples, policy_max_samples)
    )
    resolved_min = max(4, min(min_samples, resolved_max))
    native = _trace_native_blend_ribbon(
        surf1,
        surf2,
        edge_curve,
        edge_range,
        domain1=domain1,
        domain2=domain2,
        radius_law=radius_law,
        profile=parsed_profile,
        chamfer_d1=chamfer_d1,
        chamfer_d2=chamfer_d2,
        chamfer_angle=chamfer_angle,
        sign1=sign1,
        sign2=sign2,
        seed_uv1_start=seed_uv1_start,
        seed_uv2_start=seed_uv2_start,
        seed_uv1_end=seed_uv1_end,
        seed_uv2_end=seed_uv2_end,
        min_samples=resolved_min,
        max_samples=resolved_max,
        position_tolerance=approximation_policy.position_tolerance,
        angular_tolerance=approximation_policy.angular_tolerance,
        curvature_safety_factor=curvature_safety_factor,
    )
    status = _NATIVE_STATUS_MAP.get(native.status, "unresolved")
    curv_bound: float | None = (
        native.certified_g2_curvature_bound if parsed_profile == "quintic_g2" else None
    )
    if status != "certified":
        ev_status: CertifiedApproximationStatus = (
            "refused"
            if status in ("curvature_violation", "invalid_input")
            else "unresolved"
        )
        return _ribbon_refusal(
            status=status,
            reason=native.reason or f"Native blend tracing returned {status}.",
            policy=approximation_policy,
            evidence_status=ev_status,
            position_bound=native.certified_position_bound,
            angular_bound=native.certified_g1_angle_bound,
            curvature_bound=curv_bound,
            min_jac_lb=native.minimum_jacobian_lower_bound,
            max_rk=native.max_radius_curvature_product,
            failure_s=native.failure_s,
        )
    if not native.non_self_intersection_certified or (
        approximation_policy.require_regularity_proof and not native.regularity_certified
    ):
        return _ribbon_refusal(
            status="self_intersecting",
            reason="Ribbon failed regularity or non-self-intersection certification.",
            policy=approximation_policy,
            evidence_status="unresolved",
            position_bound=native.certified_position_bound,
            angular_bound=native.certified_g1_angle_bound,
            curvature_bound=curv_bound,
            min_jac_lb=native.minimum_jacobian_lower_bound,
            max_rk=native.max_radius_curvature_product,
            failure_s=native.failure_s,
        )
    evidence = CertifiedApproximationEvidence(
        status="certified",
        operation="trace_certified_blend_ribbon",
        source_revisions=(),
        target_revision="",
        policy_id=approximation_policy.policy_id,
        position_bound=native.certified_position_bound,
        angular_bound=native.certified_g1_angle_bound,
        curvature_bound=curv_bound,
        minimum_jacobian_lower_bound=native.minimum_jacobian_lower_bound,
        regularity_certified=native.regularity_certified,
        non_self_intersection_certified=native.non_self_intersection_certified,
        differentiable_fixed_topology=True,
        reason="",
    )
    surface, rail1_c, rail1_p, rail2_c, rail2_p, spine_c = _native_result_to_patches(
        native
    )
    policy_ok, policy_reason = _check_evidence_policy(
        evidence, approximation_policy, (surface,)
    )
    if not policy_ok:
        return _ribbon_refusal(
            status="unresolved",
            reason=policy_reason,
            policy=approximation_policy,
            evidence_status="unresolved",
            position_bound=native.certified_position_bound,
            angular_bound=native.certified_g1_angle_bound,
            curvature_bound=curv_bound,
            min_jac_lb=native.minimum_jacobian_lower_bound,
            max_rk=native.max_radius_curvature_product,
            failure_s=native.failure_s,
        )
    return RollingBallRibbonResult(
        status="certified",
        reason="",
        surface=surface,
        rail1_curve=rail1_c,
        rail1_pcurve=rail1_p,
        rail2_curve=rail2_c,
        rail2_pcurve=rail2_p,
        spine_curve=spine_c,
        evidence=evidence,
        max_radius_curvature_product=native.max_radius_curvature_product,
        minimum_jacobian_lower_bound=native.minimum_jacobian_lower_bound,
        failure_s=0.0,
    )


def _eval_bspline_curve_host(
    ctrl: np.ndarray, weights: np.ndarray, knots: np.ndarray, degree: int, t: float
) -> tuple[np.ndarray, np.ndarray]:
    n = ctrl.shape[0]
    b0, b1 = _bspline_basis_deriv1_row(knots, degree, n, t)
    wb0 = b0 * weights
    wb1 = b1 * weights
    denom = float(np.sum(wb0))
    d_denom = float(np.sum(wb1))
    numer = wb0 @ ctrl
    d_numer = wb1 @ ctrl
    pt = numer / denom
    dpt = (d_numer - d_denom * pt) / denom
    return pt, dpt


def _clamp_insert_knot(
    homo: np.ndarray, knots: np.ndarray, degree: int, t_val: float
) -> tuple[np.ndarray, np.ndarray]:
    mult = int(np.sum(np.abs(knots - t_val) <= 1.0e-14))
    need = max(0, degree + 1 - mult)
    cur_h, cur_k = homo, knots
    for _ in range(need):
        cur_h, cur_k = _insert_knot_1d(cur_h, cur_k, degree, t_val)
    return cur_h, cur_k


def _extract_bspline_curve_subinterval_raw(
    ctrl: np.ndarray,
    knots: np.ndarray,
    degree: int,
    t0: float,
    t1: float,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact sub-curve control points & knots on [t0, t1] (unweighted or rational)."""
    w = (
        np.ones((ctrl.shape[0],), dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    homo = np.concatenate((ctrl * w[:, None], w[:, None]), axis=-1)
    h1, k1 = _clamp_insert_knot(homo, knots, degree, t0)
    h2, k2 = _clamp_insert_knot(h1, k1, degree, t1)
    i0 = int(np.searchsorted(k2, t0 - 1.0e-14, side="left"))
    i1_end = int(np.searchsorted(k2, t1 + 1.0e-14, side="right"))
    sub_knots = k2[i0:i1_end].copy()
    sub_knots[: degree + 1] = t0
    sub_knots[-(degree + 1) :] = t1
    n_sub = sub_knots.shape[0] - degree - 1
    sub_homo = h2[i0 : i0 + n_sub]
    sub_w = sub_homo[:, -1]
    sub_ctrl = sub_homo[:, :-1] / sub_w[:, None]
    if weights is None:
        return sub_ctrl, sub_knots
    return np.concatenate((sub_ctrl, sub_w[:, None]), axis=-1), sub_knots


def _extract_bspline_curve_subinterval(
    curve: BSplineCurve, t0: float, t1: float, /, *, normalize: bool = True
) -> BSplineCurve:
    ctrl = np.asarray(curve.control_points, dtype=np.float64)
    w = np.asarray(curve.weights, dtype=np.float64)
    knots = np.asarray(curve.knots, dtype=np.float64)
    raw, sub_knots = _extract_bspline_curve_subinterval_raw(
        ctrl, knots, curve.degree, t0, t1, weights=w
    )
    sub_ctrl = raw[:, :-1]
    sub_w = raw[:, -1]
    if normalize:
        sub_knots = (sub_knots - t0) / (t1 - t0)
        sub_knots[: curve.degree + 1] = 0.0
        sub_knots[-(curve.degree + 1) :] = 1.0
    return BSplineCurve(sub_ctrl, sub_w, sub_knots, curve.degree)


def _extract_bspline_v_subsurface(
    patch: BSplineSurfacePatch, v0: float, v1: float, /, *, normalize: bool = True
) -> BSplineSurfacePatch:
    """Exact de Boor v-subsurface extraction on [v0, v1]."""
    ctrl = np.asarray(patch.control_points, dtype=np.float64)
    w = np.asarray(patch.weights, dtype=np.float64)
    u_knots = np.asarray(patch.u_knots, dtype=np.float64)
    v_knots = np.asarray(patch.v_knots, dtype=np.float64)
    # Swap axes so v is axis 0: (nv, nu, 4)
    homo = np.concatenate((ctrl * w[:, :, None], w[:, :, None]), axis=-1)
    homo_v = np.swapaxes(homo, 0, 1)
    h1, k1 = _clamp_insert_knot(homo_v, v_knots, patch.v_degree, v0)
    h2, k2 = _clamp_insert_knot(h1, k1, patch.v_degree, v1)
    i0 = int(np.searchsorted(k2, v0 - 1.0e-14, side="left"))
    i1_end = int(np.searchsorted(k2, v1 + 1.0e-14, side="right"))
    sub_vk = k2[i0:i1_end].copy()
    sub_vk[: patch.v_degree + 1] = v0
    sub_vk[-(patch.v_degree + 1) :] = v1
    nv_sub = sub_vk.shape[0] - patch.v_degree - 1
    sub_homo = np.swapaxes(h2[i0 : i0 + nv_sub], 0, 1)
    sub_w = sub_homo[:, :, -1]
    sub_ctrl = sub_homo[:, :, :-1] / sub_w[:, :, None]
    if normalize:
        sub_vk = (sub_vk - v0) / (v1 - v0)
        sub_vk[: patch.v_degree + 1] = 0.0
        sub_vk[-(patch.v_degree + 1) :] = 1.0
    return BSplineSurfacePatch(
        sub_ctrl, sub_w, u_knots, sub_vk, patch.u_degree, patch.v_degree
    )


def _reverse_bspline_curve(curve: BSplineCurve, /) -> BSplineCurve:
    knots = np.asarray(curve.knots, dtype=np.float64)
    lo = float(knots[curve.degree])
    hi = float(knots[curve.control_points.shape[0]])
    rev_knots = lo + hi - knots[::-1]
    return BSplineCurve(
        np.asarray(curve.control_points, dtype=np.float64)[::-1],
        np.asarray(curve.weights, dtype=np.float64)[::-1],
        rev_knots,
        curve.degree,
    )


def _fit_cubic_bspline_1d(
    params: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Global clamped cubic B-spline interpolation matching cad_blend.cpp knots."""
    m = params.shape[0]
    deg = min(3, m - 1)
    knots = np.zeros((m + deg + 1,), dtype=np.float64)
    knots[: deg + 1] = params[0]
    for j in range(1, m - deg):
        knots[j + deg] = float(np.mean(params[j : j + deg]))
    knots[m:] = params[-1]
    mat = bspline_basis_matrix(knots, deg, m, params)
    ctrl = np.linalg.solve(mat, values)
    return ctrl, knots


def _split_bezier_half(ctrl: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
    """Exact de Casteljau split of a polynomial Bezier curve at parameter 0.5."""
    deg = ctrl.shape[0] - 1
    left = np.empty_like(ctrl)
    right = np.empty_like(ctrl)
    work = ctrl.copy()
    left[0] = work[0]
    right[deg] = work[deg]
    for r in range(1, deg + 1):
        work[: deg + 1 - r] = 0.5 * (work[: deg + 1 - r] + work[1 : deg + 2 - r])
        left[r] = work[0]
        right[deg - r] = work[deg - r]
    return left, right


def _rational_quadratic_arc_to_quartic(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, w1: float, /
) -> tuple[np.ndarray, float]:
    """Convert any rational quadratic Bezier arc (p0, p1, p2; weights 1, w1, 1) — circular,
    elliptic, or oblique — to a G1-exact degree-4 polynomial Bezier curve and return
    (controls (5, 3), max_geometric_error).
    """
    d1 = p1 - p0
    d2 = p2 - p1
    len1 = float(np.linalg.norm(d1))
    len2 = float(np.linalg.norm(d2))
    if not (math.isfinite(w1) and math.isfinite(len1) and math.isfinite(len2)):
        return np.zeros((5, 3), dtype=np.float64), float("inf")
    if w1 <= 1.0e-6:
        # Near-semicircular or degenerate negative/zero weight: refuse straight-line replacement.
        lin = np.stack([p0 + (i / 4.0) * (p2 - p0) for i in range(5)], axis=0)
        return lin, float("inf")
    if len1 <= 1.0e-14 or len2 <= 1.0e-14:
        lin = np.stack([p0 + (i / 4.0) * (p2 - p0) for i in range(5)], axis=0)
        mid_rq = (p0 + 2.0 * w1 * p1 + p2) / (2.0 + 2.0 * w1)
        mid_lin = 0.5 * (p0 + p2)
        return lin, float(np.linalg.norm(mid_rq - mid_lin))
    if w1 >= 1.0 - 1.0e-12:
        # Exact polynomial quadratic elevated to degree 4 (not a straight line.)
        quad = np.stack((p0, p1, p2), axis=0)
        elev = _elevate_bezier(quad, 4)
        # Measure rational deviation when w1 != 1 exactly
        mid_rq = (p0 + 2.0 * w1 * p1 + p2) / (2.0 + 2.0 * w1)
        mid_q = 0.25 * p0 + 0.5 * p1 + 0.25 * p2
        return elev, float(np.linalg.norm(mid_rq - mid_q))

    def eval_rq_and_deriv(v: float) -> tuple[np.ndarray, np.ndarray]:
        om = 1.0 - v
        b0 = om * om
        b1 = 2.0 * v * om * w1
        b2 = v * v
        denom = b0 + b1 + b2
        num_p = b0 * p0 + b1 * p1 + b2 * p2
        pt = num_p / denom
        db0 = -2.0 * om
        db1 = 2.0 * w1 * (1.0 - 2.0 * v)
        db2 = 2.0 * v
        dden = db0 + db1 + db2
        dnum = db0 * p0 + db1 * p1 + db2 * p2
        dpt = (dnum - dden * pt) / denom
        return pt, dpt

    def closest_rq_point_and_tangent(
        q_pt: np.ndarray, v_init: float
    ) -> tuple[np.ndarray, np.ndarray]:
        v = float(np.clip(v_init, 0.0, 1.0))
        for _ in range(5):
            r_v, dr_v = eval_rq_and_deriv(v)
            denom = float(np.dot(dr_v, dr_v))
            if denom <= 1.0e-28:
                break
            v = float(np.clip(v - float(np.dot(r_v - q_pt, dr_v)) / denom, 0.0, 1.0))
        return eval_rq_and_deriv(v)

    # Exact endpoints Q0 = p0, Q4 = p2, exact G1 tangents Q1 = p0 + a0*(p1 - p0),
    # Q3 = p2 + a1*(p1 - p2), and free apex weight Q2 = p_mid + c*(p1 - p_mid) (3 DOF).
    p_mid = 0.5 * (p0 + p2)
    v_bis = p1 - p_mid
    a0 = 0.5 * w1
    a1 = 0.5 * w1
    mid_arc = (p0 + 2.0 * w1 * p1 + p2) / (2.0 + 2.0 * w1)
    bis_sq = float(np.dot(v_bis, v_bis))
    c_val = float(
        np.dot(
            (
                (16.0 / 6.0) * mid_arc
                - (5.0 / 6.0) * (p0 + p2)
                - (4.0 / 6.0) * (a0 * (p1 - p0) + a1 * (p1 - p2))
            )
            - p_mid,
            v_bis,
        )
    ) / max(1.0e-28, bis_sq)
    ts_fit = np.linspace(0.08, 0.92, 13, dtype=np.float64)
    for _ in range(8):
        ctrl_cur = np.stack(
            (
                p0,
                p0 + a0 * (p1 - p0),
                p_mid + c_val * v_bis,
                p2 + a1 * (p1 - p2),
                p2,
            ),
            axis=0,
        )
        h_mat = np.zeros((3, 3), dtype=np.float64)
        rhs = np.zeros((3,), dtype=np.float64)
        for t in ts_fit:
            u = float(t)
            om = 1.0 - u
            c0 = om**4
            c1 = 4.0 * (om**3) * u
            c2 = 6.0 * (om**2) * (u**2)
            c3 = 4.0 * om * (u**3)
            c4 = u**4
            q_u = (
                c0 * ctrl_cur[0]
                + c1 * ctrl_cur[1]
                + c2 * ctrl_cur[2]
                + c3 * ctrl_cur[3]
                + c4 * ctrl_cur[4]
            )
            r_near, dr_near = closest_rq_point_and_tangent(q_u, u)
            res = r_near - q_u
            jac = np.stack((c1 * (p1 - p0), c3 * (p1 - p2), c2 * v_bis), axis=1)
            dr_norm = float(np.linalg.norm(dr_near))
            if dr_norm > 1.0e-14:
                t_hat = dr_near / dr_norm
                # Point-to-curve projection: remove tangential motion along R'(v*).
                jac_perp = jac - t_hat[:, None] * (t_hat[None, :] @ jac)
                res_perp = res - float(np.dot(t_hat, res)) * t_hat
            else:
                jac_perp = jac
                res_perp = res
            h_mat += jac_perp.T @ jac_perp
            rhs += jac_perp.T @ res_perp
        h_mat += 1.0e-16 * np.eye(3, dtype=np.float64)
        step = np.linalg.solve(h_mat, rhs)
        a0 = float(np.clip(a0 + float(step[0]), 1.0e-4, 0.99))
        a1 = float(np.clip(a1 + float(step[1]), 1.0e-4, 0.99))
        c_val = float(np.clip(c_val + float(step[2]), -0.5, 2.0))
        if float(np.linalg.norm(step)) <= 1.0e-12:
            break

    ctrl3 = np.stack(
        (
            p0,
            p0 + a0 * (p1 - p0),
            p_mid + c_val * v_bis,
            p2 + a1 * (p1 - p2),
            p2,
        ),
        axis=0,
    )
    # Measure true geometric closest-point deviation against exact rational quadratic R(v)
    us = np.linspace(0.0, 1.0, 41, dtype=np.float64)
    max_err = 0.0
    for t in us:
        u = float(t)
        om = 1.0 - u
        b4 = np.asarray(
            [math.comb(4, i) * (u**i) * (om ** (4 - i)) for i in range(5)],
            dtype=np.float64,
        )
        q_u = b4 @ ctrl3
        r_near, _ = closest_rq_point_and_tangent(q_u, u)
        max_err = max(max_err, float(np.linalg.norm(q_u - r_near)))
    return ctrl3, max_err


def _convert_ribbon_to_quartic_cross_section(
    patch: BSplineSurfacePatch, /
) -> tuple[BSplineSurfacePatch, float]:
    """Convert a rational degree-(2, q) circular ribbon to polynomial degree-(4, q)
    preserving exact rail control points (u=0, u=1) and exact G1 rail tangents.
    """
    if patch.u_degree != 2:
        return patch, 0.0
    ctrl = np.asarray(patch.control_points, dtype=np.float64)
    weights = np.asarray(patch.weights, dtype=np.float64)
    v_knots = np.asarray(patch.v_knots, dtype=np.float64)
    v_deg = patch.v_degree
    nv = ctrl.shape[1]
    # Sample at Greville abscissae along v so collocation matrix is well-conditioned
    greville = np.asarray(
        [float(np.mean(v_knots[j + 1 : j + 1 + v_deg])) for j in range(nv)],
        dtype=np.float64,
    )
    greville[0] = float(v_knots[v_deg])
    greville[-1] = float(v_knots[nv])
    mat_v = np.stack(
        [_bspline_basis_row(v_knots, v_deg, nv, float(s)) for s in greville], axis=0
    )
    # Evaluate rational u-cross-section (p0, p1, p2, w1) at each Greville station
    w_eval = mat_v @ weights.T  # (nv, 3)
    hw_eval = contract("ij,ujc->iuc", mat_v, ctrl * weights[:, :, None])  # (nv, 3, 3)
    p_eval = hw_eval / w_eval[:, :, None]
    quartic_stations = np.empty((nv, 5, 3), dtype=np.float64)
    max_err = 0.0
    for j in range(nv):
        w_denom = float(w_eval[j, 0] * w_eval[j, 2])
        if w_denom <= 0.0:
            return patch, float("inf")
        q_ctrl, err = _rational_quadratic_arc_to_quartic(
            p_eval[j, 0],
            p_eval[j, 1],
            p_eval[j, 2],
            float(w_eval[j, 1] / math.sqrt(w_denom)),
        )
        if not math.isfinite(err):
            return patch, float("inf")
        quartic_stations[j] = q_ctrl
        max_err = max(max_err, err)
    new_ctrl = np.empty((5, nv, 3), dtype=np.float64)
    # Preserve rail 0 and rail 1 control points bit-identically.
    new_ctrl[0] = ctrl[0]
    new_ctrl[4] = ctrl[2]
    for ui in (1, 2, 3):
        new_ctrl[ui] = np.linalg.solve(mat_v, quartic_stations[:, ui, :])
    u_knots = np.asarray((0.0,) * 5 + (1.0,) * 5, dtype=np.float64)
    new_weights = np.ones((5, nv), dtype=np.float64)
    return BSplineSurfacePatch(new_ctrl, new_weights, u_knots, v_knots, 4, v_deg), max_err


def _quintic_conic_barycentric(w1: float, /) -> tuple[float, float, float, float]:
    """Compute exact G2 symmetric quintic barycentric weights ``(alpha1, lam0, lam1, lam2)``
    for any rational quadratic conic ``(P0, P1, P2; 1, w1, 1)`` with ``0 < w1 <= 1``."""
    if w1 >= 1.0 - 1.0e-12:
        return 0.4, 0.3, 0.6, 0.1
    c = w1
    s = math.sqrt(max(0.0, 1.0 - c * c))
    phi = math.acos(c)
    a = 0.4 * phi
    for _ in range(10):
        u2 = (1.6 * (1.0 - c) + 1.25 * c * a * a) / s - 0.5 * a
        du2 = (2.5 * c * a) / s - 0.5
        q1x = c + a * s
        q1y = -s + a * c
        q2x = c + u2 * s - 1.25 * a * a * c
        q2y = -s + u2 * c + 1.25 * a * a * s
        dq2x = du2 * s - 2.5 * a * c
        dq2y = du2 * c + 2.5 * a * s
        qx = (244.0 * c + 420.0 * q1x + 360.0 * q2x) / 1024.0
        dqx = (420.0 * s + 360.0 * dq2x) / 1024.0
        qy = (-242.0 * s + 390.0 * q1y + 180.0 * q2y) / 1024.0
        dqy = (390.0 * c + 180.0 * dq2y) / 1024.0
        f_val = qx * qx + qy * qy - 1.0
        df_val = 2.0 * (qx * dqx + qy * dqy)
        if abs(df_val) <= 1.0e-20:
            break
        da = f_val / df_val
        a -= da
        if abs(da) <= 1.0e-15:
            break
    u2 = (1.6 * (1.0 - c) + 1.25 * c * a * a) / s - 0.5 * a
    q2x = c + u2 * s - 1.25 * a * a * c
    q2y = -s + u2 * c + 1.25 * a * a * s
    alpha1 = (a * c) / s
    lam1 = (c * (q2x - c)) / (s * s)
    y_rat = q2y / s
    lam0 = 0.5 * (1.0 - lam1 - y_rat)
    lam2 = 0.5 * (1.0 - lam1 + y_rat)
    return alpha1, lam0, lam1, lam2


def _rational_quadratic_arc_to_quintic(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, w1: float, /
) -> tuple[np.ndarray, float]:
    """Convert rational quadratic conic ``(p0, p1, p2; 1, w1, 1)`` to an affine-invariant
    exact-G2 polynomial quintic Bezier curve (error ~2.2e-9 * R at 82 deg, ~5.5e-9 * R at 90 deg)."""
    if not math.isfinite(w1) or w1 <= 1.0e-6:
        return np.zeros((6, 3), dtype=np.float64), float("inf")
    alpha1, lam0, lam1, lam2 = _quintic_conic_barycentric(w1)
    ctrl5 = np.stack(
        (
            p0,
            p0 + alpha1 * (p1 - p0),
            lam0 * p0 + lam1 * p1 + lam2 * p2,
            lam2 * p0 + lam1 * p1 + lam0 * p2,
            p2 + alpha1 * (p1 - p2),
            p2,
        ),
        axis=0,
    )
    if not np.all(np.isfinite(ctrl5)):
        return np.zeros((6, 3), dtype=np.float64), float("inf")
    return ctrl5, 0.0


def _convert_ribbon_to_quintic_cross_section(
    patch: BSplineSurfacePatch, /
) -> tuple[BSplineSurfacePatch, float]:
    """Convert a rational degree-(2, q) circular ribbon to polynomial degree-(5, q)
    preserving exact rail control points (u=0, u=1) and exact G2 rail contact."""
    if patch.u_degree != 2:
        return patch, 0.0
    ctrl = np.asarray(patch.control_points, dtype=np.float64)
    weights = np.asarray(patch.weights, dtype=np.float64)
    v_knots = np.asarray(patch.v_knots, dtype=np.float64)
    v_deg = patch.v_degree
    nv = ctrl.shape[1]
    greville = np.asarray(
        [float(np.mean(v_knots[j + 1 : j + 1 + v_deg])) for j in range(nv)],
        dtype=np.float64,
    )
    greville[0] = float(v_knots[v_deg])
    greville[-1] = float(v_knots[nv])
    mat_v = np.stack(
        [_bspline_basis_row(v_knots, v_deg, nv, float(s)) for s in greville], axis=0
    )
    w_eval = mat_v @ weights.T  # (nv, 3)
    hw_eval = contract("ij,ujc->iuc", mat_v, ctrl * weights[:, :, None])  # (nv, 3, 3)
    p_eval = hw_eval / w_eval[:, :, None]
    quintic_stations = np.empty((nv, 6, 3), dtype=np.float64)
    for j in range(nv):
        w_denom = float(w_eval[j, 0] * w_eval[j, 2])
        if w_denom <= 0.0:
            return patch, float("inf")
        q_ctrl, err = _rational_quadratic_arc_to_quintic(
            p_eval[j, 0],
            p_eval[j, 1],
            p_eval[j, 2],
            float(w_eval[j, 1] / math.sqrt(w_denom)),
        )
        if not math.isfinite(err):
            return patch, float("inf")
        quintic_stations[j] = q_ctrl
    new_ctrl = np.empty((6, nv, 3), dtype=np.float64)
    new_ctrl[0] = ctrl[0]
    new_ctrl[5] = ctrl[2]
    for ui in (1, 2, 3, 4):
        new_ctrl[ui] = np.linalg.solve(mat_v, quintic_stations[:, ui, :])
    u_knots = np.asarray((0.0,) * 6 + (1.0,) * 6, dtype=np.float64)
    new_weights = np.ones((6, nv), dtype=np.float64)
    return BSplineSurfacePatch(new_ctrl, new_weights, u_knots, v_knots, 5, v_deg), 0.0


# ---------------------------------------------------------------------------
# Continuous whole-domain 2D Bernstein/interval surface recertification
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Surface & curve evaluation helpers on host
# ---------------------------------------------------------------------------


def _surface_point_and_normal(
    patch: AbstractSurfacePatch, uv: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(patch, BSplineSurfacePatch):
        return eval_bspline_surface_point_and_normal(patch, uv)
    uv_arr = np.asarray(uv, dtype=np.float64).reshape((1, 2))
    pt = eval_surface_patch_host(patch, uv_arr)[0]
    jac = eval_surface_patch_jacobian_host(patch, uv_arr)[0]
    du = jac[:, 0]
    dv = jac[:, 1]
    cross = np.cross(du, dv)
    norm = float(np.linalg.norm(cross))
    unit_n = (
        cross / norm if norm > 1.0e-15 else np.asarray((0.0, 0.0, 0.0), dtype=np.float64)
    )
    return pt, du, dv, unit_n


def _curve_point_and_tangent(
    curve: AbstractCurve, t: float, /
) -> tuple[np.ndarray, np.ndarray]:
    return eval_curve_point_and_tangent_host(curve, t)


def _plane_uv(patch: PlanePatch, point: np.ndarray, /) -> np.ndarray:
    origin = np.asarray(patch.origin, dtype=np.float64)
    e1 = np.asarray(patch.first_axis, dtype=np.float64)
    e2 = np.asarray(patch.second_axis, dtype=np.float64)
    diff = point - origin
    return np.asarray(
        (
            float(np.dot(diff, e1) / np.dot(e1, e1)),
            float(np.dot(diff, e2) / np.dot(e2, e2)),
        ),
        dtype=np.float64,
    )


def _plane_unit_normal(patch: PlanePatch, orient: int, /) -> np.ndarray:
    e1 = np.asarray(patch.first_axis, dtype=np.float64)
    e2 = np.asarray(patch.second_axis, dtype=np.float64)
    n = np.cross(e1, e2)
    return (float(orient) / float(np.linalg.norm(n))) * n


def _project_point_to_patch(
    patch: AbstractSurfacePatch,
    point: np.ndarray,
    bounds: np.ndarray,
    hint: np.ndarray | None = None,
    /,
) -> np.ndarray:
    if isinstance(patch, PlanePatch):
        return _plane_uv(patch, point)
    lo = np.asarray(bounds[0], dtype=np.float64)
    hi = np.asarray(bounds[1], dtype=np.float64)
    candidates: list[np.ndarray] = []
    if hint is not None:
        candidates.append(np.clip(np.asarray(hint, dtype=np.float64), lo, hi))
    for fu in (0.0, 0.25, 0.5, 0.75, 1.0):
        for fv in (0.0, 0.25, 0.5, 0.75, 1.0):
            candidates.append(lo + np.asarray((fu, fv), dtype=np.float64) * (hi - lo))
    best_uv = candidates[0]
    best_d2 = float("inf")
    for seed in candidates:
        uv = seed.copy()
        for _ in range(20):
            pt, du, dv, _ = _surface_point_and_normal(patch, uv)
            diff = pt - point
            d2 = float(np.dot(diff, diff))
            if d2 < best_d2:
                best_d2 = d2
                best_uv = uv.copy()
            if d2 <= 1.0e-26:
                return best_uv
            g0 = float(np.dot(diff, du))
            g1 = float(np.dot(diff, dv))
            a00 = float(np.dot(du, du))
            a01 = float(np.dot(du, dv))
            a11 = float(np.dot(dv, dv))
            det = a00 * a11 - a01 * a01
            if abs(det) <= 1.0e-28:
                break
            step_u = (a11 * g0 - a01 * g1) / det
            step_v = (a00 * g1 - a01 * g0) / det
            cand = np.clip(uv - np.asarray((step_u, step_v), dtype=np.float64), lo, hi)
            if float(np.linalg.norm(cand - uv)) <= 1.0e-14:
                uv = cand
                break
            uv = cand
        pt, _, _, _ = _surface_point_and_normal(patch, uv)
        d2 = float(np.sum((pt - point) ** 2))
        if d2 < best_d2:
            best_d2 = d2
            best_uv = uv.copy()
        if best_d2 <= 1.0e-24:
            return best_uv
    return best_uv


def _intersect_2d_bsplines(
    c1: BSplineCurve,
    c2: BSplineCurve,
    s1_hint: float = 0.25,
    s2_hint: float = 0.25,
    /,
) -> tuple[float, float, np.ndarray] | None:
    """Solve c1(s1) == c2(s2) in 2D parameter space by damped Newton + grid search."""
    ctrl1 = np.asarray(c1.control_points, dtype=np.float64)
    w1 = np.asarray(c1.weights, dtype=np.float64)
    k1 = np.asarray(c1.knots, dtype=np.float64)
    ctrl2 = np.asarray(c2.control_points, dtype=np.float64)
    w2 = np.asarray(c2.weights, dtype=np.float64)
    k2 = np.asarray(c2.knots, dtype=np.float64)
    d1, d2 = c1.degree, c2.degree
    lo1, hi1 = float(k1[d1]), float(k1[ctrl1.shape[0]])
    lo2, hi2 = float(k2[d2]), float(k2[ctrl2.shape[0]])

    def try_newton(s1_0: float, s2_0: float) -> tuple[float, float, np.ndarray, float]:
        s1 = float(np.clip(s1_0, lo1, hi1))
        s2 = float(np.clip(s2_0, lo2, hi2))
        for _ in range(30):
            p1, dp1 = _eval_bspline_curve_host(ctrl1, w1, k1, d1, s1)
            p2, dp2 = _eval_bspline_curve_host(ctrl2, w2, k2, d2, s2)
            diff = p1 - p2
            err = float(np.linalg.norm(diff))
            if err <= 1.0e-13:
                return s1, s2, 0.5 * (p1 + p2), err
            det = float(dp1[0] * (-dp2[1]) - (-dp2[0]) * dp1[1])
            if abs(det) <= 1.0e-24:
                break
            ds1 = ((-dp2[1]) * diff[0] - (-dp2[0]) * diff[1]) / det
            ds2 = (dp1[0] * diff[1] - dp1[1] * diff[0]) / det
            alpha = 1.0
            moved = False
            for _ in range(10):
                t1 = float(np.clip(s1 - alpha * ds1, lo1, hi1))
                t2 = float(np.clip(s2 - alpha * ds2, lo2, hi2))
                q1, _ = _eval_bspline_curve_host(ctrl1, w1, k1, d1, t1)
                q2, _ = _eval_bspline_curve_host(ctrl2, w2, k2, d2, t2)
                if (
                    float(np.linalg.norm(q1 - q2)) < err
                    or abs(t1 - s1) + abs(t2 - s2) < 1.0e-14
                ):
                    s1, s2 = t1, t2
                    moved = True
                    break
                alpha *= 0.5
            if not moved:
                break
        p1, _ = _eval_bspline_curve_host(ctrl1, w1, k1, d1, s1)
        p2, _ = _eval_bspline_curve_host(ctrl2, w2, k2, d2, s2)
        return s1, s2, 0.5 * (p1 + p2), float(np.linalg.norm(p1 - p2))

    best = try_newton(s1_hint, s2_hint)
    if best[3] <= 1.0e-11:
        return best[0], best[1], best[2]
    # Coarse grid search for best seed
    g1 = np.linspace(lo1, hi1, 13, dtype=np.float64)
    g2 = np.linspace(lo2, hi2, 13, dtype=np.float64)
    p1s = np.stack([_eval_bspline_curve_host(ctrl1, w1, k1, d1, float(s))[0] for s in g1])
    p2s = np.stack([_eval_bspline_curve_host(ctrl2, w2, k2, d2, float(s))[0] for s in g2])
    dists = np.linalg.norm(p1s[:, None, :] - p2s[None, :, :], axis=-1)
    idx = np.unravel_index(int(np.argmin(dists)), dists.shape)
    cand = try_newton(float(g1[idx[0]]), float(g2[idx[1]]))
    if cand[3] < best[3]:
        best = cand
    if best[3] <= 1.0e-9:
        return best[0], best[1], best[2]
    return None


# ---------------------------------------------------------------------------
# Smooth G1 tangent chain propagation & edge classification
# ---------------------------------------------------------------------------


def _edge_face_coedge_pair(
    model: BRepModel, edge_index: int, /
) -> tuple[tuple[int, int, int], tuple[int, int, int]] | None:
    """Return ((f0, coedge0, eff_sense0), (f1, coedge1, eff_sense1)) for a 2-face edge.

    ``eff_sense = coedge_sense * orientation[face]`` is the traversal sense along the
    face's outward-CCW boundary (face interior on the left).
    """
    geometry = model.geometry
    orient = np.asarray(model.orientation, dtype=np.float64)
    found: list[tuple[int, int, int]] = []
    for face, loops in enumerate(geometry.face_loops):
        face_orient = int(orient[face])
        for loop in loops:
            for coedge in loop:
                if geometry.coedge_edges[coedge] == edge_index:
                    eff = int(geometry.coedge_senses[coedge]) * face_orient
                    found.append((face, coedge, eff))
    if len(found) != 2 or found[0][0] == found[1][0]:
        return None
    # Order so found[0] has eff_sense == +1 (f_left) and found[1] has eff_sense == -1 (f_right)
    if found[0][2] == 1 and found[1][2] == -1:
        return found[0], found[1]
    if found[0][2] == -1 and found[1][2] == 1:
        return found[1], found[0]
    return None


def _model_has_multispan_bspline(model: BRepModel, /) -> bool:
    """Return True if any curve/pcurve/patch has interior knots that cause exact Fraction blowup."""
    for patch in model.patches:
        if isinstance(patch, BSplineSurfacePatch):
            if patch.u_knots.shape[0] > 2 * (patch.u_degree + 1) or patch.v_knots.shape[
                0
            ] > 2 * (patch.v_degree + 1):
                return True
    for curve in model.geometry.curves:
        if isinstance(curve, BSplineCurve) and curve.knots.shape[0] > 2 * (
            curve.degree + 1
        ):
            return True
    for pcurve in model.geometry.pcurves:
        if isinstance(pcurve, BSplineCurve) and pcurve.knots.shape[0] > 2 * (
            pcurve.degree + 1
        ):
            return True
    return False


def _precompute_edge_classifications(
    model: BRepModel, /
) -> tuple[BRepEdgeClassification, ...] | None:
    """Compute exact whole-edge classifications once per model when exact-tractable."""
    if _model_has_multispan_bspline(model):
        return None
    try:
        return brep_edge_classification(model, model.geometry)
    except ValueError:
        return None


def _classify_edge_convexity(
    model: BRepModel,
    edge_index: int,
    f_left: int,
    ce_left: int,
    f_right: int,
    ce_right: int,
    /,
    *,
    edge_classifications: Sequence[BRepEdgeClassification] | None = None,
) -> Literal["convex", "concave", "tangent", "sign_change", "unresolved"]:
    """Classify whole-edge convexity using certified ``brep_edge_classification`` when exact-tractable."""
    records = (
        edge_classifications
        if edge_classifications is not None
        else _precompute_edge_classifications(model)
    )
    if records is not None:
        record = records[edge_index]
        if record.status in ("convex", "concave", "sign_change"):
            return record.status
        sign_enc = np.asarray(record.sign_enclosure, dtype=np.float64)
        if sign_enc.shape == (2,) and np.all(np.isfinite(sign_enc)):
            if float(sign_enc[0]) > 0.0:
                return "convex"
            if float(sign_enc[1]) < 0.0:
                return "concave"

    geometry = model.geometry
    orient = np.asarray(model.orientation, dtype=np.float64)
    curve = geometry.curves[geometry.edge_curves[edge_index]]
    t0, t1 = (
        float(v) for v in np.asarray(geometry.edge_ranges[edge_index], dtype=np.float64)
    )
    pc_l = geometry.pcurves[ce_left]
    pc_r = geometry.pcurves[ce_right]
    p_l = model.patches[f_left]
    p_r = model.patches[f_right]
    o_l = float(orient[f_left])
    o_r = float(orient[f_right])
    signs: list[int] = []
    for frac in np.linspace(0.0, 1.0, 33, dtype=np.float64):
        t = t0 + float(frac) * (t1 - t0)
        _, tang = _curve_point_and_tangent(curve, t)
        t_norm = float(np.linalg.norm(tang))
        if t_norm <= 1.0e-14:
            continue
        t_unit = tang / t_norm
        uv_l, _ = eval_curve_point_and_tangent_host(pc_l, t)
        uv_r, _ = eval_curve_point_and_tangent_host(pc_r, t)
        _, _, _, n_l_raw = _surface_point_and_normal(p_l, uv_l)
        _, _, _, n_r_raw = _surface_point_and_normal(p_r, uv_r)
        n_l = o_l * n_l_raw
        n_r = o_r * n_r_raw
        inward_l = np.cross(n_l, t_unit)
        val = float(np.dot(n_r, inward_l))
        if abs(val) <= 1.0e-5:
            signs.append(0)
        elif val < 0.0:
            signs.append(1)  # convex
        else:
            signs.append(-1)  # concave
    if not signs or all(s == 0 for s in signs):
        return "tangent"
    nonzero = {s for s in signs if s != 0}
    if len(nonzero) > 1:
        return "sign_change"
    return "convex" if next(iter(nonzero)) == 1 else "concave"


def _edge_endpoint_normals_and_tangent(
    model: BRepModel, edge_index: int, vertex_index: int, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return (outward_tangent_away_from_v, n_out_face_a, n_out_face_b) at vertex."""
    pair = _edge_face_coedge_pair(model, edge_index)
    if pair is None:
        return None
    (f_l, ce_l, _), (f_r, ce_r, _) = pair
    g = model.geometry
    v0, v1 = g.edge_vertices[edge_index]
    t0, t1 = (float(v) for v in np.asarray(g.edge_ranges[edge_index], dtype=np.float64))
    if vertex_index == v0:
        t = t0
        t_sign = 1.0
    elif vertex_index == v1:
        t = t1
        t_sign = -1.0
    else:
        return None
    curve = g.curves[g.edge_curves[edge_index]]
    _, dt = _curve_point_and_tangent(curve, t)
    dnorm = float(np.linalg.norm(dt))
    if dnorm <= 1.0e-14:
        return None
    t_out = (t_sign / dnorm) * dt
    orient = np.asarray(model.orientation, dtype=np.float64)
    uv_l, _ = eval_curve_point_and_tangent_host(g.pcurves[ce_l], t)
    uv_r, _ = eval_curve_point_and_tangent_host(g.pcurves[ce_r], t)
    _, _, _, nl = _surface_point_and_normal(model.patches[f_l], uv_l)
    _, _, _, nr = _surface_point_and_normal(model.patches[f_r], uv_r)
    return t_out, float(orient[f_l]) * nl, float(orient[f_r]) * nr


def _edges_are_g1_smooth_at_vertex(
    model: BRepModel,
    edge_a: int,
    edge_b: int,
    vertex: int,
    angular_tolerance: float,
    /,
) -> bool:
    """Return True if edge_a and edge_b meet G1-tangentially with matching face normals."""
    info_a = _edge_endpoint_normals_and_tangent(model, edge_a, vertex)
    info_b = _edge_endpoint_normals_and_tangent(model, edge_b, vertex)
    if info_a is None or info_b is None:
        return False
    ta, na1, na2 = info_a
    tb, nb1, nb2 = info_b
    # Opposite outward tangents at shared vertex => smooth continuation.
    cos_t = float(np.clip(-np.dot(ta, tb), -1.0, 1.0))
    if math.acos(cos_t) > angular_tolerance:
        return False
    cos_n_same = min(
        float(np.clip(np.dot(na1, nb1), -1.0, 1.0)),
        float(np.clip(np.dot(na2, nb2), -1.0, 1.0)),
    )
    cos_n_swap = min(
        float(np.clip(np.dot(na1, nb2), -1.0, 1.0)),
        float(np.clip(np.dot(na2, nb1), -1.0, 1.0)),
    )
    return math.acos(max(cos_n_same, cos_n_swap)) <= angular_tolerance


@checked
def propagate_g1_edge_chain(
    model: BRepModel,
    seed_edges: Sequence[BRepEntityId],
    /,
    *,
    angular_tolerance: float = 1.0e-3,
) -> tuple[BRepEntityId, ...]:
    """Expand seed edges across G1-tangent incident vertices with matching convexity."""
    tol = positive_finite_float(angular_tolerance, "angular_tolerance")
    source_ids = model.edge_ids
    if not seed_edges:
        raise ValueError("seed_edges must be nonempty.")
    if any(eid not in source_ids for eid in seed_edges):
        raise ValueError("seed_edges must belong to model.")
    g = model.geometry
    edge_classifications = _precompute_edge_classifications(model)
    vertex_to_edges: dict[int, list[int]] = {}
    for e_idx, (v0, v1) in enumerate(g.edge_vertices):
        if g.edge_curves[e_idx] < 0:
            continue
        vertex_to_edges.setdefault(v0, []).append(e_idx)
        if v1 != v0:
            vertex_to_edges.setdefault(v1, []).append(e_idx)

    selected: list[int] = []
    seen: set[int] = set()
    queue: list[int] = []
    for eid in seed_edges:
        idx = source_ids.index(eid)
        if idx not in seen:
            seen.add(idx)
            selected.append(idx)
            queue.append(idx)

    while queue:
        cur = queue.pop(0)
        pair_cur = _edge_face_coedge_pair(model, cur)
        if pair_cur is None:
            continue
        conv_cur = _classify_edge_convexity(
            model,
            cur,
            pair_cur[0][0],
            pair_cur[0][1],
            pair_cur[1][0],
            pair_cur[1][1],
            edge_classifications=edge_classifications,
        )
        if conv_cur not in ("convex", "concave"):
            continue
        v0, v1 = g.edge_vertices[cur]
        endpoints = (v0,) if v0 == v1 else (v0, v1)
        for v in endpoints:
            matches: list[int] = []
            for cand in vertex_to_edges.get(v, ()):
                if cand in seen:
                    continue
                if not _edges_are_g1_smooth_at_vertex(model, cur, cand, v, tol):
                    continue
                pair_c = _edge_face_coedge_pair(model, cand)
                if pair_c is None:
                    continue
                conv_c = _classify_edge_convexity(
                    model,
                    cand,
                    pair_c[0][0],
                    pair_c[0][1],
                    pair_c[1][0],
                    pair_c[1][1],
                    edge_classifications=edge_classifications,
                )
                if conv_c == conv_cur:
                    matches.append(cand)
            if len(matches) == 1:
                nxt = matches[0]
                seen.add(nxt)
                selected.append(nxt)
                queue.append(nxt)

    return tuple(source_ids[idx] for idx in selected)


# ---------------------------------------------------------------------------
# End-cap ribbon trimming (for dR != 0 or oblique / curved free-end faces)
# ---------------------------------------------------------------------------


def _extrapolate_guide_curve(
    curve: AbstractCurve, t0: float, t1: float, pad_lo: float, pad_hi: float, /
) -> tuple[AbstractCurve, float, float]:
    """Return an extended guide curve covering [-pad_lo, 1 + pad_hi] of [t0, t1]."""
    dt = t1 - t0
    if isinstance(curve, (LineCurve, ExactLineCurve)):
        return curve, t0 - pad_lo * dt, t1 + pad_hi * dt
    if isinstance(curve, CircleCurve):
        return curve, t0 - pad_lo * dt, t1 + pad_hi * dt
    # General curve: build cubic B-spline with smooth tangent extrapolation beyond ends.
    m = 21
    us = np.linspace(0.0, 1.0, m, dtype=np.float64)
    total = 1.0 + pad_lo + pad_hi
    p0, d0 = _curve_point_and_tangent(curve, t0)
    p1, d1 = _curve_point_and_tangent(curve, t1)
    pts = np.empty((m, 3), dtype=np.float64)
    s_vals = -pad_lo + us * total
    in_mask = (s_vals >= 0.0) & (s_vals <= 1.0)
    if np.any(in_mask):
        pts[in_mask] = _eval_curve_batch_host(curve, t0 + s_vals[in_mask] * dt)
    for idx, s in enumerate(s_vals):
        if s < 0.0:
            pts[idx] = p0 + (float(s) * dt) * d0
        elif s > 1.0:
            pts[idx] = p1 + ((float(s) - 1.0) * dt) * d1
    ctrl, knots = _fit_cubic_bspline_1d(us, pts)
    w = np.ones((ctrl.shape[0],), dtype=np.float64)
    return BSplineCurve(ctrl, w, knots, 3), 0.0, 1.0


def _ribbon_end_plane_gap(
    ribbon: BSplineSurfacePatch, v_val: float, end_patch: PlanePatch, /
) -> float:
    """Continuous convex-hull upper bound on distance from ribbon end curve to ``end_patch``."""
    n = _plane_unit_normal(end_patch, 1)
    o = np.asarray(end_patch.origin, dtype=np.float64)
    ctrl = np.asarray(ribbon.control_points, dtype=np.float64)
    w = np.asarray(ribbon.weights, dtype=np.float64)
    v_kn = np.asarray(ribbon.v_knots, dtype=np.float64)
    v_lo = float(v_kn[ribbon.v_degree])
    v_hi = float(v_kn[ctrl.shape[1]])
    if abs(v_val - v_lo) <= 1.0e-14 and np.all(w[:, 0] > 0.0):
        row = ctrl[:, 0, :]
    elif abs(v_val - v_hi) <= 1.0e-14 and np.all(w[:, -1] > 0.0):
        row = ctrl[:, -1, :]
    else:
        b_v = _bspline_basis_row(v_kn, ribbon.v_degree, ctrl.shape[1], v_val)
        w_row = w @ b_v
        if not np.all(w_row > 0.0):
            return float("inf")
        row = contract("j,ujc->uc", b_v, ctrl * w[:, :, None]) / w_row[:, None]
    dists = np.abs((row - o[None, :]) @ n)
    if not np.all(np.isfinite(dists)):
        return float("inf")
    return float(np.max(dists))


def _intersect_ribbon_u_line_with_plane(
    ribbon: BSplineSurfacePatch,
    u_val: float,
    w_init: float,
    end_patch: PlanePatch,
    /,
) -> float:
    n = _plane_unit_normal(end_patch, 1)
    o = np.asarray(end_patch.origin, dtype=np.float64)
    w = float(np.clip(w_init, 0.0, 1.0))
    for _ in range(20):
        pt, _, dv, _ = eval_bspline_surface_point_and_normal(
            ribbon, np.asarray((float(u_val), w), dtype=np.float64)
        )
        f_val = float(np.dot(pt - o, n))
        if abs(f_val) <= 1.0e-14:
            return w
        df_dw = float(np.dot(dv, n))
        if abs(df_dw) <= 1.0e-14:
            break
        w = float(np.clip(w - f_val / df_dw, 0.0, 1.0))
    return w


def _refit_trimmed_ribbon_to_planes(
    ext_ribbon: BSplineSurfacePatch,
    ext_r1_pcurve: BSplineCurve,
    ext_r2_pcurve: BSplineCurve,
    surf1: AbstractSurfacePatch,
    surf2: AbstractSurfacePatch,
    domain1: np.ndarray,
    domain2: np.ndarray,
    end_plane_0: PlanePatch | None,
    end_plane_1: PlanePatch | None,
    w0_nom: float,
    w1_nom: float,
    /,
    *,
    nv_override: int | None = None,
) -> (
    tuple[
        BSplineSurfacePatch,
        BSplineCurve,
        BSplineCurve,
        BSplineCurve,
        BSplineCurve,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]
    | None
):
    """Reparameterize an extended ribbon onto [0, 1]^2 with v=0 on end_plane_0
    and v=1 on end_plane_1, preserving exact u-degree and positive weights.
    """
    nu = ext_ribbon.control_points.shape[0]
    nv = (
        max(17, ext_ribbon.control_points.shape[1])
        if nv_override is None
        else max(4, nv_override)
    )
    u_deg = ext_ribbon.u_degree
    v_deg = 3
    # u collocation points on [0, 1]
    u_params = np.linspace(0.0, 1.0, nu, dtype=np.float64)
    w_start_u = np.asarray(
        [
            _intersect_ribbon_u_line_with_plane(ext_ribbon, float(u), w0_nom, end_plane_0)
            if end_plane_0 is not None
            else w0_nom
            for u in u_params
        ],
        dtype=np.float64,
    )
    w_end_u = np.asarray(
        [
            _intersect_ribbon_u_line_with_plane(ext_ribbon, float(u), w1_nom, end_plane_1)
            if end_plane_1 is not None
            else w1_nom
            for u in u_params
        ],
        dtype=np.float64,
    )
    if np.any(w_end_u <= w_start_u + 1.0e-8):
        return None
    t_params = np.linspace(0.0, 1.0, nv, dtype=np.float64)
    v_knots = np.zeros((nv + v_deg + 1,), dtype=np.float64)
    for j in range(1, nv - v_deg):
        v_knots[j + v_deg] = float(np.mean(t_params[j : j + v_deg]))
    v_knots[nv:] = 1.0
    mat_v = np.stack(
        [_bspline_basis_row(v_knots, v_deg, nv, float(t)) for t in t_params], axis=0
    )
    u_knots = np.asarray(ext_ribbon.u_knots, dtype=np.float64)
    ext_weights = np.asarray(ext_ribbon.weights, dtype=np.float64)
    is_rational = bool(np.max(np.abs(ext_weights - 1.0)) > 1.0e-12)
    w_samples = np.ones((nu, nv), dtype=np.float64)
    try:
        if is_rational and u_deg == 2:
            # Exact G1-conforming oblique planar conic slice per station (Piegl & Tiller Eq. 7.11):
            # tangent intersection in the slice plane gives exact shoulder p1 and exact weight w1.
            n0_sl = (
                _plane_unit_normal(end_plane_0, 1) if end_plane_0 is not None else None
            )
            n1_sl = (
                _plane_unit_normal(end_plane_1, 1) if end_plane_1 is not None else None
            )
            if (
                n0_sl is not None
                and n1_sl is not None
                and float(np.dot(n0_sl, n1_sl)) < 0.0
            ):
                n1_sl = -n1_sl
            slice_ctrl = np.empty((3, nv, 3), dtype=np.float64)
            grid_pts = np.empty((3, nv, 3), dtype=np.float64)
            w_st_mid = float(w_start_u[1])
            w_en_mid = float(w_end_u[1])
            for j, t in enumerate(t_params):
                t_f = float(t)
                w0_j = (1.0 - t_f) * float(w_start_u[0]) + t_f * float(w_end_u[0])
                w2_j = (1.0 - t_f) * float(w_start_u[2]) + t_f * float(w_end_u[2])
                p0, su0, sv0, _ = _surface_point_and_normal(
                    ext_ribbon, np.asarray((0.0, w0_j), dtype=np.float64)
                )
                p2, su2, sv2, _ = _surface_point_and_normal(
                    ext_ribbon, np.asarray((1.0, w2_j), dtype=np.float64)
                )
                sv0_hat = sv0 / max(1.0e-15, float(np.linalg.norm(sv0)))
                # Affine-normalize each end normal so dot(m_k, sv0_hat) == 1:
                # then dot(p2(t) - p0(t), (1-t)*m0 + t*m1) == 0 identically for all t in [0, 1].
                if n0_sl is not None:
                    n0_a = -n0_sl if float(np.dot(n0_sl, sv0_hat)) < 0.0 else n0_sl
                    c0_sl = float(np.dot(n0_a, sv0_hat))
                    if abs(c0_sl) <= 1.0e-14:
                        return None
                    m0_sl = n0_a / c0_sl
                else:
                    m0_sl = sv0_hat
                if n1_sl is not None:
                    n1_a = -n1_sl if float(np.dot(n1_sl, sv0_hat)) < 0.0 else n1_sl
                    c1_sl = float(np.dot(n1_a, sv0_hat))
                    if abs(c1_sl) <= 1.0e-14:
                        return None
                    m1_sl = n1_a / c1_sl
                else:
                    m1_sl = sv0_hat
                n_sl = (1.0 - t_f) * m0_sl + t_f * m1_sl
                n_sl_len = float(np.linalg.norm(n_sl))
                if n_sl_len <= 1.0e-14:
                    return None
                n_sl = n_sl / n_sl_len
                d_sv0 = float(np.dot(sv0, n_sl))
                d_sv2 = float(np.dot(sv2, n_sl))
                if abs(d_sv0) <= 1.0e-14 or abs(d_sv2) <= 1.0e-14:
                    return None
                t0_dir = su0 - (float(np.dot(su0, n_sl)) / d_sv0) * sv0
                t2_dir = su2 - (float(np.dot(su2, n_sl)) / d_sv2) * sv2
                a_m = np.column_stack((t0_dir, t2_dir))
                ab_sol, *_ = np.linalg.lstsq(a_m, p2 - p0, rcond=None)
                p1 = 0.5 * (
                    (p0 + float(ab_sol[0]) * t0_dir) + (p2 - float(ab_sol[1]) * t2_dir)
                )
                p_ref = 0.5 * (p0 + p2)
                w_m = (1.0 - t_f) * float(w_start_u[1]) + t_f * float(w_end_u[1])
                for _ in range(10):
                    pm_c, _, svm_c, _ = _surface_point_and_normal(
                        ext_ribbon, np.asarray((0.5, w_m), dtype=np.float64)
                    )
                    df_m = float(np.dot(svm_c, n_sl))
                    if abs(df_m) <= 1.0e-14:
                        break
                    w_next = float(
                        np.clip(w_m - float(np.dot(pm_c - p_ref, n_sl)) / df_m, 0.0, 1.0)
                    )
                    if abs(w_next - w_m) <= 1.0e-14:
                        w_m = w_next
                        break
                    w_m = w_next
                pm_c, _, _, _ = _surface_point_and_normal(
                    ext_ribbon, np.asarray((0.5, w_m), dtype=np.float64)
                )
                if j == 0:
                    w_st_mid = w_m
                elif j == nv - 1:
                    w_en_mid = w_m
                v_p1m = p1 - pm_c
                denom_w = float(np.dot(v_p1m, v_p1m))
                if denom_w <= 1.0e-28:
                    return None
                w1_j = float(np.dot(pm_c - p_ref, v_p1m)) / denom_w
                if not math.isfinite(w1_j) or w1_j <= 1.0e-6:
                    return None
                slice_ctrl[0, j] = p0
                slice_ctrl[1, j] = p1
                slice_ctrl[2, j] = p2
                grid_pts[0, j] = p0
                grid_pts[1, j] = pm_c
                grid_pts[2, j] = p2
                w_samples[1, j] = w1_j
            w_start_u[1] = w_st_mid
            w_end_u[1] = w_en_mid
            new_weights = np.ones((3, nv), dtype=np.float64)
            new_weights[1] = np.linalg.solve(mat_v, w_samples[1])
            if not np.all(np.isfinite(new_weights)) or not np.all(new_weights > 1.0e-10):
                return None
            new_ctrl = np.empty((3, nv, 3), dtype=np.float64)
            for i in range(3):
                sol = np.linalg.solve(mat_v, slice_ctrl[i] * w_samples[i][:, None])
                new_ctrl[i] = sol / new_weights[i][:, None]
        else:
            new_weights = np.ones((nu, nv), dtype=np.float64)
            u_grid = np.broadcast_to(u_params[:, None], (nu, nv))
            w_grid = (1.0 - t_params[None, :]) * w_start_u[:, None] + t_params[
                None, :
            ] * w_end_u[:, None]
            uv_grid = np.stack((u_grid, w_grid), axis=-1).reshape((-1, 2))
            grid_pts = eval_surface_patch_host(ext_ribbon, uv_grid).reshape((nu, nv, 3))
            slice_ctrl = np.empty((nu, nv, 3), dtype=np.float64)
            u_basis_mat = np.stack(
                [_bspline_basis_row(u_knots, u_deg, nu, float(u)) for u in u_params],
                axis=0,
            )
            for j in range(nv):
                slice_ctrl[:, j, :] = np.linalg.solve(u_basis_mat, grid_pts[:, j, :])
            new_ctrl = np.empty((nu, nv, 3), dtype=np.float64)
            for i in range(nu):
                new_ctrl[i] = np.linalg.solve(mat_v, slice_ctrl[i])
        if end_plane_0 is not None:
            n0 = _plane_unit_normal(end_plane_0, 1)
            o0 = np.asarray(end_plane_0.origin, dtype=np.float64)
            for i in range(nu):
                new_ctrl[i, 0] = (
                    new_ctrl[i, 0] - float(np.dot(new_ctrl[i, 0] - o0, n0)) * n0
                )
        if end_plane_1 is not None:
            n1 = _plane_unit_normal(end_plane_1, 1)
            o1 = np.asarray(end_plane_1.origin, dtype=np.float64)
            for i in range(nu):
                new_ctrl[i, -1] = (
                    new_ctrl[i, -1] - float(np.dot(new_ctrl[i, -1] - o1, n1)) * n1
                )

        if not np.all(np.isfinite(new_ctrl)):
            return None
        trimmed = BSplineSurfacePatch(
            new_ctrl, new_weights, u_knots, v_knots, u_deg, v_deg
        )
        ones_v = np.ones((nv,), dtype=np.float64)
        r1_3d = BSplineCurve(new_ctrl[0], ones_v, v_knots, v_deg)
        r2_3d = BSplineCurve(new_ctrl[-1], ones_v, v_knots, v_deg)
        uv1_pts = np.empty((nv, 2), dtype=np.float64)
        uv2_pts = np.empty((nv, 2), dtype=np.float64)
        w1_arr = (1.0 - t_params) * w_start_u[0] + t_params * w_end_u[0]
        w2_arr = (1.0 - t_params) * w_start_u[-1] + t_params * w_end_u[-1]
        h1_arr = _eval_curve_batch_host(ext_r1_pcurve, w1_arr)
        h2_arr = _eval_curve_batch_host(ext_r2_pcurve, w2_arr)
        for j in range(nv):
            uv1_pts[j] = _project_point_to_patch(
                surf1,
                new_ctrl[0, j] if j in (0, nv - 1) else grid_pts[0, j],
                domain1,
                h1_arr[j],
            )
            uv2_pts[j] = _project_point_to_patch(
                surf2,
                new_ctrl[-1, j] if j in (0, nv - 1) else grid_pts[-1, j],
                domain2,
                h2_arr[j],
            )
        r1_uv_ctrl = np.linalg.solve(mat_v, uv1_pts)
        r2_uv_ctrl = np.linalg.solve(mat_v, uv2_pts)
        r1_p = BSplineCurve(r1_uv_ctrl, ones_v, v_knots, v_deg)
        r2_p = BSplineCurve(r2_uv_ctrl, ones_v, v_knots, v_deg)
    except np.linalg.LinAlgError:
        return None
    return trimmed, r1_3d, r1_p, r2_3d, r2_p, w_start_u, w_end_u, u_params


# ---------------------------------------------------------------------------
# Internal solid-blend records & topology helpers
# ---------------------------------------------------------------------------


@dataclass
class _TracedEdgeData:
    edge_index: int
    f_left: int
    ce_left: int
    f_right: int
    ce_right: int
    v_start: int
    v_end: int
    sign_left: int
    sign_right: int
    is_convex: bool
    radius_law: BlendRadiusLaw | None
    profile: BlendProfileMode
    chamfer_d1: float
    chamfer_d2: float
    chamfer_angle: float
    surface: BSplineSurfacePatch
    rail1_curve: BSplineCurve
    rail1_pcurve: BSplineCurve
    rail2_curve: BSplineCurve
    rail2_pcurve: BSplineCurve
    spine_curve: BSplineCurve
    native_samples: np.ndarray
    pos_bound: float
    g1_bound: float
    g2_bound: float | None
    min_jac_lb: float
    non_self_intersection_certified: bool = True
    s_trim_start: float = 0.0
    s_trim_end: float = 1.0
    ribbon_orient: int = 1
    quartic_converted: bool = False
    is_closed_loop: bool = False
    end_trim_active: bool = False
    end_trim_pad: tuple[float, float] = (0.0, 0.0)
    end_trim_planes: tuple[PlanePatch | None, PlanePatch | None] = (None, None)
    end_trim_guide: AbstractCurve | None = None
    end_trim_guide_range: tuple[float, float] = (0.0, 1.0)
    end_trim_samples: np.ndarray | None = None


@dataclass(frozen=True)
class _CoonsSideSpec:
    """Origin of one boundary side of a Coons-reparameterized curved support face."""

    kind: Literal["rail", "unblended"]
    edge_index: int
    rail_side: int  # 0 (f_left) or 1 (f_right) when kind == "rail", else -1
    src_coedge: int  # source coedge index when kind == "unblended", else -1
    reversed_along_side: bool
    ref_pcurve: AbstractCurve
    ref_t0: float
    ref_t1: float
    pin_3d_bspline: bool


@dataclass(frozen=True)
class _CoonsFaceSpec:
    """Realization metadata for a Coons-reparameterized 4-sided curved support face."""

    src_face: int
    ref_face: int
    s_flipped: bool
    sides: tuple[_CoonsSideSpec, _CoonsSideSpec, _CoonsSideSpec, _CoonsSideSpec]


@dataclass
class _CornerCapData:
    vertex_index: int
    ccw_edges: tuple[int, ...]
    ccw_faces: tuple[int, ...]
    edge_away_from_v: tuple[bool, ...]
    setback_params: tuple[float, ...]
    rail_intersections_uv: tuple[np.ndarray, ...]
    strategy: CornerBlendStrategy
    # For setback biquintic cap: 2N boundary curves & 2N patches
    setback_curves_3d: tuple[BSplineCurve, ...]
    setback_curves_uv: tuple[BSplineCurve, ...]
    cap_result: ExtraordinaryCornerCapResult | None
    # For analytic_sphere cap:
    sphere_patch: SpherePatch | None = None
    sphere_arcs: tuple[CircleCurve, ...] = ()
    sphere_arc_ranges: tuple[tuple[float, float], ...] = ()
    sphere_pole_vertex_idx: int = 0
    sphere_radial_bound: float = 0.0
    face_diverging: tuple[bool, ...] = ()


@dataclass(frozen=True)
class _RollingBallRealizationSpec:
    """Topology and station metadata enabling exact JAX sensitivity maps."""

    source: BRepModel
    reference: BRepModel
    edge_indices: tuple[int, ...]
    edge_f_left: tuple[int, ...]
    edge_f_right: tuple[int, ...]
    edge_signs: tuple[tuple[int, int], ...]
    edge_ribbon_faces: tuple[int, ...]
    edge_ribbon_orients: tuple[int, ...]
    edge_u_flipped: tuple[bool, ...]
    edge_station_s: tuple[np.ndarray, ...]
    edge_station_q0: tuple[np.ndarray, ...]
    edge_v_knots: tuple[np.ndarray, ...]
    edge_trim_v: tuple[tuple[float, float], ...]
    edge_quartic: tuple[bool, ...]
    edge_end_trim_active: tuple[bool, ...]
    edge_end_trim_pad: tuple[tuple[float, float], ...]
    edge_end_trim_planes: tuple[tuple[PlanePatch | None, PlanePatch | None], ...]
    edge_end_trim_guide: tuple[AbstractCurve | None, ...]
    edge_end_trim_guide_range: tuple[tuple[float, float], ...]
    edge_end_trim_samples: tuple[np.ndarray | None, ...]
    profile: BlendProfileMode
    radius_laws: tuple[BlendRadiusLaw | None, ...]
    chamfer_d1: float
    chamfer_d2: float
    chamfer_angle: float
    corner_strategy: CornerBlendStrategy
    setback_scale: float
    corner_vertices: tuple[int, ...]
    corner_ccw_edges: tuple[tuple[int, ...], ...]
    corner_ccw_faces: tuple[tuple[int, ...], ...]
    corner_edge_away: tuple[tuple[bool, ...], ...]
    corner_patch_faces: tuple[tuple[int, ...], ...]
    corner_face_diverging: tuple[tuple[bool, ...], ...]
    source_to_ref_face: tuple[int, ...]
    coons_faces: tuple[_CoonsFaceSpec, ...]


def _eval_curve_batch_host(curve: AbstractCurve, params: np.ndarray, /) -> np.ndarray:
    """Fast host batch curve evaluation avoiding per-point JAX dispatch."""
    ts = np.asarray(params, dtype=np.float64).reshape((-1,))
    if ts.shape[0] == 0:
        return np.empty((0, 0), dtype=np.float64)
    if isinstance(curve, LineCurve):
        o = np.asarray(curve.origin, dtype=np.float64)
        d = np.asarray(curve.direction, dtype=np.float64)
        return o[None, :] + ts[:, None] * d[None, :]
    if isinstance(curve, ExactLineCurve):
        p0 = np.asarray(curve.first, dtype=np.float64)
        p1 = np.asarray(curve.last, dtype=np.float64)
        return p0[None, :] + ts[:, None] * (p1 - p0)[None, :]
    if isinstance(curve, CircleCurve):
        c = np.asarray(curve.center, dtype=np.float64)
        e1 = np.asarray(curve.first_axis, dtype=np.float64)
        e2 = np.asarray(curve.second_axis, dtype=np.float64)
        r = float(curve.radius)
        return c[None, :] + r * (
            np.cos(ts)[:, None] * e1[None, :] + np.sin(ts)[:, None] * e2[None, :]
        )
    if isinstance(curve, EllipseCurve):
        c = np.asarray(curve.center, dtype=np.float64)
        e1 = np.asarray(curve.first_axis, dtype=np.float64)
        e2 = np.asarray(curve.second_axis, dtype=np.float64)
        r1 = float(curve.first_radius)
        r2 = float(curve.second_radius)
        return (
            c[None, :]
            + (r1 * np.cos(ts))[:, None] * e1[None, :]
            + (r2 * np.sin(ts))[:, None] * e2[None, :]
        )
    if isinstance(curve, BSplineCurve):
        pos, _ = eval_bspline_curve_host(
            np.asarray(curve.knots, dtype=np.float64),
            np.asarray(curve.control_points, dtype=np.float64),
            np.asarray(curve.weights, dtype=np.float64),
            curve.degree,
            ts,
            max_order=0,
        )
        return pos
    return np.asarray(
        curve.evaluate(jnp.asarray(ts, dtype=jnp.float64)), dtype=np.float64
    )


def _edge_arc_length(curve: AbstractCurve, t0: float, t1: float, /) -> float:
    ts = np.linspace(t0, t1, 17, dtype=np.float64)
    pts = _eval_curve_batch_host(curve, ts)
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=-1)))


def _bspline_basis_deriv2_row(
    knots: np.ndarray, degree: int, count: int, t: float
) -> np.ndarray:
    """Second derivative row of B-spline basis functions at ``t``."""
    if degree < 2:
        return np.zeros((count,), dtype=np.float64)
    return bspline_basis_derivs(knots, degree, count, t, 2)[2]


def _eval_ribbon_cross_section_and_deriv(
    ribbon: BSplineSurfacePatch,
    v_val: float,
    *,
    flip_u: bool,
    v_dir: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract polynomial Bezier cross-section curve C(u) and derivative v_dir * dR/dv(u) at v_val.

    Requires unit weights in u (polynomial cross-section of degree 4 or 5).
    """
    ctrl = np.asarray(ribbon.control_points, dtype=np.float64)
    v_knots = np.asarray(ribbon.v_knots, dtype=np.float64)
    nv = ctrl.shape[1]
    b0, b1 = _bspline_basis_deriv1_row(v_knots, ribbon.v_degree, nv, v_val)
    c_u = contract("j,ujc->uc", b0, ctrl)
    dc_dv = v_dir * contract("j,ujc->uc", b1, ctrl)
    if flip_u:
        c_u = c_u[::-1].copy()
        dc_dv = dc_dv[::-1].copy()
    return c_u, dc_dv


def _eval_ribbon_second_v_deriv(
    ribbon: BSplineSurfacePatch,
    v_val: float,
    *,
    flip_u: bool,
) -> np.ndarray:
    """Extract polynomial Bezier second cross-derivative ``d^2R/dv^2(u)`` at ``v_val``."""
    ctrl = np.asarray(ribbon.control_points, dtype=np.float64)
    v_knots = np.asarray(ribbon.v_knots, dtype=np.float64)
    nv = ctrl.shape[1]
    b2 = _bspline_basis_deriv2_row(v_knots, ribbon.v_degree, nv, v_val)
    d2c = contract("j,ujc->uc", b2, ctrl)
    if flip_u:
        d2c = d2c[::-1].copy()
    return d2c


def _surface_second_directional_deriv(
    patch: AbstractSurfacePatch,
    uv: np.ndarray,
    direction_3d: np.ndarray,
    /,
) -> np.ndarray:
    """Compute ``d^2 S / dtau^2`` on ``patch`` in tangent direction ``direction_3d``."""
    if isinstance(patch, PlanePatch):
        return np.zeros((3,), dtype=np.float64)
    uv_j = jnp.asarray(uv, dtype=jnp.float64)
    jac = np.asarray(jax.jacfwd(patch.evaluate)(uv_j), dtype=np.float64)
    hess = np.asarray(jax.jacfwd(jax.jacfwd(patch.evaluate))(uv_j), dtype=np.float64)
    su, sv = jac[:, 0], jac[:, 1]
    gram = np.asarray(
        [
            [float(np.dot(su, su)), float(np.dot(su, sv))],
            [float(np.dot(su, sv)), float(np.dot(sv, sv))],
        ],
        dtype=np.float64,
    )
    rhs = np.asarray(
        [float(np.dot(direction_3d, su)), float(np.dot(direction_3d, sv))],
        dtype=np.float64,
    )
    try:
        duv = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        return np.zeros((3,), dtype=np.float64)
    return (
        duv[0] * duv[0] * hess[:, 0, 0]
        + 2.0 * duv[0] * duv[1] * hess[:, 0, 1]
        + duv[1] * duv[1] * hess[:, 1, 1]
    )
