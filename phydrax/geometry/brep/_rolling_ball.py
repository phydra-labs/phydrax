#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Certified Tier-2 rolling-ball fillets, variable-radius blends, G2 blends,
curved chamfers, smooth G1 chains, and N-sided biquintic setback corners.
"""

from __future__ import annotations

import heapq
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
    TYPE_CHECKING,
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
from ...meshing.providers._native_cad_bundle import (
    cad_entity_model,
    cad_geometry_bundle,
    coefficient_bounds,
)
from ...typing import parse
from .._meshing_domain import MeshingDomain
from ..surface._g1_multipatch import (
    _certify_seam_normal_interval_pair,
    _interval_atan2_upper,
    _iv_bernstein_cross_1d,
    _iv_bernstein_cross_2d,
    _iv_mul,
    _iv_split_half_axis0,
    _iv_sub,
    _iv_sum,
    _iv_vector_norm_upper,
    _synthesize_spherical_octant_cap,
    ExtraordinaryCornerCapResult,
    ExtraordinaryCornerContinuity,
    synthesize_extraordinary_corner_cap,
)
from ._certified_approximation import (
    CertifiedApproximationEvidence,
    CertifiedApproximationPolicy,
    CertifiedApproximationStatus,
)
from ._constructors import (
    _Builder,
    assemble_brep_model,
    BRepTessellationPolicy,
)
from ._differentiable import _realized_bspline_basis, FixedTopologyBRepSource
from ._edge_classification import brep_edge_classification
from ._model import (
    _certify_edge_face_gap_bounds,
    BRepEntityId,
    BRepModel,
)
from ._parameter_range import CertifiedParameterRange, unknown_parameter_range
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


if TYPE_CHECKING:
    from ._fillet import BRepBlendResult, BRepBlendSensitivityStatus, BRepBlendStatus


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
    if len(assigned_nodes) != int(cad_model.node_kinds.shape[0]):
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
    if not isinstance(approximation_policy, CertifiedApproximationPolicy):
        raise TypeError("approximation_policy must be a CertifiedApproximationPolicy.")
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


# ---------------------------------------------------------------------------
# Pure host B-spline & Bezier exact utilities
# ---------------------------------------------------------------------------


def _bspline_basis_row(
    knots: np.ndarray, degree: int, count: int, t: float
) -> np.ndarray:
    t_clamped = float(np.clip(t, knots[degree], knots[count]))
    basis = np.zeros((count,), dtype=np.float64)
    if t_clamped >= knots[count]:
        span = count - 1
        while span > degree and knots[span] >= knots[count]:
            span -= 1
    else:
        span = int(np.searchsorted(knots, t_clamped, side="right")) - 1
        span = max(degree, min(count - 1, span))
    n_val = np.zeros((degree + 1,), dtype=np.float64)
    left = np.zeros((degree + 1,), dtype=np.float64)
    right = np.zeros((degree + 1,), dtype=np.float64)
    n_val[0] = 1.0
    for j in range(1, degree + 1):
        left[j] = t_clamped - knots[span + 1 - j]
        right[j] = knots[span + j] - t_clamped
        saved = 0.0
        for r in range(j):
            denom = right[r + 1] + left[j - r]
            temp = 0.0 if denom == 0.0 else n_val[r] / denom
            n_val[r] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        n_val[j] = saved
    basis[span - degree : span + 1] = n_val
    return basis


def _bspline_basis_deriv1_row(
    knots: np.ndarray, degree: int, count: int, t: float
) -> tuple[np.ndarray, np.ndarray]:
    val = _bspline_basis_row(knots, degree, count, t)
    if degree < 1:
        return val, np.zeros((count,), dtype=np.float64)
    lower = _bspline_basis_row(knots[1:-1], degree - 1, count - 1, t)
    deriv = np.zeros((count,), dtype=np.float64)
    for i in range(count):
        if i > 0:
            d1 = knots[i + degree] - knots[i]
            if d1 > 0.0:
                deriv[i] += (degree / d1) * lower[i - 1]
        if i < count - 1:
            d2 = knots[i + degree + 1] - knots[i + 1]
            if d2 > 0.0:
                deriv[i] -= (degree / d2) * lower[i]
    return val, deriv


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


def _insert_knot_1d(
    homo: np.ndarray, knots: np.ndarray, degree: int, t_ins: float
) -> tuple[np.ndarray, np.ndarray]:
    """Boehm single knot insertion on homogeneous control array of shape (n, ...)."""
    n = homo.shape[0]
    k = int(np.searchsorted(knots, t_ins, side="right")) - 1
    k = max(degree, min(n - 1, k))
    new_knots = np.insert(knots, k + 1, t_ins)
    new_homo = np.empty((n + 1, *homo.shape[1:]), dtype=np.float64)
    for i in range(n + 1):
        if i <= k - degree:
            new_homo[i] = homo[i]
        elif i >= k + 1:
            new_homo[i] = homo[i - 1]
        else:
            denom = knots[i + degree] - knots[i]
            alpha = 0.0 if denom == 0.0 else (t_ins - knots[i]) / denom
            new_homo[i] = (1.0 - alpha) * homo[i - 1] + alpha * homo[i]
    return new_homo, new_knots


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
    mat = np.stack([_bspline_basis_row(knots, deg, m, float(s)) for s in params], axis=0)
    ctrl = np.linalg.solve(mat, values)
    return ctrl, knots


def _elevate_bezier(ctrl: np.ndarray, to_degree: int, /) -> np.ndarray:
    cur_deg = ctrl.shape[0] - 1
    if cur_deg == to_degree:
        return ctrl.copy()
    if cur_deg > to_degree:
        raise ValueError(f"Cannot elevate Bezier degree {cur_deg} to {to_degree}.")
    delta = to_degree - cur_deg
    mat = np.zeros((to_degree + 1, cur_deg + 1), dtype=np.float64)
    for row in range(to_degree + 1):
        denom = math.comb(to_degree, row)
        for col in range(max(0, row - delta), min(cur_deg, row) + 1):
            mat[row, col] = math.comb(cur_deg, col) * math.comb(delta, row - col) / denom
    return mat @ ctrl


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


def _quartic_circular_arc_2d(theta: float, /) -> np.ndarray:
    """High-accuracy G1-exact degree-4 symmetric polynomial Bezier circular arc.

    Returns shape (5, 2) on unit circle from (cos(h), -sin(h)) to (cos(h), +sin(h))
    where h = theta / 2. Radial error is 7.3e-7 at 90 degrees and 2.9e-8 at 60 degrees.
    """
    h = 0.5 * float(theta)
    q0 = np.asarray((math.cos(h), -math.sin(h)), dtype=np.float64)
    t0 = np.asarray((math.sin(h), math.cos(h)), dtype=np.float64)
    us = np.linspace(0.0, 0.5, 41, dtype=np.float64)
    basis = np.asarray(
        [
            [
                math.comb(4, i) * (float(u) ** i) * ((1.0 - float(u)) ** (4 - i))
                for i in range(5)
            ]
            for u in us
        ],
        dtype=np.float64,
    )

    def make_ctrl(a_val: float, x2_val: float) -> np.ndarray:
        q1 = q0 + a_val * t0
        q2 = np.asarray((x2_val, 0.0), dtype=np.float64)
        q3 = np.asarray((q1[0], -q1[1]), dtype=np.float64)
        q4 = np.asarray((q0[0], -q0[1]), dtype=np.float64)
        return np.stack((q0, q1, q2, q3, q4), axis=0)

    a = 0.35 * theta
    x2 = 1.0 / max(0.1, math.cos(0.25 * theta))
    for _ in range(12):
        pts = basis @ make_ctrl(a, x2)
        res = np.sum(pts * pts, axis=1) - 1.0
        if float(np.max(np.abs(res))) < 1.0e-14:
            break
        eps = 1.0e-7
        da = (np.sum((basis @ make_ctrl(a + eps, x2)) ** 2, axis=1) - 1.0 - res) / eps
        dx = (np.sum((basis @ make_ctrl(a, x2 + eps)) ** 2, axis=1) - 1.0 - res) / eps
        step, *_ = np.linalg.lstsq(np.column_stack((da, dx)), -res, rcond=None)
        a += float(step[0])
        x2 += float(step[1])
    return make_ctrl(a, x2)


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
        # Near-semicircular or degenerate negative/zero weight: refuse straight-line replacement!
        lin = np.stack([p0 + (i / 4.0) * (p2 - p0) for i in range(5)], axis=0)
        return lin, float("inf")
    if len1 <= 1.0e-14 or len2 <= 1.0e-14:
        lin = np.stack([p0 + (i / 4.0) * (p2 - p0) for i in range(5)], axis=0)
        mid_rq = (p0 + 2.0 * w1 * p1 + p2) / (2.0 + 2.0 * w1)
        mid_lin = 0.5 * (p0 + p2)
        return lin, float(np.linalg.norm(mid_rq - mid_lin))
    if w1 >= 1.0 - 1.0e-12:
        # Exact polynomial quadratic elevated to degree 4 (not a straight line!)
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
    # Q3 = p2 + a1*(p1 - p2), and free apex weight Q2 = p_mid + c*(p1 - p_mid) (3 DOF)!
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
                # Point-to-curve projection: remove tangential motion along R'(v*)!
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
    # Preserve rail 0 and rail 1 control points bit-identically!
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


def _bspline_bezier_spans_1d(
    homo: np.ndarray, knots: np.ndarray, degree: int, /
) -> list[tuple[float, float, np.ndarray]]:
    """Extract exact Bezier pieces along axis 0 via Boehm knot insertion."""
    n_ctrl = homo.shape[0]
    t_lo = float(knots[degree])
    t_hi = float(knots[n_ctrl])
    unique_breaks: list[float] = [t_lo]
    for k in knots[degree + 1 : n_ctrl]:
        kf = float(k)
        if kf > unique_breaks[-1] + 1.0e-14 and kf < t_hi - 1.0e-14:
            unique_breaks.append(kf)
    unique_breaks.append(t_hi)
    cur_h = homo.copy()
    cur_k = knots.copy()
    for brk in unique_breaks[1:-1]:
        mult = int(np.sum(np.abs(cur_k - brk) <= 1.0e-14))
        for _ in range(max(0, degree - mult)):
            cur_h, cur_k = _insert_knot_1d(cur_h, cur_k, degree, brk)
    spans: list[tuple[float, float, np.ndarray]] = []
    for idx in range(len(unique_breaks) - 1):
        a, b = unique_breaks[idx], unique_breaks[idx + 1]
        start = idx * degree
        spans.append((a, b, cur_h[start : start + degree + 1].copy()))
    return spans


def _bspline_bezier_spans_2d(
    patch: BSplineSurfacePatch, /
) -> list[tuple[float, float, float, float, np.ndarray, np.ndarray]]:
    """Extract all exact 2D rational Bezier spans ``(u0, u1, v0, v1, ctrl, weights)``."""
    ctrl = np.asarray(patch.control_points, dtype=np.float64)
    w = np.asarray(patch.weights, dtype=np.float64)
    u_kn = np.asarray(patch.u_knots, dtype=np.float64)
    v_kn = np.asarray(patch.v_knots, dtype=np.float64)
    homo = np.concatenate((ctrl * w[:, :, None], w[:, :, None]), axis=-1)  # (nu, nv, 4)
    u_spans = _bspline_bezier_spans_1d(homo, u_kn, patch.u_degree)
    out: list[tuple[float, float, float, float, np.ndarray, np.ndarray]] = []
    for u0, u1, uh in u_spans:
        uh_v = np.swapaxes(uh, 0, 1)  # (nv, u_deg+1, 4)
        v_spans = _bspline_bezier_spans_1d(uh_v, v_kn, patch.v_degree)
        for v0, v1, vh in v_spans:
            bh = np.swapaxes(vh, 0, 1)  # (u_deg+1, v_deg+1, 4)
            bw = bh[:, :, 3]
            if not np.all(bw > 0.0):
                return []
            bc = bh[:, :, :3] / bw[:, :, None]
            out.append((u0, u1, v0, v1, bc, bw))
    return out


def _iv_split_bezier_2d(
    lo: np.ndarray, hi: np.ndarray, axis: int, /
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    if axis == 0:
        return _iv_split_half_axis0(lo, hi)
    (a_lo, a_hi), (b_lo, b_hi) = _iv_split_half_axis0(
        np.swapaxes(lo, 0, 1), np.swapaxes(hi, 0, 1)
    )
    return (
        (np.swapaxes(a_lo, 0, 1), np.swapaxes(a_hi, 0, 1)),
        (np.swapaxes(b_lo, 0, 1), np.swapaxes(b_hi, 0, 1)),
    )


def _iv_box_norm_lower_3(lo: np.ndarray, hi: np.ndarray, /) -> float:
    """Certified lower bound on ``inf ||V||_2`` for 2D/3D Bernstein array ``(.., 3)``."""
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        return 0.0
    eps = float(np.finfo(np.float64).eps)
    mid = 0.5 * (lo + hi)
    axes = tuple(range(mid.ndim - 1))
    mean_v = np.mean(mid, axis=axes)
    lb = 0.0
    n_hi = float(_iv_vector_norm_upper(mean_v, mean_v))
    if math.isfinite(n_hi) and n_hi > 0.0:
        direction = (mean_v / n_hi) * (1.0 - 4.0 * eps)
        if float(_iv_vector_norm_upper(direction, direction)) > 1.0:
            direction = direction * (1.0 - 8.0 * eps)
        if float(_iv_vector_norm_upper(direction, direction)) <= 1.0:
            prod_lo = np.nextafter(
                np.where(direction >= 0.0, direction * lo, direction * hi), -np.inf
            )
            dot_lo, _ = _iv_sum(prod_lo, prod_lo, -1)
            val = float(np.min(dot_lo))
            if math.isfinite(val):
                lb = max(lb, val)
    for comp in range(3):
        lb = max(lb, float(np.min(lo[..., comp])), float(-np.max(hi[..., comp])))
    return max(0.0, lb)


def _iv_bernstein_mul_1d(
    a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Outward-rounded 1D Bernstein polynomial product along axis 0."""
    p = a_lo.shape[0] - 1
    q = b_lo.shape[0] - 1
    deg = p + q
    tail = np.broadcast_shapes(a_lo.shape[1:], b_lo.shape[1:])
    out_lo = np.empty((deg + 1, *tail), dtype=np.float64)
    out_hi = np.empty((deg + 1, *tail), dtype=np.float64)
    for k in range(deg + 1):
        i_min = max(0, k - q)
        i_max = min(p, k)
        terms_lo: list[np.ndarray] = []
        terms_hi: list[np.ndarray] = []
        denom = math.comb(deg, k)
        for i in range(i_min, i_max + 1):
            j = k - i
            w = (math.comb(p, i) * math.comb(q, j)) / denom
            w_lo = math.nextafter(w, -math.inf)
            w_hi = math.nextafter(w, math.inf)
            p_lo, p_hi = _iv_mul(a_lo[i], a_hi[i], b_lo[j], b_hi[j])
            t_lo, t_hi = _iv_mul(w_lo, w_hi, p_lo, p_hi)
            terms_lo.append(t_lo)
            terms_hi.append(t_hi)
        s_lo, s_hi = _iv_sum(np.stack(terms_lo, axis=0), np.stack(terms_hi, axis=0), 0)
        out_lo[k] = s_lo
        out_hi[k] = s_hi
    return out_lo, out_hi


def _conv2d_small(x: np.ndarray, y: np.ndarray, /) -> np.ndarray:
    """Exact discrete 2D convolution of (m1, n1, T) and (m2, n2, T) looping over smaller factor."""
    m1, n1, t_dim = x.shape
    m2, n2, _ = y.shape
    out = np.zeros((m1 + m2 - 1, n1 + n2 - 1, t_dim), dtype=np.float64)
    if m1 * n1 <= m2 * n2:
        for i in range(m1):
            for j in range(n1):
                out[i : i + m2, j : j + n2, :] += x[i, j, :][None, None, :] * y
    else:
        for i in range(m2):
            for j in range(n2):
                out[i : i + m1, j : j + n1, :] += x * y[i, j, :][None, None, :]
    return out


def _iv_bernstein_mul_2d(
    a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Rump-verified outward-rounded 2D Bernstein product along axes (0, 1)."""
    pu1, pv1 = a_lo.shape[0] - 1, a_lo.shape[1] - 1
    pu2, pv2 = b_lo.shape[0] - 1, b_lo.shape[1] - 1
    pu = pu1 + pu2
    pv = pv1 + pv2
    tail = np.broadcast_shapes(a_lo.shape[2:], b_lo.shape[2:])
    a_lo_b = np.broadcast_to(a_lo, (pu1 + 1, pv1 + 1, *tail)).reshape(
        (pu1 + 1, pv1 + 1, -1)
    )
    a_hi_b = np.broadcast_to(a_hi, (pu1 + 1, pv1 + 1, *tail)).reshape(
        (pu1 + 1, pv1 + 1, -1)
    )
    b_lo_b = np.broadcast_to(b_lo, (pu2 + 1, pv2 + 1, *tail)).reshape(
        (pu2 + 1, pv2 + 1, -1)
    )
    b_hi_b = np.broadcast_to(b_hi, (pu2 + 1, pv2 + 1, *tail)).reshape(
        (pu2 + 1, pv2 + 1, -1)
    )

    m_a = 0.5 * (a_lo_b + a_hi_b)
    r_a = np.nextafter(np.maximum(m_a - a_lo_b, a_hi_b - m_a), np.inf)
    m_b = 0.5 * (b_lo_b + b_hi_b)
    r_b = np.nextafter(np.maximum(m_b - b_lo_b, b_hi_b - m_b), np.inf)

    cu1 = np.asarray([math.comb(pu1, i) for i in range(pu1 + 1)], dtype=np.float64)
    cv1 = np.asarray([math.comb(pv1, j) for j in range(pv1 + 1)], dtype=np.float64)
    cu2 = np.asarray([math.comb(pu2, i) for i in range(pu2 + 1)], dtype=np.float64)
    cv2 = np.asarray([math.comb(pv2, j) for j in range(pv2 + 1)], dtype=np.float64)
    cu_o = np.asarray([math.comb(pu, k) for k in range(pu + 1)], dtype=np.float64)
    cv_o = np.asarray([math.comb(pv, l) for l in range(pv + 1)], dtype=np.float64)
    sc1 = (cu1[:, None] * cv1[None, :])[:, :, None]
    sc2 = (cu2[:, None] * cv2[None, :])[:, :, None]
    sc_out = (cu_o[:, None] * cv_o[None, :])[:, :, None]

    ma_s = sc1 * m_a
    ra_s = sc1 * r_a
    mb_s = sc2 * m_b
    rb_s = sc2 * r_b
    abs_ma = np.abs(ma_s)
    abs_mb = np.abs(mb_s)

    mid_conv = _conv2d_small(ma_s, mb_s)
    abs_conv = _conv2d_small(abs_ma, abs_mb)
    rad_conv = (
        _conv2d_small(abs_ma, rb_s)
        + _conv2d_small(ra_s, abs_mb)
        + _conv2d_small(ra_s, rb_s)
    )
    k_terms = min((pu1 + 1) * (pv1 + 1), (pu2 + 1) * (pv2 + 1)) + 8
    u_eps = 0.5 * float(np.finfo(np.float64).eps)
    gamma_k = (k_terms * u_eps) / (1.0 - k_terms * u_eps)
    tiny = float(np.finfo(np.float64).tiny)
    rad_tot = np.nextafter(
        (1.0 + 4.0 * gamma_k) * rad_conv + 2.0 * gamma_k * abs_conv + k_terms * tiny,
        np.inf,
    )
    raw_lo = np.nextafter(mid_conv - rad_tot, -np.inf)
    raw_hi = np.nextafter(mid_conv + rad_tot, np.inf)
    inv_lo = np.nextafter(1.0 / sc_out, -np.inf)
    inv_hi = np.nextafter(1.0 / sc_out, np.inf)
    out_lo, out_hi = _iv_mul(raw_lo, raw_hi, inv_lo, inv_hi)
    return out_lo.reshape((pu + 1, pv + 1, *tail)), out_hi.reshape(
        (pu + 1, pv + 1, *tail)
    )


def _iv_bernstein_cross_2d_fast(
    a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized outward-rounded 2D Bernstein cross product of vector fields ``(pu+1, pv+1, 3)``."""
    comps_lo: list[np.ndarray] = []
    comps_hi: list[np.ndarray] = []
    for c1, c2 in ((1, 2), (2, 0), (0, 1)):
        p1_lo, p1_hi = _iv_bernstein_mul_2d(
            a_lo[:, :, c1], a_hi[:, :, c1], b_lo[:, :, c2], b_hi[:, :, c2]
        )
        p2_lo, p2_hi = _iv_bernstein_mul_2d(
            a_lo[:, :, c2], a_hi[:, :, c2], b_lo[:, :, c1], b_hi[:, :, c1]
        )
        d_lo, d_hi = _iv_sub(p1_lo, p1_hi, p2_lo, p2_hi)
        comps_lo.append(d_lo)
        comps_hi.append(d_hi)
    return np.stack(comps_lo, axis=-1), np.stack(comps_hi, axis=-1)


def _iv_bernstein_elevate_1d_axis0(
    a_lo: np.ndarray, a_hi: np.ndarray, to_deg: int, /
) -> tuple[np.ndarray, np.ndarray]:
    """Outward-rounded 1D Bernstein degree elevation along axis 0."""
    from_deg = a_lo.shape[0] - 1
    if to_deg == from_deg:
        return a_lo, a_hi
    delta = to_deg - from_deg
    out_lo = np.empty((to_deg + 1, *a_lo.shape[1:]), dtype=np.float64)
    out_hi = np.empty((to_deg + 1, *a_hi.shape[1:]), dtype=np.float64)
    for row in range(to_deg + 1):
        denom = math.comb(to_deg, row)
        c_min = max(0, row - delta)
        c_max = min(from_deg, row)
        terms_lo: list[np.ndarray] = []
        terms_hi: list[np.ndarray] = []
        for col in range(c_min, c_max + 1):
            w = (math.comb(from_deg, col) * math.comb(delta, row - col)) / denom
            w_lo = math.nextafter(w, -math.inf)
            w_hi = math.nextafter(w, math.inf)
            t_lo, t_hi = _iv_mul(w_lo, w_hi, a_lo[col], a_hi[col])
            terms_lo.append(t_lo)
            terms_hi.append(t_hi)
        s_lo, s_hi = _iv_sum(np.stack(terms_lo, axis=0), np.stack(terms_hi, axis=0), 0)
        out_lo[row] = s_lo
        out_hi[row] = s_hi
    return out_lo, out_hi


def _iv_bernstein_elevate_2d(
    a_lo: np.ndarray, a_hi: np.ndarray, to_pu: int, to_pv: int, /
) -> tuple[np.ndarray, np.ndarray]:
    """Outward-rounded 2D Bernstein degree elevation to (to_pu, to_pv)."""
    u_lo, u_hi = _iv_bernstein_elevate_1d_axis0(a_lo, a_hi, to_pu)
    v_lo, v_hi = _iv_bernstein_elevate_1d_axis0(
        np.swapaxes(u_lo, 0, 1), np.swapaxes(u_hi, 0, 1), to_pv
    )
    return np.swapaxes(v_lo, 0, 1), np.swapaxes(v_hi, 0, 1)


def _iv_bernstein_dot_2d(
    a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Outward-rounded 2D Bernstein dot product of vector fields ``(pu+1, pv+1, 3)``."""
    p_lo, p_hi = _iv_bernstein_mul_2d(a_lo, a_hi, b_lo, b_hi)
    return _iv_sum(p_lo, p_hi, -1)


def _iv_bernstein_reduce_linear_axis(
    lo: np.ndarray, hi: np.ndarray, axis: int, /, *, tol: float = 1.0e-12
) -> tuple[np.ndarray, np.ndarray]:
    """Soundly reduce a 2D interval Bernstein net along ``axis`` from deg-3 -> deg-1 -> deg-0
    when the residual deviation is within ``tol``, enclosing any residual outward."""
    a_lo = np.swapaxes(lo, 0, 1) if axis == 1 else lo
    a_hi = np.swapaxes(hi, 0, 1) if axis == 1 else hi
    if a_lo.shape[0] == 4:
        m0 = 0.5 * (a_lo[0] + a_hi[0])
        m3 = 0.5 * (a_lo[3] + a_hi[3])
        w2_lo, w2_hi = (
            math.nextafter(2.0 / 3.0, -math.inf),
            math.nextafter(2.0 / 3.0, math.inf),
        )
        w1_lo, w1_hi = (
            math.nextafter(1.0 / 3.0, -math.inf),
            math.nextafter(1.0 / 3.0, math.inf),
        )
        p1a_lo, p1a_hi = _iv_mul(w2_lo, w2_hi, m0, m0)
        p1b_lo, p1b_hi = _iv_mul(w1_lo, w1_hi, m3, m3)
        e1_lo = np.nextafter(p1a_lo + p1b_lo, -np.inf)
        e1_hi = np.nextafter(p1a_hi + p1b_hi, np.inf)
        p2a_lo, p2a_hi = _iv_mul(w1_lo, w1_hi, m0, m0)
        p2b_lo, p2b_hi = _iv_mul(w2_lo, w2_hi, m3, m3)
        e2_lo = np.nextafter(p2a_lo + p2b_lo, -np.inf)
        e2_hi = np.nextafter(p2a_hi + p2b_hi, np.inf)
        e_lo = np.stack((m0, e1_lo, e2_lo, m3), axis=0)
        e_hi = np.stack((m0, e1_hi, e2_hi, m3), axis=0)
        d_lo, d_hi = _iv_sub(a_lo, a_hi, e_lo, e_hi)
        min_d = np.min(d_lo, axis=0)
        max_d = np.max(d_hi, axis=0)
        if float(np.max(np.maximum(np.abs(min_d), np.abs(max_d)))) <= tol:
            a_lo = np.stack(
                (np.nextafter(m0 + min_d, -np.inf), np.nextafter(m3 + min_d, -np.inf)),
                axis=0,
            )
            a_hi = np.stack(
                (np.nextafter(m0 + max_d, np.inf), np.nextafter(m3 + max_d, np.inf)),
                axis=0,
            )
    if a_lo.shape[0] == 2:
        c_mid = 0.5 * (a_lo[0] + a_hi[0])
        dc_lo, dc_hi = _iv_sub(a_lo, a_hi, c_mid[None, ...], c_mid[None, ...])
        c_min = np.min(dc_lo, axis=0)
        c_max = np.max(dc_hi, axis=0)
        if float(np.max(np.maximum(np.abs(c_min), np.abs(c_max)))) <= tol:
            a_lo = np.nextafter(c_mid + c_min, -np.inf)[None, ...]
            a_hi = np.nextafter(c_mid + c_max, np.inf)[None, ...]
    if axis == 1:
        return np.swapaxes(a_lo, 0, 1), np.swapaxes(a_hi, 0, 1)
    return a_lo, a_hi


def _iv_bernstein_basis_2d(
    x_lo: np.ndarray, x_hi: np.ndarray, deg: int, /
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Compute exact outward-rounded 2D Bernstein compositions ``[B_0^deg(x), ..., B_deg^deg(x)]``."""
    if deg == 0:
        one = np.ones((1, 1), dtype=np.float64)
        return [one], [one]
    ones = np.ones_like(x_lo)
    om_lo, om_hi = _iv_sub(ones, ones, x_lo, x_hi)
    if deg == 1:
        return [om_lo, x_lo], [om_hi, x_hi]
    x_pows: list[tuple[np.ndarray, np.ndarray]] = [(x_lo, x_hi)]
    om_pows: list[tuple[np.ndarray, np.ndarray]] = [(om_lo, om_hi)]
    for _ in range(1, deg):
        x_pows.append(_iv_bernstein_mul_2d(*x_pows[-1], x_lo, x_hi))
        om_pows.append(_iv_bernstein_mul_2d(*om_pows[-1], om_lo, om_hi))
    b_lo: list[np.ndarray] = [om_pows[deg - 1][0]]
    b_hi: list[np.ndarray] = [om_pows[deg - 1][1]]
    for i in range(1, deg):
        p_lo, p_hi = _iv_bernstein_mul_2d(*x_pows[i - 1], *om_pows[deg - i - 1])
        coeff = float(math.comb(deg, i))
        c_lo, c_hi = _iv_mul(coeff, coeff, p_lo, p_hi)
        b_lo.append(c_lo)
        b_hi.append(c_hi)
    b_lo.append(x_pows[deg - 1][0])
    b_hi.append(x_pows[deg - 1][1])
    return b_lo, b_hi


def _coons_exact_bernstein_box_2d(
    phi_lo: np.ndarray,
    phi_hi: np.ndarray,
    sa: float,
    sb: float,
    ta: float,
    tb: float,
    fitted_spans: Sequence[tuple[float, float, float, float, np.ndarray, np.ndarray]],
    s_deg: int,
    t_deg: int,
    src_spans: Sequence[tuple[float, float, float, float, np.ndarray, np.ndarray]],
    src_u_dom: tuple[float, float],
    src_v_dom: tuple[float, float],
    source_orient: int,
    expected_sign: float,
    /,
) -> tuple[float, float, bool] | None:
    """Exact 2D Bernstein composition enclosure of ``F(s, t) - S(Phi(s, t))`` on one box.

    Cancels position, tangent, and curvature variation identically without MVT wrapping error,
    while certifying strict Jacobian orientation sign and Law-of-Sines oriented normal angle.
    """
    uv_lo = np.min(phi_lo, axis=(0, 1))
    uv_hi = np.max(phi_hi, axis=(0, 1))
    if (
        float(uv_lo[0]) < src_u_dom[0] - 1.0e-12
        or float(uv_hi[0]) > src_u_dom[1] + 1.0e-12
        or float(uv_lo[1]) < src_v_dom[0] - 1.0e-12
        or float(uv_hi[1]) > src_v_dom[1] + 1.0e-12
    ):
        return None
    src_hit: tuple[float, float, float, float, np.ndarray] | None = None
    for su0, su1, sv0, sv1, s_bc, _ in src_spans:
        u_tol_lo = 1.0e-12 if su0 <= src_u_dom[0] + 1.0e-14 else 0.0
        u_tol_hi = 1.0e-12 if su1 >= src_u_dom[1] - 1.0e-14 else 0.0
        v_tol_lo = 1.0e-12 if sv0 <= src_v_dom[0] + 1.0e-14 else 0.0
        v_tol_hi = 1.0e-12 if sv1 >= src_v_dom[1] - 1.0e-14 else 0.0
        if (
            float(uv_lo[0]) >= su0 - u_tol_lo
            and float(uv_hi[0]) <= su1 + u_tol_hi
            and float(uv_lo[1]) >= sv0 - v_tol_lo
            and float(uv_hi[1]) <= sv1 + v_tol_hi
        ):
            src_hit = (su0, su1, sv0, sv1, s_bc)
            break
    if src_hit is None:
        return None
    su0, su1, sv0, sv1, s_bc = src_hit

    fit_hit: tuple[float, float, float, float, np.ndarray] | None = None
    for fs0, fs1, ft0, ft1, f_bc, _ in fitted_spans:
        if (
            sa >= fs0 - 1.0e-12
            and sb <= fs1 + 1.0e-12
            and ta >= ft0 - 1.0e-12
            and tb <= ft1 + 1.0e-12
        ):
            fit_hit = (fs0, fs1, ft0, ft1, f_bc)
            break
    if fit_hit is None:
        return None
    fs0, fs1, ft0, ft1, f_bc = fit_hit
    fc_lo, fc_hi = _iv_bezier_clip_axis0(
        f_bc, f_bc, (sa - fs0) / (fs1 - fs0), (sb - fs0) / (fs1 - fs0)
    )
    fc_lo, fc_hi = _iv_bezier_clip_axis0(
        np.swapaxes(fc_lo, 0, 1),
        np.swapaxes(fc_hi, 0, 1),
        (ta - ft0) / (ft1 - ft0),
        (tb - ft0) / (ft1 - ft0),
    )
    fc_lo = np.swapaxes(fc_lo, 0, 1)
    fc_hi = np.swapaxes(fc_hi, 0, 1)

    inv_du_lo = math.nextafter(1.0 / (su1 - su0), -math.inf)
    inv_du_hi = math.nextafter(1.0 / (su1 - su0), math.inf)
    inv_dv_lo = math.nextafter(1.0 / (sv1 - sv0), -math.inf)
    inv_dv_hi = math.nextafter(1.0 / (sv1 - sv0), math.inf)
    su0_arr = np.asarray(su0, dtype=np.float64)
    sv0_arr = np.asarray(sv0, dtype=np.float64)
    xi_lo, xi_hi = _iv_mul(
        inv_du_lo, inv_du_hi, *_iv_sub(phi_lo[:, :, 0], phi_hi[:, :, 0], su0_arr, su0_arr)
    )
    eta_lo, eta_hi = _iv_mul(
        inv_dv_lo, inv_dv_hi, *_iv_sub(phi_lo[:, :, 1], phi_hi[:, :, 1], sv0_arr, sv0_arr)
    )
    xi_lo, xi_hi = _iv_bernstein_reduce_linear_axis(xi_lo, xi_hi, 0)
    xi_lo, xi_hi = _iv_bernstein_reduce_linear_axis(xi_lo, xi_hi, 1)
    eta_lo, eta_hi = _iv_bernstein_reduce_linear_axis(eta_lo, eta_hi, 0)
    eta_lo, eta_hi = _iv_bernstein_reduce_linear_axis(eta_lo, eta_hi, 1)

    du = s_bc.shape[0] - 1
    dv = s_bc.shape[1] - 1
    ps_x, pt_x = xi_lo.shape[0] - 1, xi_lo.shape[1] - 1
    ps_y, pt_y = eta_lo.shape[0] - 1, eta_lo.shape[1] - 1
    ps_c = du * ps_x + dv * ps_y
    pt_c = du * pt_x + dv * pt_y
    if du > 5 or dv > 5 or (ps_c + 1) * (pt_c + 1) > 600:
        return None

    p_shift = 0.5 * (np.min(fc_lo, axis=(0, 1)) + np.max(fc_hi, axis=(0, 1)))
    fc_sh_lo, fc_sh_hi = _iv_sub(
        fc_lo, fc_hi, p_shift[None, None, :], p_shift[None, None, :]
    )
    sb_sh_lo, sb_sh_hi = _iv_sub(
        s_bc, s_bc, p_shift[None, None, :], p_shift[None, None, :]
    )

    bu_lo, bu_hi = _iv_bernstein_basis_2d(xi_lo, xi_hi, du)
    bv_lo, bv_hi = _iv_bernstein_basis_2d(eta_lo, eta_hi, dv)

    terms_lo: list[np.ndarray] = []
    terms_hi: list[np.ndarray] = []
    for j in range(dv + 1):
        row_lo: list[np.ndarray] = []
        row_hi: list[np.ndarray] = []
        for i in range(du + 1):
            t_lo, t_hi = _iv_mul(
                sb_sh_lo[i, j][None, None, :],
                sb_sh_hi[i, j][None, None, :],
                bu_lo[i][:, :, None],
                bu_hi[i][:, :, None],
            )
            row_lo.append(t_lo)
            row_hi.append(t_hi)
        qj_lo, qj_hi = _iv_sum(np.stack(row_lo, axis=0), np.stack(row_hi, axis=0), 0)
        p_lo, p_hi = _iv_bernstein_mul_2d(
            qj_lo, qj_hi, bv_lo[j][:, :, None], bv_hi[j][:, :, None]
        )
        terms_lo.append(p_lo)
        terms_hi.append(p_hi)
    sc_lo, sc_hi = _iv_sum(np.stack(terms_lo, axis=0), np.stack(terms_hi, axis=0), 0)

    tgt_s = max(s_deg, sc_lo.shape[0] - 1)
    tgt_t = max(t_deg, sc_lo.shape[1] - 1)
    fe_lo, fe_hi = _iv_bernstein_elevate_2d(fc_sh_lo, fc_sh_hi, tgt_s, tgt_t)
    se_lo, se_hi = _iv_bernstein_elevate_2d(sc_lo, sc_hi, tgt_s, tgt_t)
    e_lo, e_hi = _iv_sub(fe_lo, fe_hi, se_lo, se_hi)
    pos_ub = float(np.max(_iv_vector_norm_upper(e_lo, e_hi)))

    # Strict orientation sign of det(J_Phi) via exact 2D Bernstein product of (xi, eta) partials
    det1: tuple[np.ndarray, np.ndarray] | None = None
    det2: tuple[np.ndarray, np.ndarray] | None = None
    if ps_x >= 1 and pt_y >= 1:
        dxs_lo, dxs_hi = _iv_mul(
            float(ps_x),
            float(ps_x),
            *_iv_sub(xi_lo[1:], xi_hi[1:], xi_lo[:-1], xi_hi[:-1]),
        )
        dyt_lo, dyt_hi = _iv_mul(
            float(pt_y),
            float(pt_y),
            *_iv_sub(eta_lo[:, 1:], eta_hi[:, 1:], eta_lo[:, :-1], eta_hi[:, :-1]),
        )
        det1 = _iv_bernstein_mul_2d(dxs_lo, dxs_hi, dyt_lo, dyt_hi)
    if pt_x >= 1 and ps_y >= 1:
        dxt_lo, dxt_hi = _iv_mul(
            float(pt_x),
            float(pt_x),
            *_iv_sub(xi_lo[:, 1:], xi_hi[:, 1:], xi_lo[:, :-1], xi_hi[:, :-1]),
        )
        dys_lo, dys_hi = _iv_mul(
            float(ps_y),
            float(ps_y),
            *_iv_sub(eta_lo[1:], eta_hi[1:], eta_lo[:-1], eta_hi[:-1]),
        )
        det2 = _iv_bernstein_mul_2d(dxt_lo, dxt_hi, dys_lo, dys_hi)
    if det1 is not None and det2 is not None:
        det_lo, det_hi = _iv_sub(det1[0], det1[1], det2[0], det2[1])
    elif det1 is not None:
        det_lo, det_hi = det1
    elif det2 is not None:
        det_lo, det_hi = -det2[1], -det2[0]
    else:
        det_lo = np.zeros((1, 1), dtype=np.float64)
        det_hi = np.zeros((1, 1), dtype=np.float64)
    det_sign = (
        1.0
        if float(np.min(det_lo)) > 0.0
        else (-1.0 if float(np.max(det_hi)) < 0.0 else 0.0)
    )

    inv_s_lo = math.nextafter(1.0 / (sb - sa), -math.inf)
    inv_s_hi = math.nextafter(1.0 / (sb - sa), math.inf)
    inv_t_lo = math.nextafter(1.0 / (tb - ta), -math.inf)
    inv_t_hi = math.nextafter(1.0 / (tb - ta), math.inf)
    es_lo, es_hi = _iv_mul(
        *_iv_mul(float(tgt_s), float(tgt_s), inv_s_lo, inv_s_hi),
        *_iv_sub(e_lo[1:], e_hi[1:], e_lo[:-1], e_hi[:-1]),
    )
    et_lo, et_hi = _iv_mul(
        *_iv_mul(float(tgt_t), float(tgt_t), inv_t_lo, inv_t_hi),
        *_iv_sub(e_lo[:, 1:], e_hi[:, 1:], e_lo[:, :-1], e_hi[:, :-1]),
    )

    ang_ub = math.pi
    if det_sign != 0.0 and expected_sign == float(source_orient) * det_sign:
        fs_lo, fs_hi = _iv_mul(
            *_iv_mul(float(s_deg), float(s_deg), inv_s_lo, inv_s_hi),
            *_iv_sub(fc_lo[1:], fc_hi[1:], fc_lo[:-1], fc_hi[:-1]),
        )
        ft_lo, ft_hi = _iv_mul(
            *_iv_mul(float(t_deg), float(t_deg), inv_t_lo, inv_t_hi),
            *_iv_sub(fc_lo[:, 1:], fc_hi[:, 1:], fc_lo[:, :-1], fc_hi[:, :-1]),
        )
        nf_lo, nf_hi = _iv_bernstein_cross_2d_fast(fs_lo, fs_hi, ft_lo, ft_hi)
        l_nf = _iv_box_norm_lower_3(nf_lo, nf_hi)
        es_b_lo, es_b_hi = np.min(es_lo, axis=(0, 1)), np.max(es_hi, axis=(0, 1))
        et_b_lo, et_b_hi = np.min(et_lo, axis=(0, 1)), np.max(et_hi, axis=(0, 1))
        fs_b_lo, fs_b_hi = np.min(fs_lo, axis=(0, 1)), np.max(fs_hi, axis=(0, 1))
        ft_b_lo, ft_b_hi = np.min(ft_lo, axis=(0, 1)), np.max(ft_hi, axis=(0, 1))
        dn1_lo, dn1_hi = _iv_cross_vec3(es_b_lo, es_b_hi, ft_b_lo, ft_b_hi)
        dn2_lo, dn2_hi = _iv_cross_vec3(fs_b_lo, fs_b_hi, et_b_lo, et_b_hi)
        dn3_lo, dn3_hi = _iv_cross_vec3(es_b_lo, es_b_hi, et_b_lo, et_b_hi)
        u1 = float(_iv_vector_norm_upper(dn1_lo, dn1_hi))
        u2 = float(_iv_vector_norm_upper(dn2_lo, dn2_hi))
        u3 = float(_iv_vector_norm_upper(dn3_lo, dn3_hi))
        u_dn = math.nextafter(math.nextafter(u1 + u2, math.inf) + u3, math.inf)
        if l_nf > 0.0 and u_dn < l_nf:
            ang_ub = math.nextafter(
                math.asin(min(1.0, math.nextafter(u_dn / l_nf, math.inf))),
                math.inf,
            )

    s_ind = (sb - sa) * float(np.max(_iv_vector_norm_upper(es_lo, es_hi)))
    t_ind = (tb - ta) * float(np.max(_iv_vector_norm_upper(et_lo, et_hi)))
    split_s = s_ind > t_ind or (s_ind == t_ind and (sb - sa) >= (tb - ta))
    return pos_ub, ang_ub, split_s


def _iv_bezier_rational_jet_box_2d(
    h_lo: np.ndarray,
    h_hi: np.ndarray,
    w_lo: np.ndarray,
    w_hi: np.ndarray,
    du_scale: float,
    dv_scale: float,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Outward-rounded 3-vector box bounds ``(p_lo, p_hi, su_lo, su_hi, sv_lo, sv_hi)`` on a 2D Bezier piece."""
    w_min = float(np.min(w_lo))
    w_max = float(np.max(w_hi))
    if not (math.isfinite(w_min) and math.isfinite(w_max)) or w_min <= 0.0:
        return None
    pu = h_lo.shape[0] - 1
    pv = h_lo.shape[1] - 1
    # Tight rational convex hull via pointwise Euclidean controls P_ij = H_ij / W_ij!
    inv_wc_lo = np.nextafter(1.0 / w_hi, -np.inf)
    inv_wc_hi = np.nextafter(1.0 / w_lo, np.inf)
    pc_lo, pc_hi = _iv_mul(h_lo, h_hi, inv_wc_lo[:, :, None], inv_wc_hi[:, :, None])
    p_lo = np.min(pc_lo, axis=(0, 1))
    p_hi = np.max(pc_hi, axis=(0, 1))

    if w_max - w_min <= 1.0e-14 and abs(w_min - 1.0) <= 1.0e-14:
        # Exact polynomial Bezier derivative bounds (zero rational overhead)
        su_arr_lo, su_arr_hi = _iv_mul(
            float(pu) * du_scale,
            float(pu) * du_scale,
            *_iv_sub(pc_lo[1:, :], pc_hi[1:, :], pc_lo[:-1, :], pc_hi[:-1, :]),
        )
        sv_arr_lo, sv_arr_hi = _iv_mul(
            float(pv) * dv_scale,
            float(pv) * dv_scale,
            *_iv_sub(pc_lo[:, 1:], pc_hi[:, 1:], pc_lo[:, :-1], pc_hi[:, :-1]),
        )
        return (
            p_lo,
            p_hi,
            np.min(su_arr_lo, axis=(0, 1)),
            np.max(su_arr_hi, axis=(0, 1)),
            np.min(sv_arr_lo, axis=(0, 1)),
            np.max(sv_arr_hi, axis=(0, 1)),
        )

    # Shift coordinates by p_mid (leaves S_u, S_v invariant) and form exact 2D Bernstein
    # quotient numerators N_u = H~_u * W - W_u * H~ and N_v = H~_v * W - W_v * H~ so
    # constant-coordinate terms cancel identically to machine epsilon!
    p_mid = 0.5 * (p_lo + p_hi)
    shift_lo, shift_hi = _iv_mul(
        w_lo[:, :, None], w_hi[:, :, None], p_mid[None, None, :], p_mid[None, None, :]
    )
    ht_lo, ht_hi = _iv_sub(h_lo, h_hi, shift_lo, shift_hi)
    htu_lo, htu_hi = _iv_mul(
        float(pu) * du_scale,
        float(pu) * du_scale,
        *_iv_sub(ht_lo[1:, :], ht_hi[1:, :], ht_lo[:-1, :], ht_hi[:-1, :]),
    )
    htv_lo, htv_hi = _iv_mul(
        float(pv) * dv_scale,
        float(pv) * dv_scale,
        *_iv_sub(ht_lo[:, 1:], ht_hi[:, 1:], ht_lo[:, :-1], ht_hi[:, :-1]),
    )
    wu_lo, wu_hi = _iv_mul(
        float(pu) * du_scale,
        float(pu) * du_scale,
        *_iv_sub(w_lo[1:, :], w_hi[1:, :], w_lo[:-1, :], w_hi[:-1, :]),
    )
    wv_lo, wv_hi = _iv_mul(
        float(pv) * dv_scale,
        float(pv) * dv_scale,
        *_iv_sub(w_lo[:, 1:], w_hi[:, 1:], w_lo[:, :-1], w_hi[:, :-1]),
    )
    # Exact 2D Bernstein products: (pu-1, pv) * (pu, pv) -> (2*pu-1, 2*pv)
    nu_a_lo, nu_a_hi = _iv_bernstein_mul_2d(
        htu_lo, htu_hi, w_lo[:, :, None], w_hi[:, :, None]
    )
    nu_b_lo, nu_b_hi = _iv_bernstein_mul_2d(
        wu_lo[:, :, None], wu_hi[:, :, None], ht_lo, ht_hi
    )
    nu_lo, nu_hi = _iv_sub(nu_a_lo, nu_a_hi, nu_b_lo, nu_b_hi)
    nv_a_lo, nv_a_hi = _iv_bernstein_mul_2d(
        htv_lo, htv_hi, w_lo[:, :, None], w_hi[:, :, None]
    )
    nv_b_lo, nv_b_hi = _iv_bernstein_mul_2d(
        wv_lo[:, :, None], wv_hi[:, :, None], ht_lo, ht_hi
    )
    nv_lo, nv_hi = _iv_sub(nv_a_lo, nv_a_hi, nv_b_lo, nv_b_hi)

    w2_lo, w2_hi = _iv_bernstein_mul_2d(w_lo, w_hi, w_lo, w_hi)
    w2_min = float(np.min(w2_lo))
    w2_max = float(np.max(w2_hi))
    if not (math.isfinite(w2_min) and math.isfinite(w2_max)) or w2_min <= 0.0:
        return None
    inv_w2_lo = math.nextafter(1.0 / w2_max, -math.inf)
    inv_w2_hi = math.nextafter(1.0 / w2_min, math.inf)
    su_lo, su_hi = _iv_mul(
        np.min(nu_lo, axis=(0, 1)), np.max(nu_hi, axis=(0, 1)), inv_w2_lo, inv_w2_hi
    )
    sv_lo, sv_hi = _iv_mul(
        np.min(nv_lo, axis=(0, 1)), np.max(nv_hi, axis=(0, 1)), inv_w2_lo, inv_w2_hi
    )
    return p_lo, p_hi, su_lo, su_hi, sv_lo, sv_hi


def _iv_cross_vec3(
    a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    lo = np.empty((3,), dtype=np.float64)
    hi = np.empty((3,), dtype=np.float64)
    for out_i, (c1, c2) in enumerate(((1, 2), (2, 0), (0, 1))):
        p1_lo, p1_hi = _iv_mul(
            float(a_lo[c1]), float(a_hi[c1]), float(b_lo[c2]), float(b_hi[c2])
        )
        p2_lo, p2_hi = _iv_mul(
            float(a_lo[c2]), float(a_hi[c2]), float(b_lo[c1]), float(b_hi[c1])
        )
        d_lo, d_hi = _iv_sub(p1_lo, p1_hi, p2_lo, p2_hi)
        lo[out_i] = float(d_lo)
        hi[out_i] = float(d_hi)
    return lo, hi


def _iv_dot_vec3(
    a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, /
) -> tuple[float, float]:
    p_lo, p_hi = _iv_mul(a_lo, a_hi, b_lo, b_hi)
    s_lo, s_hi = _iv_sum(p_lo, p_hi, 0)
    return float(s_lo), float(s_hi)


def _iv_oriented_angle_upper_vec3(
    n1_lo: np.ndarray, n1_hi: np.ndarray, n2_lo: np.ndarray, n2_hi: np.ndarray, /
) -> float:
    """Rigorous oriented upper bound on ``angle(n1, n2)`` (detects 180-deg inversions!)."""
    c_lo, c_hi = _iv_cross_vec3(n1_lo, n1_hi, n2_lo, n2_hi)
    d_lo, _ = _iv_dot_vec3(n1_lo, n1_hi, n2_lo, n2_hi)
    u_c = float(_iv_vector_norm_upper(c_lo, c_hi))
    l_c = _iv_box_norm_lower_3(c_lo, c_hi)
    return _interval_atan2_upper(l_c, u_c, d_lo)


def _certify_bspline_jacobian_lower_bound(
    patch: BSplineSurfacePatch, /, *, max_splits_per_span: int = 16
) -> float:
    """Continuous whole-domain lower bound on ``inf_{(u,v)} ||S_u x S_v||_2``."""
    spans = _bspline_bezier_spans_2d(patch)
    if not spans:
        return 0.0
    is_poly = bool(
        np.max(np.abs(np.asarray(patch.weights, dtype=np.float64) - 1.0)) <= 1.0e-14
    )
    min_lb = float("inf")
    for u0, u1, v0, v1, bc, bw in spans:
        du_inv = 1.0 / (u1 - u0)
        dv_inv = 1.0 / (v1 - v0)
        if is_poly:
            pu, pv = bc.shape[0] - 1, bc.shape[1] - 1
            u_lo, u_hi = _iv_mul(
                float(pu) * du_inv,
                float(pu) * du_inv,
                *_iv_sub(bc[1:, :], bc[1:, :], bc[:-1, :], bc[:-1, :]),
            )
            v_lo, v_hi = _iv_mul(
                float(pv) * dv_inv,
                float(pv) * dv_inv,
                *_iv_sub(bc[:, 1:], bc[:, 1:], bc[:, :-1], bc[:, :-1]),
            )
            c_lo, c_hi = _iv_bernstein_cross_2d(u_lo, u_hi, v_lo, v_hi)

            def poly_bounds(blo: np.ndarray, bhi: np.ndarray) -> tuple[float, float]:
                mid = 0.5 * (blo + bhi)
                corners = np.stack(
                    (mid[0, 0], mid[0, -1], mid[-1, 0], mid[-1, -1]), axis=0
                )
                return _iv_box_norm_lower_3(blo, bhi), float(
                    np.min(np.linalg.norm(corners, axis=-1))
                )

            lb0, best_ub = poly_bounds(c_lo, c_hi)
            heap_p: list[tuple[float, int, np.ndarray, np.ndarray]] = [
                (lb0, 0, c_lo, c_hi)
            ]
            cnt = 1
            for _ in range(max_splits_per_span):
                lb_cur, _, blo, bhi = heap_p[0]
                if best_ub > 0.0 and lb_cur >= 0.90 * best_ub:
                    break
                if lb_cur > 0.0 and lb_cur >= 0.5 * best_ub:
                    break
                heapq.heappop(heap_p)
                (l_lo, l_hi), (r_lo, r_hi) = _iv_split_bezier_2d(blo, bhi, 0)
                for slo, shi in ((l_lo, l_hi), (r_lo, r_hi)):
                    (a_lo, a_hi), (b_lo, b_hi) = _iv_split_bezier_2d(slo, shi, 1)
                    for qlo, qhi in ((a_lo, a_hi), (b_lo, b_hi)):
                        qlb, qub = poly_bounds(qlo, qhi)
                        best_ub = min(best_ub, qub)
                        heapq.heappush(heap_p, (qlb, cnt, qlo, qhi))
                        cnt += 1
            min_lb = min(min_lb, max(0.0, float(heap_p[0][0])))
        else:
            bh = bc * bw[:, :, None]

            def rat_bounds(
                hl: np.ndarray,
                hh: np.ndarray,
                wl: np.ndarray,
                wh: np.ndarray,
                su_sc: float,
                sv_sc: float,
            ) -> float:
                jb = _iv_bezier_rational_jet_box_2d(hl, hh, wl, wh, su_sc, sv_sc)
                if jb is None:
                    return 0.0
                n_lo, n_hi = _iv_cross_vec3(jb[2], jb[3], jb[4], jb[5])
                return _iv_box_norm_lower_3(n_lo, n_hi)

            lb_r0 = rat_bounds(bh, bh, bw, bw, du_inv, dv_inv)
            heap_r: list[
                tuple[
                    float,
                    int,
                    np.ndarray,
                    np.ndarray,
                    np.ndarray,
                    np.ndarray,
                    float,
                    float,
                ]
            ] = [(lb_r0, 0, bh, bh, bw, bw, du_inv, dv_inv)]
            cnt = 1
            for _ in range(max_splits_per_span):
                lb_cur, _, hl, hh, wl, wh, su_sc, sv_sc = heap_r[0]
                if lb_cur > 0.0 and cnt > 4:
                    break
                heapq.heappop(heap_r)
                (hl1, hh1), (hl2, hh2) = _iv_split_bezier_2d(hl, hh, 0)
                (wl1, wh1), (wl2, wh2) = _iv_split_bezier_2d(wl, wh, 0)
                for shl, shh, swl, swh in ((hl1, hh1, wl1, wh1), (hl2, hh2, wl2, wh2)):
                    (ahl, ahh), (bhl, bhh) = _iv_split_bezier_2d(shl, shh, 1)
                    (awl, awh), (bwl, bwh) = _iv_split_bezier_2d(swl, swh, 1)
                    for qhl, qhh, qwl, qwh in (
                        (ahl, ahh, awl, awh),
                        (bhl, bhh, bwl, bwh),
                    ):
                        qlb = rat_bounds(qhl, qhh, qwl, qwh, 2.0 * su_sc, 2.0 * sv_sc)
                        heapq.heappush(
                            heap_r,
                            (qlb, cnt, qhl, qhh, qwl, qwh, 2.0 * su_sc, 2.0 * sv_sc),
                        )
                        cnt += 1
            min_lb = min(min_lb, max(0.0, float(heap_r[0][0])))
        if min_lb <= 0.0:
            return 0.0
    return 0.0 if not math.isfinite(min_lb) else min_lb


def _bspline_subpatch_box_2d(
    patch: BSplineSurfacePatch,
    u_lo: float,
    u_hi: float,
    v_lo: float,
    v_hi: float,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Outward-rounded 3-vector box bounds ``(p, su, sv)`` of ``patch`` over ``[u_lo, u_hi] x [v_lo, v_hi]``."""
    u_kn = np.asarray(patch.u_knots, dtype=np.float64)
    v_kn = np.asarray(patch.v_knots, dtype=np.float64)
    u_min = float(u_kn[patch.u_degree])
    u_max = float(u_kn[patch.control_points.shape[0]])
    v_min = float(v_kn[patch.v_degree])
    v_max = float(v_kn[patch.control_points.shape[1]])
    if (
        u_lo < u_min - 1.0e-12
        or u_hi > u_max + 1.0e-12
        or v_lo < v_min - 1.0e-12
        or v_hi > v_max + 1.0e-12
    ):
        return None
    ua = float(np.clip(u_lo, u_min, u_max))
    ub = float(np.clip(u_hi, u_min, u_max))
    va = float(np.clip(v_lo, v_min, v_max))
    vb = float(np.clip(v_hi, v_min, v_max))
    if ub - ua <= 1.0e-14:
        ua = max(u_min, ua - 1.0e-12)
        ub = min(u_max, ub + 1.0e-12)
    if vb - va <= 1.0e-14:
        va = max(v_min, va - 1.0e-12)
        vb = min(v_max, vb + 1.0e-12)
    ctrl = np.asarray(patch.control_points, dtype=np.float64)
    w = np.asarray(patch.weights, dtype=np.float64)
    homo = np.concatenate((ctrl * w[:, :, None], w[:, :, None]), axis=-1)
    # Extract u-subinterval then v-subinterval via exact Boehm knot insertion!
    h1, uk1 = _clamp_insert_knot(homo, u_kn, patch.u_degree, ua)
    h2, uk2 = _clamp_insert_knot(h1, uk1, patch.u_degree, ub)
    iu0 = int(np.searchsorted(uk2, ua - 1.0e-14, side="left"))
    iu1 = int(np.searchsorted(uk2, ub + 1.0e-14, side="right"))
    sub_uk = uk2[iu0:iu1].copy()
    sub_uk[: patch.u_degree + 1] = ua
    sub_uk[-(patch.u_degree + 1) :] = ub
    nu_sub = sub_uk.shape[0] - patch.u_degree - 1
    hu_sub = h2[iu0 : iu0 + nu_sub]

    hv_in = np.swapaxes(hu_sub, 0, 1)
    h3, vk1 = _clamp_insert_knot(hv_in, v_kn, patch.v_degree, va)
    h4, vk2 = _clamp_insert_knot(h3, vk1, patch.v_degree, vb)
    iv0 = int(np.searchsorted(vk2, va - 1.0e-14, side="left"))
    iv1 = int(np.searchsorted(vk2, vb + 1.0e-14, side="right"))
    sub_vk = vk2[iv0:iv1].copy()
    sub_vk[: patch.v_degree + 1] = va
    sub_vk[-(patch.v_degree + 1) :] = vb
    nv_sub = sub_vk.shape[0] - patch.v_degree - 1
    sub_h = np.swapaxes(h4[iv0 : iv0 + nv_sub], 0, 1)  # (nu_sub, nv_sub, 4)
    sub_w = sub_h[:, :, 3]
    if not np.all(sub_w > 0.0):
        return None
    sub_patch = BSplineSurfacePatch(
        sub_h[:, :, :3] / sub_w[:, :, None],
        sub_w,
        sub_uk,
        sub_vk,
        patch.u_degree,
        patch.v_degree,
    )
    spans = _bspline_bezier_spans_2d(sub_patch)
    if not spans:
        return None
    p_lo = np.full((3,), np.inf, dtype=np.float64)
    p_hi = np.full((3,), -np.inf, dtype=np.float64)
    su_lo = np.full((3,), np.inf, dtype=np.float64)
    su_hi = np.full((3,), -np.inf, dtype=np.float64)
    sv_lo = np.full((3,), np.inf, dtype=np.float64)
    sv_hi = np.full((3,), -np.inf, dtype=np.float64)
    for su0, su1, sv0, sv1, bc, bw in spans:
        bh = bc * bw[:, :, None]
        jb = _iv_bezier_rational_jet_box_2d(
            bh, bh, bw, bw, 1.0 / (su1 - su0), 1.0 / (sv1 - sv0)
        )
        if jb is None:
            return None
        p_lo = np.minimum(p_lo, jb[0])
        p_hi = np.maximum(p_hi, jb[1])
        su_lo = np.minimum(su_lo, jb[2])
        su_hi = np.maximum(su_hi, jb[3])
        sv_lo = np.minimum(sv_lo, jb[4])
        sv_hi = np.maximum(sv_hi, jb[5])
    return p_lo, p_hi, su_lo, su_hi, sv_lo, sv_hi


def _bspline_subpatch_jet2_box_2d(
    patch: BSplineSurfacePatch,
    u_lo: float,
    u_hi: float,
    v_lo: float,
    v_hi: float,
    /,
) -> (
    tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]
    | None
):
    """Outward-rounded 2nd-order jet box ``(p, su, sv, suu, suv, svv)`` for non-rational B-spline."""
    w = np.asarray(patch.weights, dtype=np.float64)
    if not np.allclose(w, 1.0, rtol=0.0, atol=1.0e-14):
        return None
    u_kn = np.asarray(patch.u_knots, dtype=np.float64)
    v_kn = np.asarray(patch.v_knots, dtype=np.float64)
    u_min = float(u_kn[patch.u_degree])
    u_max = float(u_kn[patch.control_points.shape[0]])
    v_min = float(v_kn[patch.v_degree])
    v_max = float(v_kn[patch.control_points.shape[1]])
    if (
        u_lo < u_min - 1.0e-12
        or u_hi > u_max + 1.0e-12
        or v_lo < v_min - 1.0e-12
        or v_hi > v_max + 1.0e-12
    ):
        return None
    ua = float(np.clip(u_lo, u_min, u_max))
    ub = float(np.clip(u_hi, u_min, u_max))
    va = float(np.clip(v_lo, v_min, v_max))
    vb = float(np.clip(v_hi, v_min, v_max))
    if ub - ua <= 1.0e-14:
        ua = max(u_min, ua - 1.0e-12)
        ub = min(u_max, ub + 1.0e-12)
    if vb - va <= 1.0e-14:
        va = max(v_min, va - 1.0e-12)
        vb = min(v_max, vb + 1.0e-12)
    ctrl = np.asarray(patch.control_points, dtype=np.float64)
    homo = np.concatenate(
        (ctrl, np.ones(ctrl.shape[:2] + (1,), dtype=np.float64)), axis=-1
    )
    h1, uk1 = _clamp_insert_knot(homo, u_kn, patch.u_degree, ua)
    h2, uk2 = _clamp_insert_knot(h1, uk1, patch.u_degree, ub)
    iu0 = int(np.searchsorted(uk2, ua - 1.0e-14, side="left"))
    iu1 = int(np.searchsorted(uk2, ub + 1.0e-14, side="right"))
    sub_uk = uk2[iu0:iu1].copy()
    sub_uk[: patch.u_degree + 1] = ua
    sub_uk[-(patch.u_degree + 1) :] = ub
    nu_sub = sub_uk.shape[0] - patch.u_degree - 1
    hu_sub = h2[iu0 : iu0 + nu_sub]

    hv_in = np.swapaxes(hu_sub, 0, 1)
    h3, vk1 = _clamp_insert_knot(hv_in, v_kn, patch.v_degree, va)
    h4, vk2 = _clamp_insert_knot(h3, vk1, patch.v_degree, vb)
    iv0 = int(np.searchsorted(vk2, va - 1.0e-14, side="left"))
    iv1 = int(np.searchsorted(vk2, vb + 1.0e-14, side="right"))
    sub_vk = vk2[iv0:iv1].copy()
    sub_vk[: patch.v_degree + 1] = va
    sub_vk[-(patch.v_degree + 1) :] = vb
    nv_sub = sub_vk.shape[0] - patch.v_degree - 1
    sub_c = np.swapaxes(h4[iv0 : iv0 + nv_sub, :, :3], 0, 1)
    sub_patch = BSplineSurfacePatch(
        sub_c,
        np.ones(sub_c.shape[:2], dtype=np.float64),
        sub_uk,
        sub_vk,
        patch.u_degree,
        patch.v_degree,
    )
    spans = _bspline_bezier_spans_2d(sub_patch)
    if not spans:
        return None
    p_lo = np.full((3,), np.inf, dtype=np.float64)
    p_hi = np.full((3,), -np.inf, dtype=np.float64)
    su_lo = np.full((3,), np.inf, dtype=np.float64)
    su_hi = np.full((3,), -np.inf, dtype=np.float64)
    sv_lo = np.full((3,), np.inf, dtype=np.float64)
    sv_hi = np.full((3,), -np.inf, dtype=np.float64)
    suu_lo = np.full((3,), np.inf, dtype=np.float64)
    suu_hi = np.full((3,), -np.inf, dtype=np.float64)
    suv_lo = np.full((3,), np.inf, dtype=np.float64)
    suv_hi = np.full((3,), -np.inf, dtype=np.float64)
    svv_lo = np.full((3,), np.inf, dtype=np.float64)
    svv_hi = np.full((3,), -np.inf, dtype=np.float64)
    du = patch.u_degree
    dv = patch.v_degree
    zero3 = np.zeros((3,), dtype=np.float64)
    for su0, su1, sv0, sv1, bc, _ in spans:
        inv_u_lo = math.nextafter(1.0 / (su1 - su0), -math.inf)
        inv_u_hi = math.nextafter(1.0 / (su1 - su0), math.inf)
        inv_v_lo = math.nextafter(1.0 / (sv1 - sv0), -math.inf)
        inv_v_hi = math.nextafter(1.0 / (sv1 - sv0), math.inf)
        p_lo = np.minimum(p_lo, np.nextafter(np.min(bc, axis=(0, 1)), -np.inf))
        p_hi = np.maximum(p_hi, np.nextafter(np.max(bc, axis=(0, 1)), np.inf))
        du_c_lo, du_c_hi = _iv_sub(bc[1:], bc[1:], bc[:-1], bc[:-1])
        u_sc_lo, u_sc_hi = _iv_mul(float(du), float(du), inv_u_lo, inv_u_hi)
        bu_lo, bu_hi = _iv_mul(u_sc_lo, u_sc_hi, du_c_lo, du_c_hi)
        su_lo = np.minimum(su_lo, np.min(bu_lo, axis=(0, 1)))
        su_hi = np.maximum(su_hi, np.max(bu_hi, axis=(0, 1)))

        dv_c_lo, dv_c_hi = _iv_sub(bc[:, 1:], bc[:, 1:], bc[:, :-1], bc[:, :-1])
        v_sc_lo, v_sc_hi = _iv_mul(float(dv), float(dv), inv_v_lo, inv_v_hi)
        bv_lo, bv_hi = _iv_mul(v_sc_lo, v_sc_hi, dv_c_lo, dv_c_hi)
        sv_lo = np.minimum(sv_lo, np.min(bv_lo, axis=(0, 1)))
        sv_hi = np.maximum(sv_hi, np.max(bv_hi, axis=(0, 1)))

        if du >= 2:
            d2u_lo, d2u_hi = _iv_sub(du_c_lo[1:], du_c_hi[1:], du_c_lo[:-1], du_c_hi[:-1])
            uu_sc_lo, uu_sc_hi = _iv_mul(
                float(du * (du - 1)),
                float(du * (du - 1)),
                *_iv_mul(inv_u_lo, inv_u_hi, inv_u_lo, inv_u_hi),
            )
            buu_lo, buu_hi = _iv_mul(uu_sc_lo, uu_sc_hi, d2u_lo, d2u_hi)
            suu_lo = np.minimum(suu_lo, np.min(buu_lo, axis=(0, 1)))
            suu_hi = np.maximum(suu_hi, np.max(buu_hi, axis=(0, 1)))
        else:
            suu_lo = np.minimum(suu_lo, zero3)
            suu_hi = np.maximum(suu_hi, zero3)

        if du >= 1 and dv >= 1:
            duv_lo, duv_hi = _iv_sub(
                du_c_lo[:, 1:], du_c_hi[:, 1:], du_c_lo[:, :-1], du_c_hi[:, :-1]
            )
            uv_sc_lo, uv_sc_hi = _iv_mul(
                float(du * dv),
                float(du * dv),
                *_iv_mul(inv_u_lo, inv_u_hi, inv_v_lo, inv_v_hi),
            )
            buv_lo, buv_hi = _iv_mul(uv_sc_lo, uv_sc_hi, duv_lo, duv_hi)
            suv_lo = np.minimum(suv_lo, np.min(buv_lo, axis=(0, 1)))
            suv_hi = np.maximum(suv_hi, np.max(buv_hi, axis=(0, 1)))
        else:
            suv_lo = np.minimum(suv_lo, zero3)
            suv_hi = np.maximum(suv_hi, zero3)

        if dv >= 2:
            d2v_lo, d2v_hi = _iv_sub(
                dv_c_lo[:, 1:], dv_c_hi[:, 1:], dv_c_lo[:, :-1], dv_c_hi[:, :-1]
            )
            vv_sc_lo, vv_sc_hi = _iv_mul(
                float(dv * (dv - 1)),
                float(dv * (dv - 1)),
                *_iv_mul(inv_v_lo, inv_v_hi, inv_v_lo, inv_v_hi),
            )
            bvv_lo, bvv_hi = _iv_mul(vv_sc_lo, vv_sc_hi, d2v_lo, d2v_hi)
            svv_lo = np.minimum(svv_lo, np.min(bvv_lo, axis=(0, 1)))
            svv_hi = np.maximum(svv_hi, np.max(bvv_hi, axis=(0, 1)))
        else:
            svv_lo = np.minimum(svv_lo, zero3)
            svv_hi = np.maximum(svv_hi, zero3)

    return (
        p_lo,
        p_hi,
        su_lo,
        su_hi,
        sv_lo,
        sv_hi,
        suu_lo,
        suu_hi,
        suv_lo,
        suv_hi,
        svv_lo,
        svv_hi,
    )


def _iv_bezier_split_axis0(
    lo: np.ndarray, hi: np.ndarray, t: float, /
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Outward-rounded de Casteljau split of an interval Bezier net along axis 0 at ``t``."""
    d = lo.shape[0] - 1
    w_lo = lo.copy()
    w_hi = hi.copy()
    l_lo = np.empty_like(lo)
    l_hi = np.empty_like(hi)
    r_lo = np.empty_like(lo)
    r_hi = np.empty_like(hi)
    omt_lo = math.nextafter(1.0 - t, -math.inf)
    omt_hi = math.nextafter(1.0 - t, math.inf)
    for r in range(d + 1):
        l_lo[r] = w_lo[0]
        l_hi[r] = w_hi[0]
        r_lo[d - r] = w_lo[d - r]
        r_hi[d - r] = w_hi[d - r]
        if r < d:
            a_lo, a_hi = _iv_mul(omt_lo, omt_hi, w_lo[: d - r], w_hi[: d - r])
            b_lo, b_hi = _iv_mul(t, t, w_lo[1 : d - r + 1], w_hi[1 : d - r + 1])
            w_lo[: d - r] = np.nextafter(a_lo + b_lo, -np.inf)
            w_hi[: d - r] = np.nextafter(a_hi + b_hi, np.inf)
    return (l_lo, l_hi), (r_lo, r_hi)


def _iv_bezier_clip_axis0(
    lo: np.ndarray, hi: np.ndarray, a: float, b: float, /
) -> tuple[np.ndarray, np.ndarray]:
    """Outward-rounded de Casteljau clip of an interval Bezier net along axis 0 to ``[a, b]``."""
    a_c = float(np.clip(a, 0.0, 1.0))
    b_c = float(np.clip(b, a_c, 1.0))
    if a_c <= 0.0 and b_c >= 1.0:
        return lo, hi
    if a_c <= 0.5:
        _, (r_lo, r_hi) = (
            _iv_bezier_split_axis0(lo, hi, a_c) if a_c > 0.0 else ((lo, hi), (lo, hi))
        )
        if b_c >= 1.0:
            return r_lo, r_hi
        t_rel = (b_c - a_c) / (1.0 - a_c)
        (sub_lo, sub_hi), _ = _iv_bezier_split_axis0(r_lo, r_hi, t_rel)
        return sub_lo, sub_hi
    (l_lo, l_hi), _ = (
        _iv_bezier_split_axis0(lo, hi, b_c) if b_c < 1.0 else ((lo, hi), (lo, hi))
    )
    if a_c <= 0.0:
        return l_lo, l_hi
    t_rel = a_c / b_c
    _, (sub_lo, sub_hi) = _iv_bezier_split_axis0(l_lo, l_hi, t_rel)
    return sub_lo, sub_hi


def _bezier_spans_jet2_box_2d(
    spans: Sequence[tuple[float, float, float, float, np.ndarray, np.ndarray]],
    du: int,
    dv: int,
    u_lo: float,
    u_hi: float,
    v_lo: float,
    v_hi: float,
    /,
) -> (
    tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]
    | None
):
    """Fast outward-rounded 2nd-order jet box from pre-extracted non-rational Bezier spans."""
    p_lo = np.full((3,), np.inf, dtype=np.float64)
    p_hi = np.full((3,), -np.inf, dtype=np.float64)
    su_lo = np.full((3,), np.inf, dtype=np.float64)
    su_hi = np.full((3,), -np.inf, dtype=np.float64)
    sv_lo = np.full((3,), np.inf, dtype=np.float64)
    sv_hi = np.full((3,), -np.inf, dtype=np.float64)
    suu_lo = np.full((3,), np.inf, dtype=np.float64)
    suu_hi = np.full((3,), -np.inf, dtype=np.float64)
    suv_lo = np.full((3,), np.inf, dtype=np.float64)
    suv_hi = np.full((3,), -np.inf, dtype=np.float64)
    svv_lo = np.full((3,), np.inf, dtype=np.float64)
    svv_hi = np.full((3,), -np.inf, dtype=np.float64)
    zero3 = np.zeros((3,), dtype=np.float64)
    hit = False
    u_deg_pt = (u_hi - u_lo) <= 1.0e-14
    v_deg_pt = (v_hi - v_lo) <= 1.0e-14
    for su0, su1, sv0, sv1, bc, _ in spans:
        if u_deg_pt:
            if su1 < u_lo - 1.0e-14 or su0 > u_hi + 1.0e-14:
                continue
        elif su1 <= u_lo + 1.0e-14 or su0 >= u_hi - 1.0e-14:
            continue
        if v_deg_pt:
            if sv1 < v_lo - 1.0e-14 or sv0 > v_hi + 1.0e-14:
                continue
        elif sv1 <= v_lo + 1.0e-14 or sv0 >= v_hi - 1.0e-14:
            continue
        ua = max(su0, u_lo)
        ub = min(su1, u_hi)
        va = max(sv0, v_lo)
        vb = min(sv1, v_hi)
        if ub - ua <= 1.0e-10:
            # Tiny overlap or point query: soundly use full enclosing span derivatives (no 1/h^2 blowup)
            ua, ub = su0, su1
        if vb - va <= 1.0e-10:
            va, vb = sv0, sv1
        if ub <= ua or vb <= va:
            continue
        hit = True
        au = (ua - su0) / (su1 - su0)
        bu = (ub - su0) / (su1 - su0)
        av = (va - sv0) / (sv1 - sv0)
        bv = (vb - sv0) / (sv1 - sv0)
        c_lo, c_hi = _iv_bezier_clip_axis0(bc, bc, au, bu)
        c_lo, c_hi = _iv_bezier_clip_axis0(
            np.swapaxes(c_lo, 0, 1), np.swapaxes(c_hi, 0, 1), av, bv
        )
        c_lo = np.swapaxes(c_lo, 0, 1)
        c_hi = np.swapaxes(c_hi, 0, 1)

        inv_u_lo = math.nextafter(1.0 / (ub - ua), -math.inf)
        inv_u_hi = math.nextafter(1.0 / (ub - ua), math.inf)
        inv_v_lo = math.nextafter(1.0 / (vb - va), -math.inf)
        inv_v_hi = math.nextafter(1.0 / (vb - va), math.inf)
        p_lo = np.minimum(p_lo, np.min(c_lo, axis=(0, 1)))
        p_hi = np.maximum(p_hi, np.max(c_hi, axis=(0, 1)))

        du_c_lo, du_c_hi = _iv_sub(c_lo[1:], c_hi[1:], c_lo[:-1], c_hi[:-1])
        u_sc_lo, u_sc_hi = _iv_mul(float(du), float(du), inv_u_lo, inv_u_hi)
        bu_lo, bu_hi = _iv_mul(u_sc_lo, u_sc_hi, du_c_lo, du_c_hi)
        su_lo = np.minimum(su_lo, np.min(bu_lo, axis=(0, 1)))
        su_hi = np.maximum(su_hi, np.max(bu_hi, axis=(0, 1)))

        dv_c_lo, dv_c_hi = _iv_sub(c_lo[:, 1:], c_hi[:, 1:], c_lo[:, :-1], c_hi[:, :-1])
        v_sc_lo, v_sc_hi = _iv_mul(float(dv), float(dv), inv_v_lo, inv_v_hi)
        bv_lo, bv_hi = _iv_mul(v_sc_lo, v_sc_hi, dv_c_lo, dv_c_hi)
        sv_lo = np.minimum(sv_lo, np.min(bv_lo, axis=(0, 1)))
        sv_hi = np.maximum(sv_hi, np.max(bv_hi, axis=(0, 1)))

        if du >= 2:
            d2u_lo, d2u_hi = _iv_sub(du_c_lo[1:], du_c_hi[1:], du_c_lo[:-1], du_c_hi[:-1])
            uu_sc_lo, uu_sc_hi = _iv_mul(
                float(du * (du - 1)),
                float(du * (du - 1)),
                *_iv_mul(inv_u_lo, inv_u_hi, inv_u_lo, inv_u_hi),
            )
            buu_lo, buu_hi = _iv_mul(uu_sc_lo, uu_sc_hi, d2u_lo, d2u_hi)
            suu_lo = np.minimum(suu_lo, np.min(buu_lo, axis=(0, 1)))
            suu_hi = np.maximum(suu_hi, np.max(buu_hi, axis=(0, 1)))
        else:
            suu_lo = np.minimum(suu_lo, zero3)
            suu_hi = np.maximum(suu_hi, zero3)

        if du >= 1 and dv >= 1:
            duv_lo, duv_hi = _iv_sub(
                du_c_lo[:, 1:], du_c_hi[:, 1:], du_c_lo[:, :-1], du_c_hi[:, :-1]
            )
            uv_sc_lo, uv_sc_hi = _iv_mul(
                float(du * dv),
                float(du * dv),
                *_iv_mul(inv_u_lo, inv_u_hi, inv_v_lo, inv_v_hi),
            )
            buv_lo, buv_hi = _iv_mul(uv_sc_lo, uv_sc_hi, duv_lo, duv_hi)
            suv_lo = np.minimum(suv_lo, np.min(buv_lo, axis=(0, 1)))
            suv_hi = np.maximum(suv_hi, np.max(buv_hi, axis=(0, 1)))
        else:
            suv_lo = np.minimum(suv_lo, zero3)
            suv_hi = np.maximum(suv_hi, zero3)

        if dv >= 2:
            d2v_lo, d2v_hi = _iv_sub(
                dv_c_lo[:, 1:], dv_c_hi[:, 1:], dv_c_lo[:, :-1], dv_c_hi[:, :-1]
            )
            vv_sc_lo, vv_sc_hi = _iv_mul(
                float(dv * (dv - 1)),
                float(dv * (dv - 1)),
                *_iv_mul(inv_v_lo, inv_v_hi, inv_v_lo, inv_v_hi),
            )
            bvv_lo, bvv_hi = _iv_mul(vv_sc_lo, vv_sc_hi, d2v_lo, d2v_hi)
            svv_lo = np.minimum(svv_lo, np.min(bvv_lo, axis=(0, 1)))
            svv_hi = np.maximum(svv_hi, np.max(bvv_hi, axis=(0, 1)))
        else:
            svv_lo = np.minimum(svv_lo, zero3)
            svv_hi = np.maximum(svv_hi, zero3)
    if not hit:
        return None
    return (
        p_lo,
        p_hi,
        su_lo,
        su_hi,
        sv_lo,
        sv_hi,
        suu_lo,
        suu_hi,
        suv_lo,
        suv_hi,
        svv_lo,
        svv_hi,
    )


def _analytic_patch_jet_box_2d(
    patch: AbstractSurfacePatch,
    u_lo: float,
    u_hi: float,
    v_lo: float,
    v_hi: float,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Outward-rounded 3-vector box bounds ``(p, su, sv)`` for analytic or B-spline patches."""
    if isinstance(patch, BSplineSurfacePatch):
        return _bspline_subpatch_box_2d(patch, u_lo, u_hi, v_lo, v_hi)

    def _cos_sin_iv(
        a: float, b: float
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        if b - a >= 2.0 * math.pi:
            return (-1.0, 1.0), (-1.0, 1.0)
        ca, cb = math.cos(a), math.cos(b)
        sa, sb = math.sin(a), math.sin(b)
        c_lo, c_hi = min(ca, cb), max(ca, cb)
        s_lo, s_hi = min(sa, sb), max(sa, sb)
        # Check critical points k*pi/2 in [a, b]
        k_start = math.ceil(a / (0.5 * math.pi))
        k_end = math.floor(b / (0.5 * math.pi))
        for k in range(k_start, k_end + 1):
            rem = k % 4
            if rem == 0:
                c_hi = 1.0
            elif rem == 1:
                s_hi = 1.0
            elif rem == 2:
                c_lo = -1.0
            else:
                s_lo = -1.0
        return (
            max(-1.0, math.nextafter(c_lo, -math.inf)),
            min(1.0, math.nextafter(c_hi, math.inf)),
        ), (
            max(-1.0, math.nextafter(s_lo, -math.inf)),
            min(1.0, math.nextafter(s_hi, math.inf)),
        )

    if isinstance(patch, PlanePatch):
        o = np.asarray(patch.origin, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        t1_lo, t1_hi = _iv_mul(u_lo, u_hi, e1, e1)
        t2_lo, t2_hi = _iv_mul(v_lo, v_hi, e2, e2)
        p_lo, p_hi = _iv_sum(
            np.stack((o, t1_lo, t2_lo), axis=0),
            np.stack((o, t1_hi, t2_hi), axis=0),
            0,
        )
        return p_lo, p_hi, e1, e1, e2, e2
    if isinstance(patch, CylinderPatch):
        o = np.asarray(patch.origin, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        ax = np.asarray(patch.axis, dtype=np.float64)
        r = float(np.asarray(patch.radius, dtype=np.float64))
        (c_lo, c_hi), (s_lo, s_hi) = _cos_sin_iv(u_lo, u_hi)
        rc_lo, rc_hi = _iv_mul(r, r, c_lo, c_hi)
        rs_lo, rs_hi = _iv_mul(r, r, s_lo, s_hi)
        t1_lo, t1_hi = _iv_mul(rc_lo, rc_hi, e1, e1)
        t2_lo, t2_hi = _iv_mul(rs_lo, rs_hi, e2, e2)
        t3_lo, t3_hi = _iv_mul(v_lo, v_hi, ax, ax)
        p_lo, p_hi = _iv_sum(
            np.stack((o, t1_lo, t2_lo, t3_lo), axis=0),
            np.stack((o, t1_hi, t2_hi, t3_hi), axis=0),
            0,
        )
        su1_lo, su1_hi = _iv_mul(-rs_hi, -rs_lo, e1, e1)
        su2_lo, su2_hi = _iv_mul(rc_lo, rc_hi, e2, e2)
        su_lo, su_hi = _iv_sum(
            np.stack((su1_lo, su2_lo), axis=0), np.stack((su1_hi, su2_hi), axis=0), 0
        )
        return p_lo, p_hi, su_lo, su_hi, ax, ax
    if isinstance(patch, ConePatch):
        o = np.asarray(patch.origin, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        ax = np.asarray(patch.axis, dtype=np.float64)
        r0 = float(np.asarray(patch.reference_radius, dtype=np.float64))
        ang = float(np.asarray(patch.semi_angle, dtype=np.float64))
        tan_a = math.tan(ang)
        tan_lo, tan_hi = math.nextafter(tan_a, -math.inf), math.nextafter(tan_a, math.inf)
        vt_lo, vt_hi = _iv_mul(v_lo, v_hi, tan_lo, tan_hi)
        rad_lo = math.nextafter(r0 + float(vt_lo), -math.inf)
        rad_hi = math.nextafter(r0 + float(vt_hi), math.inf)
        (c_lo, c_hi), (s_lo, s_hi) = _cos_sin_iv(u_lo, u_hi)
        rc_lo, rc_hi = _iv_mul(rad_lo, rad_hi, c_lo, c_hi)
        rs_lo, rs_hi = _iv_mul(rad_lo, rad_hi, s_lo, s_hi)
        t1_lo, t1_hi = _iv_mul(rc_lo, rc_hi, e1, e1)
        t2_lo, t2_hi = _iv_mul(rs_lo, rs_hi, e2, e2)
        t3_lo, t3_hi = _iv_mul(v_lo, v_hi, ax, ax)
        p_lo, p_hi = _iv_sum(
            np.stack((o, t1_lo, t2_lo, t3_lo), axis=0),
            np.stack((o, t1_hi, t2_hi, t3_hi), axis=0),
            0,
        )
        su1_lo, su1_hi = _iv_mul(-rs_hi, -rs_lo, e1, e1)
        su2_lo, su2_hi = _iv_mul(rc_lo, rc_hi, e2, e2)
        su_lo, su_hi = _iv_sum(
            np.stack((su1_lo, su2_lo), axis=0), np.stack((su1_hi, su2_hi), axis=0), 0
        )
        tc_lo, tc_hi = _iv_mul(tan_lo, tan_hi, c_lo, c_hi)
        ts_lo, ts_hi = _iv_mul(tan_lo, tan_hi, s_lo, s_hi)
        sv1_lo, sv1_hi = _iv_mul(tc_lo, tc_hi, e1, e1)
        sv2_lo, sv2_hi = _iv_mul(ts_lo, ts_hi, e2, e2)
        sv_lo, sv_hi = _iv_sum(
            np.stack((sv1_lo, sv2_lo, ax), axis=0),
            np.stack((sv1_hi, sv2_hi, ax), axis=0),
            0,
        )
        return p_lo, p_hi, su_lo, su_hi, sv_lo, sv_hi
    if isinstance(patch, SpherePatch):
        c = np.asarray(patch.center, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        ax = np.asarray(patch.axis, dtype=np.float64)
        r = float(np.asarray(patch.radius, dtype=np.float64))
        (cu_lo, cu_hi), (su_lo_s, su_hi_s) = _cos_sin_iv(u_lo, u_hi)
        (cv_lo, cv_hi), (sv_lo_s, sv_hi_s) = _cos_sin_iv(v_lo, v_hi)
        rc_lo, rc_hi = _iv_mul(r, r, cv_lo, cv_hi)
        rs_lo, rs_hi = _iv_mul(r, r, sv_lo_s, sv_hi_s)
        c1_lo, c1_hi = _iv_mul(rc_lo, rc_hi, cu_lo, cu_hi)
        c2_lo, c2_hi = _iv_mul(rc_lo, rc_hi, su_lo_s, su_hi_s)
        t1_lo, t1_hi = _iv_mul(c1_lo, c1_hi, e1, e1)
        t2_lo, t2_hi = _iv_mul(c2_lo, c2_hi, e2, e2)
        t3_lo, t3_hi = _iv_mul(rs_lo, rs_hi, ax, ax)
        p_lo, p_hi = _iv_sum(
            np.stack((c, t1_lo, t2_lo, t3_lo), axis=0),
            np.stack((c, t1_hi, t2_hi, t3_hi), axis=0),
            0,
        )
        du1_lo, du1_hi = _iv_mul(-c2_hi, -c2_lo, e1, e1)
        du2_lo, du2_hi = _iv_mul(c1_lo, c1_hi, e2, e2)
        su_lo, su_hi = _iv_sum(
            np.stack((du1_lo, du2_lo), axis=0), np.stack((du1_hi, du2_hi), axis=0), 0
        )
        d1_lo, d1_hi = _iv_mul(-rs_hi, -rs_lo, cu_lo, cu_hi)
        d2_lo, d2_hi = _iv_mul(-rs_hi, -rs_lo, su_lo_s, su_hi_s)
        dv1_lo, dv1_hi = _iv_mul(d1_lo, d1_hi, e1, e1)
        dv2_lo, dv2_hi = _iv_mul(d2_lo, d2_hi, e2, e2)
        dv3_lo, dv3_hi = _iv_mul(rc_lo, rc_hi, ax, ax)
        sv_lo, sv_hi = _iv_sum(
            np.stack((dv1_lo, dv2_lo, dv3_lo), axis=0),
            np.stack((dv1_hi, dv2_hi, dv3_hi), axis=0),
            0,
        )
        return p_lo, p_hi, su_lo, su_hi, sv_lo, sv_hi
    return None


def _extract_single_bezier_subpatch(
    patch: BSplineSurfacePatch,
    u_lo: float,
    u_hi: float,
    v_lo: float,
    v_hi: float,
    /,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract exact single-span Bezier (controls, weights) over ``[u_lo, u_hi] x [v_lo, v_hi]``."""
    u_kn = np.asarray(patch.u_knots, dtype=np.float64)
    v_kn = np.asarray(patch.v_knots, dtype=np.float64)
    u_min = float(u_kn[patch.u_degree])
    u_max = float(u_kn[patch.control_points.shape[0]])
    v_min = float(v_kn[patch.v_degree])
    v_max = float(v_kn[patch.control_points.shape[1]])
    if (
        u_lo < u_min - 1.0e-12
        or u_hi > u_max + 1.0e-12
        or v_lo < v_min - 1.0e-12
        or v_hi > v_max + 1.0e-12
    ):
        return None
    ua = float(np.clip(u_lo, u_min, u_max))
    ub = float(np.clip(u_hi, u_min, u_max))
    va = float(np.clip(v_lo, v_min, v_max))
    vb = float(np.clip(v_hi, v_min, v_max))
    if ub - ua <= 1.0e-14 or vb - va <= 1.0e-14:
        return None
    ctrl = np.asarray(patch.control_points, dtype=np.float64)
    w = np.asarray(patch.weights, dtype=np.float64)
    homo = np.concatenate((ctrl * w[:, :, None], w[:, :, None]), axis=-1)
    h1, uk1 = _clamp_insert_knot(homo, u_kn, patch.u_degree, ua)
    h2, uk2 = _clamp_insert_knot(h1, uk1, patch.u_degree, ub)
    iu0 = int(np.searchsorted(uk2, ua - 1.0e-14, side="left"))
    iu1 = int(np.searchsorted(uk2, ub + 1.0e-14, side="right"))
    sub_uk = uk2[iu0:iu1].copy()
    sub_uk[: patch.u_degree + 1] = ua
    sub_uk[-(patch.u_degree + 1) :] = ub
    nu_sub = sub_uk.shape[0] - patch.u_degree - 1
    if nu_sub != patch.u_degree + 1:
        return None
    hu_sub = h2[iu0 : iu0 + nu_sub]
    hv_in = np.swapaxes(hu_sub, 0, 1)
    h3, vk1 = _clamp_insert_knot(hv_in, v_kn, patch.v_degree, va)
    h4, vk2 = _clamp_insert_knot(h3, vk1, patch.v_degree, vb)
    iv0 = int(np.searchsorted(vk2, va - 1.0e-14, side="left"))
    iv1 = int(np.searchsorted(vk2, vb + 1.0e-14, side="right"))
    sub_vk = vk2[iv0:iv1].copy()
    sub_vk[: patch.v_degree + 1] = va
    sub_vk[-(patch.v_degree + 1) :] = vb
    nv_sub = sub_vk.shape[0] - patch.v_degree - 1
    if nv_sub != patch.v_degree + 1:
        return None
    sub_h = np.swapaxes(h4[iv0 : iv0 + nv_sub], 0, 1)
    sub_w = sub_h[:, :, 3]
    if not np.all(sub_w > 0.0):
        return None
    return sub_h[:, :, :3] / sub_w[:, :, None], sub_w


def _iv_bernstein_rational_normal_2d(
    h_lo: np.ndarray,
    h_hi: np.ndarray,
    w_lo: np.ndarray,
    w_hi: np.ndarray,
    is_poly: bool,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 2D Bernstein outward-rounded surface normal vector field (positive scalar multiple)."""
    pu = h_lo.shape[0] - 1
    pv = h_lo.shape[1] - 1
    if is_poly:
        du_lo, du_hi = _iv_mul(
            float(pu),
            float(pu),
            *_iv_sub(h_lo[1:, :], h_hi[1:, :], h_lo[:-1, :], h_hi[:-1, :]),
        )
        dv_lo, dv_hi = _iv_mul(
            float(pv),
            float(pv),
            *_iv_sub(h_lo[:, 1:], h_hi[:, 1:], h_lo[:, :-1], h_hi[:, :-1]),
        )
        return _iv_bernstein_cross_2d_fast(du_lo, du_hi, dv_lo, dv_hi)
    # Shift by midpoint for exact cancellation on constant-coordinate axes
    inv_wc_lo = np.nextafter(1.0 / w_hi, -np.inf)
    inv_wc_hi = np.nextafter(1.0 / w_lo, np.inf)
    pc_lo, pc_hi = _iv_mul(h_lo, h_hi, inv_wc_lo[:, :, None], inv_wc_hi[:, :, None])
    p_mid = 0.5 * (np.min(pc_lo, axis=(0, 1)) + np.max(pc_hi, axis=(0, 1)))
    sh_lo, sh_hi = _iv_mul(
        w_lo[:, :, None], w_hi[:, :, None], p_mid[None, None, :], p_mid[None, None, :]
    )
    ht_lo, ht_hi = _iv_sub(h_lo, h_hi, sh_lo, sh_hi)
    htu_lo, htu_hi = _iv_mul(
        float(pu),
        float(pu),
        *_iv_sub(ht_lo[1:, :], ht_hi[1:, :], ht_lo[:-1, :], ht_hi[:-1, :]),
    )
    htv_lo, htv_hi = _iv_mul(
        float(pv),
        float(pv),
        *_iv_sub(ht_lo[:, 1:], ht_hi[:, 1:], ht_lo[:, :-1], ht_hi[:, :-1]),
    )
    wu_lo, wu_hi = _iv_mul(
        float(pu),
        float(pu),
        *_iv_sub(w_lo[1:, :], w_hi[1:, :], w_lo[:-1, :], w_hi[:-1, :]),
    )
    wv_lo, wv_hi = _iv_mul(
        float(pv),
        float(pv),
        *_iv_sub(w_lo[:, 1:], w_hi[:, 1:], w_lo[:, :-1], w_hi[:, :-1]),
    )
    nu_a_lo, nu_a_hi = _iv_bernstein_mul_2d(
        htu_lo, htu_hi, w_lo[:, :, None], w_hi[:, :, None]
    )
    nu_b_lo, nu_b_hi = _iv_bernstein_mul_2d(
        wu_lo[:, :, None], wu_hi[:, :, None], ht_lo, ht_hi
    )
    nu_lo, nu_hi = _iv_sub(nu_a_lo, nu_a_hi, nu_b_lo, nu_b_hi)
    nv_a_lo, nv_a_hi = _iv_bernstein_mul_2d(
        htv_lo, htv_hi, w_lo[:, :, None], w_hi[:, :, None]
    )
    nv_b_lo, nv_b_hi = _iv_bernstein_mul_2d(
        wv_lo[:, :, None], wv_hi[:, :, None], ht_lo, ht_hi
    )
    nv_lo, nv_hi = _iv_sub(nv_a_lo, nv_a_hi, nv_b_lo, nv_b_hi)
    return _iv_bernstein_cross_2d_fast(nu_lo, nu_hi, nv_lo, nv_hi)


def _certify_2d_normal_field_angle(
    n1_lo: np.ndarray, n1_hi: np.ndarray, n2_lo: np.ndarray, n2_hi: np.ndarray, /
) -> float:
    """Continuous whole-domain oriented upper bound on angle(N1(s,r), N2(s,r)) via 2D Bernstein cross/dot."""
    c_lo, c_hi = _iv_bernstein_cross_2d_fast(n1_lo, n1_hi, n2_lo, n2_hi)
    d_lo, _ = _iv_bernstein_dot_2d(n1_lo, n1_hi, n2_lo, n2_hi)
    if not (
        np.all(np.isfinite(c_lo))
        and np.all(np.isfinite(c_hi))
        and np.all(np.isfinite(d_lo))
    ):
        return math.pi
    u_c = float(np.max(_iv_vector_norm_upper(c_lo, c_hi)))
    l_c = _iv_box_norm_lower_3(c_lo, c_hi)
    l_d = float(np.min(d_lo))
    return _interval_atan2_upper(l_c, u_c, l_d)


def _certify_quartic_against_rational_exact_2d(
    cand: BSplineSurfacePatch,
    ref: BSplineSurfacePatch,
    *,
    pos_tol: float,
    jac_lb: float,
) -> tuple[float, float, float]:
    """Exact 2D Bernstein whole-domain recertification of degree-(4 or 5, q) polynomial
    ribbon against degree-(2, q) rational quadratic ribbon on common v-knots."""
    du_c = cand.u_degree
    cand_spans = _bspline_bezier_spans_2d(cand)
    ref_spans = _bspline_bezier_spans_2d(ref)
    if len(cand_spans) != len(ref_spans) or not cand_spans:
        return float("inf"), math.pi, jac_lb

    worst_pos = 0.0
    rail_ang_bound = 0.0
    interior_oriented_ok = True

    def eval_1d_bern(pts: np.ndarray, t: float) -> np.ndarray:
        deg = pts.shape[0] - 1
        om = 1.0 - t
        b = np.asarray(
            [math.comb(deg, i) * (t**i) * (om ** (deg - i)) for i in range(deg + 1)],
            dtype=np.float64,
        )
        return b @ pts

    for (_, _, v0_c, v1_c, bc, _), (_, _, v0_r, v1_r, br, wr) in zip(
        cand_spans, ref_spans, strict=True
    ):
        dv_c = 1.0 / (v1_c - v0_c)
        dv_r = 1.0 / (v1_r - v0_r)
        pv = bc.shape[1] - 1

        # 1. Exact 1D Bernstein G1 rail normal verification along u=0 and u=1
        for u_side in (0, 1):
            if u_side == 0:
                cu_lo, cu_hi = _iv_mul(
                    float(du_c),
                    float(du_c),
                    *_iv_sub(bc[1, :], bc[1, :], bc[0, :], bc[0, :]),
                )
                cv_lo, cv_hi = _iv_mul(
                    float(cand.v_degree) * dv_c,
                    float(cand.v_degree) * dv_c,
                    *_iv_sub(bc[0, 1:], bc[0, 1:], bc[0, :-1], bc[0, :-1]),
                )
                ru_lo, ru_hi = _iv_mul(
                    2.0, 2.0, *_iv_sub(br[1, :], br[1, :], br[0, :], br[0, :])
                )
                rv_lo, rv_hi = _iv_mul(
                    float(ref.v_degree) * dv_r,
                    float(ref.v_degree) * dv_r,
                    *_iv_sub(br[0, 1:], br[0, 1:], br[0, :-1], br[0, :-1]),
                )
                w1_lo, w1_hi = wr[1, :], wr[1, :]
                if float(np.min(w1_lo)) <= 0.0:
                    return float("inf"), math.pi, jac_lb
                ru_w_lo, ru_w_hi = _iv_mul(w1_lo[:, None], w1_hi[:, None], ru_lo, ru_hi)
            else:
                cu_lo, cu_hi = _iv_mul(
                    float(du_c),
                    float(du_c),
                    *_iv_sub(bc[du_c, :], bc[du_c, :], bc[du_c - 1, :], bc[du_c - 1, :]),
                )
                cv_lo, cv_hi = _iv_mul(
                    float(cand.v_degree) * dv_c,
                    float(cand.v_degree) * dv_c,
                    *_iv_sub(bc[du_c, 1:], bc[du_c, 1:], bc[du_c, :-1], bc[du_c, :-1]),
                )
                ru_lo, ru_hi = _iv_mul(
                    2.0, 2.0, *_iv_sub(br[2, :], br[2, :], br[1, :], br[1, :])
                )
                rv_lo, rv_hi = _iv_mul(
                    float(ref.v_degree) * dv_r,
                    float(ref.v_degree) * dv_r,
                    *_iv_sub(br[2, 1:], br[2, 1:], br[2, :-1], br[2, :-1]),
                )
                w1_lo, w1_hi = wr[1, :], wr[1, :]
                if float(np.min(w1_lo)) <= 0.0:
                    return float("inf"), math.pi, jac_lb
                ru_w_lo, ru_w_hi = _iv_mul(w1_lo[:, None], w1_hi[:, None], ru_lo, ru_hi)
            nc_lo, nc_hi = _iv_bernstein_cross_1d(cu_lo, cu_hi, cv_lo, cv_hi)
            nr_lo, nr_hi = _iv_bernstein_cross_1d(ru_w_lo, ru_w_hi, rv_lo, rv_hi)
            rail_ang_bound = max(
                rail_ang_bound,
                _certify_seam_normal_interval_pair(nc_lo, nc_hi, nr_lo, nr_hi),
            )

        # 2. Fit monotone quintic reparameterization u~(u) on [0, 1] matching midpoint slice v=0.5!
        p_mid_c = np.stack([eval_1d_bern(bc[i], 0.5) for i in range(du_c + 1)], axis=0)
        h_r = br * wr[:, :, None]
        h_mid_r = np.stack([eval_1d_bern(h_r[i], 0.5) for i in range(3)], axis=0)
        w_mid_r = np.asarray(
            [float(eval_1d_bern(wr[i : i + 1].T, 0.5)[0]) for i in range(3)],
            dtype=np.float64,
        )

        def closest_u_mid(target_pt: np.ndarray, u_seed: float) -> float:
            u_cur = u_seed
            for _ in range(10):
                om = 1.0 - u_cur
                b0, b1, b2 = om * om, 2.0 * u_cur * om, u_cur * u_cur
                db0, db1, db2 = -2.0 * om, 2.0 * (1.0 - 2.0 * u_cur), 2.0 * u_cur
                wv = b0 * w_mid_r[0] + b1 * w_mid_r[1] + b2 * w_mid_r[2]
                dwv = db0 * w_mid_r[0] + db1 * w_mid_r[1] + db2 * w_mid_r[2]
                hv = b0 * h_mid_r[0] + b1 * h_mid_r[1] + b2 * h_mid_r[2]
                dhv = db0 * h_mid_r[0] + db1 * h_mid_r[1] + db2 * h_mid_r[2]
                pt = hv / wv
                dpt = (dhv - dwv * pt) / wv
                denom = float(np.dot(dpt, dpt))
                if denom <= 1.0e-28:
                    break
                u_next = float(
                    np.clip(u_cur - float(np.dot(pt - target_pt, dpt)) / denom, 0.0, 1.0)
                )
                if abs(u_next - u_cur) <= 1.0e-14:
                    return u_next
                u_cur = u_next
            return u_cur

        # Exact endpoint tangent speed match + interior collocation reparameterization u~(u)!
        # Use degree-7 for quintic cross-sections (~2.7e-8 residual vs ~1e-6 for degree-5).
        p_mid_r = h_mid_r / w_mid_r[:, None]
        du_c0 = float(du_c) * (p_mid_c[1] - p_mid_c[0])
        du_r0 = 2.0 * (w_mid_r[1] / max(1.0e-15, w_mid_r[0])) * (p_mid_r[1] - p_mid_r[0])
        du_c1 = float(du_c) * (p_mid_c[du_c] - p_mid_c[du_c - 1])
        du_r1 = 2.0 * (w_mid_r[1] / max(1.0e-15, w_mid_r[2])) * (p_mid_r[2] - p_mid_r[1])
        spd0 = float(np.linalg.norm(du_c0)) / max(1.0e-15, float(np.linalg.norm(du_r0)))
        spd1 = float(np.linalg.norm(du_c1)) / max(1.0e-15, float(np.linalg.norm(du_r1)))
        a_arr: np.ndarray | None = None
        if du_c >= 5:
            a1_7 = float(np.clip(spd0 / 7.0, 1.0e-3, 0.35))
            a6_7 = float(np.clip(1.0 - spd1 / 7.0, 0.65, 1.0 - 1.0e-3))
            t_pts7 = (0.2, 0.4, 0.6, 0.8)
            mat_7 = np.empty((4, 4), dtype=np.float64)
            rhs_7 = np.empty((4,), dtype=np.float64)
            for row_i, tv in enumerate(t_pts7):
                omv = 1.0 - tv
                b7 = [math.comb(7, k) * (tv**k) * (omv ** (7 - k)) for k in range(8)]
                for col_j in range(4):
                    mat_7[row_i, col_j] = b7[col_j + 2]
                uv = closest_u_mid(eval_1d_bern(p_mid_c, tv), tv)
                rhs_7[row_i] = uv - b7[1] * a1_7 - b7[6] * a6_7 - b7[7]
            mid7 = np.linalg.solve(mat_7, rhs_7)
            cand7 = np.asarray(
                (
                    0.0,
                    a1_7,
                    float(mid7[0]),
                    float(mid7[1]),
                    float(mid7[2]),
                    float(mid7[3]),
                    a6_7,
                    1.0,
                ),
                dtype=np.float64,
            )
            if np.all(np.diff(cand7) > 1.0e-5):
                a_arr = cand7
        if a_arr is None:
            a1 = float(np.clip(spd0 / 5.0, 1.0e-3, 0.45))
            a4 = float(np.clip(1.0 - spd1 / 5.0, 0.55, 1.0 - 1.0e-3))
            u_q1 = closest_u_mid(eval_1d_bern(p_mid_c, 0.25), 0.25)
            u_q3 = closest_u_mid(eval_1d_bern(p_mid_c, 0.75), 0.75)
            t_pts = (0.25, 0.75)
            u_tgts = (u_q1, u_q3)
            mat_a = np.empty((2, 2), dtype=np.float64)
            rhs_a = np.empty((2,), dtype=np.float64)
            for row_i, (tv, uv) in enumerate(zip(t_pts, u_tgts, strict=True)):
                omv = 1.0 - tv
                b5 = [math.comb(5, k) * (tv**k) * (omv ** (5 - k)) for k in range(6)]
                mat_a[row_i, 0] = b5[2]
                mat_a[row_i, 1] = b5[3]
                rhs_a[row_i] = uv - b5[1] * a1 - b5[4] * a4 - b5[5]
            a23 = np.linalg.solve(mat_a, rhs_a)
            a2 = float(np.clip(a23[0], a1 + 1.0e-4, a4 - 2.0e-4))
            a3 = float(np.clip(a23[1], a2 + 1.0e-4, a4 - 1.0e-4))
            a_arr = np.asarray((0.0, a1, a2, a3, a4, 1.0), dtype=np.float64)
        u_deg_a = a_arr.shape[0] - 1
        ones_a = np.ones_like(a_arr)
        om_lo, om_hi = _iv_sub(ones_a, ones_a, a_arr, a_arr)
        b0_lo, b0_hi = _iv_bernstein_mul_1d(om_lo, om_hi, om_lo, om_hi)
        b1_lo, b1_hi = _iv_mul(
            2.0, 2.0, *_iv_bernstein_mul_1d(a_arr, a_arr, om_lo, om_hi)
        )
        b2_lo, b2_hi = _iv_bernstein_mul_1d(a_arr, a_arr, a_arr, a_arr)

        # Shift both surfaces by span midpoint for exact cancellation!
        p_shift = 0.5 * (np.min(bc, axis=(0, 1)) + np.max(bc, axis=(0, 1)))
        bc_sh_lo, bc_sh_hi = _iv_sub(
            bc, bc, p_shift[None, None, :], p_shift[None, None, :]
        )
        br_sh_lo, br_sh_hi = _iv_sub(
            br, br, p_shift[None, None, :], p_shift[None, None, :]
        )
        hr_sh_lo, hr_sh_hi = _iv_mul(br_sh_lo, br_sh_hi, wr[:, :, None], wr[:, :, None])

        # Compose W^(u, v) and H^(u, v) = R(u~(u), v) in exact 2D Bernstein form (degree (2*u_deg_a, pv))!
        w_t0_lo, w_t0_hi = _iv_mul(
            b0_lo[:, None], b0_hi[:, None], wr[0][None, :], wr[0][None, :]
        )
        w_t1_lo, w_t1_hi = _iv_mul(
            b1_lo[:, None], b1_hi[:, None], wr[1][None, :], wr[1][None, :]
        )
        w_t2_lo, w_t2_hi = _iv_mul(
            b2_lo[:, None], b2_hi[:, None], wr[2][None, :], wr[2][None, :]
        )
        what_lo, what_hi = _iv_sum(
            np.stack((w_t0_lo, w_t1_lo, w_t2_lo), axis=0),
            np.stack((w_t0_hi, w_t1_hi, w_t2_hi), axis=0),
            0,
        )
        if float(np.min(what_lo)) <= 0.0:
            return float("inf"), math.pi, jac_lb
        h_t0_lo, h_t0_hi = _iv_mul(
            b0_lo[:, None, None],
            b0_hi[:, None, None],
            hr_sh_lo[0][None, :, :],
            hr_sh_hi[0][None, :, :],
        )
        h_t1_lo, h_t1_hi = _iv_mul(
            b1_lo[:, None, None],
            b1_hi[:, None, None],
            hr_sh_lo[1][None, :, :],
            hr_sh_hi[1][None, :, :],
        )
        h_t2_lo, h_t2_hi = _iv_mul(
            b2_lo[:, None, None],
            b2_hi[:, None, None],
            hr_sh_lo[2][None, :, :],
            hr_sh_hi[2][None, :, :],
        )
        hhat_lo, hhat_hi = _iv_sum(
            np.stack((h_t0_lo, h_t1_lo, h_t2_lo), axis=0),
            np.stack((h_t0_hi, h_t1_hi, h_t2_hi), axis=0),
            0,
        )

        # Exact numerator E_num(u, v) = P_sh(u, v) * W^(u, v) - H^_sh(u, v) of degree (du_c+2*u_deg_a, 2*pv)!
        pw_lo, pw_hi = _iv_bernstein_mul_2d(
            bc_sh_lo, bc_sh_hi, what_lo[:, :, None], what_hi[:, :, None]
        )
        he_lo, he_hi = _iv_bernstein_elevate_2d(
            hhat_lo, hhat_hi, du_c + 2 * u_deg_a, 2 * pv
        )
        e_lo, e_hi = _iv_sub(pw_lo, pw_hi, he_lo, he_hi)

        # Adaptively refine along u (up to 16 splits) for tight certified bound!
        def span_pos_ub(elo: np.ndarray, ehi: np.ndarray, wlo: np.ndarray) -> float:
            wmin = float(np.min(wlo))
            if wmin <= 0.0 or not math.isfinite(wmin):
                return float("inf")
            enum_hi = float(np.max(_iv_vector_norm_upper(elo, ehi)))
            return math.nextafter(enum_hi / wmin, math.inf)

        target_ub = min(0.5 * pos_tol, 1.0e-7) if du_c >= 5 else 0.5 * pos_tol
        span_heap: list[
            tuple[float, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = []
        s_ub0 = span_pos_ub(e_lo, e_hi, what_lo)
        heapq.heappush(span_heap, (-s_ub0, 0, e_lo, e_hi, what_lo, what_hi))
        s_cnt = 1
        for _ in range(16):
            neg_ub, _, elo, ehi, wlo, whi = span_heap[0]
            if -neg_ub <= target_ub:
                break
            heapq.heappop(span_heap)
            (el1, eh1), (el2, eh2) = _iv_split_half_axis0(elo, ehi)
            (wl1, wh1), (wl2, wh2) = _iv_split_half_axis0(wlo, whi)
            for cel, ceh, cwl, cwh in ((el1, eh1, wl1, wh1), (el2, eh2, wl2, wh2)):
                cub = span_pos_ub(cel, ceh, cwl)
                heapq.heappush(span_heap, (-cub, s_cnt, cel, ceh, cwl, cwh))
                s_cnt += 1
        worst_pos = max(worst_pos, -span_heap[0][0])

        # 3. Verify positive interior normal alignment (no inversion!) on 4 u-quarters
        if interior_oriented_ok:
            for q_idx in range(4):
                ua_q = 0.25 * q_idx
                ub_q = 0.25 * (q_idx + 1)
                ut_a = float(eval_1d_bern(a_arr[:, None], ua_q)[0])
                ut_b = float(eval_1d_bern(a_arr[:, None], ub_q)[0])
                c_jb = _bspline_subpatch_box_2d(cand, ua_q, ub_q, v0_c, v1_c)
                r_jb = _bspline_subpatch_box_2d(ref, ut_a, ut_b, v0_r, v1_r)
                if c_jb is None or r_jb is None:
                    interior_oriented_ok = False
                    break
                nc_q_lo, nc_q_hi = _iv_cross_vec3(c_jb[2], c_jb[3], c_jb[4], c_jb[5])
                nr_q_lo, nr_q_hi = _iv_cross_vec3(r_jb[2], r_jb[3], r_jb[4], r_jb[5])
                if (
                    _iv_oriented_angle_upper_vec3(nc_q_lo, nc_q_hi, nr_q_lo, nr_q_hi)
                    >= 0.5 * math.pi
                ):
                    interior_oriented_ok = False
                    break

    final_ang = rail_ang_bound if interior_oriented_ok else math.pi
    return worst_pos, final_ang, jac_lb


def _certify_bspline_ribbon_against_reference(
    cand: BSplineSurfacePatch,
    ref: BSplineSurfacePatch,
    *,
    pos_tol: float,
    ang_tol: float,
    u_map_init: str = "closest_u",
    w_start_u: np.ndarray | None = None,
    w_end_u: np.ndarray | None = None,
    u_grid_ref: np.ndarray | None = None,
    max_splits: int = 768,
) -> tuple[float, float, float]:
    """Continuous whole-domain certification of ``cand`` against ``ref``.

    Uses exact 2D Bernstein polynomial composition on single-span boxes (canceling
    position, derivative, and rotating-normal variation identically!) with outward-rounded
    2D Mean Value Form fallback across knot transitions.
    """
    jac_lb = _certify_bspline_jacobian_lower_bound(cand)
    if jac_lb <= 0.0:
        return float("inf"), math.pi, 0.0

    if u_map_init == "closest_u" and ref.u_degree == 2 and cand.u_degree in (4, 5):
        return _certify_quartic_against_rational_exact_2d(
            cand, ref, pos_tol=pos_tol, jac_lb=jac_lb
        )

    ref_u_kn = np.asarray(ref.u_knots, dtype=np.float64)
    ref_v_kn = np.asarray(ref.v_knots, dtype=np.float64)
    ru_min, ru_max = (
        float(ref_u_kn[ref.u_degree]),
        float(ref_u_kn[ref.control_points.shape[0]]),
    )
    rv_min, rv_max = (
        float(ref_v_kn[ref.v_degree]),
        float(ref_v_kn[ref.control_points.shape[1]]),
    )
    ref_v_interior = sorted(
        set(
            float(k)
            for k in ref_v_kn[ref.v_degree + 1 : ref.control_points.shape[1]]
            if rv_min + 1.0e-12 < float(k) < rv_max - 1.0e-12
        )
    )
    ref_v_all_breaks = [rv_min] + ref_v_interior + [rv_max]
    cand_is_poly = bool(
        np.max(np.abs(np.asarray(cand.weights, dtype=np.float64) - 1.0)) <= 1.0e-14
    )
    ref_is_poly = bool(
        np.max(np.abs(np.asarray(ref.weights, dtype=np.float64) - 1.0)) <= 1.0e-14
    )

    def closest_ref_uv(
        pt: np.ndarray, u_seed: float, v_seed: float, lock_u: bool
    ) -> tuple[float, float]:
        ru = float(np.clip(u_seed, ru_min, ru_max))
        rv = float(np.clip(v_seed, rv_min, rv_max))
        for _ in range(12):
            rp, rdu, rdv, _ = _surface_point_and_normal(
                ref, np.asarray((ru, rv), dtype=np.float64)
            )
            diff = rp - pt
            if lock_u:
                denom = float(np.dot(rdv, rdv))
                if denom <= 1.0e-28:
                    break
                rv_new = float(
                    np.clip(rv - float(np.dot(diff, rdv)) / denom, rv_min, rv_max)
                )
                if abs(rv_new - rv) <= 1.0e-14:
                    return ru, rv_new
                rv = rv_new
            else:
                g0 = float(np.dot(diff, rdu))
                g1 = float(np.dot(diff, rdv))
                a00 = float(np.dot(rdu, rdu))
                a01 = float(np.dot(rdu, rdv))
                a11 = float(np.dot(rdv, rdv))
                det = a00 * a11 - a01 * a01
                if abs(det) <= 1.0e-28:
                    break
                du_s = (a11 * g0 - a01 * g1) / det
                dv_s = (a00 * g1 - a01 * g0) / det
                ru_new = float(np.clip(ru - du_s, ru_min, ru_max))
                rv_new = float(np.clip(rv - dv_s, rv_min, rv_max))
                if abs(ru_new - ru) + abs(rv_new - rv) <= 1.0e-14:
                    return ru_new, rv_new
                ru, rv = ru_new, rv_new
        return ru, rv

    b3_inv = np.asarray(
        (
            (1.0, 0.0, 0.0, 0.0),
            (-5.0 / 6.0, 3.0, -1.5, 1.0 / 3.0),
            (1.0 / 3.0, -1.5, 3.0, -5.0 / 6.0),
            (0.0, 0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )

    def reparam_cubic_axis1(
        arr: np.ndarray, sub_a: float, sub_b: float, big_a: float, big_b: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact polynomial reparameterization of cubic Bezier array along axis 1 from
        ``[sub_a, sub_b]`` to ``[big_a, big_b]``, returning ``(val, rump_rad)``."""
        taus = [
            (big_a + (k / 3.0) * (big_b - big_a) - sub_a) / (sub_b - sub_a)
            for k in range(4)
        ]
        eval_mat = np.asarray(
            [
                [math.comb(3, j) * (tau**j) * ((1.0 - tau) ** (3 - j)) for j in range(4)]
                for tau in taus
            ],
            dtype=np.float64,
        )
        trans_mat = b3_inv @ eval_mat  # (4, 4)
        val = contract("kj,uj...->uk...", trans_mat, arr)
        abs_val = contract("kj,uj...->uk...", np.abs(trans_mat), np.abs(arr))
        u_eps = 0.5 * float(np.finfo(np.float64).eps)
        gamma_k = (10.0 * u_eps) / (1.0 - 10.0 * u_eps)
        tiny = float(np.finfo(np.float64).tiny)
        rad = np.nextafter(gamma_k * abs_val + 10.0 * tiny, np.inf)
        return val, rad

    def try_exact_single_span_bernstein(
        ua: float, ub: float, va: float, vb: float
    ) -> tuple[float, float, float, float, bool] | None:
        if (
            cand.u_degree != ref.u_degree
            or ref.v_degree != 3
            or w_start_u is None
            or w_end_u is None
            or u_grid_ref is None
        ):
            return None
        c_sub = _extract_single_bezier_subpatch(cand, ua, ub, va, vb)
        if c_sub is None:
            return None
        bc, wc = c_sub

        # Compute 3x3 (u, v) targets on ref at u in {ua, um, ub} and v in {va, vm, vb}.
        # Automatically uses deg_r=1 (3x2) on straight/cylinder ribbons and deg_r=2 (3x3)
        # when w_ref(u, v) curves along v (e.g. variable-radius wavy B-spline ribbons)!
        allow_u_reparam = ref.u_degree == 2 and cand.u_degree == 2
        um_box = 0.5 * (ua + ub)
        vm_box = 0.5 * (va + vb)
        u_grid33 = np.empty((3, 3), dtype=np.float64)
        w_grid33 = np.empty((3, 3), dtype=np.float64)
        grid_pos_lb = 0.0
        grid_ang_lb = 0.0
        for iu, u_c in enumerate((ua, um_box, ub)):
            ws = float(np.interp(u_c, u_grid_ref, w_start_u))
            we = float(np.interp(u_c, u_grid_ref, w_end_u))
            for iv, v_c in enumerate((va, vm_box, vb)):
                pt_c, _, _, cn_c = _surface_point_and_normal(
                    cand, np.asarray((u_c, v_c), dtype=np.float64)
                )
                ru_c, rv_c = closest_ref_uv(
                    pt_c, u_c, (1.0 - v_c) * ws + v_c * we, lock_u=not allow_u_reparam
                )
                u_grid33[iu, iv] = ru_c
                w_grid33[iu, iv] = rv_c
                if allow_u_reparam:
                    rp_c, _, _, rn_c = _surface_point_and_normal(
                        ref, np.asarray((ru_c, rv_c), dtype=np.float64)
                    )
                    grid_pos_lb = max(grid_pos_lb, float(np.linalg.norm(pt_c - rp_c)))
                    grid_ang_lb = max(
                        grid_ang_lb,
                        math.atan2(
                            float(np.linalg.norm(np.cross(cn_c, rn_c))),
                            float(np.dot(cn_c, rn_c)),
                        ),
                    )

        w_mid_dev = float(
            np.max(np.abs(w_grid33[:, 1] - 0.5 * (w_grid33[:, 0] + w_grid33[:, 2])))
        )
        u_mid_dev = float(
            np.max(np.abs(u_grid33[:, 1] - 0.5 * (u_grid33[:, 0] + u_grid33[:, 2])))
        )
        use_quad_r = w_mid_dev > 1.0e-11 or (allow_u_reparam and u_mid_dev > 1.0e-11)
        m2_inv = np.asarray(
            ((1.0, 0.0, 0.0), (-0.5, 2.0, -0.5), (0.0, 0.0, 1.0)), dtype=np.float64
        )
        if use_quad_r:
            u_grid = u_grid33
            w_grid = w_grid33
            if cand_is_poly or wc.shape[0] != 3:
                d_ctrl = np.ones((3, 3), dtype=np.float64)
            else:
                wc_r0 = wc[:, 0]
                wc_rm = (
                    0.125 * wc[:, 0]
                    + 0.375 * wc[:, 1]
                    + 0.375 * wc[:, 2]
                    + 0.125 * wc[:, 3]
                )
                wc_r1 = wc[:, -1]
                d_ctrl = np.stack(
                    (wc_r0, 2.0 * wc_rm - 0.5 * (wc_r0 + wc_r1), wc_r1), axis=1
                )
                if float(np.min(d_ctrl)) <= 0.0:
                    return None
            # Evaluate D(s, r) at the 3x3 grid points!
            d_s_eval = np.stack(
                (
                    d_ctrl[0],
                    0.25 * d_ctrl[0] + 0.5 * d_ctrl[1] + 0.25 * d_ctrl[2],
                    d_ctrl[2],
                ),
                axis=0,
            )
            d_grid = np.stack(
                (
                    d_s_eval[:, 0],
                    0.25 * d_s_eval[:, 0] + 0.5 * d_s_eval[:, 1] + 0.25 * d_s_eval[:, 2],
                    d_s_eval[:, 2],
                ),
                axis=1,
            )
            nw_ctrl = m2_inv @ (d_grid * w_grid) @ m2_inv.T
            u_ctrl_full = m2_inv @ u_grid @ m2_inv.T
        else:
            u_grid = u_grid33[:, (0, 2)]
            w_grid = w_grid33[:, (0, 2)]
            if cand_is_poly or wc.shape[0] != 3:
                d_ctrl = np.ones((3, 2), dtype=np.float64)
            else:
                d_ctrl = np.stack((wc[:, 0], wc[:, -1]), axis=1)
                if float(np.min(d_ctrl)) <= 0.0:
                    return None
            d_grid = np.stack(
                (
                    d_ctrl[0],
                    0.25 * d_ctrl[0] + 0.5 * d_ctrl[1] + 0.25 * d_ctrl[2],
                    d_ctrl[2],
                ),
                axis=0,
            )
            nw_ctrl = m2_inv @ (d_grid * w_grid)
            u_ctrl_full = m2_inv @ u_grid

        if allow_u_reparam:
            u_lo_r = max(ru_min, float(np.min(u_ctrl_full)))
            u_hi_r = min(ru_max, float(np.max(u_ctrl_full)))
            if u_hi_r - u_lo_r <= 1.0e-12:
                return None
            mu_ctrl = np.clip((u_ctrl_full - u_lo_r) / (u_hi_r - u_lo_r), 0.0, 1.0)
            id_col = np.asarray((0.0, 0.5, 1.0), dtype=np.float64)[:, None]
            mu_is_id = bool(np.max(np.abs(mu_ctrl - id_col)) <= 1.0e-12)
        else:
            u_lo_r, u_hi_r = ua, ub
            mu_ctrl = np.broadcast_to(
                np.asarray((0.0, 0.5, 1.0), dtype=np.float64)[:, None], d_ctrl.shape
            ).copy()
            mu_is_id = True

        use_poly_lam = cand_is_poly and ref_is_poly and mu_is_id
        w_ratios = nw_ctrl / d_ctrl
        w_lo = max(rv_min, float(np.min(w_ratios)))
        w_hi = min(rv_max, float(np.max(w_ratios)))
        if w_hi - w_lo <= 1.0e-12:
            return None

        # Extract exact single-span Bezier patch OR C2 two-span interval Bezier envelope!
        knots_inside = [
            vk for vk in ref_v_interior if w_lo + 1.0e-12 < vk < w_hi - 1.0e-12
        ]
        if len(knots_inside) > 1:
            return None
        p_shift = 0.5 * (np.min(bc, axis=(0, 1)) + np.max(bc, axis=(0, 1)))
        bc_sh_lo, bc_sh_hi = _iv_sub(
            bc, bc, p_shift[None, None, :], p_shift[None, None, :]
        )
        hc_sh_lo, hc_sh_hi = _iv_mul(bc_sh_lo, bc_sh_hi, wc[:, :, None], wc[:, :, None])
        if not knots_inside:
            r_sub = _extract_single_bezier_subpatch(ref, u_lo_r, u_hi_r, w_lo, w_hi)
            if r_sub is None:
                return None
            br, wr = r_sub
            br_sh_lo, br_sh_hi = _iv_sub(
                br, br, p_shift[None, None, :], p_shift[None, None, :]
            )
            hr_sh_lo, hr_sh_hi = _iv_mul(
                br_sh_lo, br_sh_hi, wr[:, :, None], wr[:, :, None]
            )
            wr_lo, wr_hi = wr, wr
        else:
            vk = knots_inside[0]
            vk_pos = ref_v_all_breaks.index(vk)
            vk_prev = ref_v_all_breaks[vk_pos - 1]
            vk_next = ref_v_all_breaks[vk_pos + 1]
            r1 = _extract_single_bezier_subpatch(ref, u_lo_r, u_hi_r, vk_prev, vk)
            r2 = _extract_single_bezier_subpatch(ref, u_lo_r, u_hi_r, vk, vk_next)
            if r1 is None or r2 is None:
                return None
            b1, w1 = r1
            b2, w2 = r2
            h1_sh = (b1 - p_shift[None, None, :]) * w1[:, :, None]
            h2_sh = (b2 - p_shift[None, None, :]) * w2[:, :, None]
            h1_env, h1_rad = reparam_cubic_axis1(h1_sh, vk_prev, vk, w_lo, w_hi)
            h2_env, h2_rad = reparam_cubic_axis1(h2_sh, vk, vk_next, w_lo, w_hi)
            w1_env, w1_rad = reparam_cubic_axis1(w1, vk_prev, vk, w_lo, w_hi)
            w2_env, w2_rad = reparam_cubic_axis1(w2, vk, vk_next, w_lo, w_hi)
            hr_sh_lo = np.nextafter(np.minimum(h1_env - h1_rad, h2_env - h2_rad), -np.inf)
            hr_sh_hi = np.nextafter(np.maximum(h1_env + h1_rad, h2_env + h2_rad), np.inf)
            wr_lo = np.nextafter(np.minimum(w1_env - w1_rad, w2_env - w2_rad), -np.inf)
            wr_hi = np.nextafter(np.maximum(w1_env + w1_rad, w2_env + w2_rad), np.inf)
            if float(np.min(wr_lo)) <= 0.0:
                return None

        # Normalized numerator N(s, r) with 0 <= N <= D, so lam = N/D in [0, 1] everywhere!
        n_ctrl = np.clip((nw_ctrl - w_lo * d_ctrl) / (w_hi - w_lo), 0.0, d_ctrl)
        deg_r_lam = n_ctrl.shape[1] - 1
        # Verify strict positive Jacobian determinant det(J_(mu, lam)) > 0 everywhere on [0, 1]^2!
        nr_lo, nr_hi = _iv_mul(
            float(deg_r_lam),
            float(deg_r_lam),
            *_iv_sub(n_ctrl[:, 1:], n_ctrl[:, 1:], n_ctrl[:, :-1], n_ctrl[:, :-1]),
        )
        dr_lo, dr_hi = _iv_mul(
            float(deg_r_lam),
            float(deg_r_lam),
            *_iv_sub(d_ctrl[:, 1:], d_ctrl[:, 1:], d_ctrl[:, :-1], d_ctrl[:, :-1]),
        )
        dm1_lo, dm1_hi = _iv_bernstein_mul_2d(nr_lo, nr_hi, d_ctrl, d_ctrl)
        dm2_lo, dm2_hi = _iv_bernstein_mul_2d(n_ctrl, n_ctrl, dr_lo, dr_hi)
        dlam_lo, dlam_hi = _iv_sub(dm1_lo, dm1_hi, dm2_lo, dm2_hi)
        if mu_is_id:
            if float(np.min(dlam_lo)) <= 1.0e-12:
                return None
        else:
            mus_lo, mus_hi = _iv_mul(
                2.0, 2.0, *_iv_sub(mu_ctrl[1:], mu_ctrl[1:], mu_ctrl[:-1], mu_ctrl[:-1])
            )
            mur_lo, mur_hi = _iv_mul(
                float(deg_r_lam),
                float(deg_r_lam),
                *_iv_sub(
                    mu_ctrl[:, 1:], mu_ctrl[:, 1:], mu_ctrl[:, :-1], mu_ctrl[:, :-1]
                ),
            )
            ns_lo, ns_hi = _iv_mul(
                2.0, 2.0, *_iv_sub(n_ctrl[1:], n_ctrl[1:], n_ctrl[:-1], n_ctrl[:-1])
            )
            ds_lo, ds_hi = _iv_mul(
                2.0, 2.0, *_iv_sub(d_ctrl[1:], d_ctrl[1:], d_ctrl[:-1], d_ctrl[:-1])
            )
            lams_a_lo, lams_a_hi = _iv_bernstein_mul_2d(ns_lo, ns_hi, d_ctrl, d_ctrl)
            lams_b_lo, lams_b_hi = _iv_bernstein_mul_2d(n_ctrl, n_ctrl, ds_lo, ds_hi)
            lams_lo, lams_hi = _iv_sub(lams_a_lo, lams_a_hi, lams_b_lo, lams_b_hi)
            j1_lo, j1_hi = _iv_bernstein_mul_2d(mus_lo, mus_hi, dlam_lo, dlam_hi)
            j2_lo, j2_hi = _iv_bernstein_mul_2d(mur_lo, mur_hi, lams_lo, lams_hi)
            tgt_ju = max(j1_lo.shape[0] - 1, j2_lo.shape[0] - 1)
            tgt_jv = max(j1_lo.shape[1] - 1, j2_lo.shape[1] - 1)
            j1e_lo, j1e_hi = _iv_bernstein_elevate_2d(j1_lo, j1_hi, tgt_ju, tgt_jv)
            j2e_lo, j2e_hi = _iv_bernstein_elevate_2d(j2_lo, j2_hi, tgt_ju, tgt_jv)
            jdet_lo, _ = _iv_sub(j1e_lo, j1e_hi, j2e_lo, j2e_hi)
            if float(np.min(jdet_lo)) <= 1.0e-12:
                return None

        # Exact homogeneous cubic Bernstein basis P_k(N, D - N)!
        # The common factor D^3 cancels identically in H^(s, r) / W^(s, r) = ref(mu, N/D)!
        m_lo, m_hi = _iv_sub(d_ctrl, d_ctrl, n_ctrl, n_ctrl)
        n2_lo, n2_hi = _iv_bernstein_mul_2d(n_ctrl, n_ctrl, n_ctrl, n_ctrl)
        m2_lo, m2_hi = _iv_bernstein_mul_2d(m_lo, m_hi, m_lo, m_hi)
        bv0_lo, bv0_hi = _iv_bernstein_mul_2d(m2_lo, m2_hi, m_lo, m_hi)
        bv1_lo, bv1_hi = _iv_mul(
            3.0, 3.0, *_iv_bernstein_mul_2d(m2_lo, m2_hi, n_ctrl, n_ctrl)
        )
        bv2_lo, bv2_hi = _iv_mul(
            3.0, 3.0, *_iv_bernstein_mul_2d(m_lo, m_hi, n2_lo, n2_hi)
        )
        bv3_lo, bv3_hi = _iv_bernstein_mul_2d(n2_lo, n2_hi, n_ctrl, n_ctrl)
        bvs = ((bv0_lo, bv0_hi), (bv1_lo, bv1_hi), (bv2_lo, bv2_hi), (bv3_lo, bv3_hi))

        if mu_is_id:
            h_terms_lo: list[np.ndarray] = []
            h_terms_hi: list[np.ndarray] = []
            w_terms_lo: list[np.ndarray] = []
            w_terms_hi: list[np.ndarray] = []
            for k_v in range(4):
                bv_lo, bv_hi = bvs[k_v]
                ht_lo, ht_hi = _iv_bernstein_mul_2d(
                    hr_sh_lo[:, k_v : k_v + 1, :],
                    hr_sh_hi[:, k_v : k_v + 1, :],
                    bv_lo[:, :, None],
                    bv_hi[:, :, None],
                )
                h_terms_lo.append(ht_lo)
                h_terms_hi.append(ht_hi)
                if not use_poly_lam:
                    wt_lo, wt_hi = _iv_bernstein_mul_2d(
                        wr_lo[:, k_v : k_v + 1], wr_hi[:, k_v : k_v + 1], bv_lo, bv_hi
                    )
                    w_terms_lo.append(wt_lo)
                    w_terms_hi.append(wt_hi)
            hhat_lo, hhat_hi = _iv_sum(
                np.stack(h_terms_lo, axis=0), np.stack(h_terms_hi, axis=0), 0
            )
        else:
            bu_lo, bu_hi = _iv_bernstein_basis_2d(mu_ctrl, mu_ctrl, 2)
            h_terms_lo = []
            h_terms_hi = []
            w_terms_lo = []
            w_terms_hi = []
            for i_u in range(3):
                hu_row_lo: list[np.ndarray] = []
                hu_row_hi: list[np.ndarray] = []
                wu_row_lo: list[np.ndarray] = []
                wu_row_hi: list[np.ndarray] = []
                for k_v in range(4):
                    bv_lo, bv_hi = bvs[k_v]
                    hl_k, hh_k = _iv_mul(
                        hr_sh_lo[i_u, k_v][None, None, :],
                        hr_sh_hi[i_u, k_v][None, None, :],
                        bv_lo[:, :, None],
                        bv_hi[:, :, None],
                    )
                    hu_row_lo.append(hl_k)
                    hu_row_hi.append(hh_k)
                    wl_k, wh_k = _iv_mul(wr_lo[i_u, k_v], wr_hi[i_u, k_v], bv_lo, bv_hi)
                    wu_row_lo.append(wl_k)
                    wu_row_hi.append(wh_k)
                hui_lo, hui_hi = _iv_sum(
                    np.stack(hu_row_lo, axis=0), np.stack(hu_row_hi, axis=0), 0
                )
                wui_lo, wui_hi = _iv_sum(
                    np.stack(wu_row_lo, axis=0), np.stack(wu_row_hi, axis=0), 0
                )
                ht_lo, ht_hi = _iv_bernstein_mul_2d(
                    hui_lo, hui_hi, bu_lo[i_u][:, :, None], bu_hi[i_u][:, :, None]
                )
                wt_lo, wt_hi = _iv_bernstein_mul_2d(
                    wui_lo, wui_hi, bu_lo[i_u], bu_hi[i_u]
                )
                h_terms_lo.append(ht_lo)
                h_terms_hi.append(ht_hi)
                w_terms_lo.append(wt_lo)
                w_terms_hi.append(wt_hi)
            hhat_lo, hhat_hi = _iv_sum(
                np.stack(h_terms_lo, axis=0), np.stack(h_terms_hi, axis=0), 0
            )
        deg_u_hat = hhat_lo.shape[0] - 1
        deg_v_hat = hhat_lo.shape[1] - 1
        if use_poly_lam:
            hc_elev_lo, hc_elev_hi = _iv_bernstein_elevate_2d(
                hc_sh_lo, hc_sh_hi, deg_u_hat, deg_v_hat
            )
            e_lo, e_hi = _iv_sub(hc_elev_lo, hc_elev_hi, hhat_lo, hhat_hi)
            pos_ub = float(np.max(_iv_vector_norm_upper(e_lo, e_hi)))
            what_lo = np.ones((deg_u_hat + 1, deg_v_hat + 1), dtype=np.float64)
            what_hi = what_lo
            dprod_lo = np.ones((1, 1), dtype=np.float64)
            dprod_hi = dprod_lo
        else:
            what_lo, what_hi = _iv_sum(
                np.stack(w_terms_lo, axis=0), np.stack(w_terms_hi, axis=0), 0
            )
            dprod_lo, dprod_hi = _iv_bernstein_mul_2d(wc, wc, what_lo, what_hi)
            d_min = float(np.min(dprod_lo))
            if d_min <= 0.0 or not math.isfinite(d_min):
                return None
            lhs_lo, lhs_hi = _iv_bernstein_mul_2d(
                hc_sh_lo, hc_sh_hi, what_lo[:, :, None], what_hi[:, :, None]
            )
            rhs_lo, rhs_hi = _iv_bernstein_mul_2d(
                wc[:, :, None], wc[:, :, None], hhat_lo, hhat_hi
            )
            e_lo, e_hi = _iv_sub(lhs_lo, lhs_hi, rhs_lo, rhs_hi)
            pos_ub = math.nextafter(
                float(np.max(_iv_vector_norm_upper(e_lo, e_hi))) / d_min, math.inf
            )

        # Fast exact Law-of-Sines oriented normal angle bound from Q_c - Q_h = E / (wc * what)!
        e_pu, e_pv = e_lo.shape[0] - 1, e_lo.shape[1] - 1
        es_lo, es_hi = _iv_mul(
            float(e_pu), float(e_pu), *_iv_sub(e_lo[1:], e_hi[1:], e_lo[:-1], e_hi[:-1])
        )
        er_lo, er_hi = _iv_mul(
            float(e_pv),
            float(e_pv),
            *_iv_sub(e_lo[:, 1:], e_hi[:, 1:], e_lo[:, :-1], e_hi[:, :-1]),
        )
        esb_lo, esb_hi = np.min(es_lo, axis=(0, 1)), np.max(es_hi, axis=(0, 1))
        erb_lo, erb_hi = np.min(er_lo, axis=(0, 1)), np.max(er_hi, axis=(0, 1))
        if use_poly_lam:
            ds_q_lo, ds_q_hi = esb_lo, esb_hi
            dr_q_lo, dr_q_hi = erb_lo, erb_hi
        else:
            d_min = float(np.min(dprod_lo))
            d_max = float(np.max(dprod_hi))
            d_pu, d_pv = dprod_lo.shape[0] - 1, dprod_lo.shape[1] - 1
            dps_lo, dps_hi = _iv_mul(
                float(d_pu),
                float(d_pu),
                *_iv_sub(dprod_lo[1:], dprod_hi[1:], dprod_lo[:-1], dprod_hi[:-1]),
            )
            dpr_lo, dpr_hi = _iv_mul(
                float(d_pv),
                float(d_pv),
                *_iv_sub(
                    dprod_lo[:, 1:], dprod_hi[:, 1:], dprod_lo[:, :-1], dprod_hi[:, :-1]
                ),
            )
            eb_lo, eb_hi = np.min(e_lo, axis=(0, 1)), np.max(e_hi, axis=(0, 1))
            num_s_lo, num_s_hi = _iv_sub(
                *_iv_mul(d_min, d_max, esb_lo, esb_hi),
                *_iv_mul(float(np.min(dps_lo)), float(np.max(dps_hi)), eb_lo, eb_hi),
            )
            num_r_lo, num_r_hi = _iv_sub(
                *_iv_mul(d_min, d_max, erb_lo, erb_hi),
                *_iv_mul(float(np.min(dpr_lo)), float(np.max(dpr_hi)), eb_lo, eb_hi),
            )
            d2_lo = math.nextafter(d_min * d_min, -math.inf)
            d2_hi = math.nextafter(d_max * d_max, math.inf)
            if d2_lo <= 0.0:
                return None
            inv_d2_lo = math.nextafter(1.0 / d2_hi, -math.inf)
            inv_d2_hi = math.nextafter(1.0 / d2_lo, math.inf)
            ds_q_lo, ds_q_hi = _iv_mul(inv_d2_lo, inv_d2_hi, num_s_lo, num_s_hi)
            dr_q_lo, dr_q_hi = _iv_mul(inv_d2_lo, inv_d2_hi, num_r_lo, num_r_hi)

        c_jb_loc = _iv_bezier_rational_jet_box_2d(hc_sh_lo, hc_sh_hi, wc, wc, 1.0, 1.0)
        nc_lo, nc_hi = _iv_bernstein_rational_normal_2d(
            hc_sh_lo, hc_sh_hi, wc, wc, cand_is_poly
        )
        ang_ub = math.pi
        if c_jb_loc is not None:
            wc_max = float(np.max(wc))
            wc2_hi = math.nextafter(wc_max * wc_max, math.inf)
            wc4_hi = 1.0 if cand_is_poly else math.nextafter(wc2_hi * wc2_hi, math.inf)
            l_qc = math.nextafter(_iv_box_norm_lower_3(nc_lo, nc_hi) / wc4_hi, -math.inf)
            dn1_lo, dn1_hi = _iv_cross_vec3(ds_q_lo, ds_q_hi, c_jb_loc[4], c_jb_loc[5])
            dn2_lo, dn2_hi = _iv_cross_vec3(c_jb_loc[2], c_jb_loc[3], dr_q_lo, dr_q_hi)
            dn3_lo, dn3_hi = _iv_cross_vec3(ds_q_lo, ds_q_hi, dr_q_lo, dr_q_hi)
            u1 = float(_iv_vector_norm_upper(dn1_lo, dn1_hi))
            u2 = float(_iv_vector_norm_upper(dn2_lo, dn2_hi))
            u3 = float(_iv_vector_norm_upper(dn3_lo, dn3_hi))
            u_dn = math.nextafter(math.nextafter(u1 + u2, math.inf) + u3, math.inf)
            if l_qc > 0.0 and u_dn < l_qc:
                ang_ub = math.nextafter(
                    math.asin(min(1.0, math.nextafter(u_dn / l_qc, math.inf))),
                    math.inf,
                )
        # Only when position already passed but Law-of-Sines angle is loose, tighten with
        # exact 2D Bernstein normal cross/dot (avoids unnecessary splits on wavy ribbons)!
        if pos_ub <= pos_tol and ang_ub > 0.8 * ang_tol:
            nh_lo, nh_hi = _iv_bernstein_rational_normal_2d(
                hhat_lo, hhat_hi, what_lo, what_hi, use_poly_lam
            )
            ang_ub = min(
                ang_ub, _certify_2d_normal_field_angle(nc_lo, nc_hi, nh_lo, nh_hi)
            )
        if knots_inside:
            w_spread_u = max(float(np.ptp(w_grid[:, 0])), float(np.ptp(w_grid[:, -1])))
            w_spread_v = float(np.max(w_grid[:, -1] - w_grid[:, 0]))
            split_u_pref = w_spread_u > w_spread_v
        else:
            split_u_pref = (ub - ua) >= (vb - va)
        return pos_ub, ang_ub, grid_pos_lb, grid_ang_lb, split_u_pref

    def box_bounds(
        ua: float, ub: float, va: float, vb: float
    ) -> tuple[float, float, float, float, bool]:
        um = 0.5 * (ua + ub)
        vm = 0.5 * (va + vb)
        hu = 0.5 * (ub - ua)
        hv = 0.5 * (vb - va)
        cp, cdu, cdv, cn = _surface_point_and_normal(
            cand, np.asarray((um, vm), dtype=np.float64)
        )
        if w_start_u is not None and w_end_u is not None and u_grid_ref is not None:
            ws = float(np.interp(um, u_grid_ref, w_start_u))
            we = float(np.interp(um, u_grid_ref, w_end_u))
            v_guess = (1.0 - vm) * ws + vm * we
        else:
            v_guess = vm
        ru0, rv0 = closest_ref_uv(cp, um, v_guess, lock_u=False)
        rp, rdu, rdv, rn = _surface_point_and_normal(
            ref, np.asarray((ru0, rv0), dtype=np.float64)
        )
        pos_lb = float(np.linalg.norm(cp - rp))
        ang_lb = math.atan2(
            float(np.linalg.norm(np.cross(cn, rn))), float(np.dot(cn, rn))
        )

        exact_pair = try_exact_single_span_bernstein(ua, ub, va, vb)
        if exact_pair is not None:
            return (
                exact_pair[0],
                exact_pair[1],
                max(pos_lb, exact_pair[2]),
                max(ang_lb, exact_pair[3]),
                exact_pair[4],
            )

        # Fallback (e.g. knot-straddling box): exact-quotient 2D MVT + dominant-axis split!
        a00 = float(np.dot(rdu, rdu))
        a01 = float(np.dot(rdu, rdv))
        a11 = float(np.dot(rdv, rdv))
        det = a00 * a11 - a01 * a01
        if abs(det) <= 1.0e-28:
            return float("inf"), math.pi, pos_lb, ang_lb, False
        rhs_u0, rhs_u1 = float(np.dot(cdu, rdu)), float(np.dot(cdu, rdv))
        rhs_v0, rhs_v1 = float(np.dot(cdv, rdu)), float(np.dot(cdv, rdv))
        j_uu = (a11 * rhs_u0 - a01 * rhs_u1) / det
        j_vu = (a00 * rhs_u1 - a01 * rhs_u0) / det
        j_uv = (a11 * rhs_v0 - a01 * rhs_v1) / det
        j_vv = (a00 * rhs_v1 - a01 * rhs_v0) / det
        ru_rad = math.nextafter(abs(j_uu) * hu + abs(j_uv) * hv, math.inf)
        rv_rad = math.nextafter(abs(j_vu) * hu + abs(j_vv) * hv, math.inf)
        ru_lo = math.nextafter(ru0 - ru_rad, -math.inf)
        ru_hi = math.nextafter(ru0 + ru_rad, math.inf)
        rv_lo = math.nextafter(rv0 - rv_rad, -math.inf)
        rv_hi = math.nextafter(rv0 + rv_rad, math.inf)
        if ru_lo < ru_min or ru_hi > ru_max or rv_lo < rv_min or rv_hi > rv_max:
            scale_u = 1.0
            if ru_rad > 0.0:
                room_u = min(ru0 - ru_min, ru_max - ru0)
                scale_u = max(0.0, min(1.0, room_u / (ru_rad * (1.0 + 1.0e-12))))
            scale_v = 1.0
            if rv_rad > 0.0:
                room_v = min(rv0 - rv_min, rv_max - rv0)
                scale_v = max(0.0, min(1.0, room_v / (rv_rad * (1.0 + 1.0e-12))))
            j_uu *= scale_u
            j_uv *= scale_u
            j_vu *= scale_v
            j_vv *= scale_v
            ru_rad = math.nextafter(abs(j_uu) * hu + abs(j_uv) * hv, math.inf)
            rv_rad = math.nextafter(abs(j_vu) * hu + abs(j_vv) * hv, math.inf)
            ru_lo = max(ru_min, math.nextafter(ru0 - ru_rad, -math.inf))
            ru_hi = min(ru_max, math.nextafter(ru0 + ru_rad, math.inf))
            rv_lo = max(rv_min, math.nextafter(rv0 - rv_rad, -math.inf))
            rv_hi = min(rv_max, math.nextafter(rv0 + rv_rad, math.inf))

        c_jb = _bspline_subpatch_box_2d(cand, ua, ub, va, vb)
        r_jb = _bspline_subpatch_box_2d(ref, ru_lo, ru_hi, rv_lo, rv_hi)
        if c_jb is None or r_jb is None:
            return float("inf"), math.pi, pos_lb, ang_lb, False
        _, _, csu_lo, csu_hi, csv_lo, csv_hi = c_jb
        _, _, rsu_lo, rsu_hi, rsv_lo, rsv_hi = r_jb

        d0_lo, d0_hi = _iv_sub(cp, cp, rp, rp)
        ru_term_u_lo, ru_term_u_hi = _iv_mul(j_uu, j_uu, rsu_lo, rsu_hi)
        rv_term_u_lo, rv_term_u_hi = _iv_mul(j_vu, j_vu, rsv_lo, rsv_hi)
        rdu_comp_lo, rdu_comp_hi = _iv_sum(
            np.stack((ru_term_u_lo, rv_term_u_lo), axis=0),
            np.stack((ru_term_u_hi, rv_term_u_hi), axis=0),
            0,
        )
        du_diff_lo, du_diff_hi = _iv_sub(csu_lo, csu_hi, rdu_comp_lo, rdu_comp_hi)

        ru_term_v_lo, ru_term_v_hi = _iv_mul(j_uv, j_uv, rsu_lo, rsu_hi)
        rv_term_v_lo, rv_term_v_hi = _iv_mul(j_vv, j_vv, rsv_lo, rsv_hi)
        rdv_comp_lo, rdv_comp_hi = _iv_sum(
            np.stack((ru_term_v_lo, rv_term_v_lo), axis=0),
            np.stack((ru_term_v_hi, rv_term_v_hi), axis=0),
            0,
        )
        dv_diff_lo, dv_diff_hi = _iv_sub(csv_lo, csv_hi, rdv_comp_lo, rdv_comp_hi)

        hu_lo, hu_hi = _iv_mul(-hu, hu, du_diff_lo, du_diff_hi)
        hv_lo, hv_hi = _iv_mul(-hv, hv, dv_diff_lo, dv_diff_hi)
        tot_lo, tot_hi = _iv_sum(
            np.stack((d0_lo, hu_lo, hv_lo), axis=0),
            np.stack((d0_hi, hu_hi, hv_hi), axis=0),
            0,
        )
        pos_ub = float(_iv_vector_norm_upper(tot_lo, tot_hi))
        nc_lo, nc_hi = _iv_cross_vec3(csu_lo, csu_hi, csv_lo, csv_hi)
        nr_lo, nr_hi = _iv_cross_vec3(rsu_lo, rsu_hi, rsv_lo, rsv_hi)
        ang_ub = _iv_oriented_angle_upper_vec3(nc_lo, nc_hi, nr_lo, nr_hi)
        # When straddling a ref v-knot, split along whichever axis carries more v_ref variation
        # so diagonal knot crossings isolate cleanly instead of stalling in one axis!
        straddles_v_knot = any(
            rv_lo + 1.0e-12 < vk < rv_hi - 1.0e-12 for vk in ref_v_interior
        )
        err_u = float(_iv_vector_norm_upper(hu_lo, hu_hi))
        err_v = float(_iv_vector_norm_upper(hv_lo, hv_hi))
        if straddles_v_knot:
            split_u = abs(j_vu) * hu >= abs(j_vv) * hv
        else:
            split_u = err_u >= err_v
        return pos_ub, ang_ub, pos_lb, ang_lb, split_u

    # Seed priority queue with cand's v-breaks (plus non-sliver preimages of ref v-knots!)
    v_kn_c = np.asarray(cand.v_knots, dtype=np.float64)
    cand_v_breaks = sorted(
        {float(k) for k in v_kn_c[cand.v_degree : cand.control_points.shape[1] + 1]}
    )
    v_break_set = set(cand_v_breaks)
    if w_start_u is not None and w_end_u is not None and u_grid_ref is not None:
        # Only add optional ref-knot preimages when separated from existing breaks by > 5e-3
        # so we never create razor-thin slivers that amplify floating-point normal rounding.
        for vk in ref_v_interior:
            t_cands = [
                (vk - float(ws_i)) / (float(we_i) - float(ws_i))
                for ws_i, we_i in zip(w_start_u, w_end_u, strict=True)
                if float(we_i) > float(ws_i) + 1.0e-12
            ]
            if t_cands:
                for t_pre in (min(t_cands), max(t_cands)):
                    if 5.0e-3 < t_pre < 1.0 - 5.0e-3 and all(
                        abs(t_pre - ex) > 5.0e-3 for ex in v_break_set
                    ):
                        v_break_set.add(t_pre)
    v_breaks = sorted(v_break_set)
    v_clean: list[float] = []
    for vb_k in v_breaks:
        if not v_clean or vb_k > v_clean[-1] + 1.0e-9:
            v_clean.append(vb_k)
    if v_clean[-1] < 1.0:
        v_clean[-1] = 1.0

    u_breaks = [0.0, 0.5, 1.0]
    heap: list[tuple[float, int, float, float, float, float, float, float, bool]] = []
    finished_pos = 0.0
    finished_ang = 0.0
    cnt = 0
    best_pos_lb = 0.0
    best_ang_lb = 0.0
    for ui in range(len(u_breaks) - 1):
        for vi in range(len(v_clean) - 1):
            ua, ub = u_breaks[ui], u_breaks[ui + 1]
            va, vb = v_clean[vi], v_clean[vi + 1]
            if vb - va <= 1.0e-14:
                continue
            pub, aub, plb, alb, su_flag = box_bounds(ua, ub, va, vb)
            best_pos_lb = max(best_pos_lb, plb)
            best_ang_lb = max(best_ang_lb, alb)
            if best_pos_lb > pos_tol or best_ang_lb > ang_tol:
                return max(pub, best_pos_lb), max(aub, best_ang_lb), jac_lb
            prio = max(pub / max(1.0e-15, pos_tol), aub / max(1.0e-15, ang_tol))
            heapq.heappush(heap, (-prio, cnt, ua, ub, va, vb, pub, aub, su_flag))
            cnt += 1

    for _ in range(max_splits):
        if not heap:
            break
        neg_prio, _, ua, ub, va, vb, pub, aub, su_flag = heap[0]
        if pub <= max(0.8 * pos_tol, 1.05 * best_pos_lb) and aub <= max(
            0.8 * ang_tol, 1.05 * best_ang_lb
        ):
            break
        if best_pos_lb > pos_tol or best_ang_lb > ang_tol:
            break
        if -neg_prio <= 0.0:
            break
        heapq.heappop(heap)
        can_u = (ub - ua) > 1.0e-7
        can_v = (vb - va) > 1.0e-7
        if su_flag and can_u:
            um = 0.5 * (ua + ub)
            children = ((ua, um, va, vb), (um, ub, va, vb))
        elif (not su_flag) and can_v:
            vm = 0.5 * (va + vb)
            children = ((ua, ub, va, vm), (ua, ub, vm, vb))
        elif can_u:
            um = 0.5 * (ua + ub)
            children = ((ua, um, va, vb), (um, ub, va, vb))
        elif can_v:
            vm = 0.5 * (va + vb)
            children = ((ua, ub, va, vm), (ua, ub, vm, vb))
        else:
            finished_pos = max(finished_pos, pub)
            finished_ang = max(finished_ang, aub)
            continue
        for cua, cub, cva, cvb in children:
            cpub, caub, cplb, calb, csu = box_bounds(cua, cub, cva, cvb)
            best_pos_lb = max(best_pos_lb, cplb)
            best_ang_lb = max(best_ang_lb, calb)
            cprio = max(cpub / max(1.0e-15, pos_tol), caub / max(1.0e-15, ang_tol))
            heapq.heappush(heap, (-cprio, cnt, cua, cub, cva, cvb, cpub, caub, csu))
            cnt += 1

    final_pos = max(finished_pos, max((item[6] for item in heap), default=0.0))
    final_ang = max(finished_ang, max((item[7] for item in heap), default=0.0))
    return final_pos, final_ang, jac_lb


def _certify_bspline_sphere_radial_error(
    patch: BSplineSurfacePatch, center: np.ndarray, radius: float, /
) -> float:
    """Continuous whole-domain upper bound on ``sup | ||S(u,v) - center||_2 - radius |``.

    Uses exact 2D Bernstein squared-radius polynomial ``Q(u, v) = ||S - C||^2 - R^2``
    so control-polygon curvature protrusion cancels identically.
    """
    spans = _bspline_bezier_spans_2d(patch)
    if not spans or radius <= 0.0:
        return float("inf")
    r_sq_lo = math.nextafter(radius * radius, -math.inf)
    r_sq_hi = math.nextafter(radius * radius, math.inf)
    worst = 0.0
    for _, _, _, _, bc, bw in spans:
        if float(np.max(np.abs(bw - 1.0))) > 1.0e-12:
            return float("inf")
        d_lo, d_hi = _iv_sub(bc, bc, center[None, None, :], center[None, None, :])
        r2_lo, r2_hi = _iv_bernstein_dot_2d(d_lo, d_hi, d_lo, d_hi)
        rsq_lo_arr = np.full_like(r2_lo, r_sq_lo)
        rsq_hi_arr = np.full_like(r2_hi, r_sq_hi)
        q_lo, q_hi = _iv_sub(r2_lo, r2_hi, rsq_lo_arr, rsq_hi_arr)

        def q_box_err(
            qlo: np.ndarray, qhi: np.ndarray, r2l: np.ndarray
        ) -> tuple[float, float]:
            r2_min = float(np.min(r2l))
            if not math.isfinite(r2_min) or r2_min < 0.0:
                r_min = 0.0
            else:
                r_min = math.nextafter(math.sqrt(r2_min), -math.inf)
            denom = math.nextafter(max(0.0, r_min) + radius, -math.inf)
            if denom <= 0.0:
                return float("inf"), 0.0
            q_abs = float(np.max(np.maximum(np.abs(qlo), np.abs(qhi))))
            ub = math.nextafter(q_abs / denom, math.inf)
            q_mid = 0.5 * (qlo + qhi)
            corners = np.asarray(
                (q_mid[0, 0], q_mid[0, -1], q_mid[-1, 0], q_mid[-1, -1]),
                dtype=np.float64,
            )
            lb = float(np.max(np.abs(corners))) / (2.0 * radius)
            return ub, lb

        heap: list[tuple[float, int, np.ndarray, np.ndarray, np.ndarray]] = []
        ub0, best_lb = q_box_err(q_lo, q_hi, r2_lo)
        heapq.heappush(heap, (-ub0, 0, q_lo, q_hi, r2_lo))
        cnt = 1
        for _ in range(16):
            neg_ub, _, qlo, qhi, r2l = heap[0]
            if -neg_ub <= max(1.0e-12, 1.05 * best_lb):
                break
            heapq.heappop(heap)
            (ql1, qh1), (ql2, qh2) = _iv_split_bezier_2d(qlo, qhi, 0)
            (r1, _), (r2, _) = _iv_split_bezier_2d(r2l, r2l, 0)
            for sql, sqh, sr in ((ql1, qh1, r1), (ql2, qh2, r2)):
                (al, ah), (bl, bh) = _iv_split_bezier_2d(sql, sqh, 1)
                (ra, _), (rb, _) = _iv_split_bezier_2d(sr, sr, 1)
                for cql, cqh, cr in ((al, ah, ra), (bl, bh, rb)):
                    cub, clb = q_box_err(cql, cqh, cr)
                    best_lb = max(best_lb, clb)
                    heapq.heappush(heap, (-cub, cnt, cql, cqh, cr))
                    cnt += 1
        worst = max(worst, -heap[0][0])
    return worst


# ---------------------------------------------------------------------------
# Surface & curve evaluation helpers on host
# ---------------------------------------------------------------------------


def _surface_point_and_normal(
    patch: AbstractSurfacePatch, uv: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(patch, BSplineSurfacePatch):
        ctrl = np.asarray(patch.control_points, dtype=np.float64)
        w = np.asarray(patch.weights, dtype=np.float64)
        u_kn = np.asarray(patch.u_knots, dtype=np.float64)
        v_kn = np.asarray(patch.v_knots, dtype=np.float64)
        nu, nv = ctrl.shape[0], ctrl.shape[1]
        bu0, bu1 = _bspline_basis_deriv1_row(u_kn, patch.u_degree, nu, float(uv[0]))
        bv0, bv1 = _bspline_basis_deriv1_row(v_kn, patch.v_degree, nv, float(uv[1]))
        hw = ctrl * w[:, :, None]
        w_val = float(bu0 @ w @ bv0)
        dw_du = float(bu1 @ w @ bv0)
        dw_dv = float(bu0 @ w @ bv1)
        a_val = contract("i,j,ijc->c", bu0, bv0, hw)
        da_du = contract("i,j,ijc->c", bu1, bv0, hw)
        da_dv = contract("i,j,ijc->c", bu0, bv1, hw)
        pt = a_val / w_val
        du = (da_du - dw_du * pt) / w_val
        dv = (da_dv - dw_dv * pt) / w_val
        cross = np.cross(du, dv)
        norm = float(np.linalg.norm(cross))
        unit_n = (
            cross / norm
            if norm > 1.0e-15
            else np.asarray((0.0, 0.0, 0.0), dtype=np.float64)
        )
        return pt, du, dv, unit_n
    uv_j = jnp.asarray(uv, dtype=jnp.float64)
    pt = np.asarray(patch.evaluate(uv_j), dtype=np.float64)
    jac = np.asarray(jax.jacfwd(patch.evaluate)(uv_j), dtype=np.float64)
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
    t_j = jnp.asarray(float(t), dtype=jnp.float64)
    pt = np.asarray(curve.evaluate(t_j), dtype=np.float64)
    dt = np.asarray(jax.jacfwd(curve.evaluate)(t_j), dtype=np.float64)
    return pt, dt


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


def _classify_edge_convexity(
    model: BRepModel,
    edge_index: int,
    f_left: int,
    ce_left: int,
    f_right: int,
    ce_right: int,
    /,
) -> Literal["convex", "concave", "tangent", "sign_change", "unresolved"]:
    """Classify whole-edge convexity using certified ``brep_edge_classification`` when exact-tractable."""
    if not _model_has_multispan_bspline(model):
        try:
            record = brep_edge_classification(model, model.geometry)[edge_index]
            if record.status in ("convex", "concave", "sign_change"):
                return record.status
            sign_enc = np.asarray(record.sign_enclosure, dtype=np.float64)
            if sign_enc.shape == (2,) and np.all(np.isfinite(sign_enc)):
                if float(sign_enc[0]) > 0.0:
                    return "convex"
                if float(sign_enc[1]) < 0.0:
                    return "concave"
        except (ValueError, RuntimeError):
            pass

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
        uv_l = np.asarray(
            pc_l.evaluate(jnp.asarray(t, dtype=jnp.float64)), dtype=np.float64
        )
        uv_r = np.asarray(
            pc_r.evaluate(jnp.asarray(t, dtype=jnp.float64)), dtype=np.float64
        )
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
    uv_l = np.asarray(
        g.pcurves[ce_l].evaluate(jnp.asarray(t, dtype=jnp.float64)), dtype=np.float64
    )
    uv_r = np.asarray(
        g.pcurves[ce_r].evaluate(jnp.asarray(t, dtype=jnp.float64)), dtype=np.float64
    )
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
    # Opposite outward tangents at shared vertex => smooth continuation!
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
    for idx, u in enumerate(us):
        s = -pad_lo + float(u) * total
        if s < 0.0:
            pts[idx] = p0 + (s * dt) * d0
        elif s > 1.0:
            pts[idx] = p1 + ((s - 1.0) * dt) * d1
        else:
            pts[idx] = np.asarray(
                curve.evaluate(jnp.asarray(t0 + s * dt, dtype=jnp.float64)),
                dtype=np.float64,
            )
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
        uv = jnp.asarray((float(u_val), w), dtype=jnp.float64)
        pt = np.asarray(ribbon.evaluate(uv), dtype=np.float64)
        jac = np.asarray(jax.jacfwd(ribbon.evaluate)(uv), dtype=np.float64)
        f_val = float(np.dot(pt - o, n))
        if abs(f_val) <= 1.0e-14:
            return w
        df_dw = float(np.dot(jac[:, 1], n))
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
            # tangent intersection in the slice plane gives exact shoulder p1 and exact weight w1!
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
                # then dot(p2(t) - p0(t), (1-t)*m0 + t*m1) == 0 identically for all t in [0, 1]!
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
            grid_pts = np.empty((nu, nv, 3), dtype=np.float64)
            for i, u in enumerate(u_params):
                for j, t in enumerate(t_params):
                    w_ij = float((1.0 - t) * w_start_u[i] + t * w_end_u[i])
                    grid_pts[i, j] = np.asarray(
                        ext_ribbon.evaluate(
                            jnp.asarray((float(u), w_ij), dtype=jnp.float64)
                        ),
                        dtype=np.float64,
                    )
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
        for j, t in enumerate(t_params):
            w1_j = float((1.0 - t) * w_start_u[0] + t * w_end_u[0])
            w2_j = float((1.0 - t) * w_start_u[-1] + t * w_end_u[-1])
            h1 = np.asarray(
                ext_r1_pcurve.evaluate(jnp.asarray(w1_j, dtype=jnp.float64)),
                dtype=np.float64,
            )
            h2 = np.asarray(
                ext_r2_pcurve.evaluate(jnp.asarray(w2_j, dtype=jnp.float64)),
                dtype=np.float64,
            )
            uv1_pts[j] = _project_point_to_patch(
                surf1, new_ctrl[0, j] if j in (0, nv - 1) else grid_pts[0, j], domain1, h1
            )
            uv2_pts[j] = _project_point_to_patch(
                surf2,
                new_ctrl[-1, j] if j in (0, nv - 1) else grid_pts[-1, j],
                domain2,
                h2,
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


def _vertex_ccw_fan(
    model: BRepModel, vertex_index: int, /
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """Walk the exact outward-CCW cycle of (edges, faces) around vertex_index.

    Returns ``(ccw_edges, ccw_faces)`` where ``ccw_faces[k]`` lies between
    ``ccw_edges[k]`` and ``ccw_edges[(k + 1) % N]`` in CCW order when viewed
    from outside the solid.
    """
    g = model.geometry
    orient = np.asarray(model.orientation, dtype=np.float64)
    # For each face incident to vertex_index, record (edge_leaving_v, edge_entering_v)
    # in the face's outward-CCW boundary loop!
    leave_to_face_enter: dict[int, tuple[int, int]] = {}
    incident_edges: set[int] = set()
    for face, loops in enumerate(g.face_loops):
        face_orient = int(orient[face])
        for loop in loops:
            n_ce = len(loop)
            if n_ce == 0:
                continue
            # Build outward-CCW directed edge list (edge_idx, start_v, end_v)
            directed: list[tuple[int, int, int]] = []
            ordered = loop if face_orient > 0 else tuple(reversed(loop))
            for ce in ordered:
                e_idx = g.coedge_edges[ce]
                if g.edge_curves[e_idx] < 0:
                    continue
                eff = int(g.coedge_senses[ce]) * face_orient
                v0, v1 = g.edge_vertices[e_idx]
                directed.append((e_idx, v0, v1) if eff > 0 else (e_idx, v1, v0))
            m = len(directed)
            for pos in range(m):
                e_prev, _, v_mid = directed[pos - 1]
                e_next, v_start, _ = directed[pos]
                if v_mid == vertex_index and v_start == vertex_index:
                    incident_edges.add(e_prev)
                    incident_edges.add(e_next)
                    if e_next in leave_to_face_enter:
                        return None
                    leave_to_face_enter[e_next] = (face, e_prev)
    if len(incident_edges) < 3 or len(leave_to_face_enter) != len(incident_edges):
        return None
    start_edge = min(incident_edges)
    ccw_edges: list[int] = []
    ccw_faces: list[int] = []
    cur = start_edge
    for _ in range(len(incident_edges)):
        ccw_edges.append(cur)
        step = leave_to_face_enter.get(cur)
        if step is None:
            return None
        face, nxt = step
        ccw_faces.append(face)
        cur = nxt
    if cur != start_edge or len(set(ccw_edges)) != len(incident_edges):
        return None
    return tuple(ccw_edges), tuple(ccw_faces)


def _edge_arc_length(curve: AbstractCurve, t0: float, t1: float, /) -> float:
    ts = np.linspace(t0, t1, 17, dtype=np.float64)
    pts = np.stack(
        [
            np.asarray(
                curve.evaluate(jnp.asarray(float(t), dtype=jnp.float64)), dtype=np.float64
            )
            for t in ts
        ],
        axis=0,
    )
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=-1)))


def _bspline_basis_deriv2_row(
    knots: np.ndarray, degree: int, count: int, t: float
) -> np.ndarray:
    """Second derivative row of B-spline basis functions at ``t``."""
    if degree < 2:
        return np.zeros((count,), dtype=np.float64)
    _, d1_low = _bspline_basis_deriv1_row(knots[1:-1], degree - 1, count - 1, t)
    d2 = np.zeros((count,), dtype=np.float64)
    for i in range(count):
        if i > 0:
            den1 = knots[i + degree] - knots[i]
            if den1 > 0.0:
                d2[i] += (degree / den1) * d1_low[i - 1]
        if i < count - 1:
            den2 = knots[i + degree + 1] - knots[i + 1]
            if den2 > 0.0:
                d2[i] -= (degree / den2) * d1_low[i]
    return d2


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


def _build_face_setback_curve(
    patch: AbstractSurfacePatch,
    orient: int,
    uv_start: np.ndarray,
    t_start_uv: np.ndarray,
    uv_end: np.ndarray,
    t_end_uv: np.ndarray,
    uv_corner: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, BSplineCurve, BSplineCurve]:
    """Build cubic 2D/3D setback curve G(t) on patch from uv_start to uv_end
    with outward cross-derivative T_G(t) tangent to patch.

    Returns ``(ctrl_3d (4,3), cross_deg2_or_3 (d+1,3), curve_3d, pcurve_2d)``.
    """
    # Compute 2D tangent intersection for exact G1 meeting with both rails
    # uv_start + alpha * t_start_uv == uv_end - beta * t_end_uv
    alpha_blend = 2.0 / 3.0
    uv_c = uv_corner.copy()
    det = float(t_start_uv[0] * t_end_uv[1] - t_start_uv[1] * t_end_uv[0])
    if abs(det) > 1.0e-12:
        rhs = uv_end - uv_start
        a_s = float((rhs[0] * t_end_uv[1] - rhs[1] * t_end_uv[0]) / det)
        b_s = float((t_start_uv[0] * rhs[1] - t_start_uv[1] * rhs[0]) / det)
        cand = uv_start + a_s * t_start_uv
        if (
            a_s > 0.0
            and b_s > 0.0
            and float(np.linalg.norm(cand - uv_corner))
            < 2.0 * max(1.0e-6, float(np.linalg.norm(uv_end - uv_start)))
        ):
            uv_c = cand
    uv_ctrl = np.stack(
        (
            uv_start,
            (1.0 - alpha_blend) * uv_start + alpha_blend * uv_c,
            (1.0 - alpha_blend) * uv_end + alpha_blend * uv_c,
            uv_end,
        ),
        axis=0,
    )
    knots_3 = np.asarray((0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0), dtype=np.float64)
    ones_4 = np.ones((4,), dtype=np.float64)
    pcurve_2d = BSplineCurve(uv_ctrl, ones_4, knots_3, 3)

    if isinstance(patch, PlanePatch):
        origin = np.asarray(patch.origin, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        ctrl_3d = (
            origin[None, :]
            + uv_ctrl[:, 0:1] * e1[None, :]
            + uv_ctrl[:, 1:2] * e2[None, :]
        )
        n_out = _plane_unit_normal(patch, orient)
        d_ctrl = 3.0 * (ctrl_3d[1:] - ctrl_3d[:-1])  # degree 2 exact derivative!
        cross_ctrl = np.cross(d_ctrl, n_out[None, :])
        curve_3d = BSplineCurve(ctrl_3d, ones_4, knots_3, 3)
        return ctrl_3d, cross_ctrl, curve_3d, pcurve_2d

    # General curved surface: Hermite-exact cubic 3D curve + degree-3 cross-derivative
    p0, du0, dv0, n0_raw = _surface_point_and_normal(patch, uv_ctrl[0])
    p3, du3, dv3, n3_raw = _surface_point_and_normal(patch, uv_ctrl[3])
    duv0 = 3.0 * (uv_ctrl[1] - uv_ctrl[0])
    duv3 = 3.0 * (uv_ctrl[3] - uv_ctrl[2])
    dp0 = duv0[0] * du0 + duv0[1] * dv0
    dp3 = duv3[0] * du3 + duv3[1] * dv3
    ctrl_3d = np.stack((p0, p0 + dp0 / 3.0, p3 - dp3 / 3.0, p3), axis=0)
    # Sample outward cross-tangent G'(t) x N_out(t) at 4 points and fit degree-3 Bezier!
    ts = np.asarray((0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0), dtype=np.float64)
    b3 = np.asarray(
        [
            [
                math.comb(3, i) * (float(t) ** i) * ((1.0 - float(t)) ** (3 - i))
                for i in range(4)
            ]
            for t in ts
        ],
        dtype=np.float64,
    )
    b2 = np.asarray(
        [
            [
                math.comb(2, i) * (float(t) ** i) * ((1.0 - float(t)) ** (2 - i))
                for i in range(3)
            ]
            for t in ts
        ],
        dtype=np.float64,
    )
    d_ctrl_3d = 3.0 * (ctrl_3d[1:] - ctrl_3d[:-1])
    cross_samples = np.empty((4, 3), dtype=np.float64)
    for idx, t in enumerate(ts):
        uv_t = b3[idx] @ uv_ctrl
        _, _, _, n_raw = _surface_point_and_normal(patch, uv_t)
        tang_t = b2[idx] @ d_ctrl_3d
        cross_samples[idx] = np.cross(tang_t, float(orient) * n_raw)
    cross_ctrl = np.linalg.solve(b3, cross_samples)
    curve_3d = BSplineCurve(ctrl_3d, ones_4, knots_3, 3)
    return ctrl_3d, cross_ctrl, curve_3d, pcurve_2d


def _check_analytic_sphere_corner(
    model: BRepModel,
    vertex_index: int,
    ccw_edges: tuple[int, ...],
    ccw_faces: tuple[int, ...],
    traced: dict[int, _TracedEdgeData],
    /,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray] | None:
    """Check if vertex_index is a 3-edge orthogonal equal-radius convex circular corner."""
    if len(ccw_edges) != 3:
        return None
    orient = np.asarray(model.orientation, dtype=np.float64)
    normals: list[np.ndarray] = []
    for f_idx in ccw_faces:
        patch = model.patches[f_idx]
        if not isinstance(patch, PlanePatch):
            return None
        normals.append(_plane_unit_normal(patch, int(orient[f_idx])))
    for i in range(3):
        if abs(float(np.dot(normals[i], normals[(i + 1) % 3]))) > 1.0e-11:
            return None
    radii: list[float] = []
    for e_idx in ccw_edges:
        td = traced[e_idx]
        if (
            td.profile != "circular_g1"
            or not td.is_convex
            or td.radius_law is None
            or td.radius_law.kind != "constant"
        ):
            return None
        radii.append(float(np.asarray(td.radius_law.r0, dtype=np.float64)))
    r0 = radii[0]
    if any(abs(r - r0) > 1.0e-12 for r in radii):
        return None
    v_pt = np.asarray(model.geometry.vertex_points[vertex_index], dtype=np.float64)
    n0, n1, n2 = normals[0], normals[1], normals[2]
    # Ensure right-handed frame (e1, e2, axis) matching outward orientation
    if float(np.dot(np.cross(n0, n1), n2)) < 0.0:
        n0, n1 = n1, n0
    center = v_pt - r0 * (n0 + n1 + n2)
    return center, r0, n0, n1, n2


def _convert_and_recertify_quartic_ribbon(
    td: _TracedEdgeData,
    policy: CertifiedApproximationPolicy,
    /,
    *,
    required: bool,
) -> tuple[bool, str]:
    """Convert ``td.surface`` to polynomial degree-(5 or 4, v_deg) and continuously recertify.

    Uses exact-G2 quintic cross-sections (u_degree=5) when ``policy.max_degree >= 5`` and
    quartic cross-sections (u_degree=4) when ``policy.max_degree == 4``. Combines successive
    error bounds by SUM (triangle inequality) and verifies ``policy`` limits.
    """
    if td.profile != "circular_g1" or td.quartic_converted:
        return True, ""
    if policy.max_degree < 4:
        if required:
            return (
                False,
                f"Polynomial circular ribbon conversion (u_degree>=4) exceeds policy.max_degree={policy.max_degree}.",
            )
        return False, ""
    rat_surf = td.surface
    if policy.max_degree >= 5:
        q_surf, station_err = _convert_ribbon_to_quintic_cross_section(rat_surf)
        expected_u_deg = 5
    else:
        q_surf, station_err = _convert_ribbon_to_quartic_cross_section(rat_surf)
        expected_u_deg = 4
    if not math.isfinite(station_err) or q_surf.u_degree != expected_u_deg:
        return (
            False,
            f"Failed to convert rational circular ribbon to degree-{expected_u_deg} polynomial.",
        )
    pos_diff, ang_diff, jac_lb = _certify_bspline_ribbon_against_reference(
        q_surf,
        rat_surf,
        pos_tol=max(1.0e-12, policy.position_tolerance - td.pos_bound),
        ang_tol=max(1.0e-12, policy.angular_tolerance - td.g1_bound),
        u_map_init="closest_u",
    )
    new_pos = td.pos_bound + pos_diff
    new_ang = td.g1_bound + ang_diff
    if (
        not (math.isfinite(new_pos) and math.isfinite(new_ang) and jac_lb > 0.0)
        or new_pos > policy.position_tolerance
        or new_ang > policy.angular_tolerance
        or _check_policy_patch_limits((q_surf,), policy) is not None
    ):
        return (
            False,
            f"Degree-{expected_u_deg} ribbon conversion exceeded policy after continuous recertification: "
            f"pos={new_pos:.3e} (tol={policy.position_tolerance:.3e}), "
            f"ang={new_ang:.3e} (tol={policy.angular_tolerance:.3e}), jac_lb={jac_lb:.3e}.",
        )
    td.surface = q_surf
    td.pos_bound = new_pos
    td.g1_bound = new_ang
    td.min_jac_lb = jac_lb
    td.quartic_converted = True
    return True, ""


def _check_diverging_rails_on_reflex_face(c1: BSplineCurve, c2: BSplineCurve, /) -> bool:
    """Return True if rails diverge from s=0 into a reflex face without crossing in [0,1]^2."""
    ctrl1 = np.asarray(c1.control_points, dtype=np.float64)
    w1 = np.asarray(c1.weights, dtype=np.float64)
    k1 = np.asarray(c1.knots, dtype=np.float64)
    ctrl2 = np.asarray(c2.control_points, dtype=np.float64)
    w2 = np.asarray(c2.weights, dtype=np.float64)
    k2 = np.asarray(c2.knots, dtype=np.float64)
    lo1 = float(k1[c1.degree])
    lo2 = float(k2[c2.degree])
    p1, dp1 = _eval_bspline_curve_host(ctrl1, w1, k1, c1.degree, lo1)
    p2, dp2 = _eval_bspline_curve_host(ctrl2, w2, k2, c2.degree, lo2)
    det = float(dp1[0] * (-dp2[1]) - (-dp2[0]) * dp1[1])
    if abs(det) <= 1.0e-14:
        return False
    diff = p2 - p1
    s1 = float((diff[0] * (-dp2[1]) - diff[1] * (-dp2[0])) / det)
    s2 = float((dp1[0] * diff[1] - dp1[1] * diff[0]) / det)
    return s1 <= 1.0e-9 and s2 <= 1.0e-9


def _build_corner_cap_for_vertex(
    model: BRepModel,
    vertex_index: int,
    traced: dict[int, _TracedEdgeData],
    *,
    corner_strategy: CornerBlendStrategy,
    setback_scale: float,
    policy: CertifiedApproximationPolicy,
    all_corner_vertices: frozenset[int],
) -> tuple[_CornerCapData | None, str]:
    """Compute setback parameters and corner cap patches for a full-valence vertex."""
    fan = _vertex_ccw_fan(model, vertex_index)
    if fan is None:
        return None, f"Vertex {vertex_index} does not have a valid manifold edge fan."
    ccw_edges, ccw_faces = fan
    n_sides = len(ccw_edges)
    if any(e_idx not in traced for e_idx in ccw_edges):
        return (
            None,
            f"Partial-valence corner at vertex {vertex_index} is unsupported; blend all incident edges.",
        )

    # Check if analytic_sphere applies (3-edge orthogonal equal-radius convex circular corner):
    # NEVER silently fall back when corner_strategy == "analytic_sphere" is explicitly requested!
    if corner_strategy == "analytic_sphere":
        sphere_info = _check_analytic_sphere_corner(
            model, vertex_index, ccw_edges, ccw_faces, traced
        )
        if sphere_info is None:
            return (
                None,
                f"corner_strategy='analytic_sphere' requires a 3-edge orthogonal "
                f"equal-radius convex circular planar corner at vertex {vertex_index}.",
            )
        center, rad, ax0, ax1, ax2 = sphere_info
        g = model.geometry
        away_flags: list[bool] = []
        s_trims: list[float] = []
        q_uvs: list[np.ndarray] = []
        for k, e_idx in enumerate(ccw_edges):
            td = traced[e_idx]
            away = td.v_start == vertex_index
            away_flags.append(away)
            t0, t1 = (
                float(v) for v in np.asarray(g.edge_ranges[e_idx], dtype=np.float64)
            )
            length = _edge_arc_length(g.curves[g.edge_curves[e_idx]], t0, t1)
            s_val = rad / length
            if s_val >= 0.48:
                return (
                    None,
                    f"Analytic sphere corner radius {rad} exceeds half edge length {length}.",
                )
            s_trims.append(s_val)
            f_k = ccw_faces[k]
            patch_k = model.patches[f_k]
            if not isinstance(patch_k, PlanePatch):
                return None, "Analytic sphere corner requires planar incident faces."
            n_k = _plane_unit_normal(
                patch_k, int(np.asarray(model.orientation, dtype=np.float64)[f_k])
            )
            q_uvs.append(_plane_uv(patch_k, center + rad * n_k))
            ok_q, err_q = _convert_and_recertify_quartic_ribbon(td, policy, required=True)
            if not ok_q:
                return None, err_q
        raw_c3: list[np.ndarray] = []
        raw_t3: list[np.ndarray] = []
        for k, e_idx in enumerate(ccw_edges):
            td = traced[e_idx]
            away = away_flags[k]
            v_eval = s_trims[k] if away else (1.0 - s_trims[k])
            v_dir = 1.0 if away else -1.0
            f_before = ccw_faces[(k - 1) % 3]
            flip_u = td.f_left != f_before
            c_k, tc_k = _eval_ribbon_cross_section_and_deriv(
                td.surface, v_eval, flip_u=flip_u, v_dir=v_dir
            )
            raw_c3.append(c_k)
            # Positive scalar G1 reparameterization of cylindrical cross-derivative matching
            # the spherical octant geodesic speed ratio at the arc midpoint (exact G1!).
            t_dir = tc_k[0] / max(1.0e-15, float(np.linalg.norm(tc_k[0])))
            raw_t3.append(np.stack((t_dir, 0.72 * t_dir, t_dir), axis=0))
        for k in range(3):
            raw_c3[(k + 1) % 3][0] = raw_c3[k][-1]
        c3_arr = np.stack(raw_c3, axis=0)
        t3_arr = np.stack(raw_t3, axis=0)
        # Fit 3-sector G1 biquintic octant cap onto the exact analytic sphere in the G1 subspace!
        oct_dir = (ax0 + ax1 + ax2) / math.sqrt(3.0)
        cap_sph = _synthesize_spherical_octant_cap(
            c3_arr,
            t3_arr,
            center,
            rad,
            oct_dir,
            policy=policy,
        )
        sph_rad_err = max(
            _certify_bspline_sphere_radial_error(patch, center, rad)
            for patch in cap_sph.patches
        )
        ok_sph, reason_sph = _check_evidence_policy(
            cap_sph.evidence, policy, cap_sph.patches
        )
        if (
            not ok_sph
            or (cap_sph.position_gap_bound + sph_rad_err) > policy.position_tolerance
        ):
            return (
                None,
                f"Spherical octant corner cap at vertex {vertex_index} exceeded policy: "
                f"pos={cap_sph.position_gap_bound:.3e}, sph_rad={sph_rad_err:.3e}, "
                f"g1={cap_sph.g1_angle_bound:.3e}, {reason_sph}",
            )
        return (
            _CornerCapData(
                vertex_index=vertex_index,
                ccw_edges=ccw_edges,
                ccw_faces=ccw_faces,
                edge_away_from_v=tuple(away_flags),
                setback_params=tuple(s_trims),
                rail_intersections_uv=tuple(q_uvs),
                strategy="analytic_sphere",
                setback_curves_3d=(),
                setback_curves_uv=(),
                cap_result=cap_sph,
                sphere_patch=SpherePatch(center, ax0, ax1, ax2, rad),
                sphere_radial_bound=sph_rad_err,
            ),
            "",
        )

    # General N >= 3 setback biquintic G1/G2 corner!
    g = model.geometry
    orient = np.asarray(model.orientation, dtype=np.float64)
    away_flags = []
    rail_on_face_after: list[BSplineCurve] = []
    rail_on_face_before: list[BSplineCurve] = []
    for k, e_idx in enumerate(ccw_edges):
        td = traced[e_idx]
        away = td.v_start == vertex_index
        away_flags.append(away)
        f_after = ccw_faces[k]
        f_before = ccw_faces[(k - 1) % n_sides]
        if td.f_left == f_after and td.f_right == f_before:
            p_after = td.rail1_pcurve
            p_before = td.rail2_pcurve
        elif td.f_right == f_after and td.f_left == f_before:
            p_after = td.rail2_pcurve
            p_before = td.rail1_pcurve
        else:
            return None, f"Face adjacency mismatch at corner vertex {vertex_index}."
        if not away:
            p_after = _reverse_bspline_curve(p_after)
            p_before = _reverse_bspline_curve(p_before)
        rail_on_face_after.append(p_after)
        rail_on_face_before.append(p_before)

    # Intersect adjacent rails on each face F_k: rail_on_face_after[k] with rail_on_face_before[k+1]
    s_left_hit = [0.0] * n_sides
    s_right_hit = [0.0] * n_sides
    q_uvs = []
    face_diverging: list[bool] = []
    v_pt_3d = np.asarray(g.vertex_points[vertex_index], dtype=np.float64)
    for k in range(n_sides):
        kp1 = (k + 1) % n_sides
        hit = _intersect_2d_bsplines(
            rail_on_face_after[k], rail_on_face_before[kp1], 0.2, 0.2
        )
        if hit is not None:
            s_k_right, s_kp1_left, uv_q = hit
            s_right_hit[k] = s_k_right
            s_left_hit[kp1] = s_kp1_left
            q_uvs.append(uv_q)
            face_diverging.append(False)
        elif _check_diverging_rails_on_reflex_face(
            rail_on_face_after[k], rail_on_face_before[kp1]
        ):
            # Mixed convex/concave reflex face: rails diverge away from V, so s_min = 0 on this face
            s_right_hit[k] = 0.0
            s_left_hit[kp1] = 0.0
            box_fk = np.asarray(model.parameter_bounds[ccw_faces[k]], dtype=np.float64)
            q_uvs.append(
                _project_point_to_patch(model.patches[ccw_faces[k]], v_pt_3d, box_fk)
            )
            face_diverging.append(True)
        else:
            return (
                None,
                f"Failed to intersect blend rails on face {ccw_faces[k]} at corner vertex {vertex_index}.",
            )

    # Compute C^inf smooth setback station s_k* > max(s_left_hit[k], s_right_hit[k])!
    # Using _smooth_max_float / _smooth_min_float eliminates the equal-radius AD kink!
    s_trims = []
    for k, e_idx in enumerate(ccw_edges):
        td = traced[e_idx]
        t0, t1 = (float(v) for v in np.asarray(g.edge_ranges[e_idx], dtype=np.float64))
        length = _edge_arc_length(g.curves[g.edge_curves[e_idx]], t0, t1)
        far_v = td.v_end if away_flags[k] else td.v_start
        s_max = 0.45 if far_v in all_corner_vertices else 0.78
        if td.radius_law is not None:
            r_loc = float(
                np.asarray(
                    td.radius_law.evaluate(0.0 if away_flags[k] else 1.0),
                    dtype=np.float64,
                )
            )
        else:
            tau_ch = 0.05 * (td.chamfer_d1 + td.chamfer_d2)
            r_loc = _smooth_max_float(td.chamfer_d1, td.chamfer_d2, tau_ch)
        margin_raw = setback_scale * (0.45 * r_loc / max(1.0e-12, length))
        tau_s = max(1.0e-5, 0.15 * margin_raw)
        s_min_k = _smooth_max_float(s_left_hit[k], s_right_hit[k], tau_s)
        if s_min_k >= s_max - 1.0e-4:
            return (
                None,
                f"Blend setback at corner vertex {vertex_index} exceeds available length on edge {e_idx}.",
            )
        avail = s_max - s_min_k
        tau_m = max(1.0e-6, 0.05 * avail)
        margin_s = _smooth_min_float(margin_raw, 0.55 * avail, tau_m)
        margin_s = _smooth_max_float(margin_s, 1.0e-3 * avail, 0.01 * tau_m)
        s_trims.append(s_min_k + margin_s)

    # Convert circular_g1 ribbons touching this corner to degree-4 polynomial cross-sections
    # with continuous recertification!
    for k, e_idx in enumerate(ccw_edges):
        td = traced[e_idx]
        ok_q, err_q = _convert_and_recertify_quartic_ribbon(td, policy, required=True)
        if not ok_q:
            return None, err_q

    # Assemble the 2N-sided boundary loop: (C_0, G_0, C_1, G_1, ..., C_{N-1}, G_{N-1})
    raw_curves: list[np.ndarray] = []
    raw_cross: list[np.ndarray] = []
    raw_second: list[np.ndarray] = []
    setback_curves_3d: list[BSplineCurve] = []
    setback_curves_uv: list[BSplineCurve] = []
    use_outer_g2 = corner_strategy == "setback_biquintic_g2" and all(
        traced[e_idx].profile == "quintic_g2" for e_idx in ccw_edges
    )

    for k, e_idx in enumerate(ccw_edges):
        td = traced[e_idx]
        away = away_flags[k]
        s_star = s_trims[k]
        v_eval = s_star if away else (1.0 - s_star)
        v_dir = 1.0 if away else -1.0
        f_before = ccw_faces[(k - 1) % n_sides]
        flip_u = td.f_left != f_before
        c_k, tc_k = _eval_ribbon_cross_section_and_deriv(
            td.surface, v_eval, flip_u=flip_u, v_dir=v_dir
        )
        if tc_k.shape[0] - 1 > 4:
            ts6 = np.linspace(0.0, 1.0, 6, dtype=np.float64)
            b5 = np.asarray(
                [
                    [
                        math.comb(5, i) * (float(t) ** i) * ((1.0 - float(t)) ** (5 - i))
                        for i in range(6)
                    ]
                    for t in ts6
                ],
                dtype=np.float64,
            )
            b3 = np.asarray(
                [
                    [
                        math.comb(3, i) * (float(t) ** i) * ((1.0 - float(t)) ** (3 - i))
                        for i in range(4)
                    ]
                    for t in ts6
                ],
                dtype=np.float64,
            )
            vals = b5 @ tc_k
            tc_fit = np.empty((4, 3), dtype=np.float64)
            tc_fit[0] = tc_k[0]
            tc_fit[3] = tc_k[-1]
            rhs = vals - (b3[:, 0:1] * tc_fit[0] + b3[:, 3:4] * tc_fit[3])
            mid_sol, *_ = np.linalg.lstsq(b3[:, 1:3], rhs, rcond=None)
            tc_fit[1:3] = mid_sol
            tc_k = tc_fit
        raw_curves.append(c_k)
        raw_cross.append(tc_k)
        if use_outer_g2:
            raw_second.append(
                _eval_ribbon_second_v_deriv(td.surface, v_eval, flip_u=flip_u)
            )

        kp1 = (k + 1) % n_sides
        uv_b, duv_b = _eval_bspline_curve_host(
            np.asarray(rail_on_face_after[k].control_points, dtype=np.float64),
            np.asarray(rail_on_face_after[k].weights, dtype=np.float64),
            np.asarray(rail_on_face_after[k].knots, dtype=np.float64),
            rail_on_face_after[k].degree,
            s_trims[k],
        )
        uv_a, duv_a = _eval_bspline_curve_host(
            np.asarray(rail_on_face_before[kp1].control_points, dtype=np.float64),
            np.asarray(rail_on_face_before[kp1].weights, dtype=np.float64),
            np.asarray(rail_on_face_before[kp1].knots, dtype=np.float64),
            rail_on_face_before[kp1].degree,
            s_trims[kp1],
        )
        g_ctrl, tg_ctrl, g_3d, g_uv = _build_face_setback_curve(
            model.patches[ccw_faces[k]],
            int(orient[ccw_faces[k]]),
            uv_b,
            -duv_b,
            uv_a,
            duv_a,
            q_uvs[k],
        )
        raw_curves.append(g_ctrl)
        raw_cross.append(tg_ctrl)
        if use_outer_g2:
            face_p = model.patches[ccw_faces[k]]
            if isinstance(face_p, PlanePatch):
                raw_second.append(np.zeros((4, 3), dtype=np.float64))
            else:
                ts4 = np.asarray((0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0), dtype=np.float64)
                b3_m = np.asarray(
                    [
                        [
                            math.comb(3, i)
                            * (float(t) ** i)
                            * ((1.0 - float(t)) ** (3 - i))
                            for i in range(4)
                        ]
                        for t in ts4
                    ],
                    dtype=np.float64,
                )
                bt_deg = tg_ctrl.shape[0] - 1
                bt_m = np.asarray(
                    [
                        [
                            math.comb(bt_deg, i)
                            * (float(t) ** i)
                            * ((1.0 - float(t)) ** (bt_deg - i))
                            for i in range(bt_deg + 1)
                        ]
                        for t in ts4
                    ],
                    dtype=np.float64,
                )
                uv_c_arr = np.asarray(g_uv.control_points, dtype=np.float64)
                k_samples = np.empty((4, 3), dtype=np.float64)
                for idx_t in range(4):
                    uv_t = b3_m[idx_t] @ uv_c_arr
                    dir_t = bt_m[idx_t] @ tg_ctrl
                    k_samples[idx_t] = _surface_second_directional_deriv(
                        face_p, uv_t, dir_t
                    )
                raw_second.append(np.linalg.solve(b3_m, k_samples))
        setback_curves_3d.append(g_3d)
        setback_curves_uv.append(g_uv)

    for k in range(n_sides):
        c_idx = 2 * k
        g_idx = 2 * k + 1
        next_c = (2 * (k + 1)) % (2 * n_sides)
        raw_curves[g_idx][0] = raw_curves[c_idx][-1]
        raw_curves[g_idx][-1] = raw_curves[next_c][0]
        g3 = setback_curves_3d[k]
        g3_ctrl = np.asarray(g3.control_points, dtype=np.float64).copy()
        g3_ctrl[0] = raw_curves[g_idx][0]
        g3_ctrl[-1] = raw_curves[g_idx][-1]
        setback_curves_3d[k] = BSplineCurve(
            g3_ctrl,
            np.asarray(g3.weights, dtype=np.float64),
            np.asarray(g3.knots, dtype=np.float64),
            g3.degree,
        )

    max_b_deg = max(c.shape[0] - 1 for c in raw_curves)
    max_t_deg = max(t.shape[0] - 1 for t in raw_cross)
    curves_arr = np.stack([_elevate_bezier(c, max_b_deg) for c in raw_curves], axis=0)
    cross_arr = np.stack([_elevate_bezier(t, max_t_deg) for t in raw_cross], axis=0)
    second_arr: np.ndarray | None = None
    if use_outer_g2 and raw_second:
        max_k_deg = max(s.shape[0] - 1 for s in raw_second)
        second_arr = np.stack([_elevate_bezier(s, max_k_deg) for s in raw_second], axis=0)

    continuity: ExtraordinaryCornerContinuity = (
        "G2" if corner_strategy == "setback_biquintic_g2" else "G1"
    )
    cap = synthesize_extraordinary_corner_cap(
        curves_arr,
        cross_arr,
        continuity=continuity,
        second_cross_derivatives=second_arr,
        policy=policy,
    )
    ok_cap, reason_cap = _check_evidence_policy(cap.evidence, policy, cap.patches)
    if not ok_cap:
        return (
            None,
            f"Corner cap at vertex {vertex_index} exceeded approximation policy: "
            f"pos={cap.position_gap_bound:.3e}, g1={cap.g1_angle_bound:.3e}, "
            f"jac_lb={cap.minimum_jacobian_lower_bound:.3e}, {reason_cap} {cap.evidence.reason}",
        )
    return (
        _CornerCapData(
            vertex_index=vertex_index,
            ccw_edges=ccw_edges,
            ccw_faces=ccw_faces,
            edge_away_from_v=tuple(away_flags),
            setback_params=tuple(s_trims),
            rail_intersections_uv=tuple(q_uvs),
            strategy=corner_strategy,
            setback_curves_3d=tuple(setback_curves_3d),
            setback_curves_uv=tuple(setback_curves_uv),
            cap_result=cap,
            face_diverging=tuple(face_diverging),
        ),
        "",
    )


# ---------------------------------------------------------------------------
# General Coons UV transfinite trimming for curved 4-sided support faces
# ---------------------------------------------------------------------------


def _eval_pcurve_chain(
    segments: Sequence[tuple[AbstractCurve, float, float, bool]], t: float, /
) -> np.ndarray:
    """Evaluate a piecewise chain of 2D p-curves over normalized t in [0, 1]."""
    n_seg = len(segments)
    scaled = float(np.clip(t, 0.0, 1.0)) * n_seg
    idx = min(n_seg - 1, int(math.floor(scaled)))
    local = scaled - idx
    curve, a, b, rev = segments[idx]
    param = b - local * (b - a) if rev else a + local * (b - a)
    return np.asarray(
        curve.evaluate(jnp.asarray(param, dtype=jnp.float64)), dtype=np.float64
    )


def _eval_pcurve_chain_with_deriv(
    segments: Sequence[tuple[AbstractCurve, float, float, bool]], t: float, /
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 2D p-curve chain value and first derivative w.r.t. normalized t in [0, 1]."""
    n_seg = len(segments)
    scaled = float(np.clip(t, 0.0, 1.0)) * n_seg
    idx = min(n_seg - 1, int(math.floor(scaled)))
    local = scaled - idx
    curve, a, b, rev = segments[idx]
    span = b - a
    param = b - local * span if rev else a + local * span
    deriv_scale = (-span if rev else span) * float(n_seg)
    if isinstance(curve, LineCurve):
        orig = np.asarray(curve.origin, dtype=np.float64)
        d = np.asarray(curve.direction, dtype=np.float64)
        return orig + param * d, deriv_scale * d
    if isinstance(curve, ExactLineCurve):
        orig = np.asarray(curve.first, dtype=np.float64)
        d = np.asarray(curve.last, dtype=np.float64) - orig
        return orig + param * d, deriv_scale * d
    if isinstance(curve, BSplineCurve):
        ctrl = np.asarray(curve.control_points, dtype=np.float64)
        w = np.asarray(curve.weights, dtype=np.float64)
        kn = np.asarray(curve.knots, dtype=np.float64)
        b0, b1 = _bspline_basis_deriv1_row(kn, curve.degree, ctrl.shape[0], param)
        hw = ctrl * w[:, None]
        w_v = float(b0 @ w)
        dw_v = float(b1 @ w)
        a_v = b0 @ hw
        da_v = b1 @ hw
        pt = a_v / w_v
        dpt = (da_v - dw_v * pt) / w_v
        return pt, deriv_scale * dpt
    pt_j, dpt_j = jax.jvp(
        lambda s: curve.evaluate(s),
        (jnp.asarray(param, dtype=jnp.float64),),
        (jnp.asarray(deriv_scale, dtype=jnp.float64),),
    )
    return np.asarray(pt_j, dtype=np.float64), np.asarray(dpt_j, dtype=np.float64)


def _pcurve_chain_jet2_box_2d(
    segments: Sequence[tuple[AbstractCurve, float, float, bool]],
    t_lo: float,
    t_hi: float,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Outward-rounded 2nd-order box ``(c, dc, d2c)`` for non-rational line/B-spline chain."""
    n_seg = len(segments)
    s_lo = float(np.clip(t_lo, 0.0, 1.0)) * n_seg
    s_hi = float(np.clip(t_hi, 0.0, 1.0)) * n_seg
    i_start = min(n_seg - 1, int(math.floor(s_lo)))
    i_end = min(n_seg - 1, max(i_start, int(math.ceil(s_hi)) - 1))
    if i_end != i_start:
        return None
    c_lo = np.full((2,), np.inf, dtype=np.float64)
    c_hi = np.full((2,), -np.inf, dtype=np.float64)
    dc_lo = np.full((2,), np.inf, dtype=np.float64)
    dc_hi = np.full((2,), -np.inf, dtype=np.float64)
    d2_lo = np.full((2,), np.inf, dtype=np.float64)
    d2_hi = np.full((2,), -np.inf, dtype=np.float64)
    zero2 = np.zeros((2,), dtype=np.float64)
    loc_a = max(0.0, s_lo - i_start)
    loc_b = min(1.0, s_hi - i_start)
    if loc_b < loc_a:
        return None
    curve, a, b, rev = segments[i_start]
    span = b - a
    p_a = b - loc_b * span if rev else a + loc_a * span
    p_b = b - loc_a * span if rev else a + loc_b * span
    deriv_scale = (-span if rev else span) * float(n_seg)
    d2_scale = deriv_scale * deriv_scale
    if isinstance(curve, (LineCurve, ExactLineCurve)):
        if isinstance(curve, LineCurve):
            orig = np.asarray(curve.origin, dtype=np.float64)
            d = np.asarray(curve.direction, dtype=np.float64)
        else:
            orig = np.asarray(curve.first, dtype=np.float64)
            d = np.asarray(curve.last, dtype=np.float64) - orig
        t_lo_v, t_hi_v = _iv_mul(p_a, p_b, d, d)
        c_lo = np.nextafter(orig + t_lo_v, -np.inf)
        c_hi = np.nextafter(orig + t_hi_v, np.inf)
        dc_lo, dc_hi = _iv_mul(deriv_scale, deriv_scale, d, d)
        return c_lo, c_hi, dc_lo, dc_hi, zero2, zero2
    if isinstance(curve, BSplineCurve):
        w = np.asarray(curve.weights, dtype=np.float64)
        if not np.allclose(w, 1.0, rtol=0.0, atol=1.0e-14):
            return None
        ctrl = np.asarray(curve.control_points, dtype=np.float64)
        kn = np.asarray(curve.knots, dtype=np.float64)
        if p_b - p_a <= 1.0e-14:
            p_lo_s = max(float(kn[curve.degree]), p_a - 1.0e-12)
            p_hi_s = min(float(kn[ctrl.shape[0]]), p_b + 1.0e-12)
        else:
            p_lo_s, p_hi_s = p_a, p_b
        sub_raw, sub_kn = _extract_bspline_curve_subinterval_raw(
            ctrl, kn, curve.degree, p_lo_s, p_hi_s, weights=w
        )
        sc = sub_raw[:, :-1]
        sh = np.concatenate((sc, np.ones((sc.shape[0], 1), dtype=np.float64)), axis=-1)
        bspans = _bspline_bezier_spans_1d(sh, sub_kn, curve.degree)
        if not bspans:
            return None
        deg = curve.degree
        for ba, bb, bh in bspans:
            bc_s = bh[:, :2]
            inv_lo = math.nextafter(1.0 / max(1.0e-15, bb - ba), -math.inf)
            inv_hi = math.nextafter(1.0 / max(1.0e-15, bb - ba), math.inf)
            c_lo = np.minimum(c_lo, np.nextafter(np.min(bc_s, axis=0), -np.inf))
            c_hi = np.maximum(c_hi, np.nextafter(np.max(bc_s, axis=0), np.inf))
            d1_lo, d1_hi = _iv_sub(bc_s[1:], bc_s[1:], bc_s[:-1], bc_s[:-1])
            sc1_lo, sc1_hi = _iv_mul(
                float(deg) * deriv_scale, float(deg) * deriv_scale, inv_lo, inv_hi
            )
            b1_lo, b1_hi = _iv_mul(sc1_lo, sc1_hi, d1_lo, d1_hi)
            dc_lo = np.minimum(dc_lo, np.min(b1_lo, axis=0))
            dc_hi = np.maximum(dc_hi, np.max(b1_hi, axis=0))
            if deg >= 2:
                dd_lo, dd_hi = _iv_sub(d1_lo[1:], d1_hi[1:], d1_lo[:-1], d1_hi[:-1])
                sc2_lo, sc2_hi = _iv_mul(
                    float(deg * (deg - 1)) * d2_scale,
                    float(deg * (deg - 1)) * d2_scale,
                    *_iv_mul(inv_lo, inv_hi, inv_lo, inv_hi),
                )
                b2_lo, b2_hi = _iv_mul(sc2_lo, sc2_hi, dd_lo, dd_hi)
                d2_lo = np.minimum(d2_lo, np.min(b2_lo, axis=0))
                d2_hi = np.maximum(d2_hi, np.max(b2_hi, axis=0))
            else:
                d2_lo = np.minimum(d2_lo, zero2)
                d2_hi = np.maximum(d2_hi, zero2)
        return c_lo, c_hi, dc_lo, dc_hi, d2_lo, d2_hi
    return None


def _elevate_bezier_1d_to_cubic(pts: np.ndarray, /) -> np.ndarray | None:
    """Elevate a 1D Bezier curve of degree 1, 2, or 3 exactly to degree 3."""
    n = pts.shape[0]
    if n == 4:
        return pts
    if n == 2:
        p0, p1 = pts[0], pts[1]
        return np.stack((p0, (2.0 * p0 + p1) / 3.0, (p0 + 2.0 * p1) / 3.0, p1), axis=0)
    if n == 3:
        p0, p1, p2 = pts[0], pts[1], pts[2]
        return np.stack((p0, (p0 + 2.0 * p1) / 3.0, (2.0 * p1 + p2) / 3.0, p2), axis=0)
    return None


def _precompute_pcurve_chain_cubic_spans(
    segments: Sequence[tuple[AbstractCurve, float, float, bool]], /
) -> list[tuple[float, float, np.ndarray]] | None:
    """Pre-extract a 2D p-curve chain into exact non-rational cubic Bezier spans on [0, 1]."""
    n_seg = len(segments)
    if n_seg == 0:
        return None
    spans: list[tuple[float, float, np.ndarray]] = []
    for idx, (curve, a, b, rev) in enumerate(segments):
        span = b - a
        if span <= 1.0e-15:
            return None
        if isinstance(curve, (LineCurve, ExactLineCurve)):
            if isinstance(curve, LineCurve):
                orig = np.asarray(curve.origin, dtype=np.float64)
                d = np.asarray(curve.direction, dtype=np.float64)
            else:
                orig = np.asarray(curve.first, dtype=np.float64)
                d = np.asarray(curve.last, dtype=np.float64) - orig
            p_a = orig + a * d
            p_b = orig + b * d
            c2 = np.stack((p_b, p_a) if rev else (p_a, p_b), axis=0)
            c4 = _elevate_bezier_1d_to_cubic(c2)
            if c4 is None:
                return None
            spans.append((idx / float(n_seg), (idx + 1) / float(n_seg), c4))
        elif isinstance(curve, BSplineCurve):
            if curve.degree > 3:
                return None
            w = np.asarray(curve.weights, dtype=np.float64)
            if not np.allclose(w, 1.0, rtol=0.0, atol=1.0e-14):
                return None
            ctrl = np.asarray(curve.control_points, dtype=np.float64)
            kn = np.asarray(curve.knots, dtype=np.float64)
            sub_raw, sub_kn = _extract_bspline_curve_subinterval_raw(
                ctrl, kn, curve.degree, a, b, weights=w
            )
            sc = sub_raw[:, :-1]
            sh = np.concatenate(
                (sc, np.ones((sc.shape[0], 1), dtype=np.float64)), axis=-1
            )
            bspans = _bspline_bezier_spans_1d(sh, sub_kn, curve.degree)
            if not bspans:
                return None
            for ba, bb, bh in bspans:
                if bb - ba <= 1.0e-15:
                    continue
                c_pts = bh[:, :2]
                if rev:
                    tau0 = (idx + (b - bb) / span) / float(n_seg)
                    tau1 = (idx + (b - ba) / span) / float(n_seg)
                    c_pts = c_pts[::-1].copy()
                else:
                    tau0 = (idx + (ba - a) / span) / float(n_seg)
                    tau1 = (idx + (bb - a) / span) / float(n_seg)
                c4 = _elevate_bezier_1d_to_cubic(c_pts)
                if c4 is None:
                    return None
                spans.append((tau0, tau1, c4))
        else:
            return None
    spans.sort(key=lambda item: item[0])
    return spans


def _clip_cubic_chain_span(
    spans: Sequence[tuple[float, float, np.ndarray]], ta: float, tb: float, /
) -> tuple[np.ndarray, np.ndarray] | None:
    """Clip a single enclosing pre-extracted cubic Bezier span to ``[ta, tb]``."""
    for tau0, tau1, ctrl in spans:
        if ta >= tau0 - 1.0e-12 and tb <= tau1 + 1.0e-12 and tau1 - tau0 > 1.0e-15:
            a_rel = float(np.clip((ta - tau0) / (tau1 - tau0), 0.0, 1.0))
            b_rel = float(np.clip((tb - tau0) / (tau1 - tau0), a_rel, 1.0))
            return _iv_bezier_clip_axis0(ctrl, ctrl, a_rel, b_rel)
    return None


def _pcurve_chain_box_2d(
    segments: Sequence[tuple[AbstractCurve, float, float, bool]],
    t_lo: float,
    t_hi: float,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Outward-rounded 2D box bounds ``(c_lo, c_hi, dc_lo, dc_hi)`` on chain over ``[t_lo, t_hi]``."""
    n_seg = len(segments)
    s_lo = float(np.clip(t_lo, 0.0, 1.0)) * n_seg
    s_hi = float(np.clip(t_hi, 0.0, 1.0)) * n_seg
    i_start = min(n_seg - 1, int(math.floor(s_lo)))
    i_end = min(n_seg - 1, max(i_start, int(math.ceil(s_hi)) - 1))
    c_lo = np.full((2,), np.inf, dtype=np.float64)
    c_hi = np.full((2,), -np.inf, dtype=np.float64)
    dc_lo = np.full((2,), np.inf, dtype=np.float64)
    dc_hi = np.full((2,), -np.inf, dtype=np.float64)
    for idx in range(i_start, i_end + 1):
        loc_a = max(0.0, s_lo - idx)
        loc_b = min(1.0, s_hi - idx)
        if loc_b < loc_a:
            continue
        curve, a, b, rev = segments[idx]
        span = b - a
        p_a = b - loc_b * span if rev else a + loc_a * span
        p_b = b - loc_a * span if rev else a + loc_b * span
        deriv_scale = (-span if rev else span) * float(n_seg)
        if isinstance(curve, (LineCurve, ExactLineCurve)):
            if isinstance(curve, LineCurve):
                orig = np.asarray(curve.origin, dtype=np.float64)
                d = np.asarray(curve.direction, dtype=np.float64)
            else:
                orig = np.asarray(curve.first, dtype=np.float64)
                d = np.asarray(curve.last, dtype=np.float64) - orig
            t_lo_v, t_hi_v = _iv_mul(p_a, p_b, d, d)
            v_lo = np.nextafter(orig + t_lo_v, -np.inf)
            v_hi = np.nextafter(orig + t_hi_v, np.inf)
            dv_lo, dv_hi = _iv_mul(deriv_scale, deriv_scale, d, d)
        elif isinstance(curve, BSplineCurve):
            ctrl = np.asarray(curve.control_points, dtype=np.float64)
            w = np.asarray(curve.weights, dtype=np.float64)
            kn = np.asarray(curve.knots, dtype=np.float64)
            if p_b - p_a <= 1.0e-14:
                p_lo_s = max(float(kn[curve.degree]), p_a - 1.0e-12)
                p_hi_s = min(float(kn[ctrl.shape[0]]), p_b + 1.0e-12)
            else:
                p_lo_s, p_hi_s = p_a, p_b
            sub_raw, sub_kn = _extract_bspline_curve_subinterval_raw(
                ctrl, kn, curve.degree, p_lo_s, p_hi_s, weights=w
            )
            sc = sub_raw[:, :-1]
            sw = sub_raw[:, -1]
            if not np.all(sw > 0.0):
                return None
            sh = np.concatenate((sc * sw[:, None], sw[:, None]), axis=-1)
            bspans = _bspline_bezier_spans_1d(sh, sub_kn, curve.degree)
            if not bspans:
                return None
            v_lo = np.full((2,), np.inf, dtype=np.float64)
            v_hi = np.full((2,), -np.inf, dtype=np.float64)
            dv_lo = np.full((2,), np.inf, dtype=np.float64)
            dv_hi = np.full((2,), -np.inf, dtype=np.float64)
            for ba, bb, bh in bspans:
                bw_s = bh[:, 2]
                if not np.all(bw_s > 0.0):
                    return None
                bc_s = bh[:, :2] / bw_s[:, None]
                v_lo = np.minimum(v_lo, np.nextafter(np.min(bc_s, axis=0), -np.inf))
                v_hi = np.maximum(v_hi, np.nextafter(np.max(bc_s, axis=0), np.inf))
                # Rational derivative enclosure on Bezier piece
                deg = curve.degree
                inv_span = 1.0 / max(1.0e-15, bb - ba)
                hp_lo, hp_hi = _iv_mul(
                    float(deg) * inv_span,
                    float(deg) * inv_span,
                    *_iv_sub(bh[1:, :2], bh[1:, :2], bh[:-1, :2], bh[:-1, :2]),
                )
                wp_lo, wp_hi = _iv_mul(
                    float(deg) * inv_span,
                    float(deg) * inv_span,
                    *_iv_sub(bw_s[1:], bw_s[1:], bw_s[:-1], bw_s[:-1]),
                )
                wmin, wmax = float(np.min(bw_s)), float(np.max(bw_s))
                inv_w_lo = math.nextafter(1.0 / wmax, -math.inf)
                inv_w_hi = math.nextafter(1.0 / wmin, math.inf)
                pt_b_lo = np.min(bc_s, axis=0)
                pt_b_hi = np.max(bc_s, axis=0)
                num_lo, num_hi = _iv_sub(
                    np.min(hp_lo, axis=0),
                    np.max(hp_hi, axis=0),
                    *_iv_mul(
                        float(np.min(wp_lo)), float(np.max(wp_hi)), pt_b_lo, pt_b_hi
                    ),
                )
                dp_lo, dp_hi = _iv_mul(num_lo, num_hi, inv_w_lo, inv_w_hi)
                sd_lo, sd_hi = _iv_mul(deriv_scale, deriv_scale, dp_lo, dp_hi)
                dv_lo = np.minimum(dv_lo, sd_lo)
                dv_hi = np.maximum(dv_hi, sd_hi)
        else:
            return None
        c_lo = np.minimum(c_lo, v_lo)
        c_hi = np.maximum(c_hi, v_hi)
        dc_lo = np.minimum(dc_lo, dv_lo)
        dc_hi = np.maximum(dc_hi, dv_hi)
    return c_lo, c_hi, dc_lo, dc_hi


def _coons_reparameterize_4sided_face(
    source_patch: AbstractSurfacePatch,
    source_orient: int,
    side_chains_2d: tuple[
        tuple[tuple[AbstractCurve, float, float, bool], ...],
        tuple[tuple[AbstractCurve, float, float, bool], ...],
        tuple[tuple[AbstractCurve, float, float, bool], ...],
        tuple[tuple[AbstractCurve, float, float, bool], ...],
    ],
    side_curves_3d: tuple[
        BSplineCurve | None,
        BSplineCurve | None,
        BSplineCurve | None,
        BSplineCurve | None,
    ],
    policy: CertifiedApproximationPolicy,
    /,
) -> tuple[BSplineSurfacePatch, float, float, float] | None:
    """Fit and continuously certify a boundary-conforming BSplineSurfacePatch S(s, t)
    over [0, 1]^2 matching ``source_patch(Phi(s, t))`` via bilinear Coons UV blending.

    Returns ``(patch, pos_error_bound, oriented_normal_angle_bound, jac_lower_bound)``.
    """
    if policy.max_degree < 3:
        return None
    south, east, north, west = side_chains_2d
    p00 = _eval_pcurve_chain(south, 0.0)
    p10 = _eval_pcurve_chain(south, 1.0)
    p01 = _eval_pcurve_chain(north, 0.0)
    p11 = _eval_pcurve_chain(north, 1.0)

    def phi(s: float, t: float) -> np.ndarray:
        cs = _eval_pcurve_chain(south, s)
        cn = _eval_pcurve_chain(north, s)
        cw = _eval_pcurve_chain(west, t)
        ce = _eval_pcurve_chain(east, t)
        return (
            (1.0 - t) * cs
            + t * cn
            + (1.0 - s) * cw
            + s * ce
            - (1.0 - s) * (1.0 - t) * p00
            - s * (1.0 - t) * p10
            - (1.0 - s) * t * p01
            - s * t * p11
        )

    def phi_box(
        sa: float, sb: float, ta: float, tb: float
    ) -> (
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        | None
    ):
        s_b = _pcurve_chain_box_2d(south, sa, sb)
        n_b = _pcurve_chain_box_2d(north, sa, sb)
        w_b = _pcurve_chain_box_2d(west, ta, tb)
        e_b = _pcurve_chain_box_2d(east, ta, tb)
        if s_b is None or n_b is None or w_b is None or e_b is None:
            return None
        cs_lo, cs_hi, dcs_lo, dcs_hi = s_b
        cn_lo, cn_hi, dcn_lo, dcn_hi = n_b
        cw_lo, cw_hi, dcw_lo, dcw_hi = w_b
        ce_lo, ce_hi, dce_lo, dce_hi = e_b
        oms_lo, oms_hi = (
            math.nextafter(1.0 - sb, -math.inf),
            math.nextafter(1.0 - sa, math.inf),
        )
        omt_lo, omt_hi = (
            math.nextafter(1.0 - tb, -math.inf),
            math.nextafter(1.0 - ta, math.inf),
        )
        # Phi_s = (1-t)*cs' + t*cn' + (ce - cw) - (1-t)*(p10 - p00) - t*(p11 - p01)
        t1_lo, t1_hi = _iv_mul(omt_lo, omt_hi, dcs_lo, dcs_hi)
        t2_lo, t2_hi = _iv_mul(ta, tb, dcn_lo, dcn_hi)
        t3_lo, t3_hi = _iv_sub(ce_lo, ce_hi, cw_lo, cw_hi)
        d_bot = p10 - p00
        d_top = p11 - p01
        t4_lo, t4_hi = _iv_mul(-omt_hi, -omt_lo, d_bot, d_bot)
        t5_lo, t5_hi = _iv_mul(-tb, -ta, d_top, d_top)
        phis_lo, phis_hi = _iv_sum(
            np.stack((t1_lo, t2_lo, t3_lo, t4_lo, t5_lo), axis=0),
            np.stack((t1_hi, t2_hi, t3_hi, t4_hi, t5_hi), axis=0),
            0,
        )
        # Phi_t = (1-s)*cw' + s*ce' + (cn - cs) - (1-s)*(p01 - p00) - s*(p11 - p10)
        u1_lo, u1_hi = _iv_mul(oms_lo, oms_hi, dcw_lo, dcw_hi)
        u2_lo, u2_hi = _iv_mul(sa, sb, dce_lo, dce_hi)
        u3_lo, u3_hi = _iv_sub(cn_lo, cn_hi, cs_lo, cs_hi)
        d_left = p01 - p00
        d_right = p11 - p10
        u4_lo, u4_hi = _iv_mul(-oms_hi, -oms_lo, d_left, d_left)
        u5_lo, u5_hi = _iv_mul(-sb, -sa, d_right, d_right)
        phit_lo, phit_hi = _iv_sum(
            np.stack((u1_lo, u2_lo, u3_lo, u4_lo, u5_lo), axis=0),
            np.stack((u1_hi, u2_hi, u3_hi, u4_hi, u5_hi), axis=0),
            0,
        )
        # Centered MVT enclosure for Phi(B)
        sm, tm = 0.5 * (sa + sb), 0.5 * (ta + tb)
        hs, ht = 0.5 * (sb - sa), 0.5 * (tb - ta)
        pm = phi(sm, tm)
        rs_lo, rs_hi = _iv_mul(-hs, hs, phis_lo, phis_hi)
        rt_lo, rt_hi = _iv_mul(-ht, ht, phit_lo, phit_hi)
        uv_lo, uv_hi = _iv_sum(
            np.stack((pm, rs_lo, rt_lo), axis=0),
            np.stack((pm, rs_hi, rt_hi), axis=0),
            0,
        )
        return uv_lo, uv_hi, phis_lo, phis_hi, phit_lo, phit_hi

    def _refine_cubic_to_knots(
        curve: BSplineCurve, target_knots: np.ndarray
    ) -> BSplineCurve:
        kn = np.asarray(curve.knots, dtype=np.float64)
        n_c = curve.control_points.shape[0]
        lo_k, hi_k = float(kn[3]), float(kn[n_c])
        kn_norm = (kn - lo_k) / (hi_k - lo_k)
        kn_norm[:4] = 0.0
        kn_norm[-4:] = 1.0
        ctrl_w = np.concatenate(
            (
                np.asarray(curve.control_points, dtype=np.float64)
                * np.asarray(curve.weights, dtype=np.float64)[:, None],
                np.asarray(curve.weights, dtype=np.float64)[:, None],
            ),
            axis=-1,
        )
        cur_int = list(kn_norm[4:-4])
        tgt_int = list(target_knots[4:-4])
        to_insert: list[float] = []
        used = [False] * len(cur_int)
        for tk in tgt_int:
            found = False
            for idx_c, ck in enumerate(cur_int):
                if not used[idx_c] and abs(ck - tk) <= 1.0e-11:
                    used[idx_c] = True
                    found = True
                    break
            if not found:
                to_insert.append(float(tk))
        cur_kn = kn_norm
        for tk in to_insert:
            ctrl_w, cur_kn = _insert_knot_1d(ctrl_w, cur_kn, 3, tk)
        w_out = ctrl_w[:, -1]
        p_out = ctrl_w[:, :-1] / w_out[:, None]
        return BSplineCurve(p_out, w_out, cur_kn, 3)

    def axis_knots_and_params(
        c_lo: BSplineCurve | None, c_hi: BSplineCurve | None, n_default: int
    ) -> tuple[np.ndarray, int, np.ndarray, BSplineCurve | None, BSplineCurve | None]:
        knot_mults: list[tuple[float, int]] = []

        def add_knots(crv: BSplineCurve) -> None:
            kn = np.asarray(crv.knots, dtype=np.float64)
            n_c = crv.control_points.shape[0]
            lo_k, hi_k = float(kn[3]), float(kn[n_c])
            kn_norm = (kn - lo_k) / (hi_k - lo_k)
            interior = kn_norm[4:-4]
            idx = 0
            while idx < interior.shape[0]:
                val = float(interior[idx])
                mult = 1
                while (
                    idx + mult < interior.shape[0]
                    and abs(float(interior[idx + mult]) - val) <= 1.0e-11
                ):
                    mult += 1
                merged = False
                for m_i, (ev, em) in enumerate(knot_mults):
                    if abs(ev - val) <= 1.0e-11:
                        knot_mults[m_i] = (ev, max(em, mult))
                        merged = True
                        break
                if not merged and 1.0e-11 < val < 1.0 - 1.0e-11:
                    knot_mults.append((val, min(3, mult)))
                idx += mult

        if c_lo is not None and c_lo.degree == 3:
            add_knots(c_lo)
        if c_hi is not None and c_hi.degree == 3:
            add_knots(c_hi)
        knot_mults.sort(key=lambda pair: pair[0])
        interior_list = [val for val, mult in knot_mults for _ in range(mult)]
        capped_default = min(n_default, policy.max_spans + 3)
        while len(interior_list) + 4 < capped_default:
            breaks = [0.0] + sorted(set(interior_list)) + [1.0]
            widest_i = max(
                range(len(breaks) - 1), key=lambda k: breaks[k + 1] - breaks[k]
            )
            mid = 0.5 * (breaks[widest_i] + breaks[widest_i + 1])
            interior_list.append(mid)
            interior_list.sort()
        kn_merged = np.asarray(
            [0.0, 0.0, 0.0, 0.0] + interior_list + [1.0, 1.0, 1.0, 1.0], dtype=np.float64
        )
        n_c = kn_merged.shape[0] - 4
        grev = np.asarray(
            [float(np.mean(kn_merged[j + 1 : j + 4])) for j in range(n_c)],
            dtype=np.float64,
        )
        grev[0] = 0.0
        grev[-1] = 1.0
        r_lo = (
            _refine_cubic_to_knots(c_lo, kn_merged)
            if (c_lo is not None and c_lo.degree == 3)
            else None
        )
        r_hi = (
            _refine_cubic_to_knots(c_hi, kn_merged)
            if (c_hi is not None and c_hi.degree == 3)
            else None
        )
        return kn_merged, 3, grev, r_lo, r_hi

    s_knots, s_deg, s_params, r_south, r_north = axis_knots_and_params(
        side_curves_3d[0], side_curves_3d[2], 13
    )
    t_knots, t_deg, t_params, r_west, r_east = axis_knots_and_params(
        side_curves_3d[3], side_curves_3d[1], 13
    )
    if (
        _count_knot_spans(s_knots, s_deg) > policy.max_spans
        or _count_knot_spans(t_knots, t_deg) > policy.max_spans
    ):
        return None
    ns = s_params.shape[0]
    nt = t_params.shape[0]
    mat_s = np.stack(
        [_bspline_basis_row(s_knots, s_deg, ns, float(s)) for s in s_params], axis=0
    )
    mat_t = np.stack(
        [_bspline_basis_row(t_knots, t_deg, nt, float(t)) for t in t_params], axis=0
    )
    grid = np.empty((ns, nt, 3), dtype=np.float64)
    for i, s in enumerate(s_params):
        for j, t in enumerate(t_params):
            uv = phi(float(s), float(t))
            grid[i, j] = np.asarray(
                source_patch.evaluate(jnp.asarray(uv, dtype=jnp.float64)),
                dtype=np.float64,
            )
    tmp = np.empty((ns, nt, 3), dtype=np.float64)
    ctrl = np.empty((ns, nt, 3), dtype=np.float64)
    try:
        for c in range(3):
            tmp[:, :, c] = np.linalg.solve(mat_s, grid[:, :, c])
            ctrl[:, :, c] = np.linalg.solve(mat_t, tmp[:, :, c].T).T
    except np.linalg.LinAlgError:
        return None

    if (
        r_south is not None
        and r_south.control_points.shape[0] == ns
        and np.allclose(r_south.weights, 1.0)
    ):
        ctrl[:, 0, :] = np.asarray(r_south.control_points, dtype=np.float64)
    if (
        r_north is not None
        and r_north.control_points.shape[0] == ns
        and np.allclose(r_north.weights, 1.0)
    ):
        ctrl[:, -1, :] = np.asarray(r_north.control_points, dtype=np.float64)
    if (
        r_west is not None
        and r_west.control_points.shape[0] == nt
        and np.allclose(r_west.weights, 1.0)
    ):
        ctrl[0, :, :] = np.asarray(r_west.control_points, dtype=np.float64)
    if (
        r_east is not None
        and r_east.control_points.shape[0] == nt
        and np.allclose(r_east.weights, 1.0)
    ):
        ctrl[-1, :, :] = np.asarray(r_east.control_points, dtype=np.float64)

    fitted = BSplineSurfacePatch(
        ctrl, np.ones((ns, nt), dtype=np.float64), s_knots, t_knots, s_deg, t_deg
    )
    jac_lb = _certify_bspline_jacobian_lower_bound(fitted)
    if policy.require_regularity_proof and jac_lb <= 0.0:
        return None

    # Establish ONE global orientation sign between fitted normal and outward source normal!
    _, _, _, n_src_mid = _surface_point_and_normal(source_patch, phi(0.5, 0.5))
    _, _, _, n_fit_mid = _surface_point_and_normal(
        fitted, np.asarray((0.5, 0.5), dtype=np.float64)
    )
    dot_mid = float(np.dot(n_fit_mid, float(source_orient) * n_src_mid))
    if not math.isfinite(dot_mid) or abs(dot_mid) <= 1.0e-12:
        return None
    expected_sign = 1.0 if dot_mid > 0.0 else -1.0

    def phi_with_deriv(s: float, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cs, dcs = _eval_pcurve_chain_with_deriv(south, s)
        cn, dcn = _eval_pcurve_chain_with_deriv(north, s)
        cw, dcw = _eval_pcurve_chain_with_deriv(west, t)
        ce, dce = _eval_pcurve_chain_with_deriv(east, t)
        uv = (
            (1.0 - t) * cs
            + t * cn
            + (1.0 - s) * cw
            + s * ce
            - (1.0 - s) * (1.0 - t) * p00
            - s * (1.0 - t) * p10
            - (1.0 - s) * t * p01
            - s * t * p11
        )
        phis = (
            (1.0 - t) * dcs
            + t * dcn
            + (ce - cw)
            - (1.0 - t) * (p10 - p00)
            - t * (p11 - p01)
        )
        phit = (
            (1.0 - s) * dcw
            + s * dce
            + (cn - cs)
            - (1.0 - s) * (p01 - p00)
            - s * (p11 - p10)
        )
        return uv, phis, phit

    south_cubic = _precompute_pcurve_chain_cubic_spans(south)
    north_cubic = _precompute_pcurve_chain_cubic_spans(north)
    west_cubic = _precompute_pcurve_chain_cubic_spans(west)
    east_cubic = _precompute_pcurve_chain_cubic_spans(east)
    all_sides_cubic = (
        south_cubic is not None
        and north_cubic is not None
        and west_cubic is not None
        and east_cubic is not None
    )

    def phi_cubic_net(
        sa: float, sb: float, ta: float, tb: float
    ) -> tuple[np.ndarray, np.ndarray] | None:
        if (
            all_sides_cubic
            and south_cubic is not None
            and north_cubic is not None
            and west_cubic is not None
            and east_cubic is not None
            and sb - sa > 1.0e-14
            and tb - ta > 1.0e-14
        ):
            cs_c = _clip_cubic_chain_span(south_cubic, sa, sb)
            cn_c = _clip_cubic_chain_span(north_cubic, sa, sb)
            cw_c = _clip_cubic_chain_span(west_cubic, ta, tb)
            ce_c = _clip_cubic_chain_span(east_cubic, ta, tb)
            if (
                cs_c is not None
                and cn_c is not None
                and cw_c is not None
                and ce_c is not None
            ):
                cs_lo, cs_hi = cs_c  # (4, 2)
                cn_lo, cn_hi = cn_c  # (4, 2)
                cw_lo, cw_hi = cw_c  # (4, 2)
                ce_lo, ce_hi = ce_c  # (4, 2)
                s_nodes = np.asarray(
                    (sa, (2.0 * sa + sb) / 3.0, (sa + 2.0 * sb) / 3.0, sb),
                    dtype=np.float64,
                )
                t_nodes = np.asarray(
                    (ta, (2.0 * ta + tb) / 3.0, (ta + 2.0 * tb) / 3.0, tb),
                    dtype=np.float64,
                )
                s_lo = np.nextafter(s_nodes, -np.inf)[:, None, None]
                s_hi = np.nextafter(s_nodes, np.inf)[:, None, None]
                s_lo[0, 0, 0], s_hi[0, 0, 0] = sa, sa
                s_lo[3, 0, 0], s_hi[3, 0, 0] = sb, sb
                oms_lo = np.nextafter(1.0 - s_hi, -np.inf)
                oms_hi = np.nextafter(1.0 - s_lo, np.inf)
                if sa == 0.0:
                    oms_lo[0, 0, 0], oms_hi[0, 0, 0] = 1.0, 1.0
                if sb == 1.0:
                    oms_lo[3, 0, 0], oms_hi[3, 0, 0] = 0.0, 0.0

                t_lo = np.nextafter(t_nodes, -np.inf)[None, :, None]
                t_hi = np.nextafter(t_nodes, np.inf)[None, :, None]
                t_lo[0, 0, 0], t_hi[0, 0, 0] = ta, ta
                t_lo[0, 3, 0], t_hi[0, 3, 0] = tb, tb
                omt_lo = np.nextafter(1.0 - t_hi, -np.inf)
                omt_hi = np.nextafter(1.0 - t_lo, np.inf)
                if ta == 0.0:
                    omt_lo[0, 0, 0], omt_hi[0, 0, 0] = 1.0, 1.0
                if tb == 1.0:
                    omt_lo[0, 3, 0], omt_hi[0, 3, 0] = 0.0, 0.0

                # Exact factored (4, 4, 2) Coons 2D Bernstein control net (bit-exact on boundaries!)
                sn1_lo, sn1_hi = _iv_mul(
                    omt_lo, omt_hi, cs_lo[:, None, :], cs_hi[:, None, :]
                )
                sn2_lo, sn2_hi = _iv_mul(t_lo, t_hi, cn_lo[:, None, :], cn_hi[:, None, :])
                lw1_lo, lw1_hi = _iv_mul(omt_lo[0], omt_hi[0], p00[None, :], p00[None, :])
                lw2_lo, lw2_hi = _iv_mul(t_lo[0], t_hi[0], p01[None, :], p01[None, :])
                lw_lo, lw_hi = _iv_sum(
                    np.stack((lw1_lo, lw2_lo), axis=0),
                    np.stack((lw1_hi, lw2_hi), axis=0),
                    0,
                )
                rw_lo, rw_hi = _iv_sub(cw_lo, cw_hi, lw_lo, lw_hi)
                le1_lo, le1_hi = _iv_mul(omt_lo[0], omt_hi[0], p10[None, :], p10[None, :])
                le2_lo, le2_hi = _iv_mul(t_lo[0], t_hi[0], p11[None, :], p11[None, :])
                le_lo, le_hi = _iv_sum(
                    np.stack((le1_lo, le2_lo), axis=0),
                    np.stack((le1_hi, le2_hi), axis=0),
                    0,
                )
                re_lo, re_hi = _iv_sub(ce_lo, ce_hi, le_lo, le_hi)
                w_term_lo, w_term_hi = _iv_mul(
                    oms_lo, oms_hi, rw_lo[None, :, :], rw_hi[None, :, :]
                )
                e_term_lo, e_term_hi = _iv_mul(
                    s_lo, s_hi, re_lo[None, :, :], re_hi[None, :, :]
                )
                return _iv_sum(
                    np.stack((sn1_lo, sn2_lo, w_term_lo, e_term_lo), axis=0),
                    np.stack((sn1_hi, sn2_hi, w_term_hi, e_term_hi), axis=0),
                    0,
                )
        return None

    def phi_jet2_box(
        sa: float,
        sb: float,
        ta: float,
        tb: float,
        precomputed_net: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> (
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ]
        | None
    ):
        net = (
            precomputed_net
            if precomputed_net is not None
            else phi_cubic_net(sa, sb, ta, tb)
        )
        if net is not None:
            phi_lo, phi_hi = net
            uv_lo = np.min(phi_lo, axis=(0, 1))
            uv_hi = np.max(phi_hi, axis=(0, 1))
            inv_s_lo = math.nextafter(1.0 / (sb - sa), -math.inf)
            inv_s_hi = math.nextafter(1.0 / (sb - sa), math.inf)
            inv_t_lo = math.nextafter(1.0 / (tb - ta), -math.inf)
            inv_t_hi = math.nextafter(1.0 / (tb - ta), math.inf)
            ds_c_lo, ds_c_hi = _iv_sub(phi_lo[1:], phi_hi[1:], phi_lo[:-1], phi_hi[:-1])
            dt_c_lo, dt_c_hi = _iv_sub(
                phi_lo[:, 1:], phi_hi[:, 1:], phi_lo[:, :-1], phi_hi[:, :-1]
            )
            ps_lo, ps_hi = _iv_mul(
                *_iv_mul(3.0, 3.0, inv_s_lo, inv_s_hi), ds_c_lo, ds_c_hi
            )
            pt_lo, pt_hi = _iv_mul(
                *_iv_mul(3.0, 3.0, inv_t_lo, inv_t_hi), dt_c_lo, dt_c_hi
            )
            dss_c_lo, dss_c_hi = _iv_sub(
                ds_c_lo[1:], ds_c_hi[1:], ds_c_lo[:-1], ds_c_hi[:-1]
            )
            dst_c_lo, dst_c_hi = _iv_sub(
                ds_c_lo[:, 1:], ds_c_hi[:, 1:], ds_c_lo[:, :-1], ds_c_hi[:, :-1]
            )
            dtt_c_lo, dtt_c_hi = _iv_sub(
                dt_c_lo[:, 1:], dt_c_hi[:, 1:], dt_c_lo[:, :-1], dt_c_hi[:, :-1]
            )
            pss_lo, pss_hi = _iv_mul(
                *_iv_mul(6.0, 6.0, *_iv_mul(inv_s_lo, inv_s_hi, inv_s_lo, inv_s_hi)),
                dss_c_lo,
                dss_c_hi,
            )
            pst_lo, pst_hi = _iv_mul(
                *_iv_mul(9.0, 9.0, *_iv_mul(inv_s_lo, inv_s_hi, inv_t_lo, inv_t_hi)),
                dst_c_lo,
                dst_c_hi,
            )
            ptt_lo, ptt_hi = _iv_mul(
                *_iv_mul(6.0, 6.0, *_iv_mul(inv_t_lo, inv_t_hi, inv_t_lo, inv_t_hi)),
                dtt_c_lo,
                dtt_c_hi,
            )
            return (
                uv_lo,
                uv_hi,
                np.min(ps_lo, axis=(0, 1)),
                np.max(ps_hi, axis=(0, 1)),
                np.min(pt_lo, axis=(0, 1)),
                np.max(pt_hi, axis=(0, 1)),
                np.min(pss_lo, axis=(0, 1)),
                np.max(pss_hi, axis=(0, 1)),
                np.min(pst_lo, axis=(0, 1)),
                np.max(pst_hi, axis=(0, 1)),
                np.min(ptt_lo, axis=(0, 1)),
                np.max(ptt_hi, axis=(0, 1)),
            )

        s_b = _pcurve_chain_jet2_box_2d(south, sa, sb)
        n_b = _pcurve_chain_jet2_box_2d(north, sa, sb)
        w_b = _pcurve_chain_jet2_box_2d(west, ta, tb)
        e_b = _pcurve_chain_jet2_box_2d(east, ta, tb)
        if s_b is None or n_b is None or w_b is None or e_b is None:
            return None
        cs_lo, cs_hi, dcs_lo, dcs_hi, d2cs_lo, d2cs_hi = s_b
        cn_lo, cn_hi, dcn_lo, dcn_hi, d2cn_lo, d2cn_hi = n_b
        cw_lo, cw_hi, dcw_lo, dcw_hi, d2cw_lo, d2cw_hi = w_b
        ce_lo, ce_hi, dce_lo, dce_hi, d2ce_lo, d2ce_hi = e_b
        oms_lo, oms_hi = (
            math.nextafter(1.0 - sb, -math.inf),
            math.nextafter(1.0 - sa, math.inf),
        )
        omt_lo, omt_hi = (
            math.nextafter(1.0 - tb, -math.inf),
            math.nextafter(1.0 - ta, math.inf),
        )
        # Phi_s and Phi_t
        t1_lo, t1_hi = _iv_mul(omt_lo, omt_hi, dcs_lo, dcs_hi)
        t2_lo, t2_hi = _iv_mul(ta, tb, dcn_lo, dcn_hi)
        t3_lo, t3_hi = _iv_sub(ce_lo, ce_hi, cw_lo, cw_hi)
        t4_lo, t4_hi = _iv_mul(-omt_hi, -omt_lo, p10 - p00, p10 - p00)
        t5_lo, t5_hi = _iv_mul(-tb, -ta, p11 - p01, p11 - p01)
        phis_lo, phis_hi = _iv_sum(
            np.stack((t1_lo, t2_lo, t3_lo, t4_lo, t5_lo), axis=0),
            np.stack((t1_hi, t2_hi, t3_hi, t4_hi, t5_hi), axis=0),
            0,
        )
        u1_lo, u1_hi = _iv_mul(oms_lo, oms_hi, dcw_lo, dcw_hi)
        u2_lo, u2_hi = _iv_mul(sa, sb, dce_lo, dce_hi)
        u3_lo, u3_hi = _iv_sub(cn_lo, cn_hi, cs_lo, cs_hi)
        u4_lo, u4_hi = _iv_mul(-oms_hi, -oms_lo, p01 - p00, p01 - p00)
        u5_lo, u5_hi = _iv_mul(-sb, -sa, p11 - p10, p11 - p10)
        phit_lo, phit_hi = _iv_sum(
            np.stack((u1_lo, u2_lo, u3_lo, u4_lo, u5_lo), axis=0),
            np.stack((u1_hi, u2_hi, u3_hi, u4_hi, u5_hi), axis=0),
            0,
        )
        # Phi_ss = (1-t)*cs'' + t*cn'', Phi_tt = (1-s)*cw'' + s*ce''
        ss1_lo, ss1_hi = _iv_mul(omt_lo, omt_hi, d2cs_lo, d2cs_hi)
        ss2_lo, ss2_hi = _iv_mul(ta, tb, d2cn_lo, d2cn_hi)
        phiss_lo, phiss_hi = _iv_sum(
            np.stack((ss1_lo, ss2_lo), axis=0), np.stack((ss1_hi, ss2_hi), axis=0), 0
        )
        tt1_lo, tt1_hi = _iv_mul(oms_lo, oms_hi, d2cw_lo, d2cw_hi)
        tt2_lo, tt2_hi = _iv_mul(sa, sb, d2ce_lo, d2ce_hi)
        phitt_lo, phitt_hi = _iv_sum(
            np.stack((tt1_lo, tt2_lo), axis=0), np.stack((tt1_hi, tt2_hi), axis=0), 0
        )
        # Phi_st = (cn' - cs') + (ce' - cw') - (p11 - p10 - p01 + p00)
        st1_lo, st1_hi = _iv_sub(dcn_lo, dcn_hi, dcs_lo, dcs_hi)
        st2_lo, st2_hi = _iv_sub(dce_lo, dce_hi, dcw_lo, dcw_hi)
        twist_c = p11 - p10 - p01 + p00
        phist_lo, phist_hi = _iv_sum(
            np.stack((st1_lo, st2_lo, -twist_c), axis=0),
            np.stack((st1_hi, st2_hi, -twist_c), axis=0),
            0,
        )
        sm, tm = 0.5 * (sa + sb), 0.5 * (ta + tb)
        hs, ht = 0.5 * (sb - sa), 0.5 * (tb - ta)
        pm = phi(sm, tm)
        rs_lo, rs_hi = _iv_mul(-hs, hs, phis_lo, phis_hi)
        rt_lo, rt_hi = _iv_mul(-ht, ht, phit_lo, phit_hi)
        uv_lo, uv_hi = _iv_sum(
            np.stack((pm, rs_lo, rt_lo), axis=0),
            np.stack((pm, rs_hi, rt_hi), axis=0),
            0,
        )
        return (
            uv_lo,
            uv_hi,
            phis_lo,
            phis_hi,
            phit_lo,
            phit_hi,
            phiss_lo,
            phiss_hi,
            phist_lo,
            phist_hi,
            phitt_lo,
            phitt_hi,
        )

    # Pre-extract non-rational Bezier spans ONCE for fast de Casteljau box certification!
    fitted_spans = _bspline_bezier_spans_2d(fitted)
    src_spans: list[tuple[float, float, float, float, np.ndarray, np.ndarray]] | None = (
        None
    )
    src_u_dom: tuple[float, float] = (0.0, 0.0)
    src_v_dom: tuple[float, float] = (0.0, 0.0)
    if isinstance(source_patch, BSplineSurfacePatch) and np.allclose(
        np.asarray(source_patch.weights, dtype=np.float64), 1.0, rtol=0.0, atol=1.0e-14
    ):
        src_spans = _bspline_bezier_spans_2d(source_patch)
        (su_a, sv_a), (su_b, sv_b) = source_patch.parameter_domain
        src_u_dom = (su_a, su_b)
        src_v_dom = (sv_a, sv_b)

    # Continuous whole-domain oriented 2D Mean Value Form certification over [0, 1]^2!
    def coons_box_bounds(
        sa: float, sb: float, ta: float, tb: float
    ) -> tuple[float, float, float, float, bool]:
        sm, tm = 0.5 * (sa + sb), 0.5 * (ta + tb)
        hs, ht = 0.5 * (sb - sa), 0.5 * (tb - ta)
        uv_m, phis_m, phit_m = phi_with_deriv(sm, tm)
        p_src, su_m, sv_m, n_src_r = _surface_point_and_normal(source_patch, uv_m)
        p_fit, fs_m, ft_m, n_fit_r = _surface_point_and_normal(
            fitted, np.asarray((sm, tm), dtype=np.float64)
        )
        pos_lb = float(np.linalg.norm(p_fit - p_src))
        n_f = expected_sign * n_fit_r
        n_s = float(source_orient) * n_src_r
        ang_lb = math.atan2(
            float(np.linalg.norm(np.cross(n_f, n_s))), float(np.dot(n_f, n_s))
        )

        # Exact 2D Bernstein composition S(Phi) when cubic Coons net lies in one source Bezier span!
        p_net = phi_cubic_net(sa, sb, ta, tb) if src_spans is not None else None
        if p_net is not None and src_spans is not None:
            exact_b = _coons_exact_bernstein_box_2d(
                p_net[0],
                p_net[1],
                sa,
                sb,
                ta,
                tb,
                fitted_spans,
                s_deg,
                t_deg,
                src_spans,
                src_u_dom,
                src_v_dom,
                source_orient,
                expected_sign,
            )
            if exact_b is not None:
                return exact_b[0], exact_b[1], pos_lb, ang_lb, exact_b[2]

        # Fast & tight 2nd-order MVT + Law-of-Sines oriented normal bound when 2nd jets exist!
        pb2 = phi_jet2_box(sa, sb, ta, tb, p_net) if src_spans is not None else None
        if (
            pb2 is not None
            and src_spans is not None
            and isinstance(source_patch, BSplineSurfacePatch)
        ):
            (
                uv_lo,
                uv_hi,
                phis_lo,
                phis_hi,
                phit_lo,
                phit_hi,
                phiss_lo,
                phiss_hi,
                phist_lo,
                phist_hi,
                phitt_lo,
                phitt_hi,
            ) = pb2
            in_dom = (
                float(uv_lo[0]) >= src_u_dom[0] - 1.0e-12
                and float(uv_hi[0]) <= src_u_dom[1] + 1.0e-12
                and float(uv_lo[1]) >= src_v_dom[0] - 1.0e-12
                and float(uv_hi[1]) <= src_v_dom[1] + 1.0e-12
            )
            fit_j2 = (
                _bezier_spans_jet2_box_2d(fitted_spans, s_deg, t_deg, sa, sb, ta, tb)
                if in_dom
                else None
            )
            src_j2 = (
                _bezier_spans_jet2_box_2d(
                    src_spans,
                    source_patch.u_degree,
                    source_patch.v_degree,
                    max(src_u_dom[0], float(uv_lo[0])),
                    min(src_u_dom[1], float(uv_hi[0])),
                    max(src_v_dom[0], float(uv_lo[1])),
                    min(src_v_dom[1], float(uv_hi[1])),
                )
                if fit_j2 is not None
                else None
            )
            if fit_j2 is not None and src_j2 is not None:
                (
                    _,
                    _,
                    fsu_lo,
                    fsu_hi,
                    fsv_lo,
                    fsv_hi,
                    fss_lo,
                    fss_hi,
                    fst_lo,
                    fst_hi,
                    ftt_lo,
                    ftt_hi,
                ) = fit_j2
                (
                    _,
                    _,
                    ssu_lo,
                    ssu_hi,
                    ssv_lo,
                    ssv_hi,
                    suu_lo,
                    suu_hi,
                    suv_lo,
                    suv_hi,
                    svv_lo,
                    svv_hi,
                ) = src_j2

                # Chain rule for 1st & 2nd derivatives of S(Phi(s, t))
                def _chain1(
                    a_lo: float, a_hi: float, b_lo: float, b_hi: float
                ) -> tuple[np.ndarray, np.ndarray]:
                    c1_lo, c1_hi = _iv_mul(a_lo, a_hi, ssu_lo, ssu_hi)
                    c2_lo, c2_hi = _iv_mul(b_lo, b_hi, ssv_lo, ssv_hi)
                    return _iv_sum(
                        np.stack((c1_lo, c2_lo), axis=0),
                        np.stack((c1_hi, c2_hi), axis=0),
                        0,
                    )

                def _chain2(
                    a1_lo: float,
                    a1_hi: float,
                    b1_lo: float,
                    b1_hi: float,
                    a2_lo: float,
                    a2_hi: float,
                    b2_lo: float,
                    b2_hi: float,
                    aa_lo: float,
                    aa_hi: float,
                    bb_lo: float,
                    bb_hi: float,
                ) -> tuple[np.ndarray, np.ndarray]:
                    p1_lo, p1_hi = _iv_mul(a1_lo, a1_hi, a2_lo, a2_hi)
                    p2_lo, p2_hi = _iv_mul(a1_lo, a1_hi, b2_lo, b2_hi)
                    p3_lo, p3_hi = _iv_mul(b1_lo, b1_hi, a2_lo, a2_hi)
                    p4_lo, p4_hi = _iv_mul(b1_lo, b1_hi, b2_lo, b2_hi)
                    pm_lo = math.nextafter(p2_lo + p3_lo, -math.inf)
                    pm_hi = math.nextafter(p2_hi + p3_hi, math.inf)
                    q1_lo, q1_hi = _iv_mul(p1_lo, p1_hi, suu_lo, suu_hi)
                    q2_lo, q2_hi = _iv_mul(pm_lo, pm_hi, suv_lo, suv_hi)
                    q3_lo, q3_hi = _iv_mul(p4_lo, p4_hi, svv_lo, svv_hi)
                    q4_lo, q4_hi = _iv_mul(aa_lo, aa_hi, ssu_lo, ssu_hi)
                    q5_lo, q5_hi = _iv_mul(bb_lo, bb_hi, ssv_lo, ssv_hi)
                    return _iv_sum(
                        np.stack((q1_lo, q2_lo, q3_lo, q4_lo, q5_lo), axis=0),
                        np.stack((q1_hi, q2_hi, q3_hi, q4_hi, q5_hi), axis=0),
                        0,
                    )

                s_ds_lo, s_ds_hi = _chain1(
                    float(phis_lo[0]),
                    float(phis_hi[0]),
                    float(phis_lo[1]),
                    float(phis_hi[1]),
                )
                s_ss_lo, s_ss_hi = _chain2(
                    float(phis_lo[0]),
                    float(phis_hi[0]),
                    float(phis_lo[1]),
                    float(phis_hi[1]),
                    float(phis_lo[0]),
                    float(phis_hi[0]),
                    float(phis_lo[1]),
                    float(phis_hi[1]),
                    float(phiss_lo[0]),
                    float(phiss_hi[0]),
                    float(phiss_lo[1]),
                    float(phiss_hi[1]),
                )
                s_st_lo, s_st_hi = _chain2(
                    float(phis_lo[0]),
                    float(phis_hi[0]),
                    float(phis_lo[1]),
                    float(phis_hi[1]),
                    float(phit_lo[0]),
                    float(phit_hi[0]),
                    float(phit_lo[1]),
                    float(phit_hi[1]),
                    float(phist_lo[0]),
                    float(phist_hi[0]),
                    float(phist_lo[1]),
                    float(phist_hi[1]),
                )
                s_tt_lo, s_tt_hi = _chain2(
                    float(phit_lo[0]),
                    float(phit_hi[0]),
                    float(phit_lo[1]),
                    float(phit_hi[1]),
                    float(phit_lo[0]),
                    float(phit_hi[0]),
                    float(phit_lo[1]),
                    float(phit_hi[1]),
                    float(phitt_lo[0]),
                    float(phitt_hi[0]),
                    float(phitt_lo[1]),
                    float(phitt_hi[1]),
                )

                dss_lo, dss_hi = _iv_sub(fss_lo, fss_hi, s_ss_lo, s_ss_hi)
                dst_lo, dst_hi = _iv_sub(fst_lo, fst_hi, s_st_lo, s_st_hi)
                dtt_lo, dtt_hi = _iv_sub(ftt_lo, ftt_hi, s_tt_lo, s_tt_hi)

                ss_m = su_m * float(phis_m[0]) + sv_m * float(phis_m[1])
                st_m = su_m * float(phit_m[0]) + sv_m * float(phit_m[1])
                d0_m = p_fit - p_src
                ds_m = fs_m - ss_m
                dt_m = ft_m - st_m
                d0_lo, d0_hi = np.nextafter(d0_m, -np.inf), np.nextafter(d0_m, np.inf)
                dsm_lo, dsm_hi = np.nextafter(ds_m, -np.inf), np.nextafter(ds_m, np.inf)
                dtm_lo, dtm_hi = np.nextafter(dt_m, -np.inf), np.nextafter(dt_m, np.inf)

                # 2nd-order Lagrange Taylor enclosure for D(s, t)
                hss_hi = math.nextafter(0.5 * hs * hs, math.inf)
                htt_hi = math.nextafter(0.5 * ht * ht, math.inf)
                hst_hi = math.nextafter(hs * ht, math.inf)
                l1_lo, l1_hi = _iv_mul(-hs, hs, dsm_lo, dsm_hi)
                l2_lo, l2_hi = _iv_mul(-ht, ht, dtm_lo, dtm_hi)
                r1_lo, r1_hi = _iv_mul(0.0, hss_hi, dss_lo, dss_hi)
                r2_lo, r2_hi = _iv_mul(-hst_hi, hst_hi, dst_lo, dst_hi)
                r3_lo, r3_hi = _iv_mul(0.0, htt_hi, dtt_lo, dtt_hi)
                tot_lo, tot_hi = _iv_sum(
                    np.stack((d0_lo, l1_lo, l2_lo, r1_lo, r2_lo, r3_lo), axis=0),
                    np.stack((d0_hi, l1_hi, l2_hi, r1_hi, r2_hi, r3_hi), axis=0),
                    0,
                )
                pos_ub = float(_iv_vector_norm_upper(tot_lo, tot_hi))

                # 1st-order MVT for D_s and D_t -> exact Law-of-Sines oriented normal bound!
                eds1_lo, eds1_hi = _iv_mul(-hs, hs, dss_lo, dss_hi)
                eds2_lo, eds2_hi = _iv_mul(-ht, ht, dst_lo, dst_hi)
                ds_lo, ds_hi = _iv_sum(
                    np.stack((dsm_lo, eds1_lo, eds2_lo), axis=0),
                    np.stack((dsm_hi, eds1_hi, eds2_hi), axis=0),
                    0,
                )
                edt1_lo, edt1_hi = _iv_mul(-hs, hs, dst_lo, dst_hi)
                edt2_lo, edt2_hi = _iv_mul(-ht, ht, dtt_lo, dtt_hi)
                dt_lo, dt_hi = _iv_sum(
                    np.stack((dtm_lo, edt1_lo, edt2_lo), axis=0),
                    np.stack((dtm_hi, edt1_hi, edt2_hi), axis=0),
                    0,
                )
                det1_lo, det1_hi = _iv_mul(
                    float(phis_lo[0]),
                    float(phis_hi[0]),
                    float(phit_lo[1]),
                    float(phit_hi[1]),
                )
                det2_lo, det2_hi = _iv_mul(
                    float(phis_lo[1]),
                    float(phis_hi[1]),
                    float(phit_lo[0]),
                    float(phit_hi[0]),
                )
                det_lo = math.nextafter(det1_lo - det2_hi, -math.inf)
                det_hi = math.nextafter(det1_hi - det2_lo, math.inf)
                det_sign = 1.0 if det_lo > 0.0 else (-1.0 if det_hi < 0.0 else 0.0)

                nf_raw_lo, nf_raw_hi = _iv_cross_vec3(fsu_lo, fsu_hi, fsv_lo, fsv_hi)
                ang_ub = math.pi
                if det_sign != 0.0 and expected_sign == float(source_orient) * det_sign:
                    dn1_lo, dn1_hi = _iv_cross_vec3(ds_lo, ds_hi, fsv_lo, fsv_hi)
                    dn2_lo, dn2_hi = _iv_cross_vec3(s_ds_lo, s_ds_hi, dt_lo, dt_hi)
                    dn_lo, dn_hi = _iv_sum(
                        np.stack((dn1_lo, dn2_lo), axis=0),
                        np.stack((dn1_hi, dn2_hi), axis=0),
                        0,
                    )
                    u_dn = float(_iv_vector_norm_upper(dn_lo, dn_hi))
                    l_nf_sq = 0.0
                    for axis_c in range(3):
                        lo_c, hi_c = float(nf_raw_lo[axis_c]), float(nf_raw_hi[axis_c])
                        if lo_c > 0.0:
                            l_nf_sq += math.nextafter(lo_c * lo_c, -math.inf)
                        elif hi_c < 0.0:
                            l_nf_sq += math.nextafter(hi_c * hi_c, -math.inf)
                    l_nf = math.nextafter(math.sqrt(max(0.0, l_nf_sq)), -math.inf)
                    if l_nf > 0.0 and u_dn < l_nf:
                        ang_ub = math.nextafter(
                            math.asin(min(1.0, math.nextafter(u_dn / l_nf, math.inf))),
                            math.inf,
                        )
                if ang_ub >= math.pi:
                    ns_raw_lo, ns_raw_hi = _iv_cross_vec3(ssu_lo, ssu_hi, ssv_lo, ssv_hi)
                    nf_lo, nf_hi = _iv_mul(
                        expected_sign, expected_sign, nf_raw_lo, nf_raw_hi
                    )
                    ns_lo, ns_hi = _iv_mul(
                        float(source_orient), float(source_orient), ns_raw_lo, ns_raw_hi
                    )
                    ang_ub = _iv_oriented_angle_upper_vec3(nf_lo, nf_hi, ns_lo, ns_hi)
                # Directional remainder indicator: bisect whichever axis drives the interval width!
                s_contrib = float(_iv_vector_norm_upper(eds1_lo, eds1_hi)) + float(
                    _iv_vector_norm_upper(edt1_lo, edt1_hi)
                )
                t_contrib = float(_iv_vector_norm_upper(eds2_lo, eds2_hi)) + float(
                    _iv_vector_norm_upper(edt2_lo, edt2_hi)
                )
                split_s = s_contrib > t_contrib or (
                    s_contrib == t_contrib and (sb - sa) >= (tb - ta)
                )
                return pos_ub, ang_ub, pos_lb, ang_lb, split_s

        pb = phi_box(sa, sb, ta, tb)
        if pb is None:
            return float("inf"), math.pi, pos_lb, ang_lb, (sb - sa) >= (tb - ta)
        uv_lo, uv_hi, phis_lo, phis_hi, phit_lo, phit_hi = pb
        fit_jb = _bspline_subpatch_box_2d(fitted, sa, sb, ta, tb)
        src_jb = _analytic_patch_jet_box_2d(
            source_patch,
            float(uv_lo[0]),
            float(uv_hi[0]),
            float(uv_lo[1]),
            float(uv_hi[1]),
        )
        if fit_jb is None or src_jb is None:
            return float("inf"), math.pi, pos_lb, ang_lb, (sb - sa) >= (tb - ta)
        _, _, fsu_lo, fsu_hi, fsv_lo, fsv_hi = fit_jb
        _, _, ssu_lo, ssu_hi, ssv_lo, ssv_hi = src_jb

        # Chain rule: d/ds(src(Phi)) = ssu * phis[0] + ssv * phis[1]
        ds1_lo, ds1_hi = _iv_mul(float(phis_lo[0]), float(phis_hi[0]), ssu_lo, ssu_hi)
        ds2_lo, ds2_hi = _iv_mul(float(phis_lo[1]), float(phis_hi[1]), ssv_lo, ssv_hi)
        s_ds_lo, s_ds_hi = _iv_sum(
            np.stack((ds1_lo, ds2_lo), axis=0), np.stack((ds1_hi, ds2_hi), axis=0), 0
        )
        dt1_lo, dt1_hi = _iv_mul(float(phit_lo[0]), float(phit_hi[0]), ssu_lo, ssu_hi)
        dt2_lo, dt2_hi = _iv_mul(float(phit_lo[1]), float(phit_hi[1]), ssv_lo, ssv_hi)
        s_dt_lo, s_dt_hi = _iv_sum(
            np.stack((dt1_lo, dt2_lo), axis=0), np.stack((dt1_hi, dt2_hi), axis=0), 0
        )

        d0_lo, d0_hi = _iv_sub(p_fit, p_fit, p_src, p_src)
        ds_diff_lo, ds_diff_hi = _iv_sub(fsu_lo, fsu_hi, s_ds_lo, s_ds_hi)
        dt_diff_lo, dt_diff_hi = _iv_sub(fsv_lo, fsv_hi, s_dt_lo, s_dt_hi)
        rs_lo, rs_hi = _iv_mul(-hs, hs, ds_diff_lo, ds_diff_hi)
        rt_lo, rt_hi = _iv_mul(-ht, ht, dt_diff_lo, dt_diff_hi)
        tot_lo, tot_hi = _iv_sum(
            np.stack((d0_lo, rs_lo, rt_lo), axis=0),
            np.stack((d0_hi, rs_hi, rt_hi), axis=0),
            0,
        )
        pos_ub = float(_iv_vector_norm_upper(tot_lo, tot_hi))

        # ORIENTED normal angle bound (NO abs(dot)! Normal inversion yields angle ~ pi!)
        nf_raw_lo, nf_raw_hi = _iv_cross_vec3(fsu_lo, fsu_hi, fsv_lo, fsv_hi)
        ns_raw_lo, ns_raw_hi = _iv_cross_vec3(ssu_lo, ssu_hi, ssv_lo, ssv_hi)
        nf_lo, nf_hi = _iv_mul(expected_sign, expected_sign, nf_raw_lo, nf_raw_hi)
        ns_lo, ns_hi = _iv_mul(
            float(source_orient), float(source_orient), ns_raw_lo, ns_raw_hi
        )
        ang_ub = _iv_oriented_angle_upper_vec3(nf_lo, nf_hi, ns_lo, ns_hi)
        split_s_fb = float(_iv_vector_norm_upper(rs_lo, rs_hi)) >= float(
            _iv_vector_norm_upper(rt_lo, rt_hi)
        )
        return pos_ub, ang_ub, pos_lb, ang_lb, split_s_fb

    s_break_set = {float(k) for k in s_knots[s_deg : ns + 1]}
    t_break_set = {float(k) for k in t_knots[t_deg : nt + 1]}
    if all_sides_cubic:
        for sp_list, target_set in (
            (south_cubic, s_break_set),
            (north_cubic, s_break_set),
            (west_cubic, t_break_set),
            (east_cubic, t_break_set),
        ):
            if sp_list is not None:
                for tau0, tau1, _ in sp_list:
                    target_set.add(float(tau0))
                    target_set.add(float(tau1))
    s_breaks: list[float] = []
    for sb_k in sorted(s_break_set):
        if not s_breaks or sb_k > s_breaks[-1] + 1.0e-11:
            s_breaks.append(sb_k)
    t_breaks: list[float] = []
    for tb_k in sorted(t_break_set):
        if not t_breaks or tb_k > t_breaks[-1] + 1.0e-11:
            t_breaks.append(tb_k)
    heap: list[tuple[float, int, float, float, float, float, float, float, bool]] = []
    cnt = 0
    best_pos_lb = 0.0
    best_ang_lb = 0.0
    for si in range(len(s_breaks) - 1):
        for ti in range(len(t_breaks) - 1):
            sa, sb = s_breaks[si], s_breaks[si + 1]
            ta, tb = t_breaks[ti], t_breaks[ti + 1]
            if sb - sa <= 1.0e-14 or tb - ta <= 1.0e-14:
                continue
            pub, aub, plb, alb, spl_s = coons_box_bounds(sa, sb, ta, tb)
            best_pos_lb = max(best_pos_lb, plb)
            best_ang_lb = max(best_ang_lb, alb)
            if plb > policy.position_tolerance or alb > policy.angular_tolerance:
                return None
            prio = max(
                pub / policy.position_tolerance,
                aub / policy.angular_tolerance,
            )
            heapq.heappush(heap, (-prio, cnt, sa, sb, ta, tb, pub, aub, spl_s))
            cnt += 1

    for _ in range(4096):
        if not heap:
            break
        neg_prio, _, sa, sb, ta, tb, pub, aub, spl_s = heap[0]
        if -neg_prio <= 1.0:
            break
        if (
            best_pos_lb > policy.position_tolerance
            or best_ang_lb > policy.angular_tolerance
        ):
            return None
        heapq.heappop(heap)
        if spl_s:
            sm = 0.5 * (sa + sb)
            children = ((sa, sm, ta, tb), (sm, sb, ta, tb))
        else:
            tm = 0.5 * (ta + tb)
            children = ((sa, sb, ta, tm), (sa, sb, tm, tb))
        for csa, csb, cta, ctb in children:
            cpub, caub, cplb, calb, cspl = coons_box_bounds(csa, csb, cta, ctb)
            best_pos_lb = max(best_pos_lb, cplb)
            best_ang_lb = max(best_ang_lb, calb)
            if cplb > policy.position_tolerance or calb > policy.angular_tolerance:
                return None
            cprio = max(
                cpub / policy.position_tolerance,
                caub / policy.angular_tolerance,
            )
            heapq.heappush(heap, (-cprio, cnt, csa, csb, cta, ctb, cpub, caub, cspl))
            cnt += 1

    max_pos = max((item[6] for item in heap), default=float("inf"))
    max_ang = max((item[7] for item in heap), default=math.pi)
    if (
        not (math.isfinite(max_pos) and math.isfinite(max_ang))
        or max_pos > policy.position_tolerance
        or max_ang > policy.angular_tolerance
    ):
        return None
    return fitted, max_pos, max_ang, jac_lb


# ---------------------------------------------------------------------------
# Watertight B-Rep solid assembly
# ---------------------------------------------------------------------------


def _trim_unblended_curve(
    curve: AbstractCurve,
    t0: float,
    t1: float,
    p_start: np.ndarray,
    p_end: np.ndarray,
    /,
    *,
    exact_start: tuple[Fraction, ...] | None = None,
    exact_end: tuple[Fraction, ...] | None = None,
) -> tuple[AbstractCurve, float, float]:
    """Return curve and exact parameter subinterval [a, b] between p_start and p_end."""
    if isinstance(curve, (LineCurve, ExactLineCurve)):
        if exact_start is None and exact_end is None:
            return LineCurve(p_start, p_end - p_start), 0.0, 1.0
        fa = (
            exact_start
            if exact_start is not None
            else tuple(Fraction.from_float(float(c)) for c in p_start)
        )
        fb = (
            exact_end
            if exact_end is not None
            else tuple(Fraction.from_float(float(c)) for c in p_end)
        )
        fd = tuple(b_c - a_c for a_c, b_c in zip(fa, fb, strict=True))
        return (
            LineCurve(
                np.asarray([float(c) for c in fa], dtype=np.float64),
                np.asarray([float(c) for c in fd], dtype=np.float64),
                origin_exact=fa,
                direction_exact=fd,
            ),
            0.0,
            1.0,
        )
    if isinstance(curve, CircleCurve):
        # Solve angle parameters nearest t0 and t1
        center = np.asarray(curve.center, dtype=np.float64)
        e1 = np.asarray(curve.first_axis, dtype=np.float64)
        e2 = np.asarray(curve.second_axis, dtype=np.float64)

        def nearest_angle(pt: np.ndarray, ref_t: float) -> float:
            d = pt - center
            ang = math.atan2(float(np.dot(d, e2)), float(np.dot(d, e1)))
            turns = round((ref_t - ang) / (2.0 * math.pi))
            return ang + turns * 2.0 * math.pi

        a = nearest_angle(p_start, t0)
        b = nearest_angle(p_end, t1)
        if b < a:
            b += 2.0 * math.pi
        return curve, a, b

    def project_1d(target: np.ndarray, t_init: float) -> float:
        t = float(np.clip(t_init, t0, t1))
        for _ in range(25):
            pt, dt = _curve_point_and_tangent(curve, t)
            diff = pt - target
            denom = float(np.dot(dt, dt))
            if denom <= 1.0e-26:
                break
            step = float(np.dot(diff, dt)) / denom
            t_new = float(np.clip(t - step, t0, t1))
            if abs(t_new - t) <= 1.0e-14:
                return t_new
            t = t_new
        return t

    a = project_1d(p_start, t0)
    b = project_1d(p_end, t1)
    if isinstance(curve, BSplineCurve):
        return _extract_bspline_curve_subinterval(curve, a, b, normalize=True), 0.0, 1.0
    return curve, a, b


def _project_curve_to_plane(
    curve: AbstractCurve,
    t0: float,
    t1: float,
    patch: PlanePatch,
    /,
    *,
    uv_start: np.ndarray | None = None,
    uv_end: np.ndarray | None = None,
) -> AbstractCurve:
    """Return exact 2D p-curve on patch whose lift matches curve over [t0, t1]."""
    if isinstance(curve, (LineCurve, ExactLineCurve)):
        if uv_start is not None and uv_end is not None:
            if t0 == 0.0 and t1 == 1.0:
                return BSplineCurve(
                    np.stack((uv_start, uv_end), axis=0),
                    np.ones((2,), dtype=np.float64),
                    np.asarray((0.0, 0.0, 1.0, 1.0), dtype=np.float64),
                    1,
                )
            span = t1 - t0
            slope = (uv_end - uv_start) / span
            return LineCurve(uv_start - t0 * slope, slope)
        if isinstance(curve, LineCurve):
            o = np.asarray(curve.origin, dtype=np.float64)
            d = np.asarray(curve.direction, dtype=np.float64)
            u0 = _plane_uv(patch, o)
            u1 = _plane_uv(patch, o + d)
            return LineCurve(u0, u1 - u0)
        u0 = _plane_uv(patch, np.asarray(curve.first, dtype=np.float64))
        u1 = _plane_uv(patch, np.asarray(curve.last, dtype=np.float64))
        return ExactLineCurve(u0, u1)
    if isinstance(curve, BSplineCurve):
        ctrl3 = np.asarray(curve.control_points, dtype=np.float64)
        ctrl2 = np.stack([_plane_uv(patch, pt) for pt in ctrl3], axis=0)
        if uv_start is not None:
            ctrl2[0] = uv_start
        if uv_end is not None:
            ctrl2[-1] = uv_end
        return BSplineCurve(
            ctrl2,
            np.asarray(curve.weights, dtype=np.float64),
            np.asarray(curve.knots, dtype=np.float64),
            curve.degree,
        )
    if isinstance(curve, CircleCurve):
        c2 = _plane_uv(patch, np.asarray(curve.center, dtype=np.float64))
        o = np.asarray(patch.origin, dtype=np.float64)
        a1 = _plane_uv(patch, o + np.asarray(curve.first_axis, dtype=np.float64))
        a2 = _plane_uv(patch, o + np.asarray(curve.second_axis, dtype=np.float64))
        r = float(np.asarray(curve.radius, dtype=np.float64))
        n1 = float(np.linalg.norm(a1))
        n2 = float(np.linalg.norm(a2))
        if n1 > 1.0e-12 and n2 > 1.0e-12:
            u1 = a1 / n1
            u2 = a2 / n2
            if abs(float(np.dot(u1, u2))) <= 1.0e-11:
                if abs(n1 - n2) <= 1.0e-12 * max(1.0, n1, n2):
                    return CircleCurve(c2, u1, u2, r * n1)
                return EllipseCurve(c2, u1, u2, r * n1, r * n2)
    # Fallback: sample cubic B-spline p-curve over [t0, t1]
    ts = np.linspace(t0, t1, 13, dtype=np.float64)
    uvs = np.stack(
        [
            _plane_uv(
                patch,
                np.asarray(
                    curve.evaluate(jnp.asarray(float(t), dtype=jnp.float64)),
                    dtype=np.float64,
                ),
            )
            for t in ts
        ],
        axis=0,
    )
    if uv_start is not None:
        uvs[0] = uv_start
    if uv_end is not None:
        uvs[-1] = uv_end
    ctrl2, knots = _fit_cubic_bspline_1d(ts, uvs)
    if uv_start is not None:
        ctrl2[0] = uv_start
    if uv_end is not None:
        ctrl2[-1] = uv_end
    return BSplineCurve(ctrl2, np.ones((ctrl2.shape[0],), dtype=np.float64), knots, 3)


def _curve_is_affine_2d(curve: AbstractCurve, /) -> LineCurve | None:
    if isinstance(curve, LineCurve):
        return curve
    if isinstance(curve, ExactLineCurve):
        return LineCurve(
            np.asarray(curve.first, dtype=np.float64),
            np.asarray(curve.last, dtype=np.float64)
            - np.asarray(curve.first, dtype=np.float64),
        )
    if isinstance(curve, BSplineCurve):
        ctrl = np.asarray(curve.control_points, dtype=np.float64)
        w = np.asarray(curve.weights, dtype=np.float64)
        if np.max(np.abs(w - w[0])) > 1.0e-12:
            return None
        p0, p1 = ctrl[0], ctrl[-1]
        d = p1 - p0
        dlen = float(np.linalg.norm(d))
        if dlen <= 1.0e-14:
            return None
        knots = np.asarray(curve.knots, dtype=np.float64)
        lo, hi = float(knots[curve.degree]), float(knots[ctrl.shape[0]])
        for t in np.linspace(lo, hi, 11, dtype=np.float64):
            pt = np.asarray(
                curve.evaluate(jnp.asarray(float(t), dtype=jnp.float64)), dtype=np.float64
            )
            frac = (float(t) - lo) / (hi - lo)
            if float(np.linalg.norm(pt - (p0 + frac * d))) > 1.0e-11 * max(1.0, dlen):
                return None
        return LineCurve(p0 - (lo / (hi - lo)) * d, d / (hi - lo))
    return None


def _rebuild_closed_loop_edge_solid(
    model: BRepModel,
    td: _TracedEdgeData,
    policy: CertifiedApproximationPolicy,
    *,
    tessellation: BRepTessellationPolicy | None,
    source_id: str,
) -> tuple[
    BRepModel | None,
    CertifiedApproximationEvidence | None,
    _RollingBallRealizationSpec | None,
    str,
]:
    """Rebuild a solid when blending a single closed periodic seam edge (start_v == end_v).

    Splits the closed ribbon and curved support wall at s = 0.5 into two open halves
    so the rebuilt solid has zero self-seam edges and passes exact gap certification.
    """
    # Split ribbon into half A [0, 0.5] and half B [0.5, 1.0]
    rib_a = _extract_bspline_v_subsurface(td.surface, 0.0, 0.5, normalize=True)
    rib_b = _extract_bspline_v_subsurface(td.surface, 0.5, 1.0, normalize=True)
    r1_a = _extract_bspline_curve_subinterval(td.rail1_curve, 0.0, 0.5, normalize=True)
    r1_b = _extract_bspline_curve_subinterval(td.rail1_curve, 0.5, 1.0, normalize=True)
    r1p_a = _extract_bspline_curve_subinterval(td.rail1_pcurve, 0.0, 0.5, normalize=True)
    r1p_b = _extract_bspline_curve_subinterval(td.rail1_pcurve, 0.5, 1.0, normalize=True)
    r2_a = _extract_bspline_curve_subinterval(td.rail2_curve, 0.0, 0.5, normalize=True)
    r2_b = _extract_bspline_curve_subinterval(td.rail2_curve, 0.5, 1.0, normalize=True)
    r2p_a = _extract_bspline_curve_subinterval(td.rail2_pcurve, 0.0, 0.5, normalize=True)
    r2p_b = _extract_bspline_curve_subinterval(td.rail2_pcurve, 0.5, 1.0, normalize=True)

    # Identify planar cap face and curved wall face (e.g. cylinder/cone/sphere)
    f_l, f_r = td.f_left, td.f_right
    p_l, p_r = model.patches[f_l], model.patches[f_r]
    orient = np.asarray(model.orientation, dtype=np.float64)
    g = model.geometry
    # General split-wall solid builder for closed-seam solids (e.g. cylinder/cone/sphere with 2 caps)
    if not (isinstance(p_l, PlanePatch) ^ isinstance(p_r, PlanePatch)):
        return (
            None,
            None,
            None,
            "Closed-seam blend requires one planar cap and one curved wall.",
        )
    cap_face = f_l if isinstance(p_l, PlanePatch) else f_r
    wall_face = f_r if cap_face == f_l else f_l
    cap_patch = model.patches[cap_face]
    wall_patch = model.patches[wall_face]
    if not isinstance(cap_patch, PlanePatch):
        return None, None, None, "Expected PlanePatch cap."

    # Find the other (bottom) closed edge on wall_face
    wall_edges = [
        g.coedge_edges[ce]
        for loop in g.face_loops[wall_face]
        for ce in loop
        if g.edge_curves[g.coedge_edges[ce]] >= 0 and g.coedge_edges[ce] != td.edge_index
    ]
    closed_other_edges = [
        e
        for e in dict.fromkeys(wall_edges)
        if g.edge_vertices[e][0] == g.edge_vertices[e][1]
    ]
    if len(closed_other_edges) != 1:
        return (
            None,
            None,
            None,
            "Closed-seam wall must have one opposite closed cap edge.",
        )
    bot_edge = closed_other_edges[0]
    bot_faces = [f for f in model.topology.edge_faces[bot_edge] if f != wall_face]
    if len(bot_faces) != 1 or not isinstance(model.patches[bot_faces[0]], PlanePatch):
        return None, None, None, "Closed-seam solid requires a planar opposite cap."
    bot_face = bot_faces[0]
    bot_patch = model.patches[bot_face]
    if not isinstance(bot_patch, PlanePatch):
        return None, None, None, "Expected PlanePatch opposite cap."

    # Rail curves on cap vs wall
    if cap_face == f_l:
        cap_r_a, cap_r_b = r1_a, r1_b
        wall_r_a, wall_r_b = r2_a, r2_b
        wall_rp_a, wall_rp_b = r2p_a, r2p_b
        cap_on_u0 = True
    else:
        cap_r_a, cap_r_b = r2_a, r2_b
        wall_r_a, wall_r_b = r1_a, r1_b
        wall_rp_a, wall_rp_b = r1p_a, r1p_b
        cap_on_u0 = False

    # Verify periodic closure across seam s = 0 / s = 1 (catches non-periodic laws like linear(r0, r1)!)
    cap_seam_gap = float(
        np.linalg.norm(
            np.asarray(cap_r_b.control_points[-1], dtype=np.float64)
            - np.asarray(cap_r_a.control_points[0], dtype=np.float64)
        )
    )
    wall_seam_gap = float(
        np.linalg.norm(
            np.asarray(wall_r_b.control_points[-1], dtype=np.float64)
            - np.asarray(wall_r_a.control_points[0], dtype=np.float64)
        )
    )
    rib_seam_gap = float(
        np.max(
            np.linalg.norm(
                np.asarray(rib_b.control_points[:, -1, :], dtype=np.float64)
                - np.asarray(rib_a.control_points[:, 0, :], dtype=np.float64),
                axis=-1,
            )
        )
    )
    if max(cap_seam_gap, wall_seam_gap, rib_seam_gap) > max(
        1.0e-9, policy.position_tolerance
    ):
        return (
            None,
            None,
            None,
            "Closed-loop blend is not periodic at seam s=0/s=1 "
            f"(max seam gap={max(cap_seam_gap, wall_seam_gap, rib_seam_gap):.3e}); "
            "closed loops require a periodic radius law with R(0) == R(1).",
        )

    # Construct 2 Coons-reparameterized wall halves matching wall_r_a/b and bot_edge halves!
    bt0, bt1 = (float(v) for v in np.asarray(g.edge_ranges[bot_edge], dtype=np.float64))
    wall_bot_ce = next(
        ce
        for loop in g.face_loops[wall_face]
        for ce in loop
        if g.coedge_edges[ce] == bot_edge
    )
    wall_bot_pc = g.pcurves[wall_bot_ce]
    uv_top_0 = np.asarray(wall_rp_a.control_points[0], dtype=np.float64)
    uv_top_mid = np.asarray(wall_rp_a.control_points[-1], dtype=np.float64)
    uv_top_1 = np.asarray(wall_rp_b.control_points[-1], dtype=np.float64)
    uv_bot_start = np.asarray(
        wall_bot_pc.evaluate(jnp.asarray(bt0, dtype=jnp.float64)), dtype=np.float64
    )
    uv_bot_mid = np.asarray(
        wall_bot_pc.evaluate(jnp.asarray(0.5 * (bt0 + bt1), dtype=jnp.float64)),
        dtype=np.float64,
    )
    uv_bot_end = np.asarray(
        wall_bot_pc.evaluate(jnp.asarray(bt1, dtype=jnp.float64)), dtype=np.float64
    )
    # Detect periodic (loop) axis vs constant axial axis dynamically!
    span_top_u = abs(float(uv_top_1[0] - uv_top_0[0]))
    span_top_v = abs(float(uv_top_1[1] - uv_top_0[1]))
    periodic_axis = 0 if span_top_u >= span_top_v else 1
    axial_axis = 1 - periodic_axis
    # Verify bottom cap p-curve is constant along axial_axis
    bot_axial_var = max(
        abs(float(uv_bot_mid[axial_axis] - uv_bot_start[axial_axis])),
        abs(float(uv_bot_end[axial_axis] - uv_bot_start[axial_axis])),
    )
    if bot_axial_var > 1.0e-7:
        return (
            None,
            None,
            None,
            "Closed-seam opposite cap trim is not isoparametric on the curved wall.",
        )
    val_bot_ax = float(uv_bot_start[axial_axis])
    uv_b0 = np.empty((2,), dtype=np.float64)
    uv_bm = np.empty((2,), dtype=np.float64)
    uv_b1 = np.empty((2,), dtype=np.float64)
    uv_b0[periodic_axis], uv_b0[axial_axis] = float(uv_top_0[periodic_axis]), val_bot_ax
    uv_bm[periodic_axis], uv_bm[axial_axis] = float(uv_top_mid[periodic_axis]), val_bot_ax
    uv_b1[periodic_axis], uv_b1[axial_axis] = float(uv_top_1[periodic_axis]), val_bot_ax

    # Fit bottom 3D half curves as cubic B-splines; align wall_b seam knots/controls to wall_a!
    def fit_wall_half(
        rp_top: BSplineCurve,
        r3_top: BSplineCurve,
        uv_lo: np.ndarray,
        uv_hi: np.ndarray,
        west_3d: BSplineCurve | None = None,
        east_3d: BSplineCurve | None = None,
    ) -> tuple[BSplineSurfacePatch, BSplineCurve, float, float, float] | None:
        south_pc = LineCurve(uv_lo, uv_hi - uv_lo)
        east_pc = LineCurve(
            uv_hi, np.asarray(rp_top.control_points[-1], dtype=np.float64) - uv_hi
        )
        west_pc = LineCurve(
            uv_lo, np.asarray(rp_top.control_points[0], dtype=np.float64) - uv_lo
        )
        res = _coons_reparameterize_4sided_face(
            wall_patch,
            int(orient[wall_face]),
            (
                ((south_pc, 0.0, 1.0, False),),
                ((east_pc, 0.0, 1.0, False),),
                ((rp_top, 0.0, 1.0, False),),
                ((west_pc, 0.0, 1.0, False),),
            ),
            (None, east_3d, r3_top, west_3d),
            policy,
        )
        if res is None:
            return None
        w_patch, w_pos, w_ang, w_jac = res
        bot_ctrl = np.asarray(w_patch.control_points[:, 0, :], dtype=np.float64)
        bot_w = np.asarray(w_patch.weights[:, 0], dtype=np.float64)
        bot_crv = BSplineCurve(
            bot_ctrl,
            bot_w,
            np.asarray(w_patch.u_knots, dtype=np.float64),
            w_patch.u_degree,
        )
        return w_patch, bot_crv, w_pos, w_ang, w_jac

    half_a = fit_wall_half(wall_rp_a, wall_r_a, uv_b0, uv_bm)
    if half_a is None:
        return (
            None,
            None,
            None,
            "Failed to fit certified trimmed wall patch A for closed-seam blend.",
        )
    wall_a, bot_a, wa_pos, wa_ang, wa_jac = half_a
    t_knots_w = np.asarray(wall_a.v_knots, dtype=np.float64)
    crv_seam_0 = BSplineCurve(
        np.asarray(wall_a.control_points[0, :, :], dtype=np.float64),
        np.asarray(wall_a.weights[0, :], dtype=np.float64),
        t_knots_w,
        wall_a.v_degree,
    )
    crv_seam_m = BSplineCurve(
        np.asarray(wall_a.control_points[-1, :, :], dtype=np.float64),
        np.asarray(wall_a.weights[-1, :], dtype=np.float64),
        t_knots_w,
        wall_a.v_degree,
    )
    # Pin wall_b's west seam to crv_seam_m and east seam to crv_seam_0 so seams match identically!
    half_b = fit_wall_half(
        wall_rp_b, wall_r_b, uv_bm, uv_b1, west_3d=crv_seam_m, east_3d=crv_seam_0
    )
    if half_b is None:
        return (
            None,
            None,
            None,
            "Failed to fit certified trimmed wall patch B for closed-seam blend.",
        )
    wall_b, bot_b, wb_pos, wb_ang, wb_jac = half_b

    # Assemble 6-face watertight solid: cap, bot, wall_a, wall_b, rib_a, rib_b!
    builder = _Builder()
    v_cap_0 = builder.vertex(np.asarray(cap_r_a.control_points[0], dtype=np.float64))
    v_cap_m = builder.vertex(np.asarray(cap_r_a.control_points[-1], dtype=np.float64))
    v_wall_0 = builder.vertex(np.asarray(wall_r_a.control_points[0], dtype=np.float64))
    v_wall_m = builder.vertex(np.asarray(wall_r_a.control_points[-1], dtype=np.float64))
    v_bot_0 = builder.vertex(np.asarray(bot_a.control_points[0], dtype=np.float64))
    v_bot_m = builder.vertex(np.asarray(bot_a.control_points[-1], dtype=np.float64))

    e_cap_a = builder.edge(cap_r_a, 0.0, 1.0, v_cap_0, v_cap_m)
    e_cap_b = builder.edge(cap_r_b, 0.0, 1.0, v_cap_m, v_cap_0)
    e_wall_a = builder.edge(wall_r_a, 0.0, 1.0, v_wall_0, v_wall_m)
    e_wall_b = builder.edge(wall_r_b, 0.0, 1.0, v_wall_m, v_wall_0)
    e_bot_a = builder.edge(bot_a, 0.0, 1.0, v_bot_0, v_bot_m)
    e_bot_b = builder.edge(bot_b, 0.0, 1.0, v_bot_m, v_bot_0)

    # Cross-section seam edges between rib_a and rib_b at v=0 and v=1
    u_knots_r = np.asarray(rib_a.u_knots, dtype=np.float64)
    crv_rib_0 = BSplineCurve(
        np.asarray(rib_a.control_points[:, 0, :], dtype=np.float64),
        np.asarray(rib_a.weights[:, 0], dtype=np.float64),
        u_knots_r,
        rib_a.u_degree,
    )
    crv_rib_m = BSplineCurve(
        np.asarray(rib_a.control_points[:, -1, :], dtype=np.float64),
        np.asarray(rib_a.weights[:, -1], dtype=np.float64),
        u_knots_r,
        rib_a.u_degree,
    )
    if cap_on_u0:
        e_rib_0 = builder.edge(crv_rib_0, 0.0, 1.0, v_cap_0, v_wall_0)
        e_rib_m = builder.edge(crv_rib_m, 0.0, 1.0, v_cap_m, v_wall_m)
    else:
        e_rib_0 = builder.edge(crv_rib_0, 0.0, 1.0, v_wall_0, v_cap_0)
        e_rib_m = builder.edge(crv_rib_m, 0.0, 1.0, v_wall_m, v_cap_m)

    # Vertical seam edges between wall_a and wall_b (already aligned!)
    e_seam_0 = builder.edge(crv_seam_0, 0.0, 1.0, v_bot_0, v_wall_0)
    e_seam_m = builder.edge(crv_seam_m, 0.0, 1.0, v_bot_m, v_wall_m)

    # Helper to add a 4-sided [0, 1]^2 spline face with CCW UV loop:
    # bottom (t=0, s:0->1), right (s=1, t:0->1), top (t=1, s:1->0), left (s=0, t:1->0)
    def add_unit_spline_face(
        patch: BSplineSurfacePatch,
        face_orient: int,
        tag: str,
        e_bot: tuple[int, int],
        e_right: tuple[int, int],
        e_top: tuple[int, int],
        e_left: tuple[int, int],
    ) -> int:
        c0 = builder.coedge(
            e_bot[0],
            e_bot[1],
            LineCurve((0.0, 0.0), (1.0, 0.0))
            if e_bot[1] > 0
            else LineCurve((1.0, 0.0), (-1.0, 0.0)),
        )
        c1 = builder.coedge(
            e_right[0],
            e_right[1],
            LineCurve((1.0, 0.0), (0.0, 1.0))
            if e_right[1] > 0
            else LineCurve((1.0, 1.0), (0.0, -1.0)),
        )
        c2 = builder.coedge(
            e_top[0],
            e_top[1],
            LineCurve((1.0, 1.0), (-1.0, 0.0))
            if e_top[1] > 0
            else LineCurve((0.0, 1.0), (1.0, 0.0)),
        )
        c3 = builder.coedge(
            e_left[0],
            e_left[1],
            LineCurve((0.0, 1.0), (0.0, -1.0))
            if e_left[1] > 0
            else LineCurve((0.0, 0.0), (0.0, 1.0)),
        )
        return builder.face(
            patch,
            np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64),
            face_orient,
            tag,
            [[c0, c1, c2, c3]],
        )

    # Determine orientations of wall_a, wall_b, rib_a, rib_b by comparing raw normals with source outward normals
    _, _, _, n_wa = _surface_point_and_normal(
        wall_a, np.asarray((0.5, 0.5), dtype=np.float64)
    )
    mid_src_uv = np.empty((2,), dtype=np.float64)
    mid_src_uv[periodic_axis] = 0.5 * (uv_b0[periodic_axis] + uv_bm[periodic_axis])
    mid_src_uv[axial_axis] = 0.5 * (val_bot_ax + float(uv_top_0[axial_axis]))
    _, _, _, n_wsrc = _surface_point_and_normal(wall_patch, mid_src_uv)
    o_wall = 1 if float(np.dot(n_wa, float(orient[wall_face]) * n_wsrc)) >= 0.0 else -1

    _, _, _, n_ra = _surface_point_and_normal(
        rib_a, np.asarray((0.0, 0.5), dtype=np.float64)
    )
    n_f_l_out = (
        _plane_unit_normal(p_l, int(orient[f_l]))
        if isinstance(p_l, PlanePatch)
        else (
            float(orient[f_l])
            * _surface_point_and_normal(
                p_l,
                np.asarray(
                    r1p_a.evaluate(jnp.asarray(0.5, dtype=jnp.float64)), dtype=np.float64
                ),
            )[3]
        )
    )
    o_rib = 1 if float(np.dot(n_ra, n_f_l_out)) >= 0.0 else -1

    add_unit_spline_face(
        wall_a,
        o_wall,
        f"{model.physical_tags[wall_face]}:a",
        (e_bot_a, 1),
        (e_seam_m, 1),
        (e_wall_a, -1),
        (e_seam_0, -1),
    )
    add_unit_spline_face(
        wall_b,
        o_wall,
        f"{model.physical_tags[wall_face]}:b",
        (e_bot_b, 1),
        (e_seam_0, 1),
        (e_wall_b, -1),
        (e_seam_m, -1),
    )
    if cap_on_u0:
        add_unit_spline_face(
            rib_a,
            o_rib,
            f"blend:edge:{td.edge_index}:a",
            (e_rib_0, 1),
            (e_wall_a, 1),
            (e_rib_m, -1),
            (e_cap_a, -1),
        )
        add_unit_spline_face(
            rib_b,
            o_rib,
            f"blend:edge:{td.edge_index}:b",
            (e_rib_m, 1),
            (e_wall_b, 1),
            (e_rib_0, -1),
            (e_cap_b, -1),
        )
    else:
        add_unit_spline_face(
            rib_a,
            o_rib,
            f"blend:edge:{td.edge_index}:a",
            (e_rib_0, 1),
            (e_cap_a, 1),
            (e_rib_m, -1),
            (e_wall_a, -1),
        )
        add_unit_spline_face(
            rib_b,
            o_rib,
            f"blend:edge:{td.edge_index}:b",
            (e_rib_m, 1),
            (e_cap_b, 1),
            (e_rib_0, -1),
            (e_wall_b, -1),
        )

    def add_two_edge_plane_cap(
        patch: PlanePatch,
        tag: str,
        face_orient: int,
        ea: int,
        eb: int,
        ca: BSplineCurve,
        cb: BSplineCurve,
        desired_sense_a: int,
    ) -> int:
        va0, va1 = builder.edge_vertices[ea]
        vb0, vb1 = builder.edge_vertices[eb]
        pca = _project_curve_to_plane(
            ca,
            0.0,
            1.0,
            patch,
            uv_start=_plane_uv(patch, builder.vertices[va0]),
            uv_end=_plane_uv(patch, builder.vertices[va1]),
        )
        pcb = _project_curve_to_plane(
            cb,
            0.0,
            1.0,
            patch,
            uv_start=_plane_uv(patch, builder.vertices[vb0]),
            uv_end=_plane_uv(patch, builder.vertices[vb1]),
        )
        pts_list = [
            np.asarray(
                pca.evaluate(jnp.linspace(0.0, 1.0, 17, dtype=jnp.float64)),
                dtype=np.float64,
            ),
            np.asarray(
                pcb.evaluate(jnp.linspace(0.0, 1.0, 17, dtype=jnp.float64)),
                dtype=np.float64,
            ),
        ]
        if isinstance(pca, BSplineCurve):
            pts_list.append(np.asarray(pca.control_points, dtype=np.float64))
        if isinstance(pcb, BSplineCurve):
            pts_list.append(np.asarray(pcb.control_points, dtype=np.float64))
        pts = np.concatenate(pts_list, axis=0)
        box = np.stack((pts.min(axis=0) - 1.0e-6, pts.max(axis=0) + 1.0e-6))
        if desired_sense_a > 0:
            loop = [builder.coedge(ea, 1, pca), builder.coedge(eb, 1, pcb)]
        else:
            loop = [builder.coedge(eb, -1, pcb), builder.coedge(ea, -1, pca)]
        return builder.face(patch, box, face_orient, tag, [loop])

    rib_cap_contrib = (-1 if cap_on_u0 else 1) * o_rib
    cap_orient = int(orient[cap_face])
    cap_sense = -rib_cap_contrib * cap_orient
    add_two_edge_plane_cap(
        cap_patch,
        model.physical_tags[cap_face],
        cap_orient,
        e_cap_a,
        e_cap_b,
        cap_r_a,
        cap_r_b,
        cap_sense,
    )
    bot_orient = int(orient[bot_face])
    bot_sense = -(1 * o_wall) * bot_orient
    add_two_edge_plane_cap(
        bot_patch,
        model.physical_tags[bot_face],
        bot_orient,
        e_bot_a,
        e_bot_b,
        bot_a,
        bot_b,
        bot_sense,
    )

    prov_geom, prov_patches, prov_bounds, _, _, _ = builder.geometry(
        solid=True, assembly_graph=g.assembly_graph
    )
    face_gaps = _certify_edge_face_gap_bounds(
        prov_geom,
        prov_patches,
        parameter_bounds=prov_bounds,
        exact_unsupported=True,
        certified_degenerate_coedges=True,
    )
    if face_gaps is None:
        return None, None, None, "Closed-seam blend failed exact face-gap certification."
    max_fg = max(face_gaps) if face_gaps else 0.0
    max_vg = (
        max(max(pair) for pair in prov_geom.edge_vertex_gap_bounds)
        if prov_geom.edge_vertex_gap_bounds is not None
        else 0.0
    )
    pos_bound = max(
        td.pos_bound,
        wa_pos,
        wb_pos,
        max_fg,
        max_vg,
        cap_seam_gap,
        wall_seam_gap,
        rib_seam_gap,
    )
    ang_bound = max(td.g1_bound, wa_ang, wb_ang)
    min_jac = min(td.min_jac_lb, wa_jac, wb_jac)
    pub_gaps = face_gaps if any(v > 0.0 for v in face_gaps) else None
    res_geom, res_patches, res_bounds, res_orients, res_tags, res_trims = (
        builder.geometry(
            solid=True, assembly_graph=g.assembly_graph, edge_face_gap_bounds=pub_gaps
        )
    )
    rebuilt = assemble_brep_model(
        res_geom,
        res_patches,
        res_bounds,
        res_orients,
        res_tags,
        coordinate_contract=model.coordinate_contract,
        source_id=source_id,
        tessellation=tessellation,
        trim_domains=res_trims,
    )
    ev = CertifiedApproximationEvidence(
        status="certified"
        if (min_jac > 0.0 or not policy.require_regularity_proof)
        else "unresolved",
        operation="brep_rolling_ball_blend",
        source_revisions=(model.source_revision,),
        target_revision=rebuilt.source_revision,
        policy_id=policy.policy_id,
        position_bound=pos_bound,
        angular_bound=ang_bound,
        curvature_bound=td.g2_bound,
        minimum_jacobian_lower_bound=max(0.0, min_jac),
        regularity_certified=min_jac > 0.0,
        non_self_intersection_certified=False,
        differentiable_fixed_topology=False,
        reason="",
    )
    ok_pol, reason_pol = _check_evidence_policy(
        ev, policy, (rib_a, rib_b, wall_a, wall_b)
    )
    if not ok_pol:
        return None, ev, None, reason_pol
    return rebuilt, ev, None, ""


def _segments_intersect_2d(
    a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray, /
) -> bool:
    """Strict 2D closed segment intersection test."""
    if (
        max(a0[0], a1[0]) < min(b0[0], b1[0]) - 1.0e-12
        or max(b0[0], b1[0]) < min(a0[0], a1[0]) - 1.0e-12
        or max(a0[1], a1[1]) < min(b0[1], b1[1]) - 1.0e-12
        or max(b0[1], b1[1]) < min(a0[1], a1[1]) - 1.0e-12
    ):
        return False

    def cross2(u: np.ndarray, v: np.ndarray) -> float:
        return float(u[0] * v[1] - u[1] * v[0])

    da = a1 - a0
    db = b1 - b0
    d1 = cross2(da, b0 - a0)
    d2 = cross2(da, b1 - a0)
    d3 = cross2(db, a0 - b0)
    d4 = cross2(db, a1 - b0)
    if (d1 * d2 < 0.0) and (d3 * d4 < 0.0):
        return True
    eps = 1.0e-12 * max(1.0, float(np.linalg.norm(da)) * float(np.linalg.norm(db)))

    def on_seg(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> bool:
        return (
            min(p[0], r[0]) - 1.0e-12 <= q[0] <= max(p[0], r[0]) + 1.0e-12
            and min(p[1], r[1]) - 1.0e-12 <= q[1] <= max(p[1], r[1]) + 1.0e-12
        )

    if abs(d1) <= eps and on_seg(a0, b0, a1):
        return True
    if abs(d2) <= eps and on_seg(a0, b1, a1):
        return True
    if abs(d3) <= eps and on_seg(b0, a0, b1):
        return True
    if abs(d4) <= eps and on_seg(b0, a1, b1):
        return True
    return False


def _validate_2d_uv_loop_non_self_intersecting(
    uv_seq: Sequence[tuple[int, int, AbstractCurve, float, float]], /
) -> str | None:
    """Verify a rebuilt UV-CCW outer loop has strictly positive signed area and no crossings."""
    polylines: list[np.ndarray] = []
    for _, ce_sense, pc, t0_i, t1_i in uv_seq:
        ts = np.linspace(t0_i, t1_i, 9, dtype=np.float64)
        if ce_sense < 0:
            ts = ts[::-1]
        pts = np.stack(
            [
                np.asarray(
                    pc.evaluate(jnp.asarray(float(t), dtype=jnp.float64)),
                    dtype=np.float64,
                )
                for t in ts
            ],
            axis=0,
        )
        polylines.append(pts)
    ring = np.concatenate([pl[:-1] for pl in polylines], axis=0)
    if ring.shape[0] < 3:
        return "Rebuilt face UV loop collapsed to fewer than 3 vertices."
    shifted = np.roll(ring, -1, axis=0)
    signed_area = 0.5 * float(
        np.sum(ring[:, 0] * shifted[:, 1] - shifted[:, 0] * ring[:, 1])
    )
    if not math.isfinite(signed_area) or signed_area <= 1.0e-14:
        return (
            f"Rebuilt face UV loop inverted or collapsed (signed area={signed_area:.3e})."
        )
    # Check non-adjacent polyline segments for 2D intersections!
    n_pts = ring.shape[0]
    for i in range(n_pts):
        a0, a1 = ring[i], ring[(i + 1) % n_pts]
        for j in range(i + 2, n_pts):
            if i == 0 and j == n_pts - 1:
                continue
            b0, b1 = ring[j], ring[(j + 1) % n_pts]
            if _segments_intersect_2d(a0, a1, b0, b1):
                return "Rebuilt face UV loop self-intersects due to overlapping blends."
    return None


def _check_inter_ribbon_separation(
    traced: dict[int, _TracedEdgeData],
    trimmed_ribbons: dict[int, BSplineSurfacePatch],
    corners: dict[int, _CornerCapData],
    /,
) -> tuple[bool, bool, str]:
    """Check non-adjacent trimmed ribbons for 3D collisions.

    Returns ``(no_collision, certified_separated, reason)``.
    ``no_collision == False`` means a definite inter-ribbon overlap/collision was found.
    ``certified_separated == True`` means all distinct non-touching ribbon pairs have
    strictly disjoint 3D Bernstein convex-hull AABBs.
    """
    edge_ids = sorted(traced)
    if len(edge_ids) <= 1:
        return True, True, ""
    # Precompute Bezier span AABBs (min_xyz, max_xyz) for every trimmed ribbon
    span_aabbs: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    for e_idx in edge_ids:
        spans = _bspline_bezier_spans_2d(trimmed_ribbons[e_idx])
        boxes: list[tuple[np.ndarray, np.ndarray]] = []
        for _u0, _u1, _v0, _v1, bc, _ in spans:
            lo = np.min(bc, axis=(0, 1))
            hi = np.max(bc, axis=(0, 1))
            boxes.append((lo, hi))
        span_aabbs[e_idx] = boxes

    certified_separated = True
    for i, ea in enumerate(edge_ids):
        tda = traced[ea]
        verts_a = {tda.v_start, tda.v_end}
        boxes_a = span_aabbs[ea]
        for eb in edge_ids[i + 1 :]:
            tdb = traced[eb]
            shared_v = verts_a.intersection((tdb.v_start, tdb.v_end))
            # Check if they touch at an end (smooth junction or zero-setback corner)
            touch_a_ends: set[int] = set()
            touch_b_ends: set[int] = set()
            for sv in shared_v:
                if sv not in corners or len(corners[sv].setback_curves_uv) == 0:
                    if tda.v_start == sv:
                        touch_a_ends.add(0)
                    if tda.v_end == sv:
                        touch_a_ends.add(len(boxes_a) - 1)
                    if tdb.v_start == sv:
                        touch_b_ends.add(0)
                    if tdb.v_end == sv:
                        touch_b_ends.add(len(span_aabbs[eb]) - 1)
            boxes_b = span_aabbs[eb]
            for sa_i, (lo_a, hi_a) in enumerate(boxes_a):
                for sb_i, (lo_b, hi_b) in enumerate(boxes_b):
                    if sa_i in touch_a_ends and sb_i in touch_b_ends:
                        continue
                    if np.all(hi_a >= lo_b - 1.0e-12) and np.all(hi_b >= lo_a - 1.0e-12):
                        certified_separated = False
                        # Refine with 5x5 sampling inside the overlapping spans to detect true collision
                        ra = trimmed_ribbons[ea]
                        rb = trimmed_ribbons[eb]
                        va_kn = np.asarray(ra.v_knots, dtype=np.float64)
                        vb_kn = np.asarray(rb.v_knots, dtype=np.float64)
                        va_brks = sorted(
                            set(
                                float(k)
                                for k in va_kn[
                                    ra.v_degree : ra.control_points.shape[1] + 1
                                ]
                            )
                        )
                        vb_brks = sorted(
                            set(
                                float(k)
                                for k in vb_kn[
                                    rb.v_degree : rb.control_points.shape[1] + 1
                                ]
                            )
                        )
                        if sa_i + 1 < len(va_brks) and sb_i + 1 < len(vb_brks):
                            us = np.linspace(0.05, 0.95, 5, dtype=np.float64)
                            vas = np.linspace(
                                va_brks[sa_i], va_brks[sa_i + 1], 5, dtype=np.float64
                            )
                            vbs = np.linspace(
                                vb_brks[sb_i], vb_brks[sb_i + 1], 5, dtype=np.float64
                            )
                            pts_a = np.asarray(
                                [
                                    ra.evaluate(
                                        jnp.asarray(
                                            (float(u), float(v)), dtype=jnp.float64
                                        )
                                    )
                                    for u in us
                                    for v in vas
                                ],
                                dtype=np.float64,
                            )
                            pts_b = np.asarray(
                                [
                                    rb.evaluate(
                                        jnp.asarray(
                                            (float(u), float(v)), dtype=jnp.float64
                                        )
                                    )
                                    for u in us
                                    for v in vbs
                                ],
                                dtype=np.float64,
                            )
                            dists = np.linalg.norm(
                                pts_a[:, None, :] - pts_b[None, :, :], axis=-1
                            )
                            span_scale = float(np.linalg.norm(hi_a - lo_a)) + float(
                                np.linalg.norm(hi_b - lo_b)
                            )
                            if float(np.min(dists)) <= 1.0e-3 * max(1.0e-6, span_scale):
                                return (
                                    False,
                                    False,
                                    f"Blend ribbons for edges {ea} and {eb} intersect in 3D.",
                                )
    return True, certified_separated, ""


def _assemble_general_blended_solid(
    model: BRepModel,
    traced: dict[int, _TracedEdgeData],
    corners: dict[int, _CornerCapData],
    policy: CertifiedApproximationPolicy,
    *,
    corner_strategy: CornerBlendStrategy,
    setback_scale: float,
    tessellation: BRepTessellationPolicy | None,
    source_id: str,
) -> tuple[
    BRepModel | None,
    CertifiedApproximationEvidence | None,
    _RollingBallRealizationSpec | None,
    str,
]:
    """Assemble trimmed support faces, rolling-ball ribbons, and corner caps into a
    watertight, oriented, certified BRepModel.
    """
    g = model.geometry
    orient = np.asarray(model.orientation, dtype=np.float64)
    builder = _Builder()
    ordered_edges = tuple(sorted(traced))

    # Step 1: Trim each ribbon to [s_trim_start, s_trim_end] (setbacks from corner caps!)
    trimmed_ribbons: dict[int, BSplineSurfacePatch] = {}
    trimmed_r1_3d: dict[int, BSplineCurve] = {}
    trimmed_r1_uv: dict[int, BSplineCurve] = {}
    trimmed_r2_3d: dict[int, BSplineCurve] = {}
    trimmed_r2_uv: dict[int, BSplineCurve] = {}
    for e_idx in ordered_edges:
        td = traced[e_idx]
        s0, s1 = td.s_trim_start, td.s_trim_end
        if s0 > 0.0 or s1 < 1.0:
            trimmed_ribbons[e_idx] = _extract_bspline_v_subsurface(
                td.surface, s0, s1, normalize=True
            )
            trimmed_r1_3d[e_idx] = _extract_bspline_curve_subinterval(
                td.rail1_curve, s0, s1, normalize=True
            )
            trimmed_r1_uv[e_idx] = _extract_bspline_curve_subinterval(
                td.rail1_pcurve, s0, s1, normalize=True
            )
            trimmed_r2_3d[e_idx] = _extract_bspline_curve_subinterval(
                td.rail2_curve, s0, s1, normalize=True
            )
            trimmed_r2_uv[e_idx] = _extract_bspline_curve_subinterval(
                td.rail2_pcurve, s0, s1, normalize=True
            )
        else:
            trimmed_ribbons[e_idx] = td.surface
            trimmed_r1_3d[e_idx] = td.rail1_curve
            trimmed_r1_uv[e_idx] = td.rail1_pcurve
            trimmed_r2_3d[e_idx] = td.rail2_curve
            trimmed_r2_uv[e_idx] = td.rail2_pcurve

    # Step 1b: Check pairwise 3D separation between non-adjacent trimmed ribbons!
    no_rib_col, ribbons_separated, col_reason = _check_inter_ribbon_separation(
        traced, trimmed_ribbons, corners
    )
    if not no_rib_col:
        return None, None, None, col_reason

    # Step 2: Allocate shared vertices using EXPLICIT TOPOLOGICAL IDENTITY (never scale-blind 1e-7)!
    touched_vertices: set[int] = set()
    v_incident_traced: dict[int, list[int]] = {}
    for e_idx in ordered_edges:
        td = traced[e_idx]
        touched_vertices.add(td.v_start)
        touched_vertices.add(td.v_end)
        v_incident_traced.setdefault(td.v_start, []).append(e_idx)
        if td.v_end != td.v_start:
            v_incident_traced.setdefault(td.v_end, []).append(e_idx)

    trimmed_neighbor_vertices: set[int] = set()
    for e_i in range(g.topology.num_edges):
        if e_i in traced or g.edge_curves[e_i] < 0:
            continue
        ev0, ev1 = g.edge_vertices[e_i]
        if ev0 in touched_vertices or ev1 in touched_vertices:
            trimmed_neighbor_vertices.add(ev0)
            trimmed_neighbor_vertices.add(ev1)
    src_v_map: dict[int, int] = {}
    for v_idx in range(g.topology.num_vertices):
        if v_idx not in touched_vertices:
            keep_exact = (
                None
                if v_idx in trimmed_neighbor_vertices
                else g.vertex_exact_points[v_idx]
            )
            src_v_map[v_idx] = builder.vertex(
                np.asarray(g.vertex_points[v_idx], dtype=np.float64),
                exact_point=keep_exact,
            )

    # Ribbon endpoint vertices keyed explicitly by topological junction identity:
    # - Smooth G1 junction (2 blended edges meeting at v_src not in corners): shared by (v_src, face)
    # - Zero-setback analytic_sphere corner (v_src in corners with no setbacks): shared by (v_src, face)
    # - Free end or setback corner: unique dedicated vertex per (edge, side, end_i) — NEVER merged by Euclidean radius!
    rib_v_map: dict[tuple[int, int, int], int] = {}
    shared_junction_verts: dict[tuple[str, int, int], int] = {}
    junction_gap_bound = 0.0

    def alloc_ribbon_endpoint(
        e_idx: int, side: int, end_i: int, point: np.ndarray
    ) -> tuple[int, str | None]:
        nonlocal junction_gap_bound
        td = traced[e_idx]
        v_src = td.v_start if end_i == 0 else td.v_end
        face_id = td.f_left if side == 0 else td.f_right
        key: tuple[str, int, int] | None = None
        if v_src in corners and len(corners[v_src].setback_curves_uv) == 0:
            key = ("zero_corner", v_src, face_id)
        elif v_src not in corners and len(v_incident_traced.get(v_src, ())) == 2:
            # Verify whether the two incident blended edges share face_id (or meet smoothly)
            key = ("smooth", v_src, face_id)
        if key is not None:
            existing = shared_junction_verts.get(key)
            if existing is not None:
                gap = float(np.linalg.norm(builder.vertices[existing] - point))
                if gap > policy.position_tolerance:
                    return (
                        -1,
                        f"Smooth/corner rail endpoints at source vertex {v_src} (face {face_id}) "
                        f"differ by {gap:.3e}, exceeding position_tolerance={policy.position_tolerance:.3e}.",
                    )
                junction_gap_bound = max(junction_gap_bound, gap)
                return existing, None
            # For smooth junctions where adjacent faces differ (e.g., planar face meeting a cylinder face),
            # match against the other blended edge's rail on the matching side at v_src!
            if key[0] == "smooth":
                other_e = next(o for o in v_incident_traced[v_src] if o != e_idx)
                other_td = traced[other_e]
                other_end = 0 if other_td.v_start == v_src else 1
                best_other: tuple[float, int] | None = None
                for other_side in (0, 1):
                    ov = rib_v_map.get((other_e, other_side, other_end))
                    if ov is not None:
                        d_ov = float(np.linalg.norm(builder.vertices[ov] - point))
                        if best_other is None or d_ov < best_other[0]:
                            best_other = (d_ov, ov)
                if best_other is not None and best_other[0] <= policy.position_tolerance:
                    junction_gap_bound = max(junction_gap_bound, best_other[0])
                    shared_junction_verts[key] = best_other[1]
                    return best_other[1], None
            vid = builder.vertex(point)
            shared_junction_verts[key] = vid
            return vid, None
        return builder.vertex(point), None

    for e_idx in ordered_edges:
        r1 = trimmed_r1_3d[e_idx]
        r2 = trimmed_r2_3d[e_idx]
        c1 = np.asarray(r1.control_points, dtype=np.float64)
        c2 = np.asarray(r2.control_points, dtype=np.float64)
        for side, pt0, pt1 in ((0, c1[0], c1[-1]), (1, c2[0], c2[-1])):
            v_a, err_a = alloc_ribbon_endpoint(e_idx, side, 0, pt0)
            if err_a is not None:
                return None, None, None, err_a
            v_b, err_b = alloc_ribbon_endpoint(e_idx, side, 1, pt1)
            if err_b is not None:
                return None, None, None, err_b
            rib_v_map[(e_idx, side, 0)] = v_a
            rib_v_map[(e_idx, side, 1)] = v_b

    # Step 3: Allocate shared rail edges for every blended edge
    rail_edge_id: dict[tuple[int, int], int] = {}
    for e_idx in ordered_edges:
        rail_edge_id[(e_idx, 0)] = builder.edge(
            trimmed_r1_3d[e_idx],
            0.0,
            1.0,
            rib_v_map[(e_idx, 0, 0)],
            rib_v_map[(e_idx, 0, 1)],
        )
        rail_edge_id[(e_idx, 1)] = builder.edge(
            trimmed_r2_3d[e_idx],
            0.0,
            1.0,
            rib_v_map[(e_idx, 1, 0)],
            rib_v_map[(e_idx, 1, 1)],
        )

    # Step 4: Allocate ribbon end cross-section edges & corner cap edges/patches!
    ribbon_end_edges: dict[
        tuple[int, int], tuple[tuple[int, int, float, float], ...]
    ] = {}
    face_corner_segments: dict[
        tuple[int, int], tuple[tuple[int, int, BSplineCurve, float, float], ...]
    ] = {}
    smooth_end_edge: dict[int, tuple[int, int, int]] = {}  # vertex -> (edge_id, v_a, v_b)
    corner_patch_face_indices: dict[int, list[int]] = {}
    cap_faces_to_add: list[
        tuple[int, AbstractSurfacePatch, np.ndarray, int, str, list[list[int]]]
    ] = []

    # 4a: Process every corner vertex first using explicit topological corner_vs lookup!
    for v_idx in sorted(corners):
        cc = corners[v_idx]
        corner_patch_face_indices[v_idx] = []
        n_c = len(cc.ccw_edges)
        cap = cc.cap_result
        if cap is None:
            return None, None, None, f"Missing corner cap result at vertex {v_idx}."
        coeffs = np.asarray(cap.coefficients, dtype=np.float64)
        m_sides = coeffs.shape[0]
        has_setbacks = len(cc.setback_curves_uv) == n_c
        knots_5 = np.asarray((0.0,) * 6 + (1.0,) * 6, dtype=np.float64)
        ones_6 = np.ones((6,), dtype=np.float64)
        v_center = builder.vertex(coeffs[0, 0, 0])
        mid_vs = [builder.vertex(coeffs[s, 0, 5]) for s in range(m_sides)]
        corner_vs: list[int] = []
        if has_setbacks:
            for k, e_idx in enumerate(cc.ccw_edges):
                td = traced[e_idx]
                end_i = 0 if cc.edge_away_from_v[k] else 1
                f_before = cc.ccw_faces[(k - 1) % n_c]
                side_before = 0 if td.f_left == f_before else 1
                side_after = 1 - side_before
                v_c0 = rib_v_map[(e_idx, side_before, end_i)]
                v_c1 = rib_v_map[(e_idx, side_after, end_i)]
                for s_slot, v_cand in ((2 * k, v_c0), (2 * k + 1, v_c1)):
                    gap_c = float(
                        np.linalg.norm(builder.vertices[v_cand] - coeffs[s_slot, 5, 5])
                    )
                    if gap_c > policy.position_tolerance:
                        return (
                            None,
                            None,
                            None,
                            f"Corner cap vertex gap {gap_c:.3e} at vertex {v_idx} "
                            f"exceeds position_tolerance={policy.position_tolerance:.3e}.",
                        )
                    junction_gap_bound = max(junction_gap_bound, gap_c)
                    corner_vs.append(v_cand)
        else:
            for k, e_idx in enumerate(cc.ccw_edges):
                td = traced[e_idx]
                end_i = 0 if cc.edge_away_from_v[k] else 1
                f_before = cc.ccw_faces[(k - 1) % n_c]
                side_before = 0 if td.f_left == f_before else 1
                v_cand = rib_v_map[(e_idx, side_before, end_i)]
                gap_c = float(np.linalg.norm(builder.vertices[v_cand] - coeffs[k, 5, 5]))
                if gap_c > policy.position_tolerance:
                    return (
                        None,
                        None,
                        None,
                        f"Spherical corner cap vertex gap {gap_c:.3e} at vertex {v_idx} "
                        f"exceeds position_tolerance={policy.position_tolerance:.3e}.",
                    )
                junction_gap_bound = max(junction_gap_bound, gap_c)
                corner_vs.append(v_cand)

        spoke_edges: list[int] = []
        for s in range(m_sides):
            sp_crv = BSplineCurve(coeffs[s, 0, :, :], ones_6, knots_5, 5)
            spoke_edges.append(builder.edge(sp_crv, 0.0, 1.0, v_center, mid_vs[s]))

        first_halves: list[int] = []
        second_halves: list[int] = []
        for s in range(m_sides):
            sp1 = (s + 1) % m_sides
            c_first = BSplineCurve(coeffs[s, ::-1, 5, :], ones_6, knots_5, 5)
            c_second = BSplineCurve(coeffs[sp1, 5, :, :], ones_6, knots_5, 5)
            first_halves.append(builder.edge(c_first, 0.0, 1.0, corner_vs[s], mid_vs[s]))
            second_halves.append(
                builder.edge(c_second, 0.0, 1.0, mid_vs[s], corner_vs[sp1])
            )

        for s in range(m_sides):
            sm1 = (s - 1) % m_sides
            ce0 = builder.coedge(spoke_edges[sm1], 1, LineCurve((0.0, 0.0), (1.0, 0.0)))
            ce1 = builder.coedge(second_halves[sm1], 1, LineCurve((1.0, 0.0), (0.0, 1.0)))
            ce2 = builder.coedge(first_halves[s], 1, LineCurve((1.0, 1.0), (-1.0, 0.0)))
            ce3 = builder.coedge(spoke_edges[s], -1, LineCurve((0.0, 0.0), (0.0, 1.0)))
            tag_prefix = "corner:sphere" if not has_setbacks else "corner:cap"
            cap_faces_to_add.append(
                (
                    v_idx,
                    cap.patches[s],
                    np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64),
                    1,
                    f"{tag_prefix}:{v_idx}:{s}",
                    [[ce0, ce1, ce2, ce3]],
                )
            )

        for k, e_idx in enumerate(cc.ccw_edges):
            s_rib = 2 * k if has_setbacks else k
            end_i = 0 if cc.edge_away_from_v[k] else 1
            f_before = cc.ccw_faces[(k - 1) % n_c]
            td = traced[e_idx]
            if td.f_left == f_before:
                ribbon_end_edges[(e_idx, end_i)] = (
                    (first_halves[s_rib], 1, 0.0, 1.0),
                    (second_halves[s_rib], 1, 0.0, 1.0),
                )
            else:
                ribbon_end_edges[(e_idx, end_i)] = (
                    (second_halves[s_rib], -1, 0.0, 1.0),
                    (first_halves[s_rib], -1, 0.0, 1.0),
                )

            if has_setbacks:
                s_face = 2 * k + 1
                g_uv_full = cc.setback_curves_uv[k]
                uv_left_ctrl, uv_right_ctrl = _split_bezier_half(
                    np.asarray(g_uv_full.control_points, dtype=np.float64)
                )
                knots_3 = np.asarray(
                    (0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0), dtype=np.float64
                )
                ones_4 = np.ones((4,), dtype=np.float64)
                pc_first = BSplineCurve(uv_left_ctrl, ones_4, knots_3, 3)
                pc_second = BSplineCurve(uv_right_ctrl, ones_4, knots_3, 3)
                face_corner_segments[(v_idx, cc.ccw_faces[k])] = (
                    (second_halves[s_face], -1, pc_second, 0.0, 1.0),
                    (first_halves[s_face], -1, pc_first, 0.0, 1.0),
                )

    # 4b: Allocate end cross-section edges for free ends & smooth G1 junctions!
    for e_idx in ordered_edges:
        td = traced[e_idx]
        rib = trimmed_ribbons[e_idx]
        u_knots = np.asarray(rib.u_knots, dtype=np.float64)
        for end_i, v_end_src in ((0, td.v_start), (1, td.v_end)):
            if (e_idx, end_i) in ribbon_end_edges:
                continue
            va = rib_v_map[(e_idx, 0, end_i)]
            vb = rib_v_map[(e_idx, 1, end_i)]
            if v_end_src in smooth_end_edge:
                shared_e, sva, svb = smooth_end_edge[v_end_src]
                if va == sva and vb == svb:
                    s_dir = 1
                elif va == svb and vb == sva:
                    s_dir = -1
                else:
                    return (
                        None,
                        None,
                        None,
                        f"Smooth G1 junction cross-section endpoints failed to match at vertex {v_end_src}.",
                    )
                ribbon_end_edges[(e_idx, end_i)] = ((shared_e, s_dir, 0.0, 1.0),)
                continue
            col = 0 if end_i == 0 else -1
            end_crv = BSplineCurve(
                np.asarray(rib.control_points[:, col, :], dtype=np.float64),
                np.asarray(rib.weights[:, col], dtype=np.float64),
                u_knots,
                rib.u_degree,
            )
            e_new = builder.edge(end_crv, 0.0, 1.0, va, vb)
            ribbon_end_edges[(e_idx, end_i)] = ((e_new, 1, 0.0, 1.0),)
            inc_blended = [
                other
                for other in ordered_edges
                if other != e_idx
                and (
                    traced[other].v_start == v_end_src or traced[other].v_end == v_end_src
                )
            ]
            if inc_blended:
                smooth_end_edge[v_end_src] = (e_new, va, vb)

    # Step 5: Allocate all unblended source edges (shortened where an endpoint was blended!)
    def resolve_unblended_endpoint(
        u_edge: int, v_src: int, u_faces: tuple[int, ...]
    ) -> int:
        del u_edge
        if v_src not in touched_vertices:
            return src_v_map[v_src]
        for b_edge in ordered_edges:
            td = traced[b_edge]
            if td.v_start != v_src and td.v_end != v_src:
                continue
            end_i = 0 if td.v_start == v_src else 1
            if td.f_left in u_faces:
                return rib_v_map[(b_edge, 0, end_i)]
            if td.f_right in u_faces:
                return rib_v_map[(b_edge, 1, end_i)]
        return src_v_map.get(v_src, -1)

    unblended_edge_map: dict[int, tuple[int, int, int, AbstractCurve, float, float]] = {}
    for e_idx in range(g.topology.num_edges):
        if e_idx in traced or g.edge_curves[e_idx] < 0:
            continue
        v0, v1 = g.edge_vertices[e_idx]
        u_faces = model.topology.edge_faces[e_idx]
        nv0 = resolve_unblended_endpoint(e_idx, v0, u_faces)
        nv1 = resolve_unblended_endpoint(e_idx, v1, u_faces)
        if nv0 < 0 or nv1 < 0:
            return (
                None,
                None,
                None,
                f"Unblended edge {e_idx} meets blended vertex ({v0}, {v1}) with no shared support face.",
            )
        t0, t1 = (float(v) for v in np.asarray(g.edge_ranges[e_idx], dtype=np.float64))
        src_crv = g.curves[g.edge_curves[e_idx]]
        if v0 not in touched_vertices and v1 not in touched_vertices:
            new_e = builder.edge(src_crv, t0, t1, nv0, nv1)
            unblended_edge_map[e_idx] = (new_e, nv0, nv1, src_crv, t0, t1)
        else:
            p0 = builder.vertices[nv0]
            p1 = builder.vertices[nv1]
            # Detect edge collapse / inversion when overlapping blends pass through each other!
            if nv0 == nv1:
                return (
                    None,
                    None,
                    None,
                    f"Overlapping blends collapsed unblended edge {e_idx} to a single vertex.",
                )
            if isinstance(src_crv, (LineCurve, ExactLineCurve)):
                orig_p0 = np.asarray(g.vertex_points[v0], dtype=np.float64)
                orig_p1 = np.asarray(g.vertex_points[v1], dtype=np.float64)
                orig_vec = orig_p1 - orig_p0
                orig_len2 = float(np.dot(orig_vec, orig_vec))
                new_vec = p1 - p0
                if float(np.dot(new_vec, orig_vec)) <= 1.0e-12 * max(1.0e-12, orig_len2):
                    return (
                        None,
                        None,
                        None,
                        f"Overlapping blends collapsed or inverted unblended edge {e_idx}.",
                    )
            tr_crv, nt0, nt1 = _trim_unblended_curve(
                src_crv,
                t0,
                t1,
                p0,
                p1,
                exact_start=builder.vertex_exact_points[nv0],
                exact_end=builder.vertex_exact_points[nv1],
            )
            if nt1 <= nt0 + 1.0e-12:
                return (
                    None,
                    None,
                    None,
                    f"Overlapping blends exhausted parametric span of unblended edge {e_idx}.",
                )
            new_e = builder.edge(tr_crv, nt0, nt1, nv0, nv1)
            unblended_edge_map[e_idx] = (new_e, nv0, nv1, tr_crv, nt0, nt1)

    # Step 6: Rebuild every source face (untouched, trimmed support, or free-end face)!
    source_to_ref_face = [-1] * len(model.patches)
    extra_pos_bound = junction_gap_bound
    extra_ang_bound = 0.0
    coons_jac_lbs: list[float] = []
    coons_face_specs: list[_CoonsFaceSpec] = []
    synthesized_patches: list[BSplineSurfacePatch] = []
    end_edge_used_count: dict[tuple[int, int], int] = {}

    for f_idx, src_patch in enumerate(model.patches):
        f_orient = int(orient[f_idx])
        src_loops = g.face_loops[f_idx]
        face_edges_set = set(model.topology.face_edges[f_idx])
        face_verts = {v for e in face_edges_set for v in g.edge_vertices[e]}
        if not (
            face_edges_set.intersection(traced)
            or face_verts.intersection(touched_vertices)
        ):
            new_loops: list[list[int]] = []
            for loop in src_loops:
                ce_list: list[int] = []
                for ce in loop:
                    e_old = g.coedge_edges[ce]
                    e_new = unblended_edge_map[e_old][0]
                    ce_list.append(
                        builder.coedge(e_new, int(g.coedge_senses[ce]), g.pcurves[ce])
                    )
                new_loops.append(ce_list)
            source_to_ref_face[f_idx] = builder.face(
                src_patch,
                np.asarray(model.parameter_bounds[f_idx], dtype=np.float64),
                f_orient,
                model.physical_tags[f_idx],
                new_loops,
            )
            continue

        rebuilt_outward_loops: list[
            list[tuple[int, int, AbstractCurve, float, float]]
        ] = []
        rebuilt_side_origins: list[
            list[tuple[Literal["rail", "unblended", "corner"], int, int, int]]
        ] = []
        for loop in src_loops:
            ordered = loop if f_orient > 0 else tuple(reversed(loop))
            outward_items: list[tuple[int, int, AbstractCurve, float, float]] = []
            origin_items: list[
                tuple[Literal["rail", "unblended", "corner"], int, int, int]
            ] = []
            dir_edges: list[tuple[int, int, int, int, int]] = []
            for ce in ordered:
                e_old = g.coedge_edges[ce]
                eff = int(g.coedge_senses[ce]) * f_orient
                v0, v1 = g.edge_vertices[e_old]
                dir_edges.append(
                    (e_old, eff, v0, v1, ce) if eff > 0 else (e_old, eff, v1, v0, ce)
                )
            for pos, (e_old, eff, v_from, v_to, old_ce) in enumerate(dir_edges):
                e_prev = dir_edges[pos - 1][0]
                if v_from in corners and (v_from, f_idx) in face_corner_segments:
                    for c_eid, c_sense, c_pc, ct0, ct1 in face_corner_segments[
                        (v_from, f_idx)
                    ]:
                        outward_items.append((c_eid, c_sense, c_pc, ct0, ct1))
                        origin_items.append(("corner", v_from, -1, -1))
                elif (
                    v_from in touched_vertices
                    and e_prev not in traced
                    and e_old not in traced
                ):
                    b_edge = next(
                        (
                            be
                            for be in ordered_edges
                            if (
                                traced[be].v_start == v_from or traced[be].v_end == v_from
                            )
                            and traced[be].f_left != f_idx
                            and traced[be].f_right != f_idx
                        ),
                        None,
                    )
                    if b_edge is not None:
                        td_b = traced[b_edge]
                        end_i = 0 if td_b.v_start == v_from else 1
                        prev_end_v = resolve_unblended_endpoint(
                            e_prev, v_from, model.topology.edge_faces[e_prev]
                        )
                        next_start_v = resolve_unblended_endpoint(
                            e_old, v_from, model.topology.edge_faces[e_old]
                        )
                        if prev_end_v != next_start_v:
                            end_edge_used_count[(b_edge, end_i)] = (
                                end_edge_used_count.get((b_edge, end_i), 0) + 1
                            )
                            if end_edge_used_count[(b_edge, end_i)] > 1:
                                return (
                                    None,
                                    None,
                                    None,
                                    f"Ribbon end cross-section at vertex {v_from} meets multiple end faces.",
                                )
                            segs = ribbon_end_edges[(b_edge, end_i)]
                            va_seg = rib_v_map[(b_edge, 0, end_i)]
                            forward = prev_end_v == va_seg
                            seq = segs if forward else tuple(reversed(segs))
                            for se_id, se_s, st0, st1 in seq:
                                use_s = se_s if forward else -se_s
                                se_crv = builder.curves[builder.edge_curves[se_id]]
                                if isinstance(src_patch, PlanePatch):
                                    pc = _project_curve_to_plane(
                                        se_crv, st0, st1, src_patch
                                    )
                                else:
                                    ts_s = np.linspace(st0, st1, 13, dtype=np.float64)
                                    box_f = np.asarray(
                                        model.parameter_bounds[f_idx], dtype=np.float64
                                    )
                                    uvs_s = np.stack(
                                        [
                                            _project_point_to_patch(
                                                src_patch,
                                                np.asarray(
                                                    se_crv.evaluate(
                                                        jnp.asarray(
                                                            float(t), dtype=jnp.float64
                                                        )
                                                    ),
                                                    dtype=np.float64,
                                                ),
                                                box_f,
                                            )
                                            for t in ts_s
                                        ],
                                        axis=0,
                                    )
                                    c2, k2 = _fit_cubic_bspline_1d(ts_s, uvs_s)
                                    pc = BSplineCurve(
                                        c2,
                                        np.ones((c2.shape[0],), dtype=np.float64),
                                        k2,
                                        3,
                                    )
                                outward_items.append((se_id, use_s, pc, st0, st1))
                                origin_items.append(("corner", b_edge, end_i, -1))

                if e_old in traced:
                    td = traced[e_old]
                    side = 0 if td.f_left == f_idx else 1
                    r_eid = rail_edge_id[(e_old, side)]
                    r_pc = trimmed_r1_uv[e_old] if side == 0 else trimmed_r2_uv[e_old]
                    if isinstance(src_patch, PlanePatch):
                        r_pc = _project_curve_to_plane(
                            builder.curves[builder.edge_curves[r_eid]],
                            0.0,
                            1.0,
                            src_patch,
                        )
                    outward_items.append((r_eid, eff, r_pc, 0.0, 1.0))
                    origin_items.append(("rail", e_old, side, old_ce))
                else:
                    ne_id, _, _, ne_crv, nt0, nt1 = unblended_edge_map[e_old]
                    if isinstance(src_patch, PlanePatch):
                        pc = _project_curve_to_plane(ne_crv, nt0, nt1, src_patch)
                    else:
                        old_pc = g.pcurves[old_ce]
                        old_t0, old_t1 = (
                            float(v)
                            for v in np.asarray(g.edge_ranges[e_old], dtype=np.float64)
                        )
                        p_a = np.asarray(
                            ne_crv.evaluate(jnp.asarray(nt0, dtype=jnp.float64)),
                            dtype=np.float64,
                        )
                        p_b = np.asarray(
                            ne_crv.evaluate(jnp.asarray(nt1, dtype=jnp.float64)),
                            dtype=np.float64,
                        )
                        box_f = np.asarray(
                            model.parameter_bounds[f_idx], dtype=np.float64
                        )
                        h_a = np.asarray(
                            old_pc.evaluate(jnp.asarray(old_t0, dtype=jnp.float64)),
                            dtype=np.float64,
                        )
                        h_b = np.asarray(
                            old_pc.evaluate(jnp.asarray(old_t1, dtype=jnp.float64)),
                            dtype=np.float64,
                        )
                        uv_a = _project_point_to_patch(src_patch, p_a, box_f, h_a)
                        uv_b = _project_point_to_patch(src_patch, p_b, box_f, h_b)
                        if isinstance(old_pc, (LineCurve, ExactLineCurve)) and isinstance(
                            ne_crv, (LineCurve, ExactLineCurve)
                        ):
                            pc = LineCurve(uv_a, (uv_b - uv_a) / (nt1 - nt0))
                        else:
                            ts_u = np.linspace(nt0, nt1, 13, dtype=np.float64)
                            uvs_u = np.empty((13, 2), dtype=np.float64)
                            prev_h = uv_a
                            for k_u, tu in enumerate(ts_u):
                                pt_u = np.asarray(
                                    ne_crv.evaluate(
                                        jnp.asarray(float(tu), dtype=jnp.float64)
                                    ),
                                    dtype=jnp.float64,
                                )
                                prev_h = _project_point_to_patch(
                                    src_patch, pt_u, box_f, prev_h
                                )
                                uvs_u[k_u] = prev_h
                            uvs_u[0] = uv_a
                            uvs_u[-1] = uv_b
                            c2_u, k2_u = _fit_cubic_bspline_1d(ts_u, uvs_u)
                            pc = BSplineCurve(
                                c2_u, np.ones((c2_u.shape[0],), dtype=np.float64), k2_u, 3
                            )
                    outward_items.append((ne_id, eff, pc, nt0, nt1))
                    origin_items.append(("unblended", e_old, -1, old_ce))
            rebuilt_outward_loops.append(outward_items)
            rebuilt_side_origins.append(origin_items)

        needs_reparam = False
        if not isinstance(src_patch, PlanePatch):
            for oloop in rebuilt_outward_loops:
                for _, _, pc, _, _ in oloop:
                    if _curve_is_affine_2d(pc) is None:
                        needs_reparam = True
                        break
            if isinstance(src_patch, BSplineSurfacePatch) and needs_reparam:
                needs_reparam = True

        if (
            needs_reparam
            and len(rebuilt_outward_loops) == 1
            and len(rebuilt_outward_loops[0]) == 4
        ):
            oloop = rebuilt_outward_loops[0]
            oorig = rebuilt_side_origins[0]
            if f_orient > 0:
                uv_loop = oloop
                uv_orig = oorig
            else:
                uv_loop = [
                    (eid, -es, pc, t0_i, t1_i)
                    for eid, es, pc, t0_i, t1_i in reversed(oloop)
                ]
                uv_orig = list(reversed(oorig))
            s_eid, s_s, s_pc, s_t0, s_t1 = uv_loop[0]
            e_eid, e_s, e_pc, e_t0, e_t1 = uv_loop[1]
            n_eid, n_s, n_pc, n_t0, n_t1 = uv_loop[2]
            w_eid, w_s, w_pc, w_t0, w_t1 = uv_loop[3]

            def maybe_bspline_3d(eid: int, rev: bool) -> BSplineCurve | None:
                crv = builder.curves[builder.edge_curves[eid]]
                if not isinstance(crv, BSplineCurve):
                    return None
                return _reverse_bspline_curve(crv) if rev else crv

            coons_res = _coons_reparameterize_4sided_face(
                src_patch,
                f_orient,
                (
                    ((s_pc, s_t0, s_t1, s_s < 0),),
                    ((e_pc, e_t0, e_t1, e_s < 0),),
                    ((n_pc, n_t0, n_t1, n_s > 0),),
                    ((w_pc, w_t0, w_t1, w_s > 0),),
                ),
                (
                    maybe_bspline_3d(s_eid, s_s < 0),
                    maybe_bspline_3d(e_eid, e_s < 0),
                    maybe_bspline_3d(n_eid, n_s > 0),
                    maybe_bspline_3d(w_eid, w_s > 0),
                ),
                policy,
            )
            if coons_res is None:
                return (
                    None,
                    None,
                    None,
                    f"Coons reparameterization of trimmed curved face {f_idx} exceeded policy tolerances.",
                )
            fit_patch, fit_pos, fit_ang, fit_jac = coons_res
            extra_pos_bound = max(extra_pos_bound, fit_pos)
            extra_ang_bound = max(extra_ang_bound, fit_ang)
            coons_jac_lbs.append(fit_jac)
            p00_uv = _eval_pcurve_chain(((s_pc, s_t0, s_t1, s_s < 0),), 0.5)
            p11_uv = _eval_pcurve_chain(((n_pc, n_t0, n_t1, n_s > 0),), 0.5)
            mid_uv = 0.5 * (p00_uv + p11_uv)
            _, _, _, n_src = _surface_point_and_normal(src_patch, mid_uv)
            _, _, _, n_fit = _surface_point_and_normal(
                fit_patch, np.asarray((0.5, 0.5), dtype=np.float64)
            )
            fit_orient = 1 if float(np.dot(n_fit, float(f_orient) * n_src)) >= 0.0 else -1

            def unit_edge_pc(
                p_start: tuple[float, float],
                p_end: tuple[float, float],
                t_a: float,
                t_b: float,
                ce_sense: int,
            ) -> LineCurve:
                u0, u1 = (p_start, p_end) if ce_sense > 0 else (p_end, p_start)
                d = (u1[0] - u0[0], u1[1] - u0[1])
                span = t_b - t_a
                slope = (d[0] / span, d[1] / span)
                orig = (u0[0] - t_a * slope[0], u0[1] - t_a * slope[1])
                return LineCurve(orig, slope)

            s_flipped_coons = fit_orient != f_orient
            if not s_flipped_coons:
                c_s = builder.coedge(
                    s_eid, s_s, unit_edge_pc((0.0, 0.0), (1.0, 0.0), s_t0, s_t1, s_s)
                )
                c_e = builder.coedge(
                    e_eid, e_s, unit_edge_pc((1.0, 0.0), (1.0, 1.0), e_t0, e_t1, e_s)
                )
                c_n = builder.coedge(
                    n_eid, n_s, unit_edge_pc((1.0, 1.0), (0.0, 1.0), n_t0, n_t1, n_s)
                )
                c_w = builder.coedge(
                    w_eid, w_s, unit_edge_pc((0.0, 1.0), (0.0, 0.0), w_t0, w_t1, w_s)
                )
                ref_f_id = builder.face(
                    fit_patch,
                    np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64),
                    fit_orient,
                    model.physical_tags[f_idx],
                    [[c_s, c_e, c_n, c_w]],
                )
                synthesized_patches.append(fit_patch)
            else:
                fit_flip = BSplineSurfacePatch(
                    np.asarray(fit_patch.control_points, dtype=np.float64)[::-1],
                    np.asarray(fit_patch.weights, dtype=np.float64)[::-1],
                    1.0 - np.asarray(fit_patch.u_knots, dtype=np.float64)[::-1],
                    np.asarray(fit_patch.v_knots, dtype=np.float64),
                    fit_patch.u_degree,
                    fit_patch.v_degree,
                )
                c_s = builder.coedge(
                    s_eid, -s_s, unit_edge_pc((0.0, 0.0), (1.0, 0.0), s_t0, s_t1, -s_s)
                )
                c_w = builder.coedge(
                    w_eid, -w_s, unit_edge_pc((1.0, 0.0), (1.0, 1.0), w_t0, w_t1, -w_s)
                )
                c_n = builder.coedge(
                    n_eid, -n_s, unit_edge_pc((1.0, 1.0), (0.0, 1.0), n_t0, n_t1, -n_s)
                )
                c_e = builder.coedge(
                    e_eid, -e_s, unit_edge_pc((0.0, 1.0), (0.0, 0.0), e_t0, e_t1, -e_s)
                )
                ref_f_id = builder.face(
                    fit_flip,
                    np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64),
                    -fit_orient,
                    model.physical_tags[f_idx],
                    [[c_s, c_w, c_n, c_e]],
                )
                synthesized_patches.append(fit_flip)
            source_to_ref_face[f_idx] = ref_f_id
            # Record Coons realization spec when all 4 sides are rail/unblended
            if all(orig[0] in ("rail", "unblended") for orig in uv_orig):
                side_revs = (s_s < 0, e_s < 0, n_s > 0, w_s > 0)
                side_eids = (s_eid, e_eid, n_eid, w_eid)
                side_pcs = (s_pc, e_pc, n_pc, w_pc)
                side_ts = ((s_t0, s_t1), (e_t0, e_t1), (n_t0, n_t1), (w_t0, w_t1))
                side_specs = tuple(
                    _CoonsSideSpec(
                        kind="rail" if uv_orig[k][0] == "rail" else "unblended",
                        edge_index=uv_orig[k][1],
                        rail_side=uv_orig[k][2],
                        src_coedge=uv_orig[k][3],
                        reversed_along_side=side_revs[k],
                        ref_pcurve=side_pcs[k],
                        ref_t0=side_ts[k][0],
                        ref_t1=side_ts[k][1],
                        pin_3d_bspline=isinstance(
                            builder.curves[builder.edge_curves[side_eids[k]]],
                            BSplineCurve,
                        ),
                    )
                    for k in range(4)
                )
                coons_face_specs.append(
                    _CoonsFaceSpec(
                        src_face=f_idx,
                        ref_face=ref_f_id,
                        s_flipped=s_flipped_coons,
                        sides=(
                            side_specs[0],
                            side_specs[1],
                            side_specs[2],
                            side_specs[3],
                        ),
                    )
                )
            continue

        # Emit face directly on src_patch (PlanePatch or affine-trimmed patch)!
        uv_loops_coedges: list[list[int]] = []
        uv_samples: list[np.ndarray] = []
        plane_vertex_uv: dict[int, np.ndarray] = {}
        if isinstance(src_patch, PlanePatch):
            for oloop in rebuilt_outward_loops:
                for eid, _, _, t0_i, t1_i in oloop:
                    ev0, ev1 = builder.edge_vertices[eid]
                    e_crv = builder.curves[builder.edge_curves[eid]]
                    if isinstance(e_crv, CircleCurve):
                        circ_pc = _project_curve_to_plane(e_crv, t0_i, t1_i, src_patch)
                        plane_vertex_uv[ev0] = np.asarray(
                            circ_pc.evaluate(jnp.asarray(t0_i, dtype=jnp.float64)),
                            dtype=np.float64,
                        )
                        plane_vertex_uv[ev1] = np.asarray(
                            circ_pc.evaluate(jnp.asarray(t1_i, dtype=jnp.float64)),
                            dtype=np.float64,
                        )
                    else:
                        if ev0 not in plane_vertex_uv:
                            plane_vertex_uv[ev0] = _plane_uv(
                                src_patch, builder.vertices[ev0]
                            )
                        if ev1 not in plane_vertex_uv:
                            plane_vertex_uv[ev1] = _plane_uv(
                                src_patch, builder.vertices[ev1]
                            )

        src_box = np.asarray(model.parameter_bounds[f_idx], dtype=np.float64)
        curved_vertex_uv: dict[int, np.ndarray] = {}
        if not isinstance(src_patch, PlanePatch):
            for oloop in rebuilt_outward_loops:
                for eid, _, pc, t0_i, t1_i in oloop:
                    ev0, ev1 = builder.edge_vertices[eid]
                    if ev0 not in curved_vertex_uv:
                        u0_v = np.asarray(
                            pc.evaluate(jnp.asarray(t0_i, dtype=jnp.float64)),
                            dtype=np.float64,
                        )
                        curved_vertex_uv[ev0] = np.clip(u0_v, src_box[0], src_box[1])
                    if ev1 not in curved_vertex_uv:
                        u1_v = np.asarray(
                            pc.evaluate(jnp.asarray(t1_i, dtype=jnp.float64)),
                            dtype=np.float64,
                        )
                        curved_vertex_uv[ev1] = np.clip(u1_v, src_box[0], src_box[1])

        for loop_idx, oloop in enumerate(rebuilt_outward_loops):
            uv_seq = (
                oloop
                if f_orient > 0
                else [
                    (eid, -es, pc, t0_i, t1_i)
                    for eid, es, pc, t0_i, t1_i in reversed(oloop)
                ]
            )
            resolved_uv_seq: list[tuple[int, int, AbstractCurve, float, float]] = []
            ce_list = []
            for eid, ce_sense, pc, t0_i, t1_i in uv_seq:
                if isinstance(src_patch, PlanePatch):
                    ev0, ev1 = builder.edge_vertices[eid]
                    e_crv = builder.curves[builder.edge_curves[eid]]
                    use_pc = _project_curve_to_plane(
                        e_crv,
                        t0_i,
                        t1_i,
                        src_patch,
                        uv_start=plane_vertex_uv[ev0],
                        uv_end=plane_vertex_uv[ev1],
                    )
                else:
                    ev0, ev1 = builder.edge_vertices[eid]
                    uv0_c = curved_vertex_uv[ev0]
                    uv1_c = curved_vertex_uv[ev1]
                    affine_pc = _curve_is_affine_2d(pc)
                    if affine_pc is not None:
                        if t0_i == 0.0 and t1_i == 1.0:
                            use_pc = BSplineCurve(
                                np.stack((uv0_c, uv1_c), axis=0),
                                np.ones((2,), dtype=np.float64),
                                np.asarray((0.0, 0.0, 1.0, 1.0), dtype=np.float64),
                                1,
                            )
                        else:
                            span_c = t1_i - t0_i
                            sl_c = (uv1_c - uv0_c) / span_c
                            use_pc = LineCurve(uv0_c - t0_i * sl_c, sl_c)
                    elif isinstance(pc, BSplineCurve):
                        c_pts = np.asarray(pc.control_points, dtype=np.float64).copy()
                        w_pts = np.asarray(pc.weights, dtype=np.float64).copy()
                        kn_pts = np.asarray(pc.knots, dtype=np.float64).copy()
                        c_pts[0] = uv0_c
                        c_pts[-1] = uv1_c
                        for _ in range(4):
                            if np.all(c_pts >= src_box[0] - 1.0e-12) and np.all(
                                c_pts <= src_box[1] + 1.0e-12
                            ):
                                break
                            cw = np.concatenate(
                                (c_pts * w_pts[:, None], w_pts[:, None]), axis=-1
                            )
                            uniq = sorted(set(float(k) for k in kn_pts))
                            mids = [
                                0.5 * (uniq[i] + uniq[i + 1])
                                for i in range(len(uniq) - 1)
                            ]
                            for mk in mids:
                                cw, kn_pts = _insert_knot_1d(cw, kn_pts, pc.degree, mk)
                            w_pts = cw[:, -1]
                            c_pts = cw[:, :-1] / w_pts[:, None]
                        c_pts = np.clip(c_pts, src_box[0], src_box[1])
                        c_pts[0] = uv0_c
                        c_pts[-1] = uv1_c
                        use_pc = BSplineCurve(c_pts, w_pts, kn_pts, pc.degree)
                    else:
                        use_pc = pc
                resolved_uv_seq.append((eid, ce_sense, use_pc, t0_i, t1_i))
                ce_list.append(builder.coedge(eid, ce_sense, use_pc))
                ts_b = np.linspace(t0_i, t1_i, 9, dtype=np.float64)
                uv_samples.append(
                    np.asarray(
                        use_pc.evaluate(jnp.asarray(ts_b, dtype=jnp.float64)),
                        dtype=np.float64,
                    )
                )
                if isinstance(use_pc, BSplineCurve):
                    uv_samples.append(np.asarray(use_pc.control_points, dtype=np.float64))
            # Check outer loop (loop_idx == 0) for inversion / self-intersection!
            if loop_idx == 0:
                loop_err = _validate_2d_uv_loop_non_self_intersecting(resolved_uv_seq)
                if loop_err is not None:
                    return (
                        None,
                        None,
                        None,
                        f"Trimmed face {f_idx} failed UV loop validity: {loop_err}",
                    )
            uv_loops_coedges.append(ce_list)
        all_uv = np.concatenate(uv_samples, axis=0)
        if isinstance(src_patch, PlanePatch):
            box_lo = all_uv.min(axis=0) - 1.0e-6
            box_hi = all_uv.max(axis=0) + 1.0e-6
        else:
            box_lo = src_box[0]
            box_hi = src_box[1]
        source_to_ref_face[f_idx] = builder.face(
            src_patch,
            np.stack((box_lo, box_hi), axis=0),
            f_orient,
            model.physical_tags[f_idx],
            uv_loops_coedges,
        )

    # Step 7: Add all rolling-ball ribbon faces!
    edge_ribbon_faces: dict[int, int] = {}
    for e_idx in ordered_edges:
        td = traced[e_idx]
        rib = trimmed_ribbons[e_idx]
        _, _, _, n_rib = _surface_point_and_normal(
            rib, np.asarray((0.0, 0.5), dtype=np.float64)
        )
        uv_l = np.asarray(
            trimmed_r1_uv[e_idx].evaluate(jnp.asarray(0.5, dtype=jnp.float64)),
            dtype=np.float64,
        )
        _, _, _, n_l_raw = _surface_point_and_normal(model.patches[td.f_left], uv_l)
        n_l_out = float(orient[td.f_left]) * n_l_raw
        # On a canonical (f_left, f_right) ribbon, R_u x R_v MUST align with n_l_out (+1);
        # flipping u alone cannot fix an inverted ribbon without creating same-sense rail edges!
        if float(np.dot(n_rib, n_l_out)) <= 0.0:
            return (
                None,
                None,
                None,
                f"Traced blend ribbon for edge {e_idx} has inverted surface orientation "
                f"relative to support face {td.f_left}.",
            )
        r_orient = 1
        td.ribbon_orient = 1
        synthesized_patches.append(rib)

        ce_loop: list[int] = []
        start_segs = ribbon_end_edges[(e_idx, 0)]
        end_segs = ribbon_end_edges[(e_idx, 1)]
        # v=0: u goes 0 -> 1 (from rail1 to rail2)
        n_st = len(start_segs)
        for idx_s, (se_id, se_s, st0, st1) in enumerate(start_segs):
            u_a = idx_s / n_st
            u_b = (idx_s + 1) / n_st
            u0_p, u1_p = (u_a, u_b) if se_s > 0 else (u_b, u_a)
            slope = (u1_p - u0_p) / (st1 - st0)
            orig = u0_p - st0 * slope
            ce_loop.append(
                builder.coedge(se_id, se_s, LineCurve((orig, 0.0), (slope, 0.0)))
            )
        # u=1: v goes 0 -> 1 (rail2, sense +1)
        ce_loop.append(
            builder.coedge(rail_edge_id[(e_idx, 1)], 1, LineCurve((1.0, 0.0), (0.0, 1.0)))
        )
        # v=1: u goes 1 -> 0 (from rail2 to rail1 -> reverse end_segs!)
        n_en = len(end_segs)
        for idx_s in range(n_en - 1, -1, -1):
            se_id, se_s, st0, st1 = end_segs[idx_s]
            u_a = (idx_s + 1) / n_en
            u_b = idx_s / n_en
            use_s = -se_s
            u0_p, u1_p = (u_a, u_b) if use_s > 0 else (u_b, u_a)
            slope = (u1_p - u0_p) / (st1 - st0)
            orig = u0_p - st0 * slope
            ce_loop.append(
                builder.coedge(se_id, use_s, LineCurve((orig, 1.0), (slope, 0.0)))
            )
        # u=0: v goes 1 -> 0 (rail1, sense -1)
        ce_loop.append(
            builder.coedge(
                rail_edge_id[(e_idx, 0)], -1, LineCurve((0.0, 0.0), (0.0, 1.0))
            )
        )

        edge_ribbon_faces[e_idx] = builder.face(
            rib,
            np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64),
            r_orient,
            f"blend:edge:{e_idx}",
            [ce_loop],
        )

    # Step 8: Add all corner cap faces!
    for v_idx, c_patch, c_box, c_orient, c_tag, c_loops in cap_faces_to_add:
        f_new = builder.face(c_patch, c_box, c_orient, c_tag, c_loops)
        corner_patch_face_indices[v_idx].append(f_new)
        if isinstance(c_patch, BSplineSurfacePatch):
            synthesized_patches.append(c_patch)

    # Step 9: Certify exact edge-face gaps & assemble watertight BRepModel!
    prov_geom, prov_patches, prov_bounds, _, _, _ = builder.geometry(
        solid=True, assembly_graph=g.assembly_graph
    )
    try:
        face_gaps = _certify_edge_face_gap_bounds(
            prov_geom,
            prov_patches,
            parameter_bounds=prov_bounds,
            exact_unsupported=True,
            certified_degenerate_coedges=True,
        )
    except ValueError as err:
        return (
            None,
            None,
            None,
            f"Rolling-ball solid face-gap certification failed: {err}",
        )
    if face_gaps is None:
        return (
            None,
            None,
            None,
            "Rolling-ball solid lacks replayable exact face-gap proof.",
        )

    max_face_gap = max(face_gaps) if face_gaps else 0.0
    max_vertex_gap = (
        max(max(pair) for pair in prov_geom.edge_vertex_gap_bounds)
        if prov_geom.edge_vertex_gap_bounds is not None
        else 0.0
    )

    pos_bound = max(
        [extra_pos_bound, max_face_gap, max_vertex_gap]
        + [td.pos_bound for td in traced.values()]
        + [
            cc.cap_result.position_gap_bound + cc.sphere_radial_bound
            for cc in corners.values()
            if cc.cap_result is not None
        ]
    )
    ang_bound = max(
        [extra_ang_bound]
        + [td.g1_bound for td in traced.values()]
        + [
            cc.cap_result.g1_angle_bound
            for cc in corners.values()
            if cc.cap_result is not None
        ]
    )
    # Do NOT drop None G2 bounds: solid has a certified G2 bound only if EVERY ribbon & cap has one!
    all_curv: list[float | None] = [td.g2_bound for td in traced.values()] + [
        cc.cap_result.curvature_bound
        for cc in corners.values()
        if cc.cap_result is not None
    ]
    curv_bound: float | None = (
        None
        if (not all_curv or any(c is None for c in all_curv))
        else max(c for c in all_curv if c is not None)
    )
    jac_candidates = (
        [td.min_jac_lb for td in traced.values()]
        + [
            cc.cap_result.minimum_jacobian_lower_bound
            for cc in corners.values()
            if cc.cap_result is not None
        ]
        + coons_jac_lbs
    )
    min_jac = min(jac_candidates) if jac_candidates else 0.0

    # Honest non_self_intersection_certified: True ONLY if every ribbon is certified,
    # all ribbons are separated, NO uncertified corner caps exist, and NO Coons faces exist!
    all_ribbons_nsi = all(td.non_self_intersection_certified for td in traced.values())
    all_caps_nsi = all(
        cc.cap_result is not None
        and cc.cap_result.evidence.non_self_intersection_certified
        for cc in corners.values()
    )
    nsi_certified = bool(
        all_ribbons_nsi and ribbons_separated and all_caps_nsi and not coons_jac_lbs
    )

    pub_gaps = face_gaps if any(v > 0.0 for v in face_gaps) else None
    res_geom, res_patches, res_bounds, res_orients, res_tags, res_trims = (
        builder.geometry(
            solid=True,
            assembly_graph=g.assembly_graph,
            edge_face_gap_bounds=pub_gaps,
        )
    )
    rebuilt = assemble_brep_model(
        res_geom,
        res_patches,
        res_bounds,
        res_orients,
        res_tags,
        coordinate_contract=model.coordinate_contract,
        source_id=source_id,
        tessellation=tessellation,
        trim_domains=res_trims,
    )

    ev = CertifiedApproximationEvidence(
        status="certified"
        if (min_jac > 0.0 or not policy.require_regularity_proof)
        else "unresolved",
        operation="brep_rolling_ball_blend",
        source_revisions=(model.source_revision,),
        target_revision=rebuilt.source_revision,
        policy_id=policy.policy_id,
        position_bound=pos_bound,
        angular_bound=ang_bound,
        curvature_bound=curv_bound,
        minimum_jacobian_lower_bound=max(0.0, min_jac),
        regularity_certified=min_jac > 0.0,
        non_self_intersection_certified=nsi_certified,
        differentiable_fixed_topology=False,
        reason="",
    )
    policy_ok, policy_reason = _check_evidence_policy(ev, policy, synthesized_patches)
    if not policy_ok:
        failed = CertifiedApproximationEvidence(
            status="unresolved",
            operation="brep_rolling_ball_blend",
            source_revisions=(model.source_revision,),
            target_revision="",
            policy_id=policy.policy_id,
            position_bound=pos_bound,
            angular_bound=ang_bound,
            curvature_bound=curv_bound,
            minimum_jacobian_lower_bound=max(0.0, min_jac),
            regularity_certified=min_jac > 0.0,
            non_self_intersection_certified=False,
            differentiable_fixed_topology=False,
            reason=policy_reason,
        )
        return None, failed, None, failed.reason

    # Build realization spec for differentiable RollingBallBlendParameterMap!
    if any(len(cc.setback_curves_uv) == 0 for cc in corners.values()):
        return rebuilt, ev, None, ""
    first_td = traced[ordered_edges[0]]
    station_s_list: list[np.ndarray] = []
    station_q0_list: list[np.ndarray] = []
    for e_idx in ordered_edges:
        td = traced[e_idx]
        smp = td.native_samples
        if smp.size > 0:
            s_arr = np.asarray(smp["s"], dtype=np.float64)
            q_arr = np.concatenate(
                (
                    np.asarray(smp["uv1"], dtype=np.float64),
                    np.asarray(smp["uv2"], dtype=np.float64),
                ),
                axis=-1,
            )
        else:
            s_arr = np.linspace(0.0, 1.0, 17, dtype=np.float64)
            q_arr = np.zeros((17, 4), dtype=np.float64)
        station_s_list.append(s_arr)
        station_q0_list.append(q_arr)

    ordered_corners = tuple(sorted(corners))
    spec = _RollingBallRealizationSpec(
        source=model,
        reference=rebuilt,
        edge_indices=ordered_edges,
        edge_f_left=tuple(traced[e].f_left for e in ordered_edges),
        edge_f_right=tuple(traced[e].f_right for e in ordered_edges),
        edge_signs=tuple(
            (traced[e].sign_left, traced[e].sign_right) for e in ordered_edges
        ),
        edge_ribbon_faces=tuple(edge_ribbon_faces[e] for e in ordered_edges),
        edge_ribbon_orients=tuple(traced[e].ribbon_orient for e in ordered_edges),
        edge_u_flipped=tuple(False for _ in ordered_edges),
        edge_station_s=tuple(station_s_list),
        edge_station_q0=tuple(station_q0_list),
        edge_v_knots=tuple(
            np.asarray(trimmed_ribbons[e].v_knots, dtype=np.float64)
            for e in ordered_edges
        ),
        edge_trim_v=tuple(
            (traced[e].s_trim_start, traced[e].s_trim_end) for e in ordered_edges
        ),
        edge_quartic=tuple(traced[e].quartic_converted for e in ordered_edges),
        edge_end_trim_active=tuple(traced[e].end_trim_active for e in ordered_edges),
        edge_end_trim_pad=tuple(traced[e].end_trim_pad for e in ordered_edges),
        edge_end_trim_planes=tuple(traced[e].end_trim_planes for e in ordered_edges),
        edge_end_trim_guide=tuple(traced[e].end_trim_guide for e in ordered_edges),
        edge_end_trim_guide_range=tuple(
            traced[e].end_trim_guide_range for e in ordered_edges
        ),
        edge_end_trim_samples=tuple(traced[e].end_trim_samples for e in ordered_edges),
        profile=first_td.profile,
        radius_laws=tuple(traced[e].radius_law for e in ordered_edges),
        chamfer_d1=first_td.chamfer_d1,
        chamfer_d2=first_td.chamfer_d2,
        chamfer_angle=first_td.chamfer_angle,
        corner_strategy=corner_strategy,
        setback_scale=setback_scale,
        corner_vertices=ordered_corners,
        corner_ccw_edges=tuple(corners[v].ccw_edges for v in ordered_corners),
        corner_ccw_faces=tuple(corners[v].ccw_faces for v in ordered_corners),
        corner_edge_away=tuple(corners[v].edge_away_from_v for v in ordered_corners),
        corner_patch_faces=tuple(
            tuple(corner_patch_face_indices[v]) for v in ordered_corners
        ),
        corner_face_diverging=tuple(corners[v].face_diverging for v in ordered_corners),
        source_to_ref_face=tuple(source_to_ref_face),
        coons_faces=tuple(coons_face_specs),
    )
    return rebuilt, ev, spec, ""


# ---------------------------------------------------------------------------
# Public solid-level APIs
# ---------------------------------------------------------------------------


def _blend_refusal(
    model: BRepModel,
    edges: tuple[BRepEntityId, ...],
    status: BRepBlendStatus,
    reason: str,
    *,
    parameter: str,
    evidence: CertifiedApproximationEvidence | None = None,
) -> BRepBlendResult:
    from ._fillet import BRepBlendResult

    return BRepBlendResult(
        status=status,
        reason=reason,
        source_model_id=model.source_revision,
        source_edges=edges,
        model=None,
        g1_angle_bounds=jnp.empty((0, 2), dtype=jnp.float64),
        parameter_range=unknown_parameter_range(parameter, reason),
        approximation_evidence=evidence,
    )


def _normalize_per_edge_laws(
    edge_count: int,
    radius: SupportsFloat | Sequence[SupportsFloat] | None,
    radius_law: BlendRadiusLaw | None,
    edge_radii: Sequence[SupportsFloat] | None,
    edge_radius_laws: Sequence[BlendRadiusLaw] | None,
    profile: BlendProfileMode,
    /,
) -> tuple[BlendRadiusLaw | None, ...]:
    is_chamfer = profile in ("chamfer_two_distance", "chamfer_distance_angle")
    provided = sum(
        val is not None for val in (radius, radius_law, edge_radii, edge_radius_laws)
    )
    if is_chamfer:
        if provided > 0:
            raise ValueError(
                "Chamfer profiles do not accept radius, radius_law, edge_radii, or edge_radius_laws."
            )
        return (None,) * edge_count
    if provided == 0:
        raise ValueError("A positive radius or radius_law is required for fillet blends.")
    if provided > 1:
        raise ValueError(
            "Specify exactly one of radius, radius_law, edge_radii, or edge_radius_laws."
        )
    if edge_radius_laws is not None:
        laws = tuple(edge_radius_laws)
        if len(laws) != edge_count:
            raise ValueError("edge_radius_laws must match the number of selected edges.")
        if not all(isinstance(item, BlendRadiusLaw) for item in laws):
            raise TypeError("edge_radius_laws entries must be BlendRadiusLaw instances.")
        return laws
    if edge_radii is not None:
        vals: list[float] = []
        for r in edge_radii:
            if not _is_real_scalar(r):
                raise TypeError("edge_radii entries must be real scalars.")
            vals.append(positive_finite_float(float(r), "edge_radius"))
        if len(vals) != edge_count:
            raise ValueError("edge_radii must match the number of selected edges.")
        return tuple(BlendRadiusLaw.constant(r) for r in vals)
    if radius_law is not None:
        if not isinstance(radius_law, BlendRadiusLaw):
            raise TypeError("radius_law must be a BlendRadiusLaw.")
        return (radius_law,) * edge_count
    if _is_real_scalar(radius):
        r_val = positive_finite_float(float(radius), "radius")
        return (BlendRadiusLaw.constant(r_val),) * edge_count
    if isinstance(radius, Sequence) and not isinstance(radius, (str, bytes, bytearray)):
        seq_vals: list[float] = []
        for r in radius:
            if not _is_real_scalar(r):
                raise TypeError("radius sequence entries must be real scalars.")
            seq_vals.append(positive_finite_float(float(r), "radius"))
        if len(seq_vals) != edge_count:
            raise ValueError("Sequence radius must match the number of selected edges.")
        return tuple(BlendRadiusLaw.constant(r) for r in seq_vals)
    raise TypeError("radius must be a real number or sequence of real numbers.")


def _partition_variable_law_across_chains(
    model: BRepModel,
    edge_indices: tuple[int, ...],
    law: BlendRadiusLaw,
    tangent_tolerance: float,
    /,
) -> tuple[BlendRadiusLaw, ...] | None:
    """Partition one non-constant ``BlendRadiusLaw`` smoothly across connected G1 chains by arc length."""
    if law.kind == "constant" or len(edge_indices) <= 1:
        return (law,) * len(edge_indices)
    g = model.geometry
    edge_set = set(edge_indices)
    # Build smooth adjacency among selected edges
    smooth_adj: dict[int, list[tuple[int, int]]] = {e: [] for e in edge_indices}
    v_to_e: dict[int, list[int]] = {}
    for e_i in edge_indices:
        v0, v1 = g.edge_vertices[e_i]
        v_to_e.setdefault(v0, []).append(e_i)
        if v1 != v0:
            v_to_e.setdefault(v1, []).append(e_i)
    for v_i in sorted(v_to_e):
        inc = v_to_e[v_i]
        if len(inc) == 2 and _edges_are_g1_smooth_at_vertex(
            model, inc[0], inc[1], v_i, tangent_tolerance
        ):
            smooth_adj[inc[0]].append((inc[1], v_i))
            smooth_adj[inc[1]].append((inc[0], v_i))

    assigned: dict[int, BlendRadiusLaw] = {}
    visited: set[int] = set()
    for start_seed in edge_indices:
        if start_seed in visited:
            continue
        # Walk backwards from start_seed to find chain start (degree <= 1 endpoint) if open
        cur = start_seed
        comp_seen = {cur}
        queue = [cur]
        while queue:
            u = queue.pop(0)
            for nb, _ in smooth_adj[u]:
                if nb not in comp_seen and nb in edge_set:
                    comp_seen.add(nb)
                    queue.append(nb)
        endpoints = [e for e in comp_seen if len(smooth_adj[e]) <= 1]
        is_closed_chain = len(endpoints) == 0
        if is_closed_chain:
            r0_v = float(np.asarray(law.evaluate(0.0), dtype=np.float64))
            r1_v = float(np.asarray(law.evaluate(1.0), dtype=np.float64))
            if abs(r1_v - r0_v) > 1.0e-9:
                return None
            head = start_seed
        else:
            # Prefer start_seed if it is an endpoint, else smallest index endpoint
            head = start_seed if start_seed in endpoints else min(endpoints)

        # Traverse ordered chain as (edge_idx, forward_flag)
        ordered_chain: list[tuple[int, bool]] = []
        v0_h, v1_h = g.edge_vertices[head]
        if smooth_adj[head]:
            first_nb, shared_v = smooth_adj[head][0]
            fwd_h = shared_v == v1_h
            cur_v = shared_v
            ordered_chain.append((head, fwd_h))
            visited.add(head)
            prev_e = head
            nxt_e: int | None = first_nb
            while nxt_e is not None and nxt_e not in visited:
                nv0, nv1 = g.edge_vertices[nxt_e]
                fwd_n = nv0 == cur_v
                cur_v = nv1 if fwd_n else nv0
                ordered_chain.append((nxt_e, fwd_n))
                visited.add(nxt_e)
                cand_next = [
                    nb for nb, sv in smooth_adj[nxt_e] if nb != prev_e and sv == cur_v
                ]
                prev_e = nxt_e
                nxt_e = cand_next[0] if cand_next else None
        else:
            ordered_chain.append((head, True))
            visited.add(head)

        lengths = [
            max(
                1.0e-12,
                _edge_arc_length(
                    g.curves[g.edge_curves[e_i]],
                    float(np.asarray(g.edge_ranges[e_i, 0], dtype=np.float64)),
                    float(np.asarray(g.edge_ranges[e_i, 1], dtype=np.float64)),
                ),
            )
            for e_i, _ in ordered_chain
        ]
        total_len = sum(lengths)
        acc = 0.0
        for (e_i, fwd), seg_len in zip(ordered_chain, lengths, strict=True):
            s0 = acc / total_len
            acc += seg_len
            s1 = min(1.0, acc / total_len)
            sub_law = law.subinterval(s0, s1)
            assigned[e_i] = sub_law if fwd else sub_law.reversed()

    return tuple(assigned[e_i] for e_i in edge_indices)


def brep_rolling_ball_blend(
    model: BRepModel,
    edges: Sequence[BRepEntityId],
    radius: SupportsFloat | Sequence[SupportsFloat] | None = None,
    /,
    *,
    radius_law: BlendRadiusLaw | None = None,
    edge_radii: Sequence[SupportsFloat] | None = None,
    edge_radius_laws: Sequence[BlendRadiusLaw] | None = None,
    profile: BlendProfileMode = "circular_g1",
    chamfer_setbacks: tuple[float, float] | None = None,
    chamfer_angle: float | None = None,
    propagate_tangent_chain: bool = False,
    corner_strategy: CornerBlendStrategy = "setback_biquintic_g1",
    setback_scale: float = 1.0,
    tangent_tolerance: float = 1.0e-3,
    approximation_policy: CertifiedApproximationPolicy | None = None,
    tessellation: BRepTessellationPolicy | None = None,
    source_id: str = "native-rolling-ball-blend",
    include_parameter_range: bool = False,
) -> BRepBlendResult:
    """Build a certified Tier-2 rolling-ball fillet, G2 blend, or curved chamfer solid."""
    from ._fillet import BRepBlendResult

    parsed_profile = parse(profile, BlendProfileMode, "profile")
    parsed_corner = parse(corner_strategy, CornerBlendStrategy, "corner_strategy")
    if not isinstance(propagate_tangent_chain, bool):
        raise TypeError(
            "brep_rolling_ball_blend.propagate_tangent_chain must be a boolean."
        )
    if not isinstance(include_parameter_range, bool):
        raise TypeError(
            "brep_rolling_ball_blend.include_parameter_range must be a boolean."
        )
    setback_scale_ = positive_finite_float(setback_scale, "setback_scale")
    is_chamfer = parsed_profile in ("chamfer_two_distance", "chamfer_distance_angle")
    param_name = "setback_scale" if is_chamfer else "radius"

    edges_tuple = tuple(edges)
    if not edges_tuple or len(set(edges_tuple)) != len(edges_tuple):
        raise ValueError(
            "brep_rolling_ball_blend.edges must contain distinct nonempty source identities."
        )
    source_edges = model.edge_ids
    if any(eid not in source_edges for eid in edges_tuple):
        raise ValueError(
            "brep_rolling_ball_blend.edges must belong to the source model revision."
        )

    if approximation_policy is None:
        raise ValueError(
            "Rolling-ball, variable-radius, G2, chamfer, or corner blends require an "
            "explicit CertifiedApproximationPolicy(mode='certified_bounded')."
        )
    if not isinstance(approximation_policy, CertifiedApproximationPolicy):
        raise TypeError("approximation_policy must be a CertifiedApproximationPolicy.")
    if approximation_policy.mode != "certified_bounded":
        refusal_ev = CertifiedApproximationEvidence(
            status="refused",
            operation="brep_rolling_ball_blend",
            source_revisions=(model.source_revision,),
            target_revision="",
            policy_id=approximation_policy.policy_id,
            position_bound=0.0,
            angular_bound=0.0,
            regularity_certified=False,
            reason="Policy mode 'exact_only' refuses Tier-2 rolling-ball blend.",
        )
        return _blend_refusal(
            model,
            edges_tuple,
            "unsupported",
            refusal_ev.reason,
            parameter=param_name,
            evidence=refusal_ev,
        )

    # Validate chamfer inputs
    ch_d1 = 0.0
    ch_d2 = 0.0
    ch_ang = 0.0
    if parsed_profile == "chamfer_two_distance":
        if chamfer_setbacks is None or len(chamfer_setbacks) != 2:
            raise ValueError("chamfer_two_distance requires chamfer_setbacks=(d1, d2).")
        ch_d1 = positive_finite_float(chamfer_setbacks[0], "chamfer_d1")
        ch_d2 = positive_finite_float(chamfer_setbacks[1], "chamfer_d2")
    elif parsed_profile == "chamfer_distance_angle":
        if chamfer_setbacks is None or len(chamfer_setbacks) < 1:
            raise ValueError(
                "chamfer_distance_angle requires chamfer_setbacks=(d1, ...)."
            )
        if chamfer_angle is None:
            raise ValueError(
                "chamfer_distance_angle requires chamfer_angle in (0, pi/2)."
            )
        ch_d1 = positive_finite_float(chamfer_setbacks[0], "chamfer_d1")
        ch_ang = positive_finite_float(chamfer_angle, "chamfer_angle")
        if ch_ang >= 0.5 * math.pi - 1.0e-6:
            raise ValueError("chamfer_angle must lie strictly inside (0, pi/2).")

    is_seq_radius_in = isinstance(radius, Sequence) and not isinstance(
        radius, (str, bytes, bytearray)
    )
    if propagate_tangent_chain and (
        is_seq_radius_in or edge_radii is not None or edge_radius_laws is not None
    ):
        raise ValueError(
            "Per-edge radii or radius laws cannot be combined with "
            "propagate_tangent_chain=True; pass a scalar radius or a single BlendRadiusLaw."
        )

    if propagate_tangent_chain:
        edges_tuple = propagate_g1_edge_chain(
            model, edges_tuple, angular_tolerance=tangent_tolerance
        )

    edge_indices = tuple(source_edges.index(eid) for eid in edges_tuple)
    laws = _normalize_per_edge_laws(
        len(edges_tuple), radius, radius_law, edge_radii, edge_radius_laws, parsed_profile
    )
    if (
        propagate_tangent_chain
        and radius_law is not None
        and radius_law.kind != "constant"
        and len(edge_indices) > 1
    ):
        partitioned = _partition_variable_law_across_chains(
            model, edge_indices, radius_law, tangent_tolerance
        )
        if partitioned is None:
            return _blend_refusal(
                model,
                edges_tuple,
                "unsupported",
                "Variable BlendRadiusLaw on a closed G1 tangent chain must satisfy R(0) == R(1).",
                parameter=param_name,
            )
        laws = partitioned

    g = model.geometry
    orient = np.asarray(model.orientation, dtype=np.float64)

    # Phase 1: Classify vertices incident to selected edges (deterministic sorted order!)
    v_blended_inc: dict[int, list[int]] = {}
    v_all_inc: dict[int, set[int]] = {}
    for e_i, (v0, v1) in enumerate(g.edge_vertices):
        if g.edge_curves[e_i] < 0:
            continue
        v_all_inc.setdefault(v0, set()).add(e_i)
        v_all_inc.setdefault(v1, set()).add(e_i)
    for e_i in edge_indices:
        v0, v1 = g.edge_vertices[e_i]
        v_blended_inc.setdefault(v0, []).append(e_i)
        if v1 != v0:
            v_blended_inc.setdefault(v1, []).append(e_i)

    corner_vertex_set: set[int] = set()
    for v_idx in sorted(v_blended_inc):
        b_list = v_blended_inc[v_idx]
        all_e = v_all_inc.get(v_idx, set())
        if len(b_list) == 1:
            if len(all_e) > 3:
                return _blend_refusal(
                    model,
                    edges_tuple,
                    "unsupported",
                    f"Free-end blend at valence-{len(all_e)} vertex {v_idx} meets multiple "
                    f"end faces and is unsupported.",
                    parameter=param_name,
                )
            continue
        if len(b_list) >= 2:
            if len(b_list) == 2 and _edges_are_g1_smooth_at_vertex(
                model, b_list[0], b_list[1], v_idx, tangent_tolerance
            ):
                continue
            if len(b_list) == len(all_e) and len(all_e) >= 3:
                corner_vertex_set.add(v_idx)
            else:
                return _blend_refusal(
                    model,
                    edges_tuple,
                    "unsupported",
                    f"Partial-valence non-smooth junction at vertex {v_idx} is unsupported.",
                    parameter=param_name,
                )

    # Prepare exact coefficient enclosures for the source BRepModel once for native tracing!
    source_cad_bundle: tuple[CadModel, np.ndarray, np.ndarray, np.ndarray] | None = None
    try:
        src_dom = MeshingDomain.from_brep(model)
        src_bundle = cad_geometry_bundle(src_dom)
        src_clo, src_chi = coefficient_bounds(src_bundle, src_dom)
        source_cad_bundle = (
            src_bundle.model,
            src_bundle.edge_curve_rows,
            src_clo,
            src_chi,
        )
    except (ValueError, TypeError, RuntimeError):
        source_cad_bundle = None

    # Phase 2: Trace every selected edge via native C++ cad_trace_blend_ribbon!
    traced: dict[int, _TracedEdgeData] = {}
    policy_max_samples = max(4, min(257, approximation_policy.max_spans + 3))
    resolved_max = policy_max_samples
    resolved_min = max(4, min(17, resolved_max))
    for e_idx, law in zip(edge_indices, laws, strict=True):
        pair = _edge_face_coedge_pair(model, e_idx)
        if pair is None:
            return _blend_refusal(
                model,
                edges_tuple,
                "unsupported",
                f"Edge {e_idx} does not separate two distinct faces.",
                parameter=param_name,
            )
        (f_l, ce_l, _), (f_r, ce_r, _) = pair
        conv = _classify_edge_convexity(model, e_idx, f_l, ce_l, f_r, ce_r)
        if conv not in ("convex", "concave"):
            return _blend_refusal(
                model,
                edges_tuple,
                "unresolved",
                f"Edge {e_idx} convexity is {conv}; rolling-ball blend requires uniform convex/concave edge.",
                parameter=param_name,
            )
        is_conv = conv == "convex"
        s_l = -int(orient[f_l]) if is_conv else int(orient[f_l])
        s_r = -int(orient[f_r]) if is_conv else int(orient[f_r])

        b_l = np.asarray(model.parameter_bounds[f_l], dtype=np.float64)
        b_r = np.asarray(model.parameter_bounds[f_r], dtype=np.float64)
        t0, t1 = (float(v) for v in np.asarray(g.edge_ranges[e_idx], dtype=np.float64))
        e_crv = g.curves[g.edge_curves[e_idx]]
        v0, v1 = g.edge_vertices[e_idx]

        def _trace_surface_domain(
            patch_s: AbstractSurfacePatch,
            box_s: np.ndarray,
        ) -> tuple[tuple[float, float], tuple[float, float]]:
            lo0, lo1 = float(box_s[0, 0]), float(box_s[0, 1])
            hi0, hi1 = float(box_s[1, 0]), float(box_s[1, 1])
            if isinstance(patch_s, BSplineSurfacePatch):
                pdom = patch_s.parameter_domain
                return (
                    (min(lo0, pdom[0][0]), min(lo1, pdom[0][1])),
                    (max(hi0, pdom[1][0]), max(hi1, pdom[1][1])),
                )
            return ((lo0, lo1), (hi0, hi1))

        dom_l = _trace_surface_domain(model.patches[f_l], b_l)
        dom_r = _trace_surface_domain(model.patches[f_r], b_r)

        prebuilt_for_edge: (
            tuple[CadModel, int, int, int, np.ndarray, np.ndarray] | None
        ) = None
        if source_cad_bundle is not None:
            cm, e_rows, clo, chi = source_cad_bundle
            e_row = int(e_rows[e_idx]) if e_idx < e_rows.shape[0] else -1
            if e_row >= 0:
                prebuilt_for_edge = (
                    cm,
                    int(cm.surface_nodes[f_l]),
                    int(cm.surface_nodes[f_r]),
                    int(cm.curve_nodes[e_row]),
                    clo,
                    chi,
                )

        native = _trace_native_blend_ribbon(
            model.patches[f_l],
            model.patches[f_r],
            e_crv,
            (t0, t1),
            domain1=dom_l,
            domain2=dom_r,
            radius_law=law,
            profile=parsed_profile,
            chamfer_d1=ch_d1,
            chamfer_d2=ch_d2,
            chamfer_angle=ch_ang,
            sign1=s_l,
            sign2=s_r,
            seed_uv1_start=None,
            seed_uv2_start=None,
            seed_uv1_end=None,
            seed_uv2_end=None,
            min_samples=resolved_min,
            max_samples=resolved_max,
            position_tolerance=approximation_policy.position_tolerance,
            angular_tolerance=approximation_policy.angular_tolerance,
            curvature_safety_factor=0.99,
            prebuilt_cad=prebuilt_for_edge,
        )
        r_status = _NATIVE_STATUS_MAP.get(native.status, "unresolved")
        if r_status != "certified":
            refusal_reason = (
                f"Edge {e_idx} blend failed ({r_status}, failure_s={native.failure_s:.6g}, "
                f"max_R*kappa={native.max_radius_curvature_product:.6g}): {native.reason}"
            )
            fail_ev = CertifiedApproximationEvidence(
                status="refused"
                if r_status in ("curvature_violation", "invalid_input")
                else "unresolved",
                operation="brep_rolling_ball_blend",
                source_revisions=(model.source_revision,),
                target_revision="",
                policy_id=approximation_policy.policy_id,
                position_bound=native.certified_position_bound
                if math.isfinite(native.certified_position_bound)
                else 1.0e30,
                angular_bound=native.certified_g1_angle_bound
                if math.isfinite(native.certified_g1_angle_bound)
                else math.pi,
                curvature_bound=native.certified_g2_curvature_bound
                if parsed_profile == "quintic_g2"
                and math.isfinite(native.certified_g2_curvature_bound)
                else None,
                minimum_jacobian_lower_bound=max(0.0, native.minimum_jacobian_lower_bound)
                if math.isfinite(native.minimum_jacobian_lower_bound)
                else 0.0,
                regularity_certified=False,
                non_self_intersection_certified=False,
                differentiable_fixed_topology=False,
                reason=refusal_reason,
            )
            return _blend_refusal(
                model,
                edges_tuple,
                "unresolved",
                refusal_reason,
                parameter=param_name,
                evidence=fail_ev,
            )

        surf, r1_c, r1_p, r2_c, r2_p, sp_c = _native_result_to_patches(native)
        pos_b = native.certified_position_bound
        g1_b = native.certified_g1_angle_bound
        g2_b: float | None = (
            native.certified_g2_curvature_bound
            if parsed_profile == "quintic_g2"
            else None
        )
        min_jac_e = native.minimum_jacobian_lower_bound
        nsi_e = bool(native.non_self_intersection_certified)
        end_trim_active = False
        end_trim_pad = (0.0, 0.0)
        end_trim_planes: tuple[PlanePatch | None, PlanePatch | None] = (None, None)
        end_trim_guide: AbstractCurve | None = None
        end_trim_guide_range = (0.0, 1.0)
        end_trim_samples: np.ndarray | None = None

        # Check if free ends on planar end caps bulge out of the plane (continuous Bernstein check!)
        if v0 != v1:
            end_faces_0 = [
                f
                for f in range(len(model.patches))
                if f not in (f_l, f_r)
                and any(v0 in g.edge_vertices[ee] for ee in model.topology.face_edges[f])
            ]
            end_faces_1 = [
                f
                for f in range(len(model.patches))
                if f not in (f_l, f_r)
                and any(v1 in g.edge_vertices[ee] for ee in model.topology.face_edges[f])
            ]

            def _as_end_plane(face_id: int) -> PlanePatch | None:
                p = model.patches[face_id]
                if isinstance(p, PlanePatch):
                    return p
                if isinstance(p, BSplineSurfacePatch):
                    cp = np.asarray(p.control_points, dtype=np.float64).reshape((-1, 3))
                    p0_c = cp[0]
                    diffs = cp - p0_c[None, :]
                    _, s_vals, vt = np.linalg.svd(diffs, full_matrices=False)
                    if s_vals.shape[0] >= 3 and s_vals[2] <= 1.0e-11 * max(
                        1.0, float(s_vals[0])
                    ):
                        return PlanePatch(p0_c, vt[0], vt[1])
                return None

            ep0 = (
                _as_end_plane(end_faces_0[0])
                if v0 not in corner_vertex_set
                and len(v_blended_inc.get(v0, ())) == 1
                and len(end_faces_0) == 1
                else None
            )
            ep1 = (
                _as_end_plane(end_faces_1[0])
                if v1 not in corner_vertex_set
                and len(v_blended_inc.get(v1, ())) == 1
                and len(end_faces_1) == 1
                else None
            )
            gap0 = (
                _ribbon_end_plane_gap(surf, 0.0, ep0)
                if isinstance(ep0, PlanePatch)
                else 0.0
            )
            gap1 = (
                _ribbon_end_plane_gap(surf, 1.0, ep1)
                if isinstance(ep1, PlanePatch)
                else 0.0
            )
            if gap0 > 1.0e-9 or gap1 > 1.0e-9:
                pad0 = 0.15 if gap0 > 1.0e-9 else 0.0
                pad1 = 0.15 if gap1 > 1.0e-9 else 0.0
                ext_crv, ext_t0, ext_t1 = _extrapolate_guide_curve(
                    e_crv, t0, t1, pad0, pad1
                )
                ext_law = law.extend_linear(pad0, pad1) if law is not None else None

                def _ext_surface_domain(
                    patch_s: AbstractSurfacePatch,
                    dom_s: tuple[tuple[float, float], tuple[float, float]],
                ) -> tuple[tuple[float, float], tuple[float, float]]:
                    if isinstance(patch_s, PlanePatch):
                        return (
                            (dom_s[0][0] - 10.0, dom_s[0][1] - 10.0),
                            (dom_s[1][0] + 10.0, dom_s[1][1] + 10.0),
                        )
                    if isinstance(patch_s, BSplineSurfacePatch):
                        pdom = patch_s.parameter_domain
                        return (
                            (min(dom_s[0][0], pdom[0][0]), min(dom_s[0][1], pdom[0][1])),
                            (max(dom_s[1][0], pdom[1][0]), max(dom_s[1][1], pdom[1][1])),
                        )
                    return dom_s

                dom_l_ext = _ext_surface_domain(model.patches[f_l], dom_l)
                dom_r_ext = _ext_surface_domain(model.patches[f_r], dom_r)
                nat_ext = _trace_native_blend_ribbon(
                    model.patches[f_l],
                    model.patches[f_r],
                    ext_crv,
                    (ext_t0, ext_t1),
                    domain1=dom_l_ext,
                    domain2=dom_r_ext,
                    radius_law=ext_law,
                    profile=parsed_profile,
                    chamfer_d1=ch_d1,
                    chamfer_d2=ch_d2,
                    chamfer_angle=ch_ang,
                    sign1=s_l,
                    sign2=s_r,
                    seed_uv1_start=None,
                    seed_uv2_start=None,
                    seed_uv1_end=None,
                    seed_uv2_end=None,
                    min_samples=max(4, min(21, resolved_max)),
                    max_samples=resolved_max,
                    position_tolerance=0.45 * approximation_policy.position_tolerance,
                    angular_tolerance=0.45 * approximation_policy.angular_tolerance,
                    curvature_safety_factor=0.99,
                )
                if _NATIVE_STATUS_MAP.get(nat_ext.status, "unresolved") != "certified":
                    return _blend_refusal(
                        model,
                        edges_tuple,
                        "unresolved",
                        f"Extended rolling-ball trace for end-plane trimming on edge {e_idx} "
                        f"failed: {nat_ext.reason or 'uncertified extended trace'}.",
                        parameter=param_name,
                    )
                ext_s, _, ext_r1p, _, ext_r2p, _ = _native_result_to_patches(nat_ext)
                total_ext = 1.0 + pad0 + pad1
                # Refit onto end planes and CONTINUOUSLY RECERTIFY against ext_s (summing bounds!)
                refit_certified = False
                nv_base = min(resolved_max, max(17, ext_s.control_points.shape[1]))
                nv_candidates = [nv_base]
                if min(resolved_max, 2 * nv_base - 3) > nv_base:
                    nv_candidates.append(min(resolved_max, 2 * nv_base - 3))
                nv_quad = min(resolved_max, 4 * nv_base - 9)
                if nv_quad > nv_candidates[-1]:
                    nv_candidates.append(nv_quad)
                last_refit_err = "End-plane refit failed."
                for nv_try in nv_candidates:
                    refit_out = _refit_trimmed_ribbon_to_planes(
                        ext_s,
                        ext_r1p,
                        ext_r2p,
                        model.patches[f_l],
                        model.patches[f_r],
                        b_l,
                        b_r,
                        ep0 if isinstance(ep0, PlanePatch) else None,
                        ep1 if isinstance(ep1, PlanePatch) else None,
                        pad0 / total_ext,
                        (1.0 + pad0) / total_ext,
                        nv_override=nv_try,
                    )
                    if refit_out is None:
                        last_refit_err = f"End-plane refit for edge {e_idx} failed (singular solve or non-positive weights)."
                        continue
                    cand_s, cand_r1c, cand_r1p, cand_r2c, cand_r2p, w_st, w_en, u_ref = (
                        refit_out
                    )
                    pos_diff, ang_diff, refit_jac = (
                        _certify_bspline_ribbon_against_reference(
                            cand_s,
                            ext_s,
                            pos_tol=max(
                                1.0e-12,
                                approximation_policy.position_tolerance
                                - nat_ext.certified_position_bound,
                            ),
                            ang_tol=max(
                                1.0e-12,
                                approximation_policy.angular_tolerance
                                - nat_ext.certified_g1_angle_bound,
                            ),
                            u_map_init="end_plane_refit",
                            w_start_u=w_st,
                            w_end_u=w_en,
                            u_grid_ref=u_ref,
                        )
                    )
                    end_g0 = (
                        _ribbon_end_plane_gap(cand_s, 0.0, ep0)
                        if isinstance(ep0, PlanePatch)
                        else 0.0
                    )
                    end_g1 = (
                        _ribbon_end_plane_gap(cand_s, 1.0, ep1)
                        if isinstance(ep1, PlanePatch)
                        else 0.0
                    )
                    # Combine successive bounds by SUM (triangle inequality!), NEVER max!
                    sum_pos = (
                        nat_ext.certified_position_bound + pos_diff + max(end_g0, end_g1)
                    )
                    sum_ang = nat_ext.certified_g1_angle_bound + ang_diff
                    if (
                        math.isfinite(sum_pos)
                        and math.isfinite(sum_ang)
                        and sum_pos <= approximation_policy.position_tolerance
                        and sum_ang <= approximation_policy.angular_tolerance
                        and (
                            refit_jac > 0.0
                            or not approximation_policy.require_regularity_proof
                        )
                        and _check_policy_patch_limits((cand_s,), approximation_policy)
                        is None
                    ):
                        surf, r1_c, r1_p, r2_c, r2_p = (
                            cand_s,
                            cand_r1c,
                            cand_r1p,
                            cand_r2c,
                            cand_r2p,
                        )
                        pos_b = sum_pos
                        g1_b = sum_ang
                        if parsed_profile == "quintic_g2":
                            # Post-refit G2 curvature is not re-proved on the refitted spline;
                            # refuse silently carrying pre-refit G2 bound!
                            g2_b = None
                        min_jac_e = refit_jac
                        nsi_e = False
                        end_trim_active = True
                        end_trim_pad = (pad0, pad1)
                        end_trim_planes = (
                            ep0 if isinstance(ep0, PlanePatch) else None,
                            ep1 if isinstance(ep1, PlanePatch) else None,
                        )
                        end_trim_guide = ext_crv
                        end_trim_guide_range = (ext_t0, ext_t1)
                        end_trim_samples = nat_ext.samples
                        refit_certified = True
                        break
                    last_refit_err = (
                        f"End-plane refit recertification on edge {e_idx} exceeded policy: "
                        f"pos={sum_pos:.3e}, ang={sum_ang:.3e}, jac_lb={refit_jac:.3e}."
                    )
                if not refit_certified:
                    return _blend_refusal(
                        model,
                        edges_tuple,
                        "unresolved",
                        last_refit_err,
                        parameter=param_name,
                    )

        traced[e_idx] = _TracedEdgeData(
            edge_index=e_idx,
            f_left=f_l,
            ce_left=ce_l,
            f_right=f_r,
            ce_right=ce_r,
            v_start=v0,
            v_end=v1,
            sign_left=s_l,
            sign_right=s_r,
            is_convex=is_conv,
            radius_law=law,
            profile=parsed_profile,
            chamfer_d1=ch_d1,
            chamfer_d2=ch_d2,
            chamfer_angle=ch_ang,
            surface=surf,
            rail1_curve=r1_c,
            rail1_pcurve=r1_p,
            rail2_curve=r2_c,
            rail2_pcurve=r2_p,
            spine_curve=sp_c,
            native_samples=native.samples,
            pos_bound=pos_b,
            g1_bound=g1_b,
            g2_bound=g2_b,
            min_jac_lb=min_jac_e,
            non_self_intersection_certified=nsi_e,
            is_closed_loop=(v0 == v1),
            end_trim_active=end_trim_active,
            end_trim_pad=end_trim_pad,
            end_trim_planes=end_trim_planes,
            end_trim_guide=end_trim_guide,
            end_trim_guide_range=end_trim_guide_range,
            end_trim_samples=end_trim_samples,
        )

    # Closed periodic loop edge path: NEVER allow multi-closed-loop blends into open-edge assembly!
    if any(td.is_closed_loop for td in traced.values()):
        if len(traced) != 1:
            return _blend_refusal(
                model,
                edges_tuple,
                "unsupported",
                "Blending multiple edges containing closed-loop seams simultaneously is unsupported.",
                parameter=param_name,
            )
        td_cl = next(iter(traced.values()))
        _convert_and_recertify_quartic_ribbon(td_cl, approximation_policy, required=False)
        rebuilt_cl, ev_cl, _, err_cl = _rebuild_closed_loop_edge_solid(
            model,
            td_cl,
            approximation_policy,
            tessellation=tessellation,
            source_id=source_id,
        )
        if rebuilt_cl is None or ev_cl is None:
            return _blend_refusal(
                model,
                edges_tuple,
                "unresolved",
                err_cl or "Closed-loop rolling-ball blend failed.",
                parameter=param_name,
                evidence=ev_cl,
            )
        param_range_cl: CertifiedParameterRange | None = (
            unknown_parameter_range(
                param_name,
                "Tier-2 rolling-ball closed-seam blend does not compute a certified whole-interval parameter range.",
            )
            if include_parameter_range
            else None
        )
        return BRepBlendResult(
            status="certified",
            reason="certified Tier-2 rolling-ball closed-seam blend",
            source_model_id=model.source_revision,
            source_edges=edges_tuple,
            model=rebuilt_cl,
            g1_angle_bounds=jnp.asarray(
                ((0.0, ev_cl.angular_bound), (0.0, ev_cl.angular_bound)),
                dtype=jnp.float64,
            ),
            source=None,
            sensitivity_status="unsupported",
            sensitivity_reason="closed-loop split-wall rolling-ball sensitivity is not attached",
            parameter_range=param_range_cl,
            approximation_evidence=ev_cl,
        )

    # Phase 3: Compute setback trims & corner caps at every N >= 3 full-valence corner!
    corners: dict[int, _CornerCapData] = {}
    frozen_corners = frozenset(corner_vertex_set)
    for v_idx in sorted(corner_vertex_set):
        cc_data, err_msg = _build_corner_cap_for_vertex(
            model,
            v_idx,
            traced,
            corner_strategy=parsed_corner,
            setback_scale=setback_scale_,
            policy=approximation_policy,
            all_corner_vertices=frozen_corners,
        )
        if cc_data is None:
            return _blend_refusal(
                model,
                edges_tuple,
                "unresolved",
                err_msg,
                parameter=param_name,
            )
        corners[v_idx] = cc_data
        for k, e_idx in enumerate(cc_data.ccw_edges):
            td = traced[e_idx]
            if cc_data.edge_away_from_v[k]:
                td.s_trim_start = max(td.s_trim_start, cc_data.setback_params[k])
            else:
                td.s_trim_end = min(td.s_trim_end, 1.0 - cc_data.setback_params[k])

    # Optional quartic conversion (not touching analytic_sphere corners) with continuous recertification & SUM bounds!
    analytic_sphere_edges = {
        e_i
        for cc in corners.values()
        if cc.strategy == "analytic_sphere"
        for e_i in cc.ccw_edges
    }
    for e_idx in sorted(traced):
        td = traced[e_idx]
        if e_idx not in analytic_sphere_edges:
            _convert_and_recertify_quartic_ribbon(
                td, approximation_policy, required=False
            )

    for e_idx in sorted(traced):
        td = traced[e_idx]
        if td.s_trim_end <= td.s_trim_start + 1.0e-5:
            return _blend_refusal(
                model,
                edges_tuple,
                "unresolved",
                f"Corner setbacks exhausted edge {e_idx} (trim [{td.s_trim_start:.4g}, {td.s_trim_end:.4g}]).",
                parameter=param_name,
            )

    # Phase 4: Assemble watertight BRepModel & certify gaps!
    rebuilt, evidence, spec, err = _assemble_general_blended_solid(
        model,
        traced,
        corners,
        approximation_policy,
        corner_strategy=parsed_corner,
        setback_scale=setback_scale_,
        tessellation=tessellation,
        source_id=source_id,
    )
    if rebuilt is None or evidence is None:
        return _blend_refusal(
            model,
            edges_tuple,
            "unresolved",
            err or "Rolling-ball solid assembly failed.",
            parameter=param_name,
            evidence=evidence,
        )

    # Attach differentiable FixedTopologyBRepSource via RollingBallBlendParameterMap when available!
    source_obj: FixedTopologyBRepSource | None = None
    sens_status: BRepBlendSensitivityStatus = "unsupported"
    sens_reason = (
        "analytic_sphere corner sensitivity map is unsupported" if spec is None else ""
    )
    if spec is not None:
        try:
            from ._fillet_radius_map import RollingBallBlendParameterMap

            param_map = RollingBallBlendParameterMap(spec)
            source_obj = FixedTopologyBRepSource(rebuilt, parameter_map=param_map)
            sens_status = "available"
            sens_reason = ""
        except (TypeError, ValueError) as map_err:
            sens_status = "unsupported"
            sens_reason = str(map_err)

    # Publish honest differentiable_fixed_topology matching actual attached sensitivity source!
    final_evidence = CertifiedApproximationEvidence(
        status=evidence.status,
        operation=evidence.operation,
        source_revisions=evidence.source_revisions,
        target_revision=evidence.target_revision,
        policy_id=evidence.policy_id,
        position_bound=evidence.position_bound,
        angular_bound=evidence.angular_bound,
        curvature_bound=evidence.curvature_bound,
        minimum_jacobian_lower_bound=evidence.minimum_jacobian_lower_bound,
        regularity_certified=evidence.regularity_certified,
        non_self_intersection_certified=evidence.non_self_intersection_certified,
        differentiable_fixed_topology=(source_obj is not None),
        reason=evidence.reason,
    )

    g1_rows = (
        jnp.empty((0, 2), dtype=jnp.float64)
        if is_chamfer
        else jnp.asarray(
            tuple(
                (0.0, final_evidence.angular_bound) for _ in range(2 * len(edge_indices))
            ),
            dtype=jnp.float64,
        )
    )
    param_range: CertifiedParameterRange | None = (
        unknown_parameter_range(
            param_name,
            "Tier-2 rolling-ball blend does not compute a certified whole-interval parameter range.",
        )
        if include_parameter_range
        else None
    )
    return BRepBlendResult(
        status="certified",
        reason="certified Tier-2 rolling-ball blend with continuous whole-domain evidence",
        source_model_id=model.source_revision,
        source_edges=edges_tuple,
        model=rebuilt,
        g1_angle_bounds=g1_rows,
        source=source_obj,
        sensitivity_status=sens_status,
        sensitivity_reason=sens_reason,
        parameter_range=param_range,
        approximation_evidence=final_evidence,
    )


def brep_fillet_chain(
    model: BRepModel,
    seed_edges: Sequence[BRepEntityId],
    radius: SupportsFloat | None = None,
    /,
    *,
    radius_law: BlendRadiusLaw | None = None,
    profile: BlendProfileMode = "circular_g1",
    corner_strategy: CornerBlendStrategy = "setback_biquintic_g1",
    setback_scale: float = 1.0,
    tangent_tolerance: float = 1.0e-3,
    approximation_policy: CertifiedApproximationPolicy | None = None,
    tessellation: BRepTessellationPolicy | None = None,
    source_id: str = "native-fillet-chain",
    include_parameter_range: bool = False,
) -> BRepBlendResult:
    """Propagate G1-smooth tangent chains from seed_edges and build a certified fillet."""
    return brep_rolling_ball_blend(
        model,
        seed_edges,
        radius,
        radius_law=radius_law,
        profile=profile,
        propagate_tangent_chain=True,
        corner_strategy=corner_strategy,
        setback_scale=setback_scale,
        tangent_tolerance=tangent_tolerance,
        approximation_policy=approximation_policy,
        tessellation=tessellation,
        source_id=source_id,
        include_parameter_range=include_parameter_range,
    )


def brep_corner_blend(
    model: BRepModel,
    edges: Sequence[BRepEntityId],
    radii: SupportsFloat
    | Sequence[SupportsFloat]
    | BlendRadiusLaw
    | Sequence[BlendRadiusLaw],
    /,
    *,
    profile: BlendProfileMode = "circular_g1",
    corner_strategy: CornerBlendStrategy = "setback_biquintic_g1",
    setback_scale: float = 1.0,
    approximation_policy: CertifiedApproximationPolicy | None = None,
    tessellation: BRepTessellationPolicy | None = None,
    source_id: str = "native-corner-blend",
    include_parameter_range: bool = False,
) -> BRepBlendResult:
    """Blend a multi-edge corner (N >= 3 edges, equal or unequal radii) with certified cap."""
    if isinstance(radii, BlendRadiusLaw):
        return brep_rolling_ball_blend(
            model,
            edges,
            None,
            radius_law=radii,
            profile=profile,
            corner_strategy=corner_strategy,
            setback_scale=setback_scale,
            approximation_policy=approximation_policy,
            tessellation=tessellation,
            source_id=source_id,
            include_parameter_range=include_parameter_range,
        )
    if _is_real_scalar(radii):
        return brep_rolling_ball_blend(
            model,
            edges,
            float(radii),
            profile=profile,
            corner_strategy=corner_strategy,
            setback_scale=setback_scale,
            approximation_policy=approximation_policy,
            tessellation=tessellation,
            source_id=source_id,
            include_parameter_range=include_parameter_range,
        )
    if not isinstance(radii, Sequence) or isinstance(radii, (str, bytes, bytearray)):
        raise TypeError(
            "radii must be a real number, BlendRadiusLaw, or sequence thereof."
        )
    seq = tuple(radii)
    if not seq:
        raise ValueError("brep_corner_blend.radii sequence must be nonempty.")
    has_law = any(isinstance(item, BlendRadiusLaw) for item in seq)
    has_non_law = any(not isinstance(item, BlendRadiusLaw) for item in seq)
    if has_law and has_non_law:
        raise TypeError(
            "brep_corner_blend.radii cannot mix BlendRadiusLaw instances and scalar radii."
        )
    if has_law:
        laws = tuple(item for item in seq if isinstance(item, BlendRadiusLaw))
        return brep_rolling_ball_blend(
            model,
            edges,
            None,
            edge_radius_laws=laws,
            profile=profile,
            corner_strategy=corner_strategy,
            setback_scale=setback_scale,
            approximation_policy=approximation_policy,
            tessellation=tessellation,
            source_id=source_id,
            include_parameter_range=include_parameter_range,
        )
    scalar_vals: list[float] = []
    for item in seq:
        if not _is_real_scalar(item):
            raise TypeError(
                "brep_corner_blend.radii sequence entries must be real scalars or BlendRadiusLaw."
            )
        scalar_vals.append(positive_finite_float(float(item), "radius"))
    return brep_rolling_ball_blend(
        model,
        edges,
        tuple(scalar_vals),
        profile=profile,
        corner_strategy=corner_strategy,
        setback_scale=setback_scale,
        approximation_policy=approximation_policy,
        tessellation=tessellation,
        source_id=source_id,
        include_parameter_range=include_parameter_range,
    )


__all__ = [
    "BlendProfileMode",
    "BlendRadiusLaw",
    "BlendRadiusLawKind",
    "CornerBlendStrategy",
    "RollingBallRibbonResult",
    "RollingBallRibbonStatus",
    "brep_corner_blend",
    "brep_fillet_chain",
    "brep_rolling_ball_blend",
    "propagate_g1_edge_chain",
    "trace_certified_blend_ribbon",
]
