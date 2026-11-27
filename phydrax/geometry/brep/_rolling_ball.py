#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Certified Tier-2 rolling-ball fillets, variable-radius blends, G2 blends,
curved chamfers, smooth G1 chains, and N-sided biquintic setback corners.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import assert_never, final, Literal, TYPE_CHECKING, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import Tracer
from jax.typing import ArrayLike

from ..._meshcore import cad_trace_blend_ribbon, NativeBlendResult
from ..._strict import StrictModule
from ..._validation import positive_finite_float
from ...meshing.providers._native_cad_bundle import cad_entity_model
from ...typing import parse
from ..surface._g1_multipatch import (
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
from ._model import (
    _certify_edge_face_gap_bounds,
    BRepEntityId,
    BRepModel,
)
from ._parameter_range import unknown_parameter_range
from ._patches import (
    AbstractCurve,
    AbstractSurfacePatch,
    BSplineCurve,
    BSplineSurfacePatch,
    CircleCurve,
    EllipseCurve,
    ExactLineCurve,
    LineCurve,
    PlanePatch,
    SpherePatch,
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
                t = jnp.clip(k_lo + s * (k_hi - k_lo), k_lo, k_hi)
                basis = _realized_bspline_basis(knots_arr, self.degree, n_ctrl, t)
                return jnp.sum(basis * self.control_values)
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
        grad_one = jax.grad(self._eval_scalar)
        if values.ndim == 0:
            return grad_one(values)
        flat = values.reshape((-1,))
        return jax.vmap(grad_one)(flat).reshape(values.shape)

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
) -> NativeBlendResult:
    curves_tuple = () if edge_curve is None else (edge_curve,)
    cad_model = cad_entity_model((surf1, surf2), curves_tuple, ())
    s1_node = int(cad_model.surface_nodes[0])
    s2_node = int(cad_model.surface_nodes[1])
    e_node = -1 if edge_curve is None else int(cad_model.curve_nodes[0])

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
    resolved_max = (
        min(129, max(min_samples, approximation_policy.max_spans + 3))
        if max_samples is None
        else max_samples
    )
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
        min_samples=min_samples,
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
    if not evidence.within_policy(approximation_policy):
        return _ribbon_refusal(
            status="unresolved",
            reason="Certified ribbon bounds exceeded CertifiedApproximationPolicy.",
            policy=approximation_policy,
            evidence_status="unresolved",
            position_bound=native.certified_position_bound,
            angular_bound=native.certified_g1_angle_bound,
            curvature_bound=curv_bound,
            min_jac_lb=native.minimum_jacobian_lower_bound,
            max_rk=native.max_radius_curvature_product,
            failure_s=native.failure_s,
        )
    surface, rail1_c, rail1_p, rail2_c, rail2_p, spine_c = _native_result_to_patches(
        native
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
    if len1 <= 1.0e-14 or len2 <= 1.0e-14 or w1 <= 1.0e-6 or w1 >= 1.0 - 1.0e-12:
        lin = np.stack([p0 + (i / 4.0) * (p2 - p0) for i in range(5)], axis=0)
        return lin, 0.0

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
    hw_eval = np.einsum("ij,ujc->iuc", mat_v, ctrl * weights[:, :, None])  # (nv, 3, 3)
    p_eval = hw_eval / w_eval[:, :, None]
    quartic_stations = np.empty((nv, 5, 3), dtype=np.float64)
    max_err = 0.0
    for j in range(nv):
        q_ctrl, err = _rational_quadratic_arc_to_quartic(
            p_eval[j, 0],
            p_eval[j, 1],
            p_eval[j, 2],
            float(w_eval[j, 1] / math.sqrt(w_eval[j, 0] * w_eval[j, 2])),
        )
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
        a_val = np.einsum("i,j,ijc->c", bu0, bv0, hw)
        da_du = np.einsum("i,j,ijc->c", bu1, bv0, hw)
        da_dv = np.einsum("i,j,ijc->c", bu0, bv1, hw)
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


def _classify_edge_convexity(
    model: BRepModel,
    edge_index: int,
    f_left: int,
    ce_left: int,
    f_right: int,
    ce_right: int,
    /,
) -> Literal["convex", "concave", "tangent", "sign_change"]:
    """Classify whole-edge convexity using outward face normals at multiple stations."""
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
    for frac in (0.05, 0.25, 0.5, 0.75, 0.95):
        t = t0 + frac * (t1 - t0)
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
    n = _plane_unit_normal(end_patch, 1)
    o = np.asarray(end_patch.origin, dtype=np.float64)
    max_g = 0.0
    for u in np.linspace(0.0, 1.0, 11, dtype=np.float64):
        pt = np.asarray(
            ribbon.evaluate(jnp.asarray((float(u), float(v_val)), dtype=jnp.float64)),
            dtype=np.float64,
        )
        max_g = max(max_g, abs(float(np.dot(pt - o, n))))
    return max_g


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
) -> tuple[BSplineSurfacePatch, BSplineCurve, BSplineCurve, BSplineCurve, BSplineCurve]:
    """Reparameterize an extended ribbon onto [0, 1]^2 with v=0 on end_plane_0
    and v=1 on end_plane_1, preserving exact u-degree and rails.
    """
    nu = ext_ribbon.control_points.shape[0]
    nv = max(17, ext_ribbon.control_points.shape[1])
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
    t_params = np.linspace(0.0, 1.0, nv, dtype=np.float64)
    v_knots = np.zeros((nv + v_deg + 1,), dtype=np.float64)
    for j in range(1, nv - v_deg):
        v_knots[j + v_deg] = float(np.mean(t_params[j : j + v_deg]))
    v_knots[nv:] = 1.0
    mat_v = np.stack(
        [_bspline_basis_row(v_knots, v_deg, nv, float(t)) for t in t_params], axis=0
    )
    u_knots = np.asarray(ext_ribbon.u_knots, dtype=np.float64)
    # Check whether ext_ribbon is rational in u (circular G1 with weights != 1)
    ext_weights = np.asarray(ext_ribbon.weights, dtype=np.float64)
    is_rational = bool(np.max(np.abs(ext_weights - 1.0)) > 1.0e-12)
    if is_rational and u_deg == 2:
        # Interpolate weights along v from ext_ribbon at mid-u
        w_samples = np.ones((nu, nv), dtype=np.float64)
        for j, t in enumerate(t_params):
            w_mid = float((1.0 - t) * w_start_u[1] + t * w_end_u[1])
            b_v = _bspline_basis_row(
                np.asarray(ext_ribbon.v_knots, dtype=np.float64),
                ext_ribbon.v_degree,
                ext_ribbon.control_points.shape[1],
                w_mid,
            )
            w_samples[1, j] = float(b_v @ ext_weights[1])
        new_weights = np.ones((nu, nv), dtype=np.float64)
        new_weights[1] = np.linalg.solve(mat_v, w_samples[1])
    else:
        new_weights = np.ones((nu, nv), dtype=np.float64)

    # Evaluate points on (u_i, w(u_i, t_j)) and solve tensor collocation!
    grid_pts = np.empty((nu, nv, 3), dtype=np.float64)
    for i, u in enumerate(u_params):
        for j, t in enumerate(t_params):
            w_ij = float((1.0 - t) * w_start_u[i] + t * w_end_u[i])
            grid_pts[i, j] = np.asarray(
                ext_ribbon.evaluate(jnp.asarray((float(u), w_ij), dtype=jnp.float64)),
                dtype=np.float64,
            )
    # Fit each fixed-t slice in u (respecting rational weights), then loft in v!
    slice_ctrl = np.empty((nu, nv, 3), dtype=np.float64)
    u_basis_mat = np.stack(
        [_bspline_basis_row(u_knots, u_deg, nu, float(u)) for u in u_params], axis=0
    )
    for j in range(nv):
        w_j = (
            np.asarray([1.0, float(w_samples[1, j]), 1.0], dtype=np.float64)
            if (is_rational and u_deg == 2)
            else np.ones((nu,), dtype=np.float64)
        )
        weighted_u = u_basis_mat * w_j[None, :]
        denom_u = np.sum(weighted_u, axis=1, keepdims=True)
        rat_mat = weighted_u / denom_u
        slice_ctrl[:, j, :] = np.linalg.solve(rat_mat, grid_pts[:, j, :])
    new_ctrl = np.empty((nu, nv, 3), dtype=np.float64)
    for i in range(nu):
        w_col = new_weights[i]
        w_samp_col = (
            w_samples[i]
            if (is_rational and u_deg == 2)
            else np.ones((nv,), dtype=np.float64)
        )
        rhs = slice_ctrl[i] * w_samp_col[:, None]
        sol = np.linalg.solve(mat_v, rhs)
        new_ctrl[i] = sol / w_col[:, None]
    # Snap v=0 / v=1 control points strictly onto end_plane_0 / end_plane_1!
    if end_plane_0 is not None:
        n0 = _plane_unit_normal(end_plane_0, 1)
        o0 = np.asarray(end_plane_0.origin, dtype=np.float64)
        for i in range(nu):
            new_ctrl[i, 0] = new_ctrl[i, 0] - float(np.dot(new_ctrl[i, 0] - o0, n0)) * n0
    if end_plane_1 is not None:
        n1 = _plane_unit_normal(end_plane_1, 1)
        o1 = np.asarray(end_plane_1.origin, dtype=np.float64)
        for i in range(nu):
            new_ctrl[i, -1] = (
                new_ctrl[i, -1] - float(np.dot(new_ctrl[i, -1] - o1, n1)) * n1
            )

    trimmed = BSplineSurfacePatch(new_ctrl, new_weights, u_knots, v_knots, u_deg, v_deg)
    ones_v = np.ones((nv,), dtype=np.float64)
    r1_3d = BSplineCurve(new_ctrl[0], ones_v, v_knots, v_deg)
    r2_3d = BSplineCurve(new_ctrl[-1], ones_v, v_knots, v_deg)
    # Project rails into surf1 / surf2 p-curves!
    uv1_pts = np.empty((nv, 2), dtype=np.float64)
    uv2_pts = np.empty((nv, 2), dtype=np.float64)
    for j, t in enumerate(t_params):
        w1_j = float((1.0 - t) * w_start_u[0] + t * w_end_u[0])
        w2_j = float((1.0 - t) * w_start_u[-1] + t * w_end_u[-1])
        h1 = np.asarray(
            ext_r1_pcurve.evaluate(jnp.asarray(w1_j, dtype=jnp.float64)), dtype=np.float64
        )
        h2 = np.asarray(
            ext_r2_pcurve.evaluate(jnp.asarray(w2_j, dtype=jnp.float64)), dtype=np.float64
        )
        uv1_pts[j] = _project_point_to_patch(surf1, grid_pts[0, j], domain1, h1)
        uv2_pts[j] = _project_point_to_patch(surf2, grid_pts[-1, j], domain2, h2)
    r1_uv_ctrl = np.linalg.solve(mat_v, uv1_pts)
    r2_uv_ctrl = np.linalg.solve(mat_v, uv2_pts)
    r1_p = BSplineCurve(r1_uv_ctrl, ones_v, v_knots, v_deg)
    r2_p = BSplineCurve(r2_uv_ctrl, ones_v, v_knots, v_deg)
    return trimmed, r1_3d, r1_p, r2_3d, r2_p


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
    s_trim_start: float = 0.0
    s_trim_end: float = 1.0
    ribbon_orient: int = 1
    quartic_converted: bool = False
    is_closed_loop: bool = False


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
    edge_station_s: tuple[np.ndarray, ...]
    edge_station_q0: tuple[np.ndarray, ...]
    edge_v_knots: tuple[np.ndarray, ...]
    edge_trim_v: tuple[tuple[float, float], ...]
    edge_quartic: tuple[bool, ...]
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
    corner_rail_intersections_s: tuple[tuple[tuple[float, float], ...], ...]
    source_to_ref_face: tuple[int, ...]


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
    c_u = np.einsum("j,ujc->uc", b0, ctrl)
    dc_dv = v_dir * np.einsum("j,ujc->uc", b1, ctrl)
    if flip_u:
        c_u = c_u[::-1].copy()
        dc_dv = dc_dv[::-1].copy()
    return c_u, dc_dv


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
    # synthesize a pole-free 3-patch spherical-octant cap directly on the 3 zero-setback
    # quarter-circle ribbon cross-sections meeting at Q_0, Q_1, Q_2!
    if corner_strategy == "analytic_sphere":
        sphere_info = _check_analytic_sphere_corner(
            model, vertex_index, ccw_edges, ccw_faces, traced
        )
        if sphere_info is not None:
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
                if td.profile == "circular_g1" and not td.quartic_converted:
                    q_surf, q_err = _convert_ribbon_to_quartic_cross_section(td.surface)
                    td.surface = q_surf
                    td.pos_bound = max(td.pos_bound, q_err)
                    td.quartic_converted = True
            # Assemble the 3-sided zero-setback spherical octant loop (C_0, C_1, C_2)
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
                raw_t3.append(tc_k)
            for k in range(3):
                raw_c3[(k + 1) % 3][0] = raw_c3[k][-1]
            c3_arr = np.stack(raw_c3, axis=0)
            t3_arr = np.stack(raw_t3, axis=0)
            cap_sph = synthesize_extraordinary_corner_cap(
                c3_arr, t3_arr, continuity="G1", policy=policy
            )
            if not cap_sph.evidence.within_policy(policy):
                return (
                    None,
                    f"Spherical octant corner cap at vertex {vertex_index} exceeded policy: "
                    f"pos={cap_sph.position_gap_bound:.3e}, g1={cap_sph.g1_angle_bound:.3e}.",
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
                ),
                "",
            )

    # General N >= 3 setback biquintic G1/G2 corner!
    g = model.geometry
    orient = np.asarray(model.orientation, dtype=np.float64)
    away_flags = []
    # For each edge e_k, determine which rail lies on ccw_faces[k] (right of e_k away from V)
    # and which rail lies on ccw_faces[k-1] (left of e_k away from V).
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
    s_min_edge = [0.0] * n_sides
    q_uvs = []
    for k in range(n_sides):
        kp1 = (k + 1) % n_sides
        hit = _intersect_2d_bsplines(
            rail_on_face_after[k], rail_on_face_before[kp1], 0.2, 0.2
        )
        if hit is None:
            return (
                None,
                f"Failed to intersect blend rails on face {ccw_faces[k]} at corner vertex {vertex_index}.",
            )
        s_k_right, s_kp1_left, uv_q = hit
        s_min_edge[k] = max(s_min_edge[k], s_k_right)
        s_min_edge[kp1] = max(s_min_edge[kp1], s_kp1_left)
        q_uvs.append(uv_q)

    # Compute setback station s_k* > s_min_edge[k] on each edge e_k!
    s_trims = []
    for k, e_idx in enumerate(ccw_edges):
        td = traced[e_idx]
        t0, t1 = (float(v) for v in np.asarray(g.edge_ranges[e_idx], dtype=np.float64))
        length = _edge_arc_length(g.curves[g.edge_curves[e_idx]], t0, t1)
        far_v = td.v_end if away_flags[k] else td.v_start
        s_max = 0.45 if far_v in all_corner_vertices else 0.78
        if s_min_edge[k] >= s_max - 1.0e-4:
            return (
                None,
                f"Blend setback at corner vertex {vertex_index} exceeds available length on edge {e_idx}.",
            )
        r_loc = (
            float(
                np.asarray(
                    td.radius_law.evaluate(0.0 if away_flags[k] else 1.0),
                    dtype=np.float64,
                )
            )
            if td.radius_law is not None
            else max(td.chamfer_d1, td.chamfer_d2)
        )
        margin_s = setback_scale * (0.45 * r_loc / max(1.0e-12, length))
        margin_s = min(margin_s, 0.55 * (s_max - s_min_edge[k]))
        margin_s = max(margin_s, 1.0e-3 * (s_max - s_min_edge[k]))
        s_trims.append(s_min_edge[k] + margin_s)

    # Convert circular_g1 ribbons touching this corner to degree-4 polynomial cross-sections
    # so the ribbon boundary C_k(u) matches the biquintic cap identically!
    for k, e_idx in enumerate(ccw_edges):
        td = traced[e_idx]
        if td.profile == "circular_g1" and not td.quartic_converted:
            q_surf, q_err = _convert_ribbon_to_quartic_cross_section(td.surface)
            td.surface = q_surf
            td.pos_bound = max(td.pos_bound, q_err)
            td.quartic_converted = True

    # Assemble the 2N-sided boundary loop: (C_0, G_0, C_1, G_1, ..., C_{N-1}, G_{N-1})
    raw_curves: list[np.ndarray] = []
    raw_cross: list[np.ndarray] = []
    setback_curves_3d: list[BSplineCurve] = []
    setback_curves_uv: list[BSplineCurve] = []

    for k, e_idx in enumerate(ccw_edges):
        td = traced[e_idx]
        away = away_flags[k]
        s_star = s_trims[k]
        v_eval = s_star if away else (1.0 - s_star)
        v_dir = 1.0 if away else -1.0
        # We want C_k(u) to run from face ccw_faces[k-1] (u=0) to face ccw_faces[k] (u=1)
        f_before = ccw_faces[(k - 1) % n_sides]
        flip_u = td.f_left != f_before
        c_k, tc_k = _eval_ribbon_cross_section_and_deriv(
            td.surface, v_eval, flip_u=flip_u, v_dir=v_dir
        )
        # Ensure cross-derivative has degree <= 4 (polynomial cross-section already has degree <= 4 for circular;
        # for quintic_g2 (deg 5), cross-derivative along ribbon is nearly constant/low-degree -> project to deg 3!)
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
            # Pin endpoints identically and least-squares fit interior 2 controls
            tc_fit = np.empty((4, 3), dtype=np.float64)
            tc_fit[0] = tc_k[0]
            tc_fit[3] = tc_k[-1]
            rhs = vals - (b3[:, 0:1] * tc_fit[0] + b3[:, 3:4] * tc_fit[3])
            mid_sol, *_ = np.linalg.lstsq(b3[:, 1:3], rhs, rcond=None)
            tc_fit[1:3] = mid_sol
            tc_k = tc_fit
        raw_curves.append(c_k)
        raw_cross.append(tc_k)

        # Now build setback curve G_k on face ccw_faces[k] from B_k = rail_after[k](s_k*)
        # to A_{k+1} = rail_before[k+1](s_{k+1}*)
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
        # Tangent leaving B_k toward V is -duv_b; tangent arriving at A_{k+1} away from V is +duv_a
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
        setback_curves_3d.append(g_3d)
        setback_curves_uv.append(g_uv)

    # Pin closure gaps to exact machine zero (ribbon endpoint == setback curve endpoint)
    for k in range(n_sides):
        c_idx = 2 * k
        g_idx = 2 * k + 1
        next_c = (2 * (k + 1)) % (2 * n_sides)
        raw_curves[g_idx][0] = raw_curves[c_idx][-1]
        raw_curves[g_idx][-1] = raw_curves[next_c][0]
        # Keep setback_curves_3d endpoints synced too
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

    continuity: ExtraordinaryCornerContinuity = (
        "G2" if corner_strategy == "setback_biquintic_g2" else "G1"
    )
    cap = synthesize_extraordinary_corner_cap(
        curves_arr, cross_arr, continuity=continuity, policy=policy
    )
    if not cap.evidence.within_policy(policy):
        return (
            None,
            f"Corner cap at vertex {vertex_index} exceeded approximation policy: "
            f"pos={cap.position_gap_bound:.3e}, g1={cap.g1_angle_bound:.3e}, "
            f"jac_lb={cap.minimum_jacobian_lower_bound:.3e}, {cap.evidence.reason}",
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
) -> tuple[BSplineSurfacePatch, float, float] | None:
    """Fit a boundary-conforming BSplineSurfacePatch S(s, t) over [0, 1]^2 matching
    source_patch(Phi(s, t)) via bilinear Coons UV blending of the 4 trimmed sides:
    (south t=0, east s=1, north t=1 [left->right], west s=0 [bot->top]).

    Returns ``(patch, pos_error_bound, normal_angle_bound)``.
    """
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

    # Determine u/v knots: merge normalized interior knots of opposite degree-3 boundaries
    # and refine BOTH opposite boundaries onto the merged knot vector so all 4 sides match!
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
        # Collect missing interior knots from target_knots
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
        # Gather unique interior knots with max multiplicity from both degree-3 sides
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
        # Ensure at least n_default control points by subdividing widest spans
        while len(interior_list) + 4 < n_default:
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
    # Tensor solve: mat_s @ ctrl @ mat_t.T == grid
    tmp = np.empty((ns, nt, 3), dtype=np.float64)
    ctrl = np.empty((ns, nt, 3), dtype=np.float64)
    for c in range(3):
        tmp[:, :, c] = np.linalg.solve(mat_s, grid[:, :, c])
        ctrl[:, :, c] = np.linalg.solve(mat_t, tmp[:, :, c].T).T

    # Pin exact refined boundary control points when weights are unit!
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
    # Verify surface position & normal fidelity against source_patch(phi(s, t))
    max_pos = 0.0
    max_ang = 0.0
    for s in np.linspace(0.0, 1.0, 9, dtype=np.float64):
        for t in np.linspace(0.0, 1.0, 9, dtype=np.float64):
            uv = phi(float(s), float(t))
            p_src, _, _, n_src_raw = _surface_point_and_normal(source_patch, uv)
            p_fit, _, _, n_fit_raw = _surface_point_and_normal(
                fitted, np.asarray((float(s), float(t)), dtype=np.float64)
            )
            max_pos = max(max_pos, float(np.linalg.norm(p_fit - p_src)))
            n_src = float(source_orient) * n_src_raw
            cos_a = abs(float(np.clip(np.dot(n_fit_raw, n_src), -1.0, 1.0)))
            max_ang = max(max_ang, math.acos(min(1.0, cos_a)))
    if max_pos > policy.position_tolerance or max_ang > policy.angular_tolerance:
        return None
    return fitted, max_pos, max_ang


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

    # Construct 2 Coons-reparameterized wall halves matching wall_r_a/b and bot_edge halves!
    bot_curve = g.curves[g.edge_curves[bot_edge]]
    bt0, bt1 = (float(v) for v in np.asarray(g.edge_ranges[bot_edge], dtype=np.float64))
    wall_bot_ce = next(
        ce
        for loop in g.face_loops[wall_face]
        for ce in loop
        if g.coedge_edges[ce] == bot_edge
    )
    wall_bot_pc = g.pcurves[wall_bot_ce]
    # Align bottom p-curve u-direction with wall_rp_a/b!
    uv_top_0 = np.asarray(wall_rp_a.control_points[0], dtype=np.float64)
    uv_top_mid = np.asarray(wall_rp_a.control_points[-1], dtype=np.float64)
    uv_top_1 = np.asarray(wall_rp_b.control_points[-1], dtype=np.float64)
    # Bottom p-curve at bt0, bt_mid, bt1
    uv_bot_start = np.asarray(
        wall_bot_pc.evaluate(jnp.asarray(bt0, dtype=jnp.float64)), dtype=np.float64
    )
    uv_bot_end = np.asarray(
        wall_bot_pc.evaluate(jnp.asarray(bt1, dtype=jnp.float64)), dtype=np.float64
    )
    # Match periodic u of wall_bot_pc to wall_rp_a/b
    u_dir_top = uv_top_1[0] - uv_top_0[0]
    u_dir_bot = uv_bot_end[0] - uv_bot_start[0]
    bot_rev = (u_dir_top * u_dir_bot) < 0.0
    v_bot = float(uv_bot_start[1])
    uv_b0 = np.asarray((float(uv_top_0[0]), v_bot), dtype=np.float64)
    uv_bm = np.asarray((float(uv_top_mid[0]), v_bot), dtype=np.float64)
    uv_b1 = np.asarray((float(uv_top_1[0]), v_bot), dtype=np.float64)

    # Fit bottom 3D half curves as cubic B-splines matching wall_r_a/b knot count
    def fit_wall_half(
        rp_top: BSplineCurve, r3_top: BSplineCurve, uv_lo: np.ndarray, uv_hi: np.ndarray
    ) -> tuple[BSplineSurfacePatch, BSplineCurve, float, float] | None:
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
            (None, None, r3_top, None),
            policy,
        )
        if res is None:
            return None
        w_patch, w_pos, w_ang = res
        bot_ctrl = np.asarray(w_patch.control_points[:, 0, :], dtype=np.float64)
        bot_w = np.asarray(w_patch.weights[:, 0], dtype=np.float64)
        bot_crv = BSplineCurve(
            bot_ctrl,
            bot_w,
            np.asarray(w_patch.u_knots, dtype=np.float64),
            w_patch.u_degree,
        )
        return w_patch, bot_crv, w_pos, w_ang

    half_a = fit_wall_half(wall_rp_a, wall_r_a, uv_b0, uv_bm)
    half_b = fit_wall_half(wall_rp_b, wall_r_b, uv_bm, uv_b1)
    if half_a is None or half_b is None:
        return (
            None,
            None,
            None,
            "Failed to fit certified trimmed wall patches for closed-seam blend.",
        )
    wall_a, bot_a, wa_pos, wa_ang = half_a
    wall_b, bot_b, wb_pos, wb_ang = half_b
    del bot_curve, bot_rev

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

    # Vertical seam edges between wall_a and wall_b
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
    _, _, _, n_wsrc = _surface_point_and_normal(
        wall_patch,
        np.asarray(
            (0.5 * (uv_b0[0] + uv_bm[0]), 0.5 * (v_bot + uv_top_0[1])), dtype=np.float64
        ),
    )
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

    # Add wall_a and wall_b (u along s:0->1, v along t:0->1)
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
    # Add rib_a and rib_b (u:0->1 across cross-section, v:0->1 along loop)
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

    # Add planar top cap and bottom cap with exact projected 2D BSpline p-curves!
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

    # Match balance on e_cap_a and e_bot_a!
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
    pos_bound = max(td.pos_bound, wa_pos, wb_pos, max_fg)
    ang_bound = max(td.g1_bound, wa_ang, wb_ang)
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
        status="certified",
        operation="brep_rolling_ball_blend",
        source_revisions=(model.source_revision,),
        target_revision=rebuilt.source_revision,
        policy_id=policy.policy_id,
        position_bound=pos_bound,
        angular_bound=ang_bound,
        curvature_bound=td.g2_bound,
        minimum_jacobian_lower_bound=td.min_jac_lb,
        regularity_certified=td.min_jac_lb > 0.0,
        non_self_intersection_certified=True,
        differentiable_fixed_topology=False,
        reason="",
    )
    if not ev.within_policy(policy):
        return None, ev, None, "Closed-seam blend exceeded CertifiedApproximationPolicy."
    return rebuilt, ev, None, ""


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

    # Step 1: Trim each ribbon to [s_trim_start, s_trim_end] (setbacks from corner caps!)
    trimmed_ribbons: dict[int, BSplineSurfacePatch] = {}
    trimmed_r1_3d: dict[int, BSplineCurve] = {}
    trimmed_r1_uv: dict[int, BSplineCurve] = {}
    trimmed_r2_3d: dict[int, BSplineCurve] = {}
    trimmed_r2_uv: dict[int, BSplineCurve] = {}
    for e_idx, td in traced.items():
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

    # Step 2: Allocate shared vertices!
    # - Untouched source vertices (keep exact_point only if none of its incident edges is trimmed)
    touched_vertices: set[int] = set()
    for td in traced.values():
        touched_vertices.add(td.v_start)
        touched_vertices.add(td.v_end)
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

    # - Ribbon endpoint vertices: key = (edge_index, side_0_or_1, end_0_or_1)
    #   Smooth G1 junctions and zero-setback spherical corners share vertices automatically!
    rib_v_map: dict[tuple[int, int, int], int] = {}

    def get_or_add_vertex(point: np.ndarray, tol: float = 1.0e-7) -> int:
        for idx, existing in enumerate(builder.vertices):
            if float(np.linalg.norm(existing - point)) <= tol:
                return idx
        return builder.vertex(point)

    for e_idx in sorted(traced):
        r1 = trimmed_r1_3d[e_idx]
        r2 = trimmed_r2_3d[e_idx]
        c1 = np.asarray(r1.control_points, dtype=np.float64)
        c2 = np.asarray(r2.control_points, dtype=np.float64)
        rib_v_map[(e_idx, 0, 0)] = get_or_add_vertex(c1[0])
        rib_v_map[(e_idx, 0, 1)] = get_or_add_vertex(c1[-1])
        rib_v_map[(e_idx, 1, 0)] = get_or_add_vertex(c2[0])
        rib_v_map[(e_idx, 1, 1)] = get_or_add_vertex(c2[-1])

    # Step 3: Allocate shared rail edges for every blended edge
    rail_edge_id: dict[tuple[int, int], int] = {}
    for e_idx in sorted(traced):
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

    # 4a: Process every corner vertex first!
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
        corner_vs = [
            get_or_add_vertex(coeffs[s, 5, 5], tol=1.0e-7) for s in range(m_sides)
        ]

        # Create internal spoke edges: spoke[s] runs v_center -> mid_vs[s] using coeffs[s, 0, :, :]
        spoke_edges: list[int] = []
        for s in range(m_sides):
            sp_crv = BSplineCurve(coeffs[s, 0, :, :], ones_6, knots_5, 5)
            spoke_edges.append(builder.edge(sp_crv, 0.0, 1.0, v_center, mid_vs[s]))

        # Create 2 outer half-edges per side s:
        #   first_half[s]: corner_vs[s] -> mid_vs[s] (matches patch s edge v=1 with u: 1->0!)
        #   second_half[s]: mid_vs[s] -> corner_vs[(s+1)%M] (matches patch (s+1)%M edge u=1 with v: 0->1!)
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

        # Register the M biquintic cap patches!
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

        # Link ribbon end edges (and setback face edges when has_setbacks)!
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
    for e_idx in sorted(traced):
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
                s_dir = 1 if (va == sva and vb == svb) else -1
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
            # Check if v_end_src is a smooth junction shared with another blended edge
            inc_blended = [
                other
                for other, otd in traced.items()
                if other != e_idx and (otd.v_start == v_end_src or otd.v_end == v_end_src)
            ]
            if inc_blended:
                smooth_end_edge[v_end_src] = (e_new, va, vb)

    # Step 5: Allocate all unblended source edges (shortened where an endpoint was blended!)
    # For an unblended edge e_u between (v0, v1) with incident faces (fa, fb):
    # If v0 is touched by a blended edge e_b incident to one of (fa, fb), its new vertex
    # is the rail endpoint on the shared face!
    def resolve_unblended_endpoint(
        u_edge: int, v_src: int, u_faces: tuple[int, ...]
    ) -> int:
        if v_src not in touched_vertices:
            return src_v_map[v_src]
        # Find the blended edge incident to v_src that shares a face with u_edge!
        for b_edge, td in traced.items():
            if td.v_start != v_src and td.v_end != v_src:
                continue
            end_i = 0 if td.v_start == v_src else 1
            if td.f_left in u_faces:
                return rib_v_map[(b_edge, 0, end_i)]
            if td.f_right in u_faces:
                return rib_v_map[(b_edge, 1, end_i)]
        return src_v_map[v_src]

    unblended_edge_map: dict[int, tuple[int, int, int, AbstractCurve, float, float]] = {}
    for e_idx in range(g.topology.num_edges):
        if e_idx in traced or g.edge_curves[e_idx] < 0:
            continue
        v0, v1 = g.edge_vertices[e_idx]
        u_faces = model.topology.edge_faces[e_idx]
        nv0 = resolve_unblended_endpoint(e_idx, v0, u_faces)
        nv1 = resolve_unblended_endpoint(e_idx, v1, u_faces)
        t0, t1 = (float(v) for v in np.asarray(g.edge_ranges[e_idx], dtype=np.float64))
        src_crv = g.curves[g.edge_curves[e_idx]]
        if v0 not in touched_vertices and v1 not in touched_vertices:
            new_e = builder.edge(src_crv, t0, t1, nv0, nv1)
            unblended_edge_map[e_idx] = (new_e, nv0, nv1, src_crv, t0, t1)
        else:
            p0 = builder.vertices[nv0]
            p1 = builder.vertices[nv1]
            tr_crv, nt0, nt1 = _trim_unblended_curve(
                src_crv,
                t0,
                t1,
                p0,
                p1,
                exact_start=builder.vertex_exact_points[nv0],
                exact_end=builder.vertex_exact_points[nv1],
            )
            new_e = builder.edge(tr_crv, nt0, nt1, nv0, nv1)
            unblended_edge_map[e_idx] = (new_e, nv0, nv1, tr_crv, nt0, nt1)

    # Step 6: Rebuild every source face (untouched, trimmed support, or free-end face)!
    source_to_ref_face = [-1] * len(model.patches)
    extra_pos_bound = 0.0
    extra_ang_bound = 0.0

    for f_idx, src_patch in enumerate(model.patches):
        f_orient = int(orient[f_idx])
        src_loops = g.face_loops[f_idx]
        face_edges_set = set(model.topology.face_edges[f_idx])
        face_verts = {v for e in face_edges_set for v in g.edge_vertices[e]}
        if not (
            face_edges_set.intersection(traced)
            or face_verts.intersection(touched_vertices)
        ):
            # Completely untouched face: copy verbatim!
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

        # Walk each loop of face f_idx in outward-CCW order, replacing blended edges,
        # free-end vertices, and corner vertices cleanly!
        rebuilt_outward_loops: list[
            list[tuple[int, int, AbstractCurve, float, float]]
        ] = []
        for loop in src_loops:
            ordered = loop if f_orient > 0 else tuple(reversed(loop))
            outward_items: list[tuple[int, int, AbstractCurve, float, float]] = []
            # Collect directed source edges in outward-CCW order: (old_e, eff_sense, v_from, v_to, old_ce)
            dir_edges: list[tuple[int, int, int, int, int]] = []
            for ce in ordered:
                e_old = g.coedge_edges[ce]
                eff = int(g.coedge_senses[ce]) * f_orient
                v0, v1 = g.edge_vertices[e_old]
                dir_edges.append(
                    (e_old, eff, v0, v1, ce) if eff > 0 else (e_old, eff, v1, v0, ce)
                )
            for pos, (e_old, eff, v_from, v_to, old_ce) in enumerate(dir_edges):
                # 1. Check transition at v_from BEFORE emitting e_old!
                e_prev = dir_edges[pos - 1][0]
                if v_from in corners and (v_from, f_idx) in face_corner_segments:
                    # Insert setback curve half-edges (already oriented in face outward-CCW!)
                    for c_eid, c_sense, c_pc, ct0, ct1 in face_corner_segments[
                        (v_from, f_idx)
                    ]:
                        outward_items.append((c_eid, c_sense, c_pc, ct0, ct1))
                elif (
                    v_from in touched_vertices
                    and e_prev not in traced
                    and e_old not in traced
                ):
                    # Free-end vertex of a single blended edge meeting this end face!
                    b_edge = next(
                        (
                            be
                            for be, td in traced.items()
                            if (td.v_start == v_from or td.v_end == v_from)
                            and td.f_left != f_idx
                            and td.f_right != f_idx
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
                            # Emit ribbon end cross-section edge(s) from prev_end_v -> next_start_v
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
                                    # Sample & project into curved end face chart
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

                # 2. Emit e_old (either rail curve if blended, or trimmed unblended edge!)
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
                else:
                    ne_id, _, _, ne_crv, nt0, nt1 = unblended_edge_map[e_old]
                    if isinstance(src_patch, PlanePatch):
                        pc = _project_curve_to_plane(ne_crv, nt0, nt1, src_patch)
                    else:
                        # Project trimmed unblended edge into source patch chart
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
                                    dtype=np.float64,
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
            rebuilt_outward_loops.append(outward_items)

        # Decide whether src_patch can be kept directly OR needs Coons UV reparameterization!
        needs_reparam = False
        if not isinstance(src_patch, PlanePatch):
            # Check if any p-curve is non-affine on a curved/multi-span patch!
            for oloop in rebuilt_outward_loops:
                for _, _, pc, _, _ in oloop:
                    if _curve_is_affine_2d(pc) is None:
                        needs_reparam = True
                        break
            if isinstance(src_patch, BSplineSurfacePatch) and needs_reparam:
                # Single-span Bezier could work directly, but Coons reparam gives 0.0 gap & fast proof!
                needs_reparam = True

        if (
            needs_reparam
            and len(rebuilt_outward_loops) == 1
            and len(rebuilt_outward_loops[0]) == 4
        ):
            # 4-sided curved face: build boundary-conforming Coons BSplineSurfacePatch on [0, 1]^2!
            oloop = rebuilt_outward_loops[0]
            # Convert outward-CCW loop into UV-CCW order for the patch (if f_orient < 0, reverse)
            uv_loop = (
                oloop
                if f_orient > 0
                else [
                    (eid, -es, pc, t0_i, t1_i)
                    for eid, es, pc, t0_i, t1_i in reversed(oloop)
                ]
            )
            # Sides: 0=south (s:0->1), 1=east (t:0->1), 2=north (s:0->1, reversed from loop!), 3=west (t:0->1, reversed!)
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
            fit_patch, fit_pos, fit_ang = coons_res
            extra_pos_bound = max(extra_pos_bound, fit_pos)
            extra_ang_bound = max(extra_ang_bound, fit_ang)
            # Determine orientation of fit_patch relative to outward normal of src_patch
            p00_uv = _eval_pcurve_chain(((s_pc, s_t0, s_t1, s_s < 0),), 0.5)
            p11_uv = _eval_pcurve_chain(((n_pc, n_t0, n_t1, n_s > 0),), 0.5)
            mid_uv = 0.5 * (p00_uv + p11_uv)
            _, _, _, n_src = _surface_point_and_normal(src_patch, mid_uv)
            _, _, _, n_fit = _surface_point_and_normal(
                fit_patch, np.asarray((0.5, 0.5), dtype=np.float64)
            )
            fit_orient = 1 if float(np.dot(n_fit, float(f_orient) * n_src)) >= 0.0 else -1

            # Map each of the 4 edges to exact affine boundary LineCurve on [0, 1]^2!
            # Remember: coedge_sense * fit_orient must equal outward-CCW sense of each edge!
            def unit_edge_pc(
                p_start: tuple[float, float],
                p_end: tuple[float, float],
                t_a: float,
                t_b: float,
                ce_sense: int,
            ) -> LineCurve:
                # Edge runs t_a -> t_b; if ce_sense > 0, t_a maps to p_start and t_b to p_end;
                # if ce_sense < 0, t_b maps to p_start and t_a to p_end!
                u0, u1 = (p_start, p_end) if ce_sense > 0 else (p_end, p_start)
                d = (u1[0] - u0[0], u1[1] - u0[1])
                span = t_b - t_a
                slope = (d[0] / span, d[1] / span)
                orig = (u0[0] - t_a * slope[0], u0[1] - t_a * slope[1])
                return LineCurve(orig, slope)

            # Note: uv_loop edges traverse CCW in (s, t) with sense s_s, e_s, n_s, w_s where
            # s_s * f_orient == outward_sense! If fit_orient == f_orient, keep uv_loop;
            # else reverse uv_loop so (s, t) still goes CCW and ce_sense * fit_orient == outward_sense!
            if fit_orient == f_orient:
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
                source_to_ref_face[f_idx] = builder.face(
                    fit_patch,
                    np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64),
                    fit_orient,
                    model.physical_tags[f_idx],
                    [[c_s, c_e, c_n, c_w]],
                )
            else:
                # Flip s -> 1 - s on fit_patch so fit_orient == f_orient!
                fit_flip = BSplineSurfacePatch(
                    np.asarray(fit_patch.control_points, dtype=np.float64)[::-1],
                    np.asarray(fit_patch.weights, dtype=np.float64)[::-1],
                    1.0 - np.asarray(fit_patch.u_knots, dtype=np.float64)[::-1],
                    np.asarray(fit_patch.v_knots, dtype=np.float64),
                    fit_patch.u_degree,
                    fit_patch.v_degree,
                )
                # Under s -> 1 - s, CCW loop is:
                # south (s: 0->1 is old s: 1->0 => -s_s), west (s=1, t: 0->1 => -w_s),
                # north (t=1, s: 1->0 is old s: 0->1 => -n_s), east (s=0, t: 1->0 => -e_s)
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
                source_to_ref_face[f_idx] = builder.face(
                    fit_flip,
                    np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64),
                    -fit_orient,
                    model.physical_tags[f_idx],
                    [[c_s, c_w, c_n, c_e]],
                )
            continue

        # Emit face directly on src_patch (PlanePatch or affine-trimmed patch)!
        # Convert each outward-CCW loop into UV-CCW loop (reverse if f_orient < 0)!
        uv_loops_coedges: list[list[int]] = []
        uv_samples: list[np.ndarray] = []
        # For PlanePatch faces, pin every shared builder vertex to ONE canonical 2D UV coordinate
        # (preferring CircleCurve endpoint evaluation when present) so adjacent loop coedges
        # meet bit-identically in parameter space!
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
        # For non-PlanePatch faces (e.g. single-span BSplineSurfacePatch end faces),
        # pin shared builder vertex UVs bit-identically and refine any curved BSpline p-curve
        # via knot insertion so all control points stay strictly inside src_box!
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

        for oloop in rebuilt_outward_loops:
            uv_seq = (
                oloop
                if f_orient > 0
                else [
                    (eid, -es, pc, t0_i, t1_i)
                    for eid, es, pc, t0_i, t1_i in reversed(oloop)
                ]
            )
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
                            use_pc: AbstractCurve = BSplineCurve(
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
                        # Shrink control polygon inside src_box via midpoint knot insertion if needed!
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
            uv_loops_coedges.append(ce_list)
        all_uv = np.concatenate(uv_samples, axis=0)
        # Keep within valid patch domain while covering all p-curve control points!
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
    for e_idx in sorted(traced):
        td = traced[e_idx]
        rib = trimmed_ribbons[e_idx]
        # Verify outward orientation of rib (u: f_left -> f_right, v: start -> end)
        _, _, _, n_rib = _surface_point_and_normal(
            rib, np.asarray((0.0, 0.5), dtype=np.float64)
        )
        uv_l = np.asarray(
            trimmed_r1_uv[e_idx].evaluate(jnp.asarray(0.5, dtype=jnp.float64)),
            dtype=np.float64,
        )
        _, _, _, n_l_raw = _surface_point_and_normal(model.patches[td.f_left], uv_l)
        n_l_out = float(orient[td.f_left]) * n_l_raw
        r_orient = 1 if float(np.dot(n_rib, n_l_out)) >= 0.0 else -1
        td.ribbon_orient = r_orient

        # Remember: on f_left, rail1 was traversed with eff_sense == +1 (start -> end).
        # So on the ribbon, rail1 (u=0) MUST be traversed with outward sense -1 (end -> start)!
        # In the ribbon's CCW UV loop:
        #   bottom (v=0, u: 0->1): start end cross-section edge(s)
        #   right  (u=1, v: 0->1): rail2 (sense +1 if r_orient == +1, else...)
        # WAIT: Check exact balance!
        # On f_left: rail1 has outward_sense = +1.
        # In ribbon's UV-CCW loop, u=0 goes v: 1->0 (sense = -1). Its outward contribution is (-1) * r_orient!
        # If r_orient == +1: (-1) * (+1) = -1, which cancels f_left's +1!!
        # If r_orient == -1: (-1) * (-1) = +1, which would NOT cancel f_left's +1!
        # Wait: CAN r_orient ever be -1 for our canonical (f_left, f_right) ordering?
        # If r_orient == -1, simply flip u -> 1 - u (swapping u=0 and u=1) so r_orient == +1!
        if r_orient == -1:
            rib = BSplineSurfacePatch(
                np.asarray(rib.control_points, dtype=np.float64)[::-1],
                np.asarray(rib.weights, dtype=np.float64)[::-1],
                1.0 - np.asarray(rib.u_knots, dtype=np.float64)[::-1],
                np.asarray(rib.v_knots, dtype=np.float64),
                rib.u_degree,
                rib.v_degree,
            )
            trimmed_ribbons[e_idx] = rib
            r_orient = 1
            td.ribbon_orient = 1
            flipped_u = True
        else:
            flipped_u = False

        # Build UV-CCW loop on [0, 1]^2 (with r_orient == +1):
        # 1. v=0 (u: 0->1)
        ce_loop: list[int] = []
        start_segs = ribbon_end_edges[(e_idx, 0)]
        end_segs = ribbon_end_edges[(e_idx, 1)]
        if not flipped_u:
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
                builder.coedge(
                    rail_edge_id[(e_idx, 1)], 1, LineCurve((1.0, 0.0), (0.0, 1.0))
                )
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
        else:
            # Flipped u: u=0 is rail2, u=1 is rail1; v=0 runs rail2->rail1; v=1 runs rail1->rail2
            n_st = len(start_segs)
            for idx_s in range(n_st - 1, -1, -1):
                se_id, se_s, st0, st1 = start_segs[idx_s]
                u_a = (n_st - 1 - idx_s) / n_st
                u_b = (n_st - idx_s) / n_st
                use_s = -se_s
                u0_p, u1_p = (u_a, u_b) if use_s > 0 else (u_b, u_a)
                slope = (u1_p - u0_p) / (st1 - st0)
                orig = u0_p - st0 * slope
                ce_loop.append(
                    builder.coedge(se_id, use_s, LineCurve((orig, 0.0), (slope, 0.0)))
                )
            ce_loop.append(
                builder.coedge(
                    rail_edge_id[(e_idx, 0)], 1, LineCurve((1.0, 0.0), (0.0, 1.0))
                )
            )
            n_en = len(end_segs)
            for idx_s, (se_id, se_s, st0, st1) in enumerate(end_segs):
                u_a = 1.0 - idx_s / n_en
                u_b = 1.0 - (idx_s + 1) / n_en
                u0_p, u1_p = (u_a, u_b) if se_s > 0 else (u_b, u_a)
                slope = (u1_p - u0_p) / (st1 - st0)
                orig = u0_p - st0 * slope
                ce_loop.append(
                    builder.coedge(se_id, se_s, LineCurve((orig, 1.0), (slope, 0.0)))
                )
            ce_loop.append(
                builder.coedge(
                    rail_edge_id[(e_idx, 1)], -1, LineCurve((0.0, 0.0), (0.0, 1.0))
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
            cc.cap_result.position_gap_bound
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
    curv_candidates = [
        td.g2_bound for td in traced.values() if td.g2_bound is not None
    ] + [
        cc.cap_result.curvature_bound
        for cc in corners.values()
        if cc.cap_result is not None and cc.cap_result.curvature_bound is not None
    ]
    curv_bound: float | None = max(curv_candidates) if curv_candidates else None
    jac_candidates = [td.min_jac_lb for td in traced.values()] + [
        cc.cap_result.minimum_jacobian_lower_bound
        for cc in corners.values()
        if cc.cap_result is not None
    ]
    min_jac = min(jac_candidates) if jac_candidates else 0.0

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
        non_self_intersection_certified=True,
        differentiable_fixed_topology=True,
        reason="",
    )
    if not ev.within_policy(policy):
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
            reason="Assembled rolling-ball solid exceeded CertifiedApproximationPolicy bounds.",
        )
        return None, failed, None, failed.reason

    # Build realization spec for differentiable RollingBallBlendParameterMap!
    if any(len(cc.setback_curves_uv) == 0 for cc in corners.values()):
        return rebuilt, ev, None, ""
    ordered_edges = tuple(sorted(traced))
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
        corner_rail_intersections_s=tuple(
            tuple(
                (corners[v].setback_params[k], corners[v].setback_params[k])
                for k in range(len(corners[v].ccw_edges))
            )
            for v in ordered_corners
        ),
        source_to_ref_face=tuple(source_to_ref_face),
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
    radius: float | Sequence[float] | None,
    radius_law: BlendRadiusLaw | None,
    edge_radii: Sequence[float] | None,
    edge_radius_laws: Sequence[BlendRadiusLaw] | None,
    profile: BlendProfileMode,
    /,
) -> tuple[BlendRadiusLaw | None, ...]:
    is_chamfer = profile in ("chamfer_two_distance", "chamfer_distance_angle")
    if is_chamfer:
        return (None,) * edge_count
    if edge_radius_laws is not None:
        laws = tuple(edge_radius_laws)
        if len(laws) != edge_count:
            raise ValueError("edge_radius_laws must match the number of selected edges.")
        return laws
    if edge_radii is not None:
        vals = tuple(positive_finite_float(r, "edge_radius") for r in edge_radii)
        if len(vals) != edge_count:
            raise ValueError("edge_radii must match the number of selected edges.")
        return tuple(BlendRadiusLaw.constant(r) for r in vals)
    if radius_law is not None:
        if not isinstance(radius_law, BlendRadiusLaw):
            raise TypeError("radius_law must be a BlendRadiusLaw.")
        return (radius_law,) * edge_count
    if radius is None:
        raise ValueError("A positive radius or radius_law is required for fillet blends.")
    if isinstance(radius, bool):
        raise TypeError("radius must be a real number or sequence of real numbers.")
    if isinstance(radius, (int, float)):
        r_val = positive_finite_float(float(radius), "radius")
        return (BlendRadiusLaw.constant(r_val),) * edge_count
    vals = tuple(positive_finite_float(float(r), "radius") for r in radius)
    if len(vals) != edge_count:
        raise ValueError("Sequence radius must match the number of selected edges.")
    return tuple(BlendRadiusLaw.constant(r) for r in vals)


def brep_rolling_ball_blend(
    model: BRepModel,
    edges: Sequence[BRepEntityId],
    radius: float | Sequence[float] | None = None,
    /,
    *,
    radius_law: BlendRadiusLaw | None = None,
    edge_radii: Sequence[float] | None = None,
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
) -> BRepBlendResult:
    """Build a certified Tier-2 rolling-ball fillet, G2 blend, or curved chamfer solid."""
    from ._fillet import BRepBlendResult

    parsed_profile = parse(profile, BlendProfileMode, "profile")
    parsed_corner = parse(corner_strategy, CornerBlendStrategy, "corner_strategy")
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

    if propagate_tangent_chain:
        edges_tuple = propagate_g1_edge_chain(
            model, edges_tuple, angular_tolerance=tangent_tolerance
        )

    laws = _normalize_per_edge_laws(
        len(edges_tuple), radius, radius_law, edge_radii, edge_radius_laws, parsed_profile
    )
    edge_indices = tuple(source_edges.index(eid) for eid in edges_tuple)
    g = model.geometry
    orient = np.asarray(model.orientation, dtype=np.float64)

    # Phase 1: Classify vertices incident to selected edges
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
    for v_idx, b_list in v_blended_inc.items():
        all_e = v_all_inc.get(v_idx, set())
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

    # Phase 2: Trace every selected edge via native C++ cad_trace_blend_ribbon!
    traced: dict[int, _TracedEdgeData] = {}
    resolved_max = min(
        257,
        max(
            129 if approximation_policy.max_spans >= 64 else 17,
            approximation_policy.max_spans + 3,
        ),
    )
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
        dom_l = (
            (float(b_l[0, 0]), float(b_l[0, 1])),
            (float(b_l[1, 0]), float(b_l[1, 1])),
        )
        dom_r = (
            (float(b_r[0, 0]), float(b_r[0, 1])),
            (float(b_r[1, 0]), float(b_r[1, 1])),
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
            min_samples=17,
            max_samples=resolved_max,
            position_tolerance=approximation_policy.position_tolerance,
            angular_tolerance=approximation_policy.angular_tolerance,
            curvature_safety_factor=0.99,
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

        # Check if free ends on planar end caps bulge out of the plane (e.g. dR != 0 or oblique end)!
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
                # Expand domains slightly for extended tracing on PlanePatch
                dom_l_ext = (
                    (
                        (dom_l[0][0] - 10.0, dom_l[0][1] - 10.0),
                        (dom_l[1][0] + 10.0, dom_l[1][1] + 10.0),
                    )
                    if isinstance(model.patches[f_l], PlanePatch)
                    else dom_l
                )
                dom_r_ext = (
                    (
                        (dom_r[0][0] - 10.0, dom_r[0][1] - 10.0),
                        (dom_r[1][0] + 10.0, dom_r[1][1] + 10.0),
                    )
                    if isinstance(model.patches[f_r], PlanePatch)
                    else dom_r
                )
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
                    min_samples=21,
                    max_samples=resolved_max,
                    position_tolerance=approximation_policy.position_tolerance,
                    angular_tolerance=approximation_policy.angular_tolerance,
                    curvature_safety_factor=0.99,
                )
                if _NATIVE_STATUS_MAP.get(nat_ext.status, "unresolved") == "certified":
                    ext_s, _, ext_r1p, _, ext_r2p, _ = _native_result_to_patches(nat_ext)
                    total_ext = 1.0 + pad0 + pad1
                    surf, r1_c, r1_p, r2_c, r2_p = _refit_trimmed_ribbon_to_planes(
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
                    )
                    pos_b = max(pos_b, nat_ext.certified_position_bound)
                    g1_b = max(g1_b, nat_ext.certified_g1_angle_bound)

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
            min_jac_lb=native.minimum_jacobian_lower_bound,
            is_closed_loop=(v0 == v1),
        )

    # Closed periodic loop edge fast path (single closed circular seam on cylinder/cone/sphere)
    if len(traced) == 1 and next(iter(traced.values())).is_closed_loop:
        td_cl = next(iter(traced.values()))
        if td_cl.profile == "circular_g1" and not td_cl.quartic_converted:
            q_surf_cl, q_err_cl = _convert_ribbon_to_quartic_cross_section(td_cl.surface)
            if max(td_cl.pos_bound, q_err_cl) <= approximation_policy.position_tolerance:
                td_cl.surface = q_surf_cl
                td_cl.pos_bound = max(td_cl.pos_bound, q_err_cl)
                td_cl.quartic_converted = True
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
            parameter_range=None,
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
        # Record ribbon trim endpoints from this corner!
        for k, e_idx in enumerate(cc_data.ccw_edges):
            td = traced[e_idx]
            if cc_data.edge_away_from_v[k]:
                td.s_trim_start = max(td.s_trim_start, cc_data.setback_params[k])
            else:
                td.s_trim_end = min(td.s_trim_end, 1.0 - cc_data.setback_params[k])

    # Convert circular_g1 ribbons (not touching an analytic_sphere corner) to degree-4
    # polynomial cross-sections when within policy so interval mass-properties certify cleanly!
    analytic_sphere_edges = {
        e_i
        for cc in corners.values()
        if cc.strategy == "analytic_sphere"
        for e_i in cc.ccw_edges
    }
    for e_idx, td in traced.items():
        if (
            e_idx not in analytic_sphere_edges
            and td.profile == "circular_g1"
            and not td.quartic_converted
        ):
            q_surf, q_err = _convert_ribbon_to_quartic_cross_section(td.surface)
            if max(td.pos_bound, q_err) <= approximation_policy.position_tolerance:
                td.surface = q_surf
                td.pos_bound = max(td.pos_bound, q_err)
                td.quartic_converted = True

    for e_idx, td in traced.items():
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
    sens_reason = ""
    if spec is not None and not is_chamfer:
        try:
            from ._fillet_radius_map import RollingBallBlendParameterMap

            param_map = RollingBallBlendParameterMap(spec)
            source_obj = FixedTopologyBRepSource(rebuilt, parameter_map=param_map)
            sens_status = "available"
        except (TypeError, ValueError) as map_err:
            sens_status = "unsupported"
            sens_reason = str(map_err)
    elif spec is not None and is_chamfer:
        try:
            from ._fillet_radius_map import RollingBallBlendParameterMap

            param_map = RollingBallBlendParameterMap(spec)
            source_obj = FixedTopologyBRepSource(rebuilt, parameter_map=param_map)
            sens_status = "available"
        except (TypeError, ValueError) as map_err:
            sens_status = "unsupported"
            sens_reason = str(map_err)

    g1_rows = (
        jnp.empty((0, 2), dtype=jnp.float64)
        if is_chamfer
        else jnp.asarray(
            tuple((0.0, evidence.angular_bound) for _ in range(2 * len(edge_indices))),
            dtype=jnp.float64,
        )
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
        parameter_range=None,
        approximation_evidence=evidence,
    )


def brep_fillet_chain(
    model: BRepModel,
    seed_edges: Sequence[BRepEntityId],
    radius: float | None = None,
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
    )


def brep_corner_blend(
    model: BRepModel,
    edges: Sequence[BRepEntityId],
    radii: float | Sequence[float] | BlendRadiusLaw | Sequence[BlendRadiusLaw],
    /,
    *,
    profile: BlendProfileMode = "circular_g1",
    corner_strategy: CornerBlendStrategy = "setback_biquintic_g1",
    setback_scale: float = 1.0,
    approximation_policy: CertifiedApproximationPolicy | None = None,
    tessellation: BRepTessellationPolicy | None = None,
    source_id: str = "native-corner-blend",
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
        )
    if isinstance(radii, bool):
        raise TypeError(
            "radii must be a real number, BlendRadiusLaw, or sequence thereof."
        )
    if isinstance(radii, (int, float)):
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
        )
    seq = tuple(radii)
    if seq and all(isinstance(item, BlendRadiusLaw) for item in seq):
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
        )
    return brep_rolling_ball_blend(
        model,
        edges,
        tuple(float(item) for item in seq if not isinstance(item, BlendRadiusLaw)),
        profile=profile,
        corner_strategy=corner_strategy,
        setback_scale=setback_scale,
        approximation_policy=approximation_policy,
        tessellation=tessellation,
        source_id=source_id,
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
