#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Differentiable road-surface queries, jounce/droop suspension, and compliance LUTs."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import final, Literal, Protocol, runtime_checkable

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._admissibility import (
    AdmissibilityHeader,
    AdmissibilityReason,
    domain_guard,
    DOMAIN_REASON_SHIFT,
    evaluate_regime_watch,
    reason_bits_where,
    RegimeWatchSpec,
    safe_norm,
    switch_clip,
    switch_maximum,
    switch_where,
    SwitchDeclaration,
    ValidityReport,
)
from ..._dtype_names import inexact_result_type
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._interpolation._spline_table import (
    AxisInterpolationScheme,
    PreparedSplineTable,
    SplineAxisLocation,
    SplineAxisSpec,
    SplineTablePlan,
)
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import (
    canonical_identifier,
    finite_real_scalar,
    integer,
    positive_finite_float,
    positive_integer,
)
from ...typing import (
    Bool,
    checked,
    ConvertibleToArray,
    Float,
    Float64,
    Identifier,
    Scalar,
    Size,
)
from ...units import METER, ONE
from ._tire import WheelDim


_SUSP_REASON_INVALID_PARAMS = 1 << (DOMAIN_REASON_SHIFT + 0)
_SUSP_REASON_BUMP_STOP_PENETRATION = 1 << (DOMAIN_REASON_SHIFT + 1)
_HIGHEST = jax.lax.Precision.HIGHEST


type RoadSurfaceCallable = Callable[
    [Array, Array, Array], tuple[Array, Array, Array, Array, Array]
]


@runtime_checkable
class RoadSurfaceQuery(Protocol):
    """Protocol for analytic or scene-sweep road-surface ray queries."""

    def query_ray(
        self,
        origins: Array,
        directions: Array,
        max_distances: Array,
        /,
    ) -> tuple[Array, Array, Array, Array, Array]:
        """Return ``(hit, distance, contact_point, normal, surface_friction)``."""
        ...


type RoadSurface = RoadSurfaceQuery | RoadSurfaceCallable


def _as_real_float(value: ConvertibleToArray, name: str, /) -> Array:
    arr = jnp.asarray(value)
    if (
        arr.dtype == jnp.bool_
        or jnp.issubdtype(arr.dtype, jnp.complexfloating)
        or not jnp.issubdtype(arr.dtype, jnp.number)
    ):
        raise TypeError(f"{name} must be real-valued, got dtype {arr.dtype}.")
    if not jnp.issubdtype(arr.dtype, jnp.floating):
        arr = arr.astype(inexact_result_type(arr))
    return arr


def _as_bool_array(value: ArrayLike, name: str, /) -> Array:
    arr = jnp.asarray(value)
    if arr.dtype != jnp.bool_:
        raise TypeError(f"{name} must have boolean dtype, got {arr.dtype}.")
    return arr


def _validate_host_1d_array(
    value: Array,
    name: str,
    *,
    strictly_positive: bool = False,
    nonnegative: bool = False,
    upper_bound: float | None = None,
) -> np.ndarray:
    if isinstance(value, jax.core.Tracer):
        raise TypeError(f"{name} must be concrete on host during plan creation.")
    arr = np.asarray(jax.device_get(value), dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite.")
    if strictly_positive and bool(np.any(arr <= 0.0)):
        raise ValueError(f"{name} must be strictly positive.")
    if nonnegative and bool(np.any(arr < 0.0)):
        raise ValueError(f"{name} must be nonnegative.")
    if upper_bound is not None and bool(np.any(arr > upper_bound)):
        raise ValueError(f"{name} must not exceed {upper_bound}.")
    return arr


def query_road_surface(
    surface: RoadSurface,
    origins: Array,
    directions: Array,
    max_distances: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Dispatch a batched wheel ray query to a ``RoadSurfaceQuery`` or sweep callable."""
    if isinstance(surface, RoadSurfaceQuery):
        return surface.query_ray(origins, directions, max_distances)
    if callable(surface):
        return surface(origins, directions, max_distances)
    raise TypeError(
        "road_surface must implement RoadSurfaceQuery or be a scene-sweep callable."
    )


@final
class PlanarRoadSurface(StrictModule, NonTrainableState):
    """Analytic infinite planar road surface supporting flat and inclined grades."""

    __strict_contract__ = True

    point: Float64[Literal[3]]
    normal: Float64[Literal[3]]
    surface_friction: Float64[Scalar]
    surface_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        *,
        point: ConvertibleToArray = (0.0, 0.0, 0.0),
        normal: ConvertibleToArray = (0.0, 0.0, 1.0),
        surface_friction: float = 1.0,
        surface_id: str | None = None,
    ) -> None:
        pt = np.asarray(point, dtype=np.float64)
        nrm = np.asarray(normal, dtype=np.float64)
        if pt.shape != (3,) or not np.all(np.isfinite(pt)):
            raise ValueError("PlanarRoadSurface point must be a finite 3-vector.")
        if nrm.shape != (3,) or not np.all(np.isfinite(nrm)):
            raise ValueError("PlanarRoadSurface normal must be a finite 3-vector.")
        norm_val = float(np.linalg.norm(nrm))
        if norm_val <= 0.0:
            raise ValueError("PlanarRoadSurface normal must be nonzero.")
        unit_n = nrm / norm_val
        mu = positive_finite_float(surface_friction, "surface_friction")
        generated_id = canonical_fingerprint(
            {
                "kind": "planar-road-surface",
                "point": pt,
                "normal": unit_n,
                "surface_friction": mu,
            }
        )
        self.point = jnp.asarray(pt, dtype=jnp.float64)
        self.normal = jnp.asarray(unit_n, dtype=jnp.float64)
        self.surface_friction = jnp.asarray(mu, dtype=jnp.float64)
        self.surface_id = (
            generated_id
            if surface_id is None
            else canonical_identifier(surface_id, "surface_id")
        )

    @classmethod
    def from_incline(
        cls,
        grade_angle_rad: float,
        /,
        *,
        surface_friction: float = 1.0,
        point: ConvertibleToArray = (0.0, 0.0, 0.0),
        surface_id: str | None = None,
    ) -> PlanarRoadSurface:
        """Build an inclined planar road ascending along ``+X`` by ``grade_angle_rad``."""
        theta = finite_real_scalar(grade_angle_rad, "grade_angle_rad")
        if abs(theta) >= 0.49 * math.pi:
            raise ValueError("grade_angle_rad magnitude must be strictly less than pi/2.")
        normal = (-math.sin(theta), 0.0, math.cos(theta))
        return cls(
            point=point,
            normal=normal,
            surface_friction=surface_friction,
            surface_id=surface_id,
        )

    def query_ray(
        self,
        origins: Array,
        directions: Array,
        max_distances: Array,
        /,
    ) -> tuple[Array, Array, Array, Array, Array]:
        """Intersect wheel suspension rays with this analytic road plane."""
        dtype = origins.dtype
        num_wheels = origins.shape[0]
        pt = self.point.astype(dtype)[None, :]
        nrm = self.normal.astype(dtype)[None, :]
        nrm_batch = jnp.broadcast_to(nrm, (num_wheels, 3))
        eps = jnp.asarray(1.0e-9, dtype=dtype)
        neg_one = jnp.asarray(-1.0, dtype=dtype)

        denom = jnp.sum(directions * nrm, axis=-1)
        approaching = denom < -eps
        safe_denom = domain_guard(approaching, denom, neg_one)
        raw_dist = jnp.sum((pt - origins) * nrm, axis=-1) / safe_denom
        hit = approaching & (raw_dist <= max_distances)
        dist = jnp.where(hit, raw_dist, max_distances)
        contact_pt = origins + dist[:, None] * directions
        friction = jnp.broadcast_to(self.surface_friction.astype(dtype), (num_wheels,))
        return hit, dist, contact_pt, nrm_batch, friction

    def __call__(
        self,
        origins: Array,
        directions: Array,
        max_distances: Array,
        /,
    ) -> tuple[Array, Array, Array, Array, Array]:
        return self.query_ray(origins, directions, max_distances)


def _eval_heightfield_and_gradient(
    table: PreparedSplineTable,
    x: Array,
    y: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    dtype = x.dtype
    x_lo, x_hi = table.axes[0].readable_bounds
    y_lo, y_hi = table.axes[1].readable_bounds
    x_c = switch_clip(
        "ground_vehicles.suspension.heightfield_x_bounds",
        x,
        jnp.asarray(x_lo, dtype=dtype),
        jnp.asarray(x_hi, dtype=dtype),
    )
    y_c = switch_clip(
        "ground_vehicles.suspension.heightfield_y_bounds",
        y,
        jnp.asarray(y_lo, dtype=dtype),
        jnp.asarray(y_hi, dtype=dtype),
    )
    in_domain = (
        (x >= jnp.asarray(x_lo, dtype=dtype))
        & (x <= jnp.asarray(x_hi, dtype=dtype))
        & (y >= jnp.asarray(y_lo, dtype=dtype))
        & (y <= jnp.asarray(y_hi, dtype=dtype))
    )
    loc_x = table.locate_axis(0, x_c)
    loc_y = table.locate_axis(1, y_c)
    loc_dx = SplineAxisLocation(
        0,
        loc_x.indices,
        loc_x.dweights,
        loc_x.dweights,
        loc_x.in_bounds,
        loc_x.query_shape,
    )
    loc_dy = SplineAxisLocation(
        1,
        loc_y.indices,
        loc_y.dweights,
        loc_y.dweights,
        loc_y.in_bounds,
        loc_y.query_shape,
    )
    z = table.evaluate_located((loc_x, loc_y)).values.astype(dtype)
    dz_dx = table.evaluate_located((loc_dx, loc_y)).values.astype(dtype)
    dz_dy = table.evaluate_located((loc_x, loc_dy)).values.astype(dtype)
    return z, dz_dx, dz_dy, in_domain


@final
class HeightFieldRoadSurface(StrictModule, NonTrainableState):
    """Differentiable 2-D spline-table heightfield road surface with exact normals."""

    __strict_contract__ = True

    height_table: PreparedSplineTable
    surface_friction: Float64[Scalar]
    surface_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        height_plan: SplineTablePlan,
        *,
        surface_friction: float = 1.0,
        surface_id: str | None = None,
    ) -> None:
        if len(height_plan.axes) != 2 or height_plan.value_shape != ():
            raise ValueError(
                "HeightFieldRoadSurface requires a 2-D scalar SplineTablePlan."
            )
        mu = positive_finite_float(surface_friction, "surface_friction")
        prepared = height_plan.prepare()
        generated_id = canonical_fingerprint(
            {
                "kind": "heightfield-road-surface",
                "height_table": prepared.plan_id,
                "surface_friction": mu,
            }
        )
        self.height_table = prepared
        self.surface_friction = jnp.asarray(mu, dtype=jnp.float64)
        self.surface_id = (
            generated_id
            if surface_id is None
            else canonical_identifier(surface_id, "surface_id")
        )

    def query_ray(
        self,
        origins: Array,
        directions: Array,
        max_distances: Array,
        /,
    ) -> tuple[Array, Array, Array, Array, Array]:
        """Intersect wheel suspension rays with the smooth 2-D heightfield via Newton steps."""
        dtype = origins.dtype
        num_wheels = origins.shape[0]
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        neg_one = jnp.asarray(-1.0, dtype=dtype)
        eps = jnp.asarray(1.0e-9, dtype=dtype)

        dz = directions[:, 2]
        downward = dz < -eps
        safe_dz = domain_guard(downward, dz, neg_one)

        z0, _, _, _ = _eval_heightfield_and_gradient(
            self.height_table, origins[:, 0], origins[:, 1]
        )
        t = jnp.where(downward, (z0 - origins[:, 2]) / safe_dz, max_distances)

        def _newton_refine(t_curr: Array) -> tuple[Array, Array]:
            pt = origins + t_curr[:, None] * directions
            h_val, hx, hy, _ = _eval_heightfield_and_gradient(
                self.height_table, pt[:, 0], pt[:, 1]
            )
            slope_denom = directions[:, 2] - hx * directions[:, 0] - hy * directions[:, 1]
            valid_denom = slope_denom < -eps
            safe_s = domain_guard(valid_denom, slope_denom, neg_one)
            t_next = t_curr + jnp.where(valid_denom, (h_val - pt[:, 2]) / safe_s, zero)
            return t_next, valid_denom

        t, _ = _newton_refine(t)
        t, valid_denom = _newton_refine(t)

        pt_final = origins + t[:, None] * directions
        _, hx, hy, in_dom_final = _eval_heightfield_and_gradient(
            self.height_table, pt_final[:, 0], pt_final[:, 1]
        )
        final_slope = directions[:, 2] - hx * directions[:, 0] - hy * directions[:, 1]
        valid_hit = valid_denom & (final_slope < -eps) & in_dom_final

        raw_normal = jnp.stack((-hx, -hy, jnp.ones((num_wheels,), dtype=dtype)), axis=-1)
        n_norm = safe_norm(raw_normal, axis=-1, keepdims=True)
        normal = raw_normal / domain_guard(n_norm > eps, n_norm, one)

        hit = downward & valid_hit & (t <= max_distances)
        dist = jnp.where(hit, t, max_distances)
        contact_pt = origins + dist[:, None] * directions
        friction = jnp.broadcast_to(self.surface_friction.astype(dtype), (num_wheels,))
        return hit, dist, contact_pt, normal, friction

    def __call__(
        self,
        origins: Array,
        directions: Array,
        max_distances: Array,
        /,
    ) -> tuple[Array, Array, Array, Array, Array]:
        return self.query_ray(origins, directions, max_distances)


def default_compliance_table(
    num_wheels: int,
    trailing_shape: tuple[int, ...] = (),
    /,
    *,
    scheme: AxisInterpolationScheme = "linear",
) -> SplineTablePlan:
    """Build a zero-offset jounce-indexed compliance ``SplineTablePlan`` on ``r in [0, 1]``."""
    count = positive_integer(num_wheels, "num_wheels")
    axis = SplineAxisSpec(np.asarray((0.0, 1.0), dtype=np.float64), scheme=scheme)
    values = np.zeros((2, count, *trailing_shape), dtype=np.float64)
    return SplineTablePlan((axis,), values, recomputed_in_reverse=False)


def _validate_compliance_table(
    table: SplineTablePlan,
    expected_value_shape: tuple[int, ...],
    name: str,
    /,
) -> None:
    if len(table.axes) != 1 or table.value_shape != expected_value_shape:
        raise ValueError(
            f"{name} must be a 1-D SplineTablePlan with value_shape {expected_value_shape}; "
            f"got ndim={len(table.axes)}, value_shape={table.value_shape}."
        )
    lo, hi = table.axes[0].readable_bounds
    if lo > 0.0 or hi < 1.0:
        raise ValueError(
            f"{name} readable_bounds {table.axes[0].readable_bounds} must cover [0.0, 1.0]."
        )


def _eval_per_wheel_compliance_table(
    table: PreparedSplineTable,
    r_jounce: Array,
    switch_owner: str,
    /,
) -> Array:
    dtype = r_jounce.dtype
    num_wheels = r_jounce.shape[0]
    lo, hi = table.axes[0].readable_bounds
    r_clamped = switch_clip(
        switch_owner,
        r_jounce,
        jnp.asarray(lo, dtype=dtype),
        jnp.asarray(hi, dtype=dtype),
    )
    raw = table.evaluate((r_clamped,)).values.astype(dtype)
    idx = jnp.arange(num_wheels, dtype=jnp.int32)
    return raw[idx, idx]


@final
class AntiRollBarSpec(StrictModule):
    """Axle anti-roll bar coupling two wheels with differentiable torsional stiffness."""

    __strict_contract__ = True

    left_wheel: int = eqx.field(static=True)
    right_wheel: int = eqx.field(static=True)
    stiffness: Float[Scalar]

    def __init__(
        self,
        left_wheel: int,
        right_wheel: int,
        stiffness: ConvertibleToArray,
    ) -> None:
        left = integer(left_wheel, "left_wheel")
        right = integer(right_wheel, "right_wheel")
        if left < 0 or right < 0 or left == right:
            raise ValueError(
                "AntiRollBarSpec requires distinct nonnegative wheel indices."
            )
        stiff = _as_real_float(stiffness, "stiffness")
        if stiff.shape != ():
            raise ValueError(f"stiffness must be scalar, got shape {stiff.shape}.")
        self.left_wheel = left
        self.right_wheel = right
        self.stiffness = stiff


@final
class SuspensionParameters(StrictModule):
    """Differentiable per-wheel spring-damper and bump-stop parameters."""

    __strict_contract__ = True

    stiffness: Float[WheelDim]
    damping: Float[WheelDim]
    max_travel: Float[WheelDim]
    sprung_mass: Float[WheelDim]
    bump_stop_stiffness: Float[WheelDim]
    bump_stop_damping: Float[WheelDim]
    bump_stop_restitution: Float[WheelDim]

    def __init__(
        self,
        *,
        stiffness: ConvertibleToArray,
        damping: ConvertibleToArray,
        max_travel: ConvertibleToArray,
        sprung_mass: ConvertibleToArray,
        bump_stop_stiffness: ConvertibleToArray | None = None,
        bump_stop_damping: ConvertibleToArray | None = None,
        bump_stop_restitution: ConvertibleToArray | None = None,
    ) -> None:
        k = _as_real_float(stiffness, "stiffness")
        c = _as_real_float(damping, "damping")
        travel = _as_real_float(max_travel, "max_travel")
        m_s = _as_real_float(sprung_mass, "sprung_mass")
        if k.ndim != 1 or k.shape[0] < 1:
            raise ValueError("SuspensionParameters arrays must be non-empty 1-D arrays.")
        shape = k.shape
        dtype = jnp.result_type(k.dtype, c.dtype, travel.dtype, m_s.dtype)
        k = k.astype(dtype)
        c = c.astype(dtype)
        travel = travel.astype(dtype)
        m_s = m_s.astype(dtype)
        if c.shape != shape or travel.shape != shape or m_s.shape != shape:
            raise ValueError(
                "All SuspensionParameters fields must share one wheel shape."
            )

        k_bump = (
            jnp.asarray(10.0, dtype=dtype) * k
            if bump_stop_stiffness is None
            else _as_real_float(bump_stop_stiffness, "bump_stop_stiffness").astype(dtype)
        )
        c_bump = (
            jnp.asarray(2.0, dtype=dtype) * c
            if bump_stop_damping is None
            else _as_real_float(bump_stop_damping, "bump_stop_damping").astype(dtype)
        )
        e_bump = (
            jnp.zeros(shape, dtype=dtype)
            if bump_stop_restitution is None
            else _as_real_float(bump_stop_restitution, "bump_stop_restitution").astype(
                dtype
            )
        )
        if k_bump.shape != shape or c_bump.shape != shape or e_bump.shape != shape:
            raise ValueError("Bump-stop parameter arrays must match wheel shape.")
        self.stiffness = k
        self.damping = c
        self.max_travel = travel
        self.sprung_mass = m_s
        self.bump_stop_stiffness = k_bump
        self.bump_stop_damping = c_bump
        self.bump_stop_restitution = e_bump


@final
class SuspensionState(StrictModule):
    """Per-wheel suspension jounce, jounce speed, road separation, and ground contact."""

    __strict_contract__ = True

    jounce: Float[WheelDim]
    jounce_speed: Float[WheelDim]
    separation: Float[WheelDim]
    grounded: Bool[WheelDim]

    def __init__(
        self,
        jounce: ConvertibleToArray,
        jounce_speed: ConvertibleToArray,
        separation: ConvertibleToArray,
        grounded: ArrayLike,
    ) -> None:
        j = _as_real_float(jounce, "jounce")
        js = _as_real_float(jounce_speed, "jounce_speed")
        sep = _as_real_float(separation, "separation")
        g = _as_bool_array(grounded, "grounded")
        if (
            j.ndim != 1
            or js.shape != j.shape
            or sep.shape != j.shape
            or g.shape != j.shape
        ):
            raise ValueError(
                "SuspensionState fields must be 1-D with matching wheel shape."
            )
        self.jounce = j
        self.jounce_speed = js
        self.separation = sep
        self.grounded = g

    @classmethod
    def zeros(
        cls,
        num_wheels: int,
        /,
        *,
        dtype: jnp.dtype = jnp.dtype(jnp.float64),
    ) -> SuspensionState:
        """Create a fully extended (zero jounce, airborne) ``SuspensionState``."""
        count = positive_integer(num_wheels, "num_wheels")
        return cls(
            jnp.zeros((count,), dtype=dtype),
            jnp.zeros((count,), dtype=dtype),
            jnp.ones((count,), dtype=dtype),
            jnp.zeros((count,), dtype=jnp.bool_),
        )


@final
class SuspensionComplianceEvaluation(StrictModule):
    """Jounce-indexed wheel camber, toe, and force application point offsets."""

    __strict_contract__ = True

    camber: Float[WheelDim]
    toe: Float[WheelDim]
    tire_force_app_offset: Float[WheelDim, Literal[3]]
    susp_force_app_offset: Float[WheelDim, Literal[3]]


@final
class BumpStopConstraintRows(StrictModule):
    """Per-wheel unilateral bump-stop limit constraint rows for chassis impulse projection."""

    __strict_contract__ = True

    active: Bool[WheelDim]
    geometric_error: Float[WheelDim]
    linear: Float[WheelDim, Literal[3]]
    angular: Float[WheelDim, Literal[3]]
    restitution: Float[WheelDim]


@final
class SuspensionEvaluation(StrictModule):
    """Complete per-step suspension kinematics, forces, compliance, and validity."""

    __strict_contract__ = True

    state: SuspensionState
    compliance: SuspensionComplianceEvaluation
    normal_force: Float[WheelDim]
    suspension_force_world: Float[WheelDim, Literal[3]]
    suspension_torque_world: Float[WheelDim, Literal[3]]
    anti_roll_torque_world: Float[Literal[3]]
    bump_stop_force: Float[WheelDim]
    bump_stop_constraints: BumpStopConstraintRows
    contact_point_world: Float[WheelDim, Literal[3]]
    contact_normal_world: Float[WheelDim, Literal[3]]
    surface_friction: Float[WheelDim]
    airborne_clamped: Bool[WheelDim]
    validity: ValidityReport


def _default_suspension_switch_declarations() -> tuple[SwitchDeclaration, ...]:
    return (
        SwitchDeclaration(
            "ground_vehicles.suspension.jounce_travel_bounds",
            "Clamping geometric jounce into [0, max_travel].",
            unit=METER,
            smoothness="kink",
        ),
        SwitchDeclaration(
            "ground_vehicles.suspension.droop_expansion_limiter",
            "Clamping suspension droop expansion speed when wheel separates over a drop.",
            unit=ONE,
            smoothness="kink",
        ),
        SwitchDeclaration(
            "ground_vehicles.suspension.unilateral_normal_force",
            "Enforcing unilateral nonnegative road normal force F_z >= 0.",
            unit=ONE,
            smoothness="kink",
        ),
        SwitchDeclaration(
            "ground_vehicles.suspension.bump_stop_contact",
            "Activation of unilateral bump-stop limit force when jounce exceeds max_travel.",
            unit=METER,
            smoothness="kink",
        ),
        SwitchDeclaration(
            "ground_vehicles.suspension.compliance_bounds",
            "Clamping normalized jounce r = jounce / max_travel into [0, 1] for compliance LUTs.",
            unit=ONE,
            smoothness="kink",
        ),
    )


def _default_suspension_watch_specs() -> tuple[RegimeWatchSpec, ...]:
    return (
        RegimeWatchSpec(
            "suspension.normalized_travel",
            "Normalized suspension jounce remains within [0, 1].",
            "between",
            lower=0.0,
            upper=1.0,
            unit=ONE,
            severity="warning",
            remediation="Inspect suspension stiffness or travel limits.",
        ),
        RegimeWatchSpec(
            "suspension.bump_stop_penetration",
            "Bump-stop penetration depth stays below severe bottom-out threshold (0.1 m).",
            "le",
            upper=0.1,
            unit=METER,
            severity="warning",
            remediation="Increase bump-stop stiffness or reduce vertical landing speed.",
        ),
    )


def _limit_droop_expansion_velocity(
    target_jounce: Array,
    jounce_speed: Array,
    separation: Array,
    prev_jounce: Array,
    prev_jounce_speed: Array,
    stiffness: Array,
    damping: Array,
    wheel_masses: Array,
    susp_dir_world: Array,
    gravity: Array,
    dt: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    dtype = target_jounce.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    safe_mass = domain_guard(wheel_masses > zero, wheel_masses, one)

    v_spring = (prev_jounce * stiffness / safe_mass) * dt
    v_damp = (prev_jounce_speed * damping / safe_mass) * dt
    v_raw = v_spring - prev_jounce_speed
    v_tmp = v_raw + v_damp
    # Damping opposes droop expansion without reversing its sign at extreme damping.
    v_exp_signed = jnp.where(
        v_raw >= zero, jnp.maximum(zero, v_tmp), jnp.minimum(zero, v_tmp)
    )
    v_exp = switch_maximum(
        "ground_vehicles.suspension.droop_expansion_nonnegative", v_exp_signed, zero
    )

    g_susp = jnp.sum(susp_dir_world * gravity[None, :], axis=-1)
    g_boost = jnp.maximum(zero, g_susp) * dt
    v_max = v_exp + g_boost

    expanding = (jounce_speed < zero) & (prev_jounce > zero)
    needs_clamp = expanding & (jounce_speed < -v_max)
    clamped_jounce = switch_maximum(
        "ground_vehicles.suspension.droop_jounce_floor", prev_jounce - v_max * dt, zero
    )
    clamped_speed = -v_max

    new_jounce = switch_where(
        "ground_vehicles.suspension.droop_expansion_limiter",
        needs_clamp,
        clamped_jounce,
        target_jounce,
        indicator=lambda: jounce_speed + v_max,
    )
    new_speed = jnp.where(needs_clamp, clamped_speed, jounce_speed)
    new_sep = jnp.where(
        needs_clamp & (separation >= zero),
        jnp.maximum(clamped_jounce - target_jounce, jnp.asarray(1.0e-6, dtype=dtype)),
        separation,
    )
    return new_jounce, new_speed, new_sep, needs_clamp


def _compute_anti_roll_torque(
    anti_roll_bars: tuple[AntiRollBarSpec, ...],
    jounce: Array,
    grounded: Array,
    attachment_positions_body: Array,
    travel_dirs_body: Array,
    susp_force_app_offset: Array,
    chassis_rotation: Array,
    /,
) -> Array:
    dtype = jounce.dtype
    total_torque = jnp.zeros((3,), dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    for bar in anti_roll_bars:
        w0 = bar.left_wheel
        w1 = bar.right_wheel
        k_arb = bar.stiffness.astype(dtype)
        both_grounded = grounded[w0] & grounded[w1]
        force_mag = jnp.where(both_grounded, (jounce[w0] - jounce[w1]) * k_arb, zero)

        f0_body = -force_mag * travel_dirs_body[w0]
        f1_body = force_mag * travel_dirs_body[w1]
        r0_body = attachment_positions_body[w0] + susp_force_app_offset[w0]
        r1_body = attachment_positions_body[w1] + susp_force_app_offset[w1]
        tau_body = jnp.cross(r0_body, f0_body) + jnp.cross(r1_body, f1_body)
        total_torque = total_torque + jnp.matmul(
            chassis_rotation, tau_body, precision=_HIGHEST
        )
    return total_torque


def _build_suspension_validity(
    plan_id: str,
    watch_specs: tuple[RegimeWatchSpec, ...],
    normalized_travel: Array,
    penetration: Array,
    params: SuspensionParameters,
    outputs_finite: Array,
    /,
) -> ValidityReport:
    dtype = normalized_travel.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    watches = (
        evaluate_regime_watch(watch_specs[0], normalized_travel),
        evaluate_regime_watch(watch_specs[1], penetration),
    )
    params_ok = (
        jnp.all(params.stiffness.astype(dtype) > zero)
        & jnp.all(params.damping.astype(dtype) >= zero)
        & jnp.all(params.max_travel.astype(dtype) > zero)
        & jnp.all(params.sprung_mass.astype(dtype) > zero)
    )
    reasons = reason_bits_where(outputs_finite, AdmissibilityReason.NONFINITE)
    reasons = reasons | reason_bits_where(
        jnp.broadcast_to(params_ok, normalized_travel.shape), _SUSP_REASON_INVALID_PARAMS
    )
    margin = jnp.where(
        outputs_finite & params_ok,
        jnp.asarray(1.0, dtype=dtype) - penetration,
        jnp.asarray(-1.0, dtype=dtype),
    )
    admissibility = AdmissibilityHeader(
        margin,
        reasons,
        f"suspension:{plan_id}",
        f"suspension-eval:{plan_id}",
    )
    return ValidityReport(
        f"suspension:{plan_id}",
        watches,
        admissibility,
        declared_assumptions=(
            "Linear jounce spring-damper with unilateral ground contact",
            "Droop expansion velocity limiter from wheel inertia and spring preload",
            "Jounce-indexed compliance LUTs via SplineTablePlan",
        ),
        neglected_terms=("bushings hysteresis", "high-frequency unsprung hop eigenmode"),
        prepared_checks_passed=True,
    )


@final
class PreparedSuspension(StrictModule, NonTrainableState):
    """Prepared device-ready suspension kinematics, compliance, and force evaluator."""

    __strict_contract__ = True

    parameters: SuspensionParameters
    anti_roll_bars: tuple[AntiRollBarSpec, ...]
    camber_table: PreparedSplineTable
    toe_table: PreparedSplineTable
    tire_force_app_offset_table: PreparedSplineTable
    susp_force_app_offset_table: PreparedSplineTable
    wheel_count: Size[WheelDim] = eqx.field(static=True)
    limit_expansion_velocity: bool = eqx.field(static=True)
    switch_declarations: tuple[SwitchDeclaration, ...] = eqx.field(static=True)
    watch_specs: tuple[RegimeWatchSpec, ...] = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        parameters: SuspensionParameters,
        anti_roll_bars: tuple[AntiRollBarSpec, ...],
        camber_table: PreparedSplineTable,
        toe_table: PreparedSplineTable,
        tire_force_app_offset_table: PreparedSplineTable,
        susp_force_app_offset_table: PreparedSplineTable,
        wheel_count: Size[WheelDim],
        limit_expansion_velocity: bool,
        switch_declarations: tuple[SwitchDeclaration, ...],
        watch_specs: tuple[RegimeWatchSpec, ...],
        plan_id: Identifier,
    ) -> None:
        self.parameters = parameters
        self.anti_roll_bars = anti_roll_bars
        self.camber_table = camber_table
        self.toe_table = toe_table
        self.tire_force_app_offset_table = tire_force_app_offset_table
        self.susp_force_app_offset_table = susp_force_app_offset_table
        self.wheel_count = wheel_count
        self.limit_expansion_velocity = limit_expansion_velocity
        self.switch_declarations = switch_declarations
        self.watch_specs = watch_specs
        self.plan_id = plan_id

    def evaluate_compliance(
        self,
        jounce: Array,
        max_travel: Array,
        /,
    ) -> SuspensionComplianceEvaluation:
        """Evaluate jounce-indexed camber, toe, and application-point offsets."""
        dtype = jounce.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        safe_travel = domain_guard(max_travel > zero, max_travel, one)
        r = switch_clip(
            "ground_vehicles.suspension.compliance_bounds",
            jounce / safe_travel,
            zero,
            one,
        )
        camber = _eval_per_wheel_compliance_table(
            self.camber_table, r, "ground_vehicles.suspension.compliance_bounds"
        )
        toe = _eval_per_wheel_compliance_table(
            self.toe_table, r, "ground_vehicles.suspension.compliance_bounds"
        )
        tire_off = _eval_per_wheel_compliance_table(
            self.tire_force_app_offset_table,
            r,
            "ground_vehicles.suspension.compliance_bounds",
        )
        susp_off = _eval_per_wheel_compliance_table(
            self.susp_force_app_offset_table,
            r,
            "ground_vehicles.suspension.compliance_bounds",
        )
        return SuspensionComplianceEvaluation(
            camber=camber,
            toe=toe,
            tire_force_app_offset=tire_off,
            susp_force_app_offset=susp_off,
        )

    @checked
    def evaluate(
        self,
        prev_state: SuspensionState,
        chassis_position: Array,
        chassis_rotation: Array,
        chassis_linear_velocity: Array,
        chassis_angular_velocity: Array,
        attachment_positions_body: Array,
        travel_dirs_body: Array,
        wheel_radii: Array,
        wheel_masses: Array,
        road_surface: RoadSurface,
        gravity: Array,
        dt: Array,
        /,
        *,
        parameters: SuspensionParameters | None = None,
    ) -> SuspensionEvaluation:
        """Query road surface, advance jounce with droop limiter, and compute forces."""
        params = self.parameters if parameters is None else parameters
        dtype = chassis_position.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        eps = jnp.asarray(1.0e-9, dtype=dtype)

        k_s = params.stiffness.astype(dtype)
        c_s = params.damping.astype(dtype)
        max_travel = params.max_travel.astype(dtype)
        k_bump = params.bump_stop_stiffness.astype(dtype)
        c_bump = params.bump_stop_damping.astype(dtype)
        e_bump = params.bump_stop_restitution.astype(dtype)

        attach_body = attachment_positions_body.astype(dtype)
        dirs_body = travel_dirs_body.astype(dtype)
        radii = wheel_radii.astype(dtype)
        masses = wheel_masses.astype(dtype)
        grav = gravity.astype(dtype)
        dt_typed = dt.astype(dtype)

        attach_world_rel = jnp.matmul(
            attach_body, jnp.swapaxes(chassis_rotation, -1, -2), precision=_HIGHEST
        )
        origins = chassis_position[None, :] + attach_world_rel
        susp_dirs_world = jnp.matmul(
            dirs_body, jnp.swapaxes(chassis_rotation, -1, -2), precision=_HIGHEST
        )
        max_distances = max_travel + radii

        hit, dist, contact_pt, normal, surface_friction = query_road_surface(
            road_surface, origins, susp_dirs_world, max_distances
        )
        hit = _as_bool_array(hit, "road_surface hit")
        dist = dist.astype(dtype)
        contact_pt = contact_pt.astype(dtype)
        normal = normal.astype(dtype)
        surface_friction = surface_friction.astype(dtype)

        susp_dot_n = jnp.sum(susp_dirs_world * normal, axis=-1)
        valid_dir = susp_dot_n < -eps
        effective_hit = hit & valid_dir
        raw_jounce = max_distances - dist

        target_jounce = jnp.where(
            effective_hit,
            switch_clip(
                "ground_vehicles.suspension.jounce_travel_bounds",
                raw_jounce,
                zero,
                max_travel,
            ),
            zero,
        )
        over_compressed = effective_hit & (raw_jounce > max_travel)
        below_droop = (~effective_hit) | (raw_jounce < zero)
        raw_separation = jnp.where(
            over_compressed,
            -(raw_jounce - max_travel) * (-susp_dot_n),
            jnp.where(below_droop, jnp.maximum(-raw_jounce, one), zero),
        )

        safe_dt = domain_guard(dt_typed > zero, dt_typed, one)
        prev_jounce = prev_state.jounce.astype(dtype)
        prev_speed = prev_state.jounce_speed.astype(dtype)
        raw_speed = (target_jounce - prev_jounce) / safe_dt

        if self.limit_expansion_velocity:
            jounce, jounce_speed, separation, airborne_clamped = (
                _limit_droop_expansion_velocity(
                    target_jounce,
                    raw_speed,
                    raw_separation,
                    prev_jounce,
                    prev_speed,
                    k_s,
                    c_s,
                    masses,
                    susp_dirs_world,
                    grav,
                    dt_typed,
                )
            )
        else:
            jounce = target_jounce
            jounce_speed = raw_speed
            separation = raw_separation
            airborne_clamped = jnp.zeros((self.wheel_count,), dtype=jnp.bool_)

        grounded = effective_hit & (separation <= zero) & (~airborne_clamped)
        next_state = SuspensionState(jounce, jounce_speed, separation, grounded)
        compliance = self.evaluate_compliance(jounce, max_travel)

        proj_factor = jnp.maximum(-susp_dot_n, zero)
        f_spring_damper = (k_s * jounce + c_s * jounce_speed) * proj_factor

        r_susp_world = jnp.matmul(
            attach_body + compliance.susp_force_app_offset,
            jnp.swapaxes(chassis_rotation, -1, -2),
            precision=_HIGHEST,
        )
        v_susp_world = chassis_linear_velocity[None, :] + jnp.cross(
            chassis_angular_velocity[None, :], r_susp_world
        )
        approach_speed = jnp.maximum(-jnp.sum(v_susp_world * normal, axis=-1), zero)

        penetration = switch_maximum(
            "ground_vehicles.suspension.bump_stop_contact", -separation, zero
        )
        bump_active = grounded & (separation < zero)
        bump_force = jnp.where(
            bump_active,
            jnp.maximum(k_bump * penetration + c_bump * approach_speed, zero),
            zero,
        )
        raw_normal = f_spring_damper + bump_force
        normal_force = jnp.where(
            grounded,
            switch_maximum(
                "ground_vehicles.suspension.unilateral_normal_force", raw_normal, zero
            ),
            zero,
        )

        susp_force_world = normal_force[:, None] * normal
        susp_torque_world = jnp.cross(r_susp_world, susp_force_world)
        anti_roll_torque = _compute_anti_roll_torque(
            self.anti_roll_bars,
            jounce,
            grounded,
            attach_body,
            dirs_body,
            compliance.susp_force_app_offset,
            chassis_rotation,
        )
        bump_constraints = BumpStopConstraintRows(
            active=bump_active,
            geometric_error=jnp.where(bump_active, separation, zero),
            linear=normal,
            angular=jnp.cross(r_susp_world, normal),
            restitution=e_bump,
        )

        norm_travel = jounce / domain_guard(max_travel > zero, max_travel, one)
        outputs_finite = (
            jnp.isfinite(jounce)
            & jnp.isfinite(jounce_speed)
            & jnp.isfinite(normal_force)
            & jnp.all(jnp.isfinite(susp_force_world), axis=-1)
            & jnp.all(jnp.isfinite(normal), axis=-1)
        )
        validity = _build_suspension_validity(
            self.plan_id,
            self.watch_specs,
            norm_travel,
            penetration,
            params,
            outputs_finite,
        )
        return SuspensionEvaluation(
            state=next_state,
            compliance=compliance,
            normal_force=normal_force,
            suspension_force_world=susp_force_world,
            suspension_torque_world=susp_torque_world,
            anti_roll_torque_world=anti_roll_torque,
            bump_stop_force=bump_force,
            bump_stop_constraints=bump_constraints,
            contact_point_world=contact_pt,
            contact_normal_world=normal,
            surface_friction=surface_friction,
            airborne_clamped=airborne_clamped,
            validity=validity,
        )


@final
class SuspensionPlan(StrictModule, NonTrainableState):
    """Host-validated plan for vehicle suspension, anti-roll bars, and compliance LUTs."""

    __strict_contract__ = True

    parameters: SuspensionParameters
    anti_roll_bars: tuple[AntiRollBarSpec, ...]
    camber_table: SplineTablePlan
    toe_table: SplineTablePlan
    tire_force_app_offset_table: SplineTablePlan
    susp_force_app_offset_table: SplineTablePlan
    wheel_count: Size[WheelDim] = eqx.field(static=True)
    limit_expansion_velocity: bool = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        parameters: SuspensionParameters,
        *,
        anti_roll_bars: Sequence[AntiRollBarSpec] = (),
        camber_table: SplineTablePlan | None = None,
        toe_table: SplineTablePlan | None = None,
        tire_force_app_offset_table: SplineTablePlan | None = None,
        susp_force_app_offset_table: SplineTablePlan | None = None,
        limit_expansion_velocity: bool = True,
        plan_id: str | None = None,
    ) -> None:
        if not isinstance(limit_expansion_velocity, bool):
            raise TypeError("limit_expansion_velocity must be a bool.")
        num_wheels = parameters.stiffness.shape[0]
        _validate_host_1d_array(parameters.stiffness, "stiffness", strictly_positive=True)
        _validate_host_1d_array(parameters.damping, "damping", nonnegative=True)
        _validate_host_1d_array(
            parameters.max_travel, "max_travel", strictly_positive=True
        )
        _validate_host_1d_array(
            parameters.sprung_mass, "sprung_mass", strictly_positive=True
        )
        _validate_host_1d_array(
            parameters.bump_stop_stiffness, "bump_stop_stiffness", nonnegative=True
        )
        _validate_host_1d_array(
            parameters.bump_stop_damping, "bump_stop_damping", nonnegative=True
        )
        _validate_host_1d_array(
            parameters.bump_stop_restitution,
            "bump_stop_restitution",
            nonnegative=True,
            upper_bound=1.0,
        )

        bars = tuple(anti_roll_bars)
        for bar in bars:
            if not isinstance(bar, AntiRollBarSpec):
                raise TypeError("anti_roll_bars must contain AntiRollBarSpec instances.")
            if bar.left_wheel >= num_wheels or bar.right_wheel >= num_wheels:
                raise ValueError(
                    f"AntiRollBarSpec wheel indices ({bar.left_wheel}, {bar.right_wheel}) "
                    f"out of range for {num_wheels} wheels."
                )
            _validate_host_1d_array(
                bar.stiffness[None], "anti_roll_bar.stiffness", nonnegative=True
            )

        resolved_camber = (
            default_compliance_table(num_wheels) if camber_table is None else camber_table
        )
        resolved_toe = (
            default_compliance_table(num_wheels) if toe_table is None else toe_table
        )
        resolved_tire_off = (
            default_compliance_table(num_wheels, (3,))
            if tire_force_app_offset_table is None
            else tire_force_app_offset_table
        )
        resolved_susp_off = (
            default_compliance_table(num_wheels, (3,))
            if susp_force_app_offset_table is None
            else susp_force_app_offset_table
        )
        _validate_compliance_table(resolved_camber, (num_wheels,), "camber_table")
        _validate_compliance_table(resolved_toe, (num_wheels,), "toe_table")
        _validate_compliance_table(
            resolved_tire_off, (num_wheels, 3), "tire_force_app_offset_table"
        )
        _validate_compliance_table(
            resolved_susp_off, (num_wheels, 3), "susp_force_app_offset_table"
        )

        generated_id = canonical_fingerprint(
            {
                "kind": "suspension-plan",
                "parameters": array_tree_fingerprint(parameters),
                "anti_roll_bars": tuple(
                    (
                        bar.left_wheel,
                        bar.right_wheel,
                        array_tree_fingerprint(bar.stiffness),
                    )
                    for bar in bars
                ),
                "camber_table": resolved_camber.plan_id,
                "toe_table": resolved_toe.plan_id,
                "tire_force_app_offset_table": resolved_tire_off.plan_id,
                "susp_force_app_offset_table": resolved_susp_off.plan_id,
                "limit_expansion_velocity": limit_expansion_velocity,
            }
        )
        self.parameters = parameters
        self.anti_roll_bars = bars
        self.camber_table = resolved_camber
        self.toe_table = resolved_toe
        self.tire_force_app_offset_table = resolved_tire_off
        self.susp_force_app_offset_table = resolved_susp_off
        self.wheel_count = num_wheels
        self.limit_expansion_velocity = limit_expansion_velocity
        self.plan_id = (
            generated_id if plan_id is None else canonical_identifier(plan_id, "plan_id")
        )

    def prepare(self) -> PreparedSuspension:
        """Prepare compliance spline tables for JAX execution."""
        return PreparedSuspension(
            parameters=self.parameters,
            anti_roll_bars=self.anti_roll_bars,
            camber_table=self.camber_table.prepare(),
            toe_table=self.toe_table.prepare(),
            tire_force_app_offset_table=self.tire_force_app_offset_table.prepare(),
            susp_force_app_offset_table=self.susp_force_app_offset_table.prepare(),
            wheel_count=self.wheel_count,
            limit_expansion_velocity=self.limit_expansion_velocity,
            switch_declarations=_default_suspension_switch_declarations(),
            watch_specs=_default_suspension_watch_specs(),
            plan_id=self.plan_id,
        )


__all__ = [
    "AntiRollBarSpec",
    "BumpStopConstraintRows",
    "HeightFieldRoadSurface",
    "PlanarRoadSurface",
    "PreparedSuspension",
    "RoadSurface",
    "RoadSurfaceCallable",
    "RoadSurfaceQuery",
    "SuspensionComplianceEvaluation",
    "SuspensionEvaluation",
    "SuspensionParameters",
    "SuspensionPlan",
    "SuspensionState",
    "default_compliance_table",
    "query_road_surface",
]
