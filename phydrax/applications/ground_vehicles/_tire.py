#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Smooth differentiable Michigan / CarSimEd Appendix F tire model and sticky-tire rows."""

from __future__ import annotations

import math
from typing import final, Literal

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
    switch_minimum,
    switch_where,
    SwitchDeclaration,
    ValidityReport,
)
from ..._dtype_names import inexact_result_type
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._interpolation._spline_table import (
    AxisInterpolationScheme,
    PreparedSplineTable,
    SplineAxisSpec,
    SplineTablePlan,
)
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import (
    canonical_identifier,
    finite_real_scalar,
    positive_finite_float,
    positive_integer,
)
from ...typing import (
    AnyShape,
    Bool,
    checked,
    ConvertibleToArray,
    Dim,
    Float,
    Identifier,
    Scalar,
)
from ...units import ONE, RADIAN


class WheelDim(Dim, minimum=1):
    """Per-wheel axis shared across ground-vehicle subsystems."""


_TIRE_REASON_NEGATIVE_LOAD = 1 << (DOMAIN_REASON_SHIFT + 0)
_TIRE_REASON_NEGATIVE_FRICTION = 1 << (DOMAIN_REASON_SHIFT + 1)
_TIRE_REASON_INVALID_STIFFNESS = 1 << (DOMAIN_REASON_SHIFT + 2)
_MAX_TAN_ARGUMENT = 1.48
_TWO_PI = 2.0 * math.pi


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


def _as_scalar_float(value: ConvertibleToArray, name: str, /) -> Array:
    arr = _as_real_float(value, name)
    if arr.shape != ():
        raise ValueError(f"{name} must be scalar, got shape {arr.shape}.")
    return arr


def _as_bool_array(value: ArrayLike, name: str, /) -> Array:
    arr = jnp.asarray(value)
    if arr.dtype != jnp.bool_:
        raise TypeError(f"{name} must have boolean dtype, got {arr.dtype}.")
    return arr


def _nonnegative_finite_float(value: object, name: str, /) -> float:
    result = finite_real_scalar(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return result


def _validate_host_positive_scalar(value: Array, name: str, /) -> float:
    if isinstance(value, jax.core.Tracer):
        raise TypeError(f"{name} must be a concrete host value during plan creation.")
    scalar = float(np.asarray(jax.device_get(value), dtype=np.float64))
    return positive_finite_float(scalar, name)


def _validate_host_nonnegative_scalar(value: Array, name: str, /) -> float:
    if isinstance(value, jax.core.Tracer):
        raise TypeError(f"{name} must be a concrete host value during plan creation.")
    scalar = float(np.asarray(jax.device_get(value), dtype=np.float64))
    return _nonnegative_finite_float(scalar, name)


def default_load_filter_table(
    *,
    min_normalized_load: float = 0.0,
    min_filtered_load: float = 0.2308,
    max_normalized_load: float = 3.0,
    max_filtered_load: float = 2.4,
    scheme: AxisInterpolationScheme = "linear",
) -> SplineTablePlan:
    """Build the canonical CarSimEd / Michigan normalized tire load-sensitivity LUT."""
    lo_x = _nonnegative_finite_float(min_normalized_load, "min_normalized_load")
    lo_y = _nonnegative_finite_float(min_filtered_load, "min_filtered_load")
    hi_x = positive_finite_float(max_normalized_load, "max_normalized_load")
    hi_y = positive_finite_float(max_filtered_load, "max_filtered_load")
    if not lo_x < hi_x:
        raise ValueError(
            "min_normalized_load must be strictly less than max_normalized_load."
        )
    axis = SplineAxisSpec(
        np.asarray((lo_x, hi_x), dtype=np.float64),
        scheme=scheme,
    )
    values = np.asarray((lo_y, hi_y), dtype=np.float64)
    return SplineTablePlan((axis,), values, recomputed_in_reverse=False)


def default_friction_vs_slip_table(
    *,
    zero_slip_multiplier: float = 1.0,
    peak_slip: float = 0.1,
    peak_multiplier: float = 1.0,
    slide_slip: float = 1.0,
    slide_multiplier: float = 0.88,
    scheme: AxisInterpolationScheme = "linear",
) -> SplineTablePlan:
    """Build the canonical friction-multiplier vs longitudinal-slip-magnitude LUT."""
    y0 = positive_finite_float(zero_slip_multiplier, "zero_slip_multiplier")
    x1 = positive_finite_float(peak_slip, "peak_slip")
    y1 = positive_finite_float(peak_multiplier, "peak_multiplier")
    x2 = positive_finite_float(slide_slip, "slide_slip")
    y2 = positive_finite_float(slide_multiplier, "slide_multiplier")
    if not x1 < x2:
        raise ValueError("peak_slip must be strictly less than slide_slip.")
    axis = SplineAxisSpec(
        np.asarray((0.0, x1, x2), dtype=np.float64),
        scheme=scheme,
    )
    values = np.asarray((y0, y1, y2), dtype=np.float64)
    return SplineTablePlan((axis,), values, recomputed_in_reverse=False)


def _validate_1d_scalar_table(table: SplineTablePlan, name: str, /) -> None:
    if table.value_shape != () or len(table.axes) != 1:
        raise ValueError(f"{name} must be a 1-D scalar SplineTablePlan.")
    if float(np.min(table.values)) < 0.0:
        raise ValueError(f"{name} table values must be nonnegative.")


def michigan_force_smoothing(combined_slip: ArrayLike, /) -> Array:
    """Evaluate CarSimEd Appendix F force smoothing ``F_bar(K) = min(1, K - K^2/3 + K^3/27)``."""
    k = _as_real_float(combined_slip, "combined_slip")
    dtype = k.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    three = jnp.asarray(3.0, dtype=dtype)
    one_third = jnp.asarray(1.0 / 3.0, dtype=dtype)
    one_twenty_seventh = jnp.asarray(1.0 / 27.0, dtype=dtype)
    k_pos = switch_maximum("ground_vehicles.tire.force_nonnegative", k, zero)
    k_clamped = switch_minimum("ground_vehicles.tire.force_saturation", k_pos, three)
    k2 = k_clamped * k_clamped
    return k_clamped - one_third * k2 + one_twenty_seventh * k2 * k_clamped


def michigan_moment_smoothing(combined_slip: ArrayLike, /) -> Array:
    """Evaluate CarSimEd Appendix F aligning-moment smoothing ``M_bar(K) = K(1 - K/3)^3`` on ``[0, 3]``."""
    k = _as_real_float(combined_slip, "combined_slip")
    dtype = k.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    three = jnp.asarray(3.0, dtype=dtype)
    one_third = jnp.asarray(1.0 / 3.0, dtype=dtype)
    one_twenty_seventh = jnp.asarray(1.0 / 27.0, dtype=dtype)
    k_pos = switch_maximum("ground_vehicles.tire.aligning_nonnegative", k, zero)
    k_clamped = switch_minimum("ground_vehicles.tire.aligning_saturation", k_pos, three)
    k2 = k_clamped * k_clamped
    k3 = k2 * k_clamped
    return k_clamped - k2 + one_third * k3 - one_twenty_seventh * k3 * k_clamped


def _michigan_force_over_k(k: Array, /) -> Array:
    dtype = k.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    three = jnp.asarray(3.0, dtype=dtype)
    one_third = jnp.asarray(1.0 / 3.0, dtype=dtype)
    one_twenty_seventh = jnp.asarray(1.0 / 27.0, dtype=dtype)
    unsaturated = k <= three
    safe_k = domain_guard(~unsaturated, k, three)
    poly = one - one_third * k + one_twenty_seventh * k * k
    return switch_where(
        "ground_vehicles.tire.force_saturation",
        unsaturated,
        poly,
        one / safe_k,
        indicator=lambda: three - k,
    )


def _michigan_moment_over_k(k: Array, /) -> Array:
    dtype = k.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    three = jnp.asarray(3.0, dtype=dtype)
    k_clamped = switch_minimum("ground_vehicles.tire.aligning_saturation", k, three)
    factor = one - k_clamped / three
    return factor * factor * factor


def _default_tire_switch_declarations() -> tuple[SwitchDeclaration, ...]:
    return (
        SwitchDeclaration(
            "ground_vehicles.tire.load_filter_bounds",
            "Clamping normalized tire load into the load-sensitivity SplineTablePlan bounds.",
            unit=ONE,
            smoothness="kink",
        ),
        SwitchDeclaration(
            "ground_vehicles.tire.friction_curve_bounds",
            "Clamping longitudinal slip magnitude into the friction-vs-slip SplineTablePlan bounds.",
            unit=ONE,
            smoothness="kink",
        ),
        SwitchDeclaration(
            "ground_vehicles.tire.effective_slip_angle_bounds",
            "Clamping effective lateral slip plus camber angle away from +/- pi/2.",
            unit=RADIAN,
            smoothness="kink",
        ),
        SwitchDeclaration(
            "ground_vehicles.tire.force_nonnegative",
            "Clamping combined slip index K >= 0 before Michigan force smoothing.",
            unit=ONE,
            smoothness="kink",
        ),
        SwitchDeclaration(
            "ground_vehicles.tire.aligning_nonnegative",
            "Clamping combined slip index K >= 0 before Michigan aligning-moment smoothing.",
            unit=ONE,
            smoothness="kink",
        ),
        SwitchDeclaration(
            "ground_vehicles.tire.force_saturation",
            "Transition of Michigan force smoothing F_bar(K) to full friction saturation at K = 3.",
            unit=ONE,
            smoothness="c1",
            route_note="C2-continuous polynomial saturation at K = 3.",
        ),
        SwitchDeclaration(
            "ground_vehicles.tire.aligning_saturation",
            "Vanishing of Michigan aligning-moment smoothing M_bar(K) at full slide K = 3.",
            unit=ONE,
            smoothness="c1",
            route_note="C2-continuous quartic zero at K = 3.",
        ),
        SwitchDeclaration(
            "ground_vehicles.tire.anisotropy_blend",
            "Blend of lateral/longitudinal stiffness anisotropy factor nu(K) to 1 at K = 2*pi.",
            unit=ONE,
            smoothness="c1",
        ),
        SwitchDeclaration(
            "ground_vehicles.tire.sticky_longitudinal",
            "Activation of low-speed longitudinal sticky-tire velocity constraint.",
            unit=ONE,
            smoothness="jump",
        ),
        SwitchDeclaration(
            "ground_vehicles.tire.sticky_lateral",
            "Activation of low-speed lateral sticky-tire velocity constraint.",
            unit=ONE,
            smoothness="jump",
        ),
    )


def _default_tire_watch_specs(
    load_bounds: tuple[float, float],
    /,
) -> tuple[RegimeWatchSpec, ...]:
    return (
        RegimeWatchSpec(
            "tire.friction_circle_utilization",
            "Combined lateral/longitudinal tire force stays within the mu * F_z friction circle.",
            "le",
            upper=1.0 + 1.0e-6,
            unit=ONE,
            severity="error",
            remediation="Verify tire friction-circle smoothing and positive load/friction inputs.",
        ),
        RegimeWatchSpec(
            "tire.normalized_load",
            "Normalized vertical load lies within the configured load-filter spline support.",
            "between",
            lower=load_bounds[0],
            upper=load_bounds[1],
            unit=ONE,
            severity="warning",
            remediation="Extend load_filter spline bounds if extreme transient loads are expected.",
        ),
        RegimeWatchSpec(
            "tire.slip_saturation_index",
            "Combined slip index K remains below full-slide saturation threshold K = 3.",
            "le",
            upper=3.0,
            unit=ONE,
            severity="warning",
            remediation="Tire entered full combined-slip sliding regime (K > 3).",
        ),
        RegimeWatchSpec(
            "tire.camber_angle",
            "Absolute tire camber angle remains within small-camber CarSimEd validity.",
            "le",
            upper=0.35,
            unit=RADIAN,
            severity="warning",
            remediation="Check suspension camber compliance or chassis roll angle.",
        ),
    )


@final
class MichiganTireParameters(StrictModule):
    """Differentiable physical parameters for the Michigan / CarSimEd tire model."""

    __strict_contract__ = True

    longitudinal_stiffness: Float[Scalar]
    lateral_stiffness_y: Float[Scalar]
    lateral_stiffness_x: Float[Scalar]
    camber_stiffness: Float[Scalar]
    rest_load: Float[Scalar]
    pneumatic_trail: Float[Scalar]
    min_active_long_slip_denom: Float[Scalar]
    min_passive_long_slip_denom: Float[Scalar]
    min_lat_slip_denom: Float[Scalar]

    def __init__(
        self,
        *,
        longitudinal_stiffness: ConvertibleToArray = 25000.0,
        lateral_stiffness_y: ConvertibleToArray = 45000.0,
        lateral_stiffness_x: ConvertibleToArray = 2.0,
        camber_stiffness: ConvertibleToArray = 1200.0,
        rest_load: ConvertibleToArray = 4000.0,
        pneumatic_trail: ConvertibleToArray = 0.04,
        min_active_long_slip_denom: ConvertibleToArray = 0.1,
        min_passive_long_slip_denom: ConvertibleToArray = 1.0,
        min_lat_slip_denom: ConvertibleToArray = 0.1,
    ) -> None:
        self.longitudinal_stiffness = _as_scalar_float(
            longitudinal_stiffness, "longitudinal_stiffness"
        )
        self.lateral_stiffness_y = _as_scalar_float(
            lateral_stiffness_y, "lateral_stiffness_y"
        )
        self.lateral_stiffness_x = _as_scalar_float(
            lateral_stiffness_x, "lateral_stiffness_x"
        )
        self.camber_stiffness = _as_scalar_float(camber_stiffness, "camber_stiffness")
        self.rest_load = _as_scalar_float(rest_load, "rest_load")
        self.pneumatic_trail = _as_scalar_float(pneumatic_trail, "pneumatic_trail")
        self.min_active_long_slip_denom = _as_scalar_float(
            min_active_long_slip_denom, "min_active_long_slip_denom"
        )
        self.min_passive_long_slip_denom = _as_scalar_float(
            min_passive_long_slip_denom, "min_passive_long_slip_denom"
        )
        self.min_lat_slip_denom = _as_scalar_float(
            min_lat_slip_denom, "min_lat_slip_denom"
        )


@final
class StickyTireParameters(StrictModule, NonTrainableState):
    """Static thresholds and regularization for low-speed sticky-tire constraints."""

    threshold_speed_long: float = eqx.field(static=True)
    threshold_time_long: float = eqx.field(static=True)
    threshold_speed_lat: float = eqx.field(static=True)
    threshold_time_lat: float = eqx.field(static=True)
    damping_long: float = eqx.field(static=True)
    damping_lat: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        threshold_speed_long: float = 0.2,
        threshold_time_long: float = 0.05,
        threshold_speed_lat: float = 0.2,
        threshold_time_lat: float = 0.05,
        damping_long: float = 1.0e7,
        damping_lat: float = 1.0e7,
    ) -> None:
        self.threshold_speed_long = positive_finite_float(
            threshold_speed_long, "threshold_speed_long"
        )
        self.threshold_time_long = _nonnegative_finite_float(
            threshold_time_long, "threshold_time_long"
        )
        self.threshold_speed_lat = positive_finite_float(
            threshold_speed_lat, "threshold_speed_lat"
        )
        self.threshold_time_lat = _nonnegative_finite_float(
            threshold_time_lat, "threshold_time_lat"
        )
        self.damping_long = positive_finite_float(damping_long, "damping_long")
        self.damping_lat = positive_finite_float(damping_lat, "damping_lat")


@final
class StickyTireState(StrictModule):
    """Per-wheel low-speed dwell timers and sticky-constraint activation flags."""

    __strict_contract__ = True

    low_speed_time_long: Float[WheelDim]
    low_speed_time_lat: Float[WheelDim]
    active_long: Bool[WheelDim]
    active_lat: Bool[WheelDim]

    def __init__(
        self,
        low_speed_time_long: ConvertibleToArray,
        low_speed_time_lat: ConvertibleToArray,
        active_long: ArrayLike,
        active_lat: ArrayLike,
    ) -> None:
        t_long = _as_real_float(low_speed_time_long, "low_speed_time_long")
        t_lat = _as_real_float(low_speed_time_lat, "low_speed_time_lat")
        a_long = _as_bool_array(active_long, "active_long")
        a_lat = _as_bool_array(active_lat, "active_lat")
        if t_long.ndim != 1 or t_long.shape != t_lat.shape:
            raise ValueError(
                "StickyTireState low-speed timers must be 1-D with matching shapes."
            )
        if a_long.shape != t_long.shape or a_lat.shape != t_long.shape:
            raise ValueError(
                "StickyTireState active flags must match the wheel timer shape."
            )
        self.low_speed_time_long = t_long
        self.low_speed_time_lat = t_lat
        self.active_long = a_long
        self.active_lat = a_lat

    @classmethod
    def zeros(
        cls,
        num_wheels: int,
        /,
        *,
        dtype: jnp.dtype = jnp.dtype(jnp.float64),
    ) -> StickyTireState:
        """Create a quiescent initial ``StickyTireState`` for ``num_wheels`` wheels."""
        count = positive_integer(num_wheels, "num_wheels")
        return cls(
            jnp.zeros((count,), dtype=dtype),
            jnp.zeros((count,), dtype=dtype),
            jnp.zeros((count,), dtype=jnp.bool_),
            jnp.zeros((count,), dtype=jnp.bool_),
        )


@final
class StickyTireConstraintRows(StrictModule):
    """Per-wheel longitudinal and lateral velocity-constraint rows for rigid-body projection."""

    __strict_contract__ = True

    linear_long: Float[WheelDim, Literal[3]]
    angular_long: Float[WheelDim, Literal[3]]
    linear_lat: Float[WheelDim, Literal[3]]
    angular_lat: Float[WheelDim, Literal[3]]
    damping_long: Float[WheelDim]
    damping_lat: Float[WheelDim]
    max_impulse: Float[WheelDim]
    target_velocity_long: Float[WheelDim]
    target_velocity_lat: Float[WheelDim]
    active_long: Bool[WheelDim]
    active_lat: Bool[WheelDim]

    def __init__(
        self,
        linear_long: ConvertibleToArray,
        angular_long: ConvertibleToArray,
        linear_lat: ConvertibleToArray,
        angular_lat: ConvertibleToArray,
        damping_long: ConvertibleToArray,
        damping_lat: ConvertibleToArray,
        max_impulse: ConvertibleToArray,
        target_velocity_long: ConvertibleToArray,
        target_velocity_lat: ConvertibleToArray,
        active_long: ArrayLike,
        active_lat: ArrayLike,
    ) -> None:
        self.linear_long = _as_real_float(linear_long, "linear_long")
        self.angular_long = _as_real_float(angular_long, "angular_long")
        self.linear_lat = _as_real_float(linear_lat, "linear_lat")
        self.angular_lat = _as_real_float(angular_lat, "angular_lat")
        self.damping_long = _as_real_float(damping_long, "damping_long")
        self.damping_lat = _as_real_float(damping_lat, "damping_lat")
        self.max_impulse = _as_real_float(max_impulse, "max_impulse")
        self.target_velocity_long = _as_real_float(
            target_velocity_long, "target_velocity_long"
        )
        self.target_velocity_lat = _as_real_float(
            target_velocity_lat, "target_velocity_lat"
        )
        self.active_long = _as_bool_array(active_long, "active_long")
        self.active_lat = _as_bool_array(active_lat, "active_lat")


@final
class TireForceEvaluation(StrictModule):
    """Evaluated combined-slip tire forces, aligning moment, wheel torque, and validity."""

    __strict_contract__ = True

    longitudinal_force: Float[AnyShape]
    lateral_force: Float[AnyShape]
    aligning_moment: Float[AnyShape]
    wheel_torque: Float[AnyShape]
    filtered_load: Float[AnyShape]
    effective_friction: Float[AnyShape]
    combined_slip_index: Float[AnyShape]
    friction_circle_utilization: Float[AnyShape]
    validity: ValidityReport

    @checked
    def __init__(
        self,
        longitudinal_force: Float[AnyShape],
        lateral_force: Float[AnyShape],
        aligning_moment: Float[AnyShape],
        wheel_torque: Float[AnyShape],
        filtered_load: Float[AnyShape],
        effective_friction: Float[AnyShape],
        combined_slip_index: Float[AnyShape],
        friction_circle_utilization: Float[AnyShape],
        validity: ValidityReport,
    ) -> None:
        shape = longitudinal_force.shape
        for name, arr in (
            ("lateral_force", lateral_force),
            ("aligning_moment", aligning_moment),
            ("wheel_torque", wheel_torque),
            ("filtered_load", filtered_load),
            ("effective_friction", effective_friction),
            ("combined_slip_index", combined_slip_index),
            ("friction_circle_utilization", friction_circle_utilization),
        ):
            if arr.shape != shape:
                raise ValueError(
                    f"TireForceEvaluation {name} shape {arr.shape} does not match {shape}."
                )
        self.longitudinal_force = longitudinal_force
        self.lateral_force = lateral_force
        self.aligning_moment = aligning_moment
        self.wheel_torque = wheel_torque
        self.filtered_load = filtered_load
        self.effective_friction = effective_friction
        self.combined_slip_index = combined_slip_index
        self.friction_circle_utilization = friction_circle_utilization
        self.validity = validity


def _eval_clamped_1d_spline(
    table: PreparedSplineTable,
    query: Array,
    switch_owner: str,
    /,
) -> Array:
    dtype = query.dtype
    lo, hi = table.axes[0].readable_bounds
    lo_arr = jnp.asarray(lo, dtype=dtype)
    hi_arr = jnp.asarray(hi, dtype=dtype)
    clamped = switch_clip(switch_owner, query, lo_arr, hi_arr)
    return table.evaluate((clamped,)).values.astype(dtype)


def _compute_combined_slip_core(
    long_slip: Array,
    lat_slip: Array,
    camber: Array,
    filtered_load: Array,
    effective_friction: Array,
    params: MichiganTireParameters,
    active_contact: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    dtype = long_slip.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    three = jnp.asarray(3.0, dtype=dtype)
    two_pi = jnp.asarray(_TWO_PI, dtype=dtype)
    max_tan_arg = jnp.asarray(_MAX_TAN_ARGUMENT, dtype=dtype)
    sqrt_eps = jnp.asarray(math.sqrt(float(jnp.finfo(dtype).eps)), dtype=dtype)

    long_stiff = params.longitudinal_stiffness.astype(dtype)
    lat_stiff_y = params.lateral_stiffness_y.astype(dtype)
    lat_stiff_x = params.lateral_stiffness_x.astype(dtype)
    camber_stiff = params.camber_stiffness.astype(dtype)
    rest_load = params.rest_load.astype(dtype)
    pneumatic_trail = params.pneumatic_trail.astype(dtype)

    norm_load = filtered_load / rest_load
    has_lat_x = lat_stiff_x > zero
    safe_lat_x = domain_guard(has_lat_x, lat_stiff_x, one)
    lat_stiff = jnp.where(
        has_lat_x,
        lat_stiff_y * michigan_force_smoothing(three * norm_load / safe_lat_x),
        lat_stiff_y,
    )

    safe_lat_stiff = domain_guard(lat_stiff > zero, lat_stiff, one)
    eff_angle = switch_clip(
        "ground_vehicles.tire.effective_slip_angle_bounds",
        lat_slip + camber * camber_stiff / safe_lat_stiff,
        -max_tan_arg,
        max_tan_arg,
    )
    tan_eff = jnp.tan(eff_angle)

    grip_capacity = effective_friction * filtered_load
    safe_capacity = domain_guard(active_contact, grip_capacity, one)

    stiff_vec = jnp.stack((long_stiff * long_slip, lat_stiff * tan_eff), axis=-1)
    s_comb = safe_norm(stiff_vec, axis=-1)
    k = jnp.where(active_contact, s_comb / safe_capacity, zero)

    k_nu = switch_minimum("ground_vehicles.tire.anisotropy_blend", k, two_pi)
    lat_over_long = lat_stiff / domain_guard(long_stiff > zero, long_stiff, one)
    nu = half * (one + lat_over_long - (one - lat_over_long) * jnp.cos(half * k_nu))

    slip_vec = jnp.stack((long_slip, nu * tan_eff), axis=-1)
    d_norm = safe_norm(slip_vec, axis=-1)

    f_over_k = _michigan_force_over_k(k)
    m_over_k = _michigan_moment_over_k(k)
    f_bar = k * f_over_k
    m_bar = k * m_over_k

    # Factor K out of F_bar(K) and M_bar(K) at small slip D <= sqrt(eps) so the
    # analytic derivatives dF_long/dkappa = C_kappa and dF_lat/dalpha = -C_alpha
    # remain exact through (0, 0) without any 0/0 singularity or deadzone.
    large_slip = d_norm > sqrt_eps
    safe_d = domain_guard(large_slip, d_norm, one)

    f_long_large = grip_capacity * f_bar * (long_slip / safe_d)
    f_lat_large = -grip_capacity * f_bar * (nu * tan_eff / safe_d)
    m_z_large = grip_capacity * pneumatic_trail * m_bar * (nu * tan_eff / safe_d)

    f_long_small = long_stiff * long_slip * f_over_k
    f_lat_small = -lat_stiff * tan_eff * f_over_k
    m_z_small = pneumatic_trail * lat_stiff * tan_eff * m_over_k

    f_long = jnp.where(
        active_contact, jnp.where(large_slip, f_long_large, f_long_small), zero
    )
    f_lat = jnp.where(
        active_contact, jnp.where(large_slip, f_lat_large, f_lat_small), zero
    )
    m_z = jnp.where(active_contact, jnp.where(large_slip, m_z_large, m_z_small), zero)
    return f_long, f_lat, m_z, k


def _build_tire_validity(
    plan_id: str,
    watch_specs: tuple[RegimeWatchSpec, ...],
    utilization: Array,
    raw_norm_load: Array,
    k: Array,
    camber: Array,
    normal_load: Array,
    surface_friction: Array,
    params: MichiganTireParameters,
    outputs_finite: Array,
    /,
) -> ValidityReport:
    dtype = utilization.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    watches = (
        evaluate_regime_watch(watch_specs[0], utilization),
        evaluate_regime_watch(watch_specs[1], raw_norm_load),
        evaluate_regime_watch(watch_specs[2], k),
        evaluate_regime_watch(watch_specs[3], jnp.abs(camber)),
    )
    stiff_ok = (
        (params.longitudinal_stiffness.astype(dtype) > zero)
        & (params.lateral_stiffness_y.astype(dtype) > zero)
        & (params.rest_load.astype(dtype) > zero)
        & (params.lateral_stiffness_x.astype(dtype) >= zero)
    )
    load_ok = normal_load >= zero
    friction_ok = surface_friction >= zero
    reasons = reason_bits_where(outputs_finite, AdmissibilityReason.NONFINITE)
    reasons = reasons | reason_bits_where(load_ok, _TIRE_REASON_NEGATIVE_LOAD)
    reasons = reasons | reason_bits_where(friction_ok, _TIRE_REASON_NEGATIVE_FRICTION)
    reasons = reasons | reason_bits_where(
        jnp.broadcast_to(stiff_ok, utilization.shape), _TIRE_REASON_INVALID_STIFFNESS
    )
    margin = jnp.where(
        outputs_finite & load_ok & friction_ok & stiff_ok,
        jnp.asarray(1.0 + 1.0e-6, dtype=dtype) - utilization,
        jnp.asarray(-1.0, dtype=dtype),
    )
    admissibility = AdmissibilityHeader(
        margin,
        reasons,
        f"michigan-tire:{plan_id}",
        f"tire-eval:{plan_id}",
    )
    return ValidityReport(
        f"michigan-tire:{plan_id}",
        watches,
        admissibility,
        declared_assumptions=(
            "CarSimEd Appendix F combined-slip smoothing polynomials F_bar(K), M_bar(K)",
            "Coulomb friction-circle bound sqrt(F_long^2 + F_lat^2) <= mu * F_z",
            "Quasi-steady contact patch with spline-table load filter and friction-vs-slip curve",
        ),
        neglected_terms=(
            "tire carcass relaxation length dynamics",
            "tire thermal tread temperature evolution",
        ),
        prepared_checks_passed=True,
    )


@final
class PreparedMichiganTire(StrictModule, NonTrainableState):
    """Prepared device-ready Michigan tire evaluator and sticky-tire constraint builder."""

    __strict_contract__ = True

    parameters: MichiganTireParameters
    load_filter: PreparedSplineTable
    friction_vs_slip: PreparedSplineTable
    sticky: StickyTireParameters
    switch_declarations: tuple[SwitchDeclaration, ...] = eqx.field(static=True)
    watch_specs: tuple[RegimeWatchSpec, ...] = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        parameters: MichiganTireParameters,
        load_filter: PreparedSplineTable,
        friction_vs_slip: PreparedSplineTable,
        sticky: StickyTireParameters,
        switch_declarations: tuple[SwitchDeclaration, ...],
        watch_specs: tuple[RegimeWatchSpec, ...],
        plan_id: Identifier,
    ) -> None:
        self.parameters = parameters
        self.load_filter = load_filter
        self.friction_vs_slip = friction_vs_slip
        self.sticky = sticky
        self.switch_declarations = switch_declarations
        self.watch_specs = watch_specs
        self.plan_id = plan_id

    def compute_slips(
        self,
        long_speed: ConvertibleToArray,
        lat_speed: ConvertibleToArray,
        wheel_omega: ConvertibleToArray,
        wheel_radius: ConvertibleToArray,
        /,
        *,
        is_drive_applied: ArrayLike,
        is_brake_applied: ArrayLike,
        parameters: MichiganTireParameters | None = None,
    ) -> tuple[Array, Array]:
        """Compute smooth regularized longitudinal slip ratio and lateral slip angle."""
        params = self.parameters if parameters is None else parameters
        v_long = _as_real_float(long_speed, "long_speed")
        v_lat = _as_real_float(lat_speed, "lat_speed")
        omega = _as_real_float(wheel_omega, "wheel_omega")
        radius = _as_real_float(wheel_radius, "wheel_radius")
        dtype = jnp.result_type(v_long.dtype, v_lat.dtype, omega.dtype, radius.dtype)
        v_long = v_long.astype(dtype)
        v_lat = v_lat.astype(dtype)
        omega = omega.astype(dtype)
        radius = radius.astype(dtype)

        drive_mask = _as_bool_array(is_drive_applied, "is_drive_applied")
        brake_mask = _as_bool_array(is_brake_applied, "is_brake_applied")
        active_torque = drive_mask | brake_mask

        min_long_denom = jnp.where(
            active_torque,
            params.min_active_long_slip_denom.astype(dtype),
            params.min_passive_long_slip_denom.astype(dtype),
        )
        min_lat_denom = params.min_lat_slip_denom.astype(dtype)

        abs_v_long = jnp.abs(v_long)
        wheel_speed = omega * radius
        long_slip = (wheel_speed - v_long) / (abs_v_long + min_long_denom)
        lat_slip = jnp.arctan2(v_lat, abs_v_long + min_lat_denom)
        return long_slip, lat_slip

    def evaluate_forces(
        self,
        long_slip: ConvertibleToArray,
        lat_slip: ConvertibleToArray,
        camber: ConvertibleToArray,
        normal_load: ConvertibleToArray,
        surface_friction: ConvertibleToArray,
        wheel_radius: ConvertibleToArray,
        /,
        *,
        grounded: ArrayLike | None = None,
        parameters: MichiganTireParameters | None = None,
    ) -> TireForceEvaluation:
        """Evaluate combined-slip Michigan tire forces, aligning moment, and wheel torque."""
        params = self.parameters if parameters is None else parameters
        kappa = _as_real_float(long_slip, "long_slip")
        alpha = _as_real_float(lat_slip, "lat_slip")
        gamma = _as_real_float(camber, "camber")
        load = _as_real_float(normal_load, "normal_load")
        mu_surf = _as_real_float(surface_friction, "surface_friction")
        radius = _as_real_float(wheel_radius, "wheel_radius")

        dtype = jnp.result_type(
            kappa.dtype, alpha.dtype, gamma.dtype, load.dtype, mu_surf.dtype, radius.dtype
        )
        shape = jnp.broadcast_shapes(
            kappa.shape, alpha.shape, gamma.shape, load.shape, mu_surf.shape, radius.shape
        )
        kappa = jnp.broadcast_to(kappa.astype(dtype), shape)
        alpha = jnp.broadcast_to(alpha.astype(dtype), shape)
        gamma = jnp.broadcast_to(gamma.astype(dtype), shape)
        load = jnp.broadcast_to(load.astype(dtype), shape)
        mu_surf = jnp.broadcast_to(mu_surf.astype(dtype), shape)
        radius = jnp.broadcast_to(radius.astype(dtype), shape)

        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        grounded_mask = (
            jnp.ones(shape, dtype=jnp.bool_)
            if grounded is None
            else jnp.broadcast_to(_as_bool_array(grounded, "grounded"), shape)
        )

        rest_load = params.rest_load.astype(dtype)
        raw_norm_load = load / domain_guard(rest_load > zero, rest_load, one)
        filt_norm_load = _eval_clamped_1d_spline(
            self.load_filter, raw_norm_load, "ground_vehicles.tire.load_filter_bounds"
        )
        filtered_load = jnp.where(
            grounded_mask & (load > zero), rest_load * filt_norm_load, zero
        )

        mu_mult = _eval_clamped_1d_spline(
            self.friction_vs_slip,
            jnp.abs(kappa),
            "ground_vehicles.tire.friction_curve_bounds",
        )
        effective_friction = jnp.where(
            grounded_mask & (mu_surf > zero), mu_surf * mu_mult, zero
        )
        grip_capacity = effective_friction * filtered_load
        active_contact = grounded_mask & (grip_capacity > zero) & (load > zero)

        f_long, f_lat, m_z, k = _compute_combined_slip_core(
            kappa, alpha, gamma, filtered_load, effective_friction, params, active_contact
        )
        wheel_torque = -f_long * radius
        total_planar = safe_norm(jnp.stack((f_long, f_lat), axis=-1), axis=-1)
        safe_cap = domain_guard(active_contact, grip_capacity, one)
        utilization = jnp.where(active_contact, total_planar / safe_cap, zero)

        outputs_finite = (
            jnp.isfinite(f_long)
            & jnp.isfinite(f_lat)
            & jnp.isfinite(m_z)
            & jnp.isfinite(wheel_torque)
            & jnp.isfinite(filtered_load)
            & jnp.isfinite(effective_friction)
            & jnp.isfinite(k)
        )
        validity = _build_tire_validity(
            self.plan_id,
            self.watch_specs,
            utilization,
            raw_norm_load,
            k,
            gamma,
            load,
            mu_surf,
            params,
            outputs_finite,
        )
        return TireForceEvaluation(
            longitudinal_force=f_long,
            lateral_force=f_lat,
            aligning_moment=m_z,
            wheel_torque=wheel_torque,
            filtered_load=filtered_load,
            effective_friction=effective_friction,
            combined_slip_index=k,
            friction_circle_utilization=utilization,
            validity=validity,
        )

    @checked
    def update_sticky_state(
        self,
        sticky_state: StickyTireState,
        long_speed: ConvertibleToArray,
        lat_speed: ConvertibleToArray,
        wheel_omega: ConvertibleToArray,
        wheel_radius: ConvertibleToArray,
        normal_load: ConvertibleToArray,
        tire_friction: ConvertibleToArray,
        /,
        *,
        is_drive_applied: ArrayLike,
        is_brake_applied: ArrayLike,
        dt: ConvertibleToArray,
    ) -> StickyTireState:
        """Advance low-speed dwell timers and sticky-tire activation flags."""
        v_long = _as_real_float(long_speed, "long_speed")
        v_lat = _as_real_float(lat_speed, "lat_speed")
        omega = _as_real_float(wheel_omega, "wheel_omega")
        radius = _as_real_float(wheel_radius, "wheel_radius")
        load = _as_real_float(normal_load, "normal_load")
        mu = _as_real_float(tire_friction, "tire_friction")
        dt_arr = _as_scalar_float(dt, "dt")
        dtype = sticky_state.low_speed_time_long.dtype

        v_long = v_long.astype(dtype)
        v_lat = v_lat.astype(dtype)
        omega = omega.astype(dtype)
        radius = radius.astype(dtype)
        load = load.astype(dtype)
        mu = mu.astype(dtype)
        dt_val = dt_arr.astype(dtype)
        zero = jnp.asarray(0.0, dtype=dtype)

        drive_mask = _as_bool_array(is_drive_applied, "is_drive_applied")
        brake_mask = _as_bool_array(is_brake_applied, "is_brake_applied")
        any_drive = jnp.any(drive_mask)
        any_brake = jnp.any(brake_mask)
        can_grip = (load * mu) > zero

        v_th_long = jnp.asarray(self.sticky.threshold_speed_long, dtype=dtype)
        t_th_long = jnp.asarray(self.sticky.threshold_time_long, dtype=dtype)
        v_th_lat = jnp.asarray(self.sticky.threshold_speed_lat, dtype=dtype)
        t_th_lat = jnp.asarray(self.sticky.threshold_time_lat, dtype=dtype)

        slow_long = (
            can_grip
            & (~any_drive)
            & (jnp.abs(v_long) < v_th_long)
            & (jnp.abs(omega * radius) < v_th_long)
        )
        new_t_long = jnp.where(slow_long, sticky_state.low_speed_time_long + dt_val, zero)
        locked_braked = slow_long & (any_brake | brake_mask)
        raw_active_long = slow_long & (locked_braked | (new_t_long >= t_th_long))
        active_long = switch_where(
            "ground_vehicles.tire.sticky_longitudinal",
            raw_active_long,
            jnp.ones_like(raw_active_long, dtype=jnp.bool_),
            jnp.zeros_like(raw_active_long, dtype=jnp.bool_),
            indicator=lambda: (
                v_th_long - jnp.maximum(jnp.abs(v_long), jnp.abs(omega * radius))
            ),
        )

        slow_lat = can_grip & (~any_drive) & (jnp.abs(v_lat) < v_th_lat)
        new_t_lat = jnp.where(slow_lat, sticky_state.low_speed_time_lat + dt_val, zero)
        raw_active_lat = (
            slow_lat
            & (new_t_long > zero)
            & ((any_brake | brake_mask) | (new_t_lat >= t_th_lat))
        )
        active_lat = switch_where(
            "ground_vehicles.tire.sticky_lateral",
            raw_active_lat,
            jnp.ones_like(raw_active_lat, dtype=jnp.bool_),
            jnp.zeros_like(raw_active_lat, dtype=jnp.bool_),
            indicator=lambda: v_th_lat - jnp.abs(v_lat),
        )
        return StickyTireState(new_t_long, new_t_lat, active_long, active_lat)

    @checked
    def build_sticky_constraints(
        self,
        sticky_state: StickyTireState,
        long_dir_world: ConvertibleToArray,
        lat_dir_world: ConvertibleToArray,
        lever_arm_world: ConvertibleToArray,
        filtered_load: ConvertibleToArray,
        effective_friction: ConvertibleToArray,
        dt: ConvertibleToArray,
        /,
        *,
        road_velocity_world: ConvertibleToArray | None = None,
    ) -> StickyTireConstraintRows:
        """Assemble per-wheel velocity-constraint Jacobian rows and Coulomb impulse bounds."""
        t_long = _as_real_float(long_dir_world, "long_dir_world")
        t_lat = _as_real_float(lat_dir_world, "lat_dir_world")
        r_arm = _as_real_float(lever_arm_world, "lever_arm_world")
        load = _as_real_float(filtered_load, "filtered_load")
        mu = _as_real_float(effective_friction, "effective_friction")
        dt_val = _as_scalar_float(dt, "dt")

        dtype = jnp.result_type(
            t_long.dtype, t_lat.dtype, r_arm.dtype, load.dtype, mu.dtype
        )
        t_long = t_long.astype(dtype)
        t_lat = t_lat.astype(dtype)
        r_arm = r_arm.astype(dtype)
        load = load.astype(dtype)
        mu = mu.astype(dtype)
        dt_typed = dt_val.astype(dtype)

        num_wheels = t_long.shape[0]
        if (
            t_long.shape != (num_wheels, 3)
            or t_lat.shape != (num_wheels, 3)
            or r_arm.shape != (num_wheels, 3)
        ):
            raise ValueError(
                "Tire directions and lever arms must have shape (N_wheels, 3)."
            )

        ang_long = jnp.cross(r_arm, t_long)
        ang_lat = jnp.cross(r_arm, t_lat)
        if road_velocity_world is None:
            v_target_long = jnp.zeros((num_wheels,), dtype=dtype)
            v_target_lat = jnp.zeros((num_wheels,), dtype=dtype)
        else:
            v_road = _as_real_float(road_velocity_world, "road_velocity_world").astype(
                dtype
            )
            if v_road.shape == (3,):
                v_road = jnp.broadcast_to(v_road[None, :], (num_wheels, 3))
            if v_road.shape != (num_wheels, 3):
                raise ValueError(
                    "road_velocity_world must have shape (3,) or (N_wheels, 3)."
                )
            v_target_long = jnp.sum(v_road * t_long, axis=-1)
            v_target_lat = jnp.sum(v_road * t_lat, axis=-1)

        damp_long = jnp.full((num_wheels,), self.sticky.damping_long, dtype=dtype)
        damp_lat = jnp.full((num_wheels,), self.sticky.damping_lat, dtype=dtype)
        max_impulse = jnp.maximum(mu * load * dt_typed, jnp.asarray(0.0, dtype=dtype))
        return StickyTireConstraintRows(
            linear_long=t_long,
            angular_long=ang_long,
            linear_lat=t_lat,
            angular_lat=ang_lat,
            damping_long=damp_long,
            damping_lat=damp_lat,
            max_impulse=max_impulse,
            target_velocity_long=v_target_long,
            target_velocity_lat=v_target_lat,
            active_long=sticky_state.active_long,
            active_lat=sticky_state.active_lat,
        )


@final
class MichiganTirePlan(StrictModule, NonTrainableState):
    """Host-validated plan for the smooth Michigan / CarSimEd Appendix F tire model."""

    __strict_contract__ = True

    parameters: MichiganTireParameters
    load_filter: SplineTablePlan
    friction_vs_slip: SplineTablePlan
    sticky: StickyTireParameters
    plan_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        parameters: MichiganTireParameters | None = None,
        *,
        load_filter: SplineTablePlan | None = None,
        friction_vs_slip: SplineTablePlan | None = None,
        sticky: StickyTireParameters | None = None,
        plan_id: str | None = None,
    ) -> None:
        resolved_params = MichiganTireParameters() if parameters is None else parameters
        resolved_sticky = StickyTireParameters() if sticky is None else sticky
        _validate_host_positive_scalar(
            resolved_params.longitudinal_stiffness, "longitudinal_stiffness"
        )
        _validate_host_positive_scalar(
            resolved_params.lateral_stiffness_y, "lateral_stiffness_y"
        )
        _validate_host_nonnegative_scalar(
            resolved_params.lateral_stiffness_x, "lateral_stiffness_x"
        )
        _validate_host_nonnegative_scalar(
            resolved_params.camber_stiffness, "camber_stiffness"
        )
        _validate_host_positive_scalar(resolved_params.rest_load, "rest_load")
        _validate_host_nonnegative_scalar(
            resolved_params.pneumatic_trail, "pneumatic_trail"
        )
        _validate_host_positive_scalar(
            resolved_params.min_active_long_slip_denom, "min_active_long_slip_denom"
        )
        _validate_host_positive_scalar(
            resolved_params.min_passive_long_slip_denom, "min_passive_long_slip_denom"
        )
        _validate_host_positive_scalar(
            resolved_params.min_lat_slip_denom, "min_lat_slip_denom"
        )

        resolved_load = (
            default_load_filter_table() if load_filter is None else load_filter
        )
        resolved_friction = (
            default_friction_vs_slip_table()
            if friction_vs_slip is None
            else friction_vs_slip
        )
        _validate_1d_scalar_table(resolved_load, "load_filter")
        _validate_1d_scalar_table(resolved_friction, "friction_vs_slip")

        generated_id = canonical_fingerprint(
            {
                "kind": "michigan-tire-plan",
                "parameters": array_tree_fingerprint(resolved_params),
                "load_filter": resolved_load.plan_id,
                "friction_vs_slip": resolved_friction.plan_id,
                "sticky": {
                    "threshold_speed_long": resolved_sticky.threshold_speed_long,
                    "threshold_time_long": resolved_sticky.threshold_time_long,
                    "threshold_speed_lat": resolved_sticky.threshold_speed_lat,
                    "threshold_time_lat": resolved_sticky.threshold_time_lat,
                    "damping_long": resolved_sticky.damping_long,
                    "damping_lat": resolved_sticky.damping_lat,
                },
            }
        )
        self.parameters = resolved_params
        self.load_filter = resolved_load
        self.friction_vs_slip = resolved_friction
        self.sticky = resolved_sticky
        self.plan_id = (
            generated_id if plan_id is None else canonical_identifier(plan_id, "plan_id")
        )

    def prepare(self) -> PreparedMichiganTire:
        """Prepare spline tables and regime/switch declarations for JAX execution."""
        prepared_load = self.load_filter.prepare()
        prepared_friction = self.friction_vs_slip.prepare()
        return PreparedMichiganTire(
            parameters=self.parameters,
            load_filter=prepared_load,
            friction_vs_slip=prepared_friction,
            sticky=self.sticky,
            switch_declarations=_default_tire_switch_declarations(),
            watch_specs=_default_tire_watch_specs(prepared_load.axes[0].readable_bounds),
            plan_id=self.plan_id,
        )


__all__ = [
    "MichiganTireParameters",
    "MichiganTirePlan",
    "PreparedMichiganTire",
    "StickyTireConstraintRows",
    "StickyTireParameters",
    "StickyTireState",
    "TireForceEvaluation",
    "WheelDim",
    "default_friction_vs_slip_table",
    "default_load_filter_table",
    "michigan_force_smoothing",
    "michigan_moment_smoothing",
]
