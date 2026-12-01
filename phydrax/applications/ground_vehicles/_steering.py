#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Speed-dependent spline steer-gain and exact per-axle Ackermann steering geometry."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import final

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..._admissibility import (
    AdmissibilityHeader,
    AdmissibilityReason,
    domain_guard,
    DOMAIN_REASON_SHIFT,
    evaluate_regime_watch,
    reason_bits_where,
    RegimeWatchSpec,
    switch_clip,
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
    integer,
    positive_finite_float,
    positive_integer,
)
from ...typing import (
    checked,
    ConvertibleToArray,
    Float,
    Identifier,
    Scalar,
    Size,
)
from ...units import ONE, RADIAN
from ._tire import WheelDim


_STEER_REASON_EXCESSIVE_ANGLE = 1 << (DOMAIN_REASON_SHIFT + 0)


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


def default_steer_speed_gain_table(
    *,
    scheme: AxisInterpolationScheme = "cubic-catmull-rom",
) -> SplineTablePlan:
    """Build a speed-dependent steer-gain ``SplineTablePlan`` over ``|v_long|`` in m/s."""
    speeds = np.asarray((0.0, 5.0, 15.0, 30.0, 60.0), dtype=np.float64)
    gains = np.asarray((1.0, 0.95, 0.65, 0.35, 0.20), dtype=np.float64)
    return SplineTablePlan(
        (SplineAxisSpec(speeds, scheme=scheme),), gains, recomputed_in_reverse=False
    )


@final
class AckermannAxleSpec(StrictModule, NonTrainableState):
    """Static Ackermann geometry pairing one left/right steered wheel axle."""

    left_wheel: int = eqx.field(static=True)
    right_wheel: int = eqx.field(static=True)
    track_width: float = eqx.field(static=True)
    wheelbase: float = eqx.field(static=True)
    ackermann_strength: float = eqx.field(static=True)
    steer_scale: float = eqx.field(static=True)

    def __init__(
        self,
        left_wheel: int,
        right_wheel: int,
        *,
        track_width: float,
        wheelbase: float,
        ackermann_strength: float = 1.0,
        steer_scale: float = 1.0,
    ) -> None:
        left = integer(left_wheel, "left_wheel")
        right = integer(right_wheel, "right_wheel")
        if left < 0 or right < 0 or left == right:
            raise ValueError(
                "AckermannAxleSpec requires distinct nonnegative wheel indices."
            )
        track = positive_finite_float(track_width, "track_width")
        base = positive_finite_float(wheelbase, "wheelbase")
        strength = finite_real_scalar(ackermann_strength, "ackermann_strength")
        if strength < 0.0 or strength > 1.0:
            raise ValueError("ackermann_strength must lie in [0.0, 1.0].")
        scale = finite_real_scalar(steer_scale, "steer_scale")
        self.left_wheel = left
        self.right_wheel = right
        self.track_width = track
        self.wheelbase = base
        self.ackermann_strength = strength
        self.steer_scale = scale


@final
class SteeringEvaluation(StrictModule):
    """Per-wheel steer angles, speed gain, zero-slip curvature/radius, and validity."""

    __strict_contract__ = True

    wheel_steer_angles: Float[WheelDim]
    axle_center_angle: Float[Scalar]
    speed_gain: Float[Scalar]
    turning_curvature: Float[Scalar]
    turning_radius: Float[Scalar]
    validity: ValidityReport


def _default_steering_switch_declarations() -> tuple[SwitchDeclaration, ...]:
    return (
        SwitchDeclaration(
            "ground_vehicles.steering.command_bounds",
            "Clamping normalized steering command into [-1, 1].",
            unit=ONE,
            smoothness="kink",
        ),
        SwitchDeclaration(
            "ground_vehicles.steering.speed_gain_bounds",
            "Clamping longitudinal speed magnitude into steer speed-gain SplineTablePlan bounds.",
            unit=ONE,
            smoothness="kink",
        ),
    )


def _default_steering_watch_specs(max_angle: float, /) -> tuple[RegimeWatchSpec, ...]:
    return (
        RegimeWatchSpec(
            "steering.wheel_angle_magnitude",
            "Wheel steer angles stay within mechanical lock-to-lock bounds.",
            "le",
            upper=min(0.49 * math.pi, max_angle * 1.5 + 0.05),
            unit=RADIAN,
            severity="warning",
            remediation="Reduce max_steer_angle or check Ackermann track/wheelbase ratio.",
        ),
    )


@final
class PreparedAckermannSteering(StrictModule, NonTrainableState):
    """Prepared device-ready speed-sensitive Ackermann steering evaluator."""

    __strict_contract__ = True

    max_steer_angle: Float[Scalar]
    wheel_steer_multipliers: Float[WheelDim]
    speed_gain_table: PreparedSplineTable
    wheel_count: Size[WheelDim] = eqx.field(static=True)
    ackermann_axles: tuple[AckermannAxleSpec, ...] = eqx.field(static=True)
    switch_declarations: tuple[SwitchDeclaration, ...] = eqx.field(static=True)
    watch_specs: tuple[RegimeWatchSpec, ...] = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        max_steer_angle: Float[Scalar],
        wheel_steer_multipliers: Float[WheelDim],
        speed_gain_table: PreparedSplineTable,
        wheel_count: Size[WheelDim],
        ackermann_axles: tuple[AckermannAxleSpec, ...],
        switch_declarations: tuple[SwitchDeclaration, ...],
        watch_specs: tuple[RegimeWatchSpec, ...],
        plan_id: Identifier,
    ) -> None:
        self.max_steer_angle = max_steer_angle
        self.wheel_steer_multipliers = wheel_steer_multipliers
        self.speed_gain_table = speed_gain_table
        self.wheel_count = wheel_count
        self.ackermann_axles = ackermann_axles
        self.switch_declarations = switch_declarations
        self.watch_specs = watch_specs
        self.plan_id = plan_id

    def evaluate(
        self,
        steer_command: ConvertibleToArray,
        longitudinal_speed: ConvertibleToArray,
        /,
    ) -> SteeringEvaluation:
        """Compute speed-scaled per-wheel Ackermann steer angles and turning geometry."""
        cmd_raw = _as_scalar_float(steer_command, "steer_command")
        v_long_raw = _as_scalar_float(longitudinal_speed, "longitudinal_speed")
        dtype = jnp.result_type(
            cmd_raw.dtype, v_long_raw.dtype, self.max_steer_angle.dtype
        )
        cmd = cmd_raw.astype(dtype)
        v_long = v_long_raw.astype(dtype)

        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        half = jnp.asarray(0.5, dtype=dtype)
        eps = jnp.asarray(1.0e-12, dtype=dtype)

        cmd_clamped = switch_clip(
            "ground_vehicles.steering.command_bounds", cmd, -one, one
        )
        v_lo, v_hi = self.speed_gain_table.axes[0].readable_bounds
        speed_q = switch_clip(
            "ground_vehicles.steering.speed_gain_bounds",
            jnp.abs(v_long),
            jnp.asarray(v_lo, dtype=dtype),
            jnp.asarray(v_hi, dtype=dtype),
        )
        speed_gain = self.speed_gain_table.evaluate((speed_q,)).values.astype(dtype)
        axle_center = cmd_clamped * self.max_steer_angle.astype(dtype) * speed_gain

        angles = axle_center * self.wheel_steer_multipliers.astype(dtype)
        turning_curvature = zero
        turning_radius = jnp.asarray(jnp.inf, dtype=dtype)

        for idx, axle in enumerate(self.ackermann_axles):
            delta = axle_center * jnp.asarray(axle.steer_scale, dtype=dtype)
            sin_d = jnp.sin(delta)
            cos_d = jnp.cos(delta)
            wb = jnp.asarray(axle.wheelbase, dtype=dtype)
            half_track = half * jnp.asarray(axle.track_width, dtype=dtype)
            strength = jnp.asarray(axle.ackermann_strength, dtype=dtype)

            # Smooth C^inf Ackermann geometry through delta = 0:
            # cot(delta_outer) - cot(delta_inner) = track_width / wheelbase identically.
            left_exact = jnp.arctan2(wb * sin_d, wb * cos_d - half_track * sin_d)
            right_exact = jnp.arctan2(wb * sin_d, wb * cos_d + half_track * sin_d)
            left_angle = delta + strength * (left_exact - delta)
            right_angle = delta + strength * (right_exact - delta)
            angles = (
                angles.at[axle.left_wheel]
                .set(left_angle)
                .at[axle.right_wheel]
                .set(right_angle)
            )
            if idx == 0:
                turning_curvature = jnp.tan(delta) / wb
                abs_curv = jnp.abs(turning_curvature)
                is_turning = abs_curv > eps
                safe_curv = domain_guard(is_turning, abs_curv, one)
                turning_radius = jnp.where(
                    is_turning, one / safe_curv, jnp.asarray(jnp.inf, dtype=dtype)
                )

        max_abs_angle = jnp.max(jnp.abs(angles))
        outputs_finite = (
            jnp.all(jnp.isfinite(angles))
            & jnp.isfinite(axle_center)
            & jnp.isfinite(speed_gain)
            & jnp.isfinite(turning_curvature)
        )
        limit_angle = jnp.asarray(0.49 * math.pi, dtype=dtype)
        angle_ok = max_abs_angle < limit_angle
        reasons = reason_bits_where(outputs_finite, AdmissibilityReason.NONFINITE)
        reasons = reasons | reason_bits_where(angle_ok, _STEER_REASON_EXCESSIVE_ANGLE)
        margin = jnp.where(
            outputs_finite & angle_ok,
            limit_angle - max_abs_angle,
            jnp.asarray(-1.0, dtype=dtype),
        )
        admissibility = AdmissibilityHeader(
            margin,
            reasons,
            f"steering:{self.plan_id}",
            f"steering-eval:{self.plan_id}",
        )
        watches = (evaluate_regime_watch(self.watch_specs[0], max_abs_angle),)
        validity = ValidityReport(
            f"steering:{self.plan_id}",
            watches,
            admissibility,
            declared_assumptions=(
                "Exact planar Ackermann inner/outer steering geometry",
                "Speed-dependent steering gain via SplineTablePlan",
            ),
            neglected_terms=("steering rack compliance and tie-rod bump steer",),
            prepared_checks_passed=True,
        )
        return SteeringEvaluation(
            wheel_steer_angles=angles,
            axle_center_angle=axle_center,
            speed_gain=speed_gain,
            turning_curvature=turning_curvature,
            turning_radius=turning_radius,
            validity=validity,
        )


@final
class AckermannSteeringPlan(StrictModule, NonTrainableState):
    """Host-validated plan for speed-sensitive Ackermann vehicle steering."""

    __strict_contract__ = True

    max_steer_angle: Float[Scalar]
    wheel_steer_multipliers: Float[WheelDim]
    speed_gain_table: SplineTablePlan
    wheel_count: Size[WheelDim] = eqx.field(static=True)
    ackermann_axles: tuple[AckermannAxleSpec, ...] = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        num_wheels: int,
        *,
        max_steer_angle: ConvertibleToArray = 0.6,
        wheel_steer_multipliers: ConvertibleToArray | None = None,
        ackermann_axles: Sequence[AckermannAxleSpec] = (),
        speed_gain_table: SplineTablePlan | None = None,
        plan_id: str | None = None,
    ) -> None:
        count = positive_integer(num_wheels, "num_wheels")
        max_angle = _as_scalar_float(max_steer_angle, "max_steer_angle")
        if isinstance(max_angle, jax.core.Tracer):
            raise TypeError("max_steer_angle must be concrete during plan creation.")
        max_angle_val = positive_finite_float(
            float(np.asarray(jax.device_get(max_angle), dtype=np.float64)),
            "max_steer_angle",
        )
        if max_angle_val >= 0.48 * math.pi:
            raise ValueError(
                "max_steer_angle must be strictly less than 0.48*pi radians."
            )

        if wheel_steer_multipliers is None:
            mults = jnp.zeros((count,), dtype=jnp.float64)
        else:
            mults = _as_real_float(
                wheel_steer_multipliers, "wheel_steer_multipliers"
            ).astype(jnp.float64)
            if mults.shape != (count,):
                raise ValueError(
                    f"wheel_steer_multipliers must have shape ({count},); got {mults.shape}."
                )
            if isinstance(mults, jax.core.Tracer):
                raise TypeError(
                    "wheel_steer_multipliers must be concrete during plan creation."
                )
            if not np.all(
                np.isfinite(np.asarray(jax.device_get(mults), dtype=np.float64))
            ):
                raise ValueError("wheel_steer_multipliers must be finite.")

        resolved_table = (
            default_steer_speed_gain_table()
            if speed_gain_table is None
            else speed_gain_table
        )
        if len(resolved_table.axes) != 1 or resolved_table.value_shape != ():
            raise ValueError("speed_gain_table must be a 1-D scalar SplineTablePlan.")
        table_vals = np.asarray(resolved_table.values, dtype=np.float64)
        if float(np.min(table_vals)) < 0.0:
            raise ValueError("speed_gain_table values must be nonnegative.")
        max_speed_gain = max(1.0, float(np.max(table_vals)))

        axles = tuple(ackermann_axles)
        used_wheels: set[int] = set()
        for axle in axles:
            if not isinstance(axle, AckermannAxleSpec):
                raise TypeError(
                    "ackermann_axles must contain AckermannAxleSpec instances."
                )
            if axle.left_wheel >= count or axle.right_wheel >= count:
                raise ValueError(
                    f"AckermannAxleSpec wheel indices ({axle.left_wheel}, {axle.right_wheel}) "
                    f"out of range for {count} wheels."
                )
            if axle.left_wheel in used_wheels or axle.right_wheel in used_wheels:
                raise ValueError(
                    "Each wheel may belong to at most one AckermannAxleSpec."
                )
            used_wheels.add(axle.left_wheel)
            used_wheels.add(axle.right_wheel)
            # Ensure axle center and inner wheel cannot reach +/- 90 deg at full lock.
            max_eff = abs(axle.steer_scale) * max_angle_val * max_speed_gain
            if max_eff >= 0.48 * math.pi:
                raise ValueError(
                    "Effective axle steer angle abs(steer_scale) * max_steer_angle * "
                    "max_speed_gain must be strictly less than 0.48*pi radians."
                )
            if math.tan(max_eff) * (0.5 * axle.track_width) >= 0.98 * axle.wheelbase:
                raise ValueError(
                    "Ackermann geometry is singular at max_steer_angle: "
                    "reduce max_steer_angle or increase wheelbase/track_width ratio."
                )

        generated_id = canonical_fingerprint(
            {
                "kind": "ackermann-steering-plan",
                "wheel_count": count,
                "max_steer_angle": array_tree_fingerprint(max_angle),
                "wheel_steer_multipliers": array_tree_fingerprint(mults),
                "ackermann_axles": tuple(
                    (
                        a.left_wheel,
                        a.right_wheel,
                        a.track_width,
                        a.wheelbase,
                        a.ackermann_strength,
                        a.steer_scale,
                    )
                    for a in axles
                ),
                "speed_gain_table": resolved_table.plan_id,
            }
        )
        self.max_steer_angle = max_angle.astype(jnp.float64)
        self.wheel_steer_multipliers = mults
        self.speed_gain_table = resolved_table
        self.wheel_count = count
        self.ackermann_axles = axles
        self.plan_id = (
            generated_id if plan_id is None else canonical_identifier(plan_id, "plan_id")
        )

    def prepare(self) -> PreparedAckermannSteering:
        """Prepare the speed-gain spline table and runtime Ackermann steering evaluator."""
        max_angle_val = float(
            np.asarray(jax.device_get(self.max_steer_angle), dtype=np.float64)
        )
        return PreparedAckermannSteering(
            max_steer_angle=self.max_steer_angle,
            wheel_steer_multipliers=self.wheel_steer_multipliers,
            speed_gain_table=self.speed_gain_table.prepare(),
            wheel_count=self.wheel_count,
            ackermann_axles=self.ackermann_axles,
            switch_declarations=_default_steering_switch_declarations(),
            watch_specs=_default_steering_watch_specs(max_angle_val),
            plan_id=self.plan_id,
        )


__all__ = [
    "AckermannAxleSpec",
    "AckermannSteeringPlan",
    "PreparedAckermannSteering",
    "SteeringEvaluation",
    "default_steer_speed_gain_table",
]
