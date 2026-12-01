#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Coupled implicit engine-clutch-gearbox-differential drivetrain via phydrax.linalg."""

from __future__ import annotations

from collections.abc import Sequence
from typing import assert_never, final, Literal, NamedTuple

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
    switch_clip,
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
    integer,
    nonnegative_integer,
    positive_finite_float,
    positive_integer,
)
from ...linalg import (
    DenseLinearOperator,
    DenseLU,
    DifferentiationPolicy,
    FailurePolicy,
    LinearDerivativeSolvePolicy,
    LinearSolvePolicy,
    LinearSystem,
    solve,
)
from ...typing import (
    Bool,
    checked,
    ConvertibleToArray,
    Dim,
    Float,
    Float64,
    Identifier,
    Int32,
    parse,
    Scalar,
    Size,
)
from ...units import NEWTON_METER, ONE, RADIAN_PER_SECOND
from ._tire import WheelDim


type DifferentialKind = Literal[
    "direct",
    "open",
    "limited-slip",
    "locked",
    "multi-wheel",
    "tracked-tank",
]


class GearDim(Dim, minimum=1):
    """Gearbox ratio table dimension."""


_DRIVETRAIN_REASON_SOLVE_FAILED = 1 << (DOMAIN_REASON_SHIFT + 0)
_DRIVETRAIN_REASON_CONSERVATION = 1 << (DOMAIN_REASON_SHIFT + 1)
_HIGHEST = jax.lax.Precision.HIGHEST
_AUTOMATIC_GEAR_SENTINEL = -1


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


def _as_scalar_int32(value: ArrayLike, name: str, /) -> Array:
    arr = jnp.asarray(value)
    if arr.dtype == jnp.bool_ or not jnp.issubdtype(arr.dtype, jnp.integer):
        raise TypeError(f"{name} must be an integer scalar, got dtype {arr.dtype}.")
    if arr.shape != ():
        raise ValueError(f"{name} must be scalar, got shape {arr.shape}.")
    return arr.astype(jnp.int32)


def _as_scalar_bool(value: ArrayLike, name: str, /) -> Array:
    arr = jnp.asarray(value)
    if arr.dtype != jnp.bool_ or arr.shape != ():
        raise TypeError(f"{name} must be a scalar boolean array.")
    return arr


def _nonnegative_finite_float(value: object, name: str, /) -> float:
    result = finite_real_scalar(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return result


def _validate_host_scalar(
    value: Array,
    name: str,
    /,
    *,
    strictly_positive: bool = False,
    nonnegative: bool = False,
) -> float:
    if isinstance(value, jax.core.Tracer):
        raise TypeError(f"{name} must be concrete on host during plan creation.")
    scalar = float(np.asarray(jax.device_get(value), dtype=np.float64))
    if strictly_positive:
        return positive_finite_float(scalar, name)
    if nonnegative:
        return _nonnegative_finite_float(scalar, name)
    return finite_real_scalar(scalar, name)


def _validate_host_array(
    value: Array,
    name: str,
    /,
    *,
    nonnegative: bool = False,
) -> np.ndarray:
    if isinstance(value, jax.core.Tracer):
        raise TypeError(f"{name} must be concrete on host during plan creation.")
    arr = np.asarray(jax.device_get(value), dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite.")
    if nonnegative and bool(np.any(arr < 0.0)):
        raise ValueError(f"{name} must be nonnegative.")
    return arr


def _validate_acyclic_pairs(
    pairs: tuple[tuple[int, int], ...],
    driven_set: set[int],
    /,
) -> None:
    parent: dict[int, int] = {}

    def _find(node: int) -> int:
        root = node
        while parent.get(root, root) != root:
            root = parent[root]
        while parent.get(node, node) != root:
            nxt = parent[node]
            parent[node] = root
            node = nxt
        return root

    for left, right in pairs:
        if left not in driven_set or right not in driven_set:
            raise ValueError(
                f"Differential pair ({left}, {right}) must reference driven wheels."
            )
        if left == right:
            raise ValueError("Differential pair must connect two distinct wheels.")
        ra = _find(left)
        rb = _find(right)
        if ra == rb:
            raise ValueError(
                "Differential locked_pairs contain a redundant cycle; remove duplicate "
                "dependencies so speed-ratio constraints remain full row rank."
            )
        parent[ra] = rb


def default_engine_torque_curve(
    *,
    scheme: AxisInterpolationScheme = "cubic-catmull-rom",
) -> SplineTablePlan:
    """Build a canonical normalized engine torque curve over ``omega / max_omega in [0, 1]``."""
    knots = np.asarray((0.0, 0.25, 0.5, 0.75, 1.0), dtype=np.float64)
    values = np.asarray((0.72, 0.92, 1.0, 0.95, 0.78), dtype=np.float64)
    return SplineTablePlan(
        (SplineAxisSpec(knots, scheme=scheme),), values, recomputed_in_reverse=False
    )


@final
class EngineParameters(StrictModule):
    """Differentiable engine inertia, damping, torque, and speed-limit parameters."""

    __strict_contract__ = True

    peak_torque: Float[Scalar]
    idle_omega: Float[Scalar]
    max_omega: Float[Scalar]
    moi: Float[Scalar]
    damping_full_throttle: Float[Scalar]
    damping_zero_throttle_clutch_engaged: Float[Scalar]
    damping_zero_throttle_clutch_disengaged: Float[Scalar]

    def __init__(
        self,
        *,
        peak_torque: ConvertibleToArray = 450.0,
        idle_omega: ConvertibleToArray = 80.0,
        max_omega: ConvertibleToArray = 650.0,
        moi: ConvertibleToArray = 0.35,
        damping_full_throttle: ConvertibleToArray = 0.15,
        damping_zero_throttle_clutch_engaged: ConvertibleToArray = 1.5,
        damping_zero_throttle_clutch_disengaged: ConvertibleToArray = 0.35,
    ) -> None:
        self.peak_torque = _as_scalar_float(peak_torque, "peak_torque")
        self.idle_omega = _as_scalar_float(idle_omega, "idle_omega")
        self.max_omega = _as_scalar_float(max_omega, "max_omega")
        self.moi = _as_scalar_float(moi, "moi")
        self.damping_full_throttle = _as_scalar_float(
            damping_full_throttle, "damping_full_throttle"
        )
        self.damping_zero_throttle_clutch_engaged = _as_scalar_float(
            damping_zero_throttle_clutch_engaged,
            "damping_zero_throttle_clutch_engaged",
        )
        self.damping_zero_throttle_clutch_disengaged = _as_scalar_float(
            damping_zero_throttle_clutch_disengaged,
            "damping_zero_throttle_clutch_disengaged",
        )


@final
class ClutchParameters(StrictModule):
    """Differentiable clutch coupling stiffness parameter."""

    __strict_contract__ = True

    strength: Float[Scalar]

    def __init__(self, *, strength: ConvertibleToArray = 12.0) -> None:
        self.strength = _as_scalar_float(strength, "strength")


@final
class GearboxParameters(StrictModule):
    """Differentiable gearbox ratio schedule and shift-duration metadata."""

    __strict_contract__ = True

    gear_ratios: Float[GearDim]
    final_ratio: Float[Scalar]
    neutral_gear_index: int = eqx.field(static=True)
    switch_time: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        gear_ratios: ConvertibleToArray = (-3.5, 0.0, 3.6, 2.2, 1.5, 1.1, 0.85),
        final_ratio: ConvertibleToArray = 3.73,
        neutral_gear_index: int = 1,
        switch_time: float = 0.15,
    ) -> None:
        ratios = _as_real_float(gear_ratios, "gear_ratios")
        if ratios.ndim != 1 or ratios.shape[0] < 2:
            raise ValueError("gear_ratios must be a 1-D array with at least 2 entries.")
        neutral = nonnegative_integer(neutral_gear_index, "neutral_gear_index")
        if neutral >= ratios.shape[0]:
            raise ValueError(
                f"neutral_gear_index {neutral} out of bounds for {ratios.shape[0]} gears."
            )
        self.gear_ratios = ratios
        self.final_ratio = _as_scalar_float(final_ratio, "final_ratio")
        self.neutral_gear_index = neutral
        self.switch_time = _nonnegative_finite_float(switch_time, "switch_time")


@final
class AutoboxParameters(StrictModule, NonTrainableState):
    """Automatic-transmission upshift/downshift thresholds and shift latency."""

    __strict_contract__ = True

    up_ratios: Float64[GearDim]
    down_ratios: Float64[GearDim]
    latency: float = eqx.field(static=True)
    enabled: bool = eqx.field(static=True)

    def __init__(
        self,
        *,
        up_ratios: ConvertibleToArray = (0.65, 0.65, 0.85, 0.85, 0.85, 0.85, 0.99),
        down_ratios: ConvertibleToArray = (0.0, 0.0, 0.30, 0.45, 0.50, 0.55, 0.60),
        latency: float = 0.5,
        enabled: bool = True,
    ) -> None:
        up = np.asarray(up_ratios, dtype=np.float64)
        down = np.asarray(down_ratios, dtype=np.float64)
        if up.ndim != 1 or up.shape != down.shape or up.shape[0] < 2:
            raise ValueError(
                "Autobox up_ratios and down_ratios must match 1-D gear shape."
            )
        if not (np.all(np.isfinite(up)) and np.all(np.isfinite(down))):
            raise ValueError("Autobox shift ratios must be finite.")
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be a bool.")
        self.up_ratios = jnp.asarray(up, dtype=jnp.float64)
        self.down_ratios = jnp.asarray(down, dtype=jnp.float64)
        self.latency = _nonnegative_finite_float(latency, "latency")
        self.enabled = enabled


def _resolve_driven_indices(
    parsed_kind: DifferentialKind,
    t_ratios: Array,
    driven_indices: Sequence[int] | None,
    num_wheels: int,
    /,
) -> tuple[int, ...]:
    if driven_indices is not None:
        resolved = tuple(integer(idx, "driven_indices") for idx in driven_indices)
        if len(set(resolved)) != len(resolved):
            raise ValueError("driven_indices must contain unique wheel indices.")
        if any(idx < 0 or idx >= num_wheels for idx in resolved):
            raise ValueError("driven_indices out of bounds for wheel count.")
        return resolved
    ratios_host = _validate_host_array(t_ratios, "torque_ratios")
    resolved = tuple(
        idx for idx in range(num_wheels) if abs(float(ratios_host[idx])) > 0.0
    )
    match parsed_kind:
        case "direct":
            return resolved
        case "open" | "limited-slip" | "locked" | "multi-wheel" | "tracked-tank":
            return resolved if resolved else tuple(range(num_wheels))
        case _ as unreachable:
            assert_never(unreachable)


def _merge_track_driven_indices(
    parsed_kind: DifferentialKind,
    resolved_driven: tuple[int, ...],
    resolved_tracks: tuple[tuple[int, ...], ...],
    num_wheels: int,
    /,
) -> tuple[int, ...]:
    match parsed_kind:
        case "tracked-tank":
            if not resolved_tracks:
                return resolved_driven
            track_wheels = tuple(w for group in resolved_tracks for w in group)
            if len(set(track_wheels)) != len(track_wheels):
                raise ValueError("Each wheel may belong to at most one tank track.")
            if any(w < 0 or w >= num_wheels for w in track_wheels):
                raise ValueError("track_wheel_groups contains out-of-range wheel index.")
            merged = list(resolved_driven)
            for w in track_wheels:
                if w not in merged:
                    merged.append(w)
            return tuple(merged)
        case "direct" | "open" | "limited-slip" | "locked" | "multi-wheel":
            return resolved_driven
        case _ as unreachable:
            assert_never(unreachable)


@final
class DifferentialParameters(StrictModule):
    """Differential topology, torque split, speed weights, and locking configuration."""

    __strict_contract__ = True

    kind: DifferentialKind = eqx.field(static=True)
    torque_ratios: Float[WheelDim]
    speed_weights: Float[WheelDim]
    direct_drive_max_torques: Float[WheelDim]
    driven_indices: tuple[int, ...] = eqx.field(static=True)
    locked_pairs: tuple[tuple[int, int], ...] = eqx.field(static=True)
    track_wheel_groups: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    lsd_bias_ratio: float = eqx.field(static=True)
    lsd_target_ratio: float = eqx.field(static=True)
    lsd_lock_rate: float = eqx.field(static=True)
    lsd_compliance: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        kind: DifferentialKind = "open",
        torque_ratios: ConvertibleToArray = (0.25, 0.25, 0.25, 0.25),
        speed_weights: ConvertibleToArray | None = None,
        driven_indices: Sequence[int] | None = None,
        locked_pairs: Sequence[tuple[int, int]] = (),
        track_wheel_groups: Sequence[Sequence[int]] = (),
        lsd_bias_ratio: float = 1.3,
        lsd_target_ratio: float = 1.2,
        lsd_lock_rate: float = 10.0,
        lsd_compliance: float = 0.0,
        direct_drive_max_torques: ConvertibleToArray | None = None,
    ) -> None:
        parsed_kind = parse(kind, DifferentialKind, "kind")
        t_ratios = _as_real_float(torque_ratios, "torque_ratios")
        if t_ratios.ndim != 1 or t_ratios.shape[0] < 1:
            raise ValueError("torque_ratios must be a non-empty 1-D array.")
        num_wheels = t_ratios.shape[0]
        s_weights = (
            t_ratios
            if speed_weights is None
            else _as_real_float(speed_weights, "speed_weights").astype(t_ratios.dtype)
        )
        if s_weights.shape != (num_wheels,):
            raise ValueError("speed_weights must match torque_ratios shape.")
        direct_max = (
            jnp.full((num_wheels,), 600.0, dtype=t_ratios.dtype)
            if direct_drive_max_torques is None
            else _as_real_float(
                direct_drive_max_torques, "direct_drive_max_torques"
            ).astype(t_ratios.dtype)
        )
        if direct_max.shape != (num_wheels,):
            raise ValueError("direct_drive_max_torques must match torque_ratios shape.")

        resolved_driven = _resolve_driven_indices(
            parsed_kind, t_ratios, driven_indices, num_wheels
        )
        resolved_pairs = tuple(
            (integer(pair[0], "locked_pairs[0]"), integer(pair[1], "locked_pairs[1]"))
            for pair in locked_pairs
        )
        resolved_tracks = tuple(
            tuple(integer(w, "track_wheel_groups") for w in group)
            for group in track_wheel_groups
        )
        resolved_driven = _merge_track_driven_indices(
            parsed_kind, resolved_driven, resolved_tracks, num_wheels
        )

        bias = positive_finite_float(lsd_bias_ratio, "lsd_bias_ratio")
        target = positive_finite_float(lsd_target_ratio, "lsd_target_ratio")
        if bias < 1.0 or target < 1.0 or target > bias:
            raise ValueError(
                "LSD ratios must satisfy 1.0 <= lsd_target_ratio <= lsd_bias_ratio."
            )
        lock_rate = _nonnegative_finite_float(lsd_lock_rate, "lsd_lock_rate")
        compliance = _nonnegative_finite_float(lsd_compliance, "lsd_compliance")

        self.kind = parsed_kind
        self.torque_ratios = t_ratios
        self.speed_weights = s_weights
        self.direct_drive_max_torques = direct_max
        self.driven_indices = resolved_driven
        self.locked_pairs = resolved_pairs
        self.track_wheel_groups = resolved_tracks
        self.lsd_bias_ratio = bias
        self.lsd_target_ratio = target
        self.lsd_lock_rate = lock_rate
        self.lsd_compliance = compliance


@final
class DrivetrainState(StrictModule):
    """Dynamic rotational speeds and gearbox/autobox state."""

    __strict_contract__ = True

    wheel_omega: Float[WheelDim]
    wheel_angle: Float[WheelDim]
    engine_omega: Float[Scalar]
    current_gear: Int32[Scalar]
    target_gear: Int32[Scalar]
    gear_switch_time: Float[Scalar]
    time_since_last_shift: Float[Scalar]
    autobox_active_shift: Bool[Scalar]

    def __init__(
        self,
        wheel_omega: ConvertibleToArray,
        wheel_angle: ConvertibleToArray,
        engine_omega: ConvertibleToArray,
        current_gear: ArrayLike,
        target_gear: ArrayLike,
        gear_switch_time: ConvertibleToArray,
        time_since_last_shift: ConvertibleToArray,
        autobox_active_shift: ArrayLike,
    ) -> None:
        omega = _as_real_float(wheel_omega, "wheel_omega")
        angle = _as_real_float(wheel_angle, "wheel_angle")
        if omega.ndim != 1 or angle.shape != omega.shape:
            raise ValueError("wheel_omega and wheel_angle must share 1-D wheel shape.")
        self.wheel_omega = omega
        self.wheel_angle = angle
        self.engine_omega = _as_scalar_float(engine_omega, "engine_omega")
        self.current_gear = _as_scalar_int32(current_gear, "current_gear")
        self.target_gear = _as_scalar_int32(target_gear, "target_gear")
        self.gear_switch_time = _as_scalar_float(gear_switch_time, "gear_switch_time")
        self.time_since_last_shift = _as_scalar_float(
            time_since_last_shift, "time_since_last_shift"
        )
        self.autobox_active_shift = _as_scalar_bool(
            autobox_active_shift, "autobox_active_shift"
        )

    @classmethod
    def initial(
        cls,
        num_wheels: int,
        /,
        *,
        wheel_omega: ConvertibleToArray | None = None,
        engine_omega: float = 100.0,
        gear: int = 2,
        dtype: jnp.dtype = jnp.dtype(jnp.float64),
    ) -> DrivetrainState:
        """Create a settled initial ``DrivetrainState``."""
        count = positive_integer(num_wheels, "num_wheels")
        w_omega = (
            jnp.zeros((count,), dtype=dtype)
            if wheel_omega is None
            else jnp.broadcast_to(
                _as_real_float(wheel_omega, "wheel_omega").astype(dtype), (count,)
            )
        )
        gear_idx = nonnegative_integer(gear, "gear")
        return cls(
            wheel_omega=w_omega,
            wheel_angle=jnp.zeros((count,), dtype=dtype),
            engine_omega=jnp.asarray(engine_omega, dtype=dtype),
            current_gear=jnp.asarray(gear_idx, dtype=jnp.int32),
            target_gear=jnp.asarray(gear_idx, dtype=jnp.int32),
            gear_switch_time=jnp.asarray(-1.0, dtype=dtype),
            time_since_last_shift=jnp.asarray(10.0, dtype=dtype),
            autobox_active_shift=jnp.asarray(False, dtype=jnp.bool_),
        )


@final
class DrivetrainStepResult(StrictModule):
    """Coupled drivetrain step output with exact torque and conservation diagnostics."""

    __strict_contract__ = True

    state: DrivetrainState
    clutch_torque: Float[Scalar]
    clutch_slip: Float[Scalar]
    engine_drive_torque: Float[Scalar]
    effective_gear_ratio: Float[Scalar]
    wheel_drive_torques: Float[WheelDim]
    differential_constraint_torques: Float[WheelDim]
    torque_conservation_residual: Float[Scalar]
    is_drive_applied: Bool[WheelDim]
    is_brake_applied: Bool[WheelDim]
    linear_solve_successful: Bool[Scalar]
    validity: ValidityReport


def _default_drivetrain_switch_declarations() -> tuple[SwitchDeclaration, ...]:
    return (
        SwitchDeclaration(
            "ground_vehicles.drivetrain.engine_curve_bounds",
            "Clamping normalized engine omega into torque-curve SplineTablePlan bounds.",
            unit=ONE,
            smoothness="kink",
        ),
        SwitchDeclaration(
            "ground_vehicles.drivetrain.engine_omega_clamp",
            "Clamping engine angular speed between idle_omega and max_omega.",
            unit=RADIAN_PER_SECOND,
            smoothness="kink",
        ),
        SwitchDeclaration(
            "ground_vehicles.drivetrain.brake_zero_lock",
            "Locking braked wheel angular speed at zero across a sign crossing.",
            unit=RADIAN_PER_SECOND,
            smoothness="jump",
        ),
        SwitchDeclaration(
            "ground_vehicles.drivetrain.lsd_lock_activation",
            "Activation of limited-slip differential speed-ratio KKT constraint.",
            unit=ONE,
            smoothness="jump",
        ),
    )


def _default_drivetrain_watch_specs(max_omega: float, /) -> tuple[RegimeWatchSpec, ...]:
    return (
        RegimeWatchSpec(
            "drivetrain.torque_conservation_residual",
            "Coupled engine-clutch-differential torque conservation residual.",
            "le",
            upper=1.0e-6,
            unit=NEWTON_METER,
            severity="error",
            remediation="Inspect drivetrain KKT solve conditioning or inertia parameters.",
        ),
        RegimeWatchSpec(
            "drivetrain.engine_omega_upper",
            "Engine rotational speed stays within configured maximum redline.",
            "le",
            upper=max_omega * 1.001,
            unit=RADIAN_PER_SECOND,
            severity="warning",
            remediation="Shift up or adjust autobox upshift thresholds.",
        ),
    )


def _solve_dense_lu_with_status(
    matrix: Array, rhs: Array, problem_id: str, /
) -> tuple[Array, Array]:
    policy = LinearSolvePolicy(
        DenseLU(),
        differentiation=DifferentiationPolicy("mathematical"),
        derivative_solve=LinearDerivativeSolvePolicy(route="primal-factors"),
        failure=FailurePolicy("status"),
    )
    res = solve(
        LinearSystem(
            DenseLinearOperator(matrix, operator_id=problem_id),
            problem_id=problem_id,
        ),
        rhs,
        policy=policy,
    )
    return jnp.asarray(res.value, dtype=matrix.dtype), jnp.all(res.successful)


def _update_gearbox_and_autobox(
    state: DrivetrainState,
    gear_command: Array,
    throttle: Array,
    engine_max_omega: Array,
    gearbox: GearboxParameters,
    autobox: AutoboxParameters,
    dt: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    dtype = dt.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    neg_one = jnp.asarray(-1.0, dtype=dtype)
    neutral = jnp.asarray(gearbox.neutral_gear_index, dtype=jnp.int32)
    num_gears = jnp.asarray(gearbox.gear_ratios.shape[0], dtype=jnp.int32)
    one_i = jnp.asarray(1, dtype=jnp.int32)

    curr_gear = state.current_gear
    targ_gear = state.target_gear
    switch_t = state.gear_switch_time.astype(dtype)
    since_shift = state.time_since_last_shift.astype(dtype)
    auto_shift = state.autobox_active_shift

    use_auto = jnp.asarray(autobox.enabled, dtype=jnp.bool_) & (
        gear_command == jnp.asarray(_AUTOMATIC_GEAR_SENTINEL, dtype=jnp.int32)
    )
    shift_done = curr_gear == targ_gear
    auto_shift_cleared = jnp.where(auto_shift & shift_done, False, auto_shift)
    eff_throttle = jnp.where(
        use_auto & auto_shift_cleared & (~shift_done), zero, throttle
    )

    norm_omega = state.engine_omega.astype(dtype) / domain_guard(
        engine_max_omega > zero, engine_max_omega, jnp.asarray(1.0, dtype=dtype)
    )
    safe_gear_idx = jnp.clip(
        curr_gear, jnp.asarray(0, dtype=jnp.int32), num_gears - one_i
    )
    up_ratio = autobox.up_ratios.astype(dtype)[safe_gear_idx]
    down_ratio = autobox.down_ratios.astype(dtype)[safe_gear_idx]
    latency = jnp.asarray(autobox.latency, dtype=dtype)

    ready_auto = use_auto & shift_done
    in_neutral_or_rev = (curr_gear <= neutral) & ((neutral + one_i) < num_gears)
    past_latency = since_shift >= latency
    want_up = (
        (~in_neutral_or_rev)
        & past_latency
        & (norm_omega > up_ratio)
        & ((curr_gear + one_i) < num_gears)
    )
    want_down = (
        (~in_neutral_or_rev)
        & past_latency
        & (norm_omega < down_ratio)
        & (curr_gear > (neutral + one_i))
    )

    auto_target = jnp.where(
        in_neutral_or_rev,
        neutral + one_i,
        jnp.where(
            want_up, curr_gear + one_i, jnp.where(want_down, curr_gear - one_i, targ_gear)
        ),
    )
    auto_triggered = ready_auto & (in_neutral_or_rev | want_up | want_down)
    eff_throttle = jnp.where(auto_triggered, zero, eff_throttle)
    next_auto_shift = jnp.where(use_auto, auto_shift_cleared | auto_triggered, False)
    next_since_shift = jnp.where(
        use_auto,
        jnp.where(auto_triggered, zero, since_shift + dt),
        zero,
    )

    desired_gear = jnp.where(use_auto, auto_target, gear_command)
    legal_desired = (desired_gear >= jnp.asarray(0, dtype=jnp.int32)) & (
        desired_gear < num_gears
    )
    start_shift = shift_done & legal_desired & (desired_gear != curr_gear)

    mid_curr = jnp.where(start_shift, neutral, curr_gear)
    mid_targ = jnp.where(start_shift, desired_gear, targ_gear)
    mid_switch_t = jnp.where(start_shift, zero, switch_t)

    in_progress = mid_curr != mid_targ
    progressed_t = jnp.where(
        in_progress & (~start_shift), mid_switch_t + dt, mid_switch_t
    )
    switch_limit = jnp.asarray(gearbox.switch_time, dtype=dtype)
    complete_shift = in_progress & (progressed_t >= switch_limit)

    final_curr = jnp.where(complete_shift, mid_targ, mid_curr)
    final_targ = mid_targ
    final_switch_t = jnp.where(complete_shift, neg_one, progressed_t)
    return (
        final_curr,
        final_targ,
        final_switch_t,
        next_since_shift,
        next_auto_shift,
        eff_throttle,
    )


def _assemble_base_coupled_system(
    driven_omega: Array,
    driven_mois: Array,
    driven_damping: Array,
    driven_tire_torques: Array,
    driven_brake_torques: Array,
    gamma_eff: Array,
    alpha_eff: Array,
    engine_omega: Array,
    engine_moi: Array,
    engine_damping: Array,
    engine_drive_torque: Array,
    clutch_k: Array,
    gear_ratio: Array,
    dt: Array,
    /,
) -> tuple[Array, Array]:
    kg = clutch_k * gear_ratio
    kgg = kg * gear_ratio

    diag_w = driven_mois + dt * driven_damping
    a_ww = jnp.diag(diag_w) + (dt * kgg) * (gamma_eff[:, None] * alpha_eff[None, :])
    a_we = -(dt * kg) * gamma_eff[:, None]
    a_ew = -(dt * kg) * alpha_eff[None, :]
    a_ee = (engine_moi + dt * (engine_damping + clutch_k)).reshape((1, 1))

    top = jnp.concatenate((a_ww, a_we), axis=1)
    bottom = jnp.concatenate((a_ew, a_ee), axis=1)
    a_mat = jnp.concatenate((top, bottom), axis=0)

    b_w = driven_mois * driven_omega + dt * (driven_tire_torques + driven_brake_torques)
    b_e = (engine_moi * engine_omega + dt * engine_drive_torque).reshape((1,))
    b_vec = jnp.concatenate((b_w, b_e), axis=0)
    return a_mat, b_vec


def _solve_kkt_saddle_system(
    a_mat: Array,
    b_vec: Array,
    c_mat: Array,
    d_mat: Array,
    r_diag: Array,
    problem_id: str,
    /,
) -> tuple[Array, Array, Array]:
    dtype = a_mat.dtype
    n_primal = a_mat.shape[0]
    n_dual = c_mat.shape[0]
    if n_dual == 0:
        sol, ok = _solve_dense_lu_with_status(a_mat, b_vec, problem_id)
        return sol, jnp.zeros((0,), dtype=dtype), ok

    kkt_top = jnp.concatenate((a_mat, jnp.swapaxes(d_mat, -1, -2)), axis=1)
    kkt_bot = jnp.concatenate((c_mat, -jnp.diag(r_diag)), axis=1)
    kkt_mat = jnp.concatenate((kkt_top, kkt_bot), axis=0)
    kkt_rhs = jnp.concatenate((b_vec, jnp.zeros((n_dual,), dtype=dtype)), axis=0)
    sol, ok = _solve_dense_lu_with_status(kkt_mat, kkt_rhs, problem_id)
    return sol[:n_primal], sol[n_primal:], ok


def _build_locked_constraints(
    locked_pairs: tuple[tuple[int, int], ...],
    wheel_to_driven: dict[int, int],
    n_primal: int,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array, Array]:
    m = len(locked_pairs)
    c_mat = jnp.zeros((m, n_primal), dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    for row_idx, (w_left, w_right) in enumerate(locked_pairs):
        p = wheel_to_driven[w_left]
        q = wheel_to_driven[w_right]
        c_mat = c_mat.at[row_idx, p].set(one).at[row_idx, q].set(-one)
    return c_mat, c_mat, jnp.zeros((m,), dtype=dtype)


def _build_lsd_constraints(
    locked_pairs: tuple[tuple[int, int], ...],
    wheel_to_driven: dict[int, int],
    driven_omega: Array,
    diff: DifferentialParameters,
    n_primal: int,
    dt: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    dtype = driven_omega.dtype
    m = len(locked_pairs)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    eps = jnp.asarray(1.0e-6, dtype=dtype)
    bias = jnp.asarray(diff.lsd_bias_ratio, dtype=dtype)
    target_cfg = jnp.asarray(diff.lsd_target_ratio, dtype=dtype)
    lock_rate = jnp.asarray(diff.lsd_lock_rate, dtype=dtype)
    ratio_cap = jnp.maximum(
        bias * jnp.asarray(2.0, dtype=dtype), jnp.asarray(10.0, dtype=dtype)
    )
    comp_reg = jnp.asarray(diff.lsd_compliance, dtype=dtype) / domain_guard(
        dt > zero, dt, one
    )

    c_base = jnp.zeros((m, n_primal), dtype=dtype)
    d_base = jnp.zeros((m, n_primal), dtype=dtype)
    r_base = jnp.full((m,), comp_reg, dtype=dtype)
    active_init = jnp.zeros((m,), dtype=jnp.bool_)

    for row_idx, (w_left, w_right) in enumerate(locked_pairs):
        p = wheel_to_driven[w_left]
        q = wheel_to_driven[w_right]
        wp = driven_omega[p]
        wq = driven_omega[q]
        ap = jnp.abs(wp)
        aq = jnp.abs(wq)
        p_faster = ap >= aq
        w_fast = jnp.where(p_faster, wp, wq)
        w_slow = jnp.where(p_faster, wq, wp)
        max_w = jnp.maximum(ap, aq)
        min_w = jnp.minimum(ap, aq)
        s_fast = jnp.where(w_fast >= zero, one, -one)
        signed_slow = s_fast * w_slow
        same_sign = (wp * wq) > zero

        # Smooth excess in rad/s triggers on stationary-vs-spinning and opposite-sign wheels.
        excess = max_w - bias * jnp.maximum(signed_slow, zero)
        raw_breached = (max_w > eps) & ((max_w > bias * min_w) | (~same_sign))
        breached = switch_where(
            "ground_vehicles.drivetrain.lsd_lock_activation",
            raw_breached,
            jnp.asarray(True, dtype=jnp.bool_),
            jnp.asarray(False, dtype=jnp.bool_),
            indicator=lambda e=excess: e,
        )

        nonzero_pair = same_sign & (min_w > eps)
        safe_min = domain_guard(nonzero_pair, min_w, one)
        ratio = jnp.where(
            nonzero_pair, jnp.minimum(max_w / safe_min, ratio_cap), target_cfg
        )
        rho_target = jnp.maximum(target_cfg, ratio - lock_rate * dt)

        # Orient C and D by s_fast so dual mu >= 0 always transfers torque faster -> slower.
        c_p = s_fast * jnp.where(p_faster, one, -rho_target)
        c_q = s_fast * jnp.where(p_faster, -rho_target, one)
        d_p = s_fast * jnp.where(p_faster, one, -one)
        d_q = s_fast * jnp.where(p_faster, -one, one)
        c_base = c_base.at[row_idx, p].set(c_p).at[row_idx, q].set(c_q)
        d_base = d_base.at[row_idx, p].set(d_p).at[row_idx, q].set(d_q)
        active_init = active_init.at[row_idx].set(breached)
    return c_base, d_base, r_base, active_init


def _solve_lsd_unilateral_kkt(
    a_mat: Array,
    b_vec: Array,
    c_base: Array,
    d_base: Array,
    r_base: Array,
    active_init: Array,
    problem_id: str,
    /,
) -> tuple[Array, Array, Array, Array]:
    dtype = a_mat.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    m = c_base.shape[0]

    def _masked(mask: Array) -> tuple[Array, Array, Array]:
        c_eff = jnp.where(mask[:, None], c_base, zero)
        d_eff = jnp.where(mask[:, None], d_base, zero)
        r_eff = jnp.where(mask, r_base, one)
        return c_eff, d_eff, r_eff

    c_eff, d_eff, r_eff = _masked(active_init)
    primal, dual, ok = _solve_kkt_saddle_system(
        a_mat, b_vec, c_eff, d_eff, r_eff, problem_id
    )
    active = active_init
    if m == 0:
        return primal, dual, ok, d_eff

    type _Carry = tuple[Array, Array, Array, Array, Array]

    def _drop_and_resolve(carry: _Carry) -> _Carry:
        _, cur_dual, _, cur_active, _ = carry
        next_active = cur_active & (cur_dual >= zero)
        c_nxt, d_nxt, r_nxt = _masked(next_active)
        p_nxt, mu_nxt, ok_nxt = _solve_kkt_saddle_system(
            a_mat, b_vec, c_nxt, d_nxt, r_nxt, problem_id
        )
        return p_nxt, mu_nxt, ok_nxt, next_active, d_nxt

    def _keep(carry: _Carry) -> _Carry:
        return carry

    carry: _Carry = (primal, dual, ok, active, d_eff)
    for _ in range(m):
        _, cur_dual, _, cur_active, _ = carry
        has_reversal = jnp.any(cur_active & (cur_dual < zero))
        carry = jax.lax.cond(has_reversal, _drop_and_resolve, _keep, carry)
    primal_out, dual_out, ok_out, _, d_out = carry
    return primal_out, dual_out, ok_out, d_out


def _build_tracked_tank_constraints(
    track_groups: tuple[tuple[int, ...], ...],
    wheel_to_driven: dict[int, int],
    wheel_radii: Array,
    n_primal: int,
    /,
) -> tuple[Array, Array, Array]:
    dtype = wheel_radii.dtype
    rows: list[tuple[int, int]] = []
    for group in track_groups:
        if len(group) >= 2:
            w0 = group[0]
            for wj in group[1:]:
                rows.append((w0, wj))
    m = len(rows)
    c_mat = jnp.zeros((m, n_primal), dtype=dtype)
    for row_idx, (w0, wj) in enumerate(rows):
        p = wheel_to_driven[w0]
        q = wheel_to_driven[wj]
        c_mat = (
            c_mat.at[row_idx, p].set(wheel_radii[w0]).at[row_idx, q].set(-wheel_radii[wj])
        )
    return c_mat, c_mat, jnp.zeros((m,), dtype=dtype)


def _compute_tank_effective_splits(
    base_torque_ratios: Array,
    base_speed_weights: Array,
    track_groups: tuple[tuple[int, ...], ...],
    tank_thrust: Array,
    /,
) -> tuple[Array, Array]:
    dtype = base_torque_ratios.dtype
    gamma = base_torque_ratios
    alpha = base_speed_weights
    for track_idx, group in enumerate(track_groups):
        thrust_val = tank_thrust[min(track_idx, tank_thrust.shape[0] - 1)].astype(dtype)
        for w_idx in group:
            gamma = gamma.at[w_idx].set(base_torque_ratios[w_idx] * thrust_val)
            alpha = alpha.at[w_idx].set(base_speed_weights[w_idx] * thrust_val)
    return gamma, alpha


def _solve_differential_kkt(
    diff: DifferentialParameters,
    wheel_to_driven: dict[int, int],
    a_mat: Array,
    b_vec: Array,
    d_omega: Array,
    radii: Array,
    dt_val: Array,
    problem_id: str,
    /,
) -> tuple[Array, Array, Array, Array]:
    dtype = d_omega.dtype
    n_primal = a_mat.shape[0]
    match diff.kind:
        case "open" | "multi-wheel":
            empty = jnp.zeros((0, n_primal), dtype=dtype)
            primal, dual, ok = _solve_kkt_saddle_system(
                a_mat, b_vec, empty, empty, jnp.zeros((0,), dtype=dtype), problem_id
            )
            return primal, dual, ok, empty
        case "locked":
            c_mat, d_mat, r_diag = _build_locked_constraints(
                diff.locked_pairs, wheel_to_driven, n_primal, dtype
            )
            primal, dual, ok = _solve_kkt_saddle_system(
                a_mat, b_vec, c_mat, d_mat, r_diag, problem_id
            )
            return primal, dual, ok, d_mat
        case "limited-slip":
            c_base, d_base, r_base, active_init = _build_lsd_constraints(
                diff.locked_pairs, wheel_to_driven, d_omega, diff, n_primal, dt_val
            )
            return _solve_lsd_unilateral_kkt(
                a_mat, b_vec, c_base, d_base, r_base, active_init, problem_id
            )
        case "tracked-tank":
            c_mat, d_mat, r_diag = _build_tracked_tank_constraints(
                diff.track_wheel_groups, wheel_to_driven, radii, n_primal
            )
            primal, dual, ok = _solve_kkt_saddle_system(
                a_mat, b_vec, c_mat, d_mat, r_diag, problem_id
            )
            return primal, dual, ok, d_mat
        case "direct":
            raise RuntimeError("Direct drive does not build coupled KKT constraints.")
        case _ as unreachable:
            assert_never(unreachable)


def _compute_conservation_residual(
    diff: DifferentialParameters,
    wheel_to_driven: dict[int, int],
    wheel_lhs: Array,
    d_total_drive_tau: Array,
    d_constraint_tau: Array,
    d_gamma: Array,
    eng_balance: Array,
    clutch_torque: Array,
    gear_ratio: Array,
    radii: Array,
    /,
) -> Array:
    dtype = wheel_lhs.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    match diff.kind:
        case "tracked-tank":
            per_wheel_res = jnp.max(jnp.abs(wheel_lhs - d_total_drive_tau))
            eng_res = jnp.abs(eng_balance - clutch_torque)
            belt_res = zero
            for group in diff.track_wheel_groups:
                if len(group) >= 2:
                    group_pos = jnp.asarray(
                        [wheel_to_driven[w] for w in group], dtype=jnp.int32
                    )
                    group_r = radii[jnp.asarray(group, dtype=jnp.int32)]
                    r_ref = group_r[0]
                    belt_sum = (
                        jnp.abs(jnp.sum(d_constraint_tau[group_pos] / group_r)) * r_ref
                    )
                    belt_res = jnp.maximum(belt_res, belt_sum)
            return jnp.maximum(jnp.maximum(per_wheel_res, eng_res), belt_res)
        case "open" | "multi-wheel" | "locked" | "limited-slip":
            gamma_sum = jnp.sum(d_gamma)
            return jnp.abs(jnp.sum(wheel_lhs) + gamma_sum * gear_ratio * eng_balance)
        case "direct":
            raise RuntimeError("Direct drive computes conservation directly.")
        case _ as unreachable:
            assert_never(unreachable)


def _resolve_effective_splits(
    diff: DifferentialParameters,
    tank_thrust: ConvertibleToArray | None,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array]:
    base_gamma = diff.torque_ratios.astype(dtype)
    base_alpha = diff.speed_weights.astype(dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    match diff.kind:
        case "tracked-tank":
            thrust_arr = (
                jnp.ones((2,), dtype=dtype)
                if tank_thrust is None
                else jnp.clip(
                    _as_real_float(tank_thrust, "tank_thrust").astype(dtype), -one, one
                )
            )
            return _compute_tank_effective_splits(
                base_gamma, base_alpha, diff.track_wheel_groups, thrust_arr
            )
        case "open" | "multi-wheel" | "locked" | "limited-slip" | "direct":
            return base_gamma, base_alpha
        case _ as unreachable:
            assert_never(unreachable)


def _build_drivetrain_validity(
    plan_id: str,
    watch_specs: tuple[RegimeWatchSpec, ...],
    conservation_residual: Array,
    engine_omega: Array,
    linear_ok: Array,
    outputs_finite: Array,
    /,
) -> ValidityReport:
    dtype = conservation_residual.dtype
    watches = (
        evaluate_regime_watch(watch_specs[0], conservation_residual),
        evaluate_regime_watch(watch_specs[1], engine_omega),
    )
    cons_ok = conservation_residual <= jnp.asarray(1.0e-6, dtype=dtype)
    reasons = reason_bits_where(outputs_finite, AdmissibilityReason.NONFINITE)
    reasons = reasons | reason_bits_where(linear_ok, _DRIVETRAIN_REASON_SOLVE_FAILED)
    reasons = reasons | reason_bits_where(cons_ok, _DRIVETRAIN_REASON_CONSERVATION)
    margin = jnp.where(
        outputs_finite & linear_ok & cons_ok,
        jnp.asarray(1.0e-6, dtype=dtype) - conservation_residual,
        jnp.asarray(-1.0, dtype=dtype),
    )
    admissibility = AdmissibilityHeader(
        margin,
        reasons,
        f"drivetrain:{plan_id}",
        f"drivetrain-step:{plan_id}",
    )
    return ValidityReport(
        f"drivetrain:{plan_id}",
        watches,
        admissibility,
        declared_assumptions=(
            "Backward-Euler coupled engine-clutch-differential linear solve via phydrax.linalg",
            "Saddle-point KKT enforcement of locked, LSD, and tracked-tank wheel speed constraints",
            "Engine torque curve represented by SplineTablePlan",
        ),
        neglected_terms=(
            "driveline shaft torsional compliance oscillations",
            "hydraulic torque-converter fluid dynamics",
        ),
        prepared_checks_passed=True,
    )


class _PreparedStepInputs(NamedTuple):
    eff_thr: Array
    clutch_cmd: Array
    brk_mag: Array
    tire_tau: Array
    mois: Array
    w_damp: Array
    radii: Array
    dt_val: Array
    gear_ratio: Array
    next_gear_state: tuple[Array, Array, Array, Array, Array]


class _CoupledKktOutput(NamedTuple):
    driven_idx: Array
    solved_d_omega: Array
    solved_eng_omega: Array
    d_total_drive_tau: Array
    d_constraint_tau: Array
    clutch_k: Array
    clutch_torque: Array
    clutch_slip: Array
    eng_drive_tau: Array
    full_gamma: Array
    cons_res: Array
    solve_ok: Array


@final
class PreparedDrivetrain(StrictModule, NonTrainableState):
    """Prepared device-ready coupled drivetrain solver."""

    __strict_contract__ = True

    engine: EngineParameters
    clutch: ClutchParameters
    gearbox: GearboxParameters
    autobox: AutoboxParameters
    differential: DifferentialParameters
    engine_torque_curve: PreparedSplineTable
    wheel_count: Size[WheelDim] = eqx.field(static=True)
    switch_declarations: tuple[SwitchDeclaration, ...] = eqx.field(static=True)
    watch_specs: tuple[RegimeWatchSpec, ...] = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        engine: EngineParameters,
        clutch: ClutchParameters,
        gearbox: GearboxParameters,
        autobox: AutoboxParameters,
        differential: DifferentialParameters,
        engine_torque_curve: PreparedSplineTable,
        wheel_count: Size[WheelDim],
        switch_declarations: tuple[SwitchDeclaration, ...],
        watch_specs: tuple[RegimeWatchSpec, ...],
        plan_id: Identifier,
    ) -> None:
        self.engine = engine
        self.clutch = clutch
        self.gearbox = gearbox
        self.autobox = autobox
        self.differential = differential
        self.engine_torque_curve = engine_torque_curve
        self.wheel_count = wheel_count
        self.switch_declarations = switch_declarations
        self.watch_specs = watch_specs
        self.plan_id = plan_id

    def _evaluate_engine_torque(self, engine_omega: Array, throttle: Array, /) -> Array:
        dtype = engine_omega.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        max_w = self.engine.max_omega.astype(dtype)
        norm_w = engine_omega / domain_guard(max_w > zero, max_w, one)
        lo, hi = self.engine_torque_curve.axes[0].readable_bounds
        clamped = switch_clip(
            "ground_vehicles.drivetrain.engine_curve_bounds",
            norm_w,
            jnp.asarray(lo, dtype=dtype),
            jnp.asarray(hi, dtype=dtype),
        )
        curve_mult = self.engine_torque_curve.evaluate((clamped,)).values.astype(dtype)
        return throttle * self.engine.peak_torque.astype(dtype) * curve_mult

    def _solve_direct_drive(
        self,
        state: DrivetrainState,
        throttle: Array,
        brake_torques_mag: Array,
        tire_wheel_torques: Array,
        wheel_mois: Array,
        wheel_damping: Array,
        gear_ratio: Array,
        dt: Array,
        next_gear_state: tuple[Array, Array, Array, Array, Array],
        /,
    ) -> DrivetrainStepResult:
        dtype = state.wheel_omega.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        gear_dir = jnp.where(
            gear_ratio > zero, one, jnp.where(gear_ratio < zero, -one, zero)
        )
        drive_torques = (
            gear_dir * throttle * self.differential.direct_drive_max_torques.astype(dtype)
        )
        prev_omega = state.wheel_omega.astype(dtype)
        spin_sign = jnp.where(
            prev_omega > zero, one, jnp.where(prev_omega < zero, -one, zero)
        )
        applied_brake = -spin_sign * brake_torques_mag
        denom = wheel_mois + dt * wheel_damping
        raw_omega = (
            wheel_mois * prev_omega
            + dt * (drive_torques + tire_wheel_torques + applied_brake)
        ) / domain_guard(denom > zero, denom, one)

        is_brake = brake_torques_mag > zero
        is_drive = jnp.abs(drive_torques) > zero
        crossed_zero = (prev_omega * raw_omega <= zero) & is_brake
        locked_omega = switch_where(
            "ground_vehicles.drivetrain.brake_zero_lock",
            crossed_zero,
            jnp.zeros_like(raw_omega),
            raw_omega,
            indicator=lambda: prev_omega * raw_omega,
        )
        safe_dt = domain_guard(dt > zero, dt, one)
        wheel_res = (
            wheel_mois * (raw_omega - prev_omega) / safe_dt
            + wheel_damping * raw_omega
            - (drive_torques + tire_wheel_torques + applied_brake)
        )
        cons_res = jnp.max(jnp.abs(wheel_res))

        curr_g, targ_g, sw_t, since_t, auto_s = next_gear_state
        next_state = DrivetrainState(
            wheel_omega=locked_omega,
            wheel_angle=state.wheel_angle.astype(dtype) + locked_omega * dt,
            engine_omega=self.engine.idle_omega.astype(dtype),
            current_gear=curr_g,
            target_gear=targ_g,
            gear_switch_time=sw_t,
            time_since_last_shift=since_t,
            autobox_active_shift=auto_s,
        )
        outputs_finite = jnp.all(jnp.isfinite(locked_omega)) & jnp.isfinite(cons_res)
        validity = _build_drivetrain_validity(
            self.plan_id,
            self.watch_specs,
            cons_res,
            next_state.engine_omega,
            jnp.asarray(True, dtype=jnp.bool_),
            outputs_finite,
        )
        return DrivetrainStepResult(
            state=next_state,
            clutch_torque=zero,
            clutch_slip=zero,
            engine_drive_torque=zero,
            effective_gear_ratio=gear_ratio,
            wheel_drive_torques=drive_torques,
            differential_constraint_torques=jnp.zeros_like(drive_torques),
            torque_conservation_residual=cons_res,
            is_drive_applied=is_drive,
            is_brake_applied=is_brake,
            linear_solve_successful=jnp.asarray(True, dtype=jnp.bool_),
            validity=validity,
        )

    def _prepare_gear_and_inputs(
        self,
        state: DrivetrainState,
        throttle: ConvertibleToArray,
        brake_torques_mag: ConvertibleToArray,
        clutch_command: ConvertibleToArray,
        gear_command: ArrayLike,
        tire_wheel_torques: ConvertibleToArray,
        wheel_mois: ConvertibleToArray,
        wheel_damping: ConvertibleToArray,
        wheel_radii: ConvertibleToArray,
        dt: ConvertibleToArray,
        gear_ratios: ConvertibleToArray | None,
        final_ratio: ConvertibleToArray | None,
        /,
    ) -> _PreparedStepInputs:
        dtype = state.wheel_omega.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)

        thr_in = jnp.clip(_as_scalar_float(throttle, "throttle").astype(dtype), zero, one)
        clutch_cmd = jnp.clip(
            _as_scalar_float(clutch_command, "clutch_command").astype(dtype), zero, one
        )
        gear_cmd = _as_scalar_int32(gear_command, "gear_command")
        brk_mag = jnp.maximum(
            _as_real_float(brake_torques_mag, "brake_torques_mag").astype(dtype), zero
        )
        tire_tau = _as_real_float(tire_wheel_torques, "tire_wheel_torques").astype(dtype)
        mois = _as_real_float(wheel_mois, "wheel_mois").astype(dtype)
        w_damp = _as_real_float(wheel_damping, "wheel_damping").astype(dtype)
        radii = _as_real_float(wheel_radii, "wheel_radii").astype(dtype)
        dt_val = _as_scalar_float(dt, "dt").astype(dtype)

        ratios = (
            self.gearbox.gear_ratios.astype(dtype)
            if gear_ratios is None
            else _as_real_float(gear_ratios, "gear_ratios").astype(dtype)
        )
        f_ratio = (
            self.gearbox.final_ratio.astype(dtype)
            if final_ratio is None
            else _as_scalar_float(final_ratio, "final_ratio").astype(dtype)
        )

        curr_g, targ_g, sw_t, since_t, auto_s, eff_thr = _update_gearbox_and_autobox(
            state,
            gear_cmd,
            thr_in,
            self.engine.max_omega.astype(dtype),
            self.gearbox,
            self.autobox,
            dt_val,
        )
        max_gear_idx = jnp.asarray(ratios.shape[0] - 1, dtype=jnp.int32)
        safe_g = jnp.clip(curr_g, jnp.asarray(0, dtype=jnp.int32), max_gear_idx)
        gear_ratio = ratios[safe_g] * f_ratio
        return _PreparedStepInputs(
            eff_thr=eff_thr,
            clutch_cmd=clutch_cmd,
            brk_mag=brk_mag,
            tire_tau=tire_tau,
            mois=mois,
            w_damp=w_damp,
            radii=radii,
            dt_val=dt_val,
            gear_ratio=gear_ratio,
            next_gear_state=(curr_g, targ_g, sw_t, since_t, auto_s),
        )

    def _evaluate_engine_and_clutch_state(
        self,
        engine_omega: Array,
        inputs: _PreparedStepInputs,
        /,
    ) -> tuple[Array, Array, Array]:
        dtype = engine_omega.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        in_neutral = inputs.next_gear_state[0] == jnp.asarray(
            self.gearbox.neutral_gear_index, dtype=jnp.int32
        )
        clutch_k = jnp.where(
            in_neutral,
            zero,
            (one - inputs.clutch_cmd) * self.clutch.strength.astype(dtype),
        )
        eng_drive_tau = self._evaluate_engine_torque(engine_omega, inputs.eff_thr)
        d_zero = jnp.where(
            clutch_k > zero,
            self.engine.damping_zero_throttle_clutch_engaged.astype(dtype),
            self.engine.damping_zero_throttle_clutch_disengaged.astype(dtype),
        )
        eng_damp = (
            inputs.eff_thr * self.engine.damping_full_throttle.astype(dtype)
            + (one - inputs.eff_thr) * d_zero
        )
        return clutch_k, eng_drive_tau, eng_damp

    def _solve_coupled_kkt_phase(
        self,
        state: DrivetrainState,
        inputs: _PreparedStepInputs,
        applied_brake: Array,
        tank_thrust: ConvertibleToArray | None,
        /,
    ) -> _CoupledKktOutput:
        dtype = state.wheel_omega.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)

        engine_omega = state.engine_omega.astype(dtype)
        clutch_k, eng_drive_tau, eng_damp = self._evaluate_engine_and_clutch_state(
            engine_omega, inputs
        )
        full_gamma, full_alpha = _resolve_effective_splits(
            self.differential, tank_thrust, dtype
        )

        prev_omega = state.wheel_omega.astype(dtype)
        driven_idx = jnp.asarray(self.differential.driven_indices, dtype=jnp.int32)
        n_d = len(self.differential.driven_indices)
        wheel_to_driven = {
            wheel_id: pos for pos, wheel_id in enumerate(self.differential.driven_indices)
        }
        d_omega = prev_omega[driven_idx]
        d_mois = inputs.mois[driven_idx]
        d_damp = inputs.w_damp[driven_idx]
        d_tire = inputs.tire_tau[driven_idx]
        d_brake = applied_brake[driven_idx]
        d_gamma = full_gamma[driven_idx]
        d_alpha = full_alpha[driven_idx]

        a_mat, b_vec = _assemble_base_coupled_system(
            d_omega,
            d_mois,
            d_damp,
            d_tire,
            d_brake,
            d_gamma,
            d_alpha,
            engine_omega,
            self.engine.moi.astype(dtype),
            eng_damp,
            eng_drive_tau,
            clutch_k,
            inputs.gear_ratio,
            inputs.dt_val,
        )
        primal_sol, dual_mu, solve_ok, d_mat = _solve_differential_kkt(
            self.differential,
            wheel_to_driven,
            a_mat,
            b_vec,
            d_omega,
            inputs.radii,
            inputs.dt_val,
            f"drivetrain:{self.plan_id}:{self.differential.kind}",
        )
        solved_d_omega = primal_sol[:n_d]
        solved_eng_omega = primal_sol[n_d]

        safe_dt = domain_guard(inputs.dt_val > zero, inputs.dt_val, one)
        if dual_mu.shape[0] > 0:
            constraint_impulses = -jnp.matmul(
                jnp.swapaxes(d_mat[:, :n_d], -1, -2), dual_mu, precision=_HIGHEST
            )
            d_constraint_tau = constraint_impulses / safe_dt
        else:
            d_constraint_tau = jnp.zeros((n_d,), dtype=dtype)

        clutch_slip = (
            inputs.gear_ratio * jnp.sum(d_alpha * solved_d_omega) - solved_eng_omega
        )
        clutch_torque = clutch_k * clutch_slip
        d_total_drive_tau = (
            -inputs.gear_ratio * d_gamma * clutch_torque + d_constraint_tau
        )

        eng_balance = (
            self.engine.moi.astype(dtype) * (solved_eng_omega - engine_omega) / safe_dt
            + eng_damp * solved_eng_omega
            - eng_drive_tau
        )
        wheel_lhs = (
            d_mois * (solved_d_omega - d_omega) / safe_dt
            + d_damp * solved_d_omega
            - d_tire
            - d_brake
        )
        cons_res = _compute_conservation_residual(
            self.differential,
            wheel_to_driven,
            wheel_lhs,
            d_total_drive_tau,
            d_constraint_tau,
            d_gamma,
            eng_balance,
            clutch_torque,
            inputs.gear_ratio,
            inputs.radii,
        )
        return _CoupledKktOutput(
            driven_idx=driven_idx,
            solved_d_omega=solved_d_omega,
            solved_eng_omega=solved_eng_omega,
            d_total_drive_tau=d_total_drive_tau,
            d_constraint_tau=d_constraint_tau,
            clutch_k=clutch_k,
            clutch_torque=clutch_torque,
            clutch_slip=clutch_slip,
            eng_drive_tau=eng_drive_tau,
            full_gamma=full_gamma,
            cons_res=cons_res,
            solve_ok=solve_ok,
        )

    def _finalize_coupled_result(
        self,
        state: DrivetrainState,
        prev_omega: Array,
        applied_brake: Array,
        inputs: _PreparedStepInputs,
        solved: _CoupledKktOutput,
        /,
    ) -> DrivetrainStepResult:
        dtype = state.wheel_omega.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)

        # Undriven wheels evolve independently via implicit 1-D wheel dynamics.
        undriven_denom = inputs.mois + inputs.dt_val * inputs.w_damp
        undriven_omega = (
            inputs.mois * prev_omega + inputs.dt_val * (inputs.tire_tau + applied_brake)
        ) / domain_guard(undriven_denom > zero, undriven_denom, one)

        raw_all_omega = undriven_omega.at[solved.driven_idx].set(solved.solved_d_omega)
        all_drive_tau = (
            jnp.zeros((self.wheel_count,), dtype=dtype)
            .at[solved.driven_idx]
            .set(solved.d_total_drive_tau)
        )
        all_constraint_tau = (
            jnp.zeros((self.wheel_count,), dtype=dtype)
            .at[solved.driven_idx]
            .set(solved.d_constraint_tau)
        )

        is_brake = inputs.brk_mag > zero
        is_drive = (
            (solved.clutch_k > zero)
            & (jnp.abs(solved.full_gamma) > zero)
            & (inputs.eff_thr > zero)
            & (~is_brake)
        )
        crossed_zero = (prev_omega * raw_all_omega <= zero) & is_brake
        final_wheel_omega = switch_where(
            "ground_vehicles.drivetrain.brake_zero_lock",
            crossed_zero,
            jnp.zeros_like(raw_all_omega),
            raw_all_omega,
            indicator=lambda: prev_omega * raw_all_omega,
        )
        final_eng_omega = switch_clip(
            "ground_vehicles.drivetrain.engine_omega_clamp",
            solved.solved_eng_omega,
            self.engine.idle_omega.astype(dtype),
            self.engine.max_omega.astype(dtype),
        )
        curr_g, targ_g, sw_t, since_t, auto_s = inputs.next_gear_state
        next_state = DrivetrainState(
            wheel_omega=final_wheel_omega,
            wheel_angle=state.wheel_angle.astype(dtype)
            + final_wheel_omega * inputs.dt_val,
            engine_omega=final_eng_omega,
            current_gear=curr_g,
            target_gear=targ_g,
            gear_switch_time=sw_t,
            time_since_last_shift=since_t,
            autobox_active_shift=auto_s,
        )
        outputs_finite = (
            jnp.all(jnp.isfinite(final_wheel_omega))
            & jnp.isfinite(final_eng_omega)
            & jnp.isfinite(solved.clutch_torque)
            & jnp.isfinite(solved.cons_res)
        )
        validity = _build_drivetrain_validity(
            self.plan_id,
            self.watch_specs,
            solved.cons_res,
            final_eng_omega,
            solved.solve_ok,
            outputs_finite,
        )
        return DrivetrainStepResult(
            state=next_state,
            clutch_torque=solved.clutch_torque,
            clutch_slip=solved.clutch_slip,
            engine_drive_torque=solved.eng_drive_tau,
            effective_gear_ratio=inputs.gear_ratio,
            wheel_drive_torques=all_drive_tau,
            differential_constraint_torques=all_constraint_tau,
            torque_conservation_residual=solved.cons_res,
            is_drive_applied=is_drive,
            is_brake_applied=is_brake,
            linear_solve_successful=solved.solve_ok,
            validity=validity,
        )

    @checked
    def step(
        self,
        state: DrivetrainState,
        throttle: ConvertibleToArray,
        brake_torques_mag: ConvertibleToArray,
        clutch_command: ConvertibleToArray,
        gear_command: ArrayLike,
        tire_wheel_torques: ConvertibleToArray,
        wheel_mois: ConvertibleToArray,
        wheel_damping: ConvertibleToArray,
        wheel_radii: ConvertibleToArray,
        dt: ConvertibleToArray,
        /,
        *,
        tank_thrust: ConvertibleToArray | None = None,
        gear_ratios: ConvertibleToArray | None = None,
        final_ratio: ConvertibleToArray | None = None,
    ) -> DrivetrainStepResult:
        """Advance gearbox, autobox, engine, clutch, and wheels via coupled implicit solve."""
        inputs = self._prepare_gear_and_inputs(
            state,
            throttle,
            brake_torques_mag,
            clutch_command,
            gear_command,
            tire_wheel_torques,
            wheel_mois,
            wheel_damping,
            wheel_radii,
            dt,
            gear_ratios,
            final_ratio,
        )

        match self.differential.kind:
            case "direct":
                return self._solve_direct_drive(
                    state,
                    inputs.eff_thr,
                    inputs.brk_mag,
                    inputs.tire_tau,
                    inputs.mois,
                    inputs.w_damp,
                    inputs.gear_ratio,
                    inputs.dt_val,
                    inputs.next_gear_state,
                )
            case "open" | "limited-slip" | "locked" | "multi-wheel" | "tracked-tank":
                pass
            case _ as unreachable:
                assert_never(unreachable)

        dtype = state.wheel_omega.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        prev_omega = state.wheel_omega.astype(dtype)
        spin_sign = jnp.where(
            prev_omega > zero, one, jnp.where(prev_omega < zero, -one, zero)
        )
        applied_brake = -spin_sign * inputs.brk_mag

        solved = self._solve_coupled_kkt_phase(state, inputs, applied_brake, tank_thrust)
        return self._finalize_coupled_result(
            state, prev_omega, applied_brake, inputs, solved
        )


@final
class DrivetrainPlan(StrictModule, NonTrainableState):
    """Host-validated plan for engine, clutch, gearbox, autobox, and differential."""

    __strict_contract__ = True

    engine: EngineParameters
    clutch: ClutchParameters
    gearbox: GearboxParameters
    autobox: AutoboxParameters
    differential: DifferentialParameters
    engine_torque_curve: SplineTablePlan
    wheel_count: Size[WheelDim] = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        engine: EngineParameters | None = None,
        clutch: ClutchParameters | None = None,
        gearbox: GearboxParameters | None = None,
        autobox: AutoboxParameters | None = None,
        differential: DifferentialParameters | None = None,
        engine_torque_curve: SplineTablePlan | None = None,
        plan_id: str | None = None,
    ) -> None:
        resolved_engine = EngineParameters() if engine is None else engine
        resolved_clutch = ClutchParameters() if clutch is None else clutch
        resolved_gearbox = GearboxParameters() if gearbox is None else gearbox
        resolved_diff = DifferentialParameters() if differential is None else differential
        resolved_curve = (
            default_engine_torque_curve()
            if engine_torque_curve is None
            else engine_torque_curve
        )

        num_gears = resolved_gearbox.gear_ratios.shape[0]
        if autobox is None:
            up_default = np.full((num_gears,), 0.85, dtype=np.float64)
            up_default[-1] = 0.99
            down_default = np.full((num_gears,), 0.45, dtype=np.float64)
            down_default[: resolved_gearbox.neutral_gear_index + 1] = 0.0
            resolved_autobox = AutoboxParameters(
                up_ratios=up_default, down_ratios=down_default
            )
        else:
            resolved_autobox = autobox
            if resolved_autobox.up_ratios.shape[0] != num_gears:
                raise ValueError(
                    "Autobox up_ratios/down_ratios length must match gearbox.gear_ratios."
                )

        _validate_host_scalar(
            resolved_engine.peak_torque, "engine.peak_torque", strictly_positive=True
        )
        idle_w = _validate_host_scalar(
            resolved_engine.idle_omega, "engine.idle_omega", nonnegative=True
        )
        max_w = _validate_host_scalar(
            resolved_engine.max_omega, "engine.max_omega", strictly_positive=True
        )
        if not idle_w < max_w:
            raise ValueError(
                "engine.idle_omega must be strictly less than engine.max_omega."
            )
        _validate_host_scalar(resolved_engine.moi, "engine.moi", strictly_positive=True)
        _validate_host_scalar(
            resolved_engine.damping_full_throttle,
            "engine.damping_full_throttle",
            nonnegative=True,
        )
        _validate_host_scalar(
            resolved_engine.damping_zero_throttle_clutch_engaged,
            "engine.damping_zero_throttle_clutch_engaged",
            nonnegative=True,
        )
        _validate_host_scalar(
            resolved_engine.damping_zero_throttle_clutch_disengaged,
            "engine.damping_zero_throttle_clutch_disengaged",
            nonnegative=True,
        )
        _validate_host_scalar(
            resolved_clutch.strength, "clutch.strength", nonnegative=True
        )
        _validate_host_array(resolved_gearbox.gear_ratios, "gearbox.gear_ratios")
        _validate_host_scalar(
            resolved_gearbox.final_ratio, "gearbox.final_ratio", strictly_positive=True
        )
        _validate_host_array(resolved_diff.torque_ratios, "differential.torque_ratios")
        _validate_host_array(resolved_diff.speed_weights, "differential.speed_weights")
        _validate_host_array(
            resolved_diff.direct_drive_max_torques,
            "differential.direct_drive_max_torques",
            nonnegative=True,
        )

        if len(resolved_curve.axes) != 1 or resolved_curve.value_shape != ():
            raise ValueError("engine_torque_curve must be a 1-D scalar SplineTablePlan.")
        if float(np.min(resolved_curve.values)) < 0.0:
            raise ValueError("engine_torque_curve values must be nonnegative.")

        match resolved_diff.kind:
            case "locked" | "limited-slip":
                _validate_acyclic_pairs(
                    resolved_diff.locked_pairs, set(resolved_diff.driven_indices)
                )
            case "tracked-tank":
                if not resolved_diff.track_wheel_groups:
                    raise ValueError(
                        "tracked-tank differential requires non-empty track_wheel_groups."
                    )
            case "direct" | "open" | "multi-wheel":
                pass
            case _ as unreachable:
                assert_never(unreachable)

        num_wheels = resolved_diff.torque_ratios.shape[0]
        generated_id = canonical_fingerprint(
            {
                "kind": "drivetrain-plan",
                "engine": array_tree_fingerprint(resolved_engine),
                "clutch": array_tree_fingerprint(resolved_clutch),
                "gearbox": array_tree_fingerprint(resolved_gearbox),
                "gearbox_neutral_gear_index": resolved_gearbox.neutral_gear_index,
                "gearbox_switch_time": resolved_gearbox.switch_time,
                "autobox": array_tree_fingerprint(resolved_autobox),
                "autobox_latency": resolved_autobox.latency,
                "autobox_enabled": resolved_autobox.enabled,
                "differential_kind": resolved_diff.kind,
                "differential_arrays": array_tree_fingerprint(
                    (
                        resolved_diff.torque_ratios,
                        resolved_diff.speed_weights,
                        resolved_diff.direct_drive_max_torques,
                    )
                ),
                "driven_indices": resolved_diff.driven_indices,
                "locked_pairs": resolved_diff.locked_pairs,
                "track_wheel_groups": resolved_diff.track_wheel_groups,
                "lsd_bias_ratio": resolved_diff.lsd_bias_ratio,
                "lsd_target_ratio": resolved_diff.lsd_target_ratio,
                "lsd_lock_rate": resolved_diff.lsd_lock_rate,
                "lsd_compliance": resolved_diff.lsd_compliance,
                "engine_torque_curve": resolved_curve.plan_id,
            }
        )
        self.engine = resolved_engine
        self.clutch = resolved_clutch
        self.gearbox = resolved_gearbox
        self.autobox = resolved_autobox
        self.differential = resolved_diff
        self.engine_torque_curve = resolved_curve
        self.wheel_count = num_wheels
        self.plan_id = (
            generated_id if plan_id is None else canonical_identifier(plan_id, "plan_id")
        )

    def prepare(self) -> PreparedDrivetrain:
        """Prepare the engine torque spline table and runtime drivetrain solver."""
        max_w = _validate_host_scalar(
            self.engine.max_omega, "engine.max_omega", strictly_positive=True
        )
        return PreparedDrivetrain(
            engine=self.engine,
            clutch=self.clutch,
            gearbox=self.gearbox,
            autobox=self.autobox,
            differential=self.differential,
            engine_torque_curve=self.engine_torque_curve.prepare(),
            wheel_count=self.wheel_count,
            switch_declarations=_default_drivetrain_switch_declarations(),
            watch_specs=_default_drivetrain_watch_specs(max_w),
            plan_id=self.plan_id,
        )


__all__ = [
    "AutoboxParameters",
    "ClutchParameters",
    "DifferentialKind",
    "DifferentialParameters",
    "DrivetrainPlan",
    "DrivetrainState",
    "DrivetrainStepResult",
    "EngineParameters",
    "GearDim",
    "GearboxParameters",
    "PreparedDrivetrain",
    "default_engine_torque_curve",
]
