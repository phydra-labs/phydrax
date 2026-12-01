# Ground vehicles

`phydrax.applications.ground_vehicles` composes a differentiable 6-DOF ground
vehicle plant from five pure-JAX subsystems: a smooth combined-slip Michigan
tire model with low-speed sticky-tire constraints, a jounce/droop suspension
with anti-roll bars, bump-stops, and compliance lookup tables, a coupled
implicit engine–clutch–gearbox–differential drivetrain solved via
`phydrax.linalg`, speed-sensitive Ackermann steering, and an
`AbstractDiscretePlant` chassis integrator with atomic rollback and batched
`jax.vmap` execution.

## Architecture map

| Concern | Public owner | Principal contracts |
| --- | --- | --- |
| Combined-slip Michigan tire & sticky constraints | `phydrax.applications.ground_vehicles` | `MichiganTireParameters`, `MichiganTirePlan`, `PreparedMichiganTire`, `TireForceEvaluation`, `StickyTireParameters`, `StickyTireState`, `StickyTireConstraintRows`, `michigan_force_smoothing`, `michigan_moment_smoothing`, `default_load_filter_table`, `default_friction_vs_slip_table` |
| Suspension, compliance LUTs & road queries | `phydrax.applications.ground_vehicles` | `SuspensionParameters`, `SuspensionPlan`, `PreparedSuspension`, `SuspensionState`, `SuspensionEvaluation`, `SuspensionComplianceEvaluation`, `AntiRollBarSpec`, `BumpStopConstraintRows`, `PlanarRoadSurface`, `HeightFieldRoadSurface`, `RoadSurfaceQuery`, `query_road_surface`, `default_compliance_table` |
| Coupled implicit drivetrain & 6 differentials | `phydrax.applications.ground_vehicles` | `EngineParameters`, `ClutchParameters`, `GearboxParameters`, `AutoboxParameters`, `DifferentialKind`, `DifferentialParameters`, `DrivetrainPlan`, `PreparedDrivetrain`, `DrivetrainState`, `DrivetrainStepResult`, `default_engine_torque_curve` |
| Speed-sensitive Ackermann steering | `phydrax.applications.ground_vehicles` | `AckermannAxleSpec`, `AckermannSteeringPlan`, `PreparedAckermannSteering`, `SteeringEvaluation`, `default_steer_speed_gain_table` |
| 6-DOF vehicle plant & discrete-plant lifecycle | `phydrax.applications.ground_vehicles`, `phydrax.dynamics` | `ChassisSpec`, `WheelGeometrySpec`, `GroundVehicleParameters`, `GroundVehicleCommand`, `GroundVehicleState`, `GroundVehicleEvidence`, `GroundVehicleStepResult`, `GroundVehiclePlan`, `PreparedGroundVehiclePlant`, `AbstractDiscretePlant` |

Every subsystem compiles its host-validated plan into an immutable prepared
owner carrying content-addressed `plan_id`, declared `SwitchDeclaration`
boundaries, and `RegimeWatchSpec` entries folded into each step's combined
`ValidityReport`.

## Michigan combined-slip tire model and sticky-tire constraints

`MichiganTirePlan` implements the smooth combined-slip Michigan / CarSimEd
Appendix F tire law backed by Phydrax's `SplineTablePlan` lookup tables:

- **Smooth combined-slip polynomials**:
  `michigan_force_smoothing` evaluates
  $$\bar{F}(K) = \min\!\left(1,\; K - \frac{K^2}{3} + \frac{K^3}{27}\right)$$
  and `michigan_moment_smoothing` evaluates
  $$\bar{M}(K) = K\!\left(1 - \frac{K}{3}\right)^3 \quad (K \in [0, 3]),$$
  zero above $K = 3$. Both functions are smooth through zero slip with exact
  analytic cornering and longitudinal stiffness slopes (no $0/0$ deadzone or
  NaN gradients at $\kappa = \alpha = 0$) and strictly respect the combined
  friction circle $\sqrt{F_x^2 + F_y^2} \le \mu_{\text{eff}} F_{z,\text{filt}}$.
- **Spline lookup curves**: `default_load_filter_table` captures tire load
  sensitivity (normalizing vertical load by `rest_load`), and
  `default_friction_vs_slip_table` scales effective friction across peak and
  sliding longitudinal slip. Custom `SplineTablePlan` curves can be passed to
  `MichiganTirePlan(parameters, load_filter=..., friction_vs_slip=...)`.
- **Low-speed sticky-tire constraints**: Standard slip ratios $\kappa \sim
  (\omega R - v_x) / |v_x|$ become stiff or oscillatory near rest.
  `StickyTireParameters` tracks per-wheel longitudinal and lateral low-speed
  dwell timers (`StickyTireState`) and builds regularized velocity-constraint
  rows (`StickyTireConstraintRows`) once contact-patch speed remains below
  `threshold_speed_long` / `threshold_speed_lat` for longer than
  `threshold_time_long` / `threshold_time_lat`. Inside the chassis step, these
  rows are projected through `phydrax.linalg` so a parked vehicle holds cleanly
  on steep inclines without $1/v$ jitter.
- **Regime watches**: `PreparedMichiganTire` evaluates four `RegimeWatchSpec`
  watches in `TireForceEvaluation.validity`:
  `tire.friction_circle_utilization`, `tire.normalized_load`,
  `tire.slip_saturation_index`, and `tire.camber_angle`.

## Suspension, compliance LUTs, and road queries

`SuspensionPlan` computes per-wheel jounce kinematics, vertical loads,
anti-roll bar coupling, bump-stops, and suspension compliance curves:

- **Jounce, droop clamping, and bump-stops**: Spring-damper forces depend on
  per-wheel `stiffness`, `damping`, `max_travel`, and `sprung_mass`
  (`SuspensionParameters`). Setting `limit_expansion_velocity=True` clamps
  airborne wheel extension speed during jumps (`airborne_clamped`). Exceeding
  travel activates unilateral bump-stop limit rows (`BumpStopConstraintRows`)
  and bump-stop penalty/restitution forces.
- **Anti-roll bars**: Each `AntiRollBarSpec(left_wheel, right_wheel, stiffness)`
  transfers opposing vertical forces proportional to left–right jounce
  difference, emitting `anti_roll_torque_world` with differentiable torsional
  stiffness.
- **Jounce-indexed compliance LUTs**: Four `SplineTablePlan` tables indexed by
  normalized jounce $r \in [0, 1]$ (defaulting to zero offsets via
  `default_compliance_table`) evaluate per-wheel `camber`, `toe`,
  `tire_force_app_offset`, and `susp_force_app_offset`
  (`SuspensionComplianceEvaluation`).
- **Road-surface queries**: `query_road_surface` dispatches batched wheel rays
  to any `RoadSurfaceQuery` implementation—including `PlanarRoadSurface` (flat
  or inclined grades), `HeightFieldRoadSurface` (differentiable 2-D
  `SplineTablePlan` terrain with analytical normals), or a custom callable
  bridging to `phydrax.geometry.PreparedSceneQuery.raycast` / `sweep` for
  arbitrary meshes, heightfields, and SDF terrains.
- **Regime watches**: `suspension.normalized_travel` and
  `suspension.bump_stop_penetration`.

## Coupled implicit drivetrain and six differential kinds

`DrivetrainPlan` couples `EngineParameters`, `ClutchParameters`,
`GearboxParameters`, `AutoboxParameters`, `DifferentialParameters`, and an
engine torque curve (`default_engine_torque_curve`) into one implicit
saddle-point KKT solve per substep in `phydrax.linalg` (`DenseLU` with
implicit derivative solve policy):

| `DifferentialKind` | Kinematic / torque coupling |
| --- | --- |
| `"direct"` | Independent per-wheel electric/direct-drive motors capped by `direct_drive_max_torques` |
| `"open"` | Equal/ratio torque split (`torque_ratios`) with free relative wheel speeds constrained to average shaft speed |
| `"limited-slip"` | Speed-ratio bias locking governed by `lsd_bias_ratio`, `lsd_target_ratio`, `lsd_lock_rate`, and `lsd_compliance` |
| `"locked"` | Rigid angular-velocity equality across `locked_pairs` enforced via KKT Lagrange multipliers |
| `"multi-wheel"` | Generalized $N$-wheel axle/bogie torque and speed distribution via `driven_indices`, `torque_ratios`, and `speed_weights` |
| `"tracked-tank"` | Dual-track left/right `track_wheel_groups` driven by `GroundVehicleCommand.tank_thrust` |

`DrivetrainStepResult` exposes `wheel_drive_torques`,
`differential_constraint_torques`, `clutch_torque`, `clutch_slip`,
`torque_conservation_residual`, `linear_solve_successful`, and `validity`
monitoring `drivetrain.torque_conservation_residual` and
`drivetrain.engine_omega_upper`.

## Speed-sensitive Ackermann steering

`AckermannSteeringPlan` blends pure parallel steer and exact per-axle Ackermann
geometry across one or more `AckermannAxleSpec(left_wheel, right_wheel,
track_width=..., wheelbase=..., ackermann_strength=..., steer_scale=...)`
axles:

- Normalized driver steer input in $[-1, 1]$ is scaled by `max_steer_angle`
  and a speed-dependent gain LUT (`default_steer_speed_gain_table`) indexed by
  $|v_{\text{long}}|$.
- For each axle, inner and outer wheel steer angles satisfy the Ackermann
  cotangent relation $\cot\delta_{\text{out}} - \cot\delta_{\text{in}} =
  W / L$ scaled by `ackermann_strength` in $[0, 1]$.
- `SteeringEvaluation` reports `wheel_steer_angles`, `axle_center_angle`,
  `speed_gain`, zero-slip `turning_curvature` / `turning_radius`, and
  `validity` (`steering.wheel_angle_magnitude`).

## Composed 6-DOF vehicle plant, rollback, `vmap`, and AD

`GroundVehiclePlan` (or the turnkey factory
`GroundVehiclePlan.passenger_sedan(...)`) composes `ChassisSpec`,
`WheelGeometrySpec`, `MichiganTirePlan`, `SuspensionPlan`, `DrivetrainPlan`,
`AckermannSteeringPlan`, and a `RoadSurface` into
`PreparedGroundVehiclePlant`, which implements
`phydrax.dynamics.AbstractDiscretePlant`:

- **Atomic step rollback**: `plant.step_vehicle(state, command, dt,
  parameters=..., road_surface=...)` advances `substeps` coupled chassis,
  suspension, tire, sticky-constraint, and drivetrain substeps and returns a
  `GroundVehicleStepResult(candidate_state, accepted_state, successful, status,
  evidence)`. If any input, state, linear solve, or admissibility guard fails,
  `accepted_state` rolls back atomically to the incoming state while preserving
  `candidate_state` and `evidence` for diagnosis.
- **`AbstractDiscretePlant` lifecycle**: `propose_reset`, `propose_step`, and
  `bind_parameters` integrate seamlessly with Phydrax's standard plant reset,
  rollout, checkpointing, and replay workflows.
- **Batched `jax.vmap` & end-to-end AD**: Because every subsystem is pure JAX
  with fixed shapes and implicit KKT linear differentiation, `step_vehicle`
  composes directly with `jax.jit`, `jax.vmap` (for parallel vehicle fleets or
  domain randomization), and `jax.grad` / `jax.jacfwd` with respect to
  `GroundVehicleParameters` (tire stiffness, suspension stiffness/damping, gear
  ratios, gravity) and `GroundVehicleCommand` (throttle, brake, steer).

## Quickstart examples

### Stepping, batching with `vmap`, and differentiating a 6-DOF sedan

```python
import equinox as eqx
import jax
import jax.numpy as jnp

from phydrax.applications.ground_vehicles import (
    GroundVehicleCommand,
    GroundVehiclePlan,
    PlanarRoadSurface,
)

# 1. Build and prepare a 6-DOF passenger sedan on flat ground.
plan = GroundVehiclePlan.passenger_sedan(
    differential_kind="limited-slip",
    road_surface=PlanarRoadSurface(surface_friction=0.95),
    substeps=4,
)
plant = plan.prepare()
state0 = plant.initial_state(
    linear_velocity=jnp.asarray((12.0, 0.0, 0.0), dtype=jnp.float64),
    gear=3,
)
dt = jnp.asarray(1.0 / 60.0, dtype=jnp.float64)

# 2. Step a steady-state cornering maneuver and inspect validity.
cmd = GroundVehicleCommand(throttle=0.25, steer=0.2)
step_fn = eqx.filter_jit(plant.step_vehicle)
res = step_fn(state0, cmd, dt)
diag = res.evidence.validity.to_diagnostics()

# 3. Evaluate a batch of steering inputs in parallel with jax.vmap.
steer_grid = jnp.linspace(-0.4, 0.4, 9, dtype=jnp.float64)

def rollout_yaw_rate(steer_val: jax.Array) -> jax.Array:
    out = plant.step_vehicle(
        state0, GroundVehicleCommand(throttle=0.25, steer=steer_val), dt
    )
    return out.accepted_state.angular_velocity[2]

yaw_rates = eqx.filter_jit(jax.vmap(rollout_yaw_rate))(steer_grid)

# 4. Differentiate lateral velocity with respect to cornering stiffness.
def lateral_vel_wrt_lat_stiff(lat_stiff_y: jax.Array) -> jax.Array:
    params = eqx.tree_at(
        lambda p: p.tire.lateral_stiffness_y,
        plant.default_parameters,
        lat_stiff_y,
    )
    out = plant.step_vehicle(state0, cmd, dt, parameters=params)
    return out.accepted_state.linear_velocity[1]

dvy_dcy = eqx.filter_jit(jax.grad(lateral_vel_wrt_lat_stiff))(
    jnp.asarray(45000.0, dtype=jnp.float64)
)
```

## Related references

- [Ground vehicles API](api/applications/ground_vehicles.md)
- [Convex cores, quantized subgrid SDFs, and scene queries](guides_convex_and_sdf_contact.md)
- [Linear algebra API](api/linalg.md)
