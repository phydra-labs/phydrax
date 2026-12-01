# Ground vehicle applications

`phydrax.applications.ground_vehicles` composes a differentiable 6-DOF ground
vehicle plant from smooth combined-slip Michigan tires with low-speed
sticky-tire velocity constraints, jounce/droop suspension with anti-roll bars,
bump-stops, and compliance lookup tables, coupled implicit drivetrain dynamics
solved via `phydrax.linalg`, speed-sensitive Ackermann steering, and an
`AbstractDiscretePlant` chassis integrator with atomic rollback. See the
[ground vehicles guide](../../guides_ground_vehicles.md) for equations,
regime watches, and usage examples.

## Vehicle composition, stepping, and discrete plant

::: phydrax.applications.ground_vehicles.ChassisSpec

---

::: phydrax.applications.ground_vehicles.WheelGeometrySpec

---

::: phydrax.applications.ground_vehicles.GroundVehicleParameters

---

::: phydrax.applications.ground_vehicles.GroundVehicleCommand

---

::: phydrax.applications.ground_vehicles.GroundVehicleState

---

::: phydrax.applications.ground_vehicles.GroundVehicleEvidence

---

::: phydrax.applications.ground_vehicles.GroundVehicleResetEvidence

---

::: phydrax.applications.ground_vehicles.GroundVehicleStepResult

---

::: phydrax.applications.ground_vehicles.GroundVehiclePlan

---

::: phydrax.applications.ground_vehicles.PreparedGroundVehiclePlant

## Michigan tire model and sticky-tire constraints

::: phydrax.applications.ground_vehicles.MichiganTireParameters

---

::: phydrax.applications.ground_vehicles.MichiganTirePlan

---

::: phydrax.applications.ground_vehicles.PreparedMichiganTire

---

::: phydrax.applications.ground_vehicles.TireForceEvaluation

---

::: phydrax.applications.ground_vehicles.StickyTireParameters

---

::: phydrax.applications.ground_vehicles.StickyTireState

---

::: phydrax.applications.ground_vehicles.StickyTireConstraintRows

---

::: phydrax.applications.ground_vehicles.michigan_force_smoothing

---

::: phydrax.applications.ground_vehicles.michigan_moment_smoothing

---

::: phydrax.applications.ground_vehicles.default_load_filter_table

---

::: phydrax.applications.ground_vehicles.default_friction_vs_slip_table

## Suspension, compliance LUTs, and road surfaces

::: phydrax.applications.ground_vehicles.SuspensionParameters

---

::: phydrax.applications.ground_vehicles.SuspensionPlan

---

::: phydrax.applications.ground_vehicles.PreparedSuspension

---

::: phydrax.applications.ground_vehicles.SuspensionState

---

::: phydrax.applications.ground_vehicles.SuspensionEvaluation

---

::: phydrax.applications.ground_vehicles.SuspensionComplianceEvaluation

---

::: phydrax.applications.ground_vehicles.AntiRollBarSpec

---

::: phydrax.applications.ground_vehicles.BumpStopConstraintRows

---

::: phydrax.applications.ground_vehicles.RoadSurfaceQuery

---

::: phydrax.applications.ground_vehicles.RoadSurfaceCallable

---

::: phydrax.applications.ground_vehicles.RoadSurface

---

::: phydrax.applications.ground_vehicles.PlanarRoadSurface

---

::: phydrax.applications.ground_vehicles.HeightFieldRoadSurface

---

::: phydrax.applications.ground_vehicles.query_road_surface

---

::: phydrax.applications.ground_vehicles.default_compliance_table

## Coupled implicit drivetrain and differentials

::: phydrax.applications.ground_vehicles.EngineParameters

---

::: phydrax.applications.ground_vehicles.ClutchParameters

---

::: phydrax.applications.ground_vehicles.GearboxParameters

---

::: phydrax.applications.ground_vehicles.AutoboxParameters

---

::: phydrax.applications.ground_vehicles.DifferentialKind

---

::: phydrax.applications.ground_vehicles.DifferentialParameters

---

::: phydrax.applications.ground_vehicles.DrivetrainPlan

---

::: phydrax.applications.ground_vehicles.PreparedDrivetrain

---

::: phydrax.applications.ground_vehicles.DrivetrainState

---

::: phydrax.applications.ground_vehicles.DrivetrainStepResult

---

::: phydrax.applications.ground_vehicles.default_engine_torque_curve

## Speed-sensitive Ackermann steering

::: phydrax.applications.ground_vehicles.AckermannAxleSpec

---

::: phydrax.applications.ground_vehicles.AckermannSteeringPlan

---

::: phydrax.applications.ground_vehicles.PreparedAckermannSteering

---

::: phydrax.applications.ground_vehicles.SteeringEvaluation

---

::: phydrax.applications.ground_vehicles.default_steer_speed_gain_table

## Nominal dimensions

::: phydrax.applications.ground_vehicles.WheelDim

---

::: phydrax.applications.ground_vehicles.GearDim
