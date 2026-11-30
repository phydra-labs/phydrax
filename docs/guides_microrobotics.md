# Microrobotics

`phydrax.applications.microrobotics` composes Phydrax's differentiable geometry,
unit-checked materials, 3-D magnetostatics, multi-fidelity hydrodynamics, stiff
SE(3) rigid-body dynamics, continuous-support vessel confinement, articulated
robot arms, and discrete-plant control contracts into one pure-JAX multiphysics
workflow. Every step and rollout emits explicit physical and numerical evidence:
a finite trajectory is never by itself proof of physical admissibility. Inspect
each result's `ValidityReport`, `ValidityReport.to_diagnostics()`,
`AdmissibilityHeader`, `is_spd`, and `successful` fields.

## Architecture map

| Concern | Public owner | Principal contracts |
| --- | --- | --- |
| Parametrized bodies and vessel lumens | `phydrax.geometry` | `HelicalScrew`, `HelicalFilament`, `Sphere`, `Ellipsoid`, `VesselLumen`, `SurfaceQuadraturePlan`, `ParameterId` |
| Unit-checked bulk and fluid properties | `phydrax.materials`, `phydrax.units` | `MaterialRecord`, `MaterialConstant`, `PropertyValidityRange`, `KILOGRAM_PER_CUBIC_METER`, `PASCAL_SECOND`, `KELVIN` |
| Pulsatile background flow | `phydrax.equations` | `WomersleyVelocityProfilePlan`, `WomersleyVelocityParameters` |
| 3-D magnetostatics, eMNS, and body response | `phydrax.electromagnetics`, `phydrax.circuit` | `UniformWaveformMagneticFieldProvider`, `PointDipoleMagneticFieldProvider`, `FinitePermanentMagnetFieldProvider`, `BiotSavartCoilFieldProvider`, `AffineCoilFieldProvider`, `EMNSFieldProvider`, `SuperposedMagneticFieldProvider`, `EMNSCurrentAllocationPlan`, `EMNSCircuitDynamicsPlan`, `PermanentMagnetResponsePlan`, `SuperparamagneticResponsePlan`, `DipoleDipoleInteractionPlan`, `ellipsoid_demagnetization_factors` |
| Regularized and confined Stokes kernels | `phydrax.operators.integral.layer_potential` | `RegularizedStokesKernel3D`, `BodyFrameMRSCache`, `FreeSpaceStokesWall3D`, `PlaneWallBlakeKernel3D`, `CircularTubeStokesWall3D`, `generate_unit_tube_stokes_table`, `StokesCDLOperator3D` |
| 6-DOF hydrodynamic resistance and finite-Re coupling | `phydrax.solver` | `AnalyticalStokesResistancePlan`, `ResistiveForceTheoryPlan`, `SlenderBodyTheoryPlan`, `MRSHydrodynamicResistancePlan`, `CDLBEMHydrodynamicResistancePlan`, `LubricatedHydrodynamicResistancePlan`, `ConfinedDefectCorrectionPlan`, `IBLatticeBoltzmannRigidStepPlan` |
| Learned SPD resistance closures | `phydrax.closure_data` | `LearnedResistanceSurrogatePlan`, `PreparedLearnedResistanceSurrogate`, `TubeBodyResistanceFeatures`, `ResistanceSupportEnvelope` |
| Stiff implicit SE(3) rigid dynamics | `phydrax.discretization.particle` | `RigidBodySetPlan`, `PreparedRigidBodySet`, `RigidBodyKinematics`, `RigidBodyLoad`, `RigidImplicitResistanceStepPlan` |
| Continuous-support vessel confinement | `phydrax.discretization.contact`, `phydrax.applications.contact` | `VesselConfinementGeometry`, `ContinuousSupportConfinementWitnessPlan`, `ImplicitConfinementContactPlan` |
| Articulated magnet-positioning arms | `phydrax.applications.robotics` | `NativeRobotModel`, `PreparedNativeRobotModel`, `parse_urdf_text`, `parse_urdf_file`, `URDFTransmissionEvidence`, `graft_rigid_payload`, `mount_spinner_rotor`, `ElectromechanicalJointMotorPlan` |
| Flexible magnetic continua and phoresis | `phydrax.applications.solid_mechanics`, `phydrax.phoresis` | `MagneticRodActuationPlan`, `FloatingReducedRodPlan`, `HMSEHyperelasticLaw`, `HMSEMPMConstitutivePlan`, `hmse_functional`, `hmse_form`, `magnetophoretic_force_from_provider` |
| Microrobot assembly, stepping, control, and plant | `phydrax.applications.microrobotics`, `phydrax.dynamics` | `MicrorobotBodySpec`, `MicrorobotEnvironmentSpec`, `RoboticMagnetRigPlan`, `PreparedRoboticMagnetRig`, `MicrorobotSimulationPlan`, `PreparedMicrorobotStepper`, `StepOutAvoidanceController`, `ArmMagnetTrackingController`, `MicrorobotPlantAdapter`, `AbstractDiscretePlant` |

Plans and prepared steppers are immutable `StrictModule` PyTrees with content
fingerprints (`spec_id`, `plan_id`, `rig_id`, `stepper_id`, `controller_id`).
Body and fluid properties are resolved through unit-checked `MaterialRecord`
lookups; out-of-range operating temperatures or pressures fail closed when the
medium declares `PropertyValidityRange(..., exceedance="refuse")`.

## 6-DOF hydrodynamic fidelity ladder

All low-Reynolds-number hydrodynamic resistance plans implement
`AbstractHydrodynamicResistancePlan` and return a `GrandResistanceResult`
carrying the world-frame 6×6 grand resistance tensor `resistance_6x6`, the
stationary Faxén/background wrench `background_wrench_6`, and direct SPD audit
evidence from `analyze_resistance_matrix` (`is_spd`, `min_eigenvalue`,
`symmetry_defect`, `condition_number`). Phydrax never silently symmetrizes or
clips eigenvalues to mask a defective resistance matrix; all dense hydrodynamic
matrix contractions use `jax.lax.Precision.HIGHEST`.

| Tier | Public plan | Physics model and primary use |
| --- | --- | --- |
| 1. Analytical Stokes | `AnalyticalStokesResistancePlan` | Exact Stokes sphere (`6πμa`, `8πμa³`) and smooth Perrin/Jeffery prolate/oblate spheroid tensors in free space. |
| 2. Resistive Force Theory (RFT) | `ResistiveForceTheoryPlan` | Local anisotropic centerline drag (`"lighthill"` or `"gray-hancock"`), plus `distributed_drag_density` for slender flexible rods and catheters. |
| 3. Slender-Body Theory (SBT) | `SlenderBodyTheoryPlan` | Non-local regularized Lighthill/Cortez centerline integral capturing intra-filament hydrodynamic interactions. |
| 4. Method of Regularized Stokeslets (MRS) | `MRSHydrodynamicResistancePlan` | 3-D surface resistance via `"separated-quadrature"` or `"point-force"` formulations, backed by `BodyFrameMRSCache` and pluggable wall kernels (`FreeSpaceStokesWall3D`, `PlaneWallBlakeKernel3D`, `CircularTubeStokesWall3D`). |
| 5. Completed Double-Layer BEM (CDL-BEM) | `CDLBEMHydrodynamicResistancePlan` | Second-kind Fredholm boundary integral (`StokesCDLOperator3D`) over watertight triangular `MeshRegion` surfaces with exact range completion. |
| 6. Near-wall lubrication | `LubricatedHydrodynamicResistancePlan` | Wraps any single-body base plan with Goldman–Cox–Brenner asymptotic squeeze, tangential-shear, and rolling-coupling resistance near a plane wall, circular tube, or `VesselLumen`. |
| 7. Learned SPD surrogate | `PreparedLearnedResistanceSurrogate` | Leakage-safe (`TrainOnlyNormalizer`) neural resistance closure from `phydrax.closure_data.LearnedResistanceSurrogatePlan`, parameterized via a Cholesky factor for guaranteed SPD outputs and bounded by an explicit `ResistanceSupportEnvelope`. |
| 8. Confined defect correction | `ConfinedDefectCorrectionPlan` | Multi-fidelity coupling combining high-resolution surface BEM/MRS with a volumetric LBM or wall-velocity defect correction on arbitrary confined boundaries. |
| 9. Two-way immersed-boundary LBM | `IBLatticeBoltzmannRigidStepPlan` | Pure-JAX Guo-forced lattice-Boltzmann fluid coupled to multi-direct-forcing Lagrangian rigid markers with atomic rollback for finite-Reynolds-number (`Re ≳ 1`) flows. |

### Caching, shape differentiation, and confined wall tables

`BodyFrameMRSCache` caches the body-frame free-space MRS assembly and detects
live parameter changes automatically when callers supply
`body_geometry=geometry.with_parameters({ParameterId(...): value})` during
`jax.grad` shape optimization. For circular-tube confinement,
`generate_unit_tube_stokes_table` constructs a dimensionless (`R = 1, μ = 1`)
Liron–Shahar 4-D spline table and checks radial, azimuthal, and axial wall
no-slip residuals, Lorentz reciprocity, divergence-free incompressibility, and
momentum conservation before producing a `TubeWallTableVerificationReport`.
`CircularTubeStokesWall3D` evaluates the table with exact smooth on-axis custom
JVP/VJP rules so gradients remain finite across the tube centerline.

## 3-D magnetostatics, eMNS, body response, and robotic magnet rigs

### Field providers, eMNS conditioning, and RL circuits

Every field provider implements `AbstractMagneticFieldProvider` and returns a
`MagneticFieldSample` containing `field_t` ($B$), `gradient_t_per_m`
($G_{ij} = \partial B_i / \partial x_j$), optional `hessian_t_per_m2`, Maxwell
vacuum invariants (`divergence_residual`, `curl_residual`), and optional
`field_cancellation_ratio`:

- **Uniform waveforms**: `UniformWaveformMagneticFieldProvider` supports
  `"constant"`, `"rotating"`, `"conical-precessing"`, `"oscillating"`, and
  `"chirp"` waveforms. `UniformWaveformState.phase_rad` is always accumulated
  in `float64` to eliminate unwrapped-phase drift across long trajectories.
- **Permanent magnets and coils**: `PointDipoleMagneticFieldProvider`,
  `FinitePermanentMagnetFieldProvider` (exact analytical `"sphere"`,
  `"cylinder"`, and `"cuboid"` magnets), `BiotSavartCoilFieldProvider`
  (`"polygonal-segments"`, `"circular-loop"`, `"thick-solenoid"`),
  `AffineCoilFieldProvider`, and `SuperposedMagneticFieldProvider`.
- **Calibrated eMNS and conditioning**: `EMNSFieldProvider` evaluates
  `"mpem-multipole"` and `"regular-solid-harmonic"` calibrations inside a
  declared ROI. `emns_field_actuation_matrix`, `emns_wrench_actuation_matrix`,
  and `allocate_emns_currents` (`EMNSCurrentAllocationPlan`, `"dense-svd"` or
  `"dense-cholesky"`) solve coil current allocation while reporting
  `field_cancellation_ratio` so destructive multi-coil cancellation is detected
  explicitly rather than masked by regularization.
- **RL circuit dynamics**: `EMNSCircuitDynamicsPlan` couples any coil-driven
  provider to `phydrax.circuit.PreparedCoupledInductance` with explicit voltage
  and current bounds. On articulated arms, `ElectromechanicalJointMotorPlan`
  models coupled RL + back-EMF joint actuators.

### Magnetic body responses

- `PermanentMagnetResponsePlan`: exact dipole force $F = (m \cdot \nabla) B$
  and torque $\tau = m \times B$ for a body-fixed magnetic moment.
- `SuperparamagneticResponsePlan`: isotropic or triaxial anisotropic bodies
  with exact Carlson-$R_D$ demagnetization factors from
  `ellipsoid_demagnetization_factors`, supporting `"langevin"`,
  `"frohlich-kennelly"`, and `"linear-saturated"` magnetization laws via
  differentiable `phydrax.special.langevin` and `inverse_langevin`.
- `DipoleDipoleInteractionPlan`: pairwise magnetic forces and torques for
  multi-body swarms with an explicit dense-capacity guard.
- For flexible magnetic catheters and soft elastomers, `MagneticRodActuationPlan`
  and the HMSE continuum laws (`HMSEHyperelasticLaw`, `HMSEMPMConstitutivePlan`,
  `hmse_functional`, `hmse_form`) in `phydrax.applications.solid_mechanics`
  consume the same `AbstractMagneticFieldProvider` contract.

### Robotic magnet rigs and exact Newton's 3rd law reciprocity

`RoboticMagnetRigPlan` binds a `NativeRobotModel` (built via
`lower_native_robot_tree`, `mount_spinner_rotor`, `graft_rigid_payload`, or
parsed from URDF via `parse_urdf_text(..., transmissions="parse")` with reflected
rotor armature $N^2 I_{\text{rotor}}$) to a named mount frame and a
`PointDipoleMagneticFieldProvider` or `FinitePermanentMagnetFieldProvider`.
Preparing it yields `PreparedRoboticMagnetRig`, which exposes:

- `magnet_world_pose(q_arm)` and `evaluate_field_at_target(q_arm, target_pos)`;
- `arm_magnetic_field_jacobian(q_arm, target_pos)` computing exact
  $(\partial B / \partial q_{\text{arm}},\, \partial(\nabla B) / \partial q_{\text{arm}})$
  via `jax.jacfwd`;
- `reciprocal_arm_load(q_arm, target_pos, swimmer_wrench_6)` returning the exact
  Newton's 3rd law `RigidBodyLoad` on the magnet-bearing link center of mass:
  $$F_{\text{arm}} = -F_{\text{sw}}, \qquad
    \tau_{\text{arm,COM}} = -\tau_{\text{sw}}
    - (x_{\text{sw}} - x_{\text{body,COM}}) \times F_{\text{sw}},$$
  conserving total linear and angular momentum identically;
- `arm_forward_dynamics(...)` feeding that reciprocal load directly into
  articulated-body (ABA) forward dynamics.

## Stiff implicit SE(3) integration and vessel confinement

### `RigidImplicitResistanceStepPlan`

Microrobots experience viscous relaxation times $\tau_v = m / R$ that are often
orders of magnitude smaller than actuation time steps. `RigidImplicitResistanceStepPlan`
supports two unified SE(3) regimes solved via `phydrax.linalg`:

1. **`"inertial-implicit"`**: Solves the velocity-delta ($\Delta V$) linear
   system
   $$\left(\frac{M}{\Delta t} + R + G_{\text{mid}}\right)\Delta V
     = W_{\text{ext}} + W_{\text{bg}}
       - \begin{bmatrix} 0 \\ \omega \times (I_w \omega) \end{bmatrix} - R V,$$
   updating $V_{n+1} = V_n + \Delta V$ and retracting orientation on $SO(3)$
   with the exact quaternion exponential map. Casting the solve in $\Delta V$
   eliminates catastrophic `float32` cancellation and synchronous phase-lag
   drift under stiff drag, while the linearly implicit midpoint gyroscopic
   Jacobian $G_{\text{mid}} = \tfrac{1}{2}(-[I_w \omega]_\times + [\omega]_\times I_w)$
   prevents monotonic rotational energy blowup on asymmetric bodies.
2. **`"overdamped"`**: Exact $M \to 0$ Stokes mobility step
   $R V_{n+1} = W_{\text{ext}} + W_{\text{bg}}$ via `DenseCholesky`, with
   optional 6-DOF fluctuation–dissipation Brownian displacements and optional
   Random Finite Difference (RFD) thermal drift $k_B T \nabla \cdot (R^{-1})$
   for pose-dependent confined resistance tensors.

Both regimes expose `effective_compliance_operator`, returning an
`AbstractLinearOperator` mapping generalized wrench covectors to twists for
direct Delassus coupling with contact solvers.

### Continuous-support implicit vessel confinement

`VesselConfinementGeometry` wraps a compiled `VesselLumen` (straight cylinder,
curved circular arc, or centerline spline) and pairs with
`ContinuousSupportConfinementWitnessPlan` to track minimum wall clearances across
the body's continuous surface quadrature groups. `ImplicitConfinementContactPlan`
resolves unilateral contact using `"inelastic-cone"`, `"coulomb-cone"`, or
`"smooth-barrier"` laws coupled to the stepper's Delassus compliance operator,
followed by configurable multi-pass position projection
(`position_projection_passes=2` by default). The second pass re-evaluates
surface witnesses after the first rotational/translational correction so newly
exposed crests on non-convex helical threads cannot remain embedded in the
vessel wall.

## Phase tracking, control, plant adapter, and validity diagnostics

### Step-out analysis and closed-loop control

- `observe_magnetic_phase` returns a `PhaseTrackingObservation` using
  `safe_norm` and `arctan2` so gradients remain smooth at zero phase lag for
  both `"permanent"` (step-out above $\pi/2$) and `"superparamagnetic"`
  (step-out above $\pi/4$) regimes.
- `analyze_step_out` computes the exact Schur-complement effective rotational
  drag $R_{RR,\text{eff}} = R_{RR} - R_{RT} R_{TT}^{-1} R_{TR}$, step-out
  frequency $f_{\text{so}} = \tau_{\max} / (2\pi \, e_s^\top R_{RR,\text{eff}} e_s)$,
  synchronous speed, and time-averaged asynchronous Adler spin rate
  $\bar{\omega} = \omega - \sqrt{\omega^2 - \omega_{\text{so}}^2}$.
- `StepOutAvoidanceController` throttles drive frequency and optionally boosts
  field amplitude within declared bounds to maintain synchronous phase margin.
- `ArmMagnetTrackingController` solves operational-space damped least squares
  plus $S^2$ axial-dipole alignment over `PreparedRoboticMagnetRig`. Every
  controller requires an explicit `observation_source` selector
  (`"ground-truth"` or `"estimated-imaging"`), which is hashed into
  `controller_id` and carried on every `ArmMagnetTrackingResult` so simulation
  oracles are never conflated with real imaging estimators.
- `MicrorobotPlantAdapter` wraps `PreparedMicrorobotStepper` as a canonical
  `phydrax.dynamics.AbstractDiscretePlant`, exposing `reset`, `step`,
  `checkpoint`, `verify_checkpoint`, `restore`, and `replay` with atomic
  casewise rollback on failure.

### Post-run `ValidityReport.to_diagnostics()`

Every `MicrorobotStepResult` and `MicrorobotRolloutResult` returns a
`ValidityReport` evaluating 9 standardized regime watches parameterized by
`MicrorobotValidityThresholds`:

| Watch ID | Comparison | Severity | Physical meaning |
| --- | --- | --- | --- |
| `max_reynolds_number` | `<=` | warning | Stokes regime bound $\mathrm{Re} = \rho U L / \mu$ |
| `min_wall_gap_over_spacing` | `>=` | warning | Minimum wall clearance divided by surface quadrature spacing |
| `max_phase_lag_rad` | `<=` | warning | Peak magnetic moment-to-field phase lag |
| `stepped_out` | `<= 0.5` | warning | Synchronous rotation step-out indicator |
| `field_cancellation_ratio` | `<=` | warning | Reciprocal multi-source magnetic field cancellation ratio |
| `dipole_near_field_ratio` | `>=` | warning | Magnet standoff distance divided by characteristic magnet radius |
| `contact_touching` | `<= 1.0` | info | Active vessel-wall contact engagement flag |
| `contact_unconverged` | `<= 0.5` | error | Implicit confinement solver non-convergence indicator |
| `resistance_min_eigenvalue` | `>=` | error | Minimum eigenvalue of the 6×6 grand resistance tensor |

Calling `result.validity.to_diagnostics()` emits structured diagnostics with
remediation guidance whenever any watch breaches its declared regime bound.

## Quickstart snippets

### Confined helical swimmer with Womersley flow and validity audit

```python
import math
import jax.numpy as jnp

from phydrax.applications.contact import ImplicitConfinementContactPlan
from phydrax.applications.microrobotics import (
    make_womersley_background_velocity,
    MicrorobotBodySpec,
    MicrorobotCommand,
    MicrorobotEnvironmentSpec,
    MicrorobotSimulationPlan,
)
from phydrax.discretization.contact import (
    ContinuousSupportConfinementWitnessPlan,
    VesselConfinementGeometry,
)
from phydrax.discretization.particle import RigidImplicitResistanceStepPlan
from phydrax.electromagnetics import (
    PermanentMagnetResponsePlan,
    UniformWaveformMagneticFieldProvider,
)
from phydrax.equations import (
    WomersleyVelocityParameters,
    WomersleyVelocityProfilePlan,
)
from phydrax.geometry import HelicalScrew, SurfaceQuadraturePlan, VesselLumen
from phydrax.materials import MaterialConstant, MaterialRecord
from phydrax.solver import MRSHydrodynamicResistancePlan
from phydrax.units import KILOGRAM_PER_CUBIC_METER, PASCAL_SECOND

screw = HelicalScrew(
    radius=3.5e-5,
    length=1.8e-4,
    normalized_wavenumber=1.2,
    modulation=0.25,
    starts=3,
    feature_id="helical_swimmer",
).compile()
vessel = VesselLumen(
    "straight-cylinder", radius=2.0e-4, length=4.0e-3, axis=(1.0, 0.0, 0.0)
).compile()

body_mat = MaterialRecord.create(
    "ndfeb-resin",
    "2026.1",
    {"bulk": 1.0},
    source_ids=("ndfeb-resin",),
    properties={
        "density": MaterialConstant(
            5200.0, KILOGRAM_PER_CUBIC_METER, source_id="ndfeb-density"
        )
    },
)
fluid_mat = MaterialRecord.create(
    "blood-analog",
    "2026.1",
    {"bulk": 1.0},
    source_ids=("blood-analog",),
    properties={
        "density": MaterialConstant(
            1050.0, KILOGRAM_PER_CUBIC_METER, source_id="fluid-density"
        ),
        "dynamic_viscosity": MaterialConstant(
            1.0e-2, PASCAL_SECOND, source_id="fluid-viscosity"
        ),
    },
)

womersley_fn = make_womersley_background_velocity(
    WomersleyVelocityProfilePlan(3, 0),
    WomersleyVelocityParameters(
        jnp.zeros((3,), dtype=jnp.float64), 2.0e-4, 2.0 * math.pi, 1.5, 5.0e-5
    ),
)
body = MicrorobotBodySpec(
    screw, body_mat, PermanentMagnetResponsePlan(moment_body_a_m2=(0.0, 2.0e-10, 0.0))
)
env = MicrorobotEnvironmentSpec(
    fluid_mat, vessel=vessel, background_velocity_fn=womersley_fn
)
surface = SurfaceQuadraturePlan(
    3.0e-5, mode="parametric-rings", contact_group_count=8
).prepare(screw)
hydro = MRSHydrodynamicResistancePlan(screw, surface, viscosity=1.0e-2)
witness = ContinuousSupportConfinementWitnessPlan(
    screw, surface, VesselConfinementGeometry(vessel), activation_distance_m=2.0e-6
)
confinement = ImplicitConfinementContactPlan(
    witness, law="inelastic-cone", position_projection_passes=2
)

stepper = MicrorobotSimulationPlan(
    body,
    env,
    hydro,
    UniformWaveformMagneticFieldProvider("rotating", axis=(1.0, 0.0, 0.0)),
    rigid_stepper=RigidImplicitResistanceStepPlan(body.bodies),
    confinement_contact=confinement,
).prepare()

state0 = stepper.initial_state(position=(0.0, 1.2e-4, 0.0))
cmd = MicrorobotCommand(field_amplitude_t=0.01, field_frequency_hz=4.0)
rollout = stepper.rollout(state0, cmd, 4.0e-3, 12)
diagnostics = rollout.validity.to_diagnostics()
```

### Robotic magnet rig tracking with explicit observation provenance

```python
from phydrax.applications.microrobotics import (
    ArmMagnetTrackingController,
    RoboticMagnetRigPlan,
)
from phydrax.electromagnetics import FinitePermanentMagnetFieldProvider

magnet = FinitePermanentMagnetFieldProvider(
    "cylinder", 1.2, (0.015, 0.03), dipole_axis_body=(1.0, 0.0, 0.0)
)
rig = RoboticMagnetRigPlan(robot_model, "magnet_mount", magnet).prepare()
controller = ArmMagnetTrackingController(
    rig,
    observation_source="ground-truth",
    standoff_distance_m=0.07,
    standoff_direction=(0.0, 0.0, 1.0),
)
tracking = controller.track(q_arm, swimmer_position_m, desired_dipole_axis)
```

## Scope and non-claims

- **Inertial fluid regimes ($\mathrm{Re} \gg 1$)**: Quasi-steady Stokes
  resistance plans (`AnalyticalStokesResistancePlan`, `ResistiveForceTheoryPlan`,
  `SlenderBodyTheoryPlan`, `MRSHydrodynamicResistancePlan`,
  `CDLBEMHydrodynamicResistancePlan`, `LubricatedHydrodynamicResistancePlan`,
  and `PreparedLearnedResistanceSurrogate`) neglect fluid convective inertia
  ($O(\mathrm{Re})$) and unsteady vortex shedding. Finite-Reynolds-number flows
  require `IBLatticeBoltzmannRigidStepPlan` or volumetric CFD.
- **Electromagnetic physics scope**: Magnetostatic field providers neglect
  displacement currents, electromagnetic radiation, eddy currents, and nonlinear
  ferromagnetic hysteresis.
- **Single-body rigid scope vs. deformable continua**: `MicrorobotSimulationPlan`
  steps one rigid 3-D microrobot. Flexible magnetic catheters and soft magnetic
  elastomers are owned separately by `MagneticRodActuationPlan`,
  `FloatingReducedRodPlan`, and HMSE FEM/MPM plans in
  `phydrax.applications.solid_mechanics`.
- **Observation honesty**: `observation_source="ground-truth"` in
  `ArmMagnetTrackingController` is an idealized simulation oracle, not a
  physical ultrasound, fluoroscopy, MRI, or optical tracker. Closed-loop
  experimental claims require explicitly modeled imaging estimation noise,
  calibration bias, and latency under `observation_source="estimated-imaging"`.
- **Interchange boundaries**: External co-simulation and scene formats such as
  OpenUSD and FMI are out of scope in `phydrax.applications.microrobotics`.
- **Qualification scope**: Examples and tests verify only the exact prepared
  models, tolerances, dtypes, and regime thresholds they execute; they are not
  clinical, regulatory, or hardware-safety certifications.

See the [microrobotics API](api/applications/microrobotics.md),
[microrobotics sources](microrobotics_sources.md),
`examples/microrobotics_helical_tube.py`, and
`examples/microrobotics_arm_magnet_tracking.py`.
