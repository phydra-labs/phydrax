# Microrobotics sources

The native Phydrax microrobotics multiphysics stack is a clean-room
implementation sharing no upstream source code, runtime dependencies, lookup
tables, or trained neural-network weights. Peer-reviewed literature defines the
governing physical equations, analytical asymptotics, and verification
benchmarks.

## Low-Reynolds-number hydrodynamics and wall confinement

| Source | Role | Native boundary |
|---|---|---|
| R. Cortez, SIAM J. Sci. Comput. 23, 1204 (2001); R. Cortez, L. Fauci, A. Medovikov, Phys. Fluids 17, 031504 (2005) | Method of Regularized Stokeslets (3-D regularized blob kernel, separated quadrature and point-force assemblies) | `RegularizedStokesKernel3D`, `BodyFrameMRSCache`, `MRSHydrodynamicResistancePlan`. |
| J. R. Blake, Proc. Camb. Phil. Soc. 70, 303 (1971) | No-slip plane-wall Stokeslet image system (Stokeslet, potential dipole, Stokes doublet) | `PlaneWallBlakeKernel3D`. |
| N. Liron and R. Shahar, J. Fluid Mech. 86, 727 (1978) | Stokeslet Green's function inside an infinite circular cylindrical tube | `generate_unit_tube_stokes_table`, `TubeWallTableVerificationReport`, `CircularTubeStokesWall3D` (dimensionless unit-tube spline table with verified radial, azimuthal, and axial no-slip, Lorentz reciprocity, divergence, and momentum balance, plus smooth on-axis custom JVP/VJP). |
| H. Power and G. Miranda, SIAM J. Appl. Math. 47, 689 (1987); S. Kim and S. J. Karrila, *Microhydrodynamics: Principles and Selected Applications*, Butterworth-Heinemann (1991) | Second-kind Completed Double-Layer BEM with exact range completion for 3-D Stokes resistance | `StokesCDLOperator3D`, `CDLBEMHydrodynamicResistancePlan`. |
| J. Gray and G. J. Hancock, J. Exp. Biol. 32, 802 (1955); J. Lighthill, SIAM Rev. 18, 161 (1976) | Resistive Force Theory local drag coefficients and non-local Slender-Body Theory centerline integral | `ResistiveForceTheoryPlan` (`"lighthill"`, `"gray-hancock"`, plus `distributed_drag_density`) and `SlenderBodyTheoryPlan`. |
| F. Perrin, J. Phys. Radium 5, 497 (1934) and 7, 1 (1936); G. B. Jeffery, Proc. R. Soc. A 102, 161 (1922) | Exact analytical translational and rotational Stokes drag of spheres and prolate/oblate spheroids | `AnalyticalStokesResistancePlan` (smooth across the spherical limit $a = b$). |
| T. Bohlin, Trans. R. Inst. Technol. Stockholm 155 (1960); W. L. Haberman and R. M. Sayre, David Taylor Model Basin Report 1143 (1958) | Wall-drag correction factors for a sphere translating along the axis of a circular cylinder | Independent verification benchmarks for `CircularTubeStokesWall3D` and confined MRS/BEM/IB-LBM resistance. |
| A. J. Goldman, R. G. Cox, H. Brenner, Chem. Eng. Sci. 22, 637 and 653 (1967) | Asymptotic near-wall normal squeeze, tangential shear, and rolling lubrication resistance | `LubricatedHydrodynamicResistancePlan`. |
| J. R. Womersley, J. Physiol. 127, 553 (1955) | Oscillatory laminar viscous velocity profile in a circular tube | `WomersleyVelocityProfilePlan`, `WomersleyVelocityParameters`, `make_womersley_background_velocity`. |
| Z. Guo, C. Zheng, B. Shi, Phys. Rev. E 65, 046308 (2002); C. S. Peskin, Acta Numer. 11, 479 (2002); Z. Wang, J. Fan, K. Luo, Int. J. Multiphase Flow 34, 283 (2008) | Guo-forced lattice-Boltzmann hydrodynamics with multi-direct-forcing rigid immersed-boundary markers | `IBLatticeBoltzmannRigidStepPlan`, `ConfinedDefectCorrectionPlan`. |

## Magnetostatics, eMNS, magnetic materials, and soft continua

| Source | Role | Native boundary |
|---|---|---|
| A. Caciagli, R. J. Baars, A. P. Philipse, B. W. M. Kuipers, J. Magn. Magn. Mater. 456, 423 (2018) | Exact analytical magnetic field of uniformly magnetized finite right-circular cylinders via complete elliptic integrals | `FinitePermanentMagnetFieldProvider(shape="cylinder")` using `phydrax.special` Carlson/Legendre elliptic integrals. |
| N. Derby and S. Olbert, Am. J. Phys. 78, 229 (2010) | Generalized complete elliptic-integral formulation for cylindrical magnets and solenoids | `FinitePermanentMagnetFieldProvider`, `BiotSavartCoilFieldProvider`. |
| E. P. Furlani, *Permanent Magnet and Electromechanical Devices*, Academic Press (2001) | Exact analytical fields of magnetized spheres and rectangular cuboids; point dipole–dipole forces and torques | `FinitePermanentMagnetFieldProvider` (`"sphere"`, `"cuboid"`), `PointDipoleMagneticFieldProvider`, `DipoleDipoleInteractionPlan`. |
| J. A. Osborn, Phys. Rev. 67, 351 (1945); B. C. Carlson, Numer. Algorithms 10, 13 (1995) | Triaxial ellipsoid demagnetization factors $N_i = (abc/3) R_D(a_j^2, a_k^2, a_i^2)$ | `ellipsoid_demagnetization_factors` via `phydrax.special.elliprd`. |
| M. Kröger, J. Non-Newtonian Fluid Mech. 223, 77 (2015) | Odd-symmetric Padé initial seed for the inverse Langevin function $L^{-1}(y)$ | `phydrax.special.inverse_langevin` (seed refined by safeguarded Newton iterations inside the exact concavity bracket $[3|y|, 1/(1-|y|)]$ with exact implicit JVP); consumed by `SuperparamagneticResponsePlan`. |
| M. P. Kummer, J. J. Abbott, B. E. Kratochvil, R. Borer, A. Sengul, B. J. Nelson, IEEE Trans. Robot. 26, 1006 (2010); A. J. Petruska and B. J. Nelson, IEEE Trans. Robot. 31, 714 (2015) | OctoMag / multi-pole electromagnetic navigation system (MPEM) actuation matrices and regularized coil allocation | `EMNSFieldProvider`, `emns_field_actuation_matrix`, `emns_wrench_actuation_matrix`, `EMNSCurrentAllocationPlan`, `allocate_emns_currents`. |
| R. Zhao, Y. Kim, S. A. Chester, P. Sharma, X. Zhao, J. Mech. Phys. Solids 124, 244 (2019) | Continuum mechanics of hard-magnetic soft elastomers (Zeeman reference energy $W_{\text{mag}}(F) = -(F M_{\text{ref}}) \cdot B_{\text{ext}}$, asymmetric Cauchy stress, body torque) | `HMSEHyperelasticLaw`, `HMSEMPMConstitutivePlan`, `hmse_functional`, `hmse_form` (`phydrax.applications.solid_mechanics`). |

## Rigid-body dynamics, Brownian motion, robotics, contact, and control

| Source | Role | Native boundary |
|---|---|---|
| R. Featherstone, *Rigid Body Dynamics Algorithms*, Springer (2008) | Articulated-Body Algorithm (ABA) forward dynamics, composite-rigid-body inertia, and reflected joint armature $N^2 I_{\text{rotor}}$ | `NativeRobotModel`, `PreparedNativeRobotModel`, `parse_urdf_text(..., transmissions="parse")`, `PreparedRoboticMagnetRig.arm_forward_dynamics`. |
| S. Delong, F. Balboa Usabiaga, R. Delgado-Buscalioni, B. E. Griffith, A. Donev, J. Chem. Phys. 140, 134110 (2014) | Overdamped Brownian rigid-body integration and Random Finite Difference (RFD) thermal drift $k_B T \nabla \cdot (R^{-1})$ | `RigidImplicitResistanceStepPlan(regime="overdamped")`. |
| R. Adler, Proc. IRE 34, 351 (1946); A. W. Mahoney, N. D. Nelson, K. E. Peyer, B. J. Nelson, J. J. Abbott, Appl. Phys. Lett. 104, 144101 (2014) | Helical magnetic swimmer synchronous step-out frequency, time-averaged asynchronous phase-slipping spin rate $\bar{\omega} = \omega - \sqrt{\omega^2 - \omega_{\text{so}}^2}$, and phase-margin control | `observe_magnetic_phase`, `analyze_step_out`, `StepOutAvoidanceController`. |
| J. J. Moreau (1988); M. Jean, Comput. Methods Appl. Mech. Eng. 177, 235 (1999) | Non-smooth Signorini–Coulomb unilateral contact cones and Delassus compliance projection | `ImplicitConfinementContactPlan`, `ContinuousSupportConfinementWitnessPlan`, `ContactConeProgram`. |

## Independent architectural and methodological benchmark provenance

`Microrobotics-Simulation-Framework/MIME` served strictly as an independent
architectural and methodological benchmark reference for multiphysics scenario
scope and numerical failure-mode auditing. Phydrax's microrobotics stack is an
original, clean-room native JAX implementation with zero copied upstream source
code, geometry meshes, lookup tables, or trained surrogate weights.

Independent auditing and native re-derivation led to the following verified
physics and numerical improvements in Phydrax:

| Capability | Verified native Phydrax behavior | Owning contract |
|---|---|---|
| Stiff drag in `float32` | Velocity-delta ($\Delta V$) linear system $(M/\Delta t + R + G_{\text{mid}})\Delta V = W_{\text{ext}} + W_{\text{bg}} - [0; \omega \times (I_w \omega)] - R V$ eliminates catastrophic `float32` cancellation and synchronous phase-lag drift. | `RigidImplicitResistanceStepPlan` |
| Asymmetric rotational stability | Linearly implicit midpoint gyroscopic Jacobian $G_{\text{mid}} = \tfrac{1}{2}(-[I_w \omega]_\times + [\omega]_\times I_w)$ prevents monotonic rotational kinetic-energy blowup on asymmetric bodies. | `RigidImplicitResistanceStepPlan` |
| Arm–swimmer momentum conservation | Exact Newton's 3rd law reciprocal load $F_{\text{arm}} = -F_{\text{sw}}$, $\tau_{\text{arm,COM}} = -\tau_{\text{sw}} - (x_{\text{sw}} - x_{\text{body,COM}}) \times F_{\text{sw}}$ conserves total linear and angular momentum identically through ABA arm dynamics. | `PreparedRoboticMagnetRig.reciprocal_arm_load` |
| Confined circular-tube Stokeslet verification | Explicit verification of radial, azimuthal, and axial wall no-slip, Lorentz reciprocity, divergence, and momentum conservation before table acceptance, paired with odd-parity boundary enforcement and smooth on-axis custom JVP/VJP. | `generate_unit_tube_stokes_table`, `CircularTubeStokesWall3D` |
| Non-convex vessel confinement | Two-pass continuous-support witness projection (`position_projection_passes=2`) re-evaluates clearances after the first projection pass so newly rotated helical crests cannot remain embedded in the vessel wall. | `ImplicitConfinementContactPlan`, `ContinuousSupportConfinementWitnessPlan` |
| Observation provenance and regime honesty | Explicit `observation_source: "ground-truth" \| "estimated-imaging"` recorded in controller fingerprints and tracking results, paired with 9-watch `ValidityReport.to_diagnostics()` and non-destructive SPD certification (`analyze_resistance_matrix`). | `ArmMagnetTrackingController`, `PreparedMicrorobotStepper` |

## Data rule

Physical constants come from Phydrax's `ElectromagneticScaleContract.si()` and
`DimensionalScaleContract.si()` contracts (`phydrax.units`). Body and fluid
properties are supplied through unit-checked `MaterialRecord` and
`PropertyValidityRange` declarations. No unverified external tables or
pretrained weights are bundled.
