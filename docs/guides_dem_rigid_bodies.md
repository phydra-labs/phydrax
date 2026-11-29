# DEM rigid bodies and shapes

`RigidBodySetPlan` composes with stable particle ownership. In 2-D, orientation is an SO(2) angle and inertia is scalar. In 3-D, orientation is a scalar-first Hamilton quaternion mapping body vectors to world vectors; inertia is a symmetric positive-definite body-frame tensor and angular velocity is world-frame.

The rigid-body step uses half translational/angular kicks, Lie-group orientation drift (with optional symplectic `no_squish_rotate` triaxial splitting conserving energy and angular momentum), a refreshed load, and a closing kick. Quaternion addition is never used. Invalid norm, non-SPD inertia, or nonfinite pose rejects.

Hard fixed, ball, and hinge joints use the separate
[constrained rigid-body dynamics](guides_constrained_rigid_bodies.md) contract.
That solver shares the same pose conventions but does not turn holonomic joints
into DEM contact laws.

## Sphere clumps

`SphereClumpTemplatePlan` stores centered component offsets, radii, masses, materials, total mass, inertia, and bounding radius. `RigidSphereClumpSetPlan` stores only owner template IDs and owner state. Component keys include both owner stable IDs and immutable local component indices.

Owner contact reduction preserves equal/opposite force and computes torque about the owner center. A rigid clump cannot fracture; fracture uses independent bodies and a bond graph.

## Contact geometry

`RigidContactGeometry` carries normal, signed gap, overlap, effective radius, common contact point, owner/contact lever arms, relative point velocity, stable feature key, degeneracy code, and feature margin.

Triangle walls have deterministic face/edge/vertex ownership. Convex polyhedra use face normals and all edge-cross-edge separating axes. Sphere-to-implicit contact requires declared distance-error and Lipschitz certificates. Convex and implicit paths do not claim Hertz/Mindlin curvature semantics.

## Level-set grains and bounded initialization

`LevelSetRigidShapeSetPlan` adds voxel grains to the same compliant engine,
with shared templates, physical m² surface weights, symmetric half-weighted
quadrature and raw-gradient conservative forces. Mass properties carry voxel
error evidence or caller-supplied exact properties; fields never claim exact SDF
semantics. The MPM–grain participant reuses the posed query and preserves
action–reaction and common-point moments. `RandomSequentialPackingPlan` uses
stable-ID addressed randomness and refuses incomplete initializations.
See [level-set DEM](guides_level_set_dem.md) for units and supported laws.

## Nonspherical shapes, flexible boundaries, powder/wet laws, and scale primitives

Extended DEM plans on `phydrax.discretization.particle` and `phydrax.solver.coupling` add:

- **Nonspherical & volumetric shapes:** six-semi-axis `PolySuperEllipsoidSetPlan` with OBB SAT
  prefilter, homotopy KKT Newton, and analytic Hessian curvature; C¹ `PotentialParticleShapePlan`
  and polyhedral `PotentialBlockShapePlan`; volumetric level-set overlap (`evaluate_vls_dem_contact`),
  discrete-gradient energy-conserving normal forces, and reference-map deformable SDF pullback;
  and overlap-corrected multisphere inertia utilities.
- **Bonds, walls, & flexible structures:** frame-objective corotated 3D quaternion bonds,
  spatial-broadphase moving/conveyor/servo triangle walls with coplanar seam deduplication,
  `SweptCapsuleChainPlan`, `PFacetMembranePlan`, `DeformableDEMMembranePlan`,
  `PatchReducedTriangleContactPlan` with Archard wear, and analytic `AxisymmetricRevolutionBarrierPlan`,
  `HelicalScrewBarrierPlan`, and `NurbsBarrierPlan` walls.
- **Powder, wet, thermal, and periodic mechanics:** Brodu directional Boussinesq–Cerruti
  multicontact, hysteretic plastic-adhesive normal laws (`EEPANormalLaw`, `LudingNormalLaw`,
  `JKRThorntonNingNormalLaw`, `BSHPViscoelasticNormalLaw`), `StaticDynamicFrictionLaw`,
  `AntiRatchetingTangentialLaw`, `EPSDRollingResistanceLaw`, `ParallelDamageableBondContactLaw`,
  `ParhamiMcMeekingSinteringLaw`, `CoreShellMeltingContactLaw`, implicit log-gap lubrication,
  Young–Laplace capillary suction and drying, Crank–Nicolson CFD–DEM drag/heat/species transfer,
  unimodular `flip_periodic_cell`, `Peri3dStressControllerPlan`, `AlphaShapeMembraneConfinementPlan`,
  differentiable Laguerre pore finite volume (`PFVTopologyPlan`, `PFVFlowPlan`), and
  overlapping multiscale `ArlequinDEMFEMCouplingPlan`, `GranularMaserPlan`, and `WedgePeriodicBoundaryPlan`.
- **Coarse-graining & exascale primitives:** closed-form Irving–Kirkwood coarse-graining and
  Kruyt 6×6 Voigt analytical micromechanical tangents, `int64` `QuantizedVoxelCoordinatePlan`,
  256-family `ParticleFamilyPlan`, `AuxiliaryContactWildcardState`, `PredictiveVerletHorizonPlan`,
  and `HGridOptimizer` / `optimize_hgrid_levels`.
