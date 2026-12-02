# Advanced compressible multiphysics

This guide covers the post-transport-unification capabilities whose implementation state
is recorded in `docs/data/multiphysics_capabilities.json`. An implementation is not a
qualification claim: every capability retains an explicit `implemented`, `experimental`,
`qualified`, or `unsupported` status.

## Accepted transport evidence

`BalanceLawTransportAdvance.accepted_integrals` owns the actual accepted transport
integrals. Ordinary finite-volume adapters expose their conservative face-flux ledger.
Constrained MHD exposes `ConstrainedMHDAcceptedIntegralLedger`, containing stage-weighted
integrated face fluxes, edge electromotive circulation, cell-content change, and magnetic
face-flux change. Rejected steps contain exactly zero accepted integrals.

`AbstractPreparedAcceptedStepCoupling` runs only after both source halves and transport
have produced a provisional accepted state. Its complete update remains transactional.
`ConservativeGravityEnergyCoupling` uses this hook to account for the change in discrete
gravitational potential energy.

## Dimension-generic constrained MHD

`ConstrainedMagneticStateLayout` defines state ownership:

- one dimension: normal magnetic flux is cochain-owned; two transverse components are
  cell-owned;
- 2.5 dimensions: in-plane normal magnetic flux is cochain-owned; the out-of-plane
  component is cell-owned;
- three dimensions: all magnetic components are face-flux cochains.

`StructuredCochainBridge.pack_normal_flux` and `unpack_normal_flux` provide one
orientation-safe interface in all three dimensions. Two-dimensional Faraday evolution
uses a degree-zero electromotive cochain; three-dimensional evolution uses degree-one
edge circulation.

## Reconstruction and UCT

`MHDPrimitiveReconstructionPlan` supports piecewise constant, PLM, WENO-Z, TENO, and
MP5 primitive reconstruction. The face-normal magnetic field is injected from the
cochain after reconstruction and before conservative conversion.

`HLLUCTElectromotivePlan` adds multidimensional upwind magnetic-jump dissipation to the
flux-CT reference. `MHDCTUPredictorPlan` supplies a coupled half-step cell/cochain
predictor. Characteristic reconstruction is represented by
`MHDCharacteristicReconstructionPlan` and requires a qualified face-local eigensystem.

## Physical boundaries and robustness

`ConstrainedMHDBoundarySet` combines cell traces with magnetic and electromotive boundary
semantics. Initial policies cover conducting slip walls, controlled outflow, and
prescribed inflow. Boundary normal magnetic flux remains authoritative.

`LocalMHDPositivityPlan` computes cell-local convex factors against an admissible
low-order state. `DualEnergyMHDPlan` retains material internal-energy and entropy evidence
for magnetically or kinetically dominated states. Their support remains experimental
until local edge-factor and boundary-crossing cases graduate.

## Source physics

`NewtonianSelfGravityPlan` accepts periodic, homogeneous Dirichlet, homogeneous Neumann,
and mixed transform boundaries. Nullspace projection is used only for periodic/all-Neumann
operators. `ConservativeGravityEnergyCoupling` accounts for gas plus gravitational energy
in an accepted transaction.

`TabulatedCoolingCurve` exposes an exact cumulative inverse-cooling coordinate for its
piecewise power-law table. `RadiativeCoolingProcessPlan(integration="exact")` uses that
coordinate; constant heating remains on the implicit signed-source route.

`ModalOUForcingPlan` accepts a geometry-neutral `ModalForcingBasis` and exact
`OrnsteinUhlenbeckRealization`. `BalanceLawCompositionPlan((n1, n2, ...))`
declares subcycle counts only. Each prepared process owns its finite update, including
any explicit, exact, implicit, or stochastic method chosen in its process plan.
There is no outer method dispatch or `integration_modes` argument.

`PreparedChemicalMechanism` and `ThermochemistryProcessPlan` advect and react
species through `HomogeneousMixtureEulerSystem`, certify element and charge
invariants, and preserve full chemical energy through shared homogeneous
thermodynamics. `GrayLinearRadiationDiffusionPlan` provides linear gray diffusion
plus frozen-equilibrium local radiation-matter exchange.
`MultigroupM1RadiationSystem` supplies hyperbolic moment transport with explicit
realizability checks.

## Non-ideal, AMR, mapped, and unstructured MHD

`NonIdealMHDPlan` builds resistive, Hall, and ambipolar edge electromotive corrections;
every magnetic update remains a cochain exterior derivative. Magnetic dissipation is
returned to material energy.

`DivergenceFreeMagneticTransferPlan`, `ElectromotiveForceRegister`, and
`ConstrainedMHDAMRSynchronizationPlan` provide nested-grid transfer and reflux-curl
operations.

`MappedALEConstrainedTransportPlan` integrates magnetic flux through physical face-area
vectors and electric plus mesh-motion circulation along physical edges.
`GLMIdealMHDSystem` is the cell-centered unstructured route; it does not inherit CT
claims. `UnstructuredConstrainedTransportPlan` supplies topology-exact Faraday evolution
when a compatible cochain complex is available.

## Cosmology, inference, and learned closures

`phydrax.applications.cosmology` provides a parameter-differentiable FLRW background
with radiation, matter, signed spatial curvature, and CPL dark energy. Fixed quadrature
supplies radial/transverse comoving distance, angular/luminosity distance, volume, and
finite-epoch time integrals. Native first/second Lagrangian growth remains an explicitly
flat, smooth-dark-energy, matter-era Newtonian approximation.

Cosmology products separate canonical physical state, dependency projections,
content identity, producer lineage, and independent derivative capabilities. Each
product provenance carries a `phydrax.DerivativeContract`: upstream physical
parameters, stored table values, query coordinates, and local model parameters are
the `PHYSICAL_PARAMETER`, `STORED_VALUES`, `INPUT`, and `MODEL_PARAMETER` surfaces,
and a contract without supported surfaces is constant. Combined products `meet`
their parents' contracts, so a local model parameter stays differentiable when a
constant external parent is combined with it. Smooth regularity records a
higher-order claim; an undeclared regularity claims first-order derivatives only.
Immutable artifacts carry build, license, resource, parent, completion, and failure
evidence.
`CoordinateLayout`, `LinearObservationPlan`, `PrecisionCovarianceAction`, and
`CorrelatedGaussianPlan` provide one ordered theory→window→covariance→likelihood path
for survey and CMB products.

Flat Limber convergence kernels evaluate the lensing efficiency as
`A_i - r_i B_i`, with exclusive reverse cumulative sums of the weighted source
density and weighted density divided by safe source radius. This uses linear
radial workspace rather than a radial-by-radial separation matrix. Quadrature,
zero-radius handling, tracer calibration, spectrum layout, and plan identity
remain unchanged.

Precision transfer products use concrete `ClassLinearTheoryBackend` and
`CambLinearTheoryBackend` wrappers around user-installed, manifest-pinned isolated
executables. Cross-process requests serialize the complete dimensional scale and its
content ID; result artifacts return the same self-describing scale payload, which is
reconstructed and verified before any product is built. Their atomic cache keys include
the physical request, binary digest, and resource policy; cached and fresh products
share content identity. The bounded native fixed-hierarchy Einstein--Boltzmann/CMB
solver returns canonical reference products, but precision CLASS/CAMB parity remains
intentionally unclaimed.

Bounded native closures include fixed-quadrature one-loop EdS SPT, a locked
Tinker08/Tinker10/Duffy08 200m halo triplet, a matter halo model, immutable halo
catalogs, Zheng07 expectation HOD, a release-locked DESI DR1 LRG full-shape Gaussian
likelihood, a six-species primordial H/He chemistry/cooling source solve, relic/BBN/
recombination histories, halo/nonlinear composition, lensing planes, light cones, and
baryonic-feedback reference products. Each retains model/domain/artifact evidence
rather than acting as an automatic fallback.

`LocalCurvatureValidityPlan` quantifies local-flat geometry indicators without
relaxing the explicit flat-torus guards. `PeriodicEwaldForcePlan` keeps the
finite-shell direct real-space authority and offers an explicit
capacity-evidenced screened-radius realization over the same declared image
set. `MeshMatchedNearFieldGate` approves a correction only when error and
pair-capacity budgets pass. Snapshot and distributed-PM classes remain
interop/feasibility contracts, not production distributed TreePM.

CMB instrument closure uses supplied immutable harmonic synthesis factors, explicit
HEALPix/IAU products, beam/pointing/white-noise TOD, per-pixel matrix-free normal
equations, rank evidence, and bandpower handoff. It does not hide an experiment
pipeline, foreground model, calibrated survey product, or precision theory provider.

Particles use comoving position `x` and canonical momentum `p = m a^2 dx/dt`.
`ParticleMeshGravityPlan.acceleration` solves the rescaled potential `psi = a Phi` from
comoving density, `nabla_x^2 psi = 4 pi G (rho_com - mean(rho_com))`. Periodic LPT,
KDK, collisionless PM, and gas-particle gravity reject nonzero spatial curvature.

`PeriodicFourierShellPlan` supplies one prepared periodic rFFT geometry for isotropic
auto-power, cross-power, and phase-sensitive field discrepancy. It records rectangular
box lengths, continuum FFT normalization, Hermitian multiplicities, weighted mode
counts, DC/Nyquist/final-edge policy, empty-shell validity, and optional explicit
mode-transfer corrections. `MatterPowerEstimate` is the one-epoch measured product;
compatible estimates stack into the existing multi-epoch `MatterPowerTable`.

`SpectralFieldDiscrepancyPlan` reports shell-resolved `|delta_k-left -
delta_k-right|^2/V`, total discrepancy, and Parseval evidence; it is not a difference
of power spectra. `ParticleFieldRealizationPlan` composes the existing prepared
particle-grid splat, field observation covariance, periodic position parameterization,
and native optimization/sensitivity APIs. It owns no assignment, PM, or optimizer
implementation and declares piecewise geometry derivatives at route and periodic seams.

Maximal native profiles are isolated behind explicit names rather than enabling broad
flags on these foundations. `RestrictedScalarTransferPlan` evolves a fixed scalar
hierarchy from an immutable operator/source table; native thermodynamics, approximation
phases, spherical-Bessel kernels, line-of-sight projection, and `ParityProfile` evidence
bound the claim to its declared flat scalar profile. `S3ManifoldPlan` provides global
closed-manifold geodesics, tangent KDK, supplied hyperspherical basis assets, diagonal
Laplace--Beltrami Poisson, and measure-aware particle transfer without weakening any
flat-plan guard.

`ParticleOctreePlan3D` prepares the canonical particle state consumed by
isolated Barnes--Hut and Cartesian FMM. Cartesian FMM uses compact Morton
planes, high-order scale-normalized translations, exact near completion, and
may provide the TreePM short-range erfc/Gaussian complement when its split
scale and cutoff match `TreePMSplitPolicy`. Barnes--Hut remains an independent
short-range realization. Neither path materializes the complete finest-level
lattice. Both expose topology, traversal, capacity, and approximation
evidence; TreePM mesh-complement calibration remains authoritative.

`CosmologicalPopulationPlan` owns dynamic star/BH slots and replayable event
ledgers; stochastic star formation and thermal feedback exchange mass, momentum,
energy, and reservoirs conservatively. Native FoF, direct unbinding, M200m
properties, density-peak candidates, and core-overlap merger matching remain
configuration-space, fixed-capacity, discrete products. `BlockAMREpochPlan`
combines native block topology transitions, ratio-two cell transfer/reflux,
composite gravity, stable-ID particle routing, and atomic epoch commit.

Periodic wave dark matter uses a separate `TensorSpectralDiscretization` and a
mean-zero modal Poisson action. `WaveDarkMatterPlan` prepares fixed-grid
Schrödinger--Poisson Strang evolution with phase, norm, energy, Poisson, zero-mode,
dealiasing, and de Broglie-resolution evidence. It does not route through finite-volume
self-gravity or claim particles, gas, AMR, distributed FFT, contact self-interaction,
or QCD axion strings/domain walls.

Rare elastic SIDM composes the existing PM/KDK interval with symmetric stochastic
collision half-steps. Physical time, peculiar velocity, comoving-to-physical kernel
density, stable pair identity, endpoint-disjoint events, per-particle probability, and
Knudsen validity are explicit. Species-resolved exotic energy deposition, longitudinal
halo lineage, and exact-grid external matter-power products remain separate products;
lossy projection and external-format conversions carry normal `AdapterReport` and
artifact evidence.

Terrestrial and solar scattering live in `phydrax.applications.dark_matter`, where
manifest-qualified radial profiles and elastic rates compose the generic marked-jump
solver with existing deterministic guards. Weighted surface crossings retain both flux
and induced density measures. See
[Dark-matter simulation](guides_dark_matter_simulation.md).

Production dark-matter profiles extend these bounded kernels without merging their
states. Correlated component transfers seed wave, particle and gas states from one
primordial realization. `SharedPeriodicGravityPlan` assembles one comoving density,
subtracts one mean, solves one potential and applies component-specific endpoint
actions. `PeriodicWaveProductionMethod`, `RareSIDMProductionMethod`, typed output
bundles and exact restart contracts compose the generic production runtime.

The wave-AMR family uses a volume-paired self-adjoint complex operator, one
hierarchy-wide Cayley solve and one composite Poisson solve. Adaptive topology changes
only at accepted boundaries and reports probability/current/phase/winding transfer
defects. Generalized SIDM uses explicit microscopic species, differential kernels,
weighted packet lineage, small-angle drag--diffusion, a separate spherical gravothermal
profile and reversible inelastic reactions with radiation accounting. None of these
profiles automatically changes representation or inherits another profile's scientific
promotion. See the [production guide](guides_dark_matter_production.md),
[wave-AMR guide](guides_wave_dark_matter_amr.md), and
[SIDM regimes](guides_sidm_regimes.md).

`SurveyCoordinate`, explicit theory products, response/covariance likelihood plans, and
three concrete slice manifests demonstrate capability composition without a survey god
object or runtime plugin registry. Every maximal path reports capacity, topology,
parity, or approximation evidence; distributed particle layout is an ownership contract,
not an undeclared communication implementation.

Cross-domain reconciliation moves reusable mechanics out of applications:
`DimensionalScaleContract` owns exact `UnitDefinition` length, mass, and time fields,
their derived units, and physical/comoving/code coordinate identity. SI scales share
the explicit SI reference system. `CODE_COSMOLOGY_SCALE` instead uses a distinct
cosmology-code reference system, so it cannot be converted to SI without an explicit
calibration rather than a label or floating conversion factor. `phydrax.artifacts` owns
checksummed artifacts and derivative capabilities; `phydrax.observation` owns labeled
products, linear responses, covariance actions, and Gaussian likelihoods; core solver
gravity owns direct kernels, sparse runtime Morton octrees, Barnes--Hut, Cartesian FMM,
periodic Ewald, and TreePM; core AMR owns ratio-two prolong/restrict/reflux; core KDK
owns coefficient-driven proposal/completion; and core events own fixed-capacity replay
statuses. Core discretization owns canonical Morton addressing, sparse point
hierarchies, sparse voxel fields, and balanced dyadic cell topology; core finite volume
lowers accepted dyadic leaves to conservative explicit coarse/fine face routes.
Cosmology retains scale-factor, canonical, periodic, and manifold semantics, while
astrodynamics retains physical velocity, epoch, frame, encounter, and mission
semantics.

`WhitenedFieldInferencePlan`, `ParticleMarginalLikelihoodPlan`, and
`SimulationSensitivityReport` compose existing inference substrates with field-valued
multiphysics simulations. `StructurePreservingFaceClosurePlan` and
`ConstrainedMHDClosurePlan` provide dissipative face corrections, edge-EMF corrections,
and explicit OOD fallback.

## Astrodynamics and astrophysical observations

`phydrax.applications.astrodynamics` binds scale, two-part epoch, and frame identity to
Cartesian states while keeping numerical solver time relative and dense. Universal
Kepler, modified-equinoctial conversion, Lambert branches, native force composition,
tabulated ephemerides, orbital events, direct and nearly-Keplerian N-body dynamics,
CR3BP, rigid-spacecraft loads, and measurement Jacobians delegate general integration,
geometry, particles, roots, and control to their existing owners.

`phydrax.applications.astrophysics` projects those states into an observer frame and
composes polynomial limb-darkened occultation with immutable photon-counting
bandpasses. Binned, image, frequency, ray-transfer, and complex-field response objects
are concrete array operators. Existing likelihood, state-space, posterior, and
native MCMC contracts remain the only inference boundary.

Contacts, transfer-branch selection, event brackets, collisions, classical-element
singularities, provider loading, and capacity changes are discrete or singular
boundaries. Smooth fixed branches retain ordinary JAX derivatives; every other path
must be judged through its explicit validity/status evidence.

## Differentiability boundary

Gradients are exact for the realized discrete program. Temporal nodes, topology epochs,
process subcycles, stochastic paths, limiter regions, Riemann branches, and fallback
activation remain explicit discrete evidence. Exact stochastic marginalization requires
particle or pseudo-marginal methods; conditioning on one path is not marginalization.
