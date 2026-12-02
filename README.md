<h1 align='center'>Phydrax</h1>

## Getting started

Phydrax is a scientific machine learning toolkit for PDEs, constraints,
domain-aware models, stochastic inference, differential equations, and control,
built on [JAX](https://github.com/jax-ml/jax) +
[Equinox](https://github.com/patrick-kidger/equinox). Its components expose
physical axes, masks, validity/status, stable identifiers, and numerical
provenance rather than hiding those distinctions behind one solver interface.

Host-side execution events use the default-silent
[structured logging substrate](docs/guides_logging.md). Logs correlate with
diagnostics, lifecycle evidence, audit records, scalar metrics, and explicit
runtime snapshots without replacing them.

Native [MACE execution](docs/guides_mace_execution.md) composes bounded streamed
relations, general real O(3) coupling, sparse symmetric products, multi-image
periodic graphs, and conservative energy/force/stress derivatives. Exact and
tabulated inference have distinct scientific identities. Training, durable
model/state restart, owner-local feature halos, ASE/i-PI, and frozen native-JAX
IREE export share the [atomistic runtime](docs/guides_atomistic.md).
Support profiles remain unreleased candidates: CPU kernel interpretation is not
GPU performance evidence, simulated/forced-device ownership is not multi-host
qualification, and provider code licenses do not grant checkpoint rights.

Differentially private learning uses the research-only
[`phydrax.privacy`](docs/guides_privacy.md) control plane: explicit privacy
units and adjacency, Google DP Accounting event composition, provider-coupled
JAX clipping/sampling/noise, restricted continuation checkpoints, public-safe
certificates, and release-root ledgers. The current JAX PRNG profile is not
authorized for public release.

Weather/climate research routes now include
[reduced climate scenarios](docs/guides_reduced_climate.md),
[dry atmospheric columns/slices](docs/guides_dry_atmosphere.md),
[moist thermodynamics](docs/guides_moist_thermodynamics.md),
[grey radiative transfer](docs/guides_column_radiation.md),
[interactive moist columns and wet surfaces](docs/guides_interactive_moist_column.md),
and a [global hydrostatic spectral reference](docs/guides_global_atmosphere.md).
They share [physical/time bindings](docs/guides_geophysical_contracts.md),
[budgeted ocean coupling](docs/guides_coupled_climate.md),
[data](docs/guides_geophysical_data.md),
[operator forecasts](docs/guides_geophysical_learning.md),
[conservative learned fluxes](docs/guides_geophysical_flux_closure.md),
[physical inference and intervention design](docs/guides_column_inference.md), and
[observation](docs/guides_geophysical_assimilation.md) adapters—not a universal
model state or stepper. These reference routes do not imply calibrated climate
projections or operational weather-forecast skill.

Solid-Earth and subsurface routes include truthful finite/contact/point/2.5D
electrical models, gravity and magnetics, acoustic/elastic imaging, conductive
electromagnetics, porous/reactive flow, poromechanics, fault/geodynamic workflows,
and planetary radial extensions. They share explicit coordinate/time/data,
observation/UQ, distributed-operator, restart/resource, and governed-reference
contracts. See the [native geophysics](docs/guides_geophysics.md),
[porous-media](docs/guides_porous_media.md), and
[geospatial interchange](docs/guides_geospatial_interchange.md) guides for exact
capabilities and non-claims.

## Unifying view: minimize functionals over domains

Phydrax organizes PDE/physics learning around a single pattern:

1) choose a domain (and components like interior/boundary/slices),  
2) define fields as functions on that domain,  
3) build composable operators of domain functions,  
4) build scalar objectives (functionals) as integrals/means of residuals over components,  
5) minimize the resulting functional.

Conceptually, the optimized functional has the form

$$
\mathcal J[u] = \sum_i \ell_i[u] + \sum_j \mathcal F_j[u] + \sum_k r_k(\theta),
$$

where $\ell_i$ are residual/data constraint penalties, $\mathcal F_j$ are raw scalar
functionals such as signed energies, and $r_k$ are model-level losses.

## Core objects (mental model)

Most workflows are composing a few primitives:

- **Domain**: a labeled product space $\Omega=\Omega_x\times\Omega_t\times\cdots$.
- **Geometry**: analytic, swept, simplicial, B-Rep, CSG, and reconstructed sources
  compile to one JAX kernel/state contract with explicit capabilities, field
  certificates, runtime validity, boundary atlases, topology identities, and design
  parameters. Dense implicit-surface discovery, normal-gauge fixed-anchor projection,
  and evidence-bearing FE mesh motion keep connectivity static while coordinates vary.
  [Native CAD and meshing](docs/guides_native_cad.md) use Phydrax's Meshcore
  companion for supported source-to-mesh routes. STEP and supported mesh file
  formats are interchange, not alternate meshing engines. Unsupported requests
  are refused rather than sent to an external fallback.
- **Measurement, imaging, and rendering**: governed external quantities retain
  sample support, units, validity, uncertainty, acquisition and derivation
  lineage. Generic image planes and cameras, strict medical images,
  path-integrated Schlieren/BOS, LiDAR ranges and point products, Gaussian point
  images, and exact dynamic-surface field rendering share compatible observed
  and predicted quantity contracts.
  Multimodal collections add calibrated clocks and frame timelines. Graded-index
  and coherent-wave Schlieren, CT projection/reconstruction, MRI k-space,
  time-resolved LiDAR, E57/ROS admission, radar, and sonar remain explicit
  measurement-space methods rather than being flattened into generic arrays.
- **Causal inference**: role-free observations, study assignment, target laws,
  intervention contrasts, assumptions, and causal structures remain separate.
  Native identification certificates gate exact finite or cross-fitted
  g-computation/IPW/AIPW estimators; SCM mechanisms support immutable
  interventions and abductive counterfactuals; PC-Stable, conservative FCI, and
  bounded GES retain equivalence-class evidence. See the
  [causal inference guide](docs/guides_causal_inference.md).
- **Exterior calculus**: explicit degree, twist, and proxy identity; one exterior-algebra
  kernel shared by chart and domain-function forms; paired Hilbert complexes, metric
  Hodges, commuting maps, and Hodge decomposition. Cell, finite-element, spline,
  Fourier, spherical, and AMR realizations reuse their native owners. Prepared Whitney
  chain queries preserve charge continuity and gather/deposit duality; form-aware PDE
  lowering retains scientific types, boundary conditions, native status, and evidence.
  See the [exterior-calculus guide](docs/guides_exterior_calculus.md).
- **Discretization and solver substrates**: tensor supports, local finite
  differences, modal transforms/spectra, cochains, finite elements, finite
  volumes, lattice-Boltzmann flow, material-particle supports, conservative SPH,
  measure-aware particle-grid splatting, compatible electrostatic and
  electromagnetic particle-in-cell dynamics, runtime charge/collision/ionization
  microphysics, reduced and unstructured Maxwell coupling, semi-implicit particle
  response, fixed-population and dynamically reseeded free-surface/multiphase
  FLIP, ghost-fluid capillarity, moving solids, variational viscosity, WENO
  fluxes, and native fixed-capacity block AMR with host-compiled topology
  epochs, conservative field transition, cell-centred FillPatch, N-level
  scheduling, composite scalar diffusion, exact-partition routes, and portable
  lifecycle output. The production extension adds canonical variable-patch
  buckets and resource preflight, high-order mapped metrics, nonconforming
  mortar geometry and conservative fluxes, exact piecewise-linear two- and
  three-dimensional multivalued cut components, certified adaptive implicit
  sampling, polyhedral inviscid/viscous execution, component-aware stabilization
  and diffusion, localized moving swept-volume transactions, compatible
  cut-complex cochains, commuting topology transfer and CT synchronization,
  executable signature caching, process-local execution-group sharding, explicit
  derivative modes, and topology-reconstructing restart/output. Unbounded device
  shapes, nonmanifold geometry without declared CSG resolution, and ordinary
  gradients of hard integer topology remain refused.
  Collision surfaces, deterministic/cached contact epochs,
  conservative and roundoff-certified trajectory bounds, smooth
  barrier/adhesive/friction closure, hard cone impact, mortar/Nitsche and
  hydroelastic/rough contact, multiphysics interface transport, field spaces,
  measures, transfers, fixed-temporal differentiable replay, typed transactional
  partitioned coupling, fixed-grid waveform exchange, transactional
  gravity/cooling/stochastic source processes, compatible constrained MHD,
  temporal/stochastic composition, and auditable plan/preparation identities.
- **Isogeometric analysis**: the allow-listed `iga.tensor` R1 foundation
  covers regular untrimmed full-dimensional 1D/2D/3D tensor-product maps,
  anisotropic and independent geometry/field grids, direct-tensor and extracted
  Bernstein realizations, common integration overlays, self-periodic traces,
  conservative refinement transfer, scalar/vector/mixed H1 forms, linear
  elasticity and generalized eigenspaces, differentiable numeric refresh, and
  immutable native restart evidence. Exact supported combinations are listed in
  the support matrix; unlisted tuples fail closed.
- **Virtual elements**: enhanced conforming degree-one-through-three polygonal
  functional spaces expose certified H1/L2 projectors, explicit stabilization,
  matrix-free/sparse realization, trace constraints, heat/eigen reuse, and
  fixed-topology differentiable geometry.
- **Numerical interoperability**: revision-bound interface bindings, prepared
  field queries and side actions with exact coordinate duals, and spatial coupled
  problems assembled from native finite-element, spectral-element, explicit
  polygon, isogeometric, virtual-element, 2-D Galerkin boundary-element, 3-D
  FEM–BEM, and reduced-order owners through matching, mortar, Nitsche,
  conservative-flux, lumped-port, field-transfer, and boundary-integral laws.
  Solutions are certified on the original equations and interface defects;
  implicit parameter derivatives, observation bindings, transient DAE lowering,
  exact condensation, coupled transitions for control and filtering, lifecycle
  rebind transactions, FMI host coupling, and bounded lane worksets reuse the
  existing owners. Unsupported combinations are refused and listed as explicit
  nonclaims.
- **Discrete structural form-finding**: sparse pin-jointed force-density
  equilibrium supports coordinate and general affine restraints, tension,
  compression, mixed signs, prepared linear/nonlinear refresh, weighted
  preconditioning, fixed, self-weight, traction, pressure, and pneumatic loads,
  batched cases, graph-level evidence, pure design observables, constrained
  force/support/load optimization, mechanism/self-stress analysis, constitutive
  tangent stability, and continuation with physical residual, reaction, status,
  load-component, and provenance evidence.
- **Member-network structural verification**: constitutive stress-free lengths,
  exact cable unilateral sets, corotational frames, discrete rods, hinge bending,
  local/global buckling, nonlinear continuation, prestress realizability,
  construction-stage replay, physical section catalogs, sizing, and explicit
  certified/failed/incomplete evidence build on force-density geometry without
  relabeling form-finding as structural safety.
- **Advanced structural evidence**: extensible catenaries, contact and friction,
  generalized DOFs, auditable section orientations, semirigid joints, warping
  beams, fiber plasticity, GBT/finite-strip local buckling, collapse and dynamics,
  exact construction-order search, standards clauses, reliability, calibration,
  evidence acquisition, and immutable digital-twin ancestry extend member-network
  mechanics without erasing model fidelity or applicability.
- **Native rigid and soft robotics**: explicit-root, descriptor-relative bounded
  URDF adaptation; COM-centred fixed-base articulation; complete atomic plant,
  codec, checkpoint, and replay contracts; spatial native and PCS/GVS reduced
  rods; tendon and advanced actuator evaluators; continuum tasks, observations,
  calibration, co-design, and control; capsule history/CCD and atomic reduced-rod
  contact; floating and fixed-topology rigid–soft plants; fixed-mesh FEM and
  fixed-topology MPM profiles; and a capability-gated complete-state MJX plant.
  Every claim is limited to its declared capability tuple and runtime evidence.
  See the [native robotics guide](docs/guides_robotics.md), [soft robotics
  guide](docs/guides_soft_robotics.md), [robotics API](docs/api/applications/robotics.md),
  and [soft robotics API](docs/api/applications/soft_robotics.md).
- **Skeletal-muscle platform**: source-pinned mean-rate and stochastic motor units,
  macroscopic fatigue/recovery, explicit force calibration, complete Shorten
  fast-twitch cellular kinetics, structured moving-geometry one-dimensional fibers
  and sparse motor territories, De Groote--Fregly compliant musculotendon dynamics,
  body-attached routes and three-dimensional lateral-cylinder wrapping, GASAM,
  prescribed-stress Heidlauf--Röhrle, and pinned idealized Almonacid
  muscle--aponeurosis continuum routes, physical fiber-current and idealized
  cylindrical surface-EMG observations, feline spindle proprioception,
  phenomenological energetics, conservative retained-heat scalar Pennes fields,
  multimodal UQ, causal surrogate replay, immutable external-model descriptors, and
  homogeneous execution worksets preserve one force owner, explicit units,
  branch-local derivatives, and transactional rollback. Anatomical/full-MTA tendon
  continuum, non-isometric cellular feedback, GTO, anatomical/intramuscular EMG,
  cap/rim contact, higher thermal fidelities, and real multi-device execution retain
  their separate source/data/hardware gates; no surrogate is substituted. See the
  [skeletal-muscle guide](docs/guides_skeletal_muscle.md) and
  [skeletal-muscle API](docs/api/applications/skeletal_muscle.md).
- **Atomistic learning, force fields, and sampling**: scale-identified structures,
  interaction-site coordinate maps, stable-ID topology, classical/learned/many-body
  energy programs, polarization, dense/cell/Verlet and distributed execution,
  constrained NVE/NVT/NPT and quantum-nuclear methods, resumable trajectories,
  external-tool interoperability, enhanced sampling, free energy, committee
  uncertainty, replay, checkpoints, diagnostics, and provenance share explicit plans.
- **Polymer physics across representations**: explicit material recipes lower to
  stable-ID atomistic topology and transactional network reactions; FENE–WCA
  particles, live chromatin coupling, Brownian/GLE dynamics, scattering and
  Green–Kubo evidence compose with native PRISM liquid structure and periodic
  linear/branched SCFT, continuation, implicit sensitivities, variable cells,
  symmetry, and bounded real/complex FTS. Contour, site-mixture, recipe,
  reaction, and realized-topology semantics remain separate.
- **Reacting-flow closure**: governed transport-property providers, constrained
  chemical equilibrium, equilibrium jumps, conservation-projected CEMA, conservative
  all-species low-Mach SDC/projection, synchronized AMR chemistry, extensive ALE
  remap, exact-work ignition, accepted chemistry scheduling, and learned
  reaction-extents with visible exact fallback remain separate candidate profiles.
  See the [reacting-flow guide](docs/guides_reacting_flow.md).
- **Radiation transport**: governed photon and charged-particle material tables,
  voxel delta-tracking KERMA, diagnostic source/detector experiments, slab
  multigroup S_n, condensed charged histories, hybrid IMC/DDMC, correlated-k,
  and polarized sensor composition retain solver-specific state and evidence.
  See the [radiation-transport guide](docs/guides_radiation_transport.md).
- **Superconductivity across scales**: existing BdG/Chern physics composes with
  planar London/Pearl, local-U(1) GL/TDGL, equilibrium Riccati quasiclassics,
  retarded spectroscopy, one-dimensional cable/quench/protection, and explicit
  cross-fidelity evidence. No rung is substituted for another. See the
  [superconductivity guide](docs/guides_superconductivity.md).
- **Condensed-matter evidence composition**: canonical periodic families and
  H/S pencils, spectra/topology, lattice/phonon/QHA/RTA, Green/DMFT/continuation,
  fixed quantum sectors and response, spectroscopy, magnetism/superconductivity,
  magnetic resonance, semiconductor, and soft matter retain their existing owners
  or application-leaf evidence declarations; bounded frontier verticals remain a
  separate candidate inventory. Immutable numeric archives require matching
  caller-prepared structure and exact source/profile/unit provenance. A derived
  baseline ledger and leakage-controlled campaign inventory are not an umbrella
  capability or release; only the global signed release index
  can establish every exact dependency. See the
  [production-evidence guide](docs/guides_condensed_matter_production_evidence.md).
- **Experimental velocimetry**: mask-aware multipass PIV, calibrated
  multi-camera particle reconstruction and tracking, residual-image Lagrangian
  refinement, deterministic synthetic qualification, and optional learned dense
  displacement preserve image/physical coordinate frames, raw validity,
  uncertainty, capacity, and provenance.
- **Computational topology**: compact active subcomplexes, exact field-qualified
  homology, rational Betti dimensions, validated filtrations, persistent homology,
  fixed-capacity diagrams, and independently verified topology–Hodge evidence over
  canonical discretization complexes.
- **High-frequency wave propagation, RF sensing, SAR, and ISAC**: bounded `while_loop`
  and Layer-0 native BVH ray queries, manifold/coplanar wave-mesh conditioning,
  wedge extraction, 64-bit octahedral Morton spatial surface hashing, deterministic
  path discovery and implicit-Fermat refinement, coherent polarized electromagnetic
  ray tracing (ITU-R P.2040/P.833 dispersive materials, thin-slab Fresnel, UTD
  wedge diffraction, Duffy/Gordon physical optics, programmable metasurfaces bridged
  from Fourier-modal RCWA, antenna arrays bridged from Maxwell far fields, radio
  maps, and ray-bulk Bayesian calibration), scalar acoustic ray tracing, error-free
  carrier-phase arithmetic, complex spectral/RKHS/OFDM/RBLW–OAS shrinkage DSP,
  seven differentiable radar waveform families, ordered eight-stage RF front-end
  chains, zero-host-sync device-sparse CFAR/STAP/DOA/DBSCAN, two-leg Taylor and
  NUFFT-accelerated PFA/range-migration SAR with PGA autofocus, LLR-space parity /
  QC-LDPC / Polar / trellis / expectation-propagation inference, contiguous-interval
  and dynamic orthogonality resource allocation, alpha-fair and WMMSE optimization,
  urban GIS / OpenUSD RF / Mitsuba XML / Parquet / CPHD / SigMF interchange,
  navmesh-free BVH RRT mobility, nonlinear bound ocean waves, port-negotiated
  five-tier compiled GPU pipelines, GPU-target IREE, and optional AST-based
  MLIR-TensorRT export. See the
  [wave-propagation guide](docs/guides_wave_propagation.md),
  [RF-sensing and SAR guide](docs/guides_rf_sensing_sar.md),
  [factor-graph coding and allocation guide](docs/guides_factor_graph_coding_allocation.md),
  [compiled GPU pipelines guide](docs/guides_compiled_gpu_pipelines.md), and
  [urban digital-twins guide](docs/guides_urban_digital_twins.md).
- **Component**: a subset like interior/boundary/initial slice where a term lives.
- **Metrix**: differentiable coordinate and Riemannian geometry—charts, tensor
  transformations, metrics, connections, curvature, embedded charts, and
  metric-aware stochastic operators.
- **DomainFunction**: a real- or complex-valued field $u:\Omega\to\mathbb{R}^m$
  or $\mathbb{C}^m$ with explicit label dependencies.
- **Operators**: maps $u\mapsto r$ such as differential, integral, mechanics,
  and quantum matrix operators.
- **Integration**: explicit targets define measures, plans define numerical
  realizations, and estimates carry method-valid diagnostics and provenance.
- **Sampling**: reference-space designs and fixed-kernel persistent Markov chains
  preserve explicit keys, chain/draw axes, transition evidence, and correlated-measure
  semantics when lowered into integration.
- **Differentiable signal processing**: explicit-axis windows and framing,
  finite convolution, causal FIR state, periodic Fourier and fixed wavelet
  transforms, and finite/streaming polyphase rate conversion preserve complex
  dtypes, JIT-static capacities, and gradients through samples, taps, and
  carried history. See the
  [guide](https://phydra-labs.github.io/phydrax/guides_signal_processing/)
  and [API](https://phydra-labs.github.io/phydrax/api/signal/).
- **Linear algebra**: paired array/PyTree/block spaces, composable dense,
  matrix-free, sparse, and block operators, explicit system/least-squares/
  minimum-norm contracts, reusable plans and factorizations, and portable
  status, diagnostics, and provenance.
- **Thermodynamic tensor renormalization**: fixed-rank dense TRG and HOTRG
  coarse-grain uniform square-lattice partition tensors through explicit
  plan/prepare/refresh lifecycles, native contraction and spectral substrates,
  terminal partition accounting, resource admission, and local truncation
  evidence without claiming a global error bound.
- **Empirical parameter geometry**: centered or uncentered weighted feature Gram
  actions compose with the same paired spaces, nullspaces, prepared linear solves,
  and diagnostics as every other matrix-free operator.
- **Optimal transport**: integration measures lower into balanced finite transport
  problems with explicit mass, ground geometry, stabilized Sinkhorn diagnostics,
  matrix-free plan actions, exact/sliced Wasserstein distances, and soft order.
- **Learned probability transport**: endpoint flow matching, deterministic continuous
  flows, scalar/matrix/state-dependent score diffusion, discrete Gaussian and
  categorical diffusion, exactness-labeled guidance, coefficient-space field/path
  laws, manifold/complex transport, and latent/graph/atomistic compositions reuse
  explicit measures, event coordinates, and differential-solver evidence.
- **Combinatorial optimization**: native exact finite, cardinality, assignment,
  and DAG path oracles preserve logical decisions, linear objective features,
  deterministic ties, independent certificates, JIT batching, and explicit
  blackbox surrogate pullbacks.
- **Interpolation**: reusable anisotropic Smolyak surrogates preserve labeled
  domains, array-valued outputs, and JAX differentiation.
- **Positive-definite kernels**: one covariance-safe PyTree algebra serves Gaussian
  processes, coresets, inducing-point selection, learned input transforms, and
  finite-feature inference.
- **Stochastic processes and inference**: reproducible processes and
  trajectories, state-space models, Gaussian factors and nonlinear moment
  transforms, continuous-discrete inference, finite-state and particle
  filtering/smoothing, structural components, BSDEs, and finite-rank spatial
  noise.
- **Differential-equation solvers**: deterministic, stochastic, delay/memory,
  rough, jump/hybrid, semidiscrete, differentiable-control, and probabilistic
  numerical integration.
- **Astrodynamics**: exact astronomical time routes, IERS Earth orientation,
  compiled frame graphs, pinned ephemerides and interchange, universal/analytical/
  DSST/IAS15 propagation, harmonic/environment/relativistic forces, bounded events
  and maneuvers, direct and hierarchical N-body gravity, coupled variable-mass
  spacecraft, tracking, variational dynamics, orbit determination, access,
  targeting, and conjunction products reuse the existing solver, geometry,
  particle, linear-algebra, nonlinear, control, state-space, and UQ owners.
- **Astrophysics and cosmology**: calibrated TAN/SIP imaging, surveys, scalar and
  polarized radiative transfer, waveform/QNM detectors, caller-asserted and explicitly
  unqualified aligned-spin NR polynomial-EIM mode surrogates, PSD-weighted waveform
  comparison, oblate occultation, microlensing, native
  relic/BBN/recombination/Einstein--Boltzmann evolution, nonlinear
  halo/lensing/light-cone products, and compact-object EOS/TOV models compose existing
  observation, interpolation, spin-spherical, likelihood, posterior, and native MCMC
  contracts. Dark matter now includes periodic and AMR wave evolution, mixed gravity,
  generalized SIDM, relativistic stress-energy PM and Einstein--Vlasov coupling,
  durable semantically unbounded reactions/showers/cascades, declared dark
  hadronization and bound states, Bose/Pauli and thermal-field-theory kinetics,
  coherent and off-shell transport, dark-radiation packet/moment/hierarchy
  propagation, full stress-energy backreaction, typed production restart,
  qualification, observables and inference. Every profile exposes explicit units,
  frame, regime, capacity, conservation, constraint, provenance and differentiation
  evidence without a universal dark-sector solver.
- **Black-hole closure**: exact charted Schwarzschild/Kerr geometry with snapshot-bound
  ADM exchange; stationary horizon thermodynamics; bounded aligned-binary remnant
  mass/spin fits; fixed-substep Schwarzschild Riccati/log-amplitude radial matching
  with independent ODE gates, complex QNMs requiring that radial qualification,
  native real-frequency scattering and computed greybody factors feeding
  exact-state-bound Hawking flux; GRHD plus periodic all-active
  GRMHD/CT; bounded GR rays with exact chart/path/snapshot-bound sampling, MNY96
  Stokes-I synchrotron with explicitly unqualified polarization/Faraday, invariant
  transfer and Jy interferometry; Z4c, coupled matter,
  distinct marginal/apparent, isolated/dynamical and Hamilton-evolved offline event
  horizons, corrected characteristic/BMS radiation, fixed-capacity block AMR, typed
  distributed restart, committed output/checkpoint receipts and resolver-evidenced
  production limits compose existing owners. Exact-profile technical evidence is not
  broad astrophysical validation or PNPL deployment authorization. See the
  [architecture guides](docs/guides_black_hole_geometry.md) and
  [source/rights ledger](docs/black_hole_sources.md).
- **Learned field evolution**: fixed physical measures project PDE rates onto
  selected model tangents, Diffrax evolves the resulting parameter ODE, and
  backward Diffrax characteristics feed optional time-slice field projection.
- **Electromagnetics**: compatible cochain Maxwell and a reciprocal-lattice
  Fourier-modal substrate cover general time-domain topology and periodic layered
  frequency-domain scattering, respectively, with full-tensor finite layers,
  field-certificate-aware geometry rasterization, boundary cascades, current
  planes, Brillouin-zone sources, and diffraction orders.
- **Optics**: fixed-shape geometric, sequential, paraxial, non-sequential,
  plane-wave, Gaussian-beamlet, atmospheric, nonlinear, radiative-transport,
  guided-mode, and stimulated-Brillouin models retain explicit approximation,
  topology, power, resource, differentiability, and provenance evidence.
- **Variational quantum dynamics and learning**: stable complex log amplitudes,
  connected discrete operators, validated finite symmetry sectors, persistent-chain
  local energies, damped SR, frozen R-hat/ESS diagnostics, portable exact-resume
  checkpoints, real/imaginary-time TDVP, parameterized local-map programs,
  exact Pauli-shift gradients, projected circuit features, and fidelity kernels
  reuse the sampling, integration, parameter-subspace, kernel, and ML contracts.
- **Finite lattice field theory**: cochain scalar actions, compact U(1),
  ordered matrix-gauge holonomy, U(N)/SU(N) Wilson actions, flat-torus and
  product-Haar HMC, exact finite Z2 Gauss sectors, and open Schwinger-chain
  local/MPO lowerings compose the existing topology, sampling, quantum, and
  tensor-network substrates without claiming a continuum or QCD limit.
- **Production and frontier QFT**: improved gauge updates, Wilson through
  overlap fermions, pseudofermion RHMC, distributed QCD contracts, gauge-aware
  Hamiltonian/tensor/circuit lowerings, DLR and diagrammatic EFT, Lorentz
  scattering and VEGAS events, open and semiclassical QED, variable-sector
  neural states, functional RG, complex-weight research, and explicit frontier
  theory modules preserve distinct measures, regulators, approximation axes,
  readiness levels, and abstention behavior.
- **HEP scientific closure**: authoritative ragged host events lower through
  explicit bounded packing into JAX execution; run conditions, luminosity/POT
  exposure, normalization, systematic correlations, governed statistics,
  columnar/framework interchange, reference and probabilistic jets,
  detector calibration/vertexing/particle flow, offline trigger/DAQ replay,
  collider theory/EFT, accelerator rings/wakes, heavy-ion/QCD transport,
  neutrino oscillations, flavor amplitudes/mixing, cosmological phase
  transitions, fixed-target/LLP acceptance, distributed workload snapshots,
  and preservation bundles preserve exact source authority, support, failure,
  derivative, and qualification evidence. See the
  [scientific closure](docs/guides_hep_scientific_closure.md),
  [production profiles](docs/guides_hep_production.md),
  [detector and calorimetry](docs/guides_detector_calorimetry.md),
  [accelerator](docs/guides_accelerator_beam_dynamics.md), and
  [finite-density QCD](docs/guides_qft_finite_density_qcd.md) guides.
- **Dynamical systems, identification, and chaos**: typed flows/maps and
  pathwise evolution, mask-safe trajectory data, DMD/EDMD, strong/discrete/
  integral/weak and implicit SINDy, PDE-FIND, periodic orbits, continuation,
  Floquet/Lyapunov/covariant analysis, recurrence and statistical chaos
  diagnostics, local derivative certification, explicit uncertainty aggregation,
  and finite-horizon NILSS/NILSAS shadowing.
- **Control and optimization**: typed finite-horizon problems, parameterized
  controls, sampled costs/constraints, linearization, frequency response,
  Lyapunov/Riccati equations, Gramians, LQR/iLQR, compiled QPs, multiple shooting,
  bounded initialization search, and receding-horizon MPC.
- **Nonlinear optimization**: typed scalar, residual, bound, nonlinear-constrained,
  state/design, stochastic, and continuation problems; matrix-free second-order,
  primal--dual, and moving-asymptote methods; fixed-mesh SIMP compliance design;
  implicit solution derivatives; continuation stability events; explicit status,
  diagnostics, certificates, and provenance.
- **Polynomial and algebraic geometry**: canonical sparse polynomial systems,
  exact multigrading and scaling symmetries, bounded isolated-root and witness
  evidence, quotient-algebra recovery, polynomial-image relations, moment/SOS
  compilation, and application-owned physical replay keep numerical discovery,
  completeness, exactness, and certification separate.
- **Sequence mixing**: `DiagonalStateSpaceMixer` is the input-independent
  continuous-time baseline; `SelectiveStateSpaceMixer` adds input-dependent
  step, injection, and readout maps while preserving exact irregular-time
  affine recurrence and serial/associative parity.
- **Deployment**: deterministic learned inference boundaries export to ONNX or
  checksummed, pickle-free StableHLO/IREE artifacts with explicit static ABI and
  native parity evidence.
- **Constraints**: scalar loss terms built from residuals on components.
- **Objectives**: raw scalar terms, including signed integral energies for Ritz minimization.
- **Model losses**: optional parameter-space penalties attached directly to models.
- **Parameter geometry**: `phx.nn.parameters` maps raw optimizer coordinates to
  constrained physical values, selects explicit model PyTree subspaces, and
  provides standard or rank-stabilized low-rank adaptation with base-bound
  artifacts and exact deployment merging.
- **FunctionalSolver**: sums constraints, raw objectives, and model losses into a differentiable scalar functional and runs optimization.

Optional (but central in many PDE problems):

- **Enforced constraints**: build an ansatz $\tilde u$ that satisfies boundary/initial conditions by construction,
  then train on the remaining terms.

## Core flow

If you are new to the library, the general recipe is:

1. Define a domain (space, time, or products of both).
2. Define functions on that domain.
3. Add constraints, raw objectives, and operators to construct a functional $\mathcal J$.
4. Train or evaluate with a solver.

Geometry construction lives in `phx.geometry`; `phx.domain.GeometryDomain` is the
thin labeled-domain adapter used by sampling, integration, and constraints. See the
[geometry substrate API](docs/api/geometry.md) and
[differentiable fixed-topology geometry guide](docs/guides_differentiable_geometry.md).

Numerical supports and finite field spaces live in `phx.discretization`, including
bounded, periodic, half-line, and real-line global tensor bases; rational Chebyshev
transforms and spectral resolution evidence; the allow-listed 1D/2D/3D
tensor-product isogeometric foundation; material-particle supports and conservative SPH;
and exact-sampling round-sphere spaces with native spherical harmonic transforms, Laplace--Beltrami
actions, area measures, and SFNO interoperability. See the
[discretization guide](docs/guides_discretization.md), the
[isogeometric-analysis guide](docs/guides_isogeometric_analysis.md), the
[`iga.tensor` support matrix](docs/guides_isogeometric_analysis_support.md), the
[particle-method guide](docs/guides_particle_methods.md), the
[particle-grid splatting guide](docs/guides_particle_splatting.md), the
[material-point-method guide](docs/guides_material_point_method.md), the
[MPM schedule/adaptivity guide](docs/guides_mpm_schedules.md), the
[MPM constitutive guide](docs/guides_mpm_constitutive_extensions.md), the
[MPM contact/field guide](docs/guides_mpm_contact_fields.md), the
[MPM domain guide](docs/guides_mpm_particle_domains.md), the
[MPM implicit guide](docs/guides_mpm_adaptive_implicit.md), the
[MPM fracture/sparse guide](docs/guides_mpm_fracture_sparse.md), the
[commercial MPM architecture guide](docs/guides_mpm_commercial_architecture.md), the
[commercial MPM transfer guide](docs/guides_mpm_commercial_transfers.md), the
[commercial MPM contact/implicit guide](docs/guides_mpm_commercial_contact_implicit.md), the
[commercial MPM geomechanics guide](docs/guides_mpm_commercial_geomechanics.md), the
[commercial MPM scale/operations guide](docs/guides_mpm_commercial_scale_operations.md), the
[commercial MPM derivatives/VVUQ guide](docs/guides_mpm_commercial_derivatives_vvuq.md), the
[deformable-contact guide](docs/guides_deformable_contact.md), the
[contact-formulation guide](docs/guides_contact_formulations.md), the
[multiphysics-contact guide](docs/guides_contact_multiphysics.md), the
[contact-differentiation guide](docs/guides_contact_differentiation.md), the
[SPH guide](docs/guides_sph.md), the
[WCSPH guide](docs/guides_wcsph.md), the
[advanced SPH guide](docs/guides_multiphase_incompressible_sph.md), the
[particle qualification guide](docs/guides_particle_qualification.md), the
[global spectral guide](docs/guides_spectral_methods.md), the
[Fourier-modal Maxwell guide](docs/guides_fourier_modal_maxwell.md), the
[optics guide](docs/guides_optics.md), the
[virtual-element guide](docs/guides_virtual_elements.md), the
[lattice-Boltzmann guide](docs/guides_lattice_boltzmann.md), the
[solver-substrate guide](docs/guides_solver_substrates.md), the
[`dark-matter simulation guide`](docs/guides_dark_matter_simulation.md), the
[`dark-matter production guide`](docs/guides_dark_matter_production.md), the
[`relativistic dark-gravity guide`](docs/guides_relativistic_dark_gravity.md), the
[`dynamic dark-sector runtime guide`](docs/guides_dark_sector_dynamic_runtime.md), the
[`dark showers/hadronization guide`](docs/guides_dark_showers_hadronization.md), the
[`quantum dark-kinetics guide`](docs/guides_quantum_dark_kinetics.md), the
[`thermal dark-sector guide`](docs/guides_thermal_dark_sector.md), the
[`off-shell/coherent transport guide`](docs/guides_off_shell_coherent_transport.md), the
[`dark-radiation transport guide`](docs/guides_dark_radiation_transport.md), the
[partitioned coupling guide](docs/guides_partitioned_coupling.md), the
[numerical interoperability guide](docs/guides_numerical_interoperability.md), and the
[API](docs/api/discretization/index.md).

Finite molecular learning and conservative atomistic dynamics live in
`phx.atomistic`, with equivariant learned energy models in `phx.nn.atomistic`.
The learning surface retains typed structures, batches, explicit dense graph
execution, PaiNN/NequIP conservative forces, fitting, and offline rMD17 data.
The dynamics surface adds complete unit systems, interaction-site coordinate maps,
molecular topology, native force-field bundles, orthorhombic/triclinic neighborhoods,
constrained ensembles, polarization and solvent models, quantum nuclei, many-body methods,
distributed execution, resumable H5MD/XYZ reporting and rerun, OpenMM/OpenFF/ParmEd,
MDAnalysis, i-PI and PACKMOL boundaries, collective variables, adaptive biases, replica
exchange, free-energy estimators, and committee acquisition. See the
[atomistic learning guide](docs/guides_atomistic.md), the
[atomistic dynamics guide](docs/guides_atomistic_dynamics.md), the
[force-field guide](docs/guides_atomistic_force_fields.md), the
[interoperability guide](docs/guides_atomistic_interop.md), the
[sampling guide](docs/guides_atomistic_sampling.md), and the
[atomistic API](docs/api/atomistic.md).

Advanced biophysics composes those owners rather than introducing a second
simulation engine. Native modules cover fixed-capacity TPS/TIS/RETIS path
sampling, cable electrophysiology, dynamic particle relations and active
biopolymers, Helfrich membranes, vertex tissues, polarizable and alchemical
atomistics, compartmental systems biology, and experiment-facing observation
models. Every discrete binding or topology change is transactional, and every
continuous derivative is conditioned on the accepted fixed event program. See
the [advanced-biophysics API](docs/api/advanced_biophysics.md) and its guides.

The canonical cardiovascular platform is
`phydrax.applications.cardiovascular`, with explicit anatomy,
electrophysiology, mechanics, circulation, hemodynamics, observations, and
personalization subpackages plus cross-domain quantity, case, execution,
checkpoint/replay, and release-evidence contracts. It supports bounded
research workflows and fail-closed evidence; it does not claim clinical
validation, diagnosis, treatment guidance, medical-device status, regulatory
clearance, or commercial readiness. Start with the
[cardiovascular API](docs/api/applications/cardiovascular.md), the
[core guide](docs/guides_cardiovascular_core.md), or the runnable
[`cardiovascular_platform.py`](examples/cardiovascular_platform.py) example.

## Example

This example trains a neural field $u_\theta(x,y)$ to satisfy

$$
\Delta u = 4 \quad \text{in }\Omega=[-1,1]^2,\qquad
u = g \quad \text{on }\partial\Omega,
$$

*The configurations are kept minimal for structural demonstration purposes. Convergence requires larger networks, more iterations, and hyperparameter tuning.*

```python
import jax.numpy as jnp
import jax.random as jr
# Native configuration is device-inert; x64 is enabled by default unless
# JAX_ENABLE_X64 is explicitly set. See docs/guides_configuration.md.
import phydrax as phx

geom = phx.domain.GeometryDomain(
    phx.geometry.Square(center=(0.0, 0.0), side=2.0).compile()
)  # [-1,1]^2, label "x"


# Exact solution / boundary target g(x,y) = x^2 + y^2
@geom.Function("x")
def g(x):
    return x[0] ** 2 + x[1] ** 2


# Trainable field u_theta(x)
model = phx.nn.models.MLP(
    in_size=2,
    out_size="scalar",
    width_size=16,
    depth=2,
    # For deeper repeated stacks, consider scan=True to reduce compile cost.
    scan=False,
    key=jr.key(0),
)
u = geom.Model("x")(model)

# Conditions state scientific semantics.
interior = geom.component()
pde = phx.conditions.Residual(
    "u",
    interior,
    lambda u: phx.operators.laplacian(u, var="x") - 4.0,
)

boundary = geom.component({"x": phx.domain.Boundary()})
bc = phx.conditions.Dirichlet("u", boundary, target=g)

# Integration sources own numerical realization; terms produce scalar penalties.
pde_penalty = phx.terms.ResidualPenalty(
    pde,
    phx.integration.per_step(
        phx.integration.mean_over(pde.on),
        phx.integration.MonteCarloPlan(64),
    ),
)
bc_penalty = phx.terms.ResidualPenalty(
    bc,
    phx.integration.per_step(
        phx.integration.mean_over(bc.on),
        phx.integration.MonteCarloPlan(32),
    ),
    scale=10.0,
)

solver = phx.solver.FunctionalSolver(
    functions={"u": u},
    terms=(pde_penalty, bc_penalty),
    enforcement=None,
)
solver = solver.solve(num_iter=20, optim=phx.optim.adam(1e-3), seed=0)
```

## Installation

Requires Python 3.13.

Select CPU dependencies explicitly, or use the CUDA 13 installation contract:

```bash
pip install "phydrax[cpu]"      # Requests jax[cpu]
pip install "phydrax[cuda13]"    # Driver reports CUDA >= 13.0 (R580+)
```

Plain `pip install phydrax` retains its base JAX dependency. The `cpu` extra
does not remove accelerator plugins or force CPU execution; select
`JAX_PLATFORMS=cpu` before numerical imports when required.

The CUDA 13 extra pins JAX/JAXlib to 0.12.0 and records installed CUDA intent
with a metadata marker. Linux x86-64 and aarch64 use the upstream CUDA plugin
and the matching `phydrax-cuda13` companion with cuDSS, AmgX, and QUDA. The
native Windows x64 packaging path additionally requires the matching
`phydrax-cuda13-pjrt` runtime/kernel wheel; missing binary wheels are installation
failures, never successful CPU or JAX-only substitutes. Windows native builds
and GPU qualification remain release gates, not claims established by the
packaging implementation. CUDA 13 is the only supported CUDA major. See
[Installation](docs/installation.md) for platform limits, qualification status,
diagnostics, and distributed deployment.

Optional prepared CUDA tensor contractions are selected separately with
`phydrax[cuda13,cuda13-tensor]`, which provides cuTENSOR on Linux and Windows
and cuTensorNet on Linux. It retains native planning, scientific identity,
precision, failure, and resource ownership; installation never switches native
defaults. Optional cuEST molecular integrals use a locally built `phydrax-cuest`
wheelhouse runtime (parked from public PyPI extras). Site-bound cuDSS MGMN
and cuDecomp require explicit, supervised, CUDA-aware MPI artifacts rather than
a universal MPI dependency. See the
[CUDA library installation contract](docs/installation.md#optional-numerical-cuda-libraries).
Device visibility and peer-access reports are not numerical qualification. The
eight-A40 failure history and the current scoped eight-A100 transport, provider,
site-MPI, and scientific qualification are recorded in the installation guide.

On Apple Silicon, `pip install "phydrax[metal]"` selects the exact
`phydrax-metal` wheel (when published for the matching release), with JAX/JAXlib
0.12.0 and standard CPython 3.13. The candidate profile is single-device
float32/complex64 with x64 enabled for exact 64-bit indices; float64/complex128
are refused, not downcast. Select `JAX_PLATFORMS=mps` before numerical imports.
Local builds and device probes are not complete scientific qualification or a
blanket speedup claim. See [Apple GPU execution](docs/guides_metal_execution.md)
for explicit dtype construction, diagnostics, qualification, and limitations.

On Linux x86-64, `phydrax[rocm10]` selects matched upstream JAX/JAXlib/AMD
plugin 0.12.0 (`jax-rocm10-plugin==0.12.0`) for standard CPython 3.13. It admits
a compatible system/external ROCm 10.1 runtime directly without requiring an
unpublished runtime wheel, and optionally pairs with a locally built ROCm 10.1.0
wheelhouse bundle (`gfx942`, `gfx950`, and `gfx1250` payloads for the
MI300/MI350 families and published MI400/CDNA 5 targets). MI400 coverage is
provisional, not a blanket qualification of every announced SKU. A compatible
AMD kernel driver remains a system prerequisite. Select `JAX_PLATFORMS=rocm,cpu`
for workflows with host callbacks; numerical execution stays on the selected GPU.
Native JAX execution and collectives share Phydrax's existing substrates;
CUDA-only native providers and compiled MACE/FMM kernels remain unavailable.
See [AMD installation and qualification](docs/installation.md#amd-gpus).

On Linux x86-64, `phydrax[tpu]` selects upstream JAX/libtpu (matching
JAX/JAXlib 0.12.0 and JAX's stable libtpu `0.0.50.*` family) for standard
CPython 3.13. Explicitly select `JAX_PLATFORMS=tpu`; package installation is not
hardware qualification, and unsupported hosts fail resolution rather than
silently becoming CPU-only. Intel oneAPI support is parked from public PyPI
extras until upstream ships a matching JAX 0.12.0 release. See
[TPU execution](docs/guides_tpu_execution.md) for driver, bootstrap, precision,
and unqualified-hardware boundaries.

Optional scientific domain bundles (`atomistic`, `chemistry`, `energy`, `geo`,
`imaging`, `ml`, `robotics`, `root`, `solvers`, `uq`) and isolated toolchains
(`grib`, `ipopt`, `iree`, `layout`, `onnx`, `onnx-export`, `opticstudio`,
`privacy`, `pygmt`, `rosbag`, `tensorrt`, `xarray`) are documented in
[Installation](docs/installation.md#optional-extras). Core installation includes
only 10 direct dependencies (`cryptography`, `diffrax`, `equinox`, `h5py`,
`jax`, `mpmath`, `numpy`, `pyyaml`, `scipy`, `typing-extensions`) with native
Pure-JAX/stdlib implementations for logging, tensor contractions, spherical/Wigner
transforms, optimization, MCMC/diagnostics, DP-SGD training, FMI 2.0, CfRadial,
SAC/StationXML/LAS/RINEX, XTF, NIfTI/MGH, uncompressed LAS/E57, and uncompressed
Zarr v3 atomistic structure stores.

The base install includes native JAXPR structural tracing and deterministic
coloring for sparse derivative plans. Compiled sparse Jacobian and Hessian plans
integrate directly with `phydrax.linalg` and require no external tracing runtime.

Importing Phydrax enables 64-bit JAX types and, unless startup already selected
a precision (for example through `JAX_DEFAULT_MATMUL_PRECISION`), sets the
default matmul precision to `"highest"`. This means IEEE float32 rather than
TF32 on NVIDIA, but multiple BF16 passes for float32 dot operations on TPU—not
a universal native IEEE float32 guarantee. Reduced-precision contractions
remain available through explicit per-call precision,
`phydrax.config.NumericsConfig(matmul_precision=...)` contexts, or Phydrax
precision policies.

## Documentation

Can be found [here](https://phydra-labs.github.io/phydrax).
The [financial mathematics guide](docs/guides_finance.md) covers immutable
market/reference semantics, distinct physical/pricing/stress laws, curve and
model calibration, valuation, econometrics, portfolio risk, exposure/XVA,
execution control, martingale transport, and exact qualification boundaries.
The [velocimetry guide](docs/guides_velocimetry.md) covers classical and learned
PIV, calibrated multi-camera PTV, residual-image Lagrangian refinement,
qualification, and explicit-loss interoperability.

Mathematical guides include
[Lagrangian and Hamiltonian mechanics](docs/guides_mechanics.md),
[quantum operators and dynamics](docs/guides_quantum.md),
[finite lattice field theory](docs/guides_lattice_field_theory.md), and
[production and frontier QFT](docs/guides_qft_production.md).
The [force-density form-finding guide](docs/guides_force_density.md) covers
pin-jointed equilibrium, follower loads, implicit derivatives, and inverse
structural design while keeping these distinct from constitutive FEM analysis.
The [member-network structural verification guide](docs/guides_member_network_structures.md)
adds constitutive compatibility, slackness, bending, buckling, staged construction,
prestress realizability, and material sizing while retaining explicit evidence
boundaries.
The [advanced structural evidence guide](docs/guides_advanced_structural_evidence.md)
covers catenaries, contact, warping and plastic sections, local buckling,
construction-order search, standards, reliability, calibration, and digital
evidence graphs.
The [persistent Markov measure cookbook](docs/cookbook/variational_boltzmann.md)
demonstrates correlated empirical integration outside quantum mechanics, while the
[VMC cookbook](docs/cookbook/quantum_vmc.md) builds a two-spin connected Hamiltonian
without materializing it.
[Metrix](docs/api/metrix/index.md) adds metric-aware differential geometry for
curvilinear PDEs, manifold PINNs, embedded geometry, and Riemannian stochastic
generators.

Neural-operator support includes canonical source/query batches, DeepONet,
N-dimensional FNO variants including the experimental-tier dealiased HOFNO, graph
and geometry-informed operators, and transformer operators. See the
[operator-learning cookbook](docs/cookbook/operator_learning.md) for execution
contracts and audited architecture comparisons, and the
[architecture API](docs/api/nn/architectures.md) for constructor details.

Free-boundary support composes implicit level-set measures, discontinuity-aware
PINN features, interface physics conditions, causal/narrow-band collocation,
explicit-front/level-set/reference-map and probabilistic Stefan workflows,
reference-map neural-operator contracts, conservative solver adapters,
interface-aware UQ, and problem-specific benchmark evidence. The
topology-preserving reference-map path is kept distinct from level-set,
phase-fraction, phase-field, particle, and complementarity paths.

Stochastic support includes reproducible SDE/SPDE path ensembles, finite-rank
spatial noise, semilinear exponential integration, convergence/error-budget
diagnostics, strong/weak/mild physics contracts, static random fields, latent
coefficient processes, and process-consistent marginal or pathwise
neural-operator rollouts. See the
[uncertainty guide](docs/guides_uncertainty.md),
[neural-operator uncertainty API](docs/api/uq/operator.md), and
[differential solver API](docs/api/solver/differential.md).

Native optimal transport covers balanced finite measures, dense and blockwise
log-domain Sinkhorn, debiased divergence, exact one-dimensional and sliced
Wasserstein distances, differentiable ordering, whole-field predictive metrics,
functional terms, semigroup consistency, and deterministic particle transforms.
See the [transport guide](docs/guides_transport.md),
[cookbook](docs/cookbook/optimal_transport.md), and
[API](docs/api/transport/index.md).

State-space inference includes rank-aware `GaussianFactor` operations, declared
nonlinear Gaussian transforms, continuous-discrete filtering and smoothing,
covariance-form and square-root Kalman paths, exact finite-state completion,
particle and ensemble smoothers, Rao--Blackwellized filtering, and compiled
structural components. Results keep physical cases, schedules and masks,
ancestry, IDs, validity/status, and approximation/regularization/backend
provenance explicit. Nonlinear transforms remain approximations; dense paths
enforce dimension guards; invalid covariance inputs are not silently repaired.
Square-root Kalman filtering is sequential only, and particle ancestry is
nondifferentiable. See the
[filtering cookbook](docs/cookbook/filtering.md),
[state-space API](docs/api/stochastic/state_space.md), and
[inference API](docs/api/uq/inference.md).

Dynamical-systems support separates local flow/map laws, numerical evolution,
masked trajectory data, identification, and analysis. Canonical adapters preserve
solver, control, stochastic, delay/memory, rough, and semidiscrete masks and
provenance. Sparse identification includes DMD/EDMD, multiple SINDy formulations,
selection/ensembles, exact coefficient structure, implicit SINDy, and PDE-FIND.
Nonlinear analysis includes sections, periodic orbits, Floquet spectra,
continuation and bifurcation indicators, finite-time Lyapunov spectra, covariant
directions, finite-size growth, recurrence, modified 0--1 and correlation-
dimension diagnostics, surrogates, and explicit uncertainty axes. Dense paths
retain hard guards; bifurcation and chaos results retain finite-resolution and
convergence evidence rather than claiming automatic certificates. See the
[nonlinear-dynamics cookbook](docs/cookbook/nonlinear_dynamics.md) and
[dynamics API](docs/api/dynamics.md).

Matrix-free state and argument actions share the evolution contract. Diffrax
keeps bidirectional composition, forward pushforward, and checkpointed reverse
pullback routes distinct with inspectable differentiation evidence. Segmented
NILSS and discrete NILSAS provide tangent and adjoint long-time sensitivity,
including explicit flow-neutral constraints, resource bounds, and
store/recompute work evidence; finite horizons are not convergence certificates.

Time integration preserves explicit, additive IMEX, residual, second-order,
partitioned, stochastic, and geometric equation forms. Diffrax methods coexist with
native SSPRK, endpoint theta, BDF1--BDF5, matrix-free Rosenbrock-W,
generalized-alpha, multirate partitioned RK, Gauss--Legendre collocation, geometric,
and exponential methods under explicit capability, differentiation, checkpointing,
adaptive-decision, event, stochastic, and provenance contracts. See the
[time-integrator API](docs/api/solver/time_integrators.md).

Controlled-dynamics support includes explicit causal or offline differentiable
driving paths, Diffrax-backed CDE integration, Neural CDE training, and
probabilistic numerical ODE solutions. A probabilistic ODE solution quantifies
numerical integration uncertainty; it is not a posterior over an unknown
physical model. See the
[controlled-dynamics cookbook](docs/cookbook/controlled_dynamics.md) and
[differential solver API](docs/api/solver/differential.md).

Control support includes linear and differential dynamics, control
parameterizations, sampled costs and constraints, linearization, Lyapunov and
Riccati equations, Gramians, frequency response, LQR/iLQR, dense multiple
shooting, controlled-DAE direct collocation with exact sparse derivatives,
dense or structural-sparse prepared linear-control QPs, explicit receding-horizon
warm-start shifting, and affine stage/terminal SOCP constraints. Direct
collocation supports fixed or variable duration, shared optimized parameters,
bound-form trajectory constraints, explicit native-dense or sparse-Ipopt
selection, typed callback/work evidence, KKT recertification, per-interval defect
audits, nested h-refinement with primal transfer, and controlled-DAE causal
replay. Native and Ipopt qualification artifacts retain analytic, active-path,
shared-parameter, stiff, unstable, and nonholonomic cases. Sampled nonlinear
constraints and off-grid audits are not continuous-time certificates; replay
does not rewrite collocation status; iLQR and multiple shooting accept one
physical case; bounded coefficient search is not globally optimal; dense guards
and solver status are explicit rather than hidden behind fallback or repair. See
the [control cookbook](docs/cookbook/control.md), [control API](docs/api/control.md),
and [mathematical-programming API](docs/api/optim.md).

Sensitivity utilities add score/Fisher actions and empirical
controllability/observability directions. Stationary linear-Gaussian state,
output, and cross spectra reuse diagnosed control resolvents and reject unstable,
singular, non-Hermitian, or non-positive-semidefinite inputs instead of clipping
or repairing them.

General nonlinear optimization uses one typed problem/result model across
matrix-free Newton methods, nonlinear and composite residual-plus-signed-scalar
least squares, proximal objectives, bounds and general constraints, state/design
systems, and stochastic risks. Curvature methods reuse prepared symbolic
linear-solve templates and diagnose numeric refreshes. Converged scalar,
least-squares, and strictly complementary constrained solutions expose implicit
derivatives without unrolling optimizer iterations.

Nonlinear algebraic systems have a separate `phydrax.nonlinear` contract for
matrix-free Newton roots, fixed-point acceleration, nonlinear preconditioning,
full-approximation multigrid, complementarity, and implicit root derivatives.
Generic parameterized curves and local bifurcation workflows live in
`phydrax.continuation`, with exact coordinate targets, complete nonlinear correctors,
metric-aware pseudo-arclength traversal, public-to-real complex/algebra coordinates,
stability evidence, full-augmented event localization, branch switching, and
fold/Hopf/pitchfork certification. Failed solves, singular derivative systems,
capability boundaries, and ambiguous certificates remain explicit. See the
[optimization API](docs/api/optim.md), [nonlinear systems API](docs/api/nonlinear.md),
and [continuation API](docs/api/continuation.md).

Finite polynomial systems and numerical algebraic-geometry evidence live in
`phydrax.algebraic`. Sparse support, coefficient refresh, multidegree forecasts,
scaling symmetries, provider path inventories, quotient roots, and witness
collections share one identity model. Optional Julia and exact-symbolic process
providers are explicitly pinned and fail closed; no provider success becomes a
physical, real-root, irreducibility, or completeness certificate without the
corresponding evidence. See the [algebraic API](docs/api/algebraic.md) and
[polynomial-systems guide](docs/guides_polynomial_systems.md).

Canonical LPs, QPs, and product-cone programs live in `phydrax.optim`. They expose
native bounds, typed solver/differentiation policies, reusable numeric refresh,
warm-start contracts, independently audited KKT residuals and
infeasibility/recession rays, and explicit status/provenance. The native dense
LP/QP method remains the default. QPax 0.1.4 implicit differentiation, MPAX 0.2.4
first-order LP/QP execution, and Clarabel host conic execution are selected
explicitly; none is a hidden fallback.

Optional MPAX, Clarabel, PETSc KSP/SNES, SLEPc EPS, PyAMGCL, and NVIDIA AmgX
execution lives behind the explicit lazy `phydrax.backends` boundary. Provider
availability, assembled versus matrix-free support, numeric refresh, convergence
evidence, transfers, and resource release remain visible; native planning never
selects an external provider or silently falls back to one. See the
[advanced solver cookbook](docs/cookbook/advanced_solvers.md),
[external backend API](docs/api/backends.md), and
[continuation API](docs/api/continuation.md).

Local and distributed execution share `phydrax.execution`: launcher-safe JAX
bootstrap, provider-neutral resources and resolved plans, process-symmetric
device groups, process-local data ingress, deterministic grouped worksets,
ownership-aware distributed linear algebra, and addressable-shard
checkpoint/restart. Native global arrays are the default numerical route;
explicit rank-local MPI and vendor providers remain capability- and
qualification-gated. See the [execution API](docs/api/execution.md).

High-dimensional PDE support is structure-aware rather than a claim that one generic
PINN removes the curse of dimensionality. Semilinear parabolic equations can use
query-conditioned or trajectory-node Feynman--Kac labels, global Deep Picard,
localized Deep BSDE terminal shooting, or backward Deep Splitting slice regression.
Strong-form residuals can use raw Hutchinson probes or unbiased coordinate sampling
without dense Hessians; high-dimensional density dynamics can learn time-conditioned
scores from particles. The executable benchmark harness exercises those production
paths rather than renamed analytic baselines:

```bash
python tools/high_dimensional_pde_benchmarks.py \
  --suite methods --dimensions 10,100,1000 --include-training
```

The checked benchmark output for dimensions 10, 100, and 1000 is
[`benchmarks/high_dimensional_methods.json`](benchmarks/high_dimensional_methods.json).

Deep Picard, Deep BSDE, and Deep Splitting are emitted only for dimensions declared
by their method specifications. Every record reports error, estimator uncertainty
when applicable, compile and steady runtime, valid fraction, and an explicit
working-set estimate. See the [BSDE cookbook](docs/cookbook/bsde.md),
[stochastic-dynamics cookbook](docs/cookbook/stochastic_dynamics.md), and
[randomized differential API](docs/api/operators/differential.md#raw-probes-and-coordinate-sampling).

## Why JAX?

Partial Differential Equations and their variants are most naturally expressed in the language of operators, which can be thought of as maps between function spaces. While functions map points to values (think `Array`s), operators map entire functions to new functions.

JAX’s functional programming model and higher-order transformations act precisely as operators on functions. This creates a clean correspondence between the abstract operator calculus of PDEs and their concrete, composable, high-performance numerical realizations.

Furthermore, the JAX SciML ecosystem contains many fantastic libraries and projects, and Phydrax aims to be fully-compatible with them to push the possibilities of SciML as far as they can go.

## License

Source-available under the Phydra Non-Production License (PNPL).  
Research/piloting encouraged. 
Production/commercial use requires a separate license.

For production licensing and all other commercial inquiries including consulting, contracting, and custom software: partner@phydra.ai, or DM us on [X](https://x.com/PhydraLabs) or [LinkedIn](https://www.linkedin.com/company/phydra-labs).
