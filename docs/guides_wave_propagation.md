# High-frequency wave propagation: geometry, EM ray tracing, and acoustics

Phydrax models high-frequency electromagnetic and acoustic propagation by separating
wave-agnostic ray geometry, dispersive material constitutive physics, coherent polarized
field replay, and differentiable inverse calibration. Every runtime path uses fixed
padded array capacities, deterministic tie handling, and explicit failure statuses rather
than dynamic host allocation or silent fallbacks.

## Wave-conditioned surface geometry, wedges, and surface hashing

High-frequency wave solvers operate on conditioned triangular surfaces paired with
diffraction edge topology and spatial surface identifiers.

- **Ray intersection core**: `TriangleRayQueryPlan` prepares a triangle mesh with
  `acceleration="bvh" | "exhaustive" | "native-cuda"`,
  `precision_mode="native" | "fp64-refined"`, and `hit_mode="closest" | "any"`.
  `prepare_triangle_ray_query` and `intersect_triangle_rays` return explicit status codes
  (`TriangleRayIntersectionStatus`) including traversal capacity exhaustion and ambiguous
  hits. Dynamic scenes attach `SceneActorVelocities` to `SceneQueryPlan(...,
  inside_parity_guard=True)` and sample kinematic frames with
  `PreparedFrameTransformTimeline.evaluate_kinematics`.
- **Surface conditioning**: `condition_surface_for_wave_propagation` and
  `condition_triangles_for_wave_propagation` audit non-manifold edges, degenerate faces,
  coplanarity tolerances, and orientation consistency under `MeshConditioningPolicy`,
  returning `MeshConditioningEvidence`. Two-dimensional simple building footprints lift
  into watertight outward-oriented prisms via `extrude_footprint_surface`.
- **Diffraction wedge topology**: `extract_wedge_topology` extracts canonical exterior
  and interior wedges along with an edge BVH (`WedgeTopology`,
  `WedgeExtractionEvidence`) governed by `WedgeExtractionPolicy` (dihedral angle bounds,
  free-edge inclusion, and per-object diffraction masks).
- **Spatial surface hashing**: `SpatialSurfaceHashConfig` encodes spherical surface
  coordinates into 64-bit octahedral Morton keys (`encode_octahedral_morton_hash`,
  `decode_octahedral_morton_hash`) with hierarchical coarsening
  (`coarsen_surface_hash`) and a reserved upper prefix for location-independent surface
  classes (`SurfaceHashClass`, `encode_surface_class_hash`,
  `is_reserved_surface_hash`).

## Path discovery and Fermat implicit differentiation

Wave-agnostic path discovery and exact stationarity refinement are separated from
electromagnetic or acoustic field weighting:

1. `PathDiscoveryPlan(PathDiscoveryPolicy(...))` runs deterministic shooting-and-bouncing
   rays seeded on `fibonacci_sphere_directions`, direct line-of-sight checks, and wedge
   diffraction candidates, with optional farthest-point look-anchor face-sequence caching
   (`build_look_anchor_plan`). `discover_wave_paths` returns fixed-capacity padded
   `PathCandidateTopology` interaction chains (`PathInteractionKind`).
2. `refine_fermat_paths` refines reflection and diffraction vertices to Fermat stationary
   points under `FermatStationPlan`, returning `RefinedWavePaths` with explicit
   `PathRejectionReason` flags.

`FermatStationPlan` exposes three differentiation contracts (`FermatDerivativeMode`):

| Mode | Behavior |
|---|---|
| `"implicit-fermat"` | Default; exact implicit differentiation through the Fermat stationarity conditions with respect to transceiver and geometry coordinates without unrolling Newton iterations. |
| `"smooth-visibility"` | Adds smooth edge/occlusion surrogates across visibility boundaries when exploratory gradients through shadowing transitions are requested. |
| `"detached"` | Stops geometric path-vertex derivatives while preserving material, antenna, and phase-replay differentiability. |

## Materials, UTD diffraction, and Physical Optics

`phydrax.electromagnetics.propagation` implements coherent polarized propagation in the
`exp(-i omega t)` phasor convention:

- **ITU-R P.2040 dispersive materials and roughness**: `RFMaterialSpec` models
  frequency-dependent complex relative permittivity and conductivity, thin-slab coherent
  Fresnel reflection/transmission (`evaluate_fresnel_slab`), specular roughness
  attenuation (`roughness_attenuation_factor` with `"none"`, `"ament"`, and
  `"miller-brown"` models), and Degli-Esposti diffuse scattering
  (`evaluate_scattering_pattern`, `evaluate_diffuse_jones_matrix` with `"lambertian"`,
  `"directive"`, `"backscattering"`, and `"dual-lobe"` lobes).
  `builtin_itu_rf_material` constructs the 16 canonical ITU-R P.2040-4 material presets.
- **ITU-R P.833 vegetation canopies**: `CanopyVegetationMaterial` evaluates excess path
  attenuation (`excess_attenuation_db`) and depolarizing 2x2 Jones transmission
  (`transmission_jones`) through foliage volumes.
- **UTD wedge diffraction**: `fresnel_transition_function`,
  `utd_wedge_diffraction_coefficients`, and `evaluate_utd_edge_diffraction` evaluate
  3D dyadic UTD diffraction matrices and astigmatic spreading factors under
  `utd_formulation="exact-weights" | "weight-free"`.
- **Hybrid Gordon/Duffy Physical Optics (PO)**: `triangle_po_phase_integral` switches
  smoothly between the exact analytical Gordon contour integral and singularity-free
  Duffy quadrature near stationary-phase grazing limits.
  `evaluate_physical_optics_triangle`, `evaluate_physical_optics_mesh`, and
  `solve_sensing_rcs_paths` compute bistatic and monostatic target-scattered paths that
  stitch directly with background propagation via `concat_channel_paths`.

## Antennas, programmable metasurfaces, and full-wave multiscale bridges

Propagation scenes bridge directly to Phydrax's full-wave Maxwell solvers without manual
re-interpolation or lossy format round trips:

- **Polarized antennas and arrays**: `AntennaPattern` supports analytical radiation
  patterns (`"isotropic"`, `"dipole"`, `"half-wave-dipole"`, `"tr38901"`,
  `"microstrip-patch"`, `"gaussian"`, `"sinc"`, `"cos-power"`) across linear, slant, and
  circular polarizations (`PolarizationKind`), as well as `"tabulated"` patterns backed
  by `TabulatedAntennaPattern`. `antenna_pattern_from_maxwell_far_field` lowers a
  full-wave `MaxwellFarFieldResult` directly into a `TabulatedAntennaPattern`.
  `PlanarAntennaArray`, `ArbitraryAntennaArray`, and `VirtualMIMOArray` evaluate
  element steering vectors and polarized vector patterns in local and world frames.
- **Programmable metasurfaces (RIS) and RCWA bridge**:
  `metasurface_table_from_fourier_modal` lowers full-wave Fourier-modal (RCWA)
  `FourierModalSolveResult` angle sweeps into an angle-indexed 2x2 `(TE, TM)`
  `MetasurfaceScatteringTable`. `ProgrammableMetasurface` supports `"reflective"`,
  `"transmissive"`, and `"reflective-transmissive"` modes, continuous or straight-through
  quantized unit-cell phase profiles (`PhaseQuantizationMode`), and coherent PO
  reradiation (`evaluate_po_reradiation`).

## Coherent scene replay, radio maps, and ray-bulk calibration

```python
import jax.numpy as jnp
from phydrax.electromagnetics.propagation import (
    AntennaPattern,
    CoherentFieldReplayPlan,
    PlanarAntennaArray,
    TransceiverPlacement,
    build_propagation_scene,
    builtin_itu_rf_material,
    trace_coherent_channel,
)
from phydrax.geometry import FermatStationPlan, PathDiscoveryPlan, PathDiscoveryPolicy

# Single reflective ground plate in the z = 0 plane.
vertices = jnp.asarray(
    [[-10.0, -10.0, 0.0], [10.0, -10.0, 0.0], [10.0, 10.0, 0.0], [-10.0, 10.0, 0.0]],
    dtype=jnp.float64,
)
triangles = jnp.asarray([[0, 1, 2], [0, 2, 3]], dtype=jnp.int32)
concrete = builtin_itu_rf_material("concrete")
array = PlanarAntennaArray(num_rows=1, num_cols=1, pattern=AntennaPattern("isotropic"))
tx = TransceiverPlacement("tx0", jnp.asarray([-4.0, 0.0, 2.5], dtype=jnp.float64), array)
rx = TransceiverPlacement("rx0", jnp.asarray([4.0, 0.0, 2.5], dtype=jnp.float64), array)

scene = build_propagation_scene(
    vertices, triangles, (concrete,), transmitters=(tx,), receivers=(rx,)
)
paths = trace_coherent_channel(
    scene,
    0,
    0,
    PathDiscoveryPlan(PathDiscoveryPolicy(max_bounces=1, max_paths=16, num_rays=64)),
    FermatStationPlan(derivative_mode="implicit-fermat"),
    CoherentFieldReplayPlan(28.0e9),
)
cfr = paths.to_cfr(jnp.linspace(27.95e9, 28.05e9, 16, dtype=jnp.float64))
```

- **Coherent channel views**: `CoherentChannelPaths` exposes exact complex impulse
  responses (`to_cir`), sampled baseband delay taps (`to_taps`), frequency responses
  (`to_cfr`), and narrowband MIMO channel matrices (`narrowband_channel_matrix`), along
  with `PropagationStatus` evidence.
- **Differentiable radio maps**: `compute_radio_map` evaluates per-transmitter path gain,
  received signal strength, SINR, RMS delay spread, and angular spread over either a
  regular `PlanarRadioMapGrid` or an arbitrary triangulated `MeshRadioMapSupport` under
  `RadioMapPlan`. An obstructed segment contributes no power. An unresolved
  traversal returns `PropagationStatus.RAY_QUERY_FAILED`; do not interpret a
  partial map with that status as valid coverage. Without a PRNG key, reflection
  weights use deterministic propagation, not Russian roulette reweighting.
- **Frozen-topology ray-bulk calibration**: `RayBulkCalibrationPlan` freezes discovered
  `RefinedWavePaths` topologies and groups scene faces by coarsened spatial surface
  hashes (`MaterialGroupMapping`). It exposes `loss`, `residual`, `log_likelihood`, and
  `build_posterior_problem` over `CalibrationParameterSpec` for `phydrax.optim` and
  `phydrax.uq` inference against `"rsrp-db"`, `"power-linear"`, or `"cir-complex"`
  measurements.

## Acoustic ray tracing

`phydrax.acoustics` reuses the exact same prepared triangle BVH, wedge topology, path
discovery, and Fermat refinement substrate for scalar architectural and outdoor
acoustics:

- `AcousticSurfaceMaterial` defines differentiable surface absorption, scattering, phase
  shift, and normalized complex acoustic impedance.
- `iso9613_air_attenuation_np_m` evaluates ISO 9613-1 atmospheric attenuation in Np/m as a
  function of frequency, temperature, relative humidity, and atmospheric pressure.
- `trace_acoustic_impulse_response` executes `AcousticRayTracingPlan` in `"coherent"` or
  `"energy"` response mode with `"rigid"` or `"soft"` boundary diffraction, returning
  `AcousticImpulseResponseResult` containing path amplitudes, discrete room impulse
  response (RIR), Schroeder energy decay curve (EDC), RT60 estimate, frequency response,
  and `AcousticTraceStatus`.
  The coherent RIR uses bandlimited fractional arrivals with path gains frozen
  at the reference frequency. Delay is applied once. The complex path amplitudes,
  unlike the time-domain arrival weights, include the reference-frequency phase.

## Capability boundaries and non-claims

- **High-frequency asymptotic regime**: GO/UTD/PO models assume scatterers and wedges are
  electrically or acoustically large compared to wavelength. Near-field reactive coupling,
  sub-wavelength resonances, creeping waves on curved bodies, and multiple-scattering
  cavity modes require Phydrax's full-wave Maxwell or Helmholtz solvers.
- **Path capacity**: discovery packs candidates into `max_paths` and `max_bounces`
  slots and reports overflow. A channel can append independently evaluated
  metasurface or slab-transmission paths; its returned shape is not necessarily
  the discovery buffer shape. Slab crossing discovery uses concrete coordinates.
- **Differentiation across discrete topology changes**: `"implicit-fermat"` computes
  exact derivatives of smooth stationary paths for a fixed interaction sequence; sudden
  path birth/death across shadow boundaries is inherently discontinuous unless
  `"smooth-visibility"` is explicitly selected.
- **Frozen-topology calibration**: `RayBulkCalibrationPlan` calibrates material and
  scattering parameters with path geometry held fixed. If geometry changes significantly,
  re-run path discovery and Fermat refinement before recalibrating.
- **Native CUDA ray acceleration**: `acceleration="native-cuda"` requires the native CUDA
  ray-tracing companion on a CUDA host and fails closed when unavailable; `"bvh"` and
  `"exhaustive"` execute portably across JAX backends.

See the [Electromagnetic Propagation API](api/electromagnetics_propagation.md),
[Geometry API](api/geometry.md), and [RF Sensing & SAR Guide](guides_rf_sensing_sar.md).
