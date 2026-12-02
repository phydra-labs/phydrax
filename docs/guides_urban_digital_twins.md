# Urban digital twins: GIS synthesis, RF interchange, BVH mobility, transport, and ocean waves

Phydrax connects geospatial urban data, open 3D RF scene formats, radar/RF signal
recordings, collision-free GPU multi-agent mobility, multi-tier host/device transport,
and nonlinear marine wave dynamics under explicit security, datum, and resource limits.

## Urban vector GIS-to-3D scene synthesis and strict vertical-datum geodesy

### Bounded vector GIS readers and 3D scene builder

`phydrax.interchange` ingests urban footprints and LoD1/LoD2 semantic building shells
with zero mandatory third-party GIS dependencies under explicit `ResourceLimits` and
`trusted_root` path confinement:

- `read_geojson_buildings`: Reads bounded GeoJSON building footprints.
- `read_citygml_buildings`: Reads bounded CityGML LoD1/LoD2 XML buildings and semantic
  surfaces (`UrbanSemanticSurface`, `CityGMLSurfaceKind`: `"WallSurface"`,
  `"RoofSurface"`, `"GroundSurface"`, `"ClosureSurface"`, `"OuterCeilingSurface"`,
  `"OuterFloorSurface"`, `"Window"`, `"Door"`, `"GenericSurface"`), mapped to canonical
  ITU-R P.2040 RF materials via `citygml_surface_to_itu_material`.
- `read_osm_xml_buildings`: Reads bounded OpenStreetMap `.osm` XML building ways.

`UrbanSceneBuilderPlan` combines an `UrbanSceneDocument` with an optional terrain
`QualifiedGeospatialGrid` DEM and optional pinned `CoordinateTransformPlan` under
`UrbanSceneBuilderPolicy` (collinear corner pruning, duplicate-vertex tolerance,
`UrbanBoundingWindow` / S2 lat-lon tile clipping via `UrbanBoundingWindow.from_s2_latlon_box`,
and wave-propagation mesh conditioning). The resulting `UrbanSceneBuildResult` lowers
directly to `SurfaceModel` (`.surface`), `.to_scene_query()`, and
`.to_propagation_scene()`.

### Strict vertical-datum geodesy

`CoordinateTransformPlan` supports `vertical_datum_mode="preserve" | "wgs84-ellipsoidal"`
(`VerticalDatumMode`) and `reject_ballpark_transforms=True` (default):

- Under `"wgs84-ellipsoidal"`, converting orthometric or non-WGS84 vertical datums
  requires an explicit `+proj=vgridshift`, `+geoidgrids=`, or `+zoff=` step in the
  pinned PROJ pipeline; ballpark height passthroughs and `,null` grid fallbacks are
  refused before execution.
- All required local PROJ grids and `proj.db` remain SHA-256 pinned with PROJ network
  access disabled.

## OpenUSD RF and Mitsuba XML scene interchange

### OpenUSD RF scenes

`UsdRFSceneDocument` represents `UsdGeom.Mesh` prims (`UsdRFMeshPrim` with material,
surface, and spatial-hash primvars), `UsdGeom.PointInstancer` vegetation canopies
(`UsdRFVegetationInstance`), and `UsdRFGeoreference` (`crs`, `center_lat_deg`,
`center_lon_deg`, `vertical_datum`, `meters_per_unit`, `up_axis`):

- **Tier 1 (zero-dependency `.usda`)**: `read_usd_rf_scene(..., format_kind="usda")`,
  `write_usd_rf_scene`, and `encode_usd_rf_usda` use Phydrax's bounded ASCII USD parser
  and canonical emitter with external-layer confinement beneath `trusted_root`.
- **Tier 2 (optional binary `.usdc` / `.usd`)**: Capability-gated through optional
  `pxr.Usd` with external-arc stripping before stage open.
- `UsdRFSceneDocument.to_propagation_scene()` builds a conditioned `PropagationScene`
  with ITU-R P.2040 materials, vegetation canopies, and spatial surface hashes.

### Mitsuba XML scenes

`MitsubaSceneDocument` exchanges RF and optical scenes with Mitsuba XML without external
XML/mesh dependencies:

- `read_mitsuba_scene` and `write_mitsuba_scene` parse and atomically publish bounded
  Mitsuba XML scenes together with referenced `.ply` or `.obj` meshes (`MitsubaMeshFormat`),
  `MitsubaTransform`, `MitsubaRadioMaterial` (`bsdf_kind="itu-radio-material" |
  "radio-material" | "twosided" | "diffuse" | "conductor" | "dielectric" | "custom"`),
  and `MitsubaEndpointMetadata` emitters/sensors.
- `MitsubaSceneDocument.to_propagation_scene()` converts the scene directly into a
  differentiable `PropagationScene`.

## Parquet, CPHD 1.1.0, and SigMF interchange

- **Apache Parquet (`ParquetTableRecord`)**: `parquet_pyarrow_availability()`,
  `read_parquet_table`, and `write_parquet_table` exchange bounded columnar tables with
  explicit compression (`ParquetCompression`: `"none"`, `"snappy"`, `"gzip"`, `"zstd"`,
  `"lz4"`, `"brotli"`) through optional `pyarrow` under `DEFAULT_PARQUET_LIMITS`.
- **CPHD 1.1.0 SAR phase history (`CPHDRecord`, `CPHDChannelData`)**: Zero-dependency
  bounded `encode_cphd_bytes`, `decode_cphd_bytes`, `read_cphd`, and `write_cphd`
  exchange `"FX"` and `"TOA"` domain phase histories in `"CF8"`, `"CI4"`, or `"CI2"`
  signal formats with full per-vector transmit/receive/SRP kinematics and frequency
  parameters.
- **SigMF RF recordings (`SigMFRecord`, `SigMFCapture`, `SigMFAnnotation`)**:
  Zero-dependency bounded `read_sigmf` and `write_sigmf` read and atomically publish
  paired `.sigmf-meta` + `.sigmf-data` files across 14 standard complex and real integer/
  floating-point `SigMFDatatype` formats with optional SHA-512 verification.

## Navmesh-free pure-JAX GPU BVH RRT mobility

`phydrax.geometry` plans batched multi-agent trajectories directly against a prepared
`PreparedSceneQuery` obstacle BVH without building or maintaining navigation meshes:

- `BVHMobilityPolicy` selects `mode="outdoor-2d" | "indoor-2d" | "outdoor-3d"`
  (`MobilityDomainMode`), step size, clearance, goal bias, and iteration capacity.
- `BVHMobilityPlan` binds the obstacle BVH, optional terrain `PreparedSceneQuery`, and
  optional indoor enclosure mesh winding check.
- `plan_bvh_rrt_trajectories` runs batched pure-JAX RRT exploration over fixed padded
  waypoint capacity, returning `BVHMobilityResult` with explicit collision-audit evidence.
- `trajectories_to_frame_timelines` converts valid trajectories into tangent-aligned
  `FrameTransformTimeline` sequences that drive dynamic `TransceiverPlacement` and
  `SceneQueryPlan` kinematics.

## Three-tier external host/GPU transport negotiation

`phydrax.interchange` negotiates external runtime array transport deterministically and
fail-closed through `ExternalTransportNegotiationPolicy` and
`negotiate_external_transport`:

| Tier | Transport (`ExternalTransport`) | Admission condition |
|---|---|---|
| Tier 1 (zero-copy local) | `"dlpack"` or `"cuda-ipc"` | Same host and same CUDA device UUID (`"dlpack"` in-process, `"cuda-ipc"` cross-process when permitted), or same-host CPU with DLPack enabled. |
| Tier 2 (cross-device / remote fabric) | `"ucx"` | Distinct device UUIDs or remote hosts when UCX is available and permitted by policy. |
| Tier 3 (bounded streaming fallback) | `"chunked-stream"` or `"copy"` | Remote/cross-device fallback carrying explicit `max_chunk_bytes` and `managed_spillover_allowed` evidence, or detached CPU host copy. |

When a policy forbids every viable tier, `negotiate_external_transport` raises `ValueError`
rather than silently degrading to an unrecorded host copy. `HostInferenceAdapter`
strictly enforces host-local `"copy"` or `"dlpack"` and rejects device/remote tiers.

## Nonlinear spectral ocean waves and 6-DOF seakeeping

`phydrax.applications.marine_dynamics` extends linear frequency-domain hydrodynamics with
multi-tile nonlinear spectral wave surfaces and matrix-exponential seakeeping:

- **Directional wave spectrum**: `JONSWAPWaveSpectrum` (normalized to `(H_s / 4)^2`)
  paired with frequency-dependent `MitsuyasuGodaSpreading` (`cos^(2s)` directional energy)
  across multi-scale periodic `OceanWaveTileSpec` cascades.
- **Three surface fidelity tiers (`NonlinearOceanSurfacePlan.prepare(key)`)**:
  - `evaluate_linear(t)` -> `LinearOceanSurfaceState` (elevation, slopes, horizontal
    displacement, and surface Jacobian);
  - `evaluate_choppy_eulerian(t)` -> `ChoppyOceanSurfaceState` (Eulerian choppy crest
    sharpening via Newton Lagrangian inversion);
  - `prepare_second_order_bound_waves(rank=R)` + `evaluate_second_order(bound, t)` ->
    `SecondOrderOceanSurfaceState` (rank-`R` Nyström factorization of Sharma–Dean
    second-order sum/difference bound-wave interaction kernels).
- **6-DOF seakeeping (`RigidBodySeakeepingPlan`)**: Integrates coupled 6-DOF linear
  damped heave/pitch/roll/surge/sway/yaw dynamics (or constructs directly via
  `RigidBodySeakeepingPlan.from_marine_frequency_system`) using native `phydrax.linalg`
  matrix exponentials (`expm`), returning mechanical energy and status diagnostics.

## Capability boundaries and non-claims

- **Bounded host interchange, not a general GIS or asset server**: Urban GIS, OpenUSD,
  Mitsuba XML, Parquet, CPHD, and SigMF readers enforce strict byte/node/element
  `ResourceLimits` and `trusted_root` path confinement. They never access remote URLs,
  network datum grids, or arbitrary external USD/XML asset references outside the
  trusted root.
- **Optional binary providers fail closed**: Binary `.usdc`/`.usd` loading requires
  `pxr.Usd`, Parquet requires `pyarrow`, and pinned PROJ pipelines require `pyproj`;
  missing providers report explicit unavailability rather than fabricating output.
- **RRT completeness**: `plan_bvh_rrt_trajectories` is a fixed-iteration randomized
  motion planner on static/posed BVH geometry; it does not claim global optimality or
  completeness within finite iteration budgets and reports per-agent validity masks.
- **Weakly nonlinear ocean waves**: Second-order Sharma–Dean bound waves and choppy
  Lagrangian inversion model non-breaking sea states up to moderate steepness; wave
  breaking, spray, slamming impacts, and fully nonlinear free-surface CFD require
  Phydrax's hydrodynamic solvers.

See the [Interchange API](api/interchange.md), [Geometry API](api/geometry.md),
[Geospatial Interchange Guide](guides_geospatial_interchange.md), and
[Wave Propagation Guide](guides_wave_propagation.md).
