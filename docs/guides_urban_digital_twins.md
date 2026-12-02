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
  Mixed coordinate systems and interior rings or shells are refused.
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

- In strict `"wgs84-ellipsoidal"` mode, the target must name WGS84 and input
  coordinates must include height. Orthometric or non-WGS84 heights require a
  forward vertical grid shift or nonzero affine z offset. Null grid fallbacks
  are refused. The urban builder transforms building geometry, not the DEM;
  supply terrain already in the target coordinate system and datum.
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
  `pxr.Usd` with external-arc stripping before stage open. Binary variant
  sets and value clips are refused, as are mesh transforms with shear that
  cannot be represented by the scene document.
- `UsdRFSceneDocument.to_propagation_scene()` builds a conditioned `PropagationScene`
  with ITU-R P.2040 materials, vegetation canopies, and spatial surface hashes.

### Mitsuba XML scenes

`MitsubaSceneDocument` exchanges RF and optical scenes with Mitsuba XML without external
XML/mesh dependencies:

- `read_mitsuba_scene` reads bounded XML and referenced `.ply` or `.obj` meshes.
  `write_mitsuba_scene` publishes immutable mesh assets before committing the XML.
  Older XML files keep referencing their original assets. The API also exposes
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
- **CPHD 1.1.0 phase history (`CPHDRecord`, `CPHDChannelData`)**: The bounded
  profile supports uncompressed `"CF8"`, `"CI4"`, and `"CI2"` signals with
  float64 per-vector parameters. Canonical export refuses source header or XML
  metadata it cannot retain.
- **SigMF recordings (`SigMFRecord`, `SigMFCapture`, `SigMFAnnotation`)**:
  The contiguous-IQ profile supports 14 complex and real formats with optional
  verification against a declared SHA-512 digest. The writer publishes a new pair
  exclusively, with metadata last; atomic replacement of two sibling files
  is not supported.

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
| Tier 1 (zero-copy local) | `"dlpack"` or `"cuda-ipc"` | In-process endpoints on the same CPU or GPU device for DLPack; same-host processes with a matching CUDA UUID and an available CUDA IPC provider for IPC. |
| Tier 2 (fabric) | `"ucx"` | Available and permitted UCX route. Zero-copy is reported only if explicitly guaranteed for that route. |
| Tier 3 (bounded fallback) | `"chunked-stream"` or `"copy"` | Available and permitted chunked-stream provider with explicit `max_chunk_bytes` and spillover permission, or a detached in-process CPU copy. |

Negotiation selects a route using the supplied capabilities; it does not discover
providers, open connections, or move data. If no available route is permitted,
it raises `ValueError`. `HostInferenceAdapter` accepts only in-process host
`"copy"` or `"dlpack"`; OVPhysX accepts only its in-process DLPack bridge.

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
