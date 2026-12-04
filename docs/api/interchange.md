# Host interchange and inspection

Phydrax inspection records are explicit host-side projections of accepted or candidate
scientific products. They are not numerical fields, JAX transformation inputs,
checkpoints, or persistence formats. Product-owned adapters must preserve support,
layout, representation, validity, status, and provenance identities and must report
semantic loss through `AdapterReport`.

`HostInspectionField` stores read-only host values and an explicit validity mask at one
cell, face, vertex, particle, marker, or point location. It never infers units,
resamples data, or converts between point values, averages, moments, and coefficients.
`HostInspectionFrame` groups uniquely named fields for exactly one candidate or
accepted state. `HostInspectionConversion` couples a frame to its interchange report.

Candidate and accepted frames are separate objects. A renderer or asynchronous
publisher may consume them, but renderer handles and serialization methods are outside
the inspection contract.

## Bounded NumPy decoding

`decode_npy_resource` returns an immutable view over the admitted
`BoundedResource.data`; its carrier keeps those bytes alive. `decode_npz_resource`
validates the archive-wide inventory, size limits, checksums, and NPY metadata before
decoding one member at a time. Both routes refuse object arrays and return read-only
arrays. An explicit `np.array(value, copy=True)` is required for mutable storage.

Native array archives preserve their canonical NPY payloads, ZIP bytes, and
collection digests while streaming publication and verifying source stability.
Lifecycle NPZ exports and authorized full-archive support bundles use temporary-file
staging; distributed checkpoint reads use bounded disk-spilling chunk spools.

Native model persistence exposes `save_brep_archive` and `load_brep_archive`
for B-Rep models, and `save_composition_archive` and `load_composition_archive`
for lifecycle compositions.

When the optional `phydrax[meshcore]` companion (`phydrax-meshcore`) is
installed, host file codecs transparently accelerate supported native profiles
while preserving the exact bounded-resource admission, validation, and
`AdapterReport` contracts (falling back to pure-Python codecs when absent):
STEP/IGES bulk geometry extractors, OpenCASCADE `.brep` text parsing and
serialization, OpenFOAM `polyMesh` ASCII/binary readers and writers, Gmsh MSH
4.1/2.2 node/element/entity parsers, STL/OBJ/OFF/PLY surface codecs, VTK/VTKHDF
polyhedral cell stream codecs and cell splitting, NanoVDB 5-4-3 binary
encoding/header decoding/voxel sampling, Urban GIS LOD2 polygon pruning and
ear-clipping triangulation, and hardware-accelerated ASTM E57 CRC-32C checksum
verification.

::: phydrax.interchange.save_brep_archive

---

::: phydrax.interchange.load_brep_archive

---

::: phydrax.interchange.save_composition_archive

---

::: phydrax.interchange.load_composition_archive

## Identity byte streams

Array content fingerprints hash contiguous byte views directly and stage strided
C-order data in bounded chunks. Canonical metadata, byte order, scalar framing, and
the SHA-256 digest remain unchanged. Atomistic surface adapters reuse one transferred
host snapshot for source and evaluation identity. Runtime distribution file hashes
are streamed while retaining mutation detection.

Execution workset preparation streams its original canonical JSON identity rather
than retaining expanded array lists. This does not change `prepared_id`, bucket
ordering, padding, or semantic RNG addressing.

## Cartesian raster cell fields

::: phydrax.interchange.GeospatialCellField

---

::: phydrax.interchange.geospatial_cell_field

Qualified horizontal Cartesian pixel rasters become increasing `(north, east)`
tensor cell averages with validity preserved. Vertical metadata is not required
or consumed by this two-dimensional conversion. Gridline nodes and geographic
coordinates are refused: this adapter does not reproject or reinterpret point samples.


::: phydrax.interchange.AdapterReport

---

::: phydrax.interchange.HostInspectionField

---

::: phydrax.interchange.HostInspectionFrame

---

::: phydrax.interchange.HostInspectionConversion

## File resources and publication

External path adapters use descriptor-relative resource admission. Small inputs use
`BoundedResource`; large seekable inputs use `open_bounded_resource`; directory stores
and multi-file products use `BoundedResourceSet`. External ZIP-compatible containers
must pass `BoundedArchive` preflight before any member is decoded.

Writers stage and validate their actual encoded output before publication.
`PublicationReceipt` and `ResourceSetPublicationReceipt` carry byte-level evidence;
scientific preservation and loss remain in `AdapterReport`.

`format_capabilities()` is deterministic introspection, not extension-based dispatch.
Ambiguous scientific formats require an explicit profile.

::: phydrax.interchange.ResourceLimits

---

::: phydrax.interchange.ResourceManifest

---

::: phydrax.interchange.open_bounded_resource

---

::: phydrax.interchange.ResourceSetLimits

---

::: phydrax.interchange.ResourceSetManifest

---

::: phydrax.interchange.ArchiveLimits

---

::: phydrax.interchange.PublicationReceipt

---

::: phydrax.interchange.ResourceSetPublicationReceipt

---

::: phydrax.interchange.FormatCapability

---

::: phydrax.interchange.format_capabilities

## Structured resource admission

The shared text, finite JSON, XML, pickle-free NumPy, and HDF5 utilities enforce
structural and allocation limits. They do not assign domain semantics.

::: phydrax.interchange.decode_json_resource

---

::: phydrax.interchange.decode_xml_resource

---

::: phydrax.interchange.NumpyFormatLimits

---

::: phydrax.interchange.decode_npy_resource

---

::: phydrax.interchange.decode_npz_resource

---

::: phydrax.interchange.HDF5Limits

---

::: phydrax.interchange.inspect_hdf5_resource

## Laser-envelope HDF5 profile

The bounded laser-envelope adapter implements one exact Cartesian temporal
electric-field profile from the pinned upcoming openPMD LaserEnvelope draft. It
uses the public HDF5 schema through `h5py`, not the LGPL openPMD-api runtime.
Stored code units are converted to SI through the record `unitSI` and the per-axis
`gridUnitSI`, with `unitDimension` and `gridUnitDimension` checked. Other openPMD
standard versions and unsupported geometry, field quantity, axes, units,
polarization, frame, and resource requests fail with a retained `AdapterReport`.
The adapter builds on the shared openPMD HDF5 base, which pins openPMD 1.1.0 for
mesh and particle profiles and the 2.0.0 LaserEnvelope draft for this one, and
completes a bounded structural preflight before reading any payload.

::: phydrax.interchange.OpenPMDLaserEnvelopeProfile

---

::: phydrax.interchange.OpenPMDLaserEnvelopeImportPolicy

---

::: phydrax.interchange.read_openpmd_laser_envelope_hdf5

---

::: phydrax.interchange.write_openpmd_laser_envelope_hdf5

## Particle-track HDF5 profile

The bounded particle-track adapter follows one openPMD 1.1.0 particle species
through an increasing range of group-based iterations and returns
`phydrax.electromagnetics.ChargedTrajectory` lanes with an `AdapterReport`. It
uses the public HDF5 schema through `h5py`, not the openPMD-api runtime.
`OpenPMDParticleTrackSelection` names the species, the iterations (default: every
iteration of the series), and optionally a subset of `uint64` identities.
Particles are matched across iterations by the openPMD `id` record alone and
emitted in ascending identity order, so storage order inside an iteration never
changes the result; each `id` becomes the `(id >> 32, id & 0xffffffff)` identity
words of `ChargedTrajectory`.

The reader requires `id`, `position`, `positionOffset`, `momentum`, `weighting`,
`charge`, and `mass` (dataset or constant record components) with the ED-PIC
`macroWeighted`/`weightingPower` attributes, which convert macroparticle values
to one particle. Every record's `unitDimension` must equal the openPMD dimension
of its quantity in the bound `ElectromagneticScaleContract`; values are converted
through `unitSI` to SI and from SI to the scale's units via `unit_si_map()`.
Sample times are `(time + timeOffset) · timeUnitSI`, and proper velocities are
`momentum / mass`. `result.masses` holds the per-lane rest masses, which
`ChargedTrajectory` does not carry. Refusals raise `OpenPMDParticleTrackError`
with an invalid report:

| Refusal | Status |
|---|---|
| identities missing from a selected iteration, repeated identities, nonmonotonic times, per-particle charge/mass/weighting changing between iterations | `INCONSISTENT_SOURCE` |
| component extents that disagree (truncated records), `unitDimension` mismatch, absent records | `MALFORMED_SOURCE` |
| no `id` record, missing `macroWeighted`/`weightingPower`, fewer than three Cartesian components, staggered position/momentum `timeOffset`, other standard revisions, `fileBased` series | `UNSUPPORTED_REQUIRED_SEMANTIC` |
| HDF5 structure or decoded payload plus canonical lanes above the resource limits or `maximum_decoded_bytes` | `INCONSISTENT_SOURCE` |

The complete HDF5 tree, every selected record's structure and units, the times,
and the decoded-byte budget are checked before any particle payload is read.
The writer stores lanes that share times and are active at every sample, one
iteration per sample, in the scale's units with `unitSI`/`unitDimension` from
`unit_si_map()`, with constant components where all particles agree. The
`proper_accelerations` of a trajectory have no openPMD particle record and are
reported as a declared loss.

::: phydrax.interchange.OpenPMDParticleTrackSelection

---

::: phydrax.interchange.OpenPMDParticleTrackImportPolicy

---

::: phydrax.interchange.read_openpmd_particle_tracks_hdf5

---

::: phydrax.interchange.write_openpmd_particle_tracks_hdf5

## Mesh and PIC-state HDF5 profile

The bounded mesh adapter reads and writes the openPMD 1.1.0 `E`, `B`, `J`, and
`rho` mesh records in `cartesian` and `thetaMode` geometry as
`OpenPMDMeshRecord` values inside one `OpenPMDMeshIteration`. It uses the public
HDF5 schema through `h5py`, not the openPMD-api runtime. Values, grids, and times
are in the units of the bound `ElectromagneticScaleContract`: stored values pass
through the component `unitSI` (grids through `gridUnitSI`, times through
`timeUnitSI`) to SI and from SI to the scale via `unit_si_map()`, and every
record's `unitDimension` must equal its quantity's dimension. Each component
keeps its in-cell `position`, so Yee/Whitney staggering survives the round trip,
and each record keeps its `timeOffset`. Cartesian axes are returned in `x, y, z`
order whatever the stored order (`dataOrder` `C` or `F`). ThetaMode records are
`[2M - 1, N_r, N_z]` arrays of mode planes with `geometryParameters`
`m=<M>;imag=+`: mode 0, then the real and imaginary parts of modes `1 … M - 1`,
so the field at azimuth θ is `F_0 + Σ_m (Re F_m cos mθ + Im F_m sin mθ)`.
`write_openpmd_meshes_hdf5` publishes one iteration exclusively as
`<series>_<iteration>.h5`, a member of the `fileBased` series `<series>_%T.h5`.
Refusals raise `OpenPMDMeshError` with an invalid report:

| Refusal | Status |
|---|---|
| missing or malformed attributes, absent records, component extents that disagree (truncated records), damaged HDF5 images, `unitDimension` mismatch, a thetaMode plane count other than `2m - 1` | `MALFORMED_SOURCE` |
| `cylindrical`, `spherical`, or `other` geometry, `imag=-`, Fortran-ordered thetaMode, axis labels outside `x, y, z` / `r, z`, missing vector components, other standard versions | `UNSUPPORTED_REQUIRED_SEMANTIC` |
| HDF5 structure or decoded payload above the resource limits or `maximum_decoded_bytes` | `INCONSISTENT_SOURCE` |

`OpenPMDPICLayout(plan, scale, particle_masses)` binds an
`ElectromagneticPICPlan` over the periodic 3-D cochain or the reduced 1-D/2-D
field solver; the scale declares the run's code units (its speed of light must
equal the pusher's) and `particle_masses` gives one real particle's rest mass per
species. `write_openpmd_pic_state` publishes one state as `<series>_<step>.h5`:
`E`, `B`, `rho` (and the step's `J` at `timeOffset -dt/2`) on the solver grid
with the cochain edge/face/vertex or reduced cell-centered staggering, and one
species per PIC species in ascending identity order with `id`, a `parentId`
lineage record, `weighting` = macroparticle mass / particle mass, per-particle
`charge` and `mass`, and `momentum` = particle mass × proper velocity at
`timeOffset -dt/2`. Slot bookkeeping, charge-transition history, boundary
ledgers, recorders, and field auxiliary state are declared losses.
`read_openpmd_pic_state` rebuilds a state that continues the run: particles fill
the leading slots in identity order, the identity counter resumes past the
largest id, and wall charge is `rho` minus the deposited particle charge.
Records that contradict the plan (grid, staggering, capacity, particle mass,
non-integral charge numbers) are `INCONSISTENT_SOURCE`; positions off the
iteration time or momenta not at `-dt/2` are `UNSUPPORTED_REQUIRED_SEMANTIC`.

`OpenPMDPICStreamWriter` is the bounded per-step output component of a PIC run:
each `write(step_result, step_size=dt)` whose accepted step is a multiple of
`interval` publishes one complete iteration file atomically; rejected, repeated,
and off-cadence steps publish nothing, and the iteration count and total bytes
are refused before publication once exhausted. ADIOS2 BP4 is an optional provider
route: `OpenPMDADIOS2Provider` pins an openPMD-api `openpmd-pipe` executable,
`convert_openpmd_hdf5_to_adios2` (or the writer's `provider=`) converts a
published member into `<member>.bp`, and `read_openpmd_adios2` converts a BP4
directory back into a bounded HDF5 image for the readers above.

::: phydrax.interchange.OpenPMDMeshRecord

---

::: phydrax.interchange.OpenPMDMeshIteration

---

::: phydrax.interchange.OpenPMDMeshImportPolicy

---

::: phydrax.interchange.read_openpmd_meshes_hdf5

---

::: phydrax.interchange.write_openpmd_meshes_hdf5

---

::: phydrax.interchange.OpenPMDPICLayout

---

::: phydrax.interchange.write_openpmd_pic_state

---

::: phydrax.interchange.read_openpmd_pic_state

---

::: phydrax.interchange.OpenPMDPICStreamWriter

---

::: phydrax.interchange.OpenPMDADIOS2Provider

---

::: phydrax.interchange.convert_openpmd_hdf5_to_adios2

---

::: phydrax.interchange.read_openpmd_adios2


## Layout interchange

`LayoutImportPolicy` decodes a bounded GDSII or OASIS resource under an explicit
`LayoutFormat`, `SpatialCoordinateContract`, `ResourceLimits`, optional top-cell
selection, and declared path-loss policy. `LayoutModel` retains ordered
`LayoutRegion` values with `LayoutLayerKey`, exact occurrence paths, planar
geometry, coordinate contract, and provenance identities. The decoder does not
infer a physical stack or process from layer numbers.

`decode_layout_bytes`, `decode_layout_resource`, and `read_layout` return a
`LayoutImportResult` containing the model, bounded resource manifest, source
digest, and adapter report. `read_layout` requires a trusted root. GDSII/OASIS
dependencies remain optional host boundaries; an unavailable decoder reports
`LayoutAdapterError` rather than substituting a layout.

::: phydrax.interchange.LayoutFormat

---

::: phydrax.interchange.LayoutLayerKey

---

::: phydrax.interchange.LayoutRegion

---

::: phydrax.interchange.LayoutModel

---

::: phydrax.interchange.LayoutImportPolicy

---

::: phydrax.interchange.LayoutImportResult

---

::: phydrax.interchange.LayoutAdapterError

---

::: phydrax.interchange.decode_layout_bytes

---

::: phydrax.interchange.decode_layout_resource

---

::: phydrax.interchange.read_layout

## Bilby result import

`read_bilby_result_json` admits only bounded current plain JSON beneath an
explicit trusted root. It does not decode pickles, reconstruct Python objects,
or execute Bilby.

::: phydrax.interchange.ImportedBilbyResult

::: phydrax.interchange.read_bilby_result_json

## Geospatial qualification

::: phydrax.interchange.GeospatialContract

::: phydrax.interchange.GeospatialTransform

::: phydrax.interchange.QualifiedGeospatialGrid

::: phydrax.interchange.export_geospatial_grid

::: phydrax.interchange.render_geospatial_grid

## SEG-Y

::: phydrax.interchange.SEGYRev1IEEEProfile

::: phydrax.interchange.DecodedSEGY

::: phydrax.interchange.decode_segy_bytes

::: phydrax.interchange.read_segy

## Executed coordinate and time transforms

::: phydrax.interchange.CoordinateTransformPlan

::: phydrax.interchange.CoordinateTransformResult

::: phydrax.interchange.execute_coordinate_transform

::: phydrax.interchange.LeapSecondTable

::: phydrax.interchange.TimeReferenceContract

::: phydrax.interchange.TimeTransform

::: phydrax.interchange.convert_time

## Borehole and planetary coordinates

::: phydrax.interchange.BoreholeTrajectory

::: phydrax.interchange.BoreholeInterval

::: phydrax.interchange.PreparedBoreholeSampling

::: phydrax.interchange.ReferenceBodyContract

::: phydrax.interchange.PlanetaryCoordinateContract

## SEG-Y revision 2

::: phydrax.interchange.SEGYRev2IEEEProfile

::: phydrax.interchange.decode_segy_rev2_bytes

::: phydrax.interchange.decode_segy_rev2_resource

::: phydrax.interchange.read_segy_rev2

## Raster and array formats

::: phydrax.interchange.read_geotiff_grid

::: phydrax.interchange.read_cf_netcdf_grid

::: phydrax.interchange.read_consolidated_zip_zarr_grid

## Seismic waveforms and metadata

::: phydrax.interchange.QualifiedWaveformTrace

::: phydrax.interchange.QualifiedWaveformCollection

::: phydrax.interchange.read_miniseed3

::: phydrax.interchange.read_sac

::: phydrax.interchange.StationXMLMetadata

::: phydrax.interchange.read_stationxml

## Electrical and electromagnetic formats

::: phydrax.interchange.ElectricalTabularSurvey

::: phydrax.interchange.read_electrical_survey_csv

::: phydrax.interchange.MTImpedanceData

::: phydrax.interchange.read_edi_impedance

::: phydrax.interchange.read_emtf_xml_impedance

## Potential-field and geodetic formats

::: phydrax.interchange.ICGEMGravityModel

::: phydrax.interchange.read_icgem_gfc

::: phydrax.interchange.GeomagneticHarmonicModel

::: phydrax.interchange.read_geomagnetic_coefficients

::: phydrax.interchange.SINEXPositionSolution

::: phydrax.interchange.read_sinex_positions

::: phydrax.interchange.RINEXObservationData

::: phydrax.interchange.read_rinex_observations

## Well-log formats

::: phydrax.interchange.QualifiedWellLog

::: phydrax.interchange.read_las_curve

## Optional OpticStudio boundary

The OpticStudio adapter is host-only, lazily imports the optional ZOSPy package,
opens only owned standalone sessions, and rejects unsupported sequential features
before mutating the vendor system.

::: phydrax.interchange.opticstudio.OpticStudioBackend

---

::: phydrax.interchange.opticstudio.OpticStudioAnalysisRequest

---

::: phydrax.interchange.opticstudio.export_sequential_to_opticstudio

---

::: phydrax.interchange.opticstudio.run_opticstudio_analysis

## External design-analysis execution

The aerodynamic and device-design adapters are available as direct modules:

```python
from phydrax.interchange import (
    dafoam,
    geant4_detector_design,
    hfss_design,
    xfoil,
)
```

They are concrete, host-only boundaries around mutable external engines. They are not
Phydrax-native state solvers, do not run under `jit`, `vmap`, `grad`, or another JAX
transformation, and do not provide a mock, cached-success, surrogate-gradient, or
universal-runner fallback. Even an argument-free engine call in a JAX trace is refused;
traced inputs are refused in ordinary host calls. Use the returned detached values only
after the external call has completed.

Every executable is a `PinnedExecutable`: the caller supplies its path, lowercase
SHA-256 digest, release, and license identifier; `source_url` records optional
provenance. Each run hashes an opened regular file and executes that same held
descriptor, preventing pathname replacement between verification and launch.
This pins neither dynamic libraries nor a sandbox. Runs use private directories
with bounded exact-byte inputs, descriptor-held logs, named outputs, and positive
finite timeouts. `ExternalExecutionPolicy` supports only truthful
`trusted-local` direct execution with ordinary host filesystem, process, and
network access; container/sandbox selectors and network denial fail closed
without an enforcing launcher. Large outputs are declared as `PinnedFileOutputs`
file artifacts with a per-file and total byte cap; they are published to a
caller-owned directory with SHA-256 digests only after a successful run, and never
partially. A launch error, timeout, nonzero exit, absent output or artifact, pin
mismatch, or resource-bound violation raises with the bounded run evidence; it never
becomes an optimization penalty or a skipped success.

The repository's parser and boundary tests are not live engine qualifications. The
local development host used for this work has no DAFoam runtime, Windows
AEDT/HFSS installation, or initialized ECCE/Fun4All/Geant4 runtime. Their absence is
a runtime-verification blocker only and **not** a successful qualification. A result
supports only the exact engine, source, dependencies, realization, and profile recorded
by its artifact; third-party tutorial or published results are not Phydrax
certification.

### DAFoam 4.0.3 steady serial primal and total adjoint

`phydrax.interchange.dafoam` accepts a prepared OpenFOAM case as exact bytes under
`0/`, `constant/`, and `system/`; a nonempty geometry-source declaration; canonical
DAFoam options; and every declared design vector. The steady aerodynamic profile is
limited to `DASimpleFoam`, `DARhoSimpleFoam`, or `DARhoSimpleCFoam`, reverse AD,
Krylov/PETSc adjoints, `discipline="aero"`, explicitly declared
`primalMinResTol`, `primalMinResTolDiff`, `checkMeshThreshold`, functions, design
surfaces, and solver/function-participating inputs of the closed
`DAFoamDesignVariableKind` set (`volCoord`, `patchVelocity`, `patchVar`, `field`).
`volCoord` means the complete ordered volume-coordinate vector; the adapter does not
invent a CAD or FFD map. Each design value is an array whose C-order flattening is
DAFoam's input vector; its shape is part of the request identity. The worker
requires `MPI.COMM_WORLD` size one.

Create a `DAFoamRuntime` with `pin_dafoam_runtime`. The reference API is pinned to
[DAFoam v4.0.3](https://github.com/mdolab/dafoam/tree/v4.0.3), and the runtime
requires exactly DAFoam `4.0.3`, a pinned Python executable, an explicit DAFoam
license identifier, the
package directory containing `pyDAFoam.py`, and hashes for both `pyDAFoam.py` and
`mphys/mphys_dafoam.py` plus a built native extension. Supply dependency roots that
cover the used OpenFOAM/DAFoam libraries and OpenMDAO, MPhys, PETSc, MPI,
`mpi4py`, `petsc4py`, and IDWarp installations. Those selected Python/native files
are hashed and rechecked in the worker; system libraries outside the supplied roots
remain unpinned. Runtime identity is bounded by default to 100,000 files and 8 GiB.

`run_dafoam(..., total_adjoint=False)` returns external function values only after
native `checkMesh` and `primalFail`/finite-state acceptance.
`total_adjoint=True` additionally runs OpenMDAO reverse `compute_totals` one
functional at a time and returns `DAFoamTotalDerivative` records plus per-functional
`DAFoamAdjointEvidence`. Totals are shape-preserving (each has its design
variable's declared shape) and, like functions and adjoint evidence, are in
canonical name order. Each evidence record carries state, realized-mesh,
declared-design, and adjoint hashes, PETSc convergence reason, iteration count,
residual norm, and failure text. The worker verifies that state, mesh, and design did
not change between the accepted primal and each total-adjoint evaluation, and the
host verifies those identities again; `DAFoamResult.replay_id` content-addresses
that realization. This is same-realization derivative evidence, not differentiation
through a host process. A failed mesh/primal exposes no function values; a failed or
nonfinite adjoint exposes no total derivatives. `DAFoamResult.require_acceptance()`
raises `DAFoamConvergenceError` rather than accepting either case.

`DAFoamAdjointAction` exposes those totals as a staged host-boundary adjoint
(`ExternalAdjointAction`) in six steps: (1) declare every design variable's shape,
with inputs ordered by name and scalar functions ordered by name; (2)
`stage_primal(*design)` runs the primal and all per-functional totals in one pinned
run; (3) mesh, state, and every adjoint must be accepted, otherwise the stage keeps
the failure and evidence and exposes no outputs; (4) an accepted stage holds the
functions, shape-preserving totals, and the run's `replay_id`; (5)
`apply_adjoint(stage, *ȳ)` refuses a stage of another case, options, runtime, or
realization, and a failed stage; (6) it returns
`Jᵀȳ = Σ_f ȳ[f]·totals[f, var]` for every design variable in its declared shape.

Case bytes and the canonical request have individual hashes and a request identity;
the default combined run-artifact bound is 128 MiB. The qualification entrypoint
generates its NACA0012 case from the public four-digit equation, runs the real steady
primal and totals, then compares the angle total against two independent same-case
central finite-difference solves. Its acceptance bound is
`1e-4 + 0.03 * abs(central_difference)`; the modest generated mesh is not a
mesh-independent aerodynamic-accuracy claim.

```console
PYTHONPATH=. python tools/aerodynamic_design_adapter_benchmarks.py dafoam \
  --python /path/to/python --python-version 3.x.y \
  --package-root /path/to/dafoam/package \
  --dependency-root /path/to/pinned/dependencies
```

::: phydrax.interchange.dafoam
    options:
      members: true

### XFOIL 6.9/6.99 independent operating points and polars

`phydrax.interchange.xfoil` supports only real XFOIL `6.9`/`6.99` viscous,
type-1 fixed-Reynolds/fixed-Mach operating points. `XFOILOperatingPoint` declares
angle in degrees, positive Reynolds number, subsonic Mach number, positive
`ncrit`, and top/bottom transition positions. Geometry is 20–240 finite,
unit-chord `(x, y)` nodes ordered trailing-edge to leading-edge to trailing-edge.
The adapter writes those exact nodes, uses `PCOP` rather than repaneling or
normalizing, saves the realized nodes, and rejects a changed realization.

`run_xfoil_point` starts a fresh executable and boundary layer, without warm start
or retry. It accepts a point only when native PACC output contains exactly one
finite seven-column row with the requested rounded header conditions and angle,
nonnegative drag, and transition positions in `[0, 1]`; a clean process exit is
not convergence. A missing row is represented as
`XFOILPointResult(coefficients=None, converged=False, ...)`, never zeros, NaNs, or
a penalty, and `require_convergence()` raises. `run_xfoil_polar` runs 1–256 such
processes independently in request order, so failure or boundary-layer history at
one point cannot continue into another. It retains each child artifact, exact
operating point, geometry SHA-256, executable identity, and aggregate convergence.
The default per-point output bound is 8 MiB. No derivative capability is claimed.
The executable hash does not cover its dynamic libraries; the inherited host
environment remains trusted and must be part of the operator's qualification. The
benchmark records the XFOIL distribution URL as provenance, but it does not claim a
detached source-tree identity; the executable bytes and observed 6.9/6.99 PACC
header are the execution evidence.

```console
PYTHONPATH=. python tools/aerodynamic_design_adapter_benchmarks.py xfoil \
  --executable /path/to/xfoil --version 6.99 --timeout 120
```

::: phydrax.interchange.xfoil
    options:
      members: true

### HFSS eigenmode/EPR and Q3D

`phydrax.interchange.hfss_design` implements the QDesignOptimizer `0.2.0`
coupled-transmon tutorial at
[Git commit `d4f6ada5ada59b786df1006d53f8f148b364364e`](https://github.com/202Q-lab/QDesignOptimizer/tree/d4f6ada5ada59b786df1006d53f8f148b364364e).
It requires an exclusive licensed Windows host, Python 3.11 or 3.12, and AEDT
2021 R2 or 2022 R2. The caller supplies
separate pinned Python and `ansysedt.exe` executables, exact unit-bearing upstream
design-variable strings, a nonempty source license, and a local checkout whose
selected license, project, lockfile, package, and tutorial bytes match that commit.
The observed Python and AEDT releases must equal their executable declarations.
An already-running AEDT desktop, a different COM-opened executable, multiple AEDT
desktops, or loss of process ownership fails qualification.

The exact Poetry-lock profile of the detached QDesignOptimizer environment is
listed below. These are not dependencies of Phydrax CAD or meshing:

| Distribution | Version | Distribution | Version |
| --- | --- | --- | --- |
| `gdstk` | `0.9.62` | `geopandas` | `1.1.2` |
| `gmsh` | `4.11.1` | `ipykernel` | `7.1.0` |
| `ipython` | `9.10.0` | `matplotlib` | `3.10.8` |
| `numpy` | `1.26.4` | `pandas` | `2.3.3` |
| `pint` | `0.24.4` | `psutil` | `6.1.1` |
| `pyaedt` | `0.23.0` | `pyepr-quantum` | `1.0.0` |
| `pygments` | `2.14.0` | `pyside6` | `6.10.2` |
| `pywin32` | `308` | `pyyaml` | `6.0.3` |
| `qdarkstyle` | `3.1` | `quantum-metal` | `0.7.4` |
| `qutip` | `5.2.3` | `scipy` | `1.15.3` |
| `scqubits` | `4.3.1` | `shapely` | `2.0.7` |

Every distribution version must agree with the detached lockfile. Wheel `METADATA`,
`RECORD`, optional `direct_url.json`, and the installed file manifest/content are
hashed; absent files, more than 100,000 files, or more than 2 GiB of recorded content
per distribution fail. The Python executable, AEDT executable, detached worker,
selected QDesignOptimizer files, complete selected source-tree identity, and
dependency lock identity are recorded. The AEDT executable hash does not claim to
content-pin the installation's dynamic DLLs.

`HFSSDesignProfile` selects tutorial group 1 or 2, exactly two named disjoint mode
windows, at least two adaptive passes, explicit frequency/capacitance convergence
tolerances, and uniquely named targets. The real workflow runs HFSS Eigenmode,
pyEPR, and Q3D; it never substitutes a driven S-parameter analysis. Supported target
quantities are EPR `frequency_hz`, eigenmode `kappa_hz`, EPR `chi_hz`,
EPR `participation`, and signed `capacitance_ff`. Outputs are finite target values,
normalized residuals, labels, mesh-evidence identity, artifacts, and run evidence;
adaptive convergence is numerical evidence, not statistical uncertainty.

Mode identity is the pinned tutorial's upstream target-frequency rank within two
disjoint owner windows, checked independently against eigenmode and EPR frequencies.
It is **not** field-overlap tracking: a crossing, ambiguity, or departure from its
window is rejected. Mesh identity hashes `request.json`, eigenmode and capacitance
adaptive histories, and exported mesh-statistics files. It explicitly does not claim
element-connectivity identity. Both solvers need at least two measured passes and a
finite final percentage delta within the declared tolerance; EPR Kerr and Q3D
capacitance matrices must be finite and symmetric, participation must lie in
`[0, 1]`, and every requested target must exist. Nonfinite, unconverged, identity-
mismatched, dependency-mismatched, or incomplete results raise
`DeviceQualificationError`; they are not returned as residual penalties.

```console
python tools/device_design_adapter_benchmarks.py \
  --engine hfss --config hfss-run.json --output hfss-evidence
```

The JSON config and its relative paths are bounded and traversal-safe. It requires
`source={directory,commit,license_id}`, complete `PinnedExecutable` objects named
`python` and `aedt`, `profile={group,mode_windows_hz,targets,max_passes,`
`frequency_tolerance_percent,capacitance_tolerance_percent}`, and a
`design_variables` mapping. Dependencies are never installed or downloaded. The
default timeout is 3,600 seconds and the default combined artifact bound is 64 MiB.
The command exits nonzero and records failed/unavailable evidence when the runtime
cannot be used.

::: phydrax.interchange.hfss_design
    options:
      members: true

### Fun4All/Geant4 detector tracking and reconstruction

`phydrax.interchange.geant4_detector_design` implements the real
[GYM4DetectorDesign workflow](https://github.com/wmdataphys/GYM4DetectorDesign/tree/bbfd1b8dd10dc36b28ab118aac8af5dbace79296)
pinned to commit `bbfd1b8dd10dc36b28ab118aac8af5dbace79296`: pi-minus generation,
Fun4All/Geant4 geometry and fast Kalman tracking, followed by the upstream ROOT
double-Gaussian resolution reconstruction. It requires a pinned ROOT executable;
exact settings, design, and sPHENIX ROOT field-map bytes; and an initialized
ECCE/Fun4All/Geant4/ROOT host or container with runtime data, an explicit source
license, and a nonempty
`runtime_build_id` identifying that environment/container. The worker records the
observed ROOT and Geant4 releases, random seed, and loaded-library paths. The ROOT
hash alone does not pin runtime libraries, Geant4 data, or calibration resources.

Only `geometry_profile="corrected-silicon-units"` is admissible. Before execution,
the adapter snapshots the pinned `AllMacros` source and performs five mandatory,
ordered, exact-count corrections on detached bytes:

1. in `G4_Barrel_EIC.C`, change
   `void BarrelSetup(PHG4Reco* g4Reco)` to
   `double BarrelSetup(PHG4Reco* g4Reco)` once;
2. in `G4_Barrel_EIC.C`, replace both occurrences of
   `pitch / 10000. / sqrt(12.)` with `pitch / sqrt(12.)` so micrometer pitch is
   not converted twice;
3. in `G4_FST_EIC.C`, replace
   `Form("SI_L%i_THICKNESS", j + 1)]*Units::um` with
   `Form("SI_L%i_THICKNESS", j + 1)] * 9.37 / 100.` once;
4. in `G4_FST_EIC.C`, replace
   `Form("SI_L%i_THICKNESS", j)]*Units::um` with
   `Form("SI_L%i_THICKNESS", j)] * 9.37 / 100.` once; and
5. in `G4_TrackingSupport.C`, replace
   `Form("SI_L%i_THICKNESS", ilyr)] * Units::um` with
   `Form("SI_L%i_THICKNESS", ilyr)] * 9.37 / 100.` once.

Each stage records its path, exact before/after text, required replacement count,
reason, and before/after SHA-256 digests. Execution is refused if a source context
does not exactly match the pin or any known-bad expression remains. The artifact
retains both complete original and corrected source-file identities, both source-tree
identities, the correction ledger, geometry and field-map hashes, runtime identity,
seed, and engine evidence. The corrected geometry semantics are explicit: positions,
radii, and barrel lengths are cm; pitch and disk thickness are micrometers; barrel
thickness is percent radiation length using silicon `X0 = 9.37 cm`.

`GYMDetectorProfile` fixes the reconstruction support to 50 eta/momentum bins over
eta `[-3.4, 3.4]` and momentum `[1, 20]` GeV/c, PDG `-211`, explicit events and
31-bit seed, complete physically ordered geometry, a minimum reconstructed-track
count, and a maximum reduced chi-square. Geant4 overlap diagnostics or abnormal
Fun4All event-loop completion fail before reconstruction. Reconstruction then
requires every bin exactly once, finite positive fitted widths/errors, no histogram
overflow/underflow, sufficient tracks, consistent measured binomial error, and
reduced chi-square within the declared bound. Missing, nonfinite, or unqualified
physics raises with both bounded run records; values are never clipped, imputed, or
turned into penalties.

Accepted outputs include all qualified bins, the aggregated momentum-resolution
percent with propagated disjoint-bin fit diagnostic, Kalman inefficiency with
binomial error, elapsed time, and both simulation/reconstruction artifacts. The
upstream fit error is a chi-square-scaled fit diagnostic, not calibrated observation
noise. The legacy inverse-thickness sum combines reciprocals of unlike native units
(barrel percent-X0 and disk micrometers); it is retained only as
`upstream_inverse_thickness_diagnostic`, explicitly listed in `excluded_costs`, and
is never an accepted objective, cost, or training penalty.

```console
python tools/device_design_adapter_benchmarks.py \
  --engine geant4 --config detector-run.json \
  --output detector-evidence --repeats 3
```

The detector config requires `source={directory,commit,license_id}`, a complete
`root` executable pin, `settings_file`, `design_file`, `field_map_file`, and
`profile={events,seed,runtime_build_id,geometry_profile,minimum_tracks_per_bin,`
`maximum_reduced_chi_squared}`. Repeats increment the declared seed and report
sample repeatability only after every independent run is accepted. The default
timeout is 3,600 seconds and the combined input/log/output bound is 256 MiB. Missing
engines or dependencies yield nonzero failed/unavailable qualification, never a skip.

::: phydrax.interchange.geant4_detector_design
    options:
      members: true

## SLHA particle-spectrum interchange

`phydrax.interchange.hep.parse_slha` performs bounded UTF-8 parsing of generic
`BLOCK` and `DECAY` records. It retains block ordering, scales, original numeric
tokens, comments, unknown block names, decay channels, source digest, and
semantic profile identity. Duplicate entries, inconsistent daughter counts,
nonfinite values, malformed headers, and byte/line/entry overflow are explicit
errors.

`serialize_slha` preserves unknown content semantically; it does not claim
byte-for-byte reproduction. `spectrum_observables_from_slha` extracts only
well-defined MASS pole masses and DECAY total widths with explicit GeV units.
Complex matrices remain separate real/imaginary SLHA blocks rather than being
merged by guesswork.

## Staged external adjoints

No external provider runs inside a JAX transformation (there is no
`pure_callback`). An adjoint-capable provider is an `ExternalAdjointAction`: its
`input_schema` and `output_schema` are `ExternalTensorSpec` entries (exact name,
shape, and dtype), and `action_id` content-addresses the provider, version,
schemas, and configuration. `stage_primal(*inputs)` evaluates the provider eagerly
on concrete values and returns an `ExternalPrimalStage` with read-only detached
inputs and outputs, the provider's realization ID, replay data, evidence IDs,
acceptance status, and a content-addressed `replay_id`. Downstream JAX code
differentiates with respect to the stage outputs; `apply_adjoint(stage, *ȳ)`
returns the input cotangents `Jᵀȳ` formed at exactly the staged realization, and
upstream JAX code continues with its own VJP:

```text
x, pullback = jax.vjp(upstream, theta)
stage = provider.stage_primal(x)
loss, y_bar = jax.value_and_grad(downstream, argnums=(0, 1))(*stage.outputs)
(x_bar,) = provider.apply_adjoint(stage, *y_bar)
(theta_bar,) = pullback(jnp.asarray(x_bar))
```

A stage of another action, an adjoint formed at a different realization (replay
mismatch), and a failed primal are refused with `ValueError`; both calls refuse
every JAX transformation before the provider runs. Providers implement
`_primal(inputs)` and `_adjoint(stage, output_cotangents)`, the latter returning
the input cotangents with the realization ID it replayed. A provider without an
adjoint reports `ExternalDerivativeSupport(route="none", alternatives=...)`,
naming Phydrax derivative-free methods (EKI, evolution strategies, POUNDERS,
differential evolution); none is selected silently.

## Optional energy execution

These host-only boundaries require explicit runtime/version/license provenance.
They do not execute inside JAX transformations or provide surrogate derivatives.
FMI support is synchronous FMI 2.0 Co-Simulation, whose communication variables
bind physical coupling ports for host coupling; HELICS support is value
federation. See [the energy interchange guide](../guides_energy_interchange.md)
for lifecycle, capabilities, unsupported features, and ownership.

::: phydrax.interchange.external_runtime
    options:
      members: true

::: phydrax.interchange.fmi
    options:
      members: true

::: phydrax.interchange.helics
    options:
      members: true

## OpenFOAM polyMesh finite-volume bridge

`unstructured_fv_plan_from_openfoam` translates a validated `OpenFoamImportResult`
into an `OpenFoamFiniteVolumeBridge`, mapping OpenFOAM global face IDs to local
polyhedral/tetrahedral facet rows, aligning `OpenFoamBoundaryPatch` metadata with
`UnstructuredFiniteVolumePlan.patch_names` (including zero-face patches), and
retaining mutual-inverse cell permutations for lossless `volScalarField` and
`volVectorField` conversion.

::: phydrax.interchange.OpenFoamFiniteVolumeBridge

---

::: phydrax.interchange.unstructured_fv_plan_from_openfoam

## NanoVDB sparse-volume export

Host-only zero-dependency encoder and verifier for the standard NanoVDB
(`.nvdb`) 5-4-3 binary sparse-volume layout, supporting `float32`, `float64`,
and `vec3f` grids across `level-set`, `fog-volume`, `staggered`,
`voxel-volume`, and `unknown` classes. See
[the sparse Eulerian flow and NanoVDB guide](../guides_sparse_eulerian_and_meshing.md#nanovdb-nvdb-export)
for end-to-end workflows.

::: phydrax.interchange.NANOVDB_MAGIC_NUMBER

::: phydrax.interchange.NANOVDB_VERSION_MAJOR

::: phydrax.interchange.NANOVDB_VERSION_MINOR

::: phydrax.interchange.NANOVDB_VERSION_PATCH

::: phydrax.interchange.NANOVDB_VERSION

::: phydrax.interchange.NANOVDB_CODEC_NONE

::: phydrax.interchange.NANOVDB_ALIGNMENT

::: phydrax.interchange.NANOVDB_FILE_HEADER_SIZE

::: phydrax.interchange.NANOVDB_FILE_METADATA_SIZE

::: phydrax.interchange.NANOVDB_GRID_DATA_SIZE

::: phydrax.interchange.NANOVDB_TREE_DATA_SIZE

::: phydrax.interchange.NanoVDBGridType

::: phydrax.interchange.NanoVDBGridClass

::: phydrax.interchange.NanoVDBChecksumMode

::: phydrax.interchange.NanoVDBExportPolicy

::: phydrax.interchange.NanoVDBGridSpec

::: phydrax.interchange.NanoVDBHeaderInfo

::: phydrax.interchange.grid_spec_from_halo_blocks

::: phydrax.interchange.grid_spec_from_sparse_voxel_field

::: phydrax.interchange.grid_spec_from_quantized_subgrid_sdf

::: phydrax.interchange.encode_nanovdb_bytes

::: phydrax.interchange.write_nanovdb_file

::: phydrax.interchange.decode_nanovdb_header

::: phydrax.interchange.sample_nanovdb_voxel

## OpenUSD Physics interchange

Bounded-security bidirectional OpenUSD Physics interchange covering
`UsdPhysics`, `OmniPhysicsDeformable`, and selected `PhysxSchema` extensions.
ASCII `.usda` stages are parsed and serialized directly with zero external
dependencies under `trusted_root` and `ResourceLimits` enforcement; binary
`.usdc` and `.usd` stages are capability-gated behind `usd_pxr_availability()`.
See [the OpenUSD Physics interchange guide](../guides_usd_physics.md) for
security rules, semantic accounting, and runnable examples.

::: phydrax.interchange.DEFAULT_USD_PHYSICS_LIMITS

::: phydrax.interchange.USD_PXR_BACKEND_CAPABILITIES

::: phydrax.interchange.usd_pxr_availability

::: phydrax.interchange.UsdPhysicsFormatKind

::: phydrax.interchange.UsdPhysicsUpAxis

::: phydrax.interchange.UsdPhysicsMeshCollisionPolicy

::: phydrax.interchange.UsdPhysicsColliderKind

::: phydrax.interchange.UsdPhysicsJointKind

::: phydrax.interchange.UsdPhysicsDriveType

::: phydrax.interchange.UsdPhysicsDeformableKind

::: phydrax.interchange.UsdPhysicsAttachmentKind

::: phydrax.interchange.UsdPhysicsTendonAttachmentRole

::: phydrax.interchange.UsdPhysicsAdapterError

::: phydrax.interchange.UsdPhysicsPolicy

::: phydrax.interchange.UsdPhysicsSceneSettings

::: phydrax.interchange.UsdPhysicsMaterialSpec

::: phydrax.interchange.UsdPhysicsSdfCollisionSpec

::: phydrax.interchange.UsdPhysicsColliderSpec

::: phydrax.interchange.UsdPhysicsBodySpec

::: phydrax.interchange.UsdPhysicsJointLimitSpec

::: phydrax.interchange.UsdPhysicsDriveEnvelopeSpec

::: phydrax.interchange.UsdPhysicsJointDriveSpec

::: phydrax.interchange.UsdPhysicsJointSpec

::: phydrax.interchange.UsdPhysicsMimicSpec

::: phydrax.interchange.UsdPhysicsFixedTendonAxisSpec

::: phydrax.interchange.UsdPhysicsFixedTendonSpec

::: phydrax.interchange.UsdPhysicsSpatialTendonAttachmentSpec

::: phydrax.interchange.UsdPhysicsSpatialTendonSpec

::: phydrax.interchange.UsdPhysicsDeformableMaterialSpec

::: phydrax.interchange.UsdPhysicsDeformableSpec

::: phydrax.interchange.UsdPhysicsAttachmentSpec

::: phydrax.interchange.UsdPhysicsElementFilterSpec

::: phydrax.interchange.UsdPhysicsSceneDocument

::: phydrax.interchange.UsdPhysicsSourceEvidence

::: phydrax.interchange.UsdPhysicsReadResult

::: phydrax.interchange.UsdPhysicsWriteResult

::: phydrax.interchange.UsdPhysicsDeformableAdaptation

::: phydrax.interchange.read_usd_physics

::: phydrax.interchange.write_usd_physics

::: phydrax.interchange.adapt_usd_physics_robot

::: phydrax.interchange.adapt_usd_physics_deformable

::: phydrax.interchange.usd_physics_document_from_robot

::: phydrax.interchange.usd_physics_document_from_deformable

## Strict vertical-datum geodesy and three-tier external transport

See the [Urban Digital Twins Guide](../guides_urban_digital_twins.md) and
[Geospatial Interchange Guide](../guides_geospatial_interchange.md).

::: phydrax.interchange.VerticalDatumMode

---

::: phydrax.interchange.ExternalTransport

---

::: phydrax.interchange.ExternalTransportNegotiationPolicy

---

::: phydrax.interchange.ExternalTransportSelection

---

::: phydrax.interchange.negotiate_external_transport

## Urban vector GIS-to-3D scene synthesis

::: phydrax.interchange.DEFAULT_URBAN_GIS_LIMITS

---

::: phydrax.interchange.UrbanSourceKind

---

::: phydrax.interchange.UrbanWindowCoordinateKind

---

::: phydrax.interchange.CityGMLSurfaceKind

---

::: phydrax.interchange.FootprintVertexDim

---

::: phydrax.interchange.SemanticRingVertexDim

---

::: phydrax.interchange.UrbanGISAdapterError

---

::: phydrax.interchange.citygml_surface_to_itu_material

---

::: phydrax.interchange.UrbanBoundingWindow

---

::: phydrax.interchange.UrbanSemanticSurface

---

::: phydrax.interchange.UrbanBuildingFootprint

---

::: phydrax.interchange.UrbanSceneBuilderPolicy

---

::: phydrax.interchange.UrbanSceneDocument

---

::: phydrax.interchange.UrbanSceneBuildResult

---

::: phydrax.interchange.UrbanSceneBuilderPlan

---

::: phydrax.interchange.read_geojson_buildings

---

::: phydrax.interchange.read_citygml_buildings

---

::: phydrax.interchange.read_osm_xml_buildings

## OpenUSD RF scene interchange

::: phydrax.interchange.DEFAULT_USD_RF_LIMITS

---

::: phydrax.interchange.UsdRFFormatKind

---

::: phydrax.interchange.UsdRFUpAxis

---

::: phydrax.interchange.UsdRFVertexDim

---

::: phydrax.interchange.UsdRFTriangleDim

---

::: phydrax.interchange.UsdRFVegetationDim

---

::: phydrax.interchange.UsdRFAdapterError

---

::: phydrax.interchange.UsdRFGeoreference

---

::: phydrax.interchange.UsdRFMeshPrim

---

::: phydrax.interchange.UsdRFVegetationInstance

---

::: phydrax.interchange.UsdRFSceneDocument

---

::: phydrax.interchange.encode_usd_rf_usda

---

::: phydrax.interchange.read_usd_rf_scene

---

::: phydrax.interchange.write_usd_rf_scene

## Mitsuba XML scene interchange

::: phydrax.interchange.DEFAULT_MITSUBA_LIMITS

---

::: phydrax.interchange.MitsubaShapeKind

---

::: phydrax.interchange.MitsubaMeshFormat

---

::: phydrax.interchange.MitsubaBSDFKind

---

::: phydrax.interchange.MitsubaEndpointKind

---

::: phydrax.interchange.MitsubaVertexDim

---

::: phydrax.interchange.MitsubaTriangleDim

---

::: phydrax.interchange.MitsubaAdapterError

---

::: phydrax.interchange.MitsubaTransform

---

::: phydrax.interchange.MitsubaRadioMaterial

---

::: phydrax.interchange.MitsubaShapeEntry

---

::: phydrax.interchange.MitsubaEndpointMetadata

---

::: phydrax.interchange.MitsubaSceneDocument

---

::: phydrax.interchange.read_mitsuba_scene

---

::: phydrax.interchange.write_mitsuba_scene

## Apache Parquet columnar interchange

::: phydrax.interchange.DEFAULT_PARQUET_LIMITS

---

::: phydrax.interchange.PARQUET_BACKEND_CAPABILITIES

---

::: phydrax.interchange.ParquetCompression

---

::: phydrax.interchange.ParquetAdapterError

---

::: phydrax.interchange.parquet_pyarrow_availability

---

::: phydrax.interchange.ParquetTableRecord

---

::: phydrax.interchange.read_parquet_table

---

::: phydrax.interchange.write_parquet_table

## CPHD 1.1.0 and SigMF RF recordings

::: phydrax.interchange.DEFAULT_RF_RECORDING_LIMITS

---

::: phydrax.interchange.CPHDDomainType

---

::: phydrax.interchange.CPHDSignalFormat

---

::: phydrax.interchange.SigMFDatatype

---

::: phydrax.interchange.RFRecordingAdapterError

---

::: phydrax.interchange.CPHDChannelData

---

::: phydrax.interchange.CPHDRecord

---

::: phydrax.interchange.encode_cphd_bytes

---

::: phydrax.interchange.decode_cphd_bytes

---

::: phydrax.interchange.read_cphd

---

::: phydrax.interchange.write_cphd

---

::: phydrax.interchange.SigMFCapture

---

::: phydrax.interchange.SigMFAnnotation

---

::: phydrax.interchange.SigMFRecord

---

::: phydrax.interchange.read_sigmf

---

::: phydrax.interchange.write_sigmf
