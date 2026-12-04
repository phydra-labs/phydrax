# File resources, interchange, and native persistence

Phydrax separates physical file handling, external-format conversion, and native
scientific persistence. A file extension is never sufficient evidence of scientific
meaning.

## Ownership

- `phydrax.interchange` owns admission of external bytes and resource sets, explicit
  format profiles, provider boundaries, and semantic conversion evidence.
- `phydrax.lifecycle` owns native checkpoints, results, model records, revisions,
  repositories, retention, and rollback.
- `phydrax.export` owns deployment products such as ONNX and IREE while using the
  common publication substrate.
- The canonical JSON-plus-NPY array archive is a native container implementation. It
  is not a generic replacement for standards such as HDF5, NetCDF, VTK, DICOM, or
  SEG-Y.

VTK, VTU, XDMF, NIfTI, Touchstone, and similar products are external projections.
They must not be the only copy of restart state.

## Resource carriers

`BoundedResource` retains a small exact resource in memory. `open_bounded_resource`
provides a context-managed seekable stream for larger single files while retaining an
exact `ResourceManifest`. Both routes:

- walk beneath an explicit trusted root by directory descriptor;
- reject traversal, symbolic links, and special files;
- enforce encoded-byte bounds;
- hash the exact source bytes;
- detect file or path-component changes during admission.

`BoundedResourceSet` and `ResourceSetManifest` extend the same rules to directory
stores and multi-file artifacts. Member paths are canonical, regular, deterministic,
and individually checksummed. Aggregate limits cover bytes, members, and nesting.

`BoundedArchive` preflights external ZIP-compatible containers. It rejects duplicate
canonical names, traversal, links, encryption, unsupported compression, excessive
expansion ratios, and member or aggregate size violations. This route is used for
external containers such as FMUs and NPZ-shaped inputs. Native array archives retain
their stricter canonical encoding.

## Structural decoders

The interchange layer provides reusable structural admission without assigning domain
meaning:

- finite duplicate-free JSON;
- bounded UTF-8 or ASCII text;
- XML with DTD and entity semantics disabled;
- pickle-free NPY and NPZ with header, dtype, shape, rank, and element preflight;
- HDF5 object, link, dataset, dtype, filter, attribute, and logical-byte inspection.

NPY decoding returns a read-only view backed by the immutable resource bytes;
request an explicit NumPy copy if mutation is required. NPZ decoding preflights
the complete inventory, checksums, headers, and aggregate element limits before
decoding members individually. It does not retain a second mapping of every
decompressed member.

Native array archives hash and count canonical NPY payloads before publication,
then stream the same encoding into stored ZIP members and verify each second-pass
digest. Source mutation refuses publication without replacing the destination.
Archive bytes, collection digests, and deterministic member metadata are unchanged.
Lifecycle NPZ exports stage directly to a file; explicitly authorized full support
bundles use a bounded, descriptor-verified temporary snapshot rather than retaining
the complete archive as bytes. Checkpoint restore hashes chunks incrementally through
a one-MiB disk-spilling spool, loads each admitted shard once, and returns read-only
host arrays.

Format adapters remain responsible for units, frames, axes, topology, field
association, validity, uncertainty, support, status, and provenance.

## Publication

External writers stage output, close it, enforce encoded bounds, reopen and validate
the actual encoded representation, synchronize it, and only then publish it.

`PublicationReceipt` records the durable byte identity of one file.
`ResourceSetPublicationReceipt` records every member and the aggregate identity of one
immutable bundle generation. Bundle publication is exclusive by default. Explicit
replacement uses a native atomic directory exchange and fails closed on hosts without
that capability; the displaced generation is removed only after the exchange commits.

This distinction matters for VMFB bundles, operator artifacts, XDMF/HDF5 products,
PVD/PVTU collections, SONATA, Zarr, and similar resource sets. Atomic replacement of
individual files is not a transaction over a bundle.

## Semantic conversion evidence

`AdapterReport` describes scientific conversion, not filesystem behavior. It records:

- source and target profiles;
- coordinate and representation mappings;
- preserved capabilities and fields;
- assumptions;
- explicit losses and waivers;
- refusal or failure status.

Resource manifests and publication receipts compose with the report but do not replace
it.

## Format capabilities

`format_capabilities()` returns a deterministic immutable catalog of implemented
profiles. Each `FormatCapability` declares:

- an exact `AdapterFormatProfile`;
- scientific domain;
- extension hints;
- carrier kind;
- implemented directions;
- optional provider dependency;
- preserved capabilities and known losses.

The catalog is introspection only. It is deliberately not a plugin registry or a
`load(path)` dispatcher. Ambiguous formats require an explicit profile. In particular,
`.msh`, `.xml`, `.h5`, and `.json` do not identify one scientific contract.

A `dependency` of `None` indicates a built-in native codec with zero optional
extras (including FMI 2.0, CfRadial, SAC, StationXML, RINEX, CWLS LAS well logs,
uncompressed LAS 1.0–1.4 lidar, ASTM E57, Triton XTF, and NIfTI/MGH/MGZ). When
non-`None`, the dependency hint names the canonical optional extra (such as
`geo`, `grib`, `imaging`, `layout`, `pygmt`, `root`, `rosbag`, `iree`, or
`onnx-export`); system-library bridges such as `grib` (`libeccodes`) or `pygmt`
(GMT and Ghostscript) additionally require their host system runtime. Compressed
[LAZ](guides_lidar.md#las-boundary) must be decompressed to LAS 1.0–1.4 before
admission.

## Mesh and visualization files

`MeshFileProfile` declares the supported native mesh codecs and their directions.
Phydrax reads and writes supported profiles of CGNS/HDF5, Exodus II, Gmsh MSH,
OBJ, OFF, OpenFOAM `polyMesh`, PLY, STL, legacy VTK, VTKHDF, VTU, and XDMF.
TetGen resource sets are read-only. Gmsh MSH and TetGen identify file formats;
neither codec invokes a mesher.

Single-file mesh exports are staged, decoded again through the declared codec,
and compared against coordinates, connectivity, and fields before publication.
Multi-file profiles such as XDMF and OpenFOAM `polyMesh` publish a complete
bounded resource set. An unsupported profile does not select another codec.

When `phydrax[meshcore]` (`phydrax-meshcore`) is installed, native C++20 codecs
transparently accelerate STEP/IGES bulk geometry extractors, OpenCASCADE `.brep`
text parsing and serialization, OpenFOAM `polyMesh` ASCII/binary codecs, Gmsh
MSH 4.1/2.2 parsers, STL/OBJ/OFF/PLY surface codecs, VTK/VTKHDF polyhedral cell
streams, NanoVDB binary encoding/header decoding/voxel sampling, Urban GIS
polygon pruning and triangulation, and hardware-accelerated ASTM E57 CRC-32C
checksums while preserving identical bounded-resource limits and deterministic
pure-Python fallbacks.

Use geometry-appropriate VTK-family products:

- VTU for unstructured cells;
- VTP for surfaces, lines, or particles;
- VTI, VTR, or VTS for structured grids;
- PVTU for partitioned pieces;
- PVD for temporal collections;
- XDMF/HDF5 for large temporal arrays.

The currently qualified writer path is intentionally narrower than the entire VTK
family. Unsupported profiles fail explicitly.

The native VTKHDF unstructured-grid reader validates temporal point and cell
field offset vectors once per file, then reads each selected row span and keeps
all component axes. Shared offsets can reuse the same stored tuples. Fields
without an offset use the geometry's span for moving grids; for static grids
the same unsliced data is reused within the read. Moving-grid global IDs are
read from their geometry spans and remain integer-validated. An invalid span
refuses the file rather than clipping the read.

This reduces logical array reads, not necessarily physical I/O: HDF5 may read
and decompress entire chunks for a span. Single-resource admission, source
digest verification, and refusal of external links and virtual datasets still
apply.

## Sparse volumes (NanoVDB) and OpenUSD Physics scenes

Phydrax includes two additional host-only resident-file interchange profiles in
`format_capabilities()` built directly on the shared bounded-resource and
atomic-publication contracts:

| Catalog profile | Extensions | Carrier | Optional provider | Guide |
| --- | --- | --- | --- | --- |
| `nanovdb` (`nanovdb-32.7-leaf-pruned`) | `.nvdb` | `RESIDENT_FILE` | None (built-in) | [Sparse Eulerian flow, particle surface meshing, and NanoVDB export](guides_sparse_eulerian_and_meshing.md#nanovdb-nvdb-export) |
| `usd-physics` (`usd-physics-omniphysics-deformable`) | `.usda`, `.usdc`, `.usd` | `RESIDENT_FILE` | Optional `pxr` (`usd-core`) for binary `.usdc`/`.usd` only | [OpenUSD Physics interchange](guides_usd_physics.md) |

### NanoVDB sparse-volume export (`.nvdb`)

`phydrax.interchange` serializes Phydrax sparse fields
(`HaloSparseBlockTopologyState`, `SparseVoxelField`, and
`PreparedQuantizedSubgridSDF`) into standard NanoVDB 5-4-3 binary grids
(`"float32"`, `"float64"`, and `"vec3f"` across level-set, fog-volume,
staggered, and voxel-volume classes) with zero external dependencies.
`encode_nanovdb_bytes` and `write_nanovdb_file` perform optional leaf pruning,
CRC32 checksums, and atomic `publish_bytes` publication returning a
`PublicationReceipt`; `decode_nanovdb_header` and `sample_nanovdb_voxel` verify
headers, bounding boxes, checksums, and binary-tree lookups. See
[the sparse Eulerian flow and NanoVDB guide](guides_sparse_eulerian_and_meshing.md#nanovdb-nvdb-export)
for full details.

### OpenUSD Physics interchange (`.usda`, `.usdc`, `.usd`)

`phydrax.interchange` provides a bounded-security bidirectional OpenUSD Physics
adapter covering `UsdPhysics`, `OmniPhysicsDeformable`, and selected
`PhysxSchema` extensions (mimic joints, fixed and spatial tendons, drive
performance envelopes, and SDF mesh collisions):

- **Tier 1 (`.usda`)** uses a built-in zero-dependency bounded ASCII parser and
  canonical deterministic serializer.
- **Tier 2 (`.usdc`/`.usd`)** gates binary stage I/O behind
  `usd_pxr_availability()` without eager `pxr` imports, failing closed with
  `AdapterStatus.OPTIONAL_DEPENDENCY_UNAVAILABLE` when `usd-core` is absent.
- Every filesystem read enforces `trusted_root` confinement and
  `ResourceLimits` (`DEFAULT_USD_PHYSICS_LIMITS`), refusing symlink and `..`
  sublayer/reference/payload escapes; every file write publishes atomically
  through `publish_bytes` with a `PublicationReceipt`.
- `adapt_usd_physics_robot` and `adapt_usd_physics_deformable` lower scenes
  into `NativeRobotModel` and XPBD deformable plans with fail-closed
  `AdapterReport` / `AdapterWaiver` accounting; `usd_physics_document_from_robot`
  and `usd_physics_document_from_deformable` support canonical round-trip
  export. See [the OpenUSD Physics guide](guides_usd_physics.md) for the full
  contract and runnable workflows.

## Native checkpoints and results

Durable accepted state uses lifecycle records. `CheckpointManifest` binds exact array
shards, payload digests, byte counts, analysis identity, numeric revision, execution
identity, diagnostics, and the completion boundary. `ResultManifest` binds named
fields, payload checksums, units, sampled semantics, evidence, and diagnostics.

Disposable caches may use atomic canonical archives and treat corruption as a miss.
They do not become lifecycle evidence merely because they contain arrays.

Exact-resume Equinox products remain template-bound. Their state bytes are
content-addressed and their JSON manifest is the commit boundary. Portable model
artifacts continue to use explicit architecture recipes and safe leaf codecs.

## Deliberate direct-I/O exceptions

Direct file primitives remain only where the surrounding component owns the physical
format or the path is an isolated provider workspace:

- the native array archive owns its ZIP and NPY encoding;
- lifecycle repositories own provider-specific POSIX and object-store transactions;
- HDF5 output plans own appendable inspection-series groups and completion markers;
- external-runtime workers read and write only their bounded private staging roots;
- third-party providers receive immutable staged files when they cannot consume a
  descriptor-backed stream;
- packaged worker bytes and distribution metadata are trusted installation-identity
  inputs;
- cache files use atomic publication and treat corruption as a miss.

Application-level external paths, native checkpoints, deployment bundles, mesh
exports, and rights-governed references do not qualify for these exceptions.


## Adding a format

A new file format requires all of the following:

1. A real Phydrax consumer and native target contract.
2. An exact format/profile and implemented direction.
3. A carrier and finite resource policy.
4. Magic or schema validation independent of the extension.
5. Bounds before allocation, decompression, or provider invocation.
6. Explicit mappings for units, frames, axes, identities, validity, and status.
7. An `AdapterReport` covering preservation and loss.
8. Resource or publication evidence.
9. Corruption and capacity behavior.
10. A real or standards-faithful fixture and an actual-codec round trip for writers.

Opaque vendor databases, Python pickles, framework checkpoints that import arbitrary
code, and hidden network fetching remain outside the core decoder surface.
