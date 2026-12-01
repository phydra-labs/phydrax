# OpenUSD Physics interchange

Phydrax provides a bounded-security, bidirectional OpenUSD Physics interchange
adapter in `phydrax.interchange` covering `UsdPhysics`,
`OmniPhysicsDeformable`, and selected `PhysxSchema` extensions. A built-in
zero-dependency `.usda` codec handles ASCII stages directly on host, while
binary `.usdc` and `.usd` files are capability-gated through optional `pxr`
without eager imports or leaked vendor stage handles.

## Architecture map

| Concern | Public owner | Principal contracts |
| --- | --- | --- |
| Bounded admission, limits & policy | `phydrax.interchange` | `UsdPhysicsPolicy`, `DEFAULT_USD_PHYSICS_LIMITS`, `ResourceLimits`, `ResourceManifest`, `PublicationReceipt`, `UsdPhysicsAdapterError` |
| Two-tier stage I/O & optional `pxr` probe | `phydrax.interchange`, `phydrax.backends` | `read_usd_physics`, `write_usd_physics`, `UsdPhysicsReadResult`, `UsdPhysicsWriteResult`, `UsdPhysicsFormatKind`, `usd_pxr_availability`, `USD_PXR_BACKEND_CAPABILITIES`, `BackendAvailability` |
| Canonical scene document & specs | `phydrax.interchange` | `UsdPhysicsSceneDocument`, `UsdPhysicsSceneSettings`, `UsdPhysicsBodySpec`, `UsdPhysicsColliderSpec`, `UsdPhysicsMaterialSpec`, `UsdPhysicsSdfCollisionSpec`, `UsdPhysicsJointSpec`, `UsdPhysicsJointLimitSpec`, `UsdPhysicsJointDriveSpec`, `UsdPhysicsDriveEnvelopeSpec`, `UsdPhysicsMimicSpec`, `UsdPhysicsFixedTendonSpec`, `UsdPhysicsSpatialTendonSpec`, `UsdPhysicsDeformableSpec`, `UsdPhysicsDeformableMaterialSpec`, `UsdPhysicsAttachmentSpec`, `UsdPhysicsElementFilterSpec` |
| Semantic accounting & provenance | `phydrax.interchange` | `AdapterReport`, `AdapterStatus`, `AdapterLoss`, `AdapterWaiver`, `require_lossless`, `UsdPhysicsSourceEvidence`, `UsdPhysicsMeshCollisionPolicy` |
| Native robotics & deformable lowering | `phydrax.interchange`, `phydrax.applications.robotics`, `phydrax.applications.solid_mechanics` | `adapt_usd_physics_robot`, `usd_physics_document_from_robot`, `adapt_usd_physics_deformable`, `usd_physics_document_from_deformable`, `UsdPhysicsDeformableAdaptation`, `RobotAdaptation`, `NativeRobotModel`, `XPBDTetrahedralPlan`, `XPBDShellClothPlan` |

## Bounded-security admission and atomic publication

Every filesystem read flows through `read_bounded_resource` under explicit
directory confinement and resource bounds:

- **`trusted_root` confinement**: Pass `UsdPhysicsPolicy(trusted_root=...)`
  whenever reading from disk. All file opens walk beneath `trusted_root` via
  directory descriptors.
- **Traversal, symlink, and URI refusal**: Relative `..` path escapes,
  absolute paths outside `trusted_root`, remote URIs (such as `https://...`),
  and symbolic links—whether passed directly or referenced through `subLayers`,
  `references`, or `payload`—are refused fail-closed with
  `UsdPhysicsAdapterError` (`AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC`).
  Relative sublayers and references that remain strictly beneath `trusted_root`
  are admitted unless `allow_external_layers=False`.
- **Resource bounds (`ResourceLimits`)**: `DEFAULT_USD_PHYSICS_LIMITS` bounds
  encoded bytes (`max_bytes = 16 MiB`), prim nesting depth (`max_depth = 64`),
  prim count (`max_prims` / `max_nodes = 100_000`), attribute count
  (`max_attributes = 500_000`), and accumulated loss entries
  (`max_losses = 4_096`). Exceeding any bound fails closed with
  `UsdPhysicsAdapterError` (`AdapterStatus.MALFORMED_SOURCE`).
- **Atomic file publication**: Passing a destination path to
  `write_usd_physics(document, destination, mode=...)` verifies the encoded
  byte budget and publishes via `publish_bytes`, returning a durable
  `PublicationReceipt` (`content_sha256`, `size_bytes`, `replaced_existing`).
  The default `mode="exclusive"` refuses to overwrite existing files
  (`FileExistsError`); `mode="atomic_replace"` replaces the target atomically.

## Two-tier `.usda` codec and optional `pxr` binary boundary

### Tier 1: Zero-dependency `.usda` reader and writer

Phydrax implements a bounded, fail-closed ASCII `.usda` lexer, recursive-descent
parser, and deterministic canonical serializer requiring no `usd-core`
installation:

- **Stage units, axes, and scene settings**: Reads `defaultPrim`,
  `metersPerUnit` (scaling lengths, poses, and gravity magnitude to SI meters),
  `upAxis` (`"X"`, `"Y"`, or `"Z"`), and `PhysicsScene` gravity direction and
  magnitude. Angular joint limits and drives are converted cleanly between USD
  Physics degrees and SI radians.
- **`UsdPhysics` rigid bodies, colliders, and joints**:
  - Bodies & articulations: `PhysicsRigidBodyAPI`, `PhysicsMassAPI`,
    `PhysicsArticulationRootAPI`, and `PhysxArticulationAPI`.
  - Colliders & materials: `PhysicsCollisionAPI`, `PhysicsMaterialAPI`,
    `PhysxMaterialAPI` (torsional and rolling friction),
    `PhysicsMeshCollisionAPI`, and `PhysicsFilteredPairsAPI` across `"sphere"`,
    `"capsule"`, `"cube"`, `"cylinder"`, `"cone"`, and `"mesh"` shapes.
  - Joints: `PhysicsFixedJoint`, `PhysicsRevoluteJoint`,
    `PhysicsPrismaticJoint`, `PhysicsSphericalJoint`, `PhysicsDistanceJoint`,
    and `PhysicsD6Joint` with linear/angular limits, drives (`"force"` or
    `"acceleration"`), and `PhysxJointAPI` armature, friction, damping, and
    maximum joint velocity.
- **Selected `PhysxSchema` extensions**:
  - **Mimic joints (`PhysxMimicJointAPI`)**: `UsdPhysicsMimicSpec` preserves
    gearing, offset, and compliant natural frequency and damping ratio.
  - **Fixed and spatial tendons**: `PhysxTendonAxisRootAPI` /
    `PhysxTendonAxisAPI` (`UsdPhysicsFixedTendonSpec`) and
    `PhysxTendonAttachmentRootAPI` / `PhysxTendonAttachmentAPI` /
    `PhysxTendonAttachmentLeafAPI` (`UsdPhysicsSpatialTendonSpec`) preserve
    rest lengths, stiffness, damping, limits, and attachment trees.
  - **Drive performance envelopes (`PhysxDrivePerformanceEnvelopeAPI`)**:
    `UsdPhysicsDriveEnvelopeSpec` preserves `max_actuator_velocity`,
    `velocity_dependent_resistance`, and `speed_effort_gradient`.
  - **Signed-distance mesh collision (`PhysxSDFMeshCollisionAPI`)**:
    `UsdPhysicsSdfCollisionSpec` preserves SDF resolution, subgrid resolution,
    subgrid quantization bit depth, and narrow-band thickness.
- **`OmniPhysicsDeformable`**:
  - Volumetric tetrahedral bodies (`TetMesh` with `OmniPhysicsDeformableBodyAPI`
    and `OmniPhysicsVolumeDeformableSimAPI`) and surface cloth meshes (`Mesh`
    with `OmniPhysicsSurfaceDeformableSimAPI`), skinned child render meshes, and
    material schemas (`OmniPhysicsDeformableMaterialAPI` and
    `OmniPhysicsSurfaceDeformableMaterialAPI`).
  - Attachments (`OmniPhysicsAttachment` across `"vtx-tet"`, `"vtx-tri"`,
    `"vtx-xform"`, `"tet-xform"`, `"tri-xform"`, and `"vtx-vtx"`) and
    element-level collision filters (`OmniPhysicsElementCollisionFilterAPI`).

### Tier 2: Optional binary `.usdc` and `.usd` via `pxr`

Binary `.usdc` (identified by the `PXR-USDC` magic header) and `.usd` files are
capability-gated through `usd_pxr_availability()` and
`USD_PXR_BACKEND_CAPABILITIES`:

- `pxr` is never imported at module load time, and no `pxr.Usd.Stage` handle is
  retained past the `read_usd_physics` / `write_usd_physics` boundary.
- When `usd-core` (`pxr.Usd`) is unavailable, attempting to read or write
  binary `.usdc` or `.usd` fails closed with `UsdPhysicsAdapterError` whose
  `status` is `AdapterStatus.OPTIONAL_DEPENDENCY_UNAVAILABLE`.

## Semantic accounting and fail-closed waivers

Every read, write, and lowering call returns an `AdapterReport` paired with
`UsdPhysicsSourceEvidence` (recording `source_content_sha256`,
`resource_manifest`, `format_kind`, `meters_per_unit`, `up_axis`,
`gravity_vector`, `document_id`, and entity counts):

- **Lossless enforcement**: Call `require_lossless(report)` or pass
  `UsdPhysicsPolicy(require_lossless=True)` to refuse any non-lossless
  conversion, even when waivers are present.
- **Mesh collision policy (`UsdPhysicsMeshCollisionPolicy`)**:
  - `"convex-hull"` (default): Cooks convex triangle meshes losslessly to
    ConvexCore polytopes. Non-convex meshes emit an `AdapterLoss`
    (`category="transformed"`, `changes_interpretation=True`) and fail closed
    unless explicitly waived.
  - `"subgrid-sdf"`: Cooks mesh colliders losslessly into
    `PreparedQuantizedSubgridSDF` using either the prim's
    `UsdPhysicsSdfCollisionSpec` or `UsdPhysicsPolicy.subgrid_sdf_plan`.
  - `"reject"`: Refuses mesh colliders with
    `AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC`.
- **Unsupported schemas and exact waivers**: Unrecognized API schemas or
  unsupported features raise `UsdPhysicsAdapterError` retaining the full
  `AdapterReport` on `error.report`. Passing an exact
  `AdapterWaiver(loss, justification)` transitions the report to
  `AdapterStatus.DECLARED_LOSS`. Stale or unused waivers always fail closed so
  suppressed warnings cannot drift silently.

## Lowering and round-trip export

- **Robotics (`adapt_usd_physics_robot` / `usd_physics_document_from_robot`)**:
  Lowers a USD scene into `RobotAdaptation[UsdPhysicsSourceEvidence]`, building
  a spanning-forest `NativeRobotModel` with reduced articulations, closed-loop
  joints, joint drives and performance envelopes, compliant mimic couplings,
  fixed and spatial tendons, and ConvexCore / Subgrid SDF collision geometry.
  `usd_physics_document_from_robot(model, ...)` converts a `NativeRobotModel`
  back into a canonical `UsdPhysicsSceneDocument` for deterministic
  `write_usd_physics` serialization.
- **Deformables (`adapt_usd_physics_deformable` /
  `usd_physics_document_from_deformable`)**: Lowers `OmniPhysicsDeformable`
  scenes into `UsdPhysicsDeformableAdaptation` containing
  `XPBDTetrahedralPlan` / `TetrahedralSkinningPlan` pairs,
  `XPBDShellClothPlan` / `SurfaceSkinningPlan` pairs,
  `UnifiedDeformableAttachmentPlan` bindings, and an optional
  `DeformableElementFilterPlan`. `usd_physics_document_from_deformable(...)`
  serializes native XPBD plans back to a canonical `UsdPhysicsSceneDocument`.

## Quickstart examples

### Bounded `.usda` robot lowering, atomic publication, and round-trip

```python
import tempfile
from pathlib import Path

from phydrax.interchange import (
    AdapterStatus,
    UsdPhysicsPolicy,
    adapt_usd_physics_robot,
    read_usd_physics,
    require_lossless,
    usd_physics_document_from_robot,
    usd_pxr_availability,
    write_usd_physics,
)

PENDULUM_USDA = """#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1.0
    upAxis = "Z"
)

def Xform "World"
{
    def PhysicsScene "PhysicsScene"
    {
        vector3f physics:gravityDirection = (0, 0, -1)
        float physics:gravityMagnitude = 9.81
    }

    def Xform "Anchor"
    {
        double3 xformOp:translate = (0, 0, 2.0)
        quatf xformOp:orient = (1, 0, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]
    }

    def Sphere "Bob" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsCollisionAPI"]
    )
    {
        double radius = 0.1
        float physics:mass = 1.0
        double3 xformOp:translate = (1.0, 0, 2.0)
        quatf xformOp:orient = (1, 0, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]
    }

    def PhysicsRevoluteJoint "Hinge"
    {
        uniform token physics:axis = "Y"
        rel physics:body0 = </World/Anchor>
        rel physics:body1 = </World/Bob>
        point3f physics:localPos0 = (0, 0, 0)
        point3f physics:localPos1 = (-1.0, 0, 0)
        quatf physics:localRot0 = (1, 0, 0, 0)
        quatf physics:localRot1 = (1, 0, 0, 0)
    }
}
"""

# Binary .usdc/.usd support is optional; .usda runs with zero extra dependencies.
pxr_avail = usd_pxr_availability()

with tempfile.TemporaryDirectory() as tmp_dir:
    root = Path(tmp_dir)
    src_path = root / "pendulum.usda"
    src_path.write_text(PENDULUM_USDA, encoding="utf-8")

    # 1. Read and lower under explicit trusted_root confinement.
    policy = UsdPhysicsPolicy(trusted_root=root, require_lossless=True)
    read_res = read_usd_physics(src_path, policy=policy)
    require_lossless(read_res.report)

    adapted = adapt_usd_physics_robot(src_path, policy=policy)
    require_lossless(adapted.report)
    prepared = adapted.model.prepare()
    fk = prepared.articulation.forward_kinematics(
        prepared.articulation.zero_configuration()
    )
    assert bool(fk.successful) and bool(fk.finite)

    # 2. Round-trip back to canonical .usda with atomic publication.
    doc_out = usd_physics_document_from_robot(
        adapted.model, gravity=read_res.document.scene.gravity_vector
    )
    out_path = root / "pendulum_roundtrip.usda"
    written = write_usd_physics(doc_out, out_path, format_kind="usda", mode="exclusive")
    assert written.receipt is not None
    assert written.report.status is AdapterStatus.LOSSLESS

    reread = read_usd_physics(out_path, policy=policy)
    assert reread.report.status is AdapterStatus.LOSSLESS
    assert len(reread.document.joints) == 1
```

### `OmniPhysicsDeformable` lowering and explicit `AdapterWaiver` accounting

```python
import jax.numpy as jnp

from phydrax.interchange import (
    AdapterStatus,
    AdapterWaiver,
    UsdPhysicsAdapterError,
    UsdPhysicsPolicy,
    adapt_usd_physics_deformable,
    read_usd_physics,
    require_lossless,
    usd_physics_document_from_deformable,
    write_usd_physics,
)

DEFORMABLE_USDA = """#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1.0
    upAxis = "Z"
)

def Xform "World"
{
    def Xform "Materials"
    {
        def Material "Gel" (
            prepend apiSchemas = ["OmniPhysicsDeformableMaterialAPI"]
        )
        {
            float omniphysics:youngsModulus = 50000.0
            float omniphysics:poissonsRatio = 0.35
            float omniphysics:density = 1100.0
            float omniphysics:damping = 0.02
        }
    }

    def TetMesh "SoftTet" (
        prepend apiSchemas = ["OmniPhysicsDeformableBodyAPI", "OmniPhysicsVolumeDeformableSimAPI"]
    )
    {
        point3f[] points = [(0.0, 0.0, 1.0), (0.4, 0.0, 1.0), (0.0, 0.4, 1.0), (0.0, 0.0, 1.4)]
        int4[] tetVertexIndices = [(0, 1, 2, 3)]
        rel material:binding:physics = </World/Materials/Gel>
    }
}
"""

# 1. Lower OmniPhysicsDeformable TetMesh into XPBDTetrahedralPlan and step once.
deform_adapt = adapt_usd_physics_deformable(
    DEFORMABLE_USDA, policy=UsdPhysicsPolicy(require_lossless=True)
)
require_lossless(deform_adapt.report)
tet_plan = deform_adapt.tetrahedral_plan("SoftTet")
prepared_tet = tet_plan.prepare()
state1, step_ev = prepared_tet.step(
    prepared_tet.initial_state(),
    1.0e-3,
    external_acceleration=jnp.asarray((0.0, 0.0, -9.81), dtype=jnp.float64),
)
assert bool(step_ev.finite) and int(step_ev.inverted_element_count) == 0

# 2. Export the native XPBD plan back to canonical .usda.
doc_back = usd_physics_document_from_deformable(
    tetrahedral_plans=deform_adapt.tetrahedral_plans
)
roundtrip = write_usd_physics(doc_back, format_kind="usda")
assert roundtrip.report.status is AdapterStatus.LOSSLESS

# 3. Unknown API schemas fail closed until matched by an exact AdapterWaiver.
custom_usda = """#usda 1.0
def Xform "World"
{
    def Sphere "Ball" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "CustomVendorAPI"]
    )
    {
        double radius = 0.2
        float physics:mass = 1.0
    }
}
"""
try:
    read_usd_physics(custom_usda)
except UsdPhysicsAdapterError as err:
    assert err.status is AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
    assert err.report is not None
    waiver = AdapterWaiver(err.report.losses[0], "Ignore vendor metadata schema.")
    waived = read_usd_physics(custom_usda, policy=UsdPhysicsPolicy(waivers=(waiver,)))
    assert waived.report.status is AdapterStatus.DECLARED_LOSS
```

## Related references

- [File resources, interchange, and native persistence](guides_file_interchange.md)
- [Host interchange and inspection API](api/interchange.md)
- [Robotics guide](guides_robotics.md)
- [Temporal Gauss-Seidel, multi-DOF drives, and tendons guide](guides_tgs_and_tendons.md)
- [XPBD deformables guide](guides_xpbd_deformables.md)
- [Convex core and quantized subgrid SDF contact guide](guides_convex_and_sdf_contact.md)
- [Ground vehicles guide](guides_ground_vehicles.md)
