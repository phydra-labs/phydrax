#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for OpenUSD RF and Mitsuba 3 XML scene interchange adapters."""

from __future__ import annotations

import math
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.electromagnetics.propagation import (
    AntennaPattern,
    builtin_itu_rf_material,
    PlanarAntennaArray,
    PropagationScene,
    RFMaterialSpec,
    TransceiverPlacement,
)
from phydrax.geometry._surface_hash import (
    encode_surface_class_hash,
    SurfaceHashClass,
)
from phydrax.interchange import (
    AdapterStatus,
    encode_usd_rf_usda,
    format_capabilities,
    MitsubaAdapterError,
    MitsubaEndpointMetadata,
    MitsubaRadioMaterial,
    MitsubaSceneDocument,
    MitsubaShapeEntry,
    MitsubaTransform,
    read_mitsuba_scene,
    read_usd_rf_scene,
    ResourceLimits,
    usd_pxr_availability,
    UsdRFAdapterError,
    UsdRFGeoreference,
    UsdRFMeshPrim,
    UsdRFSceneDocument,
    UsdRFVegetationInstance,
    write_mitsuba_scene,
    write_usd_rf_scene,
)


def _box_mesh(
    hx: float = 2.0, hy: float = 2.0, hz: float = 4.0
) -> tuple[np.ndarray, np.ndarray]:
    verts = np.asarray(
        (
            (-hx, -hy, 0.0),
            (hx, -hy, 0.0),
            (hx, hy, 0.0),
            (-hx, hy, 0.0),
            (-hx, -hy, hz),
            (hx, -hy, hz),
            (hx, hy, hz),
            (-hx, hy, hz),
        ),
        dtype=np.float64,
    )
    tris = np.asarray(
        (
            (0, 2, 1),
            (0, 3, 2),
            (4, 5, 6),
            (4, 6, 7),
            (0, 1, 5),
            (0, 5, 4),
            (2, 3, 7),
            (2, 7, 6),
            (0, 4, 7),
            (0, 7, 3),
            (1, 2, 6),
            (1, 6, 5),
        ),
        dtype=np.int32,
    )
    return verts, tris


def _quad_ground_mesh(
    half: float = 20.0, z: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    verts = np.asarray(
        (
            (-half, -half, z),
            (half, -half, z),
            (half, half, z),
            (-half, half, z),
        ),
        dtype=np.float64,
    )
    tris = np.asarray(((0, 1, 2), (0, 2, 3)), dtype=np.int32)
    return verts, tris


def _make_tx_rx() -> tuple[TransceiverPlacement, TransceiverPlacement]:
    array = PlanarAntennaArray(
        num_rows=1, num_cols=1, pattern=AntennaPattern("isotropic")
    )
    tx = TransceiverPlacement("tx0", (-10.0, 0.0, 5.0), array)
    rx = TransceiverPlacement("rx0", (10.0, 0.0, 1.5), array)
    return tx, rx


def test_catalog_registers_openusd_rf_and_mitsuba_xml() -> None:
    by_name = {cap.profile.format: cap for cap in format_capabilities()}
    assert "openusd-rf" in by_name
    assert by_name["openusd-rf"].directions == ("read", "write")
    assert ".usda" in by_name["openusd-rf"].extensions
    assert "mitsuba-xml" in by_name
    assert by_name["mitsuba-xml"].directions == ("read", "write")
    assert ".xml" in by_name["mitsuba-xml"].extensions


def test_usd_rf_usda_round_trip_preserves_hashes_flags_vegetation_and_georef(
    tmp_path: Path,
) -> None:
    b_verts, b_tris = _box_mesh(3.0, 2.0, 8.0)
    g_verts, g_tris = _quad_ground_mesh(25.0, 0.0)
    high_hash = (1 << 40) + 123456789
    per_face_hashes = np.arange(100, 100 + b_tris.shape[0], dtype=np.uint64) + np.uint64(
        1 << 35
    )
    veg_hash = int(encode_surface_class_hash(SurfaceHashClass.VEGETATION))

    q_z90 = (math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0))
    building = UsdRFMeshPrim(
        "/World/Buildings/TowerA",
        b_verts,
        b_tris,
        translation=(10.0, -5.0, 0.0),
        orientation_wxyz=q_z90,
        scale=(1.0, 1.0, 1.0),
        material_tag="concrete",
        surface_tag="facade",
        face_surface_hashes=per_face_hashes,
        rf_mesh=True,
        rf_diffuse=True,
        rf_diffraction=True,
        rf_transmission=False,
        rf_ds=0.25,
    )
    ground = UsdRFMeshPrim(
        "/World/Terrain/Ground",
        g_verts,
        g_tris,
        material_tag="medium_dry_ground",
        surface_tag="terrain",
        global_surface_hash=high_hash,
        rf_mesh=True,
        rf_diffuse=False,
        rf_diffraction=False,
        rf_transmission=False,
    )
    canopy = UsdRFVegetationInstance(
        "/World/Vegetation/OakTrees",
        np.asarray(((4.0, 6.0, 3.0), (-6.0, 8.0, 3.5)), dtype=np.float64),
        scales=np.asarray(((1.2, 1.2, 1.5), (0.9, 0.9, 1.1)), dtype=np.float64),
        proto_indices=np.asarray((0, 1), dtype=np.int32),
        material_hash=veg_hash,
        material_tag="oak-canopy",
        canopy_radius_m=2.5,
    )
    georef = UsdRFGeoreference(
        crs="EPSG:32632",
        center_lat_deg=48.1351,
        center_lon_deg=11.582,
        vertical_datum="EGM2008",
    )
    doc = UsdRFSceneDocument(
        (building, ground),
        vegetation=(canopy,),
        default_prim="World",
        meters_per_unit=0.01,
        up_axis="Z",
        georeference=georef,
    )

    out_path = tmp_path / "urban_rf.usda"
    receipt, write_report = write_usd_rf_scene(doc, out_path, format_kind="usda")
    assert receipt.size_bytes > 0
    assert write_report.status == AdapterStatus.LOSSLESS

    loaded, read_report = read_usd_rf_scene(
        out_path, trusted_root=tmp_path, require_lossless=True
    )
    assert read_report.status == AdapterStatus.LOSSLESS
    assert loaded.meters_per_unit == pytest.approx(0.01)
    assert loaded.up_axis == "Z"
    assert loaded.georeference == georef
    assert len(loaded.meshes) == 2
    assert len(loaded.vegetation) == 1

    loaded_by_path = {m.path: m for m in loaded.meshes}
    lb = loaded_by_path["/World/Buildings/TowerA"]
    lg = loaded_by_path["/World/Terrain/Ground"]
    assert np.allclose(lb.world_vertices(), building.world_vertices(), atol=1.0e-10)
    assert lb.material_tag == "concrete"
    assert lb.surface_tag == "facade"
    assert lb.face_surface_hashes is not None
    assert np.array_equal(lb.face_surface_hashes, per_face_hashes)
    assert lb.rf_diffuse is True
    assert lb.rf_diffraction is True
    assert lb.rf_transmission is False
    assert lb.rf_ds == pytest.approx(0.25)

    assert lg.global_surface_hash == high_hash
    assert lg.rf_diffraction is False
    lv = loaded.vegetation[0]
    assert lv.material_hash == veg_hash
    assert lv.material_tag == "oak-canopy"
    assert np.allclose(lv.positions, canopy.positions, atol=1.0e-10)
    assert lv.canopy_radius_m == pytest.approx(2.5)

    tx, rx = _make_tx_rx()
    scene = loaded.to_propagation_scene((tx,), (rx,))
    assert isinstance(scene, PropagationScene)
    expected_faces = b_tris.shape[0] + g_tris.shape[0] + canopy.instance_count * 8
    assert scene.face_count == expected_faces
    assert len(scene.canopies) == 1
    assert scene.canopies[0].name == "oak-canopy"
    hashes_host = np.asarray(scene.face_surface_hashes, dtype=np.uint64)
    assert np.all(np.isin(per_face_hashes, hashes_host))
    assert np.any(hashes_host == np.uint64(high_hash))
    assert np.any(hashes_host == np.uint64(veg_hash))


def test_usd_rf_unknown_attribute_reports_declared_loss_and_require_lossless_refuses() -> (
    None
):
    usda = """#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1.0
    upAxis = "Z"
    unknownStageMeta = "extra"
)

def Xform "World"
{
    def Mesh "Wall"
    {
        point3f[] points = [(0, 0, 0), (4, 0, 0), (4, 0, 3), (0, 0, 3)]
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        string primvars:MaterialTag = "brick"
        float custom:mysteryGain = 1.5
    }
    def Sphere "UnsupportedProxy"
    {
        double radius = 1.0
    }
}
"""
    doc, report = read_usd_rf_scene(usda.encode("utf-8"))
    assert report.status == AdapterStatus.DECLARED_LOSS
    loss_paths = {loss.path for loss in report.losses}
    assert "/World/Wall.custom:mysteryGain" in loss_paths
    assert "/World/UnsupportedProxy/type/Sphere" in loss_paths
    assert "/unknownStageMeta" in loss_paths
    assert doc.meshes[0].triangle_count == 2

    with pytest.raises(UsdRFAdapterError) as exc_info:
        read_usd_rf_scene(usda.encode("utf-8"), require_lossless=True)
    assert exc_info.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
    assert exc_info.value.report is not None


def test_usd_rf_security_trusted_root_sublayers_and_limits(tmp_path: Path) -> None:
    trusted = tmp_path / "trusted"
    outside = tmp_path / "outside"
    trusted.mkdir()
    outside.mkdir()

    secret = outside / "secret.usda"
    secret.write_text('#usda 1.0\ndef Xform "World" {}\n', encoding="utf-8")

    # 1. Direct path traversal outside trusted_root is refused.
    with pytest.raises(UsdRFAdapterError) as err_trav:
        read_usd_rf_scene(outside / "secret.usda", trusted_root=trusted)
    assert err_trav.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC

    # 2. External subLayer escaping trusted_root is refused.
    escape_usda = trusted / "escape.usda"
    escape_usda.write_text(
        '#usda 1.0\n(\n    subLayers = [@../outside/secret.usda@]\n)\ndef Xform "World" {}\n',
        encoding="utf-8",
    )
    with pytest.raises(UsdRFAdapterError) as err_sub:
        read_usd_rf_scene(escape_usda, trusted_root=trusted)
    assert err_sub.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC

    # 3. Symlink escaping trusted_root is refused.
    link = trusted / "link.usda"
    link.symlink_to(secret)
    with pytest.raises(UsdRFAdapterError):
        read_usd_rf_scene(link, trusted_root=trusted)

    # 4. Byte size limit refusal.
    with pytest.raises(UsdRFAdapterError):
        read_usd_rf_scene(
            b'#usda 1.0\ndef Xform "World" {}\n',
            limits=ResourceLimits(
                max_bytes=8, max_depth=8, max_nodes=8, max_attributes=8, max_losses=8
            ),
        )

    # 5. Binary .usdc magic fails closed with OPTIONAL_DEPENDENCY_UNAVAILABLE if pxr absent.
    if not usd_pxr_availability().available:
        with pytest.raises(UsdRFAdapterError) as err_bin:
            read_usd_rf_scene(b"PXR-USDC\x00\x00\x00\x00", format_kind="usdc")
        assert err_bin.value.status == AdapterStatus.OPTIONAL_DEPENDENCY_UNAVAILABLE


def test_mitsuba_xml_ply_and_obj_round_trip_and_propagation_lowering(
    tmp_path: Path,
) -> None:
    b_verts, b_tris = _box_mesh(2.5, 2.0, 6.0)
    shift = np.eye(4, dtype=np.float64)
    shift[0, 3] = 5.0
    shift[1, 3] = -3.0

    mat_concrete = MitsubaRadioMaterial(
        "mat-itu_concrete",
        bsdf_kind="itu-radio-material",
        itu_type="concrete",
        thickness_m=0.25,
        scattering_coefficient=0.1,
        xpd_coefficient=0.05,
        scattering_pattern="directive",
        color_rgb=(0.5, 0.5, 0.5),
    )
    mat_custom = MitsubaRadioMaterial(
        "mat-custom-roof",
        bsdf_kind="radio-material",
        relative_permittivity=4.2,
        conductivity_s_m=0.02,
        thickness_m=0.15,
    )
    box_shape = MitsubaShapeEntry(
        "building_0",
        "ply",
        b_verts,
        b_tris,
        material_ref="mat-itu_concrete",
        to_world=MitsubaTransform(shift),
        filename="meshes/building_0.ply",
    )
    rect_tf = np.diag([20.0, 20.0, 1.0, 1.0])
    ground_shape = MitsubaShapeEntry(
        "ground_plane",
        "rectangle",
        np.asarray(((-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)), dtype=np.float64),
        np.asarray(((0, 1, 2), (0, 2, 3)), dtype=np.int32),
        material_ref="mat-custom-roof",
        to_world=MitsubaTransform(rect_tf),
    )
    em_tf = np.eye(4, dtype=np.float64)
    em_tf[:3, 3] = np.asarray((-10.0, 0.0, 5.0), dtype=np.float64)
    emitter = MitsubaEndpointMetadata(
        "tx_emitter", "emitter", "point", to_world=MitsubaTransform(em_tf)
    )
    sen_tf = np.eye(4, dtype=np.float64)
    sen_tf[:3, 3] = np.asarray((10.0, 0.0, 1.5), dtype=np.float64)
    sensor = MitsubaEndpointMetadata(
        "rx_sensor", "sensor", "perspective", to_world=MitsubaTransform(sen_tf)
    )

    doc = MitsubaSceneDocument(
        (box_shape, ground_shape),
        materials=(mat_concrete, mat_custom),
        emitters=(emitter,),
        sensors=(sensor,),
    )

    xml_path = tmp_path / "scene.xml"
    receipt, w_rep = write_mitsuba_scene(doc, xml_path, mesh_format="ply")
    assert receipt.size_bytes > 0
    assert w_rep.status == AdapterStatus.LOSSLESS

    loaded, r_rep = read_mitsuba_scene(
        xml_path, trusted_root=tmp_path, require_lossless=True
    )
    assert r_rep.status == AdapterStatus.LOSSLESS
    assert len(loaded.shapes) == 2
    assert len(loaded.materials) == 2
    assert loaded.emitters[0].position == pytest.approx((-10.0, 0.0, 5.0))
    assert loaded.sensors[0].position == pytest.approx((10.0, 0.0, 1.5))

    shapes_by_id = {s.shape_id: s for s in loaded.shapes}
    assert shapes_by_id["building_0"].filename is not None
    assert (tmp_path / shapes_by_id["building_0"].filename).is_file()
    assert np.allclose(
        shapes_by_id["building_0"].world_vertices(),
        box_shape.world_vertices(),
        atol=1.0e-10,
    )
    assert np.allclose(
        shapes_by_id["ground_plane"].world_vertices(),
        ground_shape.world_vertices(),
        atol=1.0e-10,
    )

    # OBJ mesh export + round-trip too.
    obj_xml = tmp_path / "scene_obj.xml"
    _, obj_w_rep = write_mitsuba_scene(
        doc, obj_xml, mesh_format="obj", mesh_subdir="obj_meshes"
    )
    assert obj_w_rep.status == AdapterStatus.LOSSLESS
    loaded_obj, obj_r_rep = read_mitsuba_scene(
        obj_xml, trusted_root=tmp_path, require_lossless=True
    )
    assert obj_r_rep.status == AdapterStatus.LOSSLESS
    assert len(loaded_obj.shapes) == 2

    # Lower to Wave 4 PropagationScene.
    tx, rx = _make_tx_rx()
    scene = loaded.to_propagation_scene(
        (tx,),
        (rx,),
        material_overrides={"mat-custom-roof": builtin_itu_rf_material("brick")},
    )
    assert isinstance(scene, PropagationScene)
    assert scene.face_count == b_tris.shape[0] + 2
    assert len(scene.materials) == 2
    assert all(isinstance(m, RFMaterialSpec) for m in scene.materials)
    assert scene.wedges.edge_count > 0


def test_mitsuba_xml_defaults_transforms_and_declared_loss() -> None:
    xml_bytes = b"""<?xml version="1.0" encoding="utf-8"?>
<scene version="3.0.0">
    <default name="wall_mat" value="itu_brick"/>
    <integrator type="path"/>
    <bsdf type="twosided" id="itu_brick">
        <bsdf type="itu-radio-material">
            <string name="type" value="brick"/>
            <float name="thickness" value="0.18"/>
        </bsdf>
    </bsdf>
    <shape type="cube" id="pillar">
        <transform name="to_world">
            <scale x="2" y="2" z="5"/>
            <rotate x="0" y="0" z="1" angle="90"/>
            <translate x="3" y="4" z="5"/>
        </transform>
        <ref id="$wall_mat"/>
    </shape>
</scene>
"""
    doc, report = read_mitsuba_scene(xml_bytes)
    assert report.status == AdapterStatus.DECLARED_LOSS
    assert any(loss.path == "/scene/integrator" for loss in report.losses)
    assert len(doc.shapes) == 1
    world_v = doc.shapes[0].world_vertices()
    assert np.allclose(np.min(world_v, axis=0), (1.0, 2.0, 0.0), atol=1.0e-10)
    assert np.allclose(np.max(world_v, axis=0), (5.0, 6.0, 10.0), atol=1.0e-10)

    with pytest.raises(MitsubaAdapterError) as exc_info:
        read_mitsuba_scene(xml_bytes, require_lossless=True)
    assert exc_info.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC


def test_mitsuba_xml_security_xxe_path_traversal_and_byte_budget(tmp_path: Path) -> None:
    trusted = tmp_path / "scene_root"
    outside = tmp_path / "outside"
    trusted.mkdir()
    outside.mkdir()

    # 1. XML DOCTYPE / ENTITY XXE refusal.
    xxe = b"""<?xml version="1.0"?>
<!DOCTYPE scene [<!ENTITY secret SYSTEM "file:///etc/passwd">]>
<scene version="3.0.0"><shape type="cube" id="a"/></scene>
"""
    with pytest.raises(MitsubaAdapterError) as err_xxe:
        read_mitsuba_scene(xxe)
    assert err_xxe.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC

    # 2. Referenced PLY escaping trusted_root via '..' is refused.
    secret_ply = outside / "escape.ply"
    secret_ply.write_text(
        "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\n"
        "property float y\nproperty float z\nelement face 1\n"
        "property list uchar int vertex_indices\nend_header\n"
        "0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n",
        encoding="ascii",
    )
    bad_xml = trusted / "bad.xml"
    bad_xml.write_text(
        '<scene version="3.0.0">'
        '<shape type="ply" id="bad"><string name="filename" value="../outside/escape.ply"/></shape>'
        "</scene>",
        encoding="utf-8",
    )
    with pytest.raises(MitsubaAdapterError) as err_trav:
        read_mitsuba_scene(bad_xml, trusted_root=trusted)
    assert err_trav.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC

    # 3. Symlinked PLY escaping trusted_root is refused.
    (trusted / "link.ply").symlink_to(secret_ply)
    link_xml = trusted / "link.xml"
    link_xml.write_text(
        '<scene version="3.0.0">'
        '<shape type="ply" id="lnk"><string name="filename" value="link.ply"/></shape>'
        "</scene>",
        encoding="utf-8",
    )
    with pytest.raises(MitsubaAdapterError):
        read_mitsuba_scene(link_xml, trusted_root=trusted)

    # 4. Cumulative byte limit across XML + PLY is enforced.
    local_ply = trusted / "tri.ply"
    local_ply.write_text(secret_ply.read_text(encoding="ascii"), encoding="ascii")
    ok_xml = trusted / "ok.xml"
    ok_xml.write_text(
        '<scene version="3.0.0">'
        '<shape type="ply" id="t"><string name="filename" value="tri.ply"/></shape>'
        "</scene>",
        encoding="utf-8",
    )
    tight_limits = ResourceLimits(
        max_bytes=len(ok_xml.read_bytes()) + 10,
        max_depth=16,
        max_nodes=128,
        max_attributes=128,
        max_losses=16,
    )
    with pytest.raises(MitsubaAdapterError):
        read_mitsuba_scene(ok_xml, trusted_root=trusted, limits=tight_limits)


def test_usd_rf_encode_helper_is_deterministic() -> None:
    verts, tris = _quad_ground_mesh(5.0, 0.0)
    mesh = UsdRFMeshPrim("/World/Patch", verts, tris, material_tag='glass "A"\\panel')
    doc = UsdRFSceneDocument((mesh,))
    text1 = encode_usd_rf_usda(doc)
    text2 = encode_usd_rf_usda(doc)
    assert text1 == text2
    reloaded, rep = read_usd_rf_scene(text1.encode("utf-8"))
    assert rep.status == AdapterStatus.LOSSLESS
    assert jnp.asarray(reloaded.meshes[0].vertices).shape == (4, 3)
    assert reloaded.meshes[0].material_tag == mesh.material_tag


def test_usd_rf_world_transforms_roundtrip_parent_child_and_pivot() -> None:
    source = b"""#usda 1.0
def Mesh "Parent" {
    double3 xformOp:translate = (10, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    def Mesh "Child" {
        double3 xformOp:translate:pivot = (1, 0, 0)
        double xformOp:rotateZ = 90
        uniform token[] xformOpOrder = ["xformOp:translate:pivot",
            "xformOp:rotateZ", "!invert!xformOp:translate:pivot"]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
    }
}
"""
    document, _ = read_usd_rf_scene(source, require_lossless=True)
    restored, _ = read_usd_rf_scene(
        encode_usd_rf_usda(document).encode(), require_lossless=True
    )
    for result in (document, restored):
        child = next(mesh for mesh in result.meshes if mesh.path == "/Parent/Child")
        np.testing.assert_allclose(
            child.world_vertices(),
            [(11, -1, 0), (11, 0, 0), (10, -1, 0)],
            atol=1e-10,
        )


def test_usd_rf_rejects_unrepresentable_shear_and_fractional_indices() -> None:
    source = b"""#usda 1.0
def Mesh "Wall" {
    matrix4d xformOp:transform = ((1, 0, 0, 0), (1, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
    uniform token[] xformOpOrder = ["xformOp:transform"]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
}
"""
    with pytest.raises(UsdRFAdapterError, match="shear"):
        read_usd_rf_scene(source)
    with pytest.raises(UsdRFAdapterError, match="Invalid face vertex index"):
        read_usd_rf_scene(source.replace(b"[0, 1, 2]", b"[0, 1.5, 2]"))


def test_mitsuba_scene_replacement_leaves_old_xml_assets_intact(tmp_path: Path) -> None:
    vertices, triangles = _quad_ground_mesh()
    material = MitsubaRadioMaterial("concrete", itu_type="concrete")
    original = MitsubaSceneDocument(
        (
            MitsubaShapeEntry(
                "patch", "obj", vertices, triangles, material_ref="concrete"
            ),
        ),
        materials=(material,),
    )
    changed = MitsubaSceneDocument(
        (
            MitsubaShapeEntry(
                "patch", "obj", vertices + 1, triangles, material_ref="concrete"
            ),
        ),
        materials=(material,),
    )
    old_path, live_path = tmp_path / "old.xml", tmp_path / "live.xml"
    write_mitsuba_scene(original, live_path, mesh_format="obj")
    old_path.write_bytes(live_path.read_bytes())
    write_mitsuba_scene(changed, live_path, mesh_format="obj", mode="atomic_replace")
    old, _ = read_mitsuba_scene(old_path)
    new, _ = read_mitsuba_scene(live_path)
    np.testing.assert_array_equal(old.shapes[0].world_vertices(), vertices)
    np.testing.assert_array_equal(new.shapes[0].world_vertices(), vertices + 1)


def test_usd_rf_binary_cross_reader_preserves_text_and_georef(tmp_path: Path) -> None:
    usd = pytest.importorskip("pxr.Usd")
    vertices, triangles = _quad_ground_mesh()
    tag = 'sector "A"\\panel'
    georef = UsdRFGeoreference(crs="EPSG:32632", vertical_datum="WGS84")
    document = UsdRFSceneDocument(
        (UsdRFMeshPrim("/World/Patch", vertices, triangles, material_tag=tag),),
        georeference=georef,
    )
    destination = tmp_path / "scene.usdc"
    write_usd_rf_scene(document, destination, format_kind="usdc")
    stage = usd.Stage.Open(str(destination))
    assert (
        stage.GetPrimAtPath("/World/Patch").GetAttribute("primvars:MaterialTag").Get()
        == tag
    )
    restored, _ = read_usd_rf_scene(destination)
    assert restored.georeference == georef
    np.testing.assert_array_equal(restored.meshes[0].world_vertices(), vertices)
