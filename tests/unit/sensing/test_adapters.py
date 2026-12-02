import struct
from hashlib import sha256
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from scipy.io import netcdf_file

import phydrax as phx


def _manifest() -> Any:
    return phx.qualification.ReferenceArtifactManifest(
        "sensor-source",
        checksum_algorithm="sha256",
        checksum="7" * 64,
        size_bytes=1,
        license_id="synthetic",
        commercial_use_permitted=True,
        redistribution_permitted=True,
        training_use_permitted=True,
        export_permitted=True,
        export_classification="public",
        nondimensionalization={"signal": 1.0},
        uncertainty={"signal": 0.1},
        lineage_ids=("synthetic",),
    )


def test_normalized_ros_contracts() -> None:
    profiles = (
        phx.sensing.RosTopicProfile(
            "/scan", "LaserScan", phx.sensing.RosMessageKind.LASER_SCAN, "sensor"
        ),
        phx.sensing.RosTopicProfile(
            "/points",
            "PointCloud2",
            phx.sensing.RosMessageKind.POINT_CLOUD,
            "sensor",
        ),
        phx.sensing.RosTopicProfile(
            "/tf", "Transform", phx.sensing.RosMessageKind.TRANSFORM, "world"
        ),
    )
    records = (
        phx.sensing.RosMessageRecord(
            "/scan",
            phx.sensing.RosMessageKind.LASER_SCAN,
            0.0,
            0.0,
            0,
            {
                "ranges": np.asarray((1.0, 2.0)),
                "angles": np.asarray((0.0, 1.0)),
                "range_min": 0.1,
                "range_max": 10.0,
            },
        ),
        phx.sensing.RosMessageRecord(
            "/points",
            phx.sensing.RosMessageKind.POINT_CLOUD,
            0.0,
            0.05,
            1,
            {"points": np.asarray(((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)))},
        ),
        phx.sensing.RosMessageRecord(
            "/tf",
            phx.sensing.RosMessageKind.TRANSFORM,
            0.0,
            0.1,
            2,
            {
                "source_frame": "sensor",
                "target_frame": "world",
                "rotation": np.eye(3),
                "translation": np.zeros(3),
            },
        ),
        phx.sensing.RosMessageRecord(
            "/tf",
            phx.sensing.RosMessageKind.TRANSFORM,
            1.0,
            0.2,
            3,
            {
                "source_frame": "sensor",
                "target_frame": "world",
                "rotation": np.eye(3),
                "translation": np.asarray((1.0, 0.0, 0.0)),
            },
        ),
    )
    result = phx.sensing.RosbagImportPlan(profiles).lower(
        records, _manifest(), campaign_id="robot-run"
    )
    assert len(result.collection.assets) == 2
    # ty: ignore[missing-union-attribute]
    _, translation, evidence = result.frame_graph.prepare_route(
        "sensor", "world"
    ).evaluate(0.5)
    np.testing.assert_allclose(translation, (0.5, 0.0, 0.0))
    assert bool(evidence.successful)
    kinds = (
        ("/image", phx.sensing.RosMessageKind.IMAGE),
        ("/camera", phx.sensing.RosMessageKind.CAMERA_INFO),
        ("/imu", phx.sensing.RosMessageKind.IMU),
        ("/odom", phx.sensing.RosMessageKind.ODOMETRY),
        ("/joints", phx.sensing.RosMessageKind.JOINT_STATE),
    )
    profiles = tuple(
        phx.sensing.RosTopicProfile(topic, kind.value, kind, "sensor")
        for topic, kind in kinds
    )
    payloads = (
        {"values": np.ones((2, 2)), "encoding": "mono8"},
        {"intrinsic": np.eye(3), "distortion": np.zeros(5)},
        {
            "angular_velocity": np.ones(3),
            "linear_acceleration": np.ones(3),
        },
        {"position": np.ones(3), "quaternion": np.asarray((1.0, 0.0, 0.0, 0.0))},
        {
            "names": ("joint",),
            "positions": np.asarray((1.0,)),
            "velocities": np.asarray((0.5,)),
        },
    )
    records = tuple(
        phx.sensing.RosMessageRecord(
            topic,
            kind,
            float(index),
            float(index),
            index,
            payload,
        )
        for index, ((topic, kind), payload) in enumerate(
            zip(kinds, payloads, strict=True)
        )
    )
    result = phx.sensing.RosbagImportPlan(profiles).lower(
        records,
        _manifest(),
        campaign_id="multisensor-ros",
    )
    names = {asset.field.quantity.name for asset in result.collection.assets}
    assert {
        "values",
        "intrinsic",
        "distortion",
        "angular-velocity",
        "linear-acceleration",
        "position",
        "quaternion",
        "positions",
        "velocities",
    } <= names
    angular = next(
        asset
        for asset in result.collection.assets
        if asset.field.quantity.name == "angular-velocity"
    )
    assert angular.field.support.sample_shape == (1,)
    assert angular.field.layout.component_shape == (3,)
    assert angular.field.layout.component_frame_id == "sensor"
    # ty: ignore[missing-union-attribute]
    assert angular.acquisition.clock_id == "ros-header:/imu"
    # ty: ignore[not-subscriptable]
    assert angular.metadata["ros_sensor_time_seconds"] == 2.0
    # ty: ignore[not-subscriptable]
    assert angular.metadata["ros_frame_id"] == "sensor"


def test_e57_collection_preserves_scan_pose_invalidity_and_image_links() -> None:
    reference = _manifest()
    contract = phx.SpatialCoordinateContract(
        phx.units.METER,
        coordinate_system="cartesian",
        reference_frame="scanner",
    )
    support = phx.measurement.PointSampleSupport(
        np.asarray(((1.0, 2.0, 3.0), (0.0, 0.0, 0.0))),
        ("point-0", "point-1"),
        contract,
        active_mask=np.asarray((True, False)),
    )
    derivation = phx.measurement.DerivationRecord(
        phx.measurement.DataOrigin.EXTERNAL,
        phx.measurement.DataStage.DERIVED,
        transformation_id="e57-lowering",
    )
    product = phx.measurement.LidarPointProduct(
        support,
        (),
        derivation,
        "e57-scan",
        (reference,),
    )
    anchor_field = phx.measurement.QuantityField(
        "scan-image-link",
        phx.measurement.QuantitySpec(
            "e57",
            "embedded-image-link",
            "embedded-image-link",
            phx.units.ONE,
            "e57.image-link",
        ),
        phx.measurement.ValueLayout(phx.measurement.ValueKind.COUNT),
        support,
        phx.measurement.SamplingSemantics(phx.measurement.SpatialSamplingKind.POINT),
        np.asarray((1, 0)),
        np.asarray((True, False)),
    )
    anchor = phx.measurement.MeasurementAsset.from_single_reference(
        "embedded-image",
        anchor_field,
        reference,
        derivation,
    )
    collection = phx.measurement.MeasurementCollection(
        "e57-campaign",
        "e57-campaign",
        (anchor,),
        (
            phx.measurement.MeasurementRoleAssignment(
                anchor.asset_id, phx.measurement.MeasurementRole.REFERENCE
            ),
        ),
    )
    report = phx.interchange.AdapterReport(
        phx.interchange.AdapterStatus.LOSSLESS,
        "E57",
        "phydrax-e57",
        source_id=reference.manifest_id,
        target_id=collection.content_id,
    )
    scan = phx.sensing.E57ScanRecord(
        "scan-guid",
        product,
        phx.geometry.RigidFrame(np.eye(3), np.asarray((1.0, 0.0, 0.0))),
        np.asarray((0, 0)),
        np.asarray((0, 1)),
        (anchor.asset_id,),
    )
    result = phx.sensing.E57ScanCollection(collection, (scan,), report)
    assert result.scans[0].image_asset_ids == (anchor.asset_id,)
    # ty: ignore[not-subscriptable]
    assert not result.scans[0].points.support.active_mask[1]


def test_fmcw_and_sonar_signal_profiles_preserve_acquisition_axes() -> None:
    radar_contract = phx.SpatialCoordinateContract(
        phx.units.METER,
        coordinate_system="cartesian",
        reference_frame="radar-frame",
    )
    speed_unit = phx.units.derived_unit(
        "m/s", ((phx.units.METER, 1), (phx.units.SECOND, -1))
    )
    acquisition = phx.sensing.FMCWAcquisition(
        77e9,
        1e12,
        1e-6,
        1e-3,
        np.zeros((2, 3)),
        "radar",
        radar_contract,
        phx.units.SECOND,
    )
    radar = phx.sensing.FMCWTransformPlan(
        acquisition,
        8,
        4,
        propagation_speed=3e8,
        propagation_speed_unit=speed_unit,
    ).evaluate(np.ones((4, 8, 2), dtype=np.complex64))
    assert radar.range_doppler_channels.shape == (4, 4, 2)
    assert bool(radar.successful)

    velocity_unit = phx.units.derived_unit(
        "m/s", ((phx.units.METER, 1), (phx.units.SECOND, -1))
    )
    radar_profile = phx.sensing.AutomotiveRadarProfile(
        "radar-frame", phx.units.METER, velocity_unit, phx.units.BARN
    ).lower(
        np.asarray(((10.0, 0.1, -2.0, 3.0),)),
        _manifest(),
        asset_id="radar-detections",
    )
    assert len(radar_profile.assets) == 4
    assert {asset.field.quantity.name for asset in radar_profile.assets} == {
        "range",
        "azimuth",
        "radial-velocity",
        "radar-cross-section",
    }

    axis = phx.measurement.SampleTimeAxis(
        "sonar-time", np.linspace(0.0, 1.0, 8), phx.units.SECOND
    )
    sonar = phx.sensing.SonarAcquisition(
        np.zeros(3),
        np.asarray(((0, 0, 0), (0.1, 0, 0))),
        1.0,
        speed_unit,
        axis,
        phx.SpatialCoordinateContract(
            phx.units.METER,
            coordinate_system="cartesian",
            reference_frame="tank",
        ),
        "sonar",
    )
    plan = phx.sensing.DelayAndSumBeamformingPlan(sonar, np.asarray(((0.5, 0.0, 0.0),)))
    waveforms = np.zeros((2, 8))
    waveforms[:, 4] = 1.0
    image = plan.evaluate(waveforms)
    assert image.image.shape == (1,)
    assert bool(image.successful)


def test_sensing_plans_refuse_invalid_physical_and_capacity_contracts() -> None:
    contract = phx.SpatialCoordinateContract(
        phx.units.METER,
        coordinate_system="cartesian",
        reference_frame="sensor",
    )
    speed_unit = phx.units.derived_unit(
        "m/s", ((phx.units.METER, 1), (phx.units.SECOND, -1))
    )
    acquisition = phx.sensing.FMCWAcquisition(
        77e9,
        1e12,
        1e-6,
        1e-3,
        np.zeros((1, 3)),
        "radar",
        contract,
        phx.units.SECOND,
    )
    with pytest.raises(ValueError, match="fast_samples"):
        phx.sensing.FMCWTransformPlan(
            acquisition,
            0,
            4,
            propagation_speed=3e8,
            propagation_speed_unit=speed_unit,
        )
    with pytest.raises(ValueError, match="propagation_speed"):
        phx.sensing.FMCWTransformPlan(
            acquisition,
            8,
            4,
            propagation_speed=np.nan,
            propagation_speed_unit=speed_unit,
        )
    axis = phx.measurement.SampleTimeAxis(
        "sonar", np.asarray((0.0, 1.0)), phx.units.SECOND
    )
    with pytest.raises(ValueError, match="sound speed"):
        phx.sensing.SonarAcquisition(
            np.zeros(3),
            np.zeros((1, 3)),
            np.nan,
            speed_unit,
            axis,
            contract,
            "sonar",
        )


def _file_manifest(
    path: Path,
    name: str,
    *,
    nondimensionalization: dict[str, float],
    uncertainty: dict[str, float],
) -> phx.qualification.ReferenceArtifactManifest:
    data = path.read_bytes()
    return phx.qualification.ReferenceArtifactManifest(
        name,
        checksum_algorithm="sha256",
        checksum=sha256(data).hexdigest(),
        size_bytes=len(data),
        license_id="synthetic",
        commercial_use_permitted=True,
        redistribution_permitted=True,
        training_use_permitted=True,
        export_permitted=True,
        export_classification="public",
        nondimensionalization=nondimensionalization,
        uncertainty=uncertainty,
        lineage_ids=("synthetic",),
    )


def _crc32c_ref(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if crc & 1 else 0)
    return (crc ^ 0xFFFFFFFF) & 0xFFFFFFFF


def _pack_lsb_bits(values: np.ndarray, bit_width: int) -> bytes:
    total_bits = len(values) * bit_width
    register_bits = max(8, 1 << (bit_width - 1).bit_length())
    out = bytearray(
        (total_bits + register_bits - 1) // register_bits * (register_bits // 8)
    )
    bit_pos = 0
    for val in values.tolist():
        int_val = int(val)
        for bit_idx in range(bit_width):
            if (int_val >> bit_idx) & 1:
                out[(bit_pos + bit_idx) >> 3] |= 1 << ((bit_pos + bit_idx) & 7)
        bit_pos += bit_width
    return bytes(out)


def _e57_data_packet(bytestreams: list[bytes]) -> bytes:
    header = struct.pack("<BBHH", 1, 0, 0, len(bytestreams))
    lengths = struct.pack(
        f"<{len(bytestreams)}H", *(len(stream) for stream in bytestreams)
    )
    body = b"".join(bytestreams)
    raw = bytearray(header + lengths + body)
    pad = (-len(raw)) % 4
    raw.extend(b"\x00" * pad)
    struct.pack_into("<H", raw, 2, len(raw) - 1)
    return bytes(raw)


def _build_e57_bytes(
    *,
    prototype_xml: str,
    record_count: int,
    packets: list[bytes],
    guid: str = "scan-0001",
    second_scan_guid: str | None = None,
    rotation_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    translation_xyz: tuple[float, float, float] = (1.0, 0.0, 0.0),
    codecs_xml: str = "",
    xml_prefix: str = "",
    page_size: int = 1024,
) -> bytes:
    logical_page = page_size - 4
    section_body = b"".join(packets)
    section_len = 32 + len(section_body)
    section_header = struct.pack("<B7xQQQ", 1, section_len, 80, 0)
    section_bytes = section_header + section_body
    second_scan_offset = 48 + section_len
    second_page, second_in_page = divmod(second_scan_offset, logical_page)
    second_scan_physical = second_page * page_size + second_in_page
    if second_scan_guid is not None:
        data_page, data_in_page = divmod(second_scan_offset + 32, logical_page)
        data_offset = data_page * page_size + data_in_page
        section_bytes += (
            struct.pack("<B7xQQQ", 1, section_len, data_offset, 0) + section_body
        )
    w, rx, ry, rz = rotation_wxyz
    tx, ty, tz = translation_xyz
    scan_xml = (
        '    <vectorChild type="Structure">\n'
        f'      <guid type="String">{guid}</guid>\n'
        '      <pose type="Structure">\n'
        '        <rotation type="Structure">\n'
        f'          <w type="Float">{w}</w><x type="Float">{rx}</x>'
        f'<y type="Float">{ry}</y><z type="Float">{rz}</z>\n'
        "        </rotation>\n"
        '        <translation type="Structure">\n'
        f'          <x type="Float">{tx}</x><y type="Float">{ty}</y><z type="Float">{tz}</z>\n'
        "        </translation>\n"
        "      </pose>\n"
        f'      <points type="CompressedVector" fileOffset="48" recordCount="{record_count}">\n'
        f'        <prototype type="Structure">{prototype_xml}</prototype>\n'
        f"        {codecs_xml}\n"
        "      </points>\n"
        "    </vectorChild>\n"
    )
    scans = scan_xml
    if second_scan_guid is not None:
        scans += scan_xml.replace(f">{guid}<", f">{second_scan_guid}<").replace(
            'fileOffset="48"', f'fileOffset="{second_scan_physical}"'
        )
    xml_text = (
        f'<?xml version="1.0" encoding="UTF-8"?>\n{xml_prefix}'
        '<e57Root type="Structure" xmlns="http://www.astm.org/COMMIT/E57/2010-e57-v1.0">\n'
        '  <formatName type="String">ASTM E57 3D Imaging Data File</formatName>\n'
        '  <data3D type="Vector">\n'
        f"{scans}"
        "  </data3D>\n"
        "</e57Root>\n"
    )
    xml_bytes = xml_text.encode("utf-8")
    xml_logical_offset = 48 + len(section_bytes)
    xml_page, xml_in_page = divmod(xml_logical_offset, logical_page)
    xml_physical_offset = xml_page * page_size + xml_in_page
    total_logical = xml_logical_offset + len(xml_bytes)
    page_count = (total_logical + logical_page - 1) // logical_page
    physical_length = page_count * page_size
    file_header = struct.pack(
        "<8sIIQQQQ",
        b"ASTM-E57",
        1,
        0,
        physical_length,
        xml_physical_offset,
        len(xml_bytes),
        page_size,
    )
    logical_stream = bytearray(file_header + section_bytes + xml_bytes)
    logical_stream.extend(b"\x00" * (page_count * logical_page - len(logical_stream)))
    physical = bytearray()
    for page_idx in range(page_count):
        start = page_idx * logical_page
        chunk = bytes(logical_stream[start : start + logical_page])
        physical.extend(chunk)
        physical.extend(struct.pack(">I", _crc32c_ref(chunk)))
    return bytes(physical)


def test_e57_preserves_units_and_independent_masks_with_collection_limit(
    tmp_path: Path,
) -> None:
    source = tmp_path / "multi.e57"
    prototype = (
        '<cartesianX type="ScaledInteger" minimum="0" maximum="131071" scale="0.5"/>'
        '<cartesianY type="Float"/><cartesianZ type="Float"/>'
        '<intensity type="Float" precision="single"/>'
        '<cartesianInvalidState type="Integer" minimum="0" maximum="1"/>'
        '<isIntensityInvalid type="Integer" minimum="0" maximum="1"/>'
        '<colorRed type="Integer" minimum="0" maximum="255"/>'
        '<colorGreen type="Integer" minimum="0" maximum="255"/>'
        '<colorBlue type="Integer" minimum="0" maximum="255"/>'
        '<isColorInvalid type="Integer" minimum="0" maximum="1"/>'
    )
    packet = _e57_data_packet(
        [
            _pack_lsb_bits(np.asarray((2, 4, 6), dtype=np.uint64), 17),
            struct.pack("<3d", 4.0, 5.0, 6.0),
            struct.pack("<3d", 7.0, 8.0, 9.0),
            struct.pack("<3f", 1.5, np.nan, 3.5),
            b"\x04",
            b"\x02",
            bytes((1, 2, 3)),
            bytes((4, 5, 6)),
            bytes((7, 8, 9)),
            b"\x01",
        ]
    )
    source.write_bytes(
        _build_e57_bytes(
            prototype_xml=prototype,
            record_count=3,
            packets=[packet],
            second_scan_guid="scan-0002",
        )
    )
    reference = _file_manifest(
        source,
        "e57-multi",
        nondimensionalization={"length": 1.0},
        uncertainty={"position": 0.0},
    )
    contract = phx.SpatialCoordinateContract(
        phx.units.MILLIMETER, coordinate_system="cartesian", reference_frame="scanner"
    )
    provider = phx.sensing.E57Provider()
    with pytest.raises(MemoryError, match="maximum_total_points"):
        provider.read(
            source,
            reference,
            contract,
            campaign_id="e57-multi",
            maximum_points_per_scan=3,
            maximum_total_points=5,
        )
    result = provider.read(
        source,
        reference,
        contract,
        campaign_id="e57-multi",
        maximum_points_per_scan=3,
        maximum_total_points=6,
    )
    assert tuple(scan.scan_guid for scan in result.scans) == ("scan-0001", "scan-0002")
    for scan in result.scans:
        np.testing.assert_array_equal(
            scan.points.support.active_mask, (True, True, False)
        )
        np.testing.assert_allclose(scan.points.support.points[0], (1000, 4000, 7000))
        np.testing.assert_allclose(scan.sensor_to_collection.translation, (1000, 0, 0))
        intensity, color = scan.points.attributes
        np.testing.assert_array_equal(intensity.valid_mask, (True, False, False))
        np.testing.assert_array_equal(color.valid_mask, (False, True, False))
        assert np.isnan(intensity.values[1])
        np.testing.assert_array_equal(color.values[1], (2, 5, 8))


def test_actual_e57_and_cfradial_adapters_are_bounded(tmp_path: Path) -> None:
    assert _crc32c_ref(b"123456789") == 0xE3069283

    # 1. Native E57 Float scan with pose, intensity, color, and invalid mask.
    xs = np.asarray((1.0, 2.0), dtype=np.dtype("<f8"))
    ys = np.asarray((3.0, 4.0), dtype=np.dtype("<f8"))
    zs = np.asarray((5.0, 6.0), dtype=np.dtype("<f8"))
    intensity = np.asarray((0.2, 0.4), dtype=np.dtype("<f4"))
    invalid_bits = _pack_lsb_bits(np.asarray((0, 1), dtype=np.uint64), 1)
    float_e57 = _build_e57_bytes(
        prototype_xml=(
            '<cartesianX type="Float" precision="double"/>'
            '<cartesianY type="Float" precision="double"/>'
            '<cartesianZ type="Float" precision="double"/>'
            '<intensity type="Float" precision="single"/>'
            '<cartesianInvalidState type="Integer" minimum="0" maximum="1"/>'
        ),
        record_count=2,
        packets=[
            _e57_data_packet(
                [
                    xs.tobytes(),
                    ys.tobytes(),
                    zs.tobytes(),
                    intensity.tobytes(),
                    invalid_bits,
                ]
            )
        ],
        rotation_wxyz=(1.0, 0.0, 0.0, 0.0),
        translation_xyz=(1.0, 0.0, 0.0),
    )
    source = tmp_path / "scan.e57"
    source.write_bytes(float_e57)
    reference = _file_manifest(
        source,
        "actual-e57",
        nondimensionalization={"length": 1.0},
        uncertainty={"position": 0.0},
    )
    contract = phx.SpatialCoordinateContract(
        phx.units.METER, coordinate_system="cartesian", reference_frame="scanner"
    )
    imported = phx.sensing.E57Provider().read(
        source,
        reference,
        contract,
        campaign_id="actual-e57",
        maximum_points_per_scan=4,
    )
    assert len(imported.scans) == 1
    np.testing.assert_allclose(
        imported.scans[0].sensor_to_collection.translation,
        (1.0, 0.0, 0.0),
    )
    np.testing.assert_allclose(
        imported.scans[0].points.support.points, ((1.0, 3.0, 5.0), (2.0, 4.0, 6.0))
    )
    np.testing.assert_array_equal(
        imported.scans[0].points.support.active_mask, (True, False)
    )

    # 2. Unaligned 19-bit ScaledInteger spanning multiple 1024-byte pages + skipped empty packet.
    n_pts = 480
    minimum = -100_000
    maximum = minimum + (1 << 19) - 1  # exact 19-bit span
    scale = 0.001
    offset = 1.25
    raw_x = (np.arange(n_pts, dtype=np.uint64) * np.uint64(977)) % np.uint64(1 << 19)
    raw_y = (
        np.arange(n_pts, dtype=np.uint64) * np.uint64(541) + np.uint64(17)
    ) % np.uint64(1 << 19)
    raw_z = (
        np.arange(n_pts, dtype=np.uint64) * np.uint64(233) + np.uint64(99)
    ) % np.uint64(1 << 19)
    row_idx = np.arange(n_pts, dtype=np.uint64)
    bx = _pack_lsb_bits(raw_x, 19)
    by = _pack_lsb_bits(raw_y, 19)
    bz = _pack_lsb_bits(raw_z, 19)
    br = _pack_lsb_bits(row_idx, 9)
    mid = len(bx) // 2
    mid_r = len(br) // 2
    empty_packet = struct.pack("<BBH", 2, 0, 7) + b"\x00" * 4
    scaled_e57 = _build_e57_bytes(
        prototype_xml=(
            f'<cartesianX type="ScaledInteger" minimum="{minimum}" maximum="{maximum}" scale="{scale}" offset="{offset}"/>'
            f'<cartesianY type="ScaledInteger" minimum="{minimum}" maximum="{maximum}" scale="{scale}" offset="{offset}"/>'
            f'<cartesianZ type="ScaledInteger" minimum="{minimum}" maximum="{maximum}" scale="{scale}" offset="{offset}"/>'
            f'<rowIndex type="Integer" minimum="0" maximum="{n_pts - 1}"/>'
        ),
        record_count=n_pts,
        packets=[
            _e57_data_packet([bx[:mid], by[:mid], bz[:mid], br[:mid_r]]),
            empty_packet,
            _e57_data_packet([bx[mid:], by[mid:], bz[mid:], br[mid_r:]]),
        ],
        codecs_xml=(
            '<codecs type="Vector">'
            '<vectorChild type="Structure"><inputs type="Vector"><vectorChild type="String">cartesianX</vectorChild></inputs><bitPackCodec type="Structure"/></vectorChild>'
            '<vectorChild type="Structure"><inputs type="Vector"><vectorChild type="String">cartesianY</vectorChild></inputs><bitPackCodec type="Structure"/></vectorChild>'
            '<vectorChild type="Structure"><inputs type="Vector"><vectorChild type="String">cartesianZ</vectorChild></inputs><bitPackCodec type="Structure"/></vectorChild>'
            '<vectorChild type="Structure"><inputs type="Vector"><vectorChild type="String">rowIndex</vectorChild></inputs><bitPackCodec type="Structure"/></vectorChild>'
            "</codecs>"
        ),
        guid="scan-19bit",
    )
    assert len(scaled_e57) > 3 * 1024
    scaled_path = tmp_path / "scaled_19bit.e57"
    scaled_path.write_bytes(scaled_e57)
    scaled_ref = _file_manifest(
        scaled_path,
        "e57-19bit",
        nondimensionalization={"length": 1.0},
        uncertainty={"position": 0.0},
    )
    scaled_imported = phx.sensing.E57Provider().read(
        scaled_path,
        scaled_ref,
        contract,
        campaign_id="e57-19bit",
        maximum_points_per_scan=1000,
    )
    expected_xyz = np.column_stack(
        (
            (raw_x.astype(np.int64) + minimum) * scale + offset,
            (raw_y.astype(np.int64) + minimum) * scale + offset,
            (raw_z.astype(np.int64) + minimum) * scale + offset,
        )
    )
    np.testing.assert_allclose(
        scaled_imported.scans[0].points.support.points, expected_xyz
    )
    np.testing.assert_array_equal(scaled_imported.scans[0].row_indices, np.arange(n_pts))

    # 3. Pre-decode maximum_points_per_scan refusal.
    with pytest.raises(MemoryError, match="maximum_points_per_scan"):
        phx.sensing.E57Provider().read(
            scaled_path,
            scaled_ref,
            contract,
            campaign_id="e57-over-limit",
            maximum_points_per_scan=100,
        )

    # 4. Page CRC-32C corruption, unknown codec, and XXE refusal.
    corrupt = bytearray(scaled_e57)
    corrupt[1024 + 50] ^= 0x01
    corrupt_path = tmp_path / "corrupt.e57"
    corrupt_path.write_bytes(bytes(corrupt))
    with pytest.raises(ValueError, match="CRC-32C"):
        phx.sensing.E57Provider().read(
            corrupt_path,
            _file_manifest(
                corrupt_path,
                "e57-corrupt",
                nondimensionalization={"length": 1.0},
                uncertainty={"position": 0.0},
            ),
            contract,
            campaign_id="e57-corrupt",
            maximum_points_per_scan=1000,
        )

    unknown_codec_path = tmp_path / "unknown_codec.e57"
    unknown_codec_path.write_bytes(
        _build_e57_bytes(
            prototype_xml=(
                '<cartesianX type="Float" precision="double"/>'
                '<cartesianY type="Float" precision="double"/>'
                '<cartesianZ type="Float" precision="double"/>'
            ),
            record_count=2,
            packets=[_e57_data_packet([xs.tobytes(), ys.tobytes(), zs.tobytes()])],
            codecs_xml=(
                '<codecs type="Vector">'
                '<vectorChild type="Structure"><inputs type="Vector"><vectorChild type="String">cartesianX</vectorChild></inputs><vendorCodec type="Structure"/></vectorChild>'
                "</codecs>"
            ),
        )
    )
    with pytest.raises(ValueError, match="Unsupported E57 codec"):
        phx.sensing.E57Provider().read(
            unknown_codec_path,
            _file_manifest(
                unknown_codec_path,
                "e57-unknown-codec",
                nondimensionalization={"length": 1.0},
                uncertainty={"position": 0.0},
            ),
            contract,
            campaign_id="e57-unknown-codec",
            maximum_points_per_scan=10,
        )

    xxe_path = tmp_path / "xxe.e57"
    xxe_path.write_bytes(
        _build_e57_bytes(
            prototype_xml=(
                '<cartesianX type="Float" precision="double"/>'
                '<cartesianY type="Float" precision="double"/>'
                '<cartesianZ type="Float" precision="double"/>'
            ),
            record_count=2,
            packets=[_e57_data_packet([xs.tobytes(), ys.tobytes(), zs.tobytes()])],
            xml_prefix='<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>\n',
        )
    )
    with pytest.raises(ValueError, match="external semantics|XML"):
        phx.sensing.E57Provider().read(
            xxe_path,
            _file_manifest(
                xxe_path,
                "e57-xxe",
                nondimensionalization={"length": 1.0},
                uncertainty={"position": 0.0},
            ),
            contract,
            campaign_id="e57-xxe",
            maximum_points_per_scan=10,
        )

    # 5. Native CfRadial NetCDF-3 (scipy) and NetCDF-4 (h5py) admission.
    radar_nc3 = tmp_path / "radar_v3.nc"
    with netcdf_file(str(radar_nc3), "w", version=1) as nc:
        nc.instrument_name = "synthetic-radar"
        nc.coordinate_frame = "synthetic-radar"
        nc.createDimension("ray", 2)
        nc.createDimension("range", 2)
        az = nc.createVariable("azimuth", "d", ("ray",))
        az[:] = np.asarray((0.0, 1.0), dtype=np.float64)
        az.units = "rad"
        el = nc.createVariable("elevation", "d", ("ray",))
        el[:] = np.asarray((0.1, 0.1), dtype=np.float64)
        el.units = "rad"
        rg = nc.createVariable("range", "d", ("range",))
        rg[:] = np.asarray((100.0, 200.0), dtype=np.float64)
        rg.units = "m"
        refl = nc.createVariable("reflectivity", "d", ("ray", "range"))
        refl[:] = np.asarray(((1.0, 2.0), (3.0, 4.0)), dtype=np.float64)
        refl.units = "1"
    radar_nc3_res = phx.sensing.CfRadialProvider().read(
        radar_nc3,
        _file_manifest(
            radar_nc3,
            "actual-cfradial-nc3",
            nondimensionalization={"signal": 1.0},
            uncertainty={"reflectivity": 0.0},
        ),
        campaign_id="actual-radar-nc3",
        quantity_units={"reflectivity": phx.units.ONE},
        angle_unit=phx.units.RADIAN,
        range_unit=phx.units.METER,
        frame_id="synthetic-radar",
        maximum_gates=8,
    )
    assert radar_nc3_res.assets[0].field.values.shape == (2, 2)
    np.testing.assert_allclose(
        radar_nc3_res.assets[0].field.values, ((1.0, 2.0), (3.0, 4.0))
    )

    radar_nc4 = tmp_path / "radar_v4.nc"
    with h5py.File(radar_nc4, "w") as h5:
        h5.attrs["instrument_name"] = "synthetic-radar"
        ray = h5.create_dataset("ray", data=[0, 1])
        ray.make_scale("ray")
        h5.attrs["coordinate_frame"] = "synthetic-radar"
        d_az = h5.create_dataset("azimuth", data=np.asarray((0.0, 1.0), dtype=np.float64))
        d_az.dims[0].attach_scale(ray)
        d_az.attrs["units"] = "rad"
        d_el = h5.create_dataset(
            "elevation", data=np.asarray((0.1, 0.1), dtype=np.float64)
        )
        d_el.dims[0].attach_scale(ray)
        d_el.attrs["units"] = "rad"
        d_rg = h5.create_dataset(
            "range", data=np.asarray((100.0, 200.0), dtype=np.float64)
        )
        d_rg.make_scale("range")
        d_rg.attrs["units"] = "m"
        d_rf = h5.create_dataset(
            "reflectivity", data=np.asarray(((1.0, 2.0), (3.0, 4.0)), dtype=np.float64)
        )
        d_rf.dims[0].attach_scale(ray)
        d_rf.dims[1].attach_scale(d_rg)
        d_rf.attrs["units"] = "1"
    radar_nc4_res = phx.sensing.CfRadialProvider().read(
        radar_nc4,
        _file_manifest(
            radar_nc4,
            "actual-cfradial-nc4",
            nondimensionalization={"signal": 1.0},
            uncertainty={"reflectivity": 0.0},
        ),
        campaign_id="actual-radar-nc4",
        quantity_units={"reflectivity": phx.units.ONE},
        angle_unit=phx.units.RADIAN,
        range_unit=phx.units.METER,
        frame_id="synthetic-radar",
        maximum_gates=8,
    )
    assert radar_nc4_res.assets[0].field.values.shape == (2, 2)
    np.testing.assert_allclose(
        radar_nc4_res.assets[0].field.values, ((1.0, 2.0), (3.0, 4.0))
    )


def test_actual_rosbag_laser_scan_and_rgb_image_admission(tmp_path: Any) -> None:
    rosbags = pytest.importorskip("rosbags")
    # ty: ignore[import-not-found]
    from rosbags.rosbag2 import Writer

    # ty: ignore[import-not-found]
    from rosbags.typesys import get_typestore, Stores

    del rosbags
    typestore = get_typestore(Stores.ROS2_JAZZY)
    time_type = typestore.types["builtin_interfaces/msg/Time"]
    header_type = typestore.types["std_msgs/msg/Header"]
    scan_type = typestore.types["sensor_msgs/msg/LaserScan"]
    image_type = typestore.types["sensor_msgs/msg/Image"]
    message_type = "sensor_msgs/msg/LaserScan"
    image_message_type = "sensor_msgs/msg/Image"
    message = scan_type(
        header_type(time_type(0, 0), "sensor"),
        0.0,
        0.5,
        0.5,
        0.0,
        0.1,
        0.1,
        10.0,
        np.asarray((1.0, 2.0), dtype=np.float32),
        np.asarray((), dtype=np.float32),
    )
    image_message = image_type(
        header_type(time_type(0, 1), "camera"),
        2,
        2,
        "rgb8",
        0,
        8,
        np.asarray(
            (
                1,
                2,
                3,
                4,
                5,
                6,
                0,
                0,
                7,
                8,
                9,
                10,
                11,
                12,
                0,
                0,
            ),
            dtype=np.uint8,
        ),
    )
    source = tmp_path / "bag"
    with Writer(source, version=9) as writer:
        connection = writer.add_connection("/scan", message_type, typestore=typestore)
        writer.write(
            connection,
            0,
            typestore.serialize_cdr(message, message_type),
        )
        image_connection = writer.add_connection(
            "/image", image_message_type, typestore=typestore
        )
        writer.write(
            image_connection,
            1,
            typestore.serialize_cdr(image_message, image_message_type),
        )
    members = tuple(sorted(value for value in source.rglob("*") if value.is_file()))
    digest = sha256()
    for member in members:
        relative = str(member.relative_to(source)).encode()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(member.read_bytes())
    reference = phx.qualification.ReferenceArtifactManifest(
        "actual-rosbag",
        checksum_algorithm="sha256",
        checksum=digest.hexdigest(),
        size_bytes=sum(value.stat().st_size for value in members),
        license_id="synthetic",
        commercial_use_permitted=True,
        redistribution_permitted=True,
        training_use_permitted=True,
        export_permitted=True,
        export_classification="public",
        nondimensionalization={"range": 1.0},
        uncertainty={"range": 0.0},
        lineage_ids=("synthetic",),
    )
    profiles = (
        phx.sensing.RosTopicProfile(
            "/scan",
            message_type,
            phx.sensing.RosMessageKind.LASER_SCAN,
            "sensor",
        ),
        phx.sensing.RosTopicProfile(
            "/image",
            image_message_type,
            phx.sensing.RosMessageKind.IMAGE,
            "camera",
        ),
    )
    result = phx.sensing.RosbagImportPlan(profiles).read(
        source, reference, campaign_id="actual-ros"
    )
    range_asset = next(
        asset
        for asset in result.collection.assets
        if asset.field.quantity.name == "range"
    )
    image_asset = next(
        asset
        for asset in result.collection.assets
        if asset.field.quantity.name == "values"
    )
    np.testing.assert_allclose(range_asset.field.values, (1.0, 2.0))
    np.testing.assert_array_equal(
        image_asset.field.values,
        np.asarray(
            (
                ((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)),
                ((7.0, 8.0, 9.0), (10.0, 11.0, 12.0)),
            )
        ),
    )
    # ty: ignore[missing-attribute]
    assert image_asset.field.support.frame_id == "camera"


def _build_xtf_bytes(
    chan_specs: list[tuple[int, int, int]],
    packets: list[bytes],
    *,
    legacy_samples: int = 0,
) -> bytes:
    total_chans = len(chan_specs)
    extra_blocks = max(0, (total_chans - 6 + 7) // 8)
    header = bytearray(1024 + extra_blocks * 1024)
    header[0] = 123
    struct.pack_into("<H", header, 166, total_chans)
    for index, (unipolar, bytes_per_sample, sample_format) in enumerate(chan_specs):
        base = 256 + index * 128 if index < 6 else 1024 + (index - 6) * 128
        header[base] = 1
        struct.pack_into("<HH", header, base + 4, unipolar, bytes_per_sample)
        struct.pack_into("<I", header, base + 8, legacy_samples)
        header[base + 74] = sample_format
    return bytes(header) + b"".join(packets)


def _xtf_ping_packet(
    channel_payloads: list[tuple[int, bytes, int]],
    *,
    align_64: bool = False,
) -> bytes:
    body = bytearray(256)
    for chan_num, raw_samples, num_samples in channel_payloads:
        ch_hdr = bytearray(64)
        struct.pack_into("<H", ch_hdr, 0, chan_num)
        struct.pack_into("<I", ch_hdr, 42, num_samples)
        body.extend(ch_hdr)
        body.extend(raw_samples)
    if align_64:
        pad = (-len(body)) % 64
        body.extend(b"\x00" * pad)
    struct.pack_into(
        "<HBBHHHI",
        body,
        0,
        0xFACE,
        0,
        0,
        len(channel_payloads),
        0,
        0,
        len(body),
    )
    return bytes(body)


def _xtf_note_packet(note_bytes: int = 64) -> bytes:
    pkt = bytearray(note_bytes)
    struct.pack_into("<HBBHHHI", pkt, 0, 0xFACE, 1, 0, 0, 0, 0, note_bytes)
    return bytes(pkt)


def _xtf_bathymetry_packet() -> bytes:
    packet = bytearray(320)
    struct.pack_into("<HBBHHHI", packet, 0, 0xFACE, 2, 0, 1, 0, 0, len(packet))
    # A bathymetry packet carries an opaque vendor payload, not ping-channel headers.
    packet[256:264] = struct.pack("<2f", 3.5, 8.0)
    return bytes(packet)


def test_actual_xtf_side_scan_admission(tmp_path: Path) -> None:
    def _sonar_acq(num_channels: int, num_samples: int) -> phx.sensing.SonarAcquisition:
        axis = phx.measurement.SampleTimeAxis(
            "xtf-time", np.linspace(0.0, 0.003, num_samples), phx.units.SECOND
        )
        return phx.sensing.SonarAcquisition(
            np.zeros(3),
            np.zeros((num_channels, 3)),
            1500.0,
            phx.units.derived_unit("m/s", ((phx.units.METER, 1), (phx.units.SECOND, -1))),
            axis,
            phx.SpatialCoordinateContract(
                phx.units.METER,
                coordinate_system="cartesian",
                reference_frame="sonar",
            ),
            "xtf-acquisition",
        )

    # 1. Unipolar 32-bit ping + non-ping note packet + alignment padding.
    samples = np.asarray((1, 2, 3, 2**31 + 4), dtype=np.dtype("<u4"))
    source = tmp_path / "side-scan.xtf"
    source.write_bytes(
        _build_xtf_bytes(
            [(1, 4, 2)],
            [
                _xtf_note_packet(64),
                _xtf_ping_packet([(0, samples.tobytes(), 4)], align_64=True),
            ],
        )
    )
    reference = _file_manifest(
        source,
        "actual-xtf",
        nondimensionalization={"pressure": 1.0},
        uncertainty={"pressure": 0.0},
    )
    result = phx.sensing.XtfSideScanProvider().read(
        source,
        reference,
        _sonar_acq(1, 4),
        asset_id="xtf-side-scan",
        pressure_scale_pascals_per_count=1.0,
        maximum_samples=8,
    )
    np.testing.assert_allclose(result.measurement.field.values, ((1, 2, 3, 2**31 + 4),))

    # 2. >6-channel overflow header (8 channels -> 1 overflow 1024B block) + multiple SampleFormats.
    chan_specs = [
        (0, 2, 0),  # ch 0: legacy signed int16
        (1, 1, 8),  # ch 1: uint8
        (0, 4, 2),  # ch 2: int32
        (1, 2, 3),  # ch 3: uint16
        (0, 4, 5),  # ch 4: float32
        (1, 2, 3),  # ch 5: uint16
        (1, 2, 3),  # ch 6 (overflow block)
        (0, 4, 5),  # ch 7 (overflow block): float32
    ]
    ch0_data = np.asarray((-10, 20, -30, 40), dtype=np.dtype("<i2"))
    ch7_data = np.asarray((1.5, -2.5, 3.5), dtype=np.dtype("<f4"))
    overflow_path = tmp_path / "overflow.xtf"
    overflow_path.write_bytes(
        _build_xtf_bytes(
            chan_specs,
            [
                _xtf_bathymetry_packet(),
                _xtf_ping_packet(
                    [(0, ch0_data.tobytes(), 4), (7, ch7_data.tobytes(), 3)],
                    align_64=True,
                ),
            ],
        )
    )
    overflow_res = phx.sensing.XtfSideScanProvider().read(
        overflow_path,
        _file_manifest(
            overflow_path,
            "overflow-xtf",
            nondimensionalization={"pressure": 1.0},
            uncertainty={"pressure": 0.0},
        ),
        _sonar_acq(2, 4),
        asset_id="xtf-overflow",
        pressure_scale_pascals_per_count=2.0,
        maximum_samples=16,
    )
    np.testing.assert_allclose(
        overflow_res.measurement.field.values,
        ((-20.0, 40.0, -60.0, 80.0), (3.0, -5.0, 7.0, 0.0)),
    )
    np.testing.assert_array_equal(
        overflow_res.measurement.field.valid_mask,
        ((True, True, True, True), (True, True, True, False)),
    )
    legacy = tmp_path / "legacy.xtf"
    legacy.write_bytes(
        _build_xtf_bytes(
            [(0, 2, 0)],
            [_xtf_ping_packet([(0, ch0_data.tobytes(), 0)])],
            legacy_samples=4,
        )
    )
    legacy_result = phx.sensing.XtfSideScanProvider().read(
        legacy,
        _file_manifest(
            legacy,
            "legacy-xtf",
            nondimensionalization={"pressure": 1.0},
            uncertainty={"pressure": 0.0},
        ),
        _sonar_acq(1, 4),
        asset_id="xtf-legacy",
        pressure_scale_pascals_per_count=1.0,
    )
    np.testing.assert_array_equal(legacy_result.measurement.field.values[0], ch0_data)

    # 3. Limits and unsupported SampleFormat refusal.
    with pytest.raises(MemoryError, match="maximum_channels"):
        phx.sensing.XtfSideScanProvider().read(
            overflow_path,
            _file_manifest(
                overflow_path,
                "overflow-xtf-ch",
                nondimensionalization={"pressure": 1.0},
                uncertainty={"pressure": 0.0},
            ),
            _sonar_acq(2, 4),
            asset_id="xtf-limit-ch",
            pressure_scale_pascals_per_count=1.0,
            maximum_channels=1,
        )
    with pytest.raises(MemoryError, match="maximum_samples"):
        phx.sensing.XtfSideScanProvider().read(
            overflow_path,
            _file_manifest(
                overflow_path,
                "overflow-xtf-smp",
                nondimensionalization={"pressure": 1.0},
                uncertainty={"pressure": 0.0},
            ),
            _sonar_acq(2, 4),
            asset_id="xtf-limit-smp",
            pressure_scale_pascals_per_count=1.0,
            maximum_samples=6,
        )
    bad_fmt_path = tmp_path / "ibm_float.xtf"
    bad_fmt_path.write_bytes(
        _build_xtf_bytes(
            [(0, 4, 1)],
            [_xtf_ping_packet([(0, b"\x00" * 16, 4)])],
        )
    )
    with pytest.raises(ValueError, match="SampleFormat=1"):
        phx.sensing.XtfSideScanProvider().read(
            bad_fmt_path,
            _file_manifest(
                bad_fmt_path,
                "bad-xtf",
                nondimensionalization={"pressure": 1.0},
                uncertainty={"pressure": 0.0},
            ),
            _sonar_acq(1, 4),
            asset_id="xtf-bad-fmt",
            pressure_scale_pascals_per_count=1.0,
        )
