import struct
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import phydrax as phx


def _manifest() -> Any:
    return phx.qualification.ReferenceArtifactManifest(
        "synthetic-lidar",
        checksum_algorithm="sha256",
        checksum="3" * 64,
        size_bytes=1,
        license_id="synthetic",
        commercial_use_permitted=True,
        redistribution_permitted=True,
        training_use_permitted=True,
        export_permitted=True,
        export_classification="public",
        nondimensionalization={"length": 1.0},
        uncertainty={"range": 0.01},
        lineage_ids=("synthetic",),
    )


def _manifest_for_file(
    path: Path, name: str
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
        nondimensionalization={"length": 1.0},
        uncertainty={"position": 0.01},
        lineage_ids=("synthetic",),
    )


def _write_las_file(
    path: Path,
    *,
    version_minor: int,
    point_format: int,
    points: np.ndarray,
    intensity: np.ndarray,
    return_number: np.ndarray,
    number_of_returns: np.ndarray,
    classification: np.ndarray,
    gps_time: np.ndarray | None = None,
    scales: tuple[float, float, float] = (0.001, 0.001, 0.001),
    offsets: tuple[float, float, float] = (0.0, 0.0, 0.0),
    extra_bytes: int = 0,
    format_flags: int = 0,
    classification_high_bits: int = 0,
    gps_standard_time: bool = False,
) -> None:
    min_lengths = {0: 20, 1: 28, 2: 26, 3: 34, 6: 30}
    header_size = {3: 235, 4: 375}.get(version_minor, 227)
    marker = b"\xcc\xdd" if version_minor == 0 else b""
    record_length = min_lengths[point_format] + extra_bytes
    count = points.shape[0]
    header = bytearray(header_size)
    header[0:4] = b"LASF"
    header[24] = 1
    header[25] = version_minor
    struct.pack_into("<H", header, 6, int(gps_standard_time))
    struct.pack_into("<HI", header, 94, header_size, header_size + len(marker))
    header[104] = point_format | format_flags
    struct.pack_into("<H", header, 105, record_length)
    if version_minor == 4:
        legacy_count = 0 if point_format >= 6 else count
        struct.pack_into("<I", header, 107, legacy_count)
        struct.pack_into("<Q", header, 247, count)
    else:
        struct.pack_into("<I", header, 107, count)
    struct.pack_into("<6d", header, 131, *scales, *offsets)

    payload = bytearray(count * record_length)
    sx, sy, sz = scales
    ox, oy, oz = offsets
    for index in range(count):
        base = index * record_length
        xi = int(round((float(points[index, 0]) - ox) / sx))
        yi = int(round((float(points[index, 1]) - oy) / sy))
        zi = int(round((float(points[index, 2]) - oz) / sz))
        struct.pack_into("<iiiH", payload, base, xi, yi, zi, int(intensity[index]))
        if point_format <= 5:
            flags = (int(return_number[index]) & 0x07) | (
                (int(number_of_returns[index]) & 0x07) << 3
            )
            payload[base + 14] = flags
            payload[base + 15] = (int(classification[index]) & 0x1F) | (
                classification_high_bits & 0xE0
            )
            if point_format in (1, 3) and gps_time is not None:
                struct.pack_into("<d", payload, base + 20, float(gps_time[index]))
        else:
            return_flags = (int(return_number[index]) & 0x0F) | (
                (int(number_of_returns[index]) & 0x0F) << 4
            )
            payload[base + 14] = return_flags
            payload[base + 16] = int(classification[index]) & 0xFF
            if gps_time is not None:
                struct.pack_into("<d", payload, base + 22, float(gps_time[index]))
    path.write_bytes(bytes(header) + marker + bytes(payload))


def test_lidar_ranges_cartesianize_without_turning_no_returns_into_points() -> None:
    contract = phx.SpatialCoordinateContract(
        phx.units.METER,
        coordinate_system="cartesian-world",
        reference_frame="world",
    )
    rays = phx.measurement.RaySampleSupport(
        np.zeros((3, 3)),
        np.asarray(((0.0, 0.0, 2.0), (0.0, 3.0, 0.0), (1.0, 0.0, 0.0))),
        ("pulse-0", "pulse-1", "pulse-2"),
        contract,
        active_mask=np.asarray((True, True, True)),
        far=np.asarray((10.0, 10.0, 10.0)),
    )
    quantity = phx.measurement.QuantitySpec(
        "lidar", "range", "range", phx.units.METER, "physical.range"
    )
    field = phx.measurement.QuantityField(
        "ranges",
        quantity,
        phx.measurement.ValueLayout.scalar(),
        rays,
        phx.measurement.SamplingSemantics(phx.measurement.SpatialSamplingKind.EVENT),
        np.asarray((2.0, 3.0, np.nan)),
        np.asarray((True, True, False)),
        phx.measurement.IndependentStandardUncertainty(
            np.asarray((0.1, 0.1, 0.1)), phx.units.METER
        ),
    )
    asset = phx.measurement.MeasurementAsset.from_single_reference(
        "scan-ranges",
        field,
        _manifest(),
        phx.measurement.DerivationRecord(
            phx.measurement.DataOrigin.EXTERNAL,
            phx.measurement.DataStage.CALIBRATED,
        ),
    )
    product = phx.measurement.cartesianize_lidar_scan(phx.measurement.LidarScan(asset))
    np.testing.assert_allclose(
        product.support.points[:2], ((0.0, 0.0, 2.0), (0.0, 3.0, 0.0))
    )
    # ty: ignore[not-subscriptable]
    assert not product.support.active_mask[2]
    np.testing.assert_allclose(product.support.points[2], (0.0, 0.0, 0.0))
    assert product.references[0].manifest_id == asset.references[0].manifest_id


def test_las_provider_preserves_derived_point_attributes(tmp_path: Path) -> None:
    source = tmp_path / "points_v12_f3.las"
    _write_las_file(
        source,
        version_minor=2,
        point_format=3,
        points=np.asarray(((1.0, 3.0, 5.0), (2.0, 4.0, 6.0)), dtype=np.float64),
        intensity=np.asarray((7, 8), dtype=np.uint16),
        return_number=np.asarray((1, 2), dtype=np.uint8),
        number_of_returns=np.asarray((2, 3), dtype=np.uint8),
        classification=np.asarray((2, 5), dtype=np.uint8),
        gps_time=np.asarray((100.25, 100.5), dtype=np.float64),
        offsets=(10.0, -5.0, 2.0),
        classification_high_bits=0xA0,
    )
    reference = _manifest_for_file(source, "bounded-las-f3")
    contract = phx.SpatialCoordinateContract(
        phx.units.METER,
        coordinate_system="cartesian-world",
        reference_frame="world",
    )
    product, report = phx.measurement.LasPointProvider().read(
        source,
        reference,
        contract,
        product_id="las-points",
        maximum_points=10,
    )
    np.testing.assert_allclose(product.support.points, ((1.0, 3.0, 5.0), (2.0, 4.0, 6.0)))
    by_name = {field.quantity.name: field.values for field in product.attributes}
    assert set(by_name) == {
        "return-intensity",
        "return-number",
        "return-count",
        "classification",
        "gps-time",
    }
    np.testing.assert_array_equal(by_name["return-intensity"], (7, 8))
    np.testing.assert_array_equal(by_name["return-number"], (1, 2))
    np.testing.assert_array_equal(by_name["return-count"], (2, 3))
    np.testing.assert_array_equal(by_name["classification"], (2, 5))
    np.testing.assert_allclose(by_name["gps-time"], (100.25, 100.5))
    assert report.valid


def test_las_format0_extra_bytes_and_las14_format6(tmp_path: Path) -> None:
    contract = phx.SpatialCoordinateContract(
        phx.units.METER,
        coordinate_system="cartesian-world",
        reference_frame="world",
    )
    f0_path = tmp_path / "format0_extra.las"
    _write_las_file(
        f0_path,
        version_minor=2,
        point_format=0,
        points=np.asarray(((-1.5, 2.5, 0.5), (4.0, -3.0, 7.25)), dtype=np.float64),
        intensity=np.asarray((12, 34), dtype=np.uint16),
        return_number=np.asarray((1, 5), dtype=np.uint8),
        number_of_returns=np.asarray((1, 5), dtype=np.uint8),
        classification=np.asarray((3, 17), dtype=np.uint8),
        extra_bytes=12,
    )
    f0_product, _ = phx.measurement.LasPointProvider().read(
        f0_path,
        _manifest_for_file(f0_path, "las-f0-extra"),
        contract,
        product_id="las-f0",
        maximum_points=10,
    )
    np.testing.assert_allclose(
        f0_product.support.points, ((-1.5, 2.5, 0.5), (4.0, -3.0, 7.25))
    )
    f0_names = {field.quantity.name for field in f0_product.attributes}
    assert "gps-time" not in f0_names

    f6_path = tmp_path / "las14_format6.las"
    _write_las_file(
        f6_path,
        version_minor=4,
        point_format=6,
        points=np.asarray(((10.1, 20.2, 30.3), (11.4, 21.5, 31.6)), dtype=np.float64),
        intensity=np.asarray((100, 200), dtype=np.uint16),
        return_number=np.asarray((9, 14), dtype=np.uint8),
        number_of_returns=np.asarray((12, 15), dtype=np.uint8),
        classification=np.asarray((64, 200), dtype=np.uint8),
        gps_time=np.asarray((5000.125, 5000.25), dtype=np.float64),
        extra_bytes=4,
        gps_standard_time=True,
    )
    f6_product, report = phx.measurement.LasPointProvider().read(
        f6_path,
        _manifest_for_file(f6_path, "las14-f6"),
        contract,
        product_id="las-f6",
        maximum_points=10,
    )
    np.testing.assert_allclose(
        f6_product.support.points, ((10.1, 20.2, 30.3), (11.4, 21.5, 31.6))
    )
    f6_attrs = {field.quantity.name: field.values for field in f6_product.attributes}
    np.testing.assert_array_equal(f6_attrs["return-number"], (9, 14))
    np.testing.assert_array_equal(f6_attrs["return-count"], (12, 15))
    np.testing.assert_array_equal(f6_attrs["classification"], (64, 200))
    np.testing.assert_allclose(f6_attrs["gps-time"], (5000.125, 5000.25))
    assert any(
        "adjusted standard GPS time" in assumption for assumption in report.assumptions
    )


def test_las_10_classification_uses_the_entire_byte(tmp_path: Path) -> None:
    source = tmp_path / "legacy.las"
    _write_las_file(
        source,
        version_minor=0,
        point_format=0,
        points=np.asarray(((1.0, 2.0, 3.0),)),
        intensity=np.asarray((42,), dtype=np.uint16),
        return_number=np.asarray((1,), dtype=np.uint8),
        number_of_returns=np.asarray((1,), dtype=np.uint8),
        classification=np.asarray((5,), dtype=np.uint8),
        classification_high_bits=0xA0,
    )
    product, _ = phx.measurement.LasPointProvider().read(
        source,
        _manifest_for_file(source, "las-10"),
        phx.SpatialCoordinateContract(
            phx.units.METER, coordinate_system="cartesian", reference_frame="survey"
        ),
        product_id="las-10",
    )
    by_name = {field.quantity.name: field.values for field in product.attributes}
    np.testing.assert_array_equal(by_name["classification"], (0xA5,))
    np.testing.assert_allclose(product.support.points, ((1.0, 2.0, 3.0),))


def test_las_rejects_truncated_points_before_extended_records(tmp_path: Path) -> None:
    source = tmp_path / "survey.las"
    _write_las_file(
        source,
        version_minor=4,
        point_format=6,
        points=np.asarray(((1.0, 2.0, 3.0), (4.0, 5.0, 6.0))),
        intensity=np.asarray((42, 43), dtype=np.uint16),
        return_number=np.ones(2, dtype=np.uint8),
        number_of_returns=np.ones(2, dtype=np.uint8),
        classification=np.asarray((5, 6), dtype=np.uint8),
        gps_time=np.arange(2.0),
    )
    # The final point is one byte short, but the subsequent EVLR makes the
    # physical file long enough that a check against file size alone would pass.
    truncated_points = bytearray(source.read_bytes()[:-1])
    struct.pack_into("<QI", truncated_points, 235, len(truncated_points), 1)
    evlr = struct.pack("<H16sHQ32s", 0, b"test", 1, 1, b"survey metadata") + b"\0"
    source.write_bytes(truncated_points + evlr)
    with pytest.raises(ValueError, match="point data is truncated"):
        phx.measurement.LasPointProvider().read(
            source,
            _manifest_for_file(source, "las-evlr"),
            phx.SpatialCoordinateContract(
                phx.units.METER, coordinate_system="cartesian", reference_frame="survey"
            ),
            product_id="las-evlr",
        )


def test_las_provider_refuses_laz_and_enforces_point_limits(tmp_path: Path) -> None:
    contract = phx.SpatialCoordinateContract(
        phx.units.METER,
        coordinate_system="cartesian-world",
        reference_frame="world",
    )
    laz_path = tmp_path / "compressed.laz"
    _write_las_file(
        laz_path,
        version_minor=2,
        point_format=0,
        points=np.asarray(((1.0, 2.0, 3.0),), dtype=np.float64),
        intensity=np.asarray((1,), dtype=np.uint16),
        return_number=np.asarray((1,), dtype=np.uint8),
        number_of_returns=np.asarray((1,), dtype=np.uint8),
        classification=np.asarray((1,), dtype=np.uint8),
        format_flags=0x80,
    )
    with pytest.raises(ValueError, match="LAZ"):
        phx.measurement.LasPointProvider().read(
            laz_path,
            _manifest_for_file(laz_path, "laz-file"),
            contract,
            product_id="laz-test",
            maximum_points=10,
        )

    over_path = tmp_path / "too_many.las"
    _write_las_file(
        over_path,
        version_minor=2,
        point_format=0,
        points=np.zeros((5, 3), dtype=np.float64),
        intensity=np.ones((5,), dtype=np.uint16),
        return_number=np.ones((5,), dtype=np.uint8),
        number_of_returns=np.ones((5,), dtype=np.uint8),
        classification=np.ones((5,), dtype=np.uint8),
    )
    with pytest.raises(MemoryError, match="maximum_points"):
        phx.measurement.LasPointProvider().read(
            over_path,
            _manifest_for_file(over_path, "over-las"),
            contract,
            product_id="over-test",
            maximum_points=3,
        )
