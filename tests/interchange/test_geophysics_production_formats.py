#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


import hashlib
import struct
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import h5py
import numpy as np
import pytest
from scipy.io import netcdf_file

import phydrax as phx
from phydrax.interchange import (
    BoreholeTrajectory,
    bounded_resource_from_bytes,
    CoordinateTransformPlan,
    decode_segy_rev2_bytes,
    ElectricalTabularSurvey,
    GeospatialContract,
    LeapSecondTable,
    QualifiedGeospatialGrid,
    read_cf_netcdf_grid,
    read_consolidated_zip_zarr_grid,
    read_edi_impedance,
    read_electrical_survey_csv,
    read_emtf_xml_impedance,
    read_geotiff_grid,
    read_icgem_gfc,
    read_las_curve,
    read_miniseed3,
    read_rinex_observations,
    read_sac,
    read_sinex_positions,
    read_stationxml,
    ResourceLimits,
    SEGYRev2IEEEProfile,
    TimeReferenceContract,
)
from phydrax.units import DEGREE, METER, PASCAL, RADIAN, UnitDefinition


def _limits(max_bytes: Any = 10_000_000) -> Any:
    return ResourceLimits(max_bytes, 8, 100_000, 100_000, 100)


def _local(registration: Any = "pixel") -> Any:
    return GeospatialContract.local_cartesian(
        phx.SpatialCoordinateContract(METER, reference_frame="survey"),
        vertical_datum="local",
        registration=registration,
        mask_semantics="valid_true",
    )


def _geographic(*, angular_unit: UnitDefinition = DEGREE) -> Any:
    return GeospatialContract(
        phx.SpatialCoordinateContract(METER, reference_frame="earth"),
        horizontal_crs="EPSG:4326",
        horizontal_kind="geographic",
        horizontal_axes=("longitude", "latitude"),
        horizontal_units=(angular_unit, angular_unit),
        horizontal_datum="WGS84",
        epoch_required=False,
        vertical_kind="ellipsoidal_height",
        vertical_positive="up",
        vertical_datum="WGS84-ellipsoid",
        vertical_unit=METER,
        registration="gridline",
        longitude_seam="none",
        longitude_domain=(-180, 180),
        mask_semantics="valid_true",
    )


def _segy_rev2_bytes() -> Any:
    text = bytearray(b" " * 3200)
    binary = bytearray(400)
    struct.pack_into(">H", binary, 16, 2000)
    struct.pack_into(">H", binary, 20, 0)
    struct.pack_into(">H", binary, 24, 5)
    struct.pack_into(">H", binary, 52, 1)
    struct.pack_into(">H", binary, 54, 1)
    struct.pack_into(">H", binary, 56, 2)
    struct.pack_into(">H", binary, 300, 0x0200)
    struct.pack_into(">H", binary, 302, 0)
    struct.pack_into(">h", binary, 304, 0)
    records = []
    for row, values in enumerate(((1.0, 2.0), (3.0, 4.0, 5.0))):
        header = bytearray(240)
        struct.pack_into(">i", header, 4, row + 1)
        struct.pack_into(">h", header, 28, 1)
        struct.pack_into(">i", header, 40, 100)
        struct.pack_into(">i", header, 44, 120)
        struct.pack_into(">i", header, 48, 20)
        struct.pack_into(">h", header, 68, 1)
        struct.pack_into(">h", header, 70, 1)
        struct.pack_into(">i", header, 72, 1000)
        struct.pack_into(">i", header, 76, 2000)
        struct.pack_into(">i", header, 80, 1100)
        struct.pack_into(">i", header, 84, 2100)
        struct.pack_into(">h", header, 88, 1)
        struct.pack_into(">HH", header, 114, len(values), 2000 + row * 1000)
        struct.pack_into(">h", header, 202, 1)
        struct.pack_into(">h", header, 214, 1)
        records.append(bytes(header) + struct.pack(f">{len(values)}f", *values))
    return bytes(text + binary) + b"".join(records)


def test_explicit_proj_pipeline_runtime_smoke_and_variable_length_segy_rev2() -> None:
    pyproj = pytest.importorskip("pyproj")
    source = _geographic()
    target = GeospatialContract(
        phx.SpatialCoordinateContract(METER, reference_frame="earth-fixed"),
        horizontal_crs="WGS84-geocentric",
        horizontal_kind="geocentric",
        horizontal_axes=("x", "y"),
        horizontal_units=(METER, METER),
        horizontal_datum="WGS84",
        epoch_required=False,
        vertical_kind="cartesian_z",
        vertical_positive="up",
        vertical_datum="earth-center",
        vertical_unit=METER,
        registration="unknown",
        longitude_seam="none",
        mask_semantics="none",
    )
    proj_database = Path(pyproj.datadir.get_data_dir()) / "proj.db"
    proj_database_sha256 = hashlib.sha256(proj_database.read_bytes()).hexdigest()
    transform = CoordinateTransformPlan(
        source,
        target,
        "+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad +step +proj=cart +ellps=WGS84",
        expected_pyproj_version=pyproj.__version__,
        expected_proj_version=pyproj.proj_version_str,
        expected_resource_sha256={"proj.db": proj_database_sha256},
        source_bounds=((-180, 180), (-90, 90), (-1000, 100000)),
        maximum_resource_bytes=100_000_000,
        # ty: ignore[invalid-argument-type]
    ).execute([[0.0, 0.0, 0.0]])
    np.testing.assert_allclose(transform.coordinates[0], [6378137.0, 0.0, 0.0], atol=1e-6)
    assert not transform.transform.parameters["network_enabled"]
    assert transform.transform.resources[0].content_sha256 == proj_database_sha256
    assert transform.transform.parameters["pyproj_version"] == pyproj.__version__
    assert transform.transform.parameters["proj_version"] == pyproj.proj_version_str
    with pytest.raises(ValueError, match="pinned SHA-256"):
        CoordinateTransformPlan(
            source,
            target,
            "+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad +step +proj=cart +ellps=WGS84",
            expected_pyproj_version=pyproj.__version__,
            expected_proj_version=pyproj.proj_version_str,
            expected_resource_sha256={"proj.db": "0" * 64},
            source_bounds=((-180, 180), (-90, 90), (-1000, 100000)),
            maximum_resource_bytes=100_000_000,
            # ty: ignore[invalid-argument-type]
        ).execute([[0.0, 0.0, 0.0]])

    decoded = decode_segy_rev2_bytes(
        _segy_rev2_bytes(),
        profile=SEGYRev2IEEEProfile(
            byte_order="big",
            text_encoding="ascii",
            trace_length="variable",
            pressure_polarity="positive",
        ),
        limits=_limits(),
    )
    assert decoded.series.values.shape == (2, 3)
    np.testing.assert_array_equal(
        decoded.series.sample_valid, [[True, True, False], [True] * 3]
    )
    np.testing.assert_allclose(decoded.sample_intervals, [0.002, 0.003])
    np.testing.assert_allclose(decoded.series.values, [[1, 2, 0], [3, 4, 5]])
    np.testing.assert_allclose(
        decoded.source_positions, [[1000, 2000, 100], [1000, 2000, 100]]
    )
    np.testing.assert_allclose(
        decoded.receiver_positions, [[1100, 2100, 100], [1100, 2100, 100]]
    )


def test_electrical_mt_gravity_and_geodetic_text_profiles(tmp_path: Any) -> None:
    electrical = tmp_path / "survey.csv"
    electrical.write_text(
        "source_a_x,source_a_y,source_a_z,source_b_x,source_b_y,source_b_z,"
        "receiver_m_x,receiver_m_y,receiver_m_z,receiver_n_x,receiver_n_y,receiver_n_z,"
        "current,voltage,standard_deviation\n"
        "0,0,0,1,0,0,0,1,0,1,1,0,1,0.2,0.01\n"
    )
    survey = read_electrical_survey_csv(
        electrical.name,
        trusted_root=tmp_path,
        limits=_limits(),
        coordinates=_local(registration="unknown"),
    )
    assert isinstance(survey, ElectricalTabularSurvey)
    np.testing.assert_allclose(survey.voltage_V, [0.2])
    np.testing.assert_allclose(survey.current_A, [1.0])
    np.testing.assert_allclose(survey.standard_deviation_V, [0.01])
    np.testing.assert_allclose(survey.source_a_m, [[0.0, 0.0, 0.0]])
    np.testing.assert_allclose(survey.receiver_n_m, [[1.0, 1.0, 0.0]])

    edi = tmp_path / "site.edi"
    edi.write_text(
        ">HEAD\nLAT=45:0:0\nLONG=-120:0:0\nELEV=100\n"
        ">FREQ // 2\n1 10\n>ZROT // 1\n0\n"
        ">ZXXR // 2\n1 2\n>ZXXI // 2\n-1 -2\n>ZXX.VAR // 2\n0.01 0.04\n"
        ">ZXYR // 2\n3 4\n>ZXYI // 2\n-3 -4\n>ZXY.VAR // 2\n0.01 0.04\n"
        ">ZYXR // 2\n-3 -4\n>ZYXI // 2\n3 4\n>ZYX.VAR // 2\n0.01 0.04\n"
        ">ZYYR // 2\n1 2\n>ZYYI // 2\n-1 -2\n>ZYY.VAR // 2\n0.01 0.04\n"
    )
    mt = read_edi_impedance(
        edi.name,
        trusted_root=tmp_path,
        limits=_limits(),
        coordinates=_geographic(),
        impedance_scale_ohm=1.0,
    )
    assert mt.impedance_ohm.shape == (2, 2, 2)
    np.testing.assert_allclose(mt.frequencies_Hz, [1.0, 10.0])
    np.testing.assert_allclose(
        mt.impedance_ohm,
        [
            [[1.0 - 1.0j, 3.0 - 3.0j], [-3.0 + 3.0j, 1.0 - 1.0j]],
            [[2.0 - 2.0j, 4.0 - 4.0j], [-4.0 + 4.0j, 2.0 - 2.0j]],
        ],
    )
    np.testing.assert_allclose(
        mt.standard_deviation_ohm,
        0.1
        * np.asarray(
            [
                [[1.0, 1.0], [1.0, 1.0]],
                [[2.0, 2.0], [2.0, 2.0]],
            ]
        ),
    )

    xml = tmp_path / "site.xml"
    xml.write_text(
        "<EM_TF><Site><Location><Latitude>45</Latitude><Longitude>-120</Longitude>"
        "<Elevation>100</Elevation></Location></Site><Data><Period value='1'>"
        + "".join(
            f"<Z output='{out}' input='{inp}'><Real>1</Real><Imaginary>-1</Imaginary><Error>0.1</Error></Z>"
            for out, inp in (("Ex", "Hx"), ("Ex", "Hy"), ("Ey", "Hx"), ("Ey", "Hy"))
        )
        + "</Period></Data></EM_TF>"
    )
    mt_xml = read_emtf_xml_impedance(
        xml.name,
        trusted_root=tmp_path,
        limits=_limits(),
        coordinates=_geographic(),
    )
    np.testing.assert_allclose(mt_xml.frequencies_Hz, [1.0])
    np.testing.assert_allclose(mt_xml.impedance_ohm, np.full((1, 2, 2), 1.0 - 1.0j))
    np.testing.assert_allclose(mt_xml.standard_deviation_ohm, 0.1)

    gfc = tmp_path / "model.gfc"
    gfc.write_text(
        "modelname TEST\nearth_gravity_constant 4e14\nradius 6400000\nmax_degree 1\n"
        "norm fully_normalized\ntide_system tide_free\nend_of_head\n"
        "gfc 0 0 1 0 0 0\ngfc 1 0 0 0 0 0\ngfc 1 1 0 0 0 0\n"
    )
    model = read_icgem_gfc(gfc.name, trusted_root=tmp_path, limits=_limits())
    assert model.maximum_degree == 1
    np.testing.assert_allclose(model.cosine[0, 0], 1.0)
    assert model.model_name == "TEST"
    assert model.gravitational_constant_m3_s2 == 4.0e14
    assert model.reference_radius_m == 6_400_000.0
    assert model.normalization == "fully_normalized"
    assert model.tide_system == "tide_free"
    np.testing.assert_array_equal(model.sine, np.zeros((2, 2)))

    sinex = tmp_path / "solution.snx"
    sinex.write_text(
        "%=SNX 2.02 TEST 24:001:00000 TEST 24:001:00000 24:001:00000 P 00001 1 S\n"
        "+SOLUTION/ESTIMATE\n"
        " 1 STAX ABCD A 0001 24:001:00000 m 2 1.0 0.1\n"
        " 2 STAY ABCD A 0001 24:001:00000 m 2 2.0 0.1\n"
        " 3 STAZ ABCD A 0001 24:001:00000 m 2 3.0 0.1\n"
        "-SOLUTION/ESTIMATE\n"
    )
    positions = read_sinex_positions(
        sinex.name,
        trusted_root=tmp_path,
        limits=_limits(),
        frame_id="ITRF-test",
    )
    np.testing.assert_allclose(positions.ecef_m, [[1.0, 2.0, 3.0]])


def test_geotiff_preserves_pixel_centers_and_enforces_cell_limit(tmp_path: Path) -> None:
    rasterio = pytest.importorskip("rasterio")

    local = _local()
    geotiff = tmp_path / "grid.tif"
    with rasterio.open(
        geotiff,
        "w",
        driver="GTiff",
        height=2,
        width=3,
        count=1,
        dtype="float64",
        crs="EPSG:32610",
        transform=rasterio.transform.from_origin(0, 2, 1, 1),
    ) as dataset:
        dataset.scales = (2.0,)
        dataset.offsets = (5.0,)
        dataset.write(np.asarray([[1, 2, 3], [4, 5, 6]], dtype="float64"), 1)
    projected = GeospatialContract(
        local.spatial,
        horizontal_crs="EPSG:32610",
        horizontal_kind="projected",
        horizontal_axes=("east", "north"),
        horizontal_units=(METER, METER),
        horizontal_datum="WGS84",
        epoch_required=False,
        vertical_kind="elevation",
        vertical_positive="up",
        vertical_datum="local",
        vertical_unit=METER,
        registration="pixel",
        longitude_seam="none",
        mask_semantics="valid_true",
    )
    raster = read_geotiff_grid(
        geotiff.name,
        trusted_root=tmp_path,
        limits=_limits(),
        contract=projected,
        value_unit=METER,
        expected_crs="EPSG:32610",
    )
    np.testing.assert_allclose(raster.values, [[7, 9, 11], [13, 15, 17]])
    np.testing.assert_allclose(raster.x, [0.5, 1.5, 2.5])
    np.testing.assert_allclose(raster.y, [1.5, 0.5])
    np.testing.assert_array_equal(raster.valid, np.ones((2, 3), dtype=bool))
    with pytest.raises(ValueError, match="resource limits"):
        read_geotiff_grid(
            geotiff.name,
            trusted_root=tmp_path,
            limits=ResourceLimits(10_000_000, 8, 5, 100_000, 100),
            contract=projected,
            value_unit=METER,
            expected_crs="EPSG:32610",
        )


def _write_netcdf3_grid(
    path: Path,
    *,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    dims: tuple[str, str] = ("y", "x"),
    fill_value: Any = None,
    scale_factor: float | None = None,
    add_offset: float | None = None,
) -> None:
    with netcdf_file(str(path), "w") as nc:
        nc.createDimension("y", y.size)
        nc.createDimension("x", x.size)
        vx = nc.createVariable("x", "d", ("x",))
        vx[:] = x
        vy = nc.createVariable("y", "d", ("y",))
        vy[:] = y
        typecode = {
            np.dtype(np.int16): "h",
            np.dtype(np.int32): "i",
            np.dtype(np.float32): "f",
            np.dtype(np.float64): "d",
        }[z.dtype]
        vz = nc.createVariable("z", typecode, dims)
        vz[:] = z
        if fill_value is not None:
            vz._FillValue = fill_value
        if scale_factor is not None:
            vz.scale_factor = np.float64(scale_factor)
        if add_offset is not None:
            vz.add_offset = np.float64(add_offset)


def _write_netcdf4_grid(
    path: Path,
    *,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    dims: tuple[str, str] | None = ("y", "x"),
    fill_value: Any = None,
    scale_factor: float | None = None,
    add_offset: float | None = None,
) -> None:
    with h5py.File(path, "w") as handle:
        dx = handle.create_dataset("x", data=x)
        dy = handle.create_dataset("y", data=y)
        dx.make_scale("x")
        dy.make_scale("y")
        dz = handle.create_dataset("z", data=z)
        if dims is not None:
            scale_map = {"x": dx, "y": dy}
            dz.dims[0].attach_scale(scale_map[dims[0]])
            dz.dims[1].attach_scale(scale_map[dims[1]])
        if fill_value is not None:
            dz.attrs["_FillValue"] = fill_value
        if scale_factor is not None:
            dz.attrs["scale_factor"] = np.float64(scale_factor)
        if add_offset is not None:
            dz.attrs["add_offset"] = np.float64(add_offset)


def test_cf_netcdf_preserves_grid_coordinates_and_values(tmp_path: Path) -> None:
    local = _local()
    x = np.asarray([0.5, 1.5], dtype=np.float64)
    y = np.asarray([1.5, 0.5], dtype=np.float64)
    packed = np.asarray([[10, -999], [30, 40]], dtype=np.int16)

    for suffix, writer in (
        ("nc3.nc", _write_netcdf3_grid),
        ("nc4.nc", _write_netcdf4_grid),
    ):
        netcdf = tmp_path / suffix
        writer(
            netcdf,
            x=x,
            y=y,
            z=packed,
            fill_value=np.int16(-999),
            scale_factor=0.1,
            add_offset=1.0,
        )
        grid = read_cf_netcdf_grid(
            netcdf.name,
            trusted_root=tmp_path,
            limits=_limits(),
            contract=local,
            value_unit=METER,
            variable="z",
            x_name="x",
            y_name="y",
        )
        np.testing.assert_allclose(grid.values, [[2.0, 0.0], [4.0, 5.0]])
        np.testing.assert_allclose(grid.x, [0.5, 1.5])
        np.testing.assert_allclose(grid.y, [1.5, 0.5])
        np.testing.assert_array_equal(
            grid.valid, np.asarray([[True, False], [True, True]], dtype=np.bool_)
        )
        with pytest.raises(ValueError, match="resource limits"):
            read_cf_netcdf_grid(
                netcdf.name,
                trusted_root=tmp_path,
                limits=ResourceLimits(10_000_000, 8, 7, 100_000, 100),
                contract=local,
                value_unit=METER,
                variable="z",
                x_name="x",
                y_name="y",
            )

        transposed = tmp_path / f"transposed_{suffix}"
        writer(transposed, x=x, y=y, z=packed, dims=("x", "y"))
        with pytest.raises(ValueError, match="exactly declared"):
            read_cf_netcdf_grid(
                transposed.name,
                trusted_root=tmp_path,
                limits=_limits(),
                contract=local,
                value_unit=METER,
                variable="z",
                x_name="x",
                y_name="y",
            )

    missing_scales = tmp_path / "missing_scales.nc"
    _write_netcdf4_grid(missing_scales, x=x, y=y, z=packed, dims=None)
    with pytest.raises(ValueError, match="dimension scale"):
        read_cf_netcdf_grid(
            missing_scales.name,
            trusted_root=tmp_path,
            limits=_limits(),
            contract=local,
            value_unit=METER,
            variable="z",
            x_name="x",
            y_name="y",
        )

    cdf5 = tmp_path / "cdf5.nc"
    cdf5.write_bytes(b"CDF\x05" + b"\x00" * 64)
    with pytest.raises(ValueError, match="CDF-5"):
        read_cf_netcdf_grid(
            cdf5.name,
            trusted_root=tmp_path,
            limits=_limits(),
            contract=local,
            value_unit=METER,
            variable="z",
            x_name="x",
            y_name="y",
        )


def test_classic_cdf2_interleaved_grid_records_and_packed_range(tmp_path: Path) -> None:
    source = tmp_path / "records.nc"
    with netcdf_file(str(source), "w", version=2) as dataset:
        dataset.createDimension("y", None)
        dataset.createDimension("x", 3)
        dataset.createVariable("x", "d", ("x",))[:] = np.asarray([0.0, 1.0, 2.0])
        dataset.createVariable("y", "d", ("y",))[:] = np.asarray([5.0, 6.0])
        dataset.createVariable("another_record", "b", ("y", "x"))[:] = np.asarray(
            [[1, 2, 3], [4, 5, 6]], dtype=np.int8
        )
        z = dataset.createVariable("z", "h", ("y", "x"))
        z[:] = np.asarray([[4, 5, 6], [7, 8, 9]], dtype=np.int16)
        z.valid_range = np.asarray([4, 8], dtype=np.int16)
        z.scale_factor = np.float64(0.5)

    grid = read_cf_netcdf_grid(
        source.name,
        trusted_root=tmp_path,
        limits=_limits(),
        contract=_local(),
        value_unit=METER,
        variable="z",
        x_name="x",
        y_name="y",
    )
    np.testing.assert_allclose(grid.y, [5, 6])
    np.testing.assert_allclose(grid.values, [[2, 2.5, 3], [3.5, 4, 0]])
    np.testing.assert_array_equal(grid.valid, [[1, 1, 1], [1, 1, 0]])


def test_consolidated_zip_zarr_grid_uses_packed_mask_before_scaling(
    tmp_path: Path,
) -> None:
    xr = pytest.importorskip("xarray")
    pytest.importorskip("zarr")
    path = tmp_path / "grid.zarr.zip"
    dataset = xr.Dataset(
        {"z": (("y", "x"), np.asarray([[2, -31], [4, 8]], dtype=np.int16))},
        coords={"x": [10.0, 20.0], "y": [1.0, 2.0]},
    )
    dataset["z"].attrs.update(_FillValue=np.int16(-31), scale_factor=0.5, add_offset=1.0)
    directory = tmp_path / "grid.zarr"
    dataset.to_zarr(directory, consolidated=True, zarr_format=2)
    with ZipFile(path, mode="w") as store:
        for member in sorted(directory.rglob("*")):
            if member.is_file():
                store.write(member, member.relative_to(directory).as_posix())

    def read(limits: ResourceLimits) -> QualifiedGeospatialGrid:
        return read_consolidated_zip_zarr_grid(
            path.name,
            trusted_root=tmp_path,
            limits=limits,
            contract=_local(),
            value_unit=METER,
            variable="z",
            x_name="x",
            y_name="y",
        )

    grid = read(_limits())
    np.testing.assert_allclose(grid.values, [[2, 0], [3, 5]])
    np.testing.assert_array_equal(grid.valid, [[True, False], [True, True]])
    with pytest.raises(ValueError, match="resource limits"):
        read(ResourceLimits(10_000_000, 8, 7, 100_000, 100))


def test_cf_netcdf_rejects_hdf5_external_dataset_storage(tmp_path: Path) -> None:
    path = tmp_path / "external.nc"
    with h5py.File(path, "w") as dataset:
        dataset.create_dataset(
            "unselected", shape=(4,), dtype=np.int16, external=[("sidecar.bin", 0, 8)]
        )
    with pytest.raises(ValueError, match="external dataset storage"):
        read_cf_netcdf_grid(
            path.name,
            trusted_root=tmp_path,
            limits=_limits(),
            contract=_local(),
            value_unit=METER,
            variable="z",
            x_name="x",
            y_name="y",
        )


def _waveform_utc() -> TimeReferenceContract:
    leap_resource = bounded_resource_from_bytes(
        b"leap", limits=ResourceLimits(100, 1, 1, 1, 0)
    ).manifest
    return TimeReferenceContract(
        "utc",
        "unix",
        10.0,
        epoch_nominal_seconds=0.0,
        # ty: ignore[invalid-argument-type]
        leap_seconds=LeapSecondTable([], [], 10.0, leap_resource),
    )


def _sac_bytes(
    samples: np.ndarray,
    *,
    endian: str = "<",
    delta: float = 0.1,
    b_offset: float = 0.0,
    nzyear: int = 1970,
    nzjday: int = 1,
    nzhour: int = 0,
    nzmin: int = 0,
    nzsec: int = 0,
    nzmsec: int = 0,
    nvhdr: int = 6,
    iftype: int = 1,
    leven: int = 1,
    knetwk: str = "XX",
    kstnm: str = "AAA",
    khole: str = "-12345  ",
    kcmpnm: str = "BHZ",
    truncate_bytes: int = 0,
) -> bytes:
    header = bytearray(632)
    floats = [-12345.0] * 70
    floats[0] = delta
    floats[5] = b_offset
    struct.pack_into(f"{endian}70f", header, 0, *floats)
    ints = [-12345] * 40
    ints[0:6] = [nzyear, nzjday, nzhour, nzmin, nzsec, nzmsec]
    ints[6] = nvhdr
    ints[9] = samples.size
    ints[15] = iftype
    ints[35] = leven
    struct.pack_into(f"{endian}40i", header, 280, *ints)
    for slot in range(24):
        header[440 + 8 * slot : 440 + 8 * (slot + 1)] = b"-12345  "

    def _put_str(offset: int, value: str) -> None:
        encoded = value.encode("ascii")[:8].ljust(8, b" ")
        header[offset : offset + 8] = encoded

    _put_str(440, kstnm)
    _put_str(464, khole)
    _put_str(600, kcmpnm)
    _put_str(608, knetwk)
    payload = np.asarray(samples, dtype=np.dtype(f"{endian}f4")).tobytes()
    raw = bytes(header) + payload
    return raw[:-truncate_bytes] if truncate_bytes > 0 else raw


def test_sac_preserves_waveform_identity_and_enforces_sample_limit(
    tmp_path: Path,
) -> None:
    utc = _waveform_utc()
    samples = np.asarray([1.0, 2.0, 3.0], dtype=np.float32)

    for tag, endian, b_offset in (("le", "<", 0.0), ("be", ">", 2.5)):
        sac = tmp_path / f"trace_{tag}.sac"
        sac.write_bytes(
            _sac_bytes(
                samples,
                endian=endian,
                delta=0.1,
                b_offset=b_offset,
                knetwk="XX",
                kstnm="AAA",
                khole="-12345  ",
                kcmpnm="BHZ",
            )
        )
        waveform = read_sac(
            sac.name,
            trusted_root=tmp_path,
            limits=_limits(),
            utc_time=utc,
            sample_unit=PASCAL,
        )
        np.testing.assert_allclose(waveform.traces[0].series.values, [1.0, 2.0, 3.0])
        sac_trace = waveform.traces[0]
        assert (
            sac_trace.network,
            sac_trace.station,
            sac_trace.location,
            sac_trace.channel,
        ) == ("XX", "AAA", "", "BHZ")
        assert sac_trace.start_tai_seconds == pytest.approx(10.0 + b_offset)
        np.testing.assert_allclose(
            sac_trace.series.support.broadcast_coordinates(), [0.0, 0.1, 0.2]
        )
        np.testing.assert_array_equal(
            sac_trace.series.sample_valid,
            np.asarray([True, True, True], dtype=np.bool_),
        )

    le_sac = tmp_path / "trace_le.sac"
    with pytest.raises(ValueError, match="decoded-sample limit"):
        read_sac(
            le_sac.name,
            trusted_root=tmp_path,
            limits=ResourceLimits(10_000_000, 8, 2, 100_000, 100),
            utc_time=utc,
            sample_unit=PASCAL,
        )

    bad_nvhdr = tmp_path / "bad_nvhdr.sac"
    bad_nvhdr.write_bytes(_sac_bytes(samples, nvhdr=5))
    with pytest.raises(ValueError, match="NVHDR"):
        read_sac(
            bad_nvhdr.name,
            trusted_root=tmp_path,
            limits=_limits(),
            utc_time=utc,
            sample_unit=PASCAL,
        )

    uneven = tmp_path / "uneven.sac"
    uneven.write_bytes(_sac_bytes(samples, leven=0))
    with pytest.raises(ValueError, match="LEVEN"):
        read_sac(
            uneven.name,
            trusted_root=tmp_path,
            limits=_limits(),
            utc_time=utc,
            sample_unit=PASCAL,
        )

    truncated = tmp_path / "truncated.sac"
    truncated.write_bytes(_sac_bytes(samples, truncate_bytes=4))
    with pytest.raises(ValueError, match="payload byte length"):
        read_sac(
            truncated.name,
            trusted_root=tmp_path,
            limits=_limits(),
            utc_time=utc,
            sample_unit=PASCAL,
        )


@pytest.mark.parametrize("endian", ["<", ">"])
def test_sac_v7_uses_footer_delta_and_start_offset(tmp_path: Path, endian: str) -> None:
    source = tmp_path / "precise.sac"
    header = _sac_bytes(np.asarray([4.0, 5.0]), endian=endian, nvhdr=7)
    delta, offset = 0.02000000031, 1.00000011
    source.write_bytes(
        header + struct.pack(f"{endian}22d", delta, offset, *([-12345.0] * 20))
    )
    trace = read_sac(
        source.name,
        trusted_root=tmp_path,
        limits=_limits(),
        utc_time=_waveform_utc(),
        sample_unit=PASCAL,
    ).traces[0]
    np.testing.assert_array_equal(trace.series.values, [4.0, 5.0])
    np.testing.assert_allclose(
        trace.series.support.broadcast_coordinates(), [0.0, delta], rtol=0, atol=1e-12
    )
    assert trace.start_tai_seconds == pytest.approx(10.0 + offset, abs=1e-10)


def test_miniseed3_preserves_waveform_identity_and_time_support(tmp_path: Path) -> None:
    pymseed = pytest.importorskip("pymseed")
    mini = pymseed.MS3TraceList()
    mini.add_data(
        "FDSN:XX_AAA__B_H_Z",
        np.asarray([4.0, 5.0, 6.0], dtype=np.float32),
        "f",
        10.0,
        starttime_seconds=0.0,
    )
    miniseed = tmp_path / "trace.mseed3"
    mini.to_file(
        miniseed,
        overwrite=True,
        encoding=pymseed.DataEncoding.FLOAT32,
        format_version=3,
    )
    mini.close()
    waveform3 = read_miniseed3(
        miniseed.name,
        trusted_root=tmp_path,
        limits=_limits(),
        utc_time=_waveform_utc(),
        sample_unit=PASCAL,
    )
    assert waveform3.format == "miniseed3"
    assert waveform3.traces[0].channel == "BHZ"
    np.testing.assert_allclose(waveform3.traces[0].series.values, [4, 5, 6])
    assert waveform3.traces[0].start_tai_seconds == 10.0
    np.testing.assert_allclose(
        waveform3.traces[0].series.support.broadcast_coordinates(),
        [0.0, 0.1, 0.2],
    )
    np.testing.assert_array_equal(
        waveform3.traces[0].series.sample_valid, [True, True, True]
    )


def test_stationxml_preserves_channel_orientation_and_position(tmp_path: Path) -> None:
    stationxml = tmp_path / "stations.xml"
    stationxml.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<FDSNStationXML xmlns="http://www.fdsn.org/xml/station/1" schemaVersion="1.2">\n'
        "  <Source>test</Source>\n"
        '  <Network code="XX">\n'
        '    <Station code="AAA">\n'
        "      <Latitude>45.0</Latitude>\n"
        "      <Longitude>-120.0</Longitude>\n"
        "      <Elevation>100.0</Elevation>\n"
        '      <Channel code="BHZ" locationCode="" startDate="2024-01-01T00:00:00Z">\n'
        "        <Latitude>45.0</Latitude>\n"
        "        <Longitude>-120.0</Longitude>\n"
        "        <Elevation>100.0</Elevation>\n"
        "        <Depth>1.0</Depth>\n"
        "        <Azimuth>0.0</Azimuth>\n"
        "        <Dip>-90.0</Dip>\n"
        "        <SampleRate>10.0</SampleRate>\n"
        "      </Channel>\n"
        '      <Channel code="BHN" locationCode="00">\n'
        '        <ext:Latitude xmlns:ext="urn:extension">78.0</ext:Latitude>\n'
        "        <Latitude>45.0</Latitude>\n"
        "        <Longitude>-120.0</Longitude>\n"
        "        <Elevation>100.0</Elevation>\n"
        "        <Depth>2.0</Depth>\n"
        "        <Azimuth>0.0</Azimuth>\n"
        "        <Dip>0.0</Dip>\n"
        "        <SampleRate>20.0</SampleRate>\n"
        "        <Response>\n"
        "          <InstrumentSensitivity>\n"
        "            <Value>1.25e9</Value>\n"
        "            <Frequency>1.0</Frequency>\n"
        "            <InputUnits><Name>M/S</Name></InputUnits>\n"
        "            <OutputUnits><Name>COUNTS</Name></OutputUnits>\n"
        "          </InstrumentSensitivity>\n"
        '          <Stage number="1">\n'
        "            <StageGain><Value>500.0</Value></StageGain>\n"
        "          </Stage>\n"
        "        </Response>\n"
        "      </Channel>\n"
        "    </Station>\n"
        "  </Network>\n"
        "</FDSNStationXML>\n",
        encoding="utf-8",
    )
    metadata = read_stationxml(
        stationxml.name,
        trusted_root=tmp_path,
        limits=_limits(),
        coordinates=_geographic(),
    )
    assert len(metadata.channels) == 2
    ch0, ch1 = metadata.channels
    np.testing.assert_allclose(ch0.orientation, [0.0, 0.0, 1.0], atol=1e-12)
    assert (ch0.network, ch0.station, ch0.location, ch0.channel) == (
        "XX",
        "AAA",
        "",
        "BHZ",
    )
    np.testing.assert_allclose(ch0.position, [-120.0, 45.0, 100.0])
    assert ch0.depth_m == 1.0
    assert ch0.start_date == "2024-01-01T00:00:00Z"
    assert ch0.end_date is None
    assert ch0.sample_rate_hz == 10.0
    assert ch0.sensitivity is None
    assert ch0.input_units is None
    assert ch0.output_units is None

    np.testing.assert_allclose(ch1.orientation, [0.0, 1.0, 0.0], atol=1e-12)
    assert (ch1.network, ch1.station, ch1.location, ch1.channel) == (
        "XX",
        "AAA",
        "00",
        "BHN",
    )
    np.testing.assert_allclose(ch1.position, [-120.0, 45.0, 100.0])
    assert ch1.depth_m == 2.0
    assert ch1.sample_rate_hz == 20.0
    assert ch1.sensitivity == pytest.approx(1.25e9)
    assert ch1.input_units == "M/S"
    assert ch1.output_units == "COUNTS"

    doctype = tmp_path / "doctype.xml"
    doctype.write_text(
        '<?xml version="1.0"?>\n'
        '<!DOCTYPE FDSNStationXML [<!ENTITY x "y">]>\n'
        "<FDSNStationXML/>",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="DOCTYPE"):
        read_stationxml(
            doctype.name,
            trusted_root=tmp_path,
            limits=_limits(),
            coordinates=_geographic(),
        )

    with pytest.raises(ValueError, match="resource limits"):
        read_stationxml(
            stationxml.name,
            trusted_root=tmp_path,
            limits=ResourceLimits(10_000_000, 4, 100_000, 100_000, 100),
            coordinates=_geographic(),
        )

    with pytest.raises(ValueError, match="longitude/latitude degrees"):
        read_stationxml(
            stationxml.name,
            trusted_root=tmp_path,
            limits=_limits(),
            coordinates=_geographic(angular_unit=RADIAN),
        )


def test_las_curve_preserves_units_and_trajectory_identity(tmp_path: Path) -> None:
    trajectory = BoreholeTrajectory(
        "well",
        # ty: ignore[invalid-argument-type]
        [0.0, 10.0],
        # ty: ignore[invalid-argument-type]
        [[0, 0, 0], [0, 0, -10]],
        _local(registration="unknown"),
    )
    las = tmp_path / "well.las"
    las.write_text(
        "# Comment line\n"
        "~Version\nVERS. 2.0 : CWLS 2.0\nWRAP. NO\n"
        "~Well\nSTRT.M 0\nSTOP.M 10\nSTEP.M 5\nNULL. -999.25\n"
        "~Curve\nDEPT.M : Depth\nRHOB.KG/M3 : Density\n"
        "~ASCII\n0 2000\n5 -999.25\n10 2200\n",
        encoding="utf-8",
    )
    log = read_las_curve(
        las.name,
        trusted_root=tmp_path,
        limits=_limits(),
        trajectory=trajectory,
        mnemonic="RHOB",
        measured_depth_unit=METER,
        expected_index_unit_label="M",
    )
    np.testing.assert_allclose(log.values, [2000.0, 0.0, 2200.0])
    np.testing.assert_allclose(log.measured_depth_m, [0.0, 5.0, 10.0])
    np.testing.assert_array_equal(
        log.valid, np.asarray([True, False, True], dtype=np.bool_)
    )
    assert log.mnemonic == "RHOB"
    assert log.value_unit_label == "KG/M3"
    assert log.trajectory_id == trajectory.trajectory_id

    wrapped = tmp_path / "wrapped.las"
    wrapped.write_text(
        "~V\nVERS. 2.0\nWRAP. YES\n~W\nNULL. -999.25\n"
        "~C\nDEPT.M : Depth\nGR.GAPI : Gamma\nRHOB.KG/M3 : Density\n"
        "~A\n0.0\n40.0 2000.0\n5.0\n45.0 -999.25\n10.0\n50.0 2200.0\n",
        encoding="utf-8",
    )
    log_wrapped = read_las_curve(
        wrapped.name,
        trusted_root=tmp_path,
        limits=_limits(),
        trajectory=trajectory,
        mnemonic="RHOB",
        measured_depth_unit=METER,
        expected_index_unit_label="M",
    )
    np.testing.assert_allclose(log_wrapped.values, [2000.0, 0.0, 2200.0])
    np.testing.assert_array_equal(
        log_wrapped.valid, np.asarray([True, False, True], dtype=np.bool_)
    )

    las3 = tmp_path / "well3.las"
    las3.write_text(
        "~Version\nVERS. 3.0\nWRAP. NO\nDLM. COMMA\n"
        "~Well\nNULL. -999.25\n"
        "~Log_Definition\nDEPT.M : Depth\nRHOB.KG/M3 : Density\n"
        "~Log_Data | Log_Definition\n10, 2200\n5, -999.25\n0, 2000\n",
        encoding="utf-8",
    )
    log3 = read_las_curve(
        las3.name,
        trusted_root=tmp_path,
        limits=_limits(),
        trajectory=trajectory,
        mnemonic="RHOB",
        measured_depth_unit=METER,
        expected_index_unit_label="M",
    )
    np.testing.assert_allclose(log3.values, [2000.0, 0.0, 2200.0])
    np.testing.assert_allclose(log3.measured_depth_m, [0.0, 5.0, 10.0])
    np.testing.assert_array_equal(
        log3.valid, np.asarray([True, False, True], dtype=np.bool_)
    )

    las3_wrap = tmp_path / "well3_wrap.las"
    las3_wrap.write_text(
        "~V\nVERS. 3.0\nWRAP. YES\n~W\nNULL. -999.25\n"
        "~Log_Definition\nDEPT.M : Depth\nRHOB.KG/M3 : Density\n~Log_Data\n0\n2000\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="LAS 3.0 forbids WRAP=YES"):
        read_las_curve(
            las3_wrap.name,
            trusted_root=tmp_path,
            limits=_limits(),
            trajectory=trajectory,
            mnemonic="RHOB",
            measured_depth_unit=METER,
            expected_index_unit_label="M",
        )

    ragged = tmp_path / "ragged.las"
    ragged.write_text(
        "~V\nVERS. 2.0\nWRAP. NO\n~W\nNULL. -999.25\n"
        "~C\nDEPT.M : Depth\nRHOB.KG/M3 : Density\n~A\n0 2000\n5 2100 999\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="column count"):
        read_las_curve(
            ragged.name,
            trusted_root=tmp_path,
            limits=_limits(),
            trajectory=trajectory,
            mnemonic="RHOB",
            measured_depth_unit=METER,
            expected_index_unit_label="M",
        )

    dup_curve = tmp_path / "dup.las"
    dup_curve.write_text(
        "~V\nVERS. 2.0\nWRAP. NO\n~W\nNULL. -999.25\n"
        "~C\nDEPT.M : Depth\nRHOB.KG/M3 : A\nRHOB.KG/M3 : B\n~A\n0 1 2\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate LAS curve"):
        read_las_curve(
            dup_curve.name,
            trusted_root=tmp_path,
            limits=_limits(),
            trajectory=trajectory,
            mnemonic="RHOB",
            measured_depth_unit=METER,
            expected_index_unit_label="M",
        )

    with pytest.raises(ValueError, match="resource limits"):
        read_las_curve(
            las.name,
            trusted_root=tmp_path,
            limits=ResourceLimits(10_000_000, 8, 6, 100_000, 100),
            trajectory=trajectory,
            mnemonic="RHOB",
            measured_depth_unit=METER,
            expected_index_unit_label="M",
        )


def _rinex_gps_time_contract() -> TimeReferenceContract:
    epoch_unix = (
        datetime(2024, 1, 1, tzinfo=timezone.utc)
        - datetime(1970, 1, 1, tzinfo=timezone.utc)
    ).total_seconds()
    return TimeReferenceContract(
        "gps",
        "gps-2024",
        epoch_unix + 19.0,
        epoch_nominal_seconds=epoch_unix,
    )


def _format_rinex_header_line(content: str, label: str) -> str:
    return f"{content:<60}{label}"


def test_rinex_v2_wrapping_events_blank_slots_and_tai(tmp_path: Path) -> None:
    svs = [f"G{num:02d}" for num in range(1, 14)]  # 13 SVs -> wraps >12
    obs_codes = ["C1", "L1", "P1", "P2", "L2", "S1", "S2"]  # 7 obs -> wraps >5
    header_lines = [
        _format_rinex_header_line(
            "     2.11           OBSERVATION DATA    M (MIXED)",
            "RINEX VERSION / TYPE",
        ),
        _format_rinex_header_line(
            f"{len(obs_codes):6d}" + "".join(f"    {code}" for code in obs_codes),
            "# / TYPES OF OBSERV",
        ),
        _format_rinex_header_line("", "END OF HEADER"),
    ]
    epoch1_head = " 24  1  1  0  0  0.0000000  0 13" + "".join(svs[:12])
    epoch1_cont = " " * 32 + svs[12]
    body_lines = [epoch1_head, epoch1_cont]
    for idx in range(len(svs)):
        c1 = 20_000_000.0 + idx
        s2 = 40.0 + idx
        if idx == 1:
            # Short/blank slots: C1 missing, S2 present on 2nd line
            body_lines.append(" " * 16 + f"{100.0:14.3f}  ")
            body_lines.append(" " * 16 + f"{s2:14.3f}  ")
        else:
            line1 = (
                f"{c1:14.3f}  "
                f"{100.0:14.3f}  "
                f"{c1 + 1.0:14.3f}  "
                f"{c1 + 2.0:14.3f}  "
                f"{200.0:14.3f}  "
            )
            line2 = f"{35.0:14.3f}  {s2:14.3f}  "
            body_lines.extend([line1, line2])
    # Epoch flag 4 special event (2 header comment lines skipped)
    body_lines.extend(
        [
            "                            4  2",
            _format_rinex_header_line("EVENT LINE 1", "COMMENT"),
            _format_rinex_header_line("EVENT LINE 2", "COMMENT"),
        ]
    )
    # Second epoch with 1 satellite + 19xx year wrap (99 -> 1999) verified below
    body_lines.extend(
        [
            " 24  1  1  0  0 30.0000000  0  1G13",
            f"{20_000_100.0:14.3f}  ",
            "",  # blank 2nd obs line -> S2 is NaN
        ]
    )
    rinex2 = tmp_path / "obs.24o"
    rinex2.write_text("\n".join(header_lines + body_lines) + "\n", encoding="ascii")

    contract = _rinex_gps_time_contract()
    obs = read_rinex_observations(
        rinex2.name,
        trusted_root=tmp_path,
        limits=_limits(),
        time_reference=contract,
        observables=("C1", "S2"),
    )
    assert obs.satellites == tuple(sorted(svs))
    assert obs.observables == ("C1", "S2")
    assert obs.values.shape == (2, 13, 2)
    epoch0_tai = float(contract.epoch_tai_seconds)
    np.testing.assert_allclose(obs.times_tai_seconds, [epoch0_tai, epoch0_tai + 30.0])
    # SV G02 (index 1): C1 blank -> invalid, S2 valid (41.0)
    assert not bool(obs.valid[0, 1, 0])
    assert float(obs.values[0, 1, 0]) == 0.0
    assert bool(obs.valid[0, 1, 1])
    assert float(obs.values[0, 1, 1]) == pytest.approx(41.0)
    # SV G13 (index 12) at epoch 1: C1 = 20000100.0, S2 blank -> invalid
    assert bool(obs.valid[1, 12, 0])
    assert float(obs.values[1, 12, 0]) == pytest.approx(20_000_100.0)
    assert not bool(obs.valid[1, 12, 1])

    # Verify RINEX 2 19xx year mapping (99 -> 1999) and >9 obs type header continuation
    ten_codes = ["C1", "L1", "P1", "P2", "L2", "D1", "D2", "S1", "S2", "C2"]
    rinex2_1999 = tmp_path / "obs99.99o"
    rinex2_1999.write_text(
        "\n".join(
            [
                _format_rinex_header_line(
                    "     2.11           OBSERVATION DATA    G",
                    "RINEX VERSION / TYPE",
                ),
                _format_rinex_header_line(
                    f"{10:6d}" + "".join(f"    {code}" for code in ten_codes[:9]),
                    "# / TYPES OF OBSERV",
                ),
                _format_rinex_header_line(
                    "      " + f"    {ten_codes[9]}",
                    "# / TYPES OF OBSERV",
                ),
                _format_rinex_header_line("", "END OF HEADER"),
                " 99 12 31 23 59  0.0000000  0  1  7",
                " " * 80,
                " " * 64 + f"{12345.678:14.3f}  ",
            ]
        )
        + "\n",
        encoding="ascii",
    )
    epoch_1999_unix = (
        datetime(1999, 12, 31, 23, 59, tzinfo=timezone.utc)
        - datetime(1970, 1, 1, tzinfo=timezone.utc)
    ).total_seconds()
    contract_1999 = TimeReferenceContract(
        "gps",
        "gps-1999",
        epoch_1999_unix + 19.0,
        epoch_nominal_seconds=epoch_1999_unix,
    )
    obs99 = read_rinex_observations(
        rinex2_1999.name,
        trusted_root=tmp_path,
        limits=_limits(),
        time_reference=contract_1999,
        observables=("C2",),
    )
    assert obs99.satellites == ("G07",)
    np.testing.assert_allclose(obs99.times_tai_seconds, [epoch_1999_unix + 19.0])
    assert bool(obs99.valid[0, 0, 0])
    assert float(obs99.values[0, 0, 0]) == pytest.approx(12345.678)

    with pytest.raises(ValueError, match="resource limits"):
        read_rinex_observations(
            rinex2.name,
            trusted_root=tmp_path,
            limits=ResourceLimits(10_000_000, 8, 20, 100_000, 100),
            time_reference=contract,
            observables=("C1", "S2"),
        )


def test_rinex_v3_v4_multiconstellation_and_refusals(tmp_path: Path) -> None:
    contract = _rinex_gps_time_contract()
    gps_codes = [
        "C1C",
        "L1C",
        "D1C",
        "S1C",
        "C2W",
        "L2W",
        "D2W",
        "S2W",
        "C2L",
        "L2L",
        "D2L",
        "S2L",
        "C5Q",
        "L5Q",  # 14 codes -> wraps >13 onto continuation line
    ]
    for version in ("3.04", "4.00", "4.02"):
        epoch = "> 2024 01 01 00 00  0.0000000  0  2"
        expected_tai = contract.epoch_tai_seconds
        if version == "4.02":
            epoch = "> 2024 01 01 00 00  0.0000001  0  2" + " " * 22 + "99999"
            expected_tai += 0.000000199999
        lines = [
            _format_rinex_header_line(
                f"     {version}           OBSERVATION DATA    M",
                "RINEX VERSION / TYPE",
            ),
            _format_rinex_header_line(
                "G   14 " + " ".join(gps_codes[:13]),
                "SYS / # / OBS TYPES",
            ),
            _format_rinex_header_line(
                "       " + " ".join(gps_codes[13:]),
                "SYS / # / OBS TYPES",
            ),
            _format_rinex_header_line(
                "E    2 C1C L1C",
                "SYS / # / OBS TYPES",
            ),
            _format_rinex_header_line("G   10   1 L5Q", "SYS / SCALE FACTOR"),
            _format_rinex_header_line("E  100    ", "SYS / SCALE FACTOR"),
            _format_rinex_header_line(
                "  2024     1     1     0     0    0.0000000     GPS", "TIME OF FIRST OBS"
            ),
            _format_rinex_header_line("", "END OF HEADER"),
            epoch,
            "G05" + f"{21_000_000.0:14.3f}  " + " " * (16 * 12) + f"{990_005.0:14.3f}  ",
            "E01" + f"{2_200_000_000.0:14.3f}  " + f"{0.0:14.3f}  ",
        ]
        path = tmp_path / f"obs_{version.replace('.', '_')}.rnx"
        path.write_text("\n".join(lines) + "\n", encoding="ascii")
        obs = read_rinex_observations(
            path.name,
            trusted_root=tmp_path,
            limits=_limits(),
            time_reference=contract,
            observables=("C1C", "L5Q", "L1C"),
        )
        assert obs.satellites == ("E01", "G05")
        assert float(obs.times_tai_seconds[0]) == expected_tai
        # E01 has C1C, lacks L5Q
        assert bool(obs.valid[0, 0, 0])
        assert float(obs.values[0, 0, 0]) == pytest.approx(22_000_000.0)
        assert not bool(obs.valid[0, 0, 1])
        assert not bool(obs.valid[0, 0, 2])  # RINEX permits 0.0 as a missing slot
        # G05 has C1C and 14th obs L5Q
        assert bool(obs.valid[0, 1, 0])
        assert float(obs.values[0, 1, 0]) == pytest.approx(21_000_000.0)
        assert bool(obs.valid[0, 1, 1])
        assert float(obs.values[0, 1, 1]) == pytest.approx(99_000.5)

    hatanaka = tmp_path / "compact.crx"
    hatanaka.write_text(
        _format_rinex_header_line(
            "3.0                 COMPACT RINEX FORMAT",
            "CRINEX VERS   / TYPE",
        )
        + "\n",
        encoding="ascii",
    )
    with pytest.raises(ValueError, match="COMPACT RINEX FORMAT"):
        read_rinex_observations(
            hatanaka.name,
            trusted_root=tmp_path,
            limits=_limits(),
            time_reference=contract,
            observables=("C1C",),
        )

    flag6 = tmp_path / "flag6.rnx"
    flag6.write_text(
        "\n".join(
            [
                _format_rinex_header_line(
                    "     3.04           OBSERVATION DATA    G",
                    "RINEX VERSION / TYPE",
                ),
                _format_rinex_header_line("G    1 C1C", "SYS / # / OBS TYPES"),
                _format_rinex_header_line("", "END OF HEADER"),
                "> 2024 01 01 00 00  0.0000000  6  1",
                "G01" + f"{1.0:14.3f}  ",
            ]
        )
        + "\n",
        encoding="ascii",
    )
    with pytest.raises(ValueError, match="flag 6"):
        read_rinex_observations(
            flag6.name,
            trusted_root=tmp_path,
            limits=_limits(),
            time_reference=contract,
            observables=("C1C",),
        )
