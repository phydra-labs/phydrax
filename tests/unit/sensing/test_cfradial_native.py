#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.io import netcdf_file

import phydrax as phx
from phydrax.qualification import ReferenceArtifactManifest
from phydrax.sensing import CfRadialProvider


def _reference_manifest(
    path: Path, name: str = "cfradial-test"
) -> ReferenceArtifactManifest:
    payload = path.read_bytes()
    return ReferenceArtifactManifest(
        name,
        checksum_algorithm="sha256",
        checksum=sha256(payload).hexdigest(),
        size_bytes=len(payload),
        license_id="synthetic",
        commercial_use_permitted=True,
        redistribution_permitted=True,
        training_use_permitted=True,
        export_permitted=True,
        export_classification="public",
        nondimensionalization={"signal": 1.0},
        uncertainty={"reflectivity": 0.0},
        lineage_ids=("synthetic",),
    )


def test_cfradial_netcdf3_admission_unpacking_and_maximum_gates(tmp_path: Path) -> None:
    source = tmp_path / "radar_nc3.nc"
    with netcdf_file(str(source), "w") as nc:
        nc.coordinate_frame = "synthetic-radar"
        nc.createDimension("ray", 2)
        nc.createDimension("range", 3)
        az = nc.createVariable("azimuth", "d", ("ray",))
        az[:] = np.asarray([0.0, 1.0], dtype=np.float64)
        az.units = "rad"
        el = nc.createVariable("elevation", "d", ("ray",))
        el[:] = np.asarray([0.1, 0.2], dtype=np.float64)
        el.units = "rad"
        rg = nc.createVariable("range", "d", ("range",))
        rg[:] = np.asarray([100.0, 200.0, 300.0], dtype=np.float64)
        rg.units = "m"
        ref = nc.createVariable("reflectivity", "h", ("ray", "range"))
        ref[:] = np.asarray([[10, -999, 30], [40, -998, 60]], dtype=np.int16)
        ref.units = "1"
        ref._FillValue = np.int16(-999)
        ref.missing_value = np.asarray([-998, -997], dtype=np.int16)
        ref.scale_factor = np.float64(0.5)
        ref.add_offset = np.float64(1.0)

    reference = _reference_manifest(source, "nc3-radar")
    collection = CfRadialProvider().read(
        source,
        reference,
        campaign_id="radar-nc3",
        quantity_units={"reflectivity": phx.units.ONE},
        angle_unit=phx.units.RADIAN,
        range_unit=phx.units.METER,
        frame_id="synthetic-radar",
        maximum_gates=6,
    )
    assert len(collection.assets) == 1
    field = collection.assets[0].field
    assert field.values.shape == (2, 3)
    np.testing.assert_allclose(
        field.values,
        [[6.0, np.nan, 16.0], [21.0, np.nan, 31.0]],
        equal_nan=True,
    )
    np.testing.assert_array_equal(
        field.valid_mask,
        np.asarray([[True, False, True], [True, False, True]], dtype=np.bool_),
    )

    with pytest.raises(MemoryError, match="maximum_gates"):
        CfRadialProvider().read(
            source,
            reference,
            campaign_id="radar-nc3",
            quantity_units={"reflectivity": phx.units.ONE},
            angle_unit=phx.units.RADIAN,
            range_unit=phx.units.METER,
            frame_id="synthetic-radar",
            maximum_gates=5,
        )


def test_cfradial_rejects_transposed_equal_extent_gate_axes(tmp_path: Path) -> None:
    source = tmp_path / "transposed.nc"
    with netcdf_file(str(source), "w") as nc:
        nc.coordinate_frame = "radar"
        nc.createDimension("time", 2)
        nc.createDimension("range", 2)
        for name, axis, units, values in (
            ("azimuth", "time", "rad", [0.0, 1.0]),
            ("elevation", "time", "rad", [0.1, 0.2]),
            ("range", "range", "m", [100.0, 200.0]),
        ):
            coord = nc.createVariable(name, "d", (axis,))
            coord[:] = np.asarray(values)
            coord.units = units
        ref = nc.createVariable("reflectivity", "d", ("range", "time"))
        ref[:] = np.asarray([[1, 2], [3, 4]], dtype=np.float64)
        ref.units = "1"

    with pytest.raises(ValueError, match="dimensions disagree"):
        CfRadialProvider().read(
            source,
            _reference_manifest(source),
            campaign_id="radar",
            quantity_units={"reflectivity": phx.units.ONE},
            angle_unit=phx.units.RADIAN,
            range_unit=phx.units.METER,
            frame_id="radar",
            maximum_gates=4,
        )


def test_cfradial_netcdf4_vlen_metadata_float32_fill_and_missing_values(
    tmp_path: Path,
) -> None:
    source = tmp_path / "radar_nc4.nc"
    # -9999.1 cannot be represented identically in float32 vs float64; raw-dtype masking catches it.
    f32_fill = np.float32(-9999.1)
    f32_mv_a = np.float32(-8888.3)
    f32_mv_b = np.float32(-7777.7)
    with h5py.File(source, "w") as handle:
        handle.attrs["coordinate_frame"] = "radar-nc4-frame"
        # Unselected variable-length UTF-8 string metadata dataset must not fail preflight.
        handle.create_dataset(
            "instrument_metadata",
            data=np.asarray(["wsr88d", "calibrated"], dtype=h5py.string_dtype("utf-8")),
        )
        ray_scale = handle.create_dataset("ray", data=np.asarray([0, 1], dtype=np.int32))
        ray_scale.make_scale("ray")
        rng = handle.create_dataset(
            "range", data=np.asarray([100.0, 200.0, 300.0], dtype=np.float64)
        )
        rng.make_scale("range")
        rng.attrs["units"] = np.bytes_(b"m\x00")
        az = handle.create_dataset(
            "azimuth", data=np.asarray([0.0, 45.0], dtype=np.float64)
        )
        az.dims[0].attach_scale(ray_scale)
        az.attrs["units"] = "degrees"
        el = handle.create_dataset(
            "elevation", data=np.asarray([1.5, 1.5], dtype=np.float64)
        )
        el.dims[0].attach_scale(ray_scale)
        el.attrs["units"] = np.asarray(["deg"], dtype="S3")
        ref = handle.create_dataset(
            "reflectivity",
            data=np.asarray(
                [[2.0, f32_fill, f32_mv_a], [4.0, f32_mv_b, 6.0]],
                dtype=np.float32,
            ),
            compression="gzip",
        )
        ref.dims[0].attach_scale(ray_scale)
        ref.dims[1].attach_scale(rng)
        ref.attrs["units"] = "1"
        ref.attrs["_FillValue"] = np.float64(-9999.1)
        ref.attrs["missing_value"] = np.asarray([-8888.3, -7777.7], dtype=np.float32)
        ref.attrs["scale_factor"] = np.float64(2.0)
        ref.attrs["add_offset"] = np.float64(-1.0)

    reference = _reference_manifest(source, "nc4-radar")
    collection = CfRadialProvider().read(
        source,
        reference,
        campaign_id="radar-nc4",
        quantity_units={"reflectivity": phx.units.ONE},
        angle_unit=phx.units.DEGREE,
        range_unit=phx.units.METER,
        frame_id="radar-nc4-frame",
        maximum_gates=6,
    )
    field = collection.assets[0].field
    np.testing.assert_allclose(
        field.values,
        [[3.0, np.nan, np.nan], [7.0, np.nan, 11.0]],
        equal_nan=True,
    )
    np.testing.assert_array_equal(
        field.valid_mask,
        np.asarray([[True, False, False], [True, False, True]], dtype=np.bool_),
    )

    with pytest.raises(MemoryError, match="maximum_gates"):
        CfRadialProvider().read(
            source,
            reference,
            campaign_id="radar-nc4",
            quantity_units={"reflectivity": phx.units.ONE},
            angle_unit=phx.units.DEGREE,
            range_unit=phx.units.METER,
            frame_id="radar-nc4-frame",
            maximum_gates=4,
        )


def test_cfradial_refuses_non_text_units_and_invalid_magic(tmp_path: Path) -> None:
    bad_units = tmp_path / "bad_units.nc"
    with h5py.File(bad_units, "w") as handle:
        handle.attrs["coordinate_frame"] = "radar-frame"
        az = handle.create_dataset("azimuth", data=np.asarray([0.0], dtype=np.float64))
        az.attrs["units"] = np.int32(1)
        el = handle.create_dataset("elevation", data=np.asarray([0.0], dtype=np.float64))
        el.attrs["units"] = "rad"
        rg = handle.create_dataset("range", data=np.asarray([100.0], dtype=np.float64))
        rg.attrs["units"] = "m"
        ref = handle.create_dataset(
            "reflectivity", data=np.asarray([[1.0]], dtype=np.float64)
        )
        ref.attrs["units"] = "1"
    with pytest.raises(ValueError, match="UTF-8 text"):
        CfRadialProvider().read(
            bad_units,
            _reference_manifest(bad_units, "bad-units"),
            campaign_id="bad-units",
            quantity_units={"reflectivity": phx.units.ONE},
            angle_unit=phx.units.RADIAN,
            range_unit=phx.units.METER,
            frame_id="radar-frame",
        )

    bad_magic = tmp_path / "bad_magic.nc"
    bad_magic.write_bytes(b"NOT_NETCDF_DATA_PAYLOAD")
    with pytest.raises(ValueError, match="Unrecognized NetCDF"):
        CfRadialProvider().read(
            bad_magic,
            _reference_manifest(bad_magic, "bad-magic"),
            campaign_id="bad-magic",
            quantity_units={"reflectivity": phx.units.ONE},
            angle_unit=phx.units.RADIAN,
            range_unit=phx.units.METER,
            frame_id="radar-frame",
        )

    bad_dtype = tmp_path / "bad_dtype.nc"
    with h5py.File(bad_dtype, "w") as handle:
        handle.attrs["coordinate_frame"] = "radar-frame"
        az = handle.create_dataset("azimuth", data=np.asarray([0.0], dtype=np.float64))
        az.dims[0].label = "time"
        az.attrs["units"] = "rad"
        el = handle.create_dataset("elevation", data=np.asarray([0.0], dtype=np.float64))
        el.dims[0].label = "time"
        el.attrs["units"] = "rad"
        rg = handle.create_dataset("range", data=np.asarray([100.0], dtype=np.float64))
        rg.make_scale("range")
        rg.attrs["units"] = "m"
        ref = handle.create_dataset(
            "reflectivity",
            data=np.asarray([["not-numeric"]], dtype=h5py.string_dtype("utf-8")),
        )
        ref.dims[0].label = "time"
        ref.dims[1].attach_scale(rg)
        ref.attrs["units"] = "1"
    with pytest.raises(ValueError, match="real numeric"):
        CfRadialProvider().read(
            bad_dtype,
            _reference_manifest(bad_dtype, "bad-dtype"),
            campaign_id="bad-dtype",
            quantity_units={"reflectivity": phx.units.ONE},
            angle_unit=phx.units.RADIAN,
            range_unit=phx.units.METER,
            frame_id="radar-frame",
        )
