#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for strict vertical-datum geodesy, Parquet, CPHD 1.1.0, and SigMF."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import phydrax as phx
from phydrax.interchange import (
    AdapterStatus,
    CoordinateTransformPlan,
    CPHDChannelData,
    CPHDRecord,
    decode_cphd_bytes,
    encode_cphd_bytes,
    format_capabilities,
    GeospatialContract,
    ParquetAdapterError,
    ParquetTableRecord,
    read_cphd,
    read_parquet_table,
    read_sigmf,
    ResourceLimits,
    RFRecordingAdapterError,
    SigMFAnnotation,
    SigMFCapture,
    SigMFRecord,
    write_cphd,
    write_parquet_table,
    write_sigmf,
)
from phydrax.units import DEGREE, METER


def _geographic_contract(
    *,
    vertical_kind: str = "ellipsoidal_height",
    vertical_datum: str = "WGS84",
) -> GeospatialContract:
    return GeospatialContract(
        phx.SpatialCoordinateContract(METER, reference_frame="geographic"),
        horizontal_crs="EPSG:4326",
        horizontal_kind="geographic",
        horizontal_axes=("longitude", "latitude"),
        horizontal_units=(DEGREE, DEGREE),
        horizontal_datum="WGS84",
        epoch_required=False,
        vertical_kind=vertical_kind,
        vertical_positive="up",
        vertical_datum=vertical_datum,
        vertical_unit=METER,
        registration="unknown",
        longitude_seam="none",
        mask_semantics="none",
    )


def _sample_cphd_record(
    *,
    domain_type: Any = "FX",
    signal_format: Any = "CF8",
) -> CPHDRecord:
    nv, ns = 4, 8
    rng = np.random.default_rng(7)
    if signal_format == "CF8":
        sig = (
            rng.standard_normal((nv, ns)).astype(np.float32)
            + 1j * rng.standard_normal((nv, ns)).astype(np.float32)
        ).astype(np.complex64)
    elif signal_format == "CI4":
        sig = (
            rng.integers(-500, 500, size=(nv, ns)).astype(np.float32)
            + 1j * rng.integers(-500, 500, size=(nv, ns)).astype(np.float32)
        ).astype(np.complex64)
    else:
        sig = (
            rng.integers(-60, 60, size=(nv, ns)).astype(np.float32)
            + 1j * rng.integers(-60, 60, size=(nv, ns)).astype(np.float32)
        ).astype(np.complex64)
    t = np.linspace(0.0, 0.03, nv, dtype=np.float64)
    tx_pos = np.stack((1000.0 + 50.0 * t, np.zeros(nv), np.full(nv, 500.0)), axis=-1)
    tx_vel = np.tile(np.asarray([50.0, 0.0, 0.0], dtype=np.float64), (nv, 1))
    srp = np.zeros((nv, 3), dtype=np.float64)
    ch0 = CPHDChannelData(
        "CH0",
        sig,
        tx_time_s=t,
        tx_pos_m=tx_pos,
        tx_vel_m_s=tx_vel,
        rcv_time_s=t + 1.0e-5,
        rcv_pos_m=tx_pos + np.asarray([0.0, 1.0, 0.0]),
        rcv_vel_m_s=tx_vel,
        srp_pos_m=srp,
        fx1_hz=np.full(nv, 9.4e9, dtype=np.float64),
        fx2_hz=np.full(nv, 9.6e9, dtype=np.float64),
        sc0_hz=np.full(nv, 9.4e9, dtype=np.float64),
        scss_hz=np.full(nv, 2.5e7, dtype=np.float64),
        extra_pvps={"CustomGain": np.linspace(1.0, 2.0, nv, dtype=np.float64)},
    )
    return CPHDRecord(
        (ch0,),
        domain_type=domain_type,
        signal_format=signal_format,
        phase_sgn=-1,
        collector_name="PHYDRAX_SAR",
        core_name="UNIT_TEST",
    )


# ---------------------------------------------------------------------------
# Strict vertical-datum geodesy tests
# ---------------------------------------------------------------------------


def test_coordinate_transform_plan_strict_vertical_datum_and_ballpark_rejection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ellips = _geographic_contract(
        vertical_kind="ellipsoidal_height", vertical_datum="WGS84"
    )
    ortho = _geographic_contract(
        vertical_kind="orthometric_height", vertical_datum="EGM2008"
    )
    digest = "a" * 64
    base_pipeline = (
        "+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad "
        "+step +proj=cart +ellps=WGS84"
    )

    p_default = CoordinateTransformPlan(
        ellips,
        ellips,
        base_pipeline,
        expected_pyproj_version="3.6.0",
        expected_proj_version="9.4.0",
        expected_resource_sha256={"proj.db": digest},
    )
    p_explicit = CoordinateTransformPlan(
        ellips,
        ellips,
        base_pipeline,
        expected_pyproj_version="3.6.0",
        expected_proj_version="9.4.0",
        expected_resource_sha256={"proj.db": digest},
        reject_ballpark_transforms=True,
        vertical_datum_mode="preserve",
    )
    assert p_default.plan_id == p_explicit.plan_id

    # Null grid fallback is refused under strict ballpark rejection.
    null_grid_pipeline = "+proj=pipeline +step +proj=vgridshift +grids=egm08.gtx,null"
    with pytest.raises(ValueError, match="Ballpark PROJ grid fallback"):
        CoordinateTransformPlan(
            ortho,
            ellips,
            null_grid_pipeline,
            required_grid_names=("egm08.gtx",),
            expected_pyproj_version="3.6.0",
            expected_proj_version="9.4.0",
            expected_resource_sha256={"proj.db": digest, "egm08.gtx": digest},
            reject_ballpark_transforms=True,
        )

    # Orthometric -> WGS84 ellipsoidal without explicit vertical shift is refused.
    with pytest.raises(ValueError, match="explicit \\+proj=vgridshift"):
        CoordinateTransformPlan(
            ortho,
            ellips,
            base_pipeline,
            expected_pyproj_version="3.6.0",
            expected_proj_version="9.4.0",
            expected_resource_sha256={"proj.db": digest},
            vertical_datum_mode="wgs84-ellipsoidal",
            reject_ballpark_transforms=True,
        )

    # Explicit vgridshift satisfies strict wgs84-ellipsoidal vertical datum mode.
    shifted_pipeline = "+proj=pipeline +step +proj=vgridshift +grids=egm08.gtx"
    strict_plan = CoordinateTransformPlan(
        ortho,
        ellips,
        shifted_pipeline,
        required_grid_names=("egm08.gtx",),
        expected_pyproj_version="3.6.0",
        expected_proj_version="9.4.0",
        expected_resource_sha256={"proj.db": digest, "egm08.gtx": digest},
        vertical_datum_mode="wgs84-ellipsoidal",
        reject_ballpark_transforms=True,
    )
    assert strict_plan.vertical_datum_mode == "wgs84-ellipsoidal"
    assert strict_plan.plan_id != p_default.plan_id

    # Runtime ballpark description from PROJ is refused when reject_ballpark_transforms=True.
    proj_db = tmp_path / "proj.db"
    proj_db.write_bytes(b"proj-db-bytes")
    proj_sha = hashlib.sha256(proj_db.read_bytes()).hexdigest()

    class _FakeTransformer:
        description = "Ballpark geographic offset from WGS84"
        definition = "+proj=noop"
        accuracy = -1.0

        def transform(self, x: Any, y: Any, z: Any, *, errcheck: bool) -> Any:
            _ = errcheck
            return (x, y, z)

    class _FakePyproj:
        class Transformer:
            @staticmethod
            def from_pipeline(_pipeline: str) -> _FakeTransformer:
                return _FakeTransformer()

    monkeypatch.setattr(
        "phydrax.interchange._coordinate_transform._runtime",
        lambda: (_FakePyproj(), "3.6.0", "9.4.0", tmp_path),
    )
    ballpark_plan = CoordinateTransformPlan(
        ellips,
        ellips,
        base_pipeline,
        expected_pyproj_version="3.6.0",
        expected_proj_version="9.4.0",
        expected_resource_sha256={"proj.db": proj_sha},
        reject_ballpark_transforms=True,
    )
    with pytest.raises(ValueError, match="ballpark"):
        ballpark_plan.execute(np.asarray([[0.0, 0.0, 10.0]], dtype=np.float64))

    permissive_plan = CoordinateTransformPlan(
        ellips,
        ellips,
        base_pipeline,
        expected_pyproj_version="3.6.0",
        expected_proj_version="9.4.0",
        expected_resource_sha256={"proj.db": proj_sha},
        reject_ballpark_transforms=False,
    )
    res = permissive_plan.execute(np.asarray([[1.0, 2.0, 3.0]], dtype=np.float64))
    np.testing.assert_allclose(res.coordinates[0], [1.0, 2.0, 3.0])


# ---------------------------------------------------------------------------
# Apache Parquet tests
# ---------------------------------------------------------------------------


def test_parquet_record_validation_and_bounded_security_refusals(
    tmp_path: Path,
) -> None:
    record = ParquetTableRecord(
        {
            "delay_s": np.asarray([1.0e-6, 2.0e-6, 3.0e-6], dtype=np.float64),
            "path_id": np.asarray([0, 1, 2], dtype=np.int32),
        },
        metadata={"unit": "seconds"},
    )
    assert record.row_count == 3
    assert record.column_names == ("delay_s", "path_id")
    assert not record.column("delay_s").flags.writeable

    with pytest.raises(ValueError, match="length"):
        ParquetTableRecord(
            {
                "a": np.asarray([1.0, 2.0], dtype=np.float64),
                "b": np.asarray([1.0], dtype=np.float64),
            }
        )

    # Malformed magic bytes fail closed before pyarrow import.
    bad = tmp_path / "bad.parquet"
    bad.write_bytes(b"NOT_PARQUET_DATA")
    with pytest.raises(ParquetAdapterError) as err:
        read_parquet_table(bad, trusted_root=tmp_path)
    assert err.value.status is AdapterStatus.MALFORMED_SOURCE

    # Path traversal outside trusted_root fails closed.
    outside = tmp_path / "outside.parquet"
    outside.write_bytes(b"PAR1xxxxPAR1")
    root = tmp_path / "trusted"
    root.mkdir()
    with pytest.raises(ParquetAdapterError) as trav_err:
        read_parquet_table(Path("..") / "outside.parquet", trusted_root=root)
    assert trav_err.value.status is AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC

    # ResourceLimits max_bytes refusal.
    sized = root / "sized.parquet"
    sized.write_bytes(b"PAR1" + b"\x00" * 64 + b"PAR1")
    with pytest.raises(ParquetAdapterError) as lim_err:
        read_parquet_table(
            sized,
            trusted_root=root,
            limits=ResourceLimits(16, 4, 16, 16, 16),
        )
    assert lim_err.value.status is AdapterStatus.MALFORMED_SOURCE


def test_parquet_missing_pyarrow_fails_closed_with_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from phydrax.backends._types import BackendAvailability
    from phydrax.interchange._parquet import PARQUET_BACKEND_CAPABILITIES

    unavailable = BackendAvailability(
        capabilities=PARQUET_BACKEND_CAPABILITIES,
        available=False,
        requirement="pyarrow",
        reason="required module 'pyarrow.parquet' is not installed",
        versions=(),
    )
    monkeypatch.setattr(
        "phydrax.interchange._parquet.parquet_pyarrow_availability",
        lambda: unavailable,
    )
    sample = tmp_path / "valid_magic.parquet"
    sample.write_bytes(b"PAR1dummyPAR1")
    with pytest.raises(ParquetAdapterError) as read_err:
        read_parquet_table(sample, trusted_root=tmp_path)
    assert read_err.value.status is AdapterStatus.OPTIONAL_DEPENDENCY_UNAVAILABLE
    assert read_err.value.report is not None
    assert read_err.value.report.status is AdapterStatus.OPTIONAL_DEPENDENCY_UNAVAILABLE

    with pytest.raises(ParquetAdapterError) as write_err:
        write_parquet_table(
            {"x": np.asarray([1.0, 2.0], dtype=np.float64)},
            tmp_path / "out.parquet",
        )
    assert write_err.value.status is AdapterStatus.OPTIONAL_DEPENDENCY_UNAVAILABLE
    assert write_err.value.report is not None
    assert write_err.value.report.status is AdapterStatus.OPTIONAL_DEPENDENCY_UNAVAILABLE


def test_parquet_mocked_pyarrow_roundtrip_and_optional_real_roundtrip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from phydrax.backends._types import BackendAvailability
    from phydrax.interchange._parquet import PARQUET_BACKEND_CAPABILITIES

    class _FakeColumn:
        def __init__(self, arr: np.ndarray, null_count: int = 0) -> None:
            self._arr = arr
            self.null_count = null_count

        def to_numpy(self, *, zero_copy_only: bool = False) -> np.ndarray:
            _ = zero_copy_only
            return self._arr

    class _FakeSchema:
        def __init__(self, metadata: dict[bytes, bytes] | None = None) -> None:
            self.metadata = metadata

    class _FakeTable:
        def __init__(
            self,
            cols: dict[str, np.ndarray],
            metadata: dict[bytes, bytes] | None = None,
        ) -> None:
            self._cols = cols
            self.column_names = list(cols.keys())
            self.num_columns = len(cols)
            self.schema = _FakeSchema(metadata)

        def column(self, idx: int) -> _FakeColumn:
            return _FakeColumn(self._cols[self.column_names[idx]])

        def replace_schema_metadata(self, meta: dict[bytes, bytes]) -> _FakeTable:
            return _FakeTable(self._cols, meta)

    class _FakeBuffer:
        def __init__(self, data: bytes) -> None:
            self._data = data

        def to_pybytes(self) -> bytes:
            return self._data

    class _FakeSink:
        def __init__(self) -> None:
            self.buf = io.BytesIO()

        def getvalue(self) -> _FakeBuffer:
            return _FakeBuffer(self.buf.getvalue())

    class _FakePA:
        @staticmethod
        def array(arr: np.ndarray) -> np.ndarray:
            return np.asarray(arr)

        @staticmethod
        def table(mapping: dict[str, np.ndarray]) -> _FakeTable:
            return _FakeTable(mapping)

        @staticmethod
        def BufferOutputStream() -> _FakeSink:
            return _FakeSink()

        @staticmethod
        def BufferReader(data: bytes) -> bytes:
            return data

    class _FakePQ:
        @staticmethod
        def write_table(table: _FakeTable, sink: _FakeSink, *, compression: str) -> None:
            assert compression == "ZSTD"
            payload = {
                "columns": {k: [v.dtype.str, v.tolist()] for k, v in table._cols.items()},
                "metadata": {
                    k.decode(): v.decode()
                    for k, v in (table.schema.metadata or {}).items()
                },
            }
            raw = b"PAR1" + json.dumps(payload).encode("utf-8") + b"PAR1"
            sink.buf.write(raw)

        @staticmethod
        def read_table(data: bytes, *, columns: list[str] | None = None) -> _FakeTable:
            payload = json.loads(data[4:-4].decode("utf-8"))
            cols = {
                k: np.asarray(vals, dtype=np.dtype(dt))
                for k, (dt, vals) in payload["columns"].items()
                if columns is None or k in columns
            }
            meta = {k.encode(): v.encode() for k, v in payload["metadata"].items()}
            return _FakeTable(cols, meta)

    avail = BackendAvailability(
        capabilities=PARQUET_BACKEND_CAPABILITIES,
        available=True,
        requirement="pyarrow",
        reason="mocked",
        versions=(("pyarrow", "18.0.0"),),
    )
    monkeypatch.setattr(
        "phydrax.interchange._parquet.parquet_pyarrow_availability",
        lambda: avail,
    )
    monkeypatch.setattr(
        "phydrax.interchange._parquet.import_backend_module",
        lambda _avail, _cap, mod: _FakePA if mod == "pyarrow" else _FakePQ,
    )

    out_path = tmp_path / "channel_cir.parquet"
    receipt, w_report = write_parquet_table(
        {
            "delay_ns": np.asarray([10.5, 25.0, 42.25], dtype=np.float64),
            "tap_idx": np.asarray([0, 1, 2], dtype=np.int32),
        },
        out_path,
        mode="exclusive",
        compression="zstd",
        metadata={"scene": "urban-munich"},
    )
    assert receipt.size_bytes > 8
    assert w_report.status is AdapterStatus.LOSSLESS

    loaded, r_report = read_parquet_table(out_path, trusted_root=tmp_path)
    assert r_report.status is AdapterStatus.LOSSLESS
    np.testing.assert_array_equal(loaded.column("delay_ns"), [10.5, 25.0, 42.25])
    np.testing.assert_array_equal(loaded.column("tap_idx"), [0, 1, 2])
    assert dict(loaded.metadata) == {"scene": "urban-munich"}

    subset, _ = read_parquet_table(out_path, trusted_root=tmp_path, columns=("delay_ns",))
    assert subset.column_names == ("delay_ns",)


def test_parquet_optional_live_pyarrow_roundtrip(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    path = tmp_path / "live.parquet"
    receipt, w_report = write_parquet_table(
        {"a": np.asarray([1.0, 2.0, 3.0], dtype=np.float64)},
        path,
        mode="exclusive",
        compression="zstd",
    )
    assert receipt.size_bytes > 0
    assert w_report.status is AdapterStatus.LOSSLESS
    rec, r_report = read_parquet_table(path, trusted_root=tmp_path)
    assert r_report.status is AdapterStatus.LOSSLESS
    np.testing.assert_array_equal(rec.column("a"), [1.0, 2.0, 3.0])


# ---------------------------------------------------------------------------
# CPHD 1.1.0 tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("domain_type", "signal_format"),
    [
        pytest.param("FX", "CF8", id="fx-cf8"),
        pytest.param("FX", "CI4", id="fx-ci4"),
        pytest.param("TOA", "CI2", id="toa-ci2"),
    ],
)
def test_cphd_roundtrip_all_formats_and_domains(
    tmp_path: Path, domain_type: Any, signal_format: Any
) -> None:
    record = _sample_cphd_record(domain_type=domain_type, signal_format=signal_format)
    out_file = tmp_path / f"sample_{domain_type}_{signal_format}.cphd"
    receipt, w_report = write_cphd(record, out_file, mode="exclusive")
    assert receipt.size_bytes > 0
    assert w_report.status is AdapterStatus.LOSSLESS

    loaded, r_report = read_cphd(out_file, trusted_root=tmp_path)
    assert r_report.status is AdapterStatus.LOSSLESS
    assert loaded.version == "1.1.0"
    assert loaded.domain_type == domain_type
    assert loaded.signal_format == signal_format
    assert loaded.phase_sgn == -1
    assert loaded.record_id == record.record_id
    ch_in = record.channel("CH0")
    ch_out = loaded.channel("CH0")
    np.testing.assert_array_equal(ch_out.signal, ch_in.signal)
    np.testing.assert_array_equal(ch_out.tx_pos_m, ch_in.tx_pos_m)
    np.testing.assert_array_equal(ch_out.fx1_hz, ch_in.fx1_hz)
    assert dict(ch_out.extra_pvps).keys() == {"CustomGain"}
    np.testing.assert_array_equal(
        dict(ch_out.extra_pvps)["CustomGain"],
        dict(ch_in.extra_pvps)["CustomGain"],
    )


def test_cphd_refuses_malformed_compressed_and_traversal(tmp_path: Path) -> None:
    # Missing section terminator.
    with pytest.raises(RFRecordingAdapterError) as err:
        decode_cphd_bytes(b"CPHD/1.1.0\nXML_BLOCK_SIZE := 0\n")
    assert err.value.status is AdapterStatus.MALFORMED_SOURCE

    # Unsupported version.
    with pytest.raises(RFRecordingAdapterError) as ver_err:
        decode_cphd_bytes(b"CPHD/0.3.0\n\f\n")
    assert ver_err.value.status is AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC

    # Compressed CPHD XML refused fail-closed.
    valid_bytes = encode_cphd_bytes(_sample_cphd_record())
    compressed_xml_bytes = valid_bytes.replace(
        b"<SignalArrayFormat>CF8</SignalArrayFormat>",
        b"<SignalArrayFormat>CF8</SignalArrayFormat><SignalCompressionID>ZLIB</SignalCompressionID>",
    )
    # Recompute header offset mismatch / explicit compressed injection test:
    xml_doc = (
        b'<?xml version="1.0" encoding="utf-8"?>'
        b'<CPHD xmlns="http://api.nsgreg.nga.mil/schema/cphd/1.1.0">'
        b"<Global><DomainType>FX</DomainType><SGN>-1</SGN></Global>"
        b"<Data><SignalCompressionID>ZLIB</SignalCompressionID>"
        b"<SignalArrayFormat>CF8</SignalArrayFormat><NumBytesPVP>8</NumBytesPVP></Data>"
        b"<PVP/></CPHD>"
    )
    hdr = (
        f"CPHD/1.1.0\nXML_BLOCK_SIZE := {len(xml_doc)}\n"
        f"XML_BLOCK_BYTE_OFFSET := {{off}}\n"
        f"PVP_BLOCK_SIZE := 0\nPVP_BLOCK_BYTE_OFFSET := {{pvp}}\n"
        f"SIGNAL_BLOCK_SIZE := 0\nSIGNAL_BLOCK_BYTE_OFFSET := {{pvp}}\n"
    )
    off = 0
    raw_hdr = b""
    for _ in range(4):
        raw_hdr = hdr.format(off=off, pvp=off + len(xml_doc) + 2).encode() + b"\f\n"
        off = len(raw_hdr)
    raw_hdr = hdr.format(off=off, pvp=off + len(xml_doc) + 2).encode() + b"\f\n"
    with pytest.raises(RFRecordingAdapterError) as comp_err:
        decode_cphd_bytes(raw_hdr + xml_doc + b"\f\n")
    assert comp_err.value.status is AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
    _ = compressed_xml_bytes

    # Path traversal outside trusted_root refused.
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.cphd"
    outside.write_bytes(valid_bytes)
    with pytest.raises(RFRecordingAdapterError) as trav_err:
        read_cphd(Path("..") / "outside.cphd", trusted_root=root)
    assert trav_err.value.status is AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC


# ---------------------------------------------------------------------------
# SigMF tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("datatype", "num_channels"),
    [
        pytest.param("cf32_le", 1, id="cf32-le-1ch"),
        pytest.param("cf64_le", 2, id="cf64-le-2ch"),
        pytest.param("ci16_le", 1, id="ci16-le-1ch"),
        pytest.param("rf32_le", 1, id="rf32-le-1ch"),
    ],
)
def test_sigmf_roundtrip_sha512_and_metadata(
    tmp_path: Path, datatype: Any, num_channels: int
) -> None:
    shape: tuple[int, ...] = (16,) if num_channels == 1 else (16, num_channels)
    if datatype.startswith("cf"):
        dt = np.complex128 if "64" in datatype else np.complex64
        samples = (
            np.arange(int(np.prod(shape)), dtype=np.float64).reshape(shape)
            + 1j * np.linspace(-1.0, 1.0, int(np.prod(shape))).reshape(shape)
        ).astype(dt)
    elif datatype == "ci16_le":
        samples = (
            np.arange(-8, 8, dtype=np.float32)
            + 1j * np.arange(8, -8, -1, dtype=np.float32)
        ).astype(np.complex64)
    else:
        samples = np.linspace(-2.0, 2.0, 16, dtype=np.float32)
    record = SigMFRecord(
        samples,
        datatype,
        sample_rate_hz=20.0e6,
        description="Synthetic radar burst",
        author="phydrax-test",
        captures=(
            SigMFCapture(0, frequency_hz=2.45e9, datetime_utc="2026-01-01T00:00:00Z"),
        ),
        annotations=(
            SigMFAnnotation(
                2,
                sample_count=6,
                freq_lower_edge_hz=2.445e9,
                freq_upper_edge_hz=2.455e9,
                label="chirp",
            ),
        ),
    )
    stem = tmp_path / f"burst_{datatype}_{num_channels}"
    (meta_receipt, data_receipt), w_report = write_sigmf(record, stem, mode="exclusive")
    assert meta_receipt.size_bytes > 0 and data_receipt.size_bytes > 0
    assert w_report.status is AdapterStatus.LOSSLESS

    loaded, r_report = read_sigmf(stem, trusted_root=tmp_path)
    assert r_report.status is AdapterStatus.LOSSLESS
    assert loaded.record_id == record.record_id
    assert loaded.data_sha512 == record.data_sha512
    assert loaded.sample_rate_hz == 20.0e6
    assert loaded.captures[0].frequency_hz == 2.45e9
    assert loaded.annotations[0].label == "chirp"
    np.testing.assert_array_equal(loaded.samples, record.samples)


def test_sigmf_sha512_tamper_and_trusted_root_refusal(tmp_path: Path) -> None:
    samples = (np.ones(8, dtype=np.float32) + 1j * np.zeros(8, dtype=np.float32)).astype(
        np.complex64
    )
    record = SigMFRecord(samples, "cf32_le", sample_rate_hz=1.0e6)
    stem = tmp_path / "tamper_case"
    write_sigmf(record, stem, mode="exclusive")

    # Tamper .sigmf-data byte -> SHA-512 mismatch fails closed with INCONSISTENT_SOURCE.
    data_path = tmp_path / "tamper_case.sigmf-data"
    corrupted = bytearray(data_path.read_bytes())
    corrupted[0] ^= 0xFF
    data_path.write_bytes(bytes(corrupted))
    with pytest.raises(RFRecordingAdapterError) as err:
        read_sigmf(stem, trusted_root=tmp_path)
    assert err.value.status is AdapterStatus.INCONSISTENT_SOURCE

    # Path traversal outside trusted_root fails closed.
    sub = tmp_path / "confined"
    sub.mkdir()
    with pytest.raises(RFRecordingAdapterError) as trav:
        read_sigmf(Path("..") / "tamper_case.sigmf-meta", trusted_root=sub)
    assert trav.value.status is AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC


def test_interchange_catalog_registers_parquet_cphd_and_sigmf() -> None:
    formats = {cap.profile.format: cap for cap in format_capabilities()}
    assert "apache-parquet" in formats
    assert "cphd" in formats
    assert "sigmf" in formats
    assert formats["apache-parquet"].optional_dependency == "pyarrow"
    assert formats["cphd"].optional_dependency is None
    assert formats["sigmf"].optional_dependency is None
