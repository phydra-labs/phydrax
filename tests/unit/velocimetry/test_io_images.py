#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import importlib.util
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from phydrax.interchange import AdapterError, AdapterStatus
from phydrax.velocimetry.io import LazyImageSequence2D


def _write_uint16_tiff(path: Path, array: np.ndarray, *, endian: str) -> None:
    is_be = endian == ">"
    dt = np.dtype(endian + "u2")
    pixels = np.asarray(array, dtype=dt).tobytes()
    magic = b"MM" if is_be else b"II"
    height, width = array.shape
    pixel_offset = 8 + 2 + 8 * 12 + 4

    def pack_short_val(val: int) -> int:
        return val << 16 if is_be else val

    entries = (
        (256, 4, 1, width),
        (257, 4, 1, height),
        (258, 3, 1, pack_short_val(16)),
        (259, 3, 1, pack_short_val(1)),
        (262, 3, 1, pack_short_val(1)),
        (273, 4, 1, pixel_offset),
        (277, 3, 1, pack_short_val(1)),
        (279, 4, 1, len(pixels)),
    )
    buf = bytearray(struct.pack(endian + "2sHI", magic, 42, 8))
    buf += struct.pack(endian + "H", len(entries))
    for tag, typ, count, value in entries:
        buf += struct.pack(endian + "HHII", tag, typ, count, value)
    buf += struct.pack(endian + "I", 0)
    buf += pixels
    path.write_bytes(bytes(buf))


def test_lazy_image_sequence_reads_npy_and_npz(tmp_path: Path) -> None:
    npy_data = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    npy_path = tmp_path / "frame.npy"
    np.save(npy_path, npy_data)
    seq_npy = LazyImageSequence2D((npy_path,), dtype=np.float64)
    out_npy = seq_npy.read(0)
    assert out_npy.dtype == np.float64
    np.testing.assert_allclose(out_npy, npy_data)

    single_npz = tmp_path / "single.npz"
    np.savez(single_npz, frame=npy_data)
    np.testing.assert_allclose(LazyImageSequence2D((single_npz,)).read(0), npy_data)

    multi_npz = tmp_path / "multi.npz"
    second = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
    np.savez(multi_npz, first=npy_data, second=second)
    with pytest.raises(AdapterError) as missing_name:
        LazyImageSequence2D((multi_npz,)).read(0)
    assert missing_name.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
    np.testing.assert_allclose(
        LazyImageSequence2D((multi_npz,), array_name="second").read(0),
        second,
    )


def test_lazy_image_sequence_reads_pillow_scalar_modes(tmp_path: Path) -> None:
    Image = pytest.importorskip("PIL.Image")
    png_8 = np.array([[0, 127, 255], [10, 20, 30]], dtype=np.uint8)
    png_8_path = tmp_path / "l8.png"
    Image.fromarray(png_8, mode="L").save(png_8_path, format="PNG")
    np.testing.assert_array_equal(
        LazyImageSequence2D((png_8_path,), dtype=np.float32).read(0),
        png_8.astype(np.float32),
    )

    png_16 = np.array([[256, 1024, 32768], [4096, 50000, 65535]], dtype=np.uint16)
    png_16_path = tmp_path / "u16.png"
    Image.fromarray(png_16).save(png_16_path, format="PNG")
    np.testing.assert_array_equal(
        LazyImageSequence2D((png_16_path,), dtype=np.float32).read(0),
        png_16.astype(np.float32),
    )

    tiff_16_le = tmp_path / "u16_le.tif"
    tiff_16_be = tmp_path / "u16_be.tif"
    _write_uint16_tiff(tiff_16_le, png_16, endian="<")
    _write_uint16_tiff(tiff_16_be, png_16, endian=">")
    np.testing.assert_array_equal(
        LazyImageSequence2D((tiff_16_le,), dtype=np.float64).read(0),
        png_16.astype(np.float64),
    )
    np.testing.assert_array_equal(
        LazyImageSequence2D((tiff_16_be,), dtype=np.float64).read(0),
        png_16.astype(np.float64),
    )

    float_img = np.array([[-1.25, 0.5], [3.75, 1024.5]], dtype=np.float32)
    tiff_f = tmp_path / "f32.tif"
    Image.fromarray(float_img, mode="F").save(tiff_f, format="TIFF")
    np.testing.assert_allclose(
        LazyImageSequence2D((tiff_f,), dtype=np.float64).read(0),
        float_img.astype(np.float64),
    )

    int_img = np.array([[-100, 200], [300, 100000]], dtype=np.int32)
    tiff_i = tmp_path / "i32.tif"
    Image.fromarray(int_img, mode="I").save(tiff_i, format="TIFF")
    np.testing.assert_array_equal(
        LazyImageSequence2D((tiff_i,), dtype=np.float64).read(0),
        int_img.astype(np.float64),
    )

    bool_img = np.array([[True, False, True], [False, True, False]], dtype=np.bool_)
    png_1 = tmp_path / "b1.png"
    Image.fromarray(bool_img).save(png_1, format="PNG")
    np.testing.assert_array_equal(
        LazyImageSequence2D((png_1,), dtype=np.float32).read(0),
        bool_img.astype(np.float32),
    )


def test_lazy_image_sequence_rejects_multichannel_paletted_and_multipage(
    tmp_path: Path,
) -> None:
    Image = pytest.importorskip("PIL.Image")
    rgb_path = tmp_path / "rgb.png"
    Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8), mode="RGB").save(
        rgb_path, format="PNG"
    )
    with pytest.raises(AdapterError) as rgb_err:
        LazyImageSequence2D((rgb_path,)).read(0)
    assert rgb_err.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC

    pal_path = tmp_path / "paletted.png"
    pal_img = Image.fromarray(np.zeros((4, 4), dtype=np.uint8), mode="P")
    pal_img.putpalette(list(range(256)) * 3)
    pal_img.save(pal_path, format="PNG")
    with pytest.raises(AdapterError) as pal_err:
        LazyImageSequence2D((pal_path,)).read(0)
    assert pal_err.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC

    multipage_path = tmp_path / "stack.tif"
    f0 = Image.fromarray(np.ones((4, 4), dtype=np.uint8), mode="L")
    f1 = Image.fromarray(np.full((4, 4), 2, dtype=np.uint8), mode="L")
    f0.save(multipage_path, format="TIFF", save_all=True, append_images=[f1])
    with pytest.raises(AdapterError) as multi_err:
        LazyImageSequence2D((multipage_path,)).read(0)
    assert multi_err.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC


def test_lazy_image_sequence_requires_explicit_transparency_policy(
    tmp_path: Path,
) -> None:
    Image = pytest.importorskip("PIL.Image")
    path = tmp_path / "transparent.png"
    Image.fromarray(np.asarray(((0, 5), (5, 0)), dtype=np.uint8)).save(
        path, transparency=0
    )
    with pytest.raises(AdapterError, match="transparency") as error:
        LazyImageSequence2D((path,)).read(0)
    assert error.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC


def test_lazy_image_sequence_enforces_decoded_limit_and_pair(tmp_path: Path) -> None:
    Image = pytest.importorskip("PIL.Image")

    frame0 = np.arange(16, dtype=np.uint16).reshape((4, 4)) * np.uint16(100)
    frame1 = frame0 + np.uint16(50)
    p0 = tmp_path / "f0.png"
    p1 = tmp_path / "f1.png"
    Image.fromarray(frame0).save(p0, format="PNG")
    Image.fromarray(frame1).save(p1, format="PNG")

    # 4 * 4 * 2 bytes = 32 bytes; cap at 16 bytes to trigger pre-decode refusal.
    with pytest.raises(AdapterError) as limit_err:
        LazyImageSequence2D((p0,), maximum_decoded_bytes=16).read(0)
    assert limit_err.value.status == AdapterStatus.INCONSISTENT_SOURCE
    with pytest.raises(AdapterError, match="maximum_decoded_bytes"):
        LazyImageSequence2D((p0,), dtype=np.float64, maximum_decoded_bytes=64).read(0)

    seq = LazyImageSequence2D((p0, p1), times=(0.0, 0.25), dtype=np.float32)
    pair, report = seq.pair(0, 1)
    assert pair.delta_t == pytest.approx(0.25)
    np.testing.assert_allclose(np.asarray(pair.first), frame0.astype(np.float32))
    np.testing.assert_allclose(np.asarray(pair.second), frame1.astype(np.float32))
    assert report.status == AdapterStatus.DECLARED_LOSS


def test_lazy_image_sequence_keeps_masked_pixels_and_refuses_numeric_overflow(
    tmp_path: Path,
) -> None:
    first_path, second_path = tmp_path / "first.npy", tmp_path / "second.npy"
    np.save(first_path, np.asarray(((np.nan, 2.0), (3.0, 4.0))))
    np.save(second_path, np.asarray(((1.0, 1.0e40), (3.0, 4.0))))
    sequence = LazyImageSequence2D(
        (first_path, second_path),
        dtype=np.dtype(">f4"),
        mask_loader=lambda path: (
            ((False, True), (True, True))
            if path == first_path
            else ((True, False), (True, True))
        ),
    )
    pair, _ = sequence.pair(0, 1)
    np.testing.assert_array_equal(pair.first_mask, ((False, True), (True, True)))
    np.testing.assert_array_equal(pair.second_mask, ((True, False), (True, True)))
    assert np.isnan(np.asarray(pair.first)[0, 0])
    assert np.asarray(pair.second)[1, 1] == pytest.approx(4.0)
    with pytest.raises(AdapterError, match="finite"):
        sequence.read(1)


def test_lazy_image_sequence_reports_missing_pillow(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import phydrax.velocimetry.io._images as images_mod

    image_path = tmp_path / "frame.png"
    image_path.write_bytes(b"\x89PNG\r\n\x1a\n")
    seq = LazyImageSequence2D((image_path,), dtype=np.float32)

    original = importlib.util.find_spec
    monkeypatch.setattr(
        images_mod.importlib.util,
        "find_spec",
        lambda name: None if name == "PIL" else original(name),
    )
    with pytest.raises(AdapterError, match=r"phydrax\[imaging\]") as missing_err:
        seq.read(0)
    assert missing_err.value.status == AdapterStatus.OPTIONAL_DEPENDENCY_UNAVAILABLE
