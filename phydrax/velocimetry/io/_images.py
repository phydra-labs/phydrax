#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import importlib
import importlib.util
import io
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import equinox as eqx
import numpy as np

from ..._external_resource import read_bounded_resource, ResourceLimits
from ..._fingerprint import canonical_fingerprint
from ..._numpy_resource import decode_npy_resource, decode_npz_resource, NumpyFormatLimits
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...imaging import ImagePlaneSupport
from ...interchange import AdapterError, AdapterLoss, AdapterReport, AdapterStatus
from ..imaging import ImagePair2D


ImageLoader = Callable[[Path], Any]


class LazyImageSequence2D(StrictModule, NonTrainableState):
    """Host-side image paths materialized only when a frame or pair is requested."""

    geometry: ImagePlaneSupport | None
    paths: tuple[Path, ...] = eqx.field(static=True)
    times: tuple[float, ...] = eqx.field(static=True)
    loader: ImageLoader | None = eqx.field(static=True)
    mask_loader: ImageLoader | None = eqx.field(static=True)
    array_name: str | None = eqx.field(static=True)
    dtype: np.dtype = eqx.field(static=True)
    source_id: str = eqx.field(static=True)

    maximum_file_bytes: int = eqx.field(static=True)
    maximum_decoded_bytes: int = eqx.field(static=True)

    def __init__(
        self,
        paths: Sequence[str | Path],
        /,
        *,
        times: Sequence[float] | None = None,
        geometry: ImagePlaneSupport | None = None,
        loader: ImageLoader | None = None,
        mask_loader: ImageLoader | None = None,
        array_name: str | None = None,
        dtype: Any = np.float32,
        loader_id: str | None = None,
        source_id: str | None = None,
        maximum_file_bytes: int = 2 * 1024 * 1024 * 1024,
        maximum_decoded_bytes: int = 4 * 1024 * 1024 * 1024,
    ) -> None:
        paths_ = tuple(Path(path) for path in paths)
        if not paths_:
            raise ValueError("Lazy image sequences require at least one path.")
        times_ = (
            tuple(float(index) for index in range(len(paths_)))
            if times is None
            else tuple(float(value) for value in times)
        )
        if len(times_) != len(paths_) or not np.all(np.isfinite(times_)):
            raise ValueError("times must contain one finite value per image path.")
        if any(right <= left for left, right in zip(times_[:-1], times_[1:])):
            raise ValueError("Lazy image times must be strictly increasing.")
        if geometry is not None and not isinstance(geometry, ImagePlaneSupport):
            raise TypeError("geometry must be ImagePlaneSupport or None.")
        dtype_ = np.dtype(dtype)
        if not np.issubdtype(dtype_, np.floating):
            raise TypeError("Lazy image materialization requires a real floating dtype.")
        if loader is not None and (loader_id is None or not str(loader_id).strip()):
            raise ValueError("Custom image loaders require a stable loader_id.")
        array_name_ = None if array_name is None else str(array_name).strip()
        if array_name is not None and not array_name_:
            raise ValueError("array_name must be non-empty or None.")
        maximum_file = int(maximum_file_bytes)
        maximum_decoded = int(maximum_decoded_bytes)
        if maximum_file <= 0 or maximum_decoded <= 0:
            raise ValueError("Image byte limits must be positive.")
        identifier = (
            canonical_fingerprint(
                {
                    "kind": "lazy-image-sequence-2d",
                    "paths": [str(path) for path in paths_],
                    "times": list(times_),
                    "geometry_id": None if geometry is None else geometry.geometry_id,
                    "loader_id": "native" if loader is None else str(loader_id),
                    "array_name": array_name_,
                    "dtype": dtype_.str,
                }
            )
            if source_id is None
            else str(source_id).strip()
        )
        if not identifier:
            raise ValueError("source_id must be non-empty.")
        self.geometry = geometry
        self.paths = paths_
        self.times = times_
        self.loader = loader
        self.mask_loader = mask_loader
        self.array_name = array_name_
        self.dtype = dtype_
        self.source_id = identifier
        self.maximum_file_bytes = maximum_file
        self.maximum_decoded_bytes = maximum_decoded

    def read(self, index: int, /) -> np.ndarray:
        """Materialize one scalar image without loading neighboring frames."""
        index_ = int(index)
        if index_ < 0 or index_ >= len(self.paths):
            raise IndexError("Lazy image index is outside sequence capacity.")
        path = self.paths[index_]
        value = (
            _read_native_image(
                path,
                array_name=self.array_name,
                maximum_file_bytes=self.maximum_file_bytes,
                maximum_decoded_bytes=self.maximum_decoded_bytes,
            )
            if self.loader is None
            else self.loader(path)
        )
        image = np.asarray(value)
        if image.ndim != 2:
            raise AdapterError(
                AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
                "Image ingestion requires a scalar two-dimensional image; select "
                "a channel explicitly in a custom loader.",
            )
        if np.iscomplexobj(image) or not np.all(np.isfinite(image)):
            raise AdapterError(
                AdapterStatus.INCONSISTENT_SOURCE,
                "Image values must be finite and real-valued.",
            )
        if self.geometry is not None and tuple(image.shape) != self.geometry.image_shape:
            raise AdapterError(
                AdapterStatus.INCONSISTENT_SOURCE,
                "Image shape does not match the declared ImagePlaneSupport.",
            )
        return image.astype(self.dtype, copy=False)

    def pair(
        self,
        first_index: int,
        second_index: int,
        /,
    ) -> tuple[ImagePair2D, AdapterReport]:
        """Materialize exactly two frames as a native image pair plus conversion report."""
        first_index_ = int(first_index)
        second_index_ = int(second_index)
        if first_index_ >= second_index_:
            raise ValueError("Image pair indices must be strictly increasing.")
        first = self.read(first_index_)
        second = self.read(second_index_)
        if first.shape != second.shape:
            raise AdapterError(
                AdapterStatus.INCONSISTENT_SOURCE,
                "Image pair frames have inconsistent shapes.",
            )
        geometry = (
            ImagePlaneSupport(first.shape) if self.geometry is None else self.geometry
        )
        first_mask = self._read_mask(first_index_, first.shape)
        second_mask = self._read_mask(second_index_, second.shape)
        pair_id = canonical_fingerprint(
            {
                "source_id": self.source_id,
                "indices": [first_index_, second_index_],
                "geometry_id": geometry.geometry_id,
            }
        )
        pair = ImagePair2D(
            first,
            second,
            geometry,
            first_mask=first_mask,
            second_mask=second_mask,
            delta_t=self.times[second_index_] - self.times[first_index_],
            pair_id=pair_id,
            provenance=(self.source_id,),
        )
        loss = AdapterLoss(
            "intensity.dtype",
            "import",
            "transformed",
            f"Source intensities were represented as {self.dtype.str} native floating values.",
            changes_interpretation=False,
        )
        report = AdapterReport(
            AdapterStatus.DECLARED_LOSS,
            "image-files",
            "ImagePair2D",
            source_id=self.source_id,
            target_id=pair.pair_id,
            coordinate_mapping=(
                "array axis 0 -> row_down",
                "array axis 1 -> column_right",
            ),
            preserved_fields=("first", "second", "first_mask", "second_mask", "delta_t"),
            assumptions=("integer samples identify pixel cells",),
            losses=(loss,),
        )
        return pair, report

    def _read_mask(self, index: int, shape: tuple[int, ...], /) -> np.ndarray | None:
        if self.mask_loader is None:
            return None
        mask = np.asarray(self.mask_loader(self.paths[index]), dtype=np.bool_)
        if mask.shape != shape:
            raise AdapterError(
                AdapterStatus.INCONSISTENT_SOURCE,
                "An image support mask has a shape inconsistent with its image.",
            )
        return mask


# Exact-endian NumPy dtypes and materialized bytes per pixel for scalar PIV Pillow modes.
_PILLOW_SCALAR_MODES: dict[str, tuple[np.dtype[Any], np.dtype[Any], int]] = {
    "1": (np.dtype(np.bool_), np.dtype(np.bool_), 1),
    "L": (np.dtype(np.uint8), np.dtype(np.uint8), 1),
    "F": (np.dtype("=f4"), np.dtype(np.float32), 4),
    "I": (np.dtype("=i4"), np.dtype(np.int32), 4),
    "I;16": (np.dtype("<u2"), np.dtype(np.uint16), 2),
    "I;16L": (np.dtype("<u2"), np.dtype(np.uint16), 2),
    "I;16B": (np.dtype(">u2"), np.dtype(np.uint16), 2),
    "I;16N": (np.dtype("=u2"), np.dtype(np.uint16), 2),
    "I;16S": (np.dtype("<i2"), np.dtype(np.int16), 2),
    "I;16BS": (np.dtype(">i2"), np.dtype(np.int16), 2),
}


def _decode_pillow_image(data: bytes, /, *, maximum_decoded_bytes: int) -> np.ndarray:
    if importlib.util.find_spec("PIL") is None:
        raise AdapterError(
            AdapterStatus.OPTIONAL_DEPENDENCY_UNAVAILABLE,
            "Reading non-NumPy image files requires optional dependency 'pillow' "
            "(install the 'phydrax[imaging]' extra).",
        )
    try:
        pil_image = importlib.import_module("PIL.Image")
    except ImportError as error:
        raise AdapterError(
            AdapterStatus.OPTIONAL_DEPENDENCY_UNAVAILABLE,
            "Reading non-NumPy image files requires optional dependency 'pillow' "
            "(install the 'phydrax[imaging]' extra).",
        ) from error
    bomb_error = pil_image.DecompressionBombError
    try:
        with pil_image.open(io.BytesIO(data)) as image:
            n_frames = int(getattr(image, "n_frames", 1))
            if n_frames > 1:
                raise AdapterError(
                    AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
                    "Multi-frame image containers are not supported; supply individual "
                    "scalar frames or a custom loader.",
                )
            mode = str(image.mode)
            mode_spec = _PILLOW_SCALAR_MODES.get(mode)
            if mode_spec is None:
                raise AdapterError(
                    AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
                    f"Image ingestion requires a scalar single-channel image; got Pillow "
                    f"mode {mode!r}. Select a channel explicitly in a custom loader.",
                )
            width, height = int(image.size[0]), int(image.size[1])
            if width < 1 or height < 1:
                raise AdapterError(
                    AdapterStatus.INCONSISTENT_SOURCE,
                    "Image dimensions must be positive.",
                )
            file_dtype, native_dtype, bytes_per_pixel = mode_spec
            expected_bytes = width * height * bytes_per_pixel
            if expected_bytes > maximum_decoded_bytes:
                raise AdapterError(
                    AdapterStatus.INCONSISTENT_SOURCE,
                    "Decoded image exceeds maximum_decoded_bytes.",
                )
            if mode == "1":
                value = np.array(image, dtype=np.bool_, copy=True)
            else:
                raw = image.tobytes()
                if len(raw) != expected_bytes:
                    raise AdapterError(
                        AdapterStatus.INCONSISTENT_SOURCE,
                        "Decoded Pillow buffer length disagrees with image dimensions.",
                    )
                value = (
                    np.frombuffer(raw, dtype=file_dtype)
                    .reshape((height, width))
                    .astype(native_dtype, copy=True)
                )
    except AdapterError:
        raise
    except bomb_error as error:
        raise AdapterError(
            AdapterStatus.INCONSISTENT_SOURCE,
            "Image exceeds Pillow decompression safety limit.",
        ) from error
    except (OSError, SyntaxError, ValueError) as error:
        raise AdapterError(
            AdapterStatus.INCONSISTENT_SOURCE,
            "Image payload could not be decoded by Pillow.",
        ) from error
    if value.nbytes > maximum_decoded_bytes:
        raise AdapterError(
            AdapterStatus.INCONSISTENT_SOURCE,
            "Decoded image exceeds maximum_decoded_bytes.",
        )
    return value


def _read_native_image(
    path: Path,
    /,
    *,
    array_name: str | None,
    maximum_file_bytes: int,
    maximum_decoded_bytes: int,
) -> np.ndarray:
    source = path.expanduser().absolute()
    resource = read_bounded_resource(
        source.name,
        trusted_root=source.parent,
        limits=ResourceLimits(maximum_file_bytes, 64, 100_000_000, 1024, 128),
    )
    suffix = source.suffix.lower()
    numpy_limits = NumpyFormatLimits(
        max_container_bytes=maximum_file_bytes,
        max_aggregate_bytes=maximum_decoded_bytes,
        max_array_bytes=maximum_decoded_bytes,
        max_arrays=1024,
        max_rank=8,
        max_axis_length=100_000_000,
        max_array_elements=maximum_decoded_bytes,
        max_total_elements=maximum_decoded_bytes,
    )
    if suffix == ".npy":
        return decode_npy_resource(resource, limits=numpy_limits).value
    if suffix == ".npz":
        decoded = decode_npz_resource(
            resource,
            limits=numpy_limits,
        ).arrays
        if array_name is None:
            if len(decoded) != 1:
                raise AdapterError(
                    AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
                    "NPZ image sources with multiple arrays require array_name.",
                )
            return next(iter(decoded.values()))
        if array_name not in decoded:
            raise AdapterError(
                AdapterStatus.INCONSISTENT_SOURCE,
                f"NPZ image source does not contain array {array_name!r}.",
            )
        return decoded[array_name]
    return _decode_pillow_image(
        resource.data, maximum_decoded_bytes=maximum_decoded_bytes
    )


__all__ = ["ImageLoader", "LazyImageSequence2D"]
