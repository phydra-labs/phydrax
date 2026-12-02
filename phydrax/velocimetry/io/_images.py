#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import importlib
import importlib.util
import io
from collections.abc import Callable, Sequence
from numbers import Integral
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
        dtype_ = np.dtype(dtype).newbyteorder("=")
        if not np.issubdtype(dtype_, np.floating):
            raise TypeError("Lazy image materialization requires a real floating dtype.")
        if loader is not None and (loader_id is None or not str(loader_id).strip()):
            raise ValueError("Custom image loaders require a stable loader_id.")
        array_name_ = None if array_name is None else str(array_name).strip()
        if array_name is not None and not array_name_:
            raise ValueError("array_name must be non-empty or None.")
        for name, value in (
            ("maximum_file_bytes", maximum_file_bytes),
            ("maximum_decoded_bytes", maximum_decoded_bytes),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be positive.")
        maximum_file = int(maximum_file_bytes)
        maximum_decoded = int(maximum_decoded_bytes)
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
        image = self._read_frame(index)
        _require_finite_image(image, None)
        return image

    def _read_frame(self, index: int, /) -> np.ndarray:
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
                target_itemsize=self.dtype.itemsize,
            )
            if self.loader is None
            else self.loader(path)
        )
        image = np.asarray(value)
        if image.ndim != 2 or 0 in image.shape:
            raise AdapterError(
                AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
                "Image ingestion requires a nonempty scalar two-dimensional image; "
                "select a channel explicitly in a custom loader.",
            )
        if image.dtype.kind not in "buif":
            raise AdapterError(
                AdapterStatus.INCONSISTENT_SOURCE,
                "Image values must be real numeric samples.",
            )
        if self.geometry is not None and tuple(image.shape) != self.geometry.image_shape:
            raise AdapterError(
                AdapterStatus.INCONSISTENT_SOURCE,
                "Image shape does not match the declared ImagePlaneSupport.",
            )
        if image.size * self.dtype.itemsize > self.maximum_decoded_bytes:
            raise AdapterError(
                AdapterStatus.INCONSISTENT_SOURCE,
                "Materialized image exceeds maximum_decoded_bytes.",
            )
        with np.errstate(over="ignore", invalid="ignore"):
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
        first = self._read_frame(first_index_)
        second = self._read_frame(second_index_)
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
        _require_finite_image(first, first_mask)
        _require_finite_image(second, second_mask)
        delta_t = self.times[second_index_] - self.times[first_index_]
        if not np.isfinite(delta_t):
            raise AdapterError(
                AdapterStatus.INCONSISTENT_SOURCE,
                "Elapsed image pair time must be finite.",
            )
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
            delta_t=delta_t,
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
        mask = np.asarray(self.mask_loader(self.paths[index]))
        if mask.shape != shape:
            raise AdapterError(
                AdapterStatus.INCONSISTENT_SOURCE,
                "An image support mask has a shape inconsistent with its image.",
            )
        if mask.dtype.kind not in "buif" or not np.all(np.isfinite(mask)):
            raise AdapterError(
                AdapterStatus.INCONSISTENT_SOURCE,
                "Image support masks must contain finite real or boolean values.",
            )
        return mask.astype(np.bool_, copy=False)


def _require_finite_image(image: np.ndarray, valid: np.ndarray | None, /) -> None:
    finite = np.isfinite(image)
    if valid is not None:
        finite |= ~valid
    if not np.all(finite):
        raise AdapterError(
            AdapterStatus.INCONSISTENT_SOURCE,
            "Image values must remain finite at valid pixels after dtype conversion.",
        )


# Pillow exposes scalar modes with an endian-aware NumPy array interface.
_PILLOW_SCALAR_BYTES = {
    "1": 1,
    "L": 1,
    "F": 4,
    "I": 4,
    "I;16": 2,
    "I;16L": 2,
    "I;16B": 2,
    "I;16N": 2,
    "I;16S": 2,
    "I;16BS": 2,
}


def _decode_pillow_image(
    data: bytes, /, *, maximum_decoded_bytes: int, target_itemsize: int
) -> np.ndarray:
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
            if getattr(image, "is_animated", False):
                raise AdapterError(
                    AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
                    "Multi-frame image containers are not supported; supply individual "
                    "scalar frames or a custom loader.",
                )
            mode = str(image.mode)
            bytes_per_pixel = _PILLOW_SCALAR_BYTES.get(mode)
            if bytes_per_pixel is None or "transparency" in image.info:
                raise AdapterError(
                    AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
                    f"mode {mode!r} without embedded transparency. Use a custom "
                    "loader to select channels or resolve transparency explicitly.",
                )
            width, height = int(image.size[0]), int(image.size[1])
            if width < 1 or height < 1:
                raise AdapterError(
                    AdapterStatus.INCONSISTENT_SOURCE,
                    "Image dimensions must be positive.",
                )
            if (
                width * height * max(bytes_per_pixel, target_itemsize)
                > maximum_decoded_bytes
            ):
                raise AdapterError(
                    AdapterStatus.INCONSISTENT_SOURCE,
                    "Decoded image exceeds maximum_decoded_bytes.",
                )
            value = np.asarray(image)
            if value.shape != (height, width) or value.itemsize != bytes_per_pixel:
                raise AdapterError(
                    AdapterStatus.INCONSISTENT_SOURCE,
                    "Decoded Pillow array disagrees with the declared dimensions or mode.",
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
    return value


def _read_native_image(
    path: Path,
    /,
    *,
    array_name: str | None,
    maximum_file_bytes: int,
    maximum_decoded_bytes: int,
    target_itemsize: int,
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
        resource.data,
        maximum_decoded_bytes=maximum_decoded_bytes,
        target_itemsize=target_itemsize,
    )


__all__ = ["ImageLoader", "LazyImageSequence2D"]
