#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Descriptor-owned native CAD resource input and format dispatch."""

from __future__ import annotations

import hashlib
import mmap
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

from .._external_resource import content_source_identity
from .._host_io import open_regular_beneath
from ..typing import checked
from ..units._dimension import LENGTH
from ..units._unit import UnitDefinition
from ._cad import CadImportPolicy, CadImportResult, refuse


@dataclass(frozen=True, slots=True)
class CadResource:
    """One parser input backed by caller bytes or a held read-only file mapping."""

    data: bytes | mmap.mmap
    digest: str
    source_path: str | None = None

    def source_identity(self, format_name: str, digest: str | None = None) -> str:
        """Identify source bytes independently of their location."""
        return content_source_identity(
            format_name, self.digest if digest is None else digest
        )


type CadResourceDecoder = Callable[[CadResource, CadImportPolicy], CadImportResult]


_MAX_CAD_RESOURCE_DEPTH = 32
_MAX_CAD_RESOURCE_BYTES = 512 * 1024 * 1024


@contextmanager
def _mapped_resource(
    path: str | os.PathLike[str],
    trusted_root: str | os.PathLike[str],
    /,
    *,
    maximum_depth: int = _MAX_CAD_RESOURCE_DEPTH,
    maximum_bytes: int = _MAX_CAD_RESOURCE_BYTES,
) -> Iterator[CadResource]:
    if maximum_depth <= 0:
        raise ValueError("maximum_depth must be positive.")
    if maximum_bytes <= 0:
        raise ValueError("maximum_bytes must be positive.")
    with open_regular_beneath(
        path,
        trusted_root=trusted_root,
        maximum_depth=maximum_depth,
    ) as opened:
        if opened.file_status.st_size > maximum_bytes:
            raise OverflowError(
                f"CAD resource exceeds the configured {maximum_bytes}-byte size limit."
            )
        with opened.duplicate_stream() as stream:
            hasher = hashlib.sha256()
            chunks: list[bytes] = []
            total = 0
            while chunk := stream.read(1024 * 1024):
                total += len(chunk)
                if total > maximum_bytes:
                    raise OverflowError(
                        f"CAD resource exceeds the configured {maximum_bytes}-byte size limit."
                    )
                hasher.update(chunk)
                chunks.append(chunk)
            digest = hasher.hexdigest()
            payload = b"".join(chunks)
        # Verify stability before yielding caller-owned bytes so concurrent
        # file truncation cannot trigger SIGBUS on a live file mapping.
        opened.verify_stable()
        yield CadResource(payload, digest, os.fspath(path))
        opened.verify_stable()


@checked
def decode_cad_bytes(
    data: bytes,
    policy: CadImportPolicy,
    /,
    *,
    decoder: CadResourceDecoder,
    source_path: str | None = None,
) -> CadImportResult:
    """Decode caller-owned bytes with the native CAD codec."""
    if not isinstance(data, bytes):
        raise TypeError("CAD input must be bytes.")
    resource = CadResource(data, hashlib.sha256(data).hexdigest(), source_path)
    return decoder(resource, policy)


@checked
def read_cad_file(
    path: str | os.PathLike[str],
    policy: CadImportPolicy,
    /,
    *,
    decoder: CadResourceDecoder,
    trusted_root: str | os.PathLike[str],
) -> CadImportResult:
    """Decode one indexed file while its confined source descriptor remains held."""
    with _mapped_resource(path, trusted_root) as resource:
        return decoder(resource, policy)


@checked
def read_cad(
    path: str | os.PathLike[str],
    policy: CadImportPolicy,
    /,
    *,
    trusted_root: str | os.PathLike[str],
    source_length_unit: UnitDefinition | None = None,
) -> CadImportResult:
    """Read STEP, IGES, or OCCT BRep text through its native codec.

    BRep text requires an explicit length unit; embedded STEP and IGES units
    cannot be overridden.
    The format-prefixed source identity is derived from the source bytes'
    SHA-256 digest. The read path is retained only as result provenance.
    """
    if source_length_unit is not None and source_length_unit.dimension != LENGTH:
        raise ValueError(
            f"source_length_unit.dimension must be length; got {source_length_unit.dimension!r}"
        )
    suffix = Path(path).suffix.lower()
    match suffix:
        case ".step" | ".stp":
            format_name = "step"
        case ".iges" | ".igs":
            format_name = "iges"
        case ".brep" | ".brp":
            format_name = "cad_brep_text"
        case _:
            raise refuse(
                "unsupported-entity",
                suffix or "file",
                "Native CAD dispatch supports .step/.stp, .iges/.igs and .brep/.brp.",
            )
    if format_name != "cad_brep_text" and source_length_unit is not None:
        raise refuse(
            "units",
            format_name.upper(),
            f"{format_name.upper()} embedded units cannot be overridden.",
        )
    if format_name == "cad_brep_text" and source_length_unit is None:
        raise refuse("units", "OCCT BRep text", "BRep text requires source_length_unit.")
    codec = import_module(f"._{format_name}", __package__)
    if format_name == "cad_brep_text":
        return codec.read_brep_text(
            path,
            policy,
            trusted_root=trusted_root,
            source_length_unit=source_length_unit,
        )
    if format_name == "step":
        return codec.read_step(path, policy, trusted_root=trusted_root)
    return codec.read_iges(path, policy, trusted_root=trusted_root)


__all__ = [
    "CadResource",
    "CadResourceDecoder",
    "decode_cad_bytes",
    "read_cad_file",
    "read_cad",
]
