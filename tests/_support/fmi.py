#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Real FMI2 Co-Simulation specimens compiled from original Phydrax C sources.

The specimen sources live in `tests/interchange/data`. An unsupported host
platform or missing C compiler skips the caller: that is inconclusive evidence,
never a pass.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from phydrax.interchange.fmi._ctypes_loader import fmi_host_platform


SPECIMENS = Path(__file__).resolve().parents[1] / "interchange" / "data"


def require_fmu_toolchain() -> str:
    """Return the C compiler, or skip when a real FMU cannot be built and loaded."""
    if sys.platform not in ("darwin", "linux"):
        pytest.skip("inconclusive: specimen compilation supports POSIX macOS/Linux")
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip(
            "inconclusive: requires a native C compiler for the real FMU specimen"
        )
    return compiler


def compile_specimen(root: Path, stem: str, /) -> Path:
    """Compile `<stem>.c` into a host shared library named by its model identifier."""
    compiler = require_fmu_toolchain()
    extension = ".dylib" if sys.platform == "darwin" else ".so"
    library = root / (stem + extension)
    subprocess.run(
        [
            compiler,
            "-dynamiclib" if sys.platform == "darwin" else "-shared",
            "-fPIC",
            "-O2",
            str(SPECIMENS / f"{stem}.c"),
            "-o",
            str(library),
            "-lm",
        ],
        check=True,
        timeout=30,
        capture_output=True,
    )
    return library


def package_fmu(
    root: Path,
    library: Path,
    description: str,
    name: str,
    /,
    *,
    platform: str | None = None,
) -> tuple[Path, str]:
    """Package one compiled library with its model description; return path and pin."""
    target_platform = fmi_host_platform() if platform is None else platform
    archive = root / name
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as output:
        output.writestr("modelDescription.xml", description)
        output.write(library, f"binaries/{target_platform}/{library.name}")
    return archive, hashlib.sha256(archive.read_bytes()).hexdigest()


def description_only(root: Path, description: str, name: str, /) -> tuple[Path, str]:
    """Archive a model description without binaries for inspection-only checks."""
    archive = root / name
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as output:
        output.writestr("modelDescription.xml", description)
    return archive, hashlib.sha256(archive.read_bytes()).hexdigest()
