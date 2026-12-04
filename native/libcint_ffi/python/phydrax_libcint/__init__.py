#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Location of the packaged Phydrax libcint FFI shared library."""

from __future__ import annotations

import sys
from pathlib import Path


def _library_name() -> str:
    match sys.platform:
        case "darwin":
            return "libphydrax_libcint.dylib"
        case "win32":
            return "phydrax_libcint.dll"
        case _:
            return "libphydrax_libcint.so"


def library_path() -> Path:
    """Return the absolute path of the installed ``phydrax_libcint`` library."""

    path = Path(__file__).resolve().parent / _library_name()
    if not path.is_file():
        raise FileNotFoundError(f"phydrax_libcint library is missing at {path}.")
    return path


__all__ = ["library_path"]
