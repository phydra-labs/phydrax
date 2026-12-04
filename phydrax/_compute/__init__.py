#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Host binding and CPU XLA FFI registration for the unified Phydrax compute library.

The optional ``phydrax-compute`` distribution ships a C++20 shared library with
a plain C ABI (``native/compute/include/phx_compute_base.h``) and typed CPU XLA
FFI handlers.  On load, the runtime verifies the exact Phydrax release and
deterministic IEEE-754 binary64 arithmetic, extracts SciPy's portable LP64
Cython BLAS/LAPACK entry points into ``phx_blas_table``, and exposes idempotent
CPU XLA FFI target registration via :func:`register_cpu_ffi_targets`.

Library lookup order: the native ``ProviderConfig.library_paths`` override,
then ``PHYDRAX_COMPUTE_LIBRARY``, then ``phydrax_compute.library_path()``.
"""

from __future__ import annotations

from ._runtime import (
    compute_available,
    compute_identity,
    ComputeError,
    ComputeLibrary,
    ComputeStatus,
    ComputeUnavailableError,
    load_compute,
    parallel_for,
    register_cpu_ffi_targets,
    register_signatures,
)


__all__ = [
    "ComputeError",
    "ComputeLibrary",
    "ComputeStatus",
    "ComputeUnavailableError",
    "compute_available",
    "compute_identity",
    "load_compute",
    "parallel_for",
    "register_cpu_ffi_targets",
    "register_signatures",
]
