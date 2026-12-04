#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit contracts for the native phydrax-compute loader, BLAS table, and CPU XLA FFI."""

from __future__ import annotations

import ctypes
import importlib.metadata
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._compute import (
    _runtime,
    compute_available,
    compute_identity,
    ComputeError,
    ComputeStatus,
    ComputeUnavailableError,
    load_compute,
    parallel_for,
    register_cpu_ffi_targets,
    register_signatures,
)
from phydrax._config_environment import LIBRARY_ENVIRONMENT
from phydrax._config_state import library_input


def test_compute_library_setting_and_environment_key() -> None:
    assert LIBRARY_ENVIRONMENT["compute"] == "PHYDRAX_COMPUTE_LIBRARY"


def test_compute_missing_library_reports_unavailable_cleanly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    missing = tmp_path / "missing_libphydrax_compute.dylib"
    monkeypatch.setenv("PHYDRAX_COMPUTE_LIBRARY", str(missing))
    _runtime._resolve.cache_clear()
    try:
        assert library_input("compute") == str(missing)
        assert not compute_available()
        with pytest.raises(ComputeUnavailableError, match="missing compute library"):
            load_compute()
    finally:
        _runtime._resolve.cache_clear()


def test_compute_register_signatures_rejects_conflicting_redefinition() -> None:
    name = "phx_compute_test_conflict_sentinel"
    register_signatures({name: (ctypes.c_int32, ())})
    try:
        register_signatures({name: (ctypes.c_int32, ())})
        with pytest.raises(ValueError, match="Conflicting compute C ABI signature"):
            register_signatures({name: (ctypes.c_int64, ())})
    finally:
        _runtime._SIGNATURES.pop(name, None)


def test_compute_raise_for_call_maps_status_contracts() -> None:
    _runtime._raise_for_call(int(ComputeStatus.OK), "op")
    with pytest.raises(ValueError, match="inputs must be finite"):
        _runtime._raise_for_call(int(ComputeStatus.NONFINITE_INPUT), "op")
    with pytest.raises(OverflowError, match="index representation"):
        _runtime._raise_for_call(int(ComputeStatus.INDEX_RANGE_ERROR), "op")
    with pytest.raises(ComputeError) as exc_info:
        _runtime._raise_for_call(int(ComputeStatus.CAPACITY_EXCEEDED), "op")
    assert exc_info.value.status is ComputeStatus.CAPACITY_EXCEEDED
    with pytest.raises(ComputeError) as timeout_info:
        _runtime._raise_for_call(int(ComputeStatus.TIMEOUT), "op")
    assert timeout_info.value.status is ComputeStatus.TIMEOUT


@pytest.mark.compute_native
def test_compute_live_identity_blas_parallel_and_cpu_ffi() -> None:
    if not compute_available():
        pytest.skip("phydrax-compute native library is not available")
    library = load_compute()
    expected_version = importlib.metadata.version("phydrax")
    assert library.version == expected_version
    assert len(library.build_hash) == 64
    assert library.blas_registered is True
    assert compute_identity() == f"phydrax-compute {library.version} {library.build_hash}"

    seen: list[tuple[int, int]] = []
    status = parallel_for(
        17,
        lambda begin, end, _chunk: (seen.append((begin, end)), ComputeStatus.OK)[1],
        chunk_size=5,
        parallelism=2,
    )
    assert status is ComputeStatus.OK
    covered = sorted(idx for begin, end in seen for idx in range(begin, end))
    assert covered == list(range(17))

    if library.has_xla_ffi:
        targets = register_cpu_ffi_targets()
        assert "phydrax_cpu_compute_ping_f64" in targets
        probe = jnp.asarray([1.25, -2.5, 4.0], dtype=jnp.float64)
        ping = jax.jit(
            jax.ffi.ffi_call(
                "phydrax_cpu_compute_ping_f64",
                jax.ShapeDtypeStruct(probe.shape, probe.dtype),
            )
        )
        np.testing.assert_array_equal(np.asarray(ping(probe)), np.asarray(probe) + 1.0)
