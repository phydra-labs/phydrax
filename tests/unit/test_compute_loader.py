#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit contracts for the native phydrax-compute loader, BLAS table, and CPU XLA FFI."""

from __future__ import annotations

import ctypes
import importlib.metadata
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax._compute as compute_pkg
from phydrax._compute import (
    _runtime,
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
from phydrax._compute._csr import shortest_path_field, spatial_query_pairs
from phydrax._compute._quantum_domain import phonon_rta_scatter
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


class _EmptyCDLL(ctypes.CDLL):
    def __init__(self) -> None:
        pass

    def __getitem__(self, name_or_ordinal: str | int) -> Any:
        raise AttributeError(str(name_or_ordinal))


def _fake_compute_library(functions: dict[str, Any] | None = None) -> ComputeLibrary:
    return ComputeLibrary(
        _EmptyCDLL(),
        {} if functions is None else functions,
        Path("/virtual/libphydrax_compute.so"),
        "0.2.2",
        "0" * 64,
        has_xla_ffi=False,
        blas_registered=True,
        ffi_handlers=(),
    )


def test_compute_library_getitem_missing_symbol_and_unknown_key() -> None:
    library = _fake_compute_library()
    with pytest.raises(KeyError, match="phx_compute_unregistered_symbol"):
        _ = library["phx_compute_unregistered_symbol"]

    missing_symbol = "phx_compute_test_missing_symbol_sentinel"
    register_signatures({missing_symbol: (ctypes.c_int32, ())})
    try:
        with pytest.raises(
            ComputeUnavailableError,
            match=f"lacks C ABI symbol '{missing_symbol}'",
        ):
            _ = library[missing_symbol]
    finally:
        _runtime._SIGNATURES.pop(missing_symbol, None)


def test_parallel_for_rejects_invalid_arguments_before_loading() -> None:
    def noop(_begin: int, _end: int, _chunk: int) -> ComputeStatus:
        return ComputeStatus.OK

    with pytest.raises(TypeError, match="body must be callable"):
        parallel_for(4, "not-callable")  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="count must be an integer"):
        parallel_for(True, noop)
    with pytest.raises(ValueError, match="count must be nonnegative"):
        parallel_for(-1, noop)
    with pytest.raises(TypeError, match="chunk_size must be an integer"):
        parallel_for(4, noop, chunk_size=True)
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        parallel_for(4, noop, chunk_size=0)
    with pytest.raises(ValueError, match="chunk_size must be nonnegative"):
        parallel_for(4, noop, chunk_size=-2)
    with pytest.raises(TypeError, match="parallelism must be an integer"):
        parallel_for(4, noop, parallelism=False)
    with pytest.raises(ValueError, match="parallelism must be positive"):
        parallel_for(4, noop, parallelism=0)
    with pytest.raises(ValueError, match="parallelism must be positive"):
        parallel_for(4, noop, parallelism=-3)
    with pytest.raises(OverflowError, match="parallelism exceeds the native int32 range"):
        parallel_for(4, noop, parallelism=2**31)


def test_parallel_for_propagates_callback_errors_and_non_ok_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_parallel_for(
        count: int,
        chunk_size: int,
        _workers: int,
        callback: Any,
        _context: object,
    ) -> int:
        status = int(ComputeStatus.OK)
        chunk_index = 0
        for begin in range(0, count, chunk_size):
            end = min(begin + chunk_size, count)
            chunk_status = int(callback(None, begin, end, chunk_index))
            if status == int(ComputeStatus.OK) and chunk_status != int(ComputeStatus.OK):
                status = chunk_status
            chunk_index += 1
        return status

    fake_lib = _fake_compute_library({"phx_compute_parallel_for": fake_parallel_for})
    monkeypatch.setattr(compute_pkg, "load_compute", lambda: fake_lib)

    # Returning None is treated as ComputeStatus.OK.
    assert parallel_for(10, lambda _b, _e, _c: None, chunk_size=4, parallelism=2) is (
        ComputeStatus.OK
    )

    # Returning a non-OK ComputeStatus propagates that exact status.
    status = parallel_for(
        10,
        lambda _b, _e, chunk: ComputeStatus.TIMEOUT if chunk == 1 else ComputeStatus.OK,
        chunk_size=4,
        parallelism=2,
    )
    assert status is ComputeStatus.TIMEOUT

    # Callback exceptions are captured and the lowest chunk_index exception is re-raised.
    def failing_body(_begin: int, _end: int, chunk: int) -> ComputeStatus:
        if chunk == 1:
            raise RuntimeError("chunk-1-failed")
        if chunk == 2:
            raise ValueError("chunk-2-failed")
        return ComputeStatus.OK

    with pytest.raises(RuntimeError, match="chunk-1-failed"):
        parallel_for(12, failing_body, chunk_size=4, parallelism=2)

    # Returning a bool or non-status type raises TypeError.
    with pytest.raises(
        TypeError, match="parallel callback must return None or a compute status"
    ):
        parallel_for(4, lambda _b, _e, _c: True, chunk_size=4, parallelism=1)
    with pytest.raises(
        TypeError, match="parallel callback must return None or a compute status"
    ):
        parallel_for(
            4,
            lambda _b, _e, _c: "bad",  # ty: ignore[invalid-argument-type]
            chunk_size=4,
            parallelism=1,
        )


def test_graph_bindings_reject_inconsistent_buffer_shapes() -> None:
    costs = np.asarray([1.0, 2.0])
    endpoints = np.asarray([0, 1], dtype=np.int32)
    valid = np.ones(2, dtype=np.bool_)
    with pytest.raises(ValueError, match="edge endpoints"):
        shortest_path_field(2, costs, endpoints, costs, endpoints, endpoints[:1], valid)
    with pytest.raises(ValueError, match="Sources and offsets"):
        shortest_path_field(2, costs, endpoints, costs[:1], endpoints, endpoints, valid)

    source = np.zeros((2, 3))
    target = np.zeros((1, 3))
    options = {"same_points": False, "include_self": True}
    with pytest.raises(ValueError, match="coordinate width"):
        spatial_query_pairs(
            source, target[:, :2], periodic_box=None, radius=None, k=1, **options
        )
    with pytest.raises(ValueError, match="Periodic box"):
        spatial_query_pairs(
            source, target, periodic_box=np.ones(2), radius=None, k=1, **options
        )


@pytest.mark.compute_native
@pytest.mark.parametrize("width", [4e-309, 1e308])
def test_compute_phonon_resonance_at_extreme_broadening(width: float) -> None:
    if not compute_available():
        pytest.skip("phydrax-compute native library is not available")
    vertices = np.zeros((1, 2, 1, 2, 2), dtype=np.complex128)
    vertices[0, 1, 0, 0, 0] = 0.5
    out = phonon_rta_scatter(
        np.asarray([1], dtype=np.int32),
        np.asarray([[0]], dtype=np.int32),
        np.asarray([1.0]),
        np.asarray([[1.0, 2.0]]),
        vertices,
        np.zeros_like(vertices),
        beta_hbar=1.0,
        broadening=width,
    )
    # Only the decay 2 -> 1 + 1 contributes: Gaussian evaluated at zero mismatch.
    expected = (0.125 * (2.0 / np.expm1(1.0) + 1.0) / np.sqrt(2.0 * np.pi)) / width
    assert out.decay_rates[0, 1] > 0.0
    np.testing.assert_allclose(out.decay_rates, [[0.0, expected]], rtol=1e-13, atol=0.0)
    np.testing.assert_array_equal(out.coalescence_rates, 0.0)


@pytest.mark.compute_native
def test_compute_live_identity_blas_and_parallel_for() -> None:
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

    # Non-OK status and callback exceptions propagate through the live worker pool.
    non_ok = parallel_for(
        12,
        lambda _b, _e, chunk: ComputeStatus.TIMEOUT if chunk == 1 else ComputeStatus.OK,
        chunk_size=4,
        parallelism=2,
    )
    assert non_ok is ComputeStatus.TIMEOUT

    def live_boom(_begin: int, _end: int, chunk: int) -> ComputeStatus:
        if chunk == 1:
            raise RuntimeError("live-parallel-for-boom")
        return ComputeStatus.OK

    with pytest.raises(RuntimeError, match="live-parallel-for-boom"):
        parallel_for(12, live_boom, chunk_size=4, parallelism=2)


@pytest.mark.compute_native
def test_compute_live_cpu_xla_ffi_ping() -> None:
    if not compute_available():
        pytest.skip("phydrax-compute native library is not available")
    library = load_compute()
    if not library.has_xla_ffi:
        pytest.skip(
            "phydrax-compute was built with PHX_COMPUTE_ENABLE_XLA_FFI=OFF; "
            "CPU XLA FFI ping target is unavailable"
        )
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
