#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax._spectral._nonuniform_fourier import (
    NonuniformFourierPlan,
    NonuniformFourierType,
    NonuniformFourierType3Plan,
    PreparedNonuniformFourier,
    PreparedNonuniformFourierType3,
)
from phydrax.backends import nufft as nufft_backend


class _FakeDeviceArray:
    """Minimal device-array wrapper proving host ndarrays never reach cufinufft."""

    def __init__(self, data: np.ndarray) -> None:
        self._host = np.asarray(data)

    @property
    def dtype(self) -> np.dtype[Any]:
        return self._host.dtype

    @property
    def shape(self) -> tuple[int, ...]:
        return self._host.shape


def _make_fake_cupy() -> ModuleType:
    module = ModuleType("cupy")
    module.__spec__ = ModuleSpec("cupy", None)

    def asarray(value: np.ndarray) -> _FakeDeviceArray:
        return _FakeDeviceArray(np.asarray(value))

    def asnumpy(value: _FakeDeviceArray) -> np.ndarray:
        if not isinstance(value, _FakeDeviceArray):
            raise TypeError(
                f"Expected _FakeDeviceArray in cupy.asnumpy; got {type(value).__name__}."
            )
        return value._host.copy()

    setattr(module, "asarray", asarray)
    setattr(module, "asnumpy", asnumpy)
    return module


def _modes_1d(size: int, modeord: int) -> np.ndarray:
    if modeord == 0:
        return (np.arange(size, dtype=np.int64) - size // 2).astype(np.float64)
    return ((np.arange(size, dtype=np.int64) + size // 2) % size - size // 2).astype(
        np.float64
    )


def _make_fake_nufft_module(
    name: str,
    records: list[dict[str, Any]],
    *,
    require_device_arrays: bool = False,
) -> ModuleType:
    """Create a faithful reference mock matching ``finufft`` / ``cufinufft`` Plan API."""
    module = ModuleType(name)
    module.__spec__ = ModuleSpec(name, None)

    def _unwrap(value: Any, label: str) -> np.ndarray:
        if require_device_arrays:
            if not isinstance(value, _FakeDeviceArray):
                raise TypeError(
                    f"{name} requires device arrays for {label}; got {type(value).__name__}."
                )
            return value._host
        return np.asarray(value)

    class _FakePlan:
        def __init__(
            self,
            nufft_type: int,
            n_modes_or_dim: tuple[int, ...] | int,
            *,
            n_trans: int = 1,
            eps: float = 1e-6,
            isign: int = 1,
            dtype: str = "complex128",
            modeord: int = 0,
        ) -> None:
            if name == "cufinufft" and nufft_type == 3:
                raise NotImplementedError("cufinufft does not support Type 3.")
            self.nufft_type = nufft_type
            self.n_modes_or_dim = n_modes_or_dim
            self.n_trans = n_trans
            self.eps = eps
            self.isign = isign
            self.dtype = np.dtype(dtype)
            self.modeord = modeord
            self.pts: dict[str, np.ndarray] = {}
            records.append(
                {
                    "backend": name,
                    "nufft_type": nufft_type,
                    "n_modes_or_dim": n_modes_or_dim,
                    "n_trans": n_trans,
                    "eps": eps,
                    "isign": isign,
                    "dtype": dtype,
                    "modeord": modeord,
                }
            )

        def setpts(
            self,
            x: Any,
            y: Any | None = None,
            z: Any | None = None,
            s: Any | None = None,
            t: Any | None = None,
            u: Any | None = None,
        ) -> None:
            self.pts = {
                key: np.asarray(_unwrap(val, key), dtype=np.float64)
                for key, val in (
                    ("x", x),
                    ("y", y),
                    ("z", z),
                    ("s", s),
                    ("t", t),
                    ("u", u),
                )
                if val is not None
            }
            records[-1]["setpts_keys"] = tuple(self.pts.keys())

        def execute(self, data: Any) -> Any:
            arr = np.asarray(_unwrap(data, "data"), dtype=self.dtype)
            if self.nufft_type in (1, 2):
                assert isinstance(self.n_modes_or_dim, tuple)
                mode_shape = self.n_modes_or_dim
                dim = len(mode_shape)
                coords = np.stack(
                    [self.pts[axis] for axis in ("x", "y", "z")[:dim]], axis=-1
                )
                grids = np.meshgrid(
                    *(_modes_1d(size, self.modeord) for size in mode_shape),
                    indexing="ij",
                )
                wavevectors = np.stack([g.reshape(-1) for g in grids], axis=-1)
                phase = np.exp(1j * self.isign * (coords @ wavevectors.T))
                if self.nufft_type == 1:
                    if self.n_trans == 1:
                        out = (phase.T @ arr).reshape(mode_shape).astype(self.dtype)
                    else:
                        out = (
                            (arr @ phase)
                            .reshape((self.n_trans, *mode_shape))
                            .astype(self.dtype)
                        )
                elif self.n_trans == 1:
                    out = (phase @ arr.reshape(-1)).astype(self.dtype)
                else:
                    flat = arr.reshape((self.n_trans, -1))
                    out = (flat @ phase.T).astype(self.dtype)
                return _FakeDeviceArray(out) if require_device_arrays else out
            assert isinstance(self.n_modes_or_dim, int)
            dim = self.n_modes_or_dim
            sources = np.stack(
                [self.pts[axis] for axis in ("x", "y", "z")[:dim]], axis=-1
            )
            targets = np.stack(
                [self.pts[axis] for axis in ("s", "t", "u")[:dim]], axis=-1
            )
            phase = np.exp(1j * self.isign * (targets @ sources.T))
            if self.n_trans == 1:
                out = (phase @ arr).astype(self.dtype)
            else:
                out = (arr @ phase.T).astype(self.dtype)
            return _FakeDeviceArray(out) if require_device_arrays else out

    setattr(module, "Plan", _FakePlan)
    return module


def test_nufft_capabilities_and_lazy_availability() -> None:
    cpu_avail = phx.backends.nufft_availability()
    gpu_avail = phx.backends.cufinufft_availability()
    cpu_backend = phx.backends.FINUFFTBackend()
    gpu_backend = phx.backends.CuFINUFFTBackend()

    assert cpu_backend.name == "finufft"
    assert cpu_backend.capabilities == phx.backends.NUFFT_CAPABILITIES
    assert cpu_avail.capabilities.host_only
    assert cpu_avail.capabilities.supports("spectral.nufft.type1")
    assert cpu_avail.capabilities.supports("spectral.nufft.type2")
    assert cpu_avail.capabilities.supports("spectral.nufft.type3")
    assert cpu_avail.requirement == "install phydrax[nufft]"

    assert gpu_backend.name == "cufinufft"
    assert gpu_backend.capabilities == phx.backends.CUFINUFFT_CAPABILITIES
    assert not gpu_avail.capabilities.host_only
    assert gpu_avail.capabilities.execution == "device"
    assert gpu_avail.capabilities.distribution.platforms == ("cuda",)
    assert gpu_avail.capabilities.supports("spectral.nufft.type1")
    assert gpu_avail.capabilities.supports("spectral.nufft.type2")
    assert not gpu_avail.capabilities.supports("spectral.nufft.type3")


def test_cufinufft_availability_requires_cupy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probed_gpu = phx.backends.BackendAvailability(
        capabilities=phx.backends.CUFINUFFT_CAPABILITIES,
        available=True,
        requirement="install phydrax[nufft] with cufinufft and cupy on a CUDA JAX runtime",
        reason="provider module imported successfully",
        versions=(("cufinufft", "2.3.0-mock"),),
    )
    monkeypatch.setattr(
        nufft_backend, "probe_backend", lambda *args, **kwargs: probed_gpu
    )
    monkeypatch.delitem(sys.modules, "cupy", raising=False)
    real_find_spec = importlib.util.find_spec

    def _no_cupy_find_spec(name: str, package: str | None = None) -> ModuleSpec | None:
        if name == "cupy":
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _no_cupy_find_spec)

    availability = phx.backends.cufinufft_availability()
    assert not availability.available
    assert availability.reason == "required module 'cupy' is not installed"


def test_missing_nufft_raises_backend_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cpu_unavail = phx.backends.BackendAvailability(
        capabilities=phx.backends.NUFFT_CAPABILITIES,
        available=False,
        requirement="install phydrax[nufft]",
        reason="required module 'finufft' is not installed",
    )
    gpu_unavail = phx.backends.BackendAvailability(
        capabilities=phx.backends.CUFINUFFT_CAPABILITIES,
        available=False,
        requirement="install phydrax[nufft] with cufinufft and cupy on a CUDA JAX runtime",
        reason="required module 'cufinufft' is not installed",
    )
    monkeypatch.setattr(nufft_backend, "nufft_availability", lambda: cpu_unavail)
    monkeypatch.setattr(nufft_backend, "cufinufft_availability", lambda: gpu_unavail)

    with pytest.raises(phx.backends.BackendUnavailableError, match="finufft"):
        phx.backends.require_finufft("spectral.nufft.type1")
    with pytest.raises(phx.backends.BackendUnavailableError, match="cufinufft"):
        phx.backends.require_cufinufft("spectral.nufft.type2")

    empty_pts = np.zeros((0, 2), dtype=np.float64)
    empty_strengths = np.zeros((0,), dtype=np.complex128)
    empty_coeffs = np.zeros((4, 4, 0), dtype=np.complex128)
    with pytest.raises(phx.backends.BackendUnavailableError, match="finufft"):
        nufft_backend.execute_nufft_type1(
            empty_pts,
            empty_strengths,
            mode_shape=(4, 4),
            sign=1,
            centered=True,
            tolerance=1e-6,
        )
    with pytest.raises(phx.backends.BackendUnavailableError, match="finufft"):
        nufft_backend.execute_nufft_type2(
            empty_pts,
            empty_coeffs,
            mode_shape=(4, 4),
            sign=-1,
            centered=True,
            tolerance=1e-6,
        )
    with pytest.raises(phx.backends.BackendUnavailableError, match="finufft"):
        nufft_backend.execute_nufft_type3(
            empty_pts,
            empty_strengths,
            empty_pts,
            sign=1,
            tolerance=1e-6,
        )


def test_cufinufft_refuses_type3_and_missing_cupy_never_passes_host_arrays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records: list[dict[str, Any]] = []
    fake_cpu = _make_fake_nufft_module("finufft", records)
    fake_gpu = _make_fake_nufft_module("cufinufft", records, require_device_arrays=True)
    fake_cupy = _make_fake_cupy()
    monkeypatch.setitem(sys.modules, "finufft", fake_cpu)
    monkeypatch.setitem(sys.modules, "cufinufft", fake_gpu)
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)
    cpu_avail = phx.backends.BackendAvailability(
        capabilities=phx.backends.NUFFT_CAPABILITIES,
        available=True,
        requirement="install phydrax[nufft]",
        reason="mocked finufft",
        versions=(("finufft", "2.3.0-mock"),),
    )
    gpu_avail = phx.backends.BackendAvailability(
        capabilities=phx.backends.CUFINUFFT_CAPABILITIES,
        available=True,
        requirement="install phydrax[nufft] with cufinufft and cupy on a CUDA JAX runtime",
        reason="mocked cufinufft",
        versions=(("cufinufft", "2.3.0-mock"), ("cupy", "13.0.0-mock")),
    )
    monkeypatch.setattr(nufft_backend, "nufft_availability", lambda: cpu_avail)
    monkeypatch.setattr(nufft_backend, "cufinufft_availability", lambda: gpu_avail)

    with pytest.raises(phx.backends.BackendUnavailableError, match="type3"):
        phx.backends.require_cufinufft("spectral.nufft.type3")

    resolved_mod, resolved_gpu = nufft_backend.resolve_nufft_module(
        "spectral.nufft.type3", prefer_gpu=True
    )
    assert resolved_mod is fake_cpu
    assert not resolved_gpu

    pts = np.asarray([[0.1, -0.2], [0.4, 0.5]], dtype=np.float64)
    strengths = np.asarray([1.0 + 0.0j, 0.5 - 0.5j], dtype=np.complex128)
    with pytest.raises(phx.backends.BackendUnavailableError, match="Type-3"):
        nufft_backend.execute_nufft_type3(
            pts,
            strengths,
            pts,
            sign=1,
            tolerance=1e-9,
            prefer_gpu=True,
        )

    # Even if cufinufft availability were spoofed without cupy, device transfer must
    # fail cleanly rather than pass raw host ndarrays to cufinufft.Plan.
    monkeypatch.delitem(sys.modules, "cupy", raising=False)
    real_find_spec = importlib.util.find_spec

    def _no_cupy(name: str, package: str | None = None) -> ModuleSpec | None:
        if name == "cupy":
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _no_cupy)
    with pytest.raises(phx.backends.BackendUnavailableError, match="cupy"):
        nufft_backend.execute_nufft_type1(
            pts,
            strengths,
            mode_shape=(4, 4),
            sign=1,
            centered=True,
            tolerance=1e-6,
            prefer_gpu=True,
        )
    assert records == []


def test_wrap_periodic_preserves_in_range_precision_and_wraps_out_of_range() -> None:
    in_range_f64 = np.asarray(
        [-np.pi, -1e-12, 0.0, 1e-12, np.nextafter(np.pi, 0.0)],
        dtype=np.float64,
    )
    wrapped_f64 = nufft_backend._wrap_periodic(in_range_f64, np.dtype(np.float64))
    assert np.array_equal(wrapped_f64, in_range_f64)

    in_range_f32 = np.asarray(
        [-np.float32(np.pi), np.float32(-1e-6), np.float32(0.0), np.float32(1e-6)],
        dtype=np.float32,
    )
    wrapped_f32 = nufft_backend._wrap_periodic(in_range_f32, np.dtype(np.float32))
    assert np.array_equal(wrapped_f32, in_range_f32)

    out_of_range = np.asarray([np.pi, 3.5 * np.pi, -3.5 * np.pi], dtype=np.float64)
    wrapped_out = nufft_backend._wrap_periodic(out_of_range, np.dtype(np.float64))
    np.testing.assert_allclose(
        wrapped_out,
        np.asarray([-np.pi, -0.5 * np.pi, 0.5 * np.pi], dtype=np.float64),
        atol=1e-14,
    )


def test_mocked_finufft_maps_modeord_ntrans_dtypes_and_gpu_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records: list[dict[str, Any]] = []
    fake_cpu = _make_fake_nufft_module("finufft", records)
    fake_gpu = _make_fake_nufft_module("cufinufft", records, require_device_arrays=True)
    fake_cupy = _make_fake_cupy()
    monkeypatch.setitem(sys.modules, "finufft", fake_cpu)
    monkeypatch.setitem(sys.modules, "cufinufft", fake_gpu)
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)
    cpu_avail = phx.backends.BackendAvailability(
        capabilities=phx.backends.NUFFT_CAPABILITIES,
        available=True,
        requirement="install phydrax[nufft]",
        reason="mocked finufft",
        versions=(("finufft", "2.3.0-mock"),),
    )
    gpu_avail = phx.backends.BackendAvailability(
        capabilities=phx.backends.CUFINUFFT_CAPABILITIES,
        available=True,
        requirement="install phydrax[nufft] with cufinufft and cupy on a CUDA JAX runtime",
        reason="mocked cufinufft",
        versions=(("cufinufft", "2.3.0-mock"), ("cupy", "13.0.0-mock")),
    )
    monkeypatch.setattr(nufft_backend, "nufft_availability", lambda: cpu_avail)
    monkeypatch.setattr(nufft_backend, "cufinufft_availability", lambda: gpu_avail)

    rng = np.random.default_rng(7)
    pts = rng.uniform(-5.0, 5.0, (19, 2))
    strengths = (rng.normal(size=(19, 2, 3)) + 1j * rng.normal(size=(19, 2, 3))).astype(
        np.complex64
    )
    out_centered = nufft_backend.execute_nufft_type1(
        pts,
        strengths,
        mode_shape=(8, 6),
        sign=1,
        centered=True,
        tolerance=1e-5,
    )
    assert out_centered.shape == (8, 6, 2, 3)
    assert out_centered.dtype == np.complex64
    assert records[-1]["backend"] == "finufft"
    assert records[-1]["modeord"] == 0
    assert records[-1]["n_trans"] == 6
    assert records[-1]["dtype"] == "complex64"
    assert records[-1]["setpts_keys"] == ("x", "y")

    coeffs = (rng.normal(size=(8, 6, 4)) + 1j * rng.normal(size=(8, 6, 4))).astype(
        np.complex128
    )
    out_uncentered = nufft_backend.execute_nufft_type2(
        pts,
        coeffs,
        mode_shape=(8, 6),
        sign=-1,
        centered=False,
        tolerance=1e-11,
        prefer_gpu=True,
    )
    assert isinstance(out_uncentered, np.ndarray)
    assert out_uncentered.shape == (19, 4)
    assert out_uncentered.dtype == np.complex128
    assert records[-1]["backend"] == "cufinufft"
    assert records[-1]["modeord"] == 1
    assert records[-1]["n_trans"] == 4
    assert records[-1]["dtype"] == "complex128"

    targets = rng.uniform(-10.0, 10.0, (11, 2))
    out_type3 = nufft_backend.execute_nufft_type3(
        pts,
        strengths.astype(np.complex128),
        targets,
        sign=1,
        tolerance=1e-10,
    )
    assert out_type3.shape == (11, 2, 3)
    assert records[-1]["nufft_type"] == 3
    assert records[-1]["n_modes_or_dim"] == 2
    assert records[-1]["setpts_keys"] == ("x", "y", "s", "t")

    # External finufft Type-3 prepared plans do not fabricate zeroed grid evidence.
    plan_t3 = NonuniformFourierType3Plan(
        (0.0, 0.0),
        (5.0, 5.0),
        (0.0, 0.0),
        (10.0, 10.0),
        tolerance=1e-8,
        sign=1,
        route="finufft",
    )
    prepared_t3 = PreparedNonuniformFourierType3(plan_t3, dtype=np.float64)
    assert prepared_t3.evidence is None
    res_t3 = prepared_t3.apply(pts, strengths.astype(np.complex128), targets)
    np.testing.assert_allclose(
        np.asarray(res_t3.values), out_type3, rtol=1e-12, atol=1e-12
    )


def test_live_finufft_parity_when_installed() -> None:
    if not phx.backends.nufft_availability().available:
        pytest.skip("finufft is not installed in this environment.")

    rng = np.random.default_rng(29)
    points = rng.uniform(-np.pi, np.pi, (32, 2))
    strengths = rng.normal(size=(32, 2)) + 1j * rng.normal(size=(32, 2))
    result = nufft_backend.execute_nufft_type1(
        points,
        strengths,
        mode_shape=(8, 6),
        sign=1,
        centered=True,
        tolerance=1e-11,
    )
    grids = np.meshgrid(
        np.arange(8, dtype=np.int64) - 4,
        np.arange(6, dtype=np.int64) - 3,
        indexing="ij",
    )
    wavevectors = np.stack([g.reshape(-1) for g in grids], axis=-1)
    reference = (np.exp(1j * points @ wavevectors.T).T @ strengths).reshape((8, 6, 2))
    assert np.linalg.norm(result - reference) / np.linalg.norm(reference) <= 1e-10


@pytest.mark.parametrize("shape", [(5,), (5, 4), (3, 4, 5)], ids=["1d", "2d", "3d"])
@pytest.mark.parametrize("real_dtype", [np.float32, np.float64], ids=["single", "double"])
@pytest.mark.parametrize(
    "centered,sign", [(True, 1), (False, -1)], ids=["centered-positive", "fft-negative"]
)
@pytest.mark.parametrize("kind", [1, 2], ids=["type1", "type2"])
def test_live_cufinufft_jit_against_fourier_matrix(
    shape: tuple[int, ...],
    real_dtype: type[np.float32] | type[np.float64],
    centered: bool,
    sign: int,
    kind: NonuniformFourierType,
    record_property: Callable[[str, float], None],
) -> None:
    availability = nufft_backend.cufinufft_availability()
    if not availability.available:
        pytest.skip(availability.reason)
    complex_dtype = np.complex64 if real_dtype == np.float32 else np.complex128
    rng = np.random.default_rng(31)
    points = rng.uniform(-np.pi, np.pi, (7, len(shape))).astype(real_dtype)
    axes = [
        np.arange(n, dtype=np.float64) - n // 2
        if centered
        else np.rint(np.fft.fftfreq(n) * n)
        for n in shape
    ]
    vectors = np.stack(
        np.meshgrid(*axes, indexing="ij"), axis=-1, dtype=np.float64
    ).reshape(-1, len(shape))
    matrix = np.exp(1j * sign * (points.astype(np.float64) @ vectors.T))
    data_shape = ((len(points),) if kind == 1 else shape) + (2,)
    data = (rng.normal(size=data_shape) + 1j * rng.normal(size=data_shape)).astype(
        complex_dtype
    )
    plan = PreparedNonuniformFourier(
        NonuniformFourierPlan(shape, kind, sign=sign, centered=centered, route="finufft"),
        dtype=real_dtype,
    )
    assert plan.provider_name == "cufinufft"
    apply = plan.type1 if kind == 1 else plan.type2
    observed = jax.jit(lambda p, v: apply(p, v))(jnp.asarray(points), jnp.asarray(data))
    reference = (matrix.T if kind == 1 else matrix) @ data.reshape(-1, 2)
    error = float(
        np.linalg.norm(np.asarray(observed).reshape(-1, 2) - reference)
        / np.linalg.norm(reference)
    )
    record_property("relative_l2", error)
    assert error < (1.5e-5 if real_dtype == np.float32 else 1e-11)
