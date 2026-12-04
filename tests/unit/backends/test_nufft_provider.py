#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import sys
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import Any

import numpy as np
import pytest

import phydrax as phx
from phydrax.backends import nufft as nufft_backend


def _modes_1d(size: int, modeord: int) -> np.ndarray:
    if modeord == 0:
        return (np.arange(size, dtype=np.int64) - size // 2).astype(np.float64)
    return ((np.arange(size, dtype=np.int64) + size // 2) % size - size // 2).astype(
        np.float64
    )


def _make_fake_nufft_module(
    name: str,
    records: list[dict[str, Any]],
) -> ModuleType:
    """Create a faithful reference mock matching ``finufft`` / ``cufinufft`` Plan API."""
    module = ModuleType(name)
    module.__spec__ = ModuleSpec(name, None)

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
            x: np.ndarray,
            y: np.ndarray | None = None,
            z: np.ndarray | None = None,
            s: np.ndarray | None = None,
            t: np.ndarray | None = None,
            u: np.ndarray | None = None,
        ) -> None:
            self.pts = {
                key: np.asarray(val, dtype=np.float64)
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

        def execute(self, data: np.ndarray) -> np.ndarray:
            arr = np.asarray(data, dtype=self.dtype)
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
                        return (phase.T @ arr).reshape(mode_shape).astype(self.dtype)
                    out = (arr @ phase).reshape((self.n_trans, *mode_shape))
                    return out.astype(self.dtype)
                if self.n_trans == 1:
                    return (phase @ arr.reshape(-1)).astype(self.dtype)
                flat = arr.reshape((self.n_trans, -1))
                return (flat @ phase.T).astype(self.dtype)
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
                return (phase @ arr).astype(self.dtype)
            return (arr @ phase.T).astype(self.dtype)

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
        requirement="install phydrax[nufft] with cufinufft on a CUDA JAX runtime",
        reason="required module 'cufinufft' is not installed",
    )
    monkeypatch.setattr(nufft_backend, "nufft_availability", lambda: cpu_unavail)
    monkeypatch.setattr(nufft_backend, "cufinufft_availability", lambda: gpu_unavail)

    with pytest.raises(phx.backends.BackendUnavailableError, match="finufft"):
        phx.backends.require_finufft("spectral.nufft.type1")
    with pytest.raises(phx.backends.BackendUnavailableError, match="cufinufft"):
        phx.backends.require_cufinufft("spectral.nufft.type2")


def test_mocked_finufft_maps_modeord_ntrans_dtypes_and_gpu_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records: list[dict[str, Any]] = []
    fake_cpu = _make_fake_nufft_module("finufft", records)
    fake_gpu = _make_fake_nufft_module("cufinufft", records)
    monkeypatch.setitem(sys.modules, "finufft", fake_cpu)
    monkeypatch.setitem(sys.modules, "cufinufft", fake_gpu)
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
        requirement="install phydrax[nufft]",
        reason="mocked cufinufft",
        versions=(("cufinufft", "2.3.0-mock"),),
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


def test_live_finufft_parity_when_installed() -> None:
    pytest.importorskip("finufft")

    assert phx.backends.nufft_availability().available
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
        np.arange(8) - 4,
        np.arange(6) - 3,
        indexing="ij",
    )
    wavevectors = np.stack([g.reshape(-1) for g in grids], axis=-1)
    reference = (np.exp(1j * points @ wavevectors.T).T @ strengths).reshape((8, 6, 2))
    assert np.linalg.norm(result - reference) / np.linalg.norm(reference) <= 1e-10
