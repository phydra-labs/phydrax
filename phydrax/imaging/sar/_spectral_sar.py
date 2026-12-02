#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""NUFFT-accelerated Polar Format (PFA) and Range Migration (ω-k) SAR operators."""

from __future__ import annotations

import math
from typing import final

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._spectral._nonuniform_fourier import (
    NonuniformFourierPlan,
    NonuniformFourierRoute,
    PreparedNonuniformFourier,
)
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import positive_finite_float, positive_integer
from ...typing import parse
from ._backprojection import SPEED_OF_LIGHT_MPS


def _prepare_nufft_pair(
    image_shape: tuple[int, int],
    route: NonuniformFourierRoute,
    tolerance: float | None,
    chunk_size: int,
    /,
) -> tuple[PreparedNonuniformFourier, PreparedNonuniformFourier]:
    """Prepare matched Type-2 (sign=-1) and Type-1 (sign=+1) ES-kernel NUFFT operators."""
    tol = tolerance if route == "gridded" else None
    fwd_plan = NonuniformFourierPlan(
        image_shape,
        2,
        sign=-1,
        centered=True,
        route=route,
        chunk_size=chunk_size,
        tolerance=tol,
    )
    adj_plan = NonuniformFourierPlan(
        image_shape,
        1,
        sign=1,
        centered=True,
        route=route,
        chunk_size=chunk_size,
        tolerance=tol,
    )
    return (
        PreparedNonuniformFourier(fwd_plan, dtype=jnp.float64),
        PreparedNonuniformFourier(adj_plan, dtype=jnp.float64),
    )


def _planar_grid_coordinates(
    image_shape: tuple[int, int],
    pixel_spacing_m: tuple[float, float],
    scene_center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    /,
) -> Array:
    """Return centered 3D pixel coordinates matching ``PreparedNonuniformFourier(centered=True)``."""
    ny, nx = image_shape
    dy, dx = pixel_spacing_m
    ys = (jnp.arange(ny, dtype=jnp.float64) - float(ny // 2)) * dy + scene_center[1]
    xs = (jnp.arange(nx, dtype=jnp.float64) - float(nx // 2)) * dx + scene_center[0]
    yy, xx = jnp.meshgrid(ys, xs, indexing="ij")
    zz = jnp.full_like(xx, scene_center[2])
    return jnp.stack((xx, yy, zz), axis=-1)


@final
class PolarFormatSARPlan(StrictModule, NonTrainableState):
    """Differentiable NUFFT Polar Format Algorithm (PFA) SAR forward/adjoint operator."""

    k_points: Array
    forward_nufft: PreparedNonuniformFourier
    adjoint_nufft: PreparedNonuniformFourier
    image_shape: tuple[int, int] = eqx.field(static=True)
    phase_history_shape: tuple[int, int] = eqx.field(static=True)
    pixel_spacing_m: tuple[float, float] = eqx.field(static=True)
    route: NonuniformFourierRoute = eqx.field(static=True)
    tolerance: float | None = eqx.field(static=True)
    max_normalized_wavenumber: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        tx_positions: ArrayLike,
        frequencies_hz: ArrayLike,
        image_shape: tuple[int, int],
        pixel_spacing_m: tuple[float, float],
        rx_positions: ArrayLike | None = None,
        scene_center: ArrayLike | None = None,
        route: NonuniformFourierRoute = "gridded",
        tolerance: float | None = 1.0e-11,
        chunk_size: int = 256,
    ) -> None:
        resolved_route = parse(route, NonuniformFourierRoute, "route")
        ny = positive_integer(image_shape[0], "image_shape[0]")
        nx = positive_integer(image_shape[1], "image_shape[1]")
        dy = positive_finite_float(pixel_spacing_m[0], "pixel_spacing_m[0]")
        dx = positive_finite_float(pixel_spacing_m[1], "pixel_spacing_m[1]")
        chunk = positive_integer(chunk_size, "chunk_size")
        tx = np.asarray(tx_positions, dtype=np.float64)
        rx = tx if rx_positions is None else np.asarray(rx_positions, dtype=np.float64)
        if tx.ndim != 2 or tx.shape[1] != 3 or tx.shape[0] < 1 or rx.shape != tx.shape:
            raise ValueError(
                "tx_positions and rx_positions must have matching shape (P, 3)."
            )
        freqs = np.asarray(frequencies_hz, dtype=np.float64)
        if freqs.ndim != 1 or freqs.shape[0] < 1 or np.any(freqs <= 0.0):
            raise ValueError("frequencies_hz must be a positive 1D array.")
        center = (
            np.zeros((3,), dtype=np.float64)
            if scene_center is None
            else np.asarray(scene_center, dtype=np.float64)
        )
        if center.shape != (3,) or not np.all(np.isfinite(center)):
            raise ValueError("scene_center must be a finite 3-vector.")

        u_tx = tx - center[None, :]
        u_rx = rx - center[None, :]
        u_tx = u_tx / np.linalg.norm(u_tx, axis=-1, keepdims=True)
        u_rx = u_rx / np.linalg.norm(u_rx, axis=-1, keepdims=True)
        u_bisector = 0.5 * (u_tx + u_rx)  # (P, 3)

        # Two-way radial wavenumber k_r = 4 pi f / c; points in radians/pixel for (y, x).
        k_r = (4.0 * math.pi / SPEED_OF_LIGHT_MPS) * freqs[None, :]  # (1, K)
        ky = -k_r * u_bisector[:, 1:2] * dy
        kx = -k_r * u_bisector[:, 0:1] * dx
        points = np.stack((ky.reshape((-1,)), kx.reshape((-1,))), axis=-1)
        max_k = float(np.max(np.abs(points)))

        fwd_nufft, adj_nufft = _prepare_nufft_pair(
            (ny, nx), resolved_route, tolerance, chunk
        )
        self.k_points = jnp.asarray(points, dtype=jnp.float64)
        self.forward_nufft = fwd_nufft
        self.adjoint_nufft = adj_nufft
        self.image_shape = (ny, nx)
        self.phase_history_shape = (int(tx.shape[0]), int(freqs.shape[0]))
        self.pixel_spacing_m = (dy, dx)
        self.route = resolved_route
        self.tolerance = tolerance if resolved_route == "gridded" else None
        self.max_normalized_wavenumber = max_k
        self.plan_id = canonical_fingerprint(
            {
                "kind": "polar-format-sar-plan",
                "k_points": array_tree_fingerprint(points),
                "image_shape": [ny, nx],
                "pixel_spacing_m": [dy, dx],
                "route": resolved_route,
                "tolerance": self.tolerance,
            }
        )

    def pixel_coordinates(
        self, scene_center: tuple[float, float, float] = (0.0, 0.0, 0.0), /
    ) -> Array:
        """Return exact 3D planar pixel coordinates aligned with this PFA plan."""
        return _planar_grid_coordinates(
            self.image_shape, self.pixel_spacing_m, scene_center
        )

    def forward(self, image: ArrayLike, /) -> Array:
        """Evaluate differentiable PFA forward operator ``image -> phase_history``."""
        img = jnp.asarray(image, dtype=jnp.complex128)
        if img.shape != self.image_shape:
            raise ValueError(
                f"image must have shape {self.image_shape}; got {img.shape}."
            )
        flat = self.forward_nufft.type2(self.k_points, img)
        return flat.reshape(self.phase_history_shape)

    def adjoint(self, phase_history: ArrayLike, /) -> Array:
        """Evaluate exact differentiable PFA adjoint ``phase_history -> image``."""
        data = jnp.asarray(phase_history, dtype=jnp.complex128)
        if data.shape != self.phase_history_shape:
            raise ValueError(
                f"phase_history must have shape {self.phase_history_shape}; got {data.shape}."
            )
        return self.adjoint_nufft.type1(self.k_points, data.reshape((-1,)))


@final
class RangeMigrationSARPlan(StrictModule, NonTrainableState):
    """Differentiable NUFFT Range Migration (ω-k) SAR operator for linear apertures."""

    stolt_points: Array
    rfm_phase: Array
    propagating_mask: Array
    forward_nufft: PreparedNonuniformFourier
    adjoint_nufft: PreparedNonuniformFourier
    image_shape: tuple[int, int] = eqx.field(static=True)
    phase_history_shape: tuple[int, int] = eqx.field(static=True)
    pixel_spacing_m: tuple[float, float] = eqx.field(static=True)
    aperture_spacing_m: float = eqx.field(static=True)
    reference_range_m: float = eqx.field(static=True)
    route: NonuniformFourierRoute = eqx.field(static=True)
    tolerance: float | None = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        num_pulses: int,
        aperture_spacing_m: float,
        reference_range_m: float,
        frequencies_hz: ArrayLike,
        image_shape: tuple[int, int],
        pixel_spacing_m: tuple[float, float],
        route: NonuniformFourierRoute = "gridded",
        tolerance: float | None = 1.0e-11,
        chunk_size: int = 256,
    ) -> None:
        resolved_route = parse(route, NonuniformFourierRoute, "route")
        p_count = positive_integer(num_pulses, "num_pulses")
        du = positive_finite_float(aperture_spacing_m, "aperture_spacing_m")
        r0 = positive_finite_float(reference_range_m, "reference_range_m")
        ny = positive_integer(image_shape[0], "image_shape[0]")
        nx = positive_integer(image_shape[1], "image_shape[1]")
        dy = positive_finite_float(pixel_spacing_m[0], "pixel_spacing_m[0]")
        dx = positive_finite_float(pixel_spacing_m[1], "pixel_spacing_m[1]")
        chunk = positive_integer(chunk_size, "chunk_size")
        freqs = np.asarray(frequencies_hz, dtype=np.float64)
        if freqs.ndim != 1 or freqs.shape[0] < 1 or np.any(freqs <= 0.0):
            raise ValueError("frequencies_hz must be a positive 1D array.")

        # Azimuth spatial wavenumber k_u and two-way radial wavenumber k_r.
        ku = 2.0 * math.pi * np.fft.fftfreq(p_count, d=du)[:, None]  # (P, 1)
        kr = (4.0 * math.pi / SPEED_OF_LIGHT_MPS) * freqs[None, :]  # (1, K)
        radicand = kr * kr - ku * ku
        propagating = radicand > 0.0
        ky = np.sqrt(np.where(propagating, radicand, 0.0))
        # Exact stationary-phase Reference Function Multiply (RFM): exp(-j R0 (k_y - k_r)).
        rfm_angle = -r0 * (ky - kr)
        rfm = np.where(propagating, np.exp(1j * rfm_angle), 0.0 + 0.0j)
        # Stolt mapping points: phase exp(-j (-k_y * y + k_u * x)) -> (-k_y*dy, +k_u*dx).
        ku_grid = np.broadcast_to(ku, ky.shape)
        points = np.stack(
            ((-ky * dy).reshape((-1,)), (ku_grid * dx).reshape((-1,))),
            axis=-1,
        )

        fwd_nufft, adj_nufft = _prepare_nufft_pair(
            (ny, nx), resolved_route, tolerance, chunk
        )
        self.stolt_points = jnp.asarray(points, dtype=jnp.float64)
        self.rfm_phase = jnp.asarray(rfm, dtype=jnp.complex128)
        self.propagating_mask = jnp.asarray(propagating, dtype=jnp.bool_)
        self.forward_nufft = fwd_nufft
        self.adjoint_nufft = adj_nufft
        self.image_shape = (ny, nx)
        self.phase_history_shape = (p_count, int(freqs.shape[0]))
        self.pixel_spacing_m = (dy, dx)
        self.aperture_spacing_m = du
        self.reference_range_m = r0
        self.route = resolved_route
        self.tolerance = tolerance if resolved_route == "gridded" else None
        self.plan_id = canonical_fingerprint(
            {
                "kind": "range-migration-sar-plan",
                "num_pulses": p_count,
                "aperture_spacing_m": du,
                "reference_range_m": r0,
                "freqs": array_tree_fingerprint(freqs),
                "image_shape": [ny, nx],
                "pixel_spacing_m": [dy, dx],
                "route": resolved_route,
                "tolerance": self.tolerance,
            }
        )

    def aperture_positions(self) -> Array:
        """Return centered linear synthetic-aperture positions ``(P, 3)`` at ``y = R_0``."""
        p_count = self.phase_history_shape[0]
        xs = (
            jnp.arange(p_count, dtype=jnp.float64) - float(p_count // 2)
        ) * self.aperture_spacing_m
        ys = jnp.full_like(xs, self.reference_range_m)
        zs = jnp.zeros_like(xs)
        return jnp.stack((xs, ys, zs), axis=-1)

    def pixel_coordinates(self) -> Array:
        """Return centered 3D planar pixel coordinates aligned with this ω-k plan."""
        return _planar_grid_coordinates(self.image_shape, self.pixel_spacing_m)

    def forward(self, image: ArrayLike, /) -> Array:
        """Evaluate differentiable ω-k forward operator ``image -> phase_history``."""
        img = jnp.asarray(image, dtype=jnp.complex128)
        if img.shape != self.image_shape:
            raise ValueError(
                f"image must have shape {self.image_shape}; got {img.shape}."
            )
        stolt_spec = self.forward_nufft.type2(self.stolt_points, img).reshape(
            self.phase_history_shape
        )
        wavenumber_data = jnp.where(
            self.propagating_mask,
            stolt_spec * self.rfm_phase,
            jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128),
        )
        return jnp.fft.fftshift(
            jnp.fft.ifft(wavenumber_data, axis=0, norm="ortho"), axes=0
        )

    def adjoint(self, phase_history: ArrayLike, /) -> Array:
        """Evaluate exact differentiable ω-k adjoint ``phase_history -> image``."""
        data = jnp.asarray(phase_history, dtype=jnp.complex128)
        if data.shape != self.phase_history_shape:
            raise ValueError(
                f"phase_history must have shape {self.phase_history_shape}; got {data.shape}."
            )
        wavenumber_data = jnp.fft.fft(
            jnp.fft.ifftshift(data, axes=0), axis=0, norm="ortho"
        )
        focused_spec = jnp.where(
            self.propagating_mask,
            wavenumber_data * jnp.conj(self.rfm_phase),
            jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128),
        )
        return self.adjoint_nufft.type1(self.stolt_points, focused_spec.reshape((-1,)))


__all__ = [
    "PolarFormatSARPlan",
    "RangeMigrationSARPlan",
]
