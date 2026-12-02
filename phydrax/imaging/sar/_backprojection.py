#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Differentiable direct-FP64 and two-leg block-Taylor SAR backprojection."""

from __future__ import annotations

import math
from typing import assert_never, final, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax import ein

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._numerics._error_free import compensated_phasor
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import positive_finite_float, positive_integer
from ...typing import (
    checked,
    Complex,
    Dim,
    Float64,
    Identifier,
    Int32,
    parse,
    Scalar,
)


SPEED_OF_LIGHT_MPS: float = 299_792_458.0

type SARBackprojectionRoute = Literal["direct-fp64", "block-taylor-two-leg"]
type SARAdmissionMode = Literal["error", "warn"]


class _PulseDim(Dim):
    """Number of coherent radar pulses in the synthetic aperture."""


class _FreqDim(Dim):
    """Number of RF frequency bins per pulse."""


class _RowDim(Dim):
    """SAR image row dimension."""


class _ColDim(Dim):
    """SAR image column dimension."""


def _validate_positions(values: ArrayLike, name: str, /) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 1:
        raise ValueError(f"{name} must have nonempty shape (pulses, 3).")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite.")
    return arr


@final
class SARAcquisitionContract(StrictModule, NonTrainableState):
    """Explicit 3D monostatic/bistatic SAR phase-history acquisition geometry."""

    __strict_contract__ = True

    tx_positions: Float64[_PulseDim, Literal[3]]
    rx_positions: Float64[_PulseDim, Literal[3]]
    frequencies_hz: Float64[_FreqDim]
    scene_center: Float64[Literal[3]]
    pixel_coordinates: Float64[_RowDim, _ColDim, Literal[3]]
    min_slant_range_m: float = eqx.field(static=True)
    center_frequency_hz: float = eqx.field(static=True)
    max_frequency_hz: float = eqx.field(static=True)
    bandwidth_hz: float = eqx.field(static=True)
    contract_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        *,
        tx_positions: ArrayLike,
        frequencies_hz: ArrayLike,
        pixel_coordinates: ArrayLike,
        rx_positions: ArrayLike | None = None,
        scene_center: ArrayLike | None = None,
    ) -> None:
        tx = _validate_positions(tx_positions, "tx_positions")
        rx = (
            tx
            if rx_positions is None
            else _validate_positions(rx_positions, "rx_positions")
        )
        if rx.shape != tx.shape:
            raise ValueError("rx_positions must have the same shape as tx_positions.")
        freqs = np.asarray(frequencies_hz, dtype=np.float64)
        if freqs.ndim != 1 or freqs.shape[0] < 1 or not np.all(np.isfinite(freqs)):
            raise ValueError("frequencies_hz must be a finite nonempty 1D array.")
        if np.any(freqs <= 0.0):
            raise ValueError("frequencies_hz must be strictly positive.")
        pixels = np.asarray(pixel_coordinates, dtype=np.float64)
        if (
            pixels.ndim != 3
            or pixels.shape[2] != 3
            or pixels.shape[0] < 1
            or pixels.shape[1] < 1
        ):
            raise ValueError(
                "pixel_coordinates must have nonempty shape (rows, cols, 3)."
            )
        if not np.all(np.isfinite(pixels)):
            raise ValueError("pixel_coordinates must be finite.")
        if scene_center is None:
            center = np.mean(pixels.reshape((-1, 3)), axis=0)
        else:
            center = np.asarray(scene_center, dtype=np.float64)
            if center.shape != (3,) or not np.all(np.isfinite(center)):
                raise ValueError("scene_center must be a finite 3-vector.")

        tx_ranges = np.linalg.norm(tx - center[None, :], axis=-1)
        rx_ranges = np.linalg.norm(rx - center[None, :], axis=-1)
        min_range = float(min(np.min(tx_ranges), np.min(rx_ranges)))
        if min_range <= 0.0:
            raise ValueError("Radar positions must be separated from scene_center.")

        f_min = float(np.min(freqs))
        f_max = float(np.max(freqs))
        f_center = 0.5 * (f_min + f_max)
        bandwidth = f_max - f_min

        self.tx_positions = jnp.asarray(tx, dtype=jnp.float64)
        self.rx_positions = jnp.asarray(rx, dtype=jnp.float64)
        self.frequencies_hz = jnp.asarray(freqs, dtype=jnp.float64)
        self.scene_center = jnp.asarray(center, dtype=jnp.float64)
        self.pixel_coordinates = jnp.asarray(pixels, dtype=jnp.float64)
        self.min_slant_range_m = min_range
        self.center_frequency_hz = f_center
        self.max_frequency_hz = f_max
        self.bandwidth_hz = bandwidth
        self.contract_id = canonical_fingerprint(
            {
                "kind": "sar-acquisition-contract",
                "tx": array_tree_fingerprint(tx),
                "rx": array_tree_fingerprint(rx),
                "freqs": array_tree_fingerprint(freqs),
                "center": array_tree_fingerprint(center),
                "pixels": array_tree_fingerprint(pixels),
            }
        )

    @property
    def image_shape(self) -> tuple[int, int]:
        return (self.pixel_coordinates.shape[0], self.pixel_coordinates.shape[1])

    @property
    def phase_history_shape(self) -> tuple[int, int]:
        return (self.tx_positions.shape[0], self.frequencies_hz.shape[0])


@final
class SARBackprojectionPolicy(StrictModule, NonTrainableState):
    """Execution route and explicit block-Taylor geometric remainder policy."""

    route: SARBackprojectionRoute = eqx.field(static=True)
    tile_shape: tuple[int, int] = eqx.field(static=True)
    pulse_chunk_size: int = eqx.field(static=True)
    max_phase_error_rad: float = eqx.field(static=True)
    max_range_bin_error: float = eqx.field(static=True)
    admission_mode: SARAdmissionMode = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        route: SARBackprojectionRoute = "direct-fp64",
        tile_shape: tuple[int, int] = (8, 8),
        pulse_chunk_size: int = 32,
        max_phase_error_rad: float = math.pi / 8.0,
        max_range_bin_error: float = 0.25,
        admission_mode: SARAdmissionMode = "error",
    ) -> None:
        resolved_route = parse(route, SARBackprojectionRoute, "route")
        resolved_admission = parse(admission_mode, SARAdmissionMode, "admission_mode")
        if len(tile_shape) != 2:
            raise ValueError("tile_shape must be a 2-tuple (tile_rows, tile_cols).")
        t_rows = positive_integer(tile_shape[0], "tile_shape[0]")
        t_cols = positive_integer(tile_shape[1], "tile_shape[1]")
        chunk = positive_integer(pulse_chunk_size, "pulse_chunk_size")
        phase_tol = positive_finite_float(max_phase_error_rad, "max_phase_error_rad")
        bin_tol = positive_finite_float(max_range_bin_error, "max_range_bin_error")
        self.route = resolved_route
        self.tile_shape = (t_rows, t_cols)
        self.pulse_chunk_size = chunk
        self.max_phase_error_rad = phase_tol
        self.max_range_bin_error = bin_tol
        self.admission_mode = resolved_admission
        self.policy_id = canonical_fingerprint(
            {
                "kind": "sar-backprojection-policy",
                "route": resolved_route,
                "tile_shape": [t_rows, t_cols],
                "pulse_chunk_size": chunk,
                "max_phase_error_rad": phase_tol,
                "max_range_bin_error": bin_tol,
                "admission_mode": resolved_admission,
            }
        )


@final
class SARBackprojectionEvidence(StrictModule, NonTrainableState):
    """Remainder bounds and admission evidence for SAR backprojection."""

    route: SARBackprojectionRoute = eqx.field(static=True)
    max_tile_radius_m: float = eqx.field(static=True)
    min_slant_range_m: float = eqx.field(static=True)
    radius_to_range_ratio: float = eqx.field(static=True)
    range_remainder_bound_m: float = eqx.field(static=True)
    phase_error_bound_rad: float = eqx.field(static=True)
    range_bin_error_bound: float = eqx.field(static=True)
    admitted: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)


def _compute_tile_bounds(
    contract: SARAcquisitionContract,
    policy: SARBackprojectionPolicy,
    /,
) -> SARBackprojectionEvidence:
    pixels = np.asarray(contract.pixel_coordinates, dtype=np.float64)
    tx = np.asarray(contract.tx_positions, dtype=np.float64)
    rx = np.asarray(contract.rx_positions, dtype=np.float64)
    rows, cols, _ = pixels.shape
    tr, tc = policy.tile_shape
    max_radius = 0.0
    min_tile_range = contract.min_slant_range_m
    for r0 in range(0, rows, tr):
        for c0 in range(0, cols, tc):
            block = pixels[r0 : min(r0 + tr, rows), c0 : min(c0 + tc, cols), :].reshape(
                (-1, 3)
            )
            center = np.mean(block, axis=0)
            radius = float(np.max(np.linalg.norm(block - center[None, :], axis=-1)))
            max_radius = max(max_radius, radius)
            r_tx = float(np.min(np.linalg.norm(tx - center[None, :], axis=-1)))
            r_rx = float(np.min(np.linalg.norm(rx - center[None, :], axis=-1)))
            min_tile_range = min(min_tile_range, r_tx, r_rx)

    ratio = max_radius / min_tile_range
    # Two-leg 4th-order Taylor remainder bound: D^4 / R_min^3.
    remainder_m = (max_radius**4) / (min_tile_range**3)
    phase_bound = (
        2.0 * math.pi * contract.max_frequency_hz / SPEED_OF_LIGHT_MPS
    ) * remainder_m
    bin_bound = (contract.bandwidth_hz / SPEED_OF_LIGHT_MPS) * remainder_m
    admitted = (
        (max_radius <= 0.25 * min_tile_range)
        and (phase_bound <= policy.max_phase_error_rad)
        and (bin_bound <= policy.max_range_bin_error)
    )
    if (
        policy.route == "block-taylor-two-leg"
        and not admitted
        and policy.admission_mode == "error"
    ):
        raise ValueError(
            "Block-Taylor two-leg SAR admission refused: "
            f"tile_radius={max_radius:.3f}m, R_min={min_tile_range:.3f}m "
            f"(D/R_min={ratio:.4f}, limit 0.25), phase_bound={phase_bound:.4e} rad "
            f"(limit {policy.max_phase_error_rad:.4e}), bin_bound={bin_bound:.4e} "
            f"(limit {policy.max_range_bin_error:.4e})."
        )
    return SARBackprojectionEvidence(
        route=policy.route,
        max_tile_radius_m=max_radius,
        min_slant_range_m=min_tile_range,
        radius_to_range_ratio=ratio,
        range_remainder_bound_m=remainder_m,
        phase_error_bound_rad=phase_bound,
        range_bin_error_bound=bin_bound,
        admitted=True if policy.route == "direct-fp64" else admitted,
        plan_id="",
    )


def _two_leg_taylor_delay(
    ant_pos: Array,
    tile_center: Array,
    deltas: Array,
    /,
) -> Array:
    """3rd-order one-leg Taylor range ``||ant - (c + delta)||`` for ``(P, 3)`` and ``(N, 3)``."""
    vec = ant_pos - tile_center[None, :]  # (P, 3)
    r0 = jnp.linalg.norm(vec, axis=-1)  # (P,)
    u_hat = vec / r0[:, None]  # (P, 3)
    proj = ein.contract("pd,nd->pn", u_hat, deltas)  # u_hat . delta
    delta_sq = jnp.sum(deltas * deltas, axis=-1)[None, :]  # ||delta||^2
    perp_sq = delta_sq - proj * proj
    inv_r0 = jnp.asarray(1.0, dtype=r0.dtype) / r0[:, None]
    term1 = -proj
    term2 = jnp.asarray(0.5, dtype=r0.dtype) * perp_sq * inv_r0
    term3 = jnp.asarray(0.5, dtype=r0.dtype) * proj * perp_sq * (inv_r0 * inv_r0)
    return r0[:, None] + term1 + term2 + term3


def _direct_two_way_delays(
    tx_pos: Array,
    rx_pos: Array,
    pixels_flat: Array,
    scene_center: Array,
    /,
) -> tuple[Array, Array]:
    inv_c = jnp.asarray(1.0 / SPEED_OF_LIGHT_MPS, dtype=jnp.float64)
    r_ref = jnp.linalg.norm(tx_pos - scene_center[None, :], axis=-1) + jnp.linalg.norm(
        rx_pos - scene_center[None, :], axis=-1
    )
    tau_ref = r_ref * inv_c
    r_tx = jnp.linalg.norm(tx_pos[:, None, :] - pixels_flat[None, :, :], axis=-1)
    r_rx = jnp.linalg.norm(rx_pos[:, None, :] - pixels_flat[None, :, :], axis=-1)
    tau = (r_tx + r_rx) * inv_c
    return tau, tau_ref


@final
class SARBackprojectionPlan(StrictModule, NonTrainableState):
    """Differentiable direct-FP64 and block-Taylor two-leg SAR imaging operator."""

    contract: SARAcquisitionContract
    policy: SARBackprojectionPolicy = eqx.field(static=True)
    evidence: SARBackprojectionEvidence = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        contract: SARAcquisitionContract,
        policy: SARBackprojectionPolicy | None = None,
        /,
    ) -> None:
        resolved_policy = SARBackprojectionPolicy() if policy is None else policy
        raw_ev = _compute_tile_bounds(contract, resolved_policy)
        plan_id = canonical_fingerprint(
            {
                "kind": "sar-backprojection-plan",
                "contract": contract.contract_id,
                "policy": resolved_policy.policy_id,
            }
        )
        self.contract = contract
        self.policy = resolved_policy
        self.evidence = SARBackprojectionEvidence(
            route=raw_ev.route,
            max_tile_radius_m=raw_ev.max_tile_radius_m,
            min_slant_range_m=raw_ev.min_slant_range_m,
            radius_to_range_ratio=raw_ev.radius_to_range_ratio,
            range_remainder_bound_m=raw_ev.range_remainder_bound_m,
            phase_error_bound_rad=raw_ev.phase_error_bound_rad,
            range_bin_error_bound=raw_ev.range_bin_error_bound,
            admitted=raw_ev.admitted,
            plan_id=plan_id,
        )
        self.plan_id = plan_id

    def _tile_delays(
        self,
        tx_chunk: Array,
        rx_chunk: Array,
        tile_pixels: Array,
        /,
    ) -> tuple[Array, Array]:
        inv_c = jnp.asarray(1.0 / SPEED_OF_LIGHT_MPS, dtype=jnp.float64)
        center = self.contract.scene_center
        r_ref = jnp.linalg.norm(tx_chunk - center[None, :], axis=-1) + jnp.linalg.norm(
            rx_chunk - center[None, :], axis=-1
        )
        tau_ref = r_ref * inv_c
        match self.policy.route:
            case "direct-fp64":
                return _direct_two_way_delays(tx_chunk, rx_chunk, tile_pixels, center)
            case "block-taylor-two-leg":
                tile_center = jnp.mean(tile_pixels, axis=0)
                deltas = tile_pixels - tile_center[None, :]
                r_tx = _two_leg_taylor_delay(tx_chunk, tile_center, deltas)
                r_rx = _two_leg_taylor_delay(rx_chunk, tile_center, deltas)
                return (r_tx + r_rx) * inv_c, tau_ref
            case _:
                assert_never(self.policy.route)

    def _tile_slices(self) -> list[tuple[int, int, int, int]]:
        rows, cols = self.contract.image_shape
        if self.policy.route == "direct-fp64":
            return [(0, rows, 0, cols)]
        tr, tc = self.policy.tile_shape
        return [
            (r0, min(r0 + tr, rows), c0, min(c0 + tc, cols))
            for r0 in range(0, rows, tr)
            for c0 in range(0, cols, tc)
        ]

    def forward(self, image: ArrayLike, /) -> Array:
        """Synthesize complex phase history ``(pulses, freqs)`` from ``image``."""
        img = jnp.asarray(image)
        if img.shape != self.contract.image_shape:
            raise ValueError(
                f"image must have shape {self.contract.image_shape}; got {img.shape}."
            )
        img_c = img.astype(jnp.complex128)
        freqs = self.contract.frequencies_hz
        tx = self.contract.tx_positions
        rx = self.contract.rx_positions
        pixels = self.contract.pixel_coordinates
        p_count = tx.shape[0]
        chunk = self.policy.pulse_chunk_size
        out = jnp.zeros((p_count, freqs.shape[0]), dtype=jnp.complex128)

        for r0, r1, c0, c1 in self._tile_slices():
            tile_pix = pixels[r0:r1, c0:c1, :].reshape((-1, 3))
            tile_img = img_c[r0:r1, c0:c1].reshape((-1,))
            for p0 in range(0, p_count, chunk):
                p1 = min(p0 + chunk, p_count)
                tau, tau_ref = self._tile_delays(tx[p0:p1], rx[p0:p1], tile_pix)
                phasor = compensated_phasor(
                    freqs[None, :, None],
                    tau[:, None, :],
                    sign=-1,
                    reference_delay_s=tau_ref[:, None, None],
                )
                contrib = ein.contract("pkn,n->pk", phasor, tile_img)
                out = out.at[p0:p1, :].add(contrib)
        return out

    def adjoint(self, phase_history: ArrayLike, /) -> Array:
        """Backproject complex phase history ``(pulses, freqs)`` into an image."""
        data = jnp.asarray(phase_history)
        if data.shape != self.contract.phase_history_shape:
            raise ValueError(
                f"phase_history must have shape {self.contract.phase_history_shape}; "
                f"got {data.shape}."
            )
        data_c = data.astype(jnp.complex128)
        freqs = self.contract.frequencies_hz
        tx = self.contract.tx_positions
        rx = self.contract.rx_positions
        pixels = self.contract.pixel_coordinates
        p_count = tx.shape[0]
        chunk = self.policy.pulse_chunk_size
        image = jnp.zeros(self.contract.image_shape, dtype=jnp.complex128)

        for r0, r1, c0, c1 in self._tile_slices():
            tile_pix = pixels[r0:r1, c0:c1, :].reshape((-1, 3))
            acc = jnp.zeros((tile_pix.shape[0],), dtype=jnp.complex128)
            for p0 in range(0, p_count, chunk):
                p1 = min(p0 + chunk, p_count)
                tau, tau_ref = self._tile_delays(tx[p0:p1], rx[p0:p1], tile_pix)
                phasor = compensated_phasor(
                    freqs[None, :, None],
                    tau[:, None, :],
                    sign=1,
                    reference_delay_s=tau_ref[:, None, None],
                )
                acc = acc + ein.contract("pkn,pk->n", phasor, data_c[p0:p1])
            image = image.at[r0:r1, c0:c1].set(acc.reshape((r1 - r0, c1 - c0)))
        return image


@final
class SARImageAccumulator(StrictModule, NonTrainableState):
    """Functional streaming coherent SAR image accumulator (add/subtract/reset/snapshot)."""

    __strict_contract__ = True

    image: Complex[_RowDim, _ColDim]
    pulse_count: Int32[Scalar]
    contract_id: Identifier = eqx.field(static=True)

    @classmethod
    def empty(
        cls,
        shape: tuple[int, int],
        /,
        *,
        dtype: jnp.dtype = jnp.dtype(jnp.complex128),
        contract_id: str = "sar-accumulator",
    ) -> SARImageAccumulator:
        rows = positive_integer(shape[0], "shape[0]")
        cols = positive_integer(shape[1], "shape[1]")
        resolved = jnp.dtype(dtype)
        if not jnp.issubdtype(resolved, jnp.complexfloating):
            raise TypeError("SARImageAccumulator requires a complex floating dtype.")
        return cls(
            image=jnp.zeros((rows, cols), dtype=resolved),
            pulse_count=jnp.asarray(0, dtype=jnp.int32),
            contract_id=contract_id,
        )

    def add(self, delta_image: ArrayLike, num_pulses: int = 1, /) -> SARImageAccumulator:
        delta = jnp.asarray(delta_image, dtype=self.image.dtype)
        if delta.shape != self.image.shape:
            raise ValueError("delta_image shape must match accumulator image shape.")
        count = positive_integer(num_pulses, "num_pulses")
        return SARImageAccumulator(
            image=self.image + delta,
            pulse_count=self.pulse_count + jnp.asarray(count, dtype=jnp.int32),
            contract_id=self.contract_id,
        )

    def subtract(
        self, delta_image: ArrayLike, num_pulses: int = 1, /
    ) -> SARImageAccumulator:
        delta = jnp.asarray(delta_image, dtype=self.image.dtype)
        if delta.shape != self.image.shape:
            raise ValueError("delta_image shape must match accumulator image shape.")
        count = positive_integer(num_pulses, "num_pulses")
        return SARImageAccumulator(
            image=self.image - delta,
            pulse_count=jnp.maximum(
                self.pulse_count - jnp.asarray(count, dtype=jnp.int32),
                jnp.asarray(0, dtype=jnp.int32),
            ),
            contract_id=self.contract_id,
        )

    def reset(self) -> SARImageAccumulator:
        return SARImageAccumulator(
            image=jnp.zeros_like(self.image),
            pulse_count=jnp.asarray(0, dtype=jnp.int32),
            contract_id=self.contract_id,
        )

    def snapshot(self, *, normalize: bool = False) -> Array:
        if not isinstance(normalize, bool):
            raise TypeError("normalize must be a bool.")
        if not normalize:
            return self.image
        real_dtype = self.image.real.dtype
        denom = jnp.maximum(
            self.pulse_count.astype(real_dtype), jnp.asarray(1.0, dtype=real_dtype)
        )
        return self.image / denom.astype(self.image.dtype)


__all__ = [
    "SARAcquisitionContract",
    "SARAdmissionMode",
    "SARBackprojectionEvidence",
    "SARBackprojectionPlan",
    "SARBackprojectionPolicy",
    "SARBackprojectionRoute",
    "SARImageAccumulator",
    "SPEED_OF_LIGHT_MPS",
]
