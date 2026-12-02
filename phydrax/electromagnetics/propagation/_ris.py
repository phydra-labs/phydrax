#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Programmable reconfigurable metasurfaces (RIS) and Fourier-modal (RCWA) bridge.

Implements differentiable 2D planar/aperture metasurface models with continuous
or straight-through-estimator (STE) quantized 2x2 polarimetric reflection and
transmission tensors, exact Physical Optics / Huygens reradiation kernels for
``TX -> RIS -> RX`` transport in ``exp(-i omega t)`` using error-free carrier
phasors, and direct multiscale lowering from Phydrax's Fourier-modal Maxwell
solver (:mod:`phydrax.solver.maxwell.fourier_modal`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._numerics._error_free import compensated_phasor
from ..._strict import StrictModule
from ..._trainable import fixed_field, NonTrainableState, ParameterOwner
from ..._validation import nonnegative_integer, positive_finite_float, positive_integer
from ...ein import contract
from ...solver.maxwell.fourier_modal._runtime import FourierModalSolveResult
from ...typing import (
    checked,
    Complex128,
    ConvertibleToArray,
    Dim,
    Float64,
    parse,
    Scalar,
    Size,
)
from ._materials import SPEED_OF_LIGHT_M_S


type MetasurfaceMode = Literal["reflective", "transmissive", "reflective-transmissive"]
type RISPathMode = Literal["reflective", "transmissive"]
type PhaseQuantizationMode = Literal["continuous", "ste-quantized"]
type MetasurfacePortSide = Literal["left", "right"]


class RISCellUDim(Dim, minimum=1):
    """Number of metasurface unit cells along local U axis."""


class RISCellVDim(Dim, minimum=1):
    """Number of metasurface unit cells along local V axis."""


class MetasurfaceAngleDim(Dim, minimum=1):
    """Incidence-angle table samples lowered from Fourier-modal Maxwell solves."""


def _normalize3(vec: Array, /) -> Array:
    norm = jnp.sqrt(
        jnp.maximum(
            jnp.sum(vec * vec, axis=-1, keepdims=True),
            jnp.asarray(1.0e-30, dtype=jnp.float64),
        )
    )
    return vec / norm


def _safe_arccos(x: Array, /) -> Array:
    """Differentiable ``arccos`` preserving exact endpoints without ``inf`` gradients."""
    one = jnp.asarray(1.0, dtype=jnp.float64)
    eps = jnp.asarray(1.0e-15, dtype=jnp.float64)
    interior = jnp.abs(x) < (one - eps)
    safe_x = jnp.where(interior, x, jnp.asarray(0.0, dtype=jnp.float64))
    endpoint = jnp.where(
        x >= jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(math.pi, dtype=jnp.float64),
    )
    return jnp.where(interior, jnp.arccos(safe_x), endpoint)


@final
class MetasurfaceScatteringTable(StrictModule, NonTrainableState):
    """Angle-indexed 2x2 polarimetric ``(TE, TM)`` reflection/transmission table."""

    __strict_contract__ = True

    incidence_angles_rad: Float64[MetasurfaceAngleDim]
    reflection_matrices: Complex128[MetasurfaceAngleDim, Literal[2], Literal[2]]
    transmission_matrices: Complex128[MetasurfaceAngleDim, Literal[2], Literal[2]]
    frequency_hz: Float64[Scalar]
    order_index: int = eqx.field(static=True)
    side: MetasurfacePortSide = eqx.field(static=True)
    angle_count: Size[MetasurfaceAngleDim] = eqx.field(static=True)
    table_id: str = eqx.field(static=True)

    def __init__(
        self,
        incidence_angles_rad: ArrayLike,
        reflection_matrices: ArrayLike,
        transmission_matrices: ArrayLike,
        /,
        *,
        frequency_hz: ArrayLike,
        order_index: int = 0,
        side: MetasurfacePortSide = "left",
    ) -> None:
        side_ = parse(side, MetasurfacePortSide, "side")
        order_ = nonnegative_integer(order_index, "order_index")
        angles = np.asarray(incidence_angles_rad, dtype=np.float64)
        refl = np.asarray(reflection_matrices, dtype=np.complex128)
        trans = np.asarray(transmission_matrices, dtype=np.complex128)
        freq = np.asarray(frequency_hz, dtype=np.float64)
        if angles.ndim != 1 or angles.shape[0] < 1 or not np.all(np.isfinite(angles)):
            raise ValueError("incidence_angles_rad must be a non-empty finite 1D array.")
        if freq.ndim != 0 or not np.isfinite(freq) or float(freq) <= 0.0:
            raise ValueError("frequency_hz must be a positive finite scalar.")
        n_ang = angles.shape[0]
        if refl.shape != (n_ang, 2, 2) or trans.shape != (n_ang, 2, 2):
            raise ValueError(
                f"reflection_matrices and transmission_matrices must have shape ({n_ang}, 2, 2)."
            )
        if not (np.all(np.isfinite(refl)) and np.all(np.isfinite(trans))):
            raise ValueError("Scattering matrices must be finite.")
        perm = np.argsort(angles)
        angles_sorted = angles[perm]
        refl_sorted = refl[perm]
        trans_sorted = trans[perm]
        if n_ang > 1 and np.any(np.diff(angles_sorted) <= 0.0):
            raise ValueError("incidence_angles_rad must contain distinct angles.")

        self.incidence_angles_rad = jnp.asarray(angles_sorted, dtype=jnp.float64)
        self.reflection_matrices = jnp.asarray(refl_sorted, dtype=jnp.complex128)
        self.transmission_matrices = jnp.asarray(trans_sorted, dtype=jnp.complex128)
        self.frequency_hz = jnp.asarray(freq, dtype=jnp.float64)
        self.order_index = order_
        self.side = side_
        self.angle_count = n_ang
        self.table_id = canonical_fingerprint(
            {
                "kind": "metasurface-scattering-table",
                "order_index": order_,
                "side": side_,
                "frequency_hz": float(freq),
                "arrays": array_tree_fingerprint(
                    {"angles": angles_sorted, "r": refl_sorted, "t": trans_sorted}
                ),
            }
        )

    def evaluate(self, incidence_angle_rad: ArrayLike, /) -> tuple[Array, Array]:
        """Linearly interpolate 2x2 ``(reflection, transmission)`` matrices at ``theta``."""
        theta = jnp.asarray(incidence_angle_rad, dtype=jnp.float64)
        n_a = self.angle_count
        if n_a == 1:
            r_out = jnp.broadcast_to(self.reflection_matrices[0], (*theta.shape, 2, 2))
            t_out = jnp.broadcast_to(self.transmission_matrices[0], (*theta.shape, 2, 2))
            return r_out, t_out
        t_clamped = jnp.clip(
            theta, self.incidence_angles_rad[0], self.incidence_angles_rad[-1]
        )
        i1 = jnp.clip(
            jnp.searchsorted(self.incidence_angles_rad, t_clamped, side="right"),
            jnp.int32(1),
            jnp.int32(n_a - 1),
        )
        i0 = i1 - jnp.int32(1)
        dt = jnp.maximum(
            self.incidence_angles_rad[i1] - self.incidence_angles_rad[i0],
            jnp.asarray(1.0e-15, dtype=jnp.float64),
        )
        w = ((t_clamped - self.incidence_angles_rad[i0]) / dt).astype(jnp.complex128)
        one_c = jnp.asarray(1.0 + 0.0j, dtype=jnp.complex128)
        r_mat = (one_c - w[..., None, None]) * self.reflection_matrices[i0] + w[
            ..., None, None
        ] * self.reflection_matrices[i1]
        t_mat = (one_c - w[..., None, None]) * self.transmission_matrices[i0] + w[
            ..., None, None
        ] * self.transmission_matrices[i1]
        return r_mat, t_mat


def metasurface_table_from_fourier_modal(
    results: Sequence[FourierModalSolveResult],
    incidence_angles_rad: ConvertibleToArray,
    /,
    *,
    frequency_hz: ArrayLike,
    order_index: int = 0,
    side: MetasurfacePortSide = "left",
) -> MetasurfaceScatteringTable:
    """Lower Fourier-modal (RCWA) Maxwell scattering solves into a metasurface table.

    Extracts the exact 2x2 ``(TE, TM)`` diffraction-order reflection and
    transmission submatrices from each :class:`FourierModalSolveResult` port
    scattering operator (``s21``/``s11`` on ``"left"``, ``s12``/``s22`` on ``"right"``).
    """
    side_ = parse(side, MetasurfacePortSide, "side")
    order_ = nonnegative_integer(order_index, "order_index")
    result_tuple = tuple(results)
    if not result_tuple:
        raise ValueError("At least one FourierModalSolveResult is required.")
    for item in result_tuple:
        if not isinstance(item, FourierModalSolveResult):
            raise TypeError(
                f"results entries must be FourierModalSolveResult; got {type(item).__name__}."
            )
    angles = np.asarray(incidence_angles_rad, dtype=np.float64)
    if angles.shape != (len(result_tuple),):
        raise ValueError(
            f"incidence_angles_rad must have shape ({len(result_tuple)},); got {angles.shape}."
        )

    lo = 2 * order_
    hi = lo + 2
    refl_list: list[np.ndarray] = []
    trans_list: list[np.ndarray] = []
    for res in result_tuple:
        block_size = res.scattering.block_size
        if hi > block_size:
            raise ValueError(
                f"order_index={order_} requires at least {hi} port modes; got {block_size}."
            )
        match side_:
            case "left":
                r_mat = np.asarray(
                    res.scattering.s21.matrix[lo:hi, lo:hi], dtype=np.complex128
                )
                t_mat = np.asarray(
                    res.scattering.s11.matrix[lo:hi, lo:hi], dtype=np.complex128
                )
            case "right":
                r_mat = np.asarray(
                    res.scattering.s12.matrix[lo:hi, lo:hi], dtype=np.complex128
                )
                t_mat = np.asarray(
                    res.scattering.s22.matrix[lo:hi, lo:hi], dtype=np.complex128
                )
            case _ as unreachable:
                assert_never(unreachable)
        refl_list.append(r_mat)
        trans_list.append(t_mat)
    return MetasurfaceScatteringTable(
        angles,
        np.stack(refl_list, axis=0),
        np.stack(trans_list, axis=0),
        frequency_hz=frequency_hz,
        order_index=order_,
        side=side_,
    )


def _ste_quantize_phase(phases_rad: Array, bits: int, /) -> Array:
    """Straight-through-estimator uniform phase quantization over ``[0, 2*pi)``."""
    levels = float(1 << bits)
    step = jnp.asarray(2.0 * math.pi / levels, dtype=jnp.float64)
    wrapped = jnp.mod(phases_rad, jnp.asarray(2.0 * math.pi, dtype=jnp.float64))
    quantized = jnp.round(wrapped / step) * step
    return phases_rad + jax.lax.stop_gradient(quantized - phases_rad)


@final
class ProgrammableMetasurface(StrictModule, ParameterOwner):
    """Differentiable reconfigurable intelligent surface / programmable metasurface.

    Carries a 2D aperture grid ``(num_cells_u, num_cells_v)`` with trainable
    2x2 polarimetric cell reflection/transmission profiles ``Gamma(u, v)``,
    optional STE discrete phase quantization, and optional RCWA unit-cell
    angular modulation via :class:`MetasurfaceScatteringTable`.
    """

    __strict_contract__ = True

    center: Float64[Literal[3]] = fixed_field()
    orientation: Float64[Literal[3], Literal[3]] = fixed_field()
    cell_positions: Float64[RISCellUDim, RISCellVDim, Literal[3]] = fixed_field()
    cell_spacing_u_m: Float64[Scalar] = fixed_field()
    cell_spacing_v_m: Float64[Scalar] = fixed_field()
    reflection_amplitudes: Float64[RISCellUDim, RISCellVDim, Literal[2], Literal[2]]
    reflection_phases_rad: Float64[RISCellUDim, RISCellVDim, Literal[2], Literal[2]]
    transmission_amplitudes: Float64[RISCellUDim, RISCellVDim, Literal[2], Literal[2]]
    transmission_phases_rad: Float64[RISCellUDim, RISCellVDim, Literal[2], Literal[2]]
    scattering_table: MetasurfaceScatteringTable | None = fixed_field()
    num_cells_u: Size[RISCellUDim] = eqx.field(static=True)
    num_cells_v: Size[RISCellVDim] = eqx.field(static=True)
    mode: MetasurfaceMode = eqx.field(static=True)
    quantization_mode: PhaseQuantizationMode = eqx.field(static=True)
    phase_bits: int | None = eqx.field(static=True)
    name: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        center: ConvertibleToArray,
        *,
        num_cells_u: int,
        num_cells_v: int,
        cell_spacing_u_m: float,
        cell_spacing_v_m: float,
        orientation: ConvertibleToArray | None = None,
        reflection_amplitudes: ConvertibleToArray | None = None,
        reflection_phases_rad: ConvertibleToArray | None = None,
        transmission_amplitudes: ConvertibleToArray | None = None,
        transmission_phases_rad: ConvertibleToArray | None = None,
        scattering_table: MetasurfaceScatteringTable | None = None,
        mode: MetasurfaceMode = "reflective",
        quantization_mode: PhaseQuantizationMode = "continuous",
        phase_bits: int | None = None,
        name: str = "ris",
    ) -> None:
        nu = positive_integer(num_cells_u, "num_cells_u")
        nv = positive_integer(num_cells_v, "num_cells_v")
        du = positive_finite_float(cell_spacing_u_m, "cell_spacing_u_m")
        dv = positive_finite_float(cell_spacing_v_m, "cell_spacing_v_m")
        mode_ = parse(mode, MetasurfaceMode, "mode")
        qmode_ = parse(quantization_mode, PhaseQuantizationMode, "quantization_mode")
        if qmode_ == "ste-quantized":
            if phase_bits is None:
                raise ValueError(
                    "phase_bits is required when quantization_mode='ste-quantized'."
                )
            bits_: int | None = positive_integer(phase_bits, "phase_bits")
        else:
            bits_ = (
                None if phase_bits is None else positive_integer(phase_bits, "phase_bits")
            )
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a non-empty string.")

        ctr = jnp.asarray(center, dtype=jnp.float64)
        if ctr.shape != (3,):
            raise ValueError("center must have shape (3,).")
        if orientation is None:
            # Columns are (u_hat, v_hat, normal_hat): default panel in y-z facing +x.
            ori = jnp.asarray(
                [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=jnp.float64
            )
        else:
            ori = jnp.asarray(orientation, dtype=jnp.float64)
            if ori.shape != (3, 3):
                raise ValueError("orientation must have shape (3, 3).")

        us = (jnp.arange(nu, dtype=jnp.float64) - 0.5 * (nu - 1)) * du
        vs = (jnp.arange(nv, dtype=jnp.float64) - 0.5 * (nv - 1)) * dv
        u_hat = _normalize3(ori[:, 0])
        v_hat = _normalize3(ori[:, 1])
        positions = (
            ctr[None, None, :]
            + us[:, None, None] * u_hat[None, None, :]
            + vs[None, :, None] * v_hat[None, None, :]
        )

        eye2 = jnp.broadcast_to(jnp.eye(2, dtype=jnp.float64), (nu, nv, 2, 2))
        zeros2 = jnp.zeros((nu, nv, 2, 2), dtype=jnp.float64)
        r_amp = (
            eye2
            if reflection_amplitudes is None
            else jnp.broadcast_to(
                jnp.asarray(reflection_amplitudes, dtype=jnp.float64), (nu, nv, 2, 2)
            )
        )
        r_phi = (
            zeros2
            if reflection_phases_rad is None
            else jnp.broadcast_to(
                jnp.asarray(reflection_phases_rad, dtype=jnp.float64), (nu, nv, 2, 2)
            )
        )
        t_amp = (
            zeros2
            if transmission_amplitudes is None
            else jnp.broadcast_to(
                jnp.asarray(transmission_amplitudes, dtype=jnp.float64), (nu, nv, 2, 2)
            )
        )
        t_phi = (
            zeros2
            if transmission_phases_rad is None
            else jnp.broadcast_to(
                jnp.asarray(transmission_phases_rad, dtype=jnp.float64), (nu, nv, 2, 2)
            )
        )

        self.center = ctr
        self.orientation = ori
        self.cell_positions = positions
        self.cell_spacing_u_m = jnp.asarray(du, dtype=jnp.float64)
        self.cell_spacing_v_m = jnp.asarray(dv, dtype=jnp.float64)
        self.reflection_amplitudes = r_amp
        self.reflection_phases_rad = r_phi
        self.transmission_amplitudes = t_amp
        self.transmission_phases_rad = t_phi
        self.scattering_table = scattering_table
        self.num_cells_u = nu
        self.num_cells_v = nv
        self.mode = mode_
        self.quantization_mode = qmode_
        self.phase_bits = bits_
        self.name = name.strip()

    @classmethod
    def from_scattering_table(
        cls,
        table: MetasurfaceScatteringTable,
        center: ConvertibleToArray,
        *,
        num_cells_u: int,
        num_cells_v: int,
        cell_spacing_u_m: float,
        cell_spacing_v_m: float,
        orientation: ConvertibleToArray | None = None,
        reflection_phases_rad: ConvertibleToArray | None = None,
        mode: MetasurfaceMode = "reflective",
        name: str = "rcwa-ris",
    ) -> ProgrammableMetasurface:
        """Instantiate a programmable metasurface backed by an RCWA scattering table."""
        return cls(
            center,
            num_cells_u=num_cells_u,
            num_cells_v=num_cells_v,
            cell_spacing_u_m=cell_spacing_u_m,
            cell_spacing_v_m=cell_spacing_v_m,
            orientation=orientation,
            reflection_phases_rad=reflection_phases_rad,
            scattering_table=table,
            mode=mode,
            name=name,
        )

    def _effective_profile(self, amplitudes: Array, phases: Array, /) -> Array:
        match self.quantization_mode:
            case "continuous":
                phi = phases
            case "ste-quantized":
                if self.phase_bits is None:
                    raise RuntimeError(
                        "phase_bits must be set for ste-quantized metasurface."
                    )
                phi = _ste_quantize_phase(phases, self.phase_bits)
            case _ as unreachable:
                assert_never(unreachable)
        phasor = jax.lax.complex(jnp.cos(phi), jnp.sin(phi))
        return amplitudes.astype(jnp.complex128) * phasor

    def effective_reflection_jones(self) -> Array:
        """Return effective per-cell 2x2 complex reflection Jones tensors."""
        return self._effective_profile(
            self.reflection_amplitudes, self.reflection_phases_rad
        )

    def effective_transmission_jones(self) -> Array:
        """Return effective per-cell 2x2 complex transmission Jones tensors."""
        return self._effective_profile(
            self.transmission_amplitudes, self.transmission_phases_rad
        )

    def evaluate_po_reradiation(
        self,
        tx_position: ArrayLike,
        rx_position: ArrayLike,
        frequency_hz: ArrayLike,
        /,
        *,
        path_mode: RISPathMode = "reflective",
    ) -> Array:
        """Compute exact 3x3 world-frame Huygens/PO reradiation dyadic for ``TX -> RIS -> RX``.

        Normalized in Friis amplitude units ``(-i / 4*pi) * sum_{u,v} sqrt(cos_i * cos_s)
        * dA / (r_i * r_s) * G_{uv} * exp(+i k (r_i + r_s))`` so that an infinite
        uniform mirror reproduces the exact specular Friis amplitude and a finite
        broadside aperture reproduces the exact bistatic radar equation ``4*pi*A^2/lambda^2``.
        """
        pmode = parse(path_mode, RISPathMode, "path_mode")
        tx = jnp.asarray(tx_position, dtype=jnp.float64)
        rx = jnp.asarray(rx_position, dtype=jnp.float64)
        freq = jnp.asarray(frequency_hz, dtype=jnp.float64)
        u_hat = _normalize3(self.orientation[:, 0])
        v_hat = _normalize3(self.orientation[:, 1])
        n_hat = _normalize3(self.orientation[:, 2])

        d_in = self.cell_positions - tx[None, None, :]
        d_out = rx[None, None, :] - self.cell_positions
        r_in = jnp.sqrt(jnp.maximum(jnp.sum(d_in * d_in, axis=-1), jnp.asarray(1.0e-24)))
        r_out = jnp.sqrt(
            jnp.maximum(jnp.sum(d_out * d_out, axis=-1), jnp.asarray(1.0e-24))
        )
        k_in = d_in / r_in[..., None]
        k_out = d_out / r_out[..., None]

        zero = jnp.asarray(0.0, dtype=jnp.float64)
        one = jnp.asarray(1.0, dtype=jnp.float64)
        cos_i = jnp.clip(-jnp.sum(k_in * n_hat[None, None, :], axis=-1), zero, one)
        match pmode:
            case "reflective":
                cos_s = jnp.clip(
                    jnp.sum(k_out * n_hat[None, None, :], axis=-1), zero, one
                )
                gamma = self.effective_reflection_jones()
            case "transmissive":
                cos_s = jnp.clip(
                    -jnp.sum(k_out * n_hat[None, None, :], axis=-1), zero, one
                )
                gamma = self.effective_transmission_jones()
            case _ as unreachable:
                assert_never(unreachable)

        if self.scattering_table is not None:
            theta_i = _safe_arccos(jnp.clip(cos_i, zero, one))
            r_tab, t_tab = self.scattering_table.evaluate(theta_i)
            tab_mat = r_tab if pmode == "reflective" else t_tab
            gamma = contract("uvij,uvjk->uvik", tab_mat, gamma)

        obliq_sq = cos_i * cos_s
        obliq = jnp.where(
            obliq_sq > zero,
            jnp.sqrt(jnp.maximum(obliq_sq, jnp.asarray(1.0e-30, dtype=jnp.float64))),
            zero,
        )
        cell_area = self.cell_spacing_u_m * self.cell_spacing_v_m
        delay_s = (r_in + r_out) / jnp.asarray(SPEED_OF_LIGHT_M_S, dtype=jnp.float64)
        phasor = compensated_phasor(freq, delay_s, sign=1)
        weight = (
            jnp.asarray(-1.0j / (4.0 * math.pi), dtype=jnp.complex128)
            * (obliq * cell_area / (r_in * r_out)).astype(jnp.complex128)
            * phasor
        )
        # Map cell local 2x2 tangential (u_hat, v_hat) Jones matrix to 3x3 world dyadic.
        basis = jnp.stack((u_hat, v_hat), axis=-1).astype(jnp.complex128)  # (3, 2)
        weighted_gamma = jnp.sum(weight[..., None, None] * gamma, axis=(0, 1))  # (2, 2)
        dyadic = basis @ weighted_gamma @ basis.T
        # Project transverse to incident and outgoing center directions to preserve transversality.
        k_in_c = _normalize3(self.center - tx).astype(jnp.complex128)
        k_out_c = _normalize3(rx - self.center).astype(jnp.complex128)
        eye3 = jnp.eye(3, dtype=jnp.complex128)
        p_out = eye3 - jnp.outer(k_out_c, k_out_c)
        p_in = eye3 - jnp.outer(k_in_c, k_in_c)
        return p_out @ dyadic @ p_in


__all__ = [
    "MetasurfaceAngleDim",
    "MetasurfaceMode",
    "MetasurfacePortSide",
    "MetasurfaceScatteringTable",
    "PhaseQuantizationMode",
    "ProgrammableMetasurface",
    "RISCellUDim",
    "RISCellVDim",
    "RISPathMode",
    "metasurface_table_from_fourier_modal",
]
