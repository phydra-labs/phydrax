#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Trainable digital constellations, symbol mappers, and exact/max-log soft demappers."""

from __future__ import annotations

from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import fixed_field, ParameterOwner
from .._validation import positive_integer
from ..typing import checked, Complex, Dim, Identifier, Int32, parse, Size


type ConstellationKind = Literal["bpsk", "qpsk", "qam", "pam", "custom"]
type DemappingMode = Literal["exact-app", "max-log"]


class _SymbolCountDim(Dim):
    """Number of constellation points ``2**bits_per_symbol``."""


class _BitDim(Dim):
    """Bits per constellation symbol."""


def _gray_code_sequence(bits: int, /) -> np.ndarray:
    indices = np.arange(1 << bits, dtype=np.int32)
    return indices ^ (indices >> 1)


def _int_to_bit_table(integers: np.ndarray, bits: int, /) -> np.ndarray:
    shifts = np.arange(bits - 1, -1, -1, dtype=np.int32)
    return ((integers[:, None] >> shifts[None, :]) & 1).astype(np.int32)


def _bit_weights(bits_per_symbol: int, /) -> Array:
    return 1 << jnp.arange(bits_per_symbol - 1, -1, -1, dtype=jnp.int32)


def _binary_bits(values: Array, name: str, /) -> Array:
    if jnp.issubdtype(values.dtype, jnp.complexfloating):
        raise TypeError(f"{name} must contain real binary values.")
    if values.dtype == jnp.dtype(jnp.bool_):
        return values.astype(jnp.int32)
    return eqx.error_if(
        values.astype(jnp.int32),
        jnp.any((values != 0) & (values != 1)),
        f"{name} must contain only 0 and 1 values.",
    )


def _builtin_constellation(
    kind: ConstellationKind,
    bits_per_symbol: int,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    match kind:
        case "bpsk":
            if bits_per_symbol != 1:
                raise ValueError("bpsk requires bits_per_symbol == 1.")
            points = np.asarray([-1.0 + 0.0j, 1.0 + 0.0j], dtype=np.complex128)
            labels = np.asarray([[0], [1]], dtype=np.int32)
            return points, labels
        case "qpsk":
            if bits_per_symbol != 2:
                raise ValueError("qpsk requires bits_per_symbol == 2.")
            scale = 1.0 / np.sqrt(2.0)
            # Gray-coded QPSK: 00 -> (-1,-1), 01 -> (-1,+1), 11 -> (+1,+1), 10 -> (+1,-1)
            points = scale * np.asarray(
                [-1.0 - 1.0j, -1.0 + 1.0j, 1.0 - 1.0j, 1.0 + 1.0j],
                dtype=np.complex128,
            )
            labels = np.asarray([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int32)
            return points, labels
        case "pam":
            num_points = 1 << bits_per_symbol
            gray = _gray_code_sequence(bits_per_symbol)
            levels = 2 * np.arange(num_points, dtype=np.float64) - (num_points - 1)
            # Index points by natural binary order so symbol index == integer bit value.
            ordered_levels = np.empty(num_points, dtype=np.float64)
            ordered_levels[gray] = levels
            points = ordered_levels.astype(np.complex128)
            points = points / np.sqrt(np.mean(np.abs(points) ** 2))
            labels = _int_to_bit_table(
                np.arange(num_points, dtype=np.int32), bits_per_symbol
            )
            return points, labels
        case "qam":
            if bits_per_symbol < 2 or bits_per_symbol % 2 != 0:
                raise ValueError("qam requires an even bits_per_symbol >= 2.")
            half_bits = bits_per_symbol // 2
            side = 1 << half_bits
            gray = _gray_code_sequence(half_bits)
            levels = 2 * np.arange(side, dtype=np.float64) - (side - 1)
            pam_by_int = np.empty(side, dtype=np.float64)
            pam_by_int[gray] = levels
            num_points = 1 << bits_per_symbol
            idx = np.arange(num_points, dtype=np.int32)
            i_bits = idx >> half_bits
            q_bits = idx & (side - 1)
            points = pam_by_int[i_bits] + 1.0j * pam_by_int[q_bits]
            points = points / np.sqrt(np.mean(np.abs(points) ** 2))
            labels = _int_to_bit_table(idx, bits_per_symbol)
            return points, labels
        case "custom":
            raise ValueError("custom constellations must provide explicit points.")
        case _:
            assert_never(kind)


@final
class Constellation(StrictModule, ParameterOwner):
    """Trainable complex digital constellation supporting geometric shaping."""

    __strict_contract__ = True

    kind: ConstellationKind = eqx.field(static=True)
    bits_per_symbol: Size[_BitDim] = eqx.field(static=True)
    num_points: Size[_SymbolCountDim] = eqx.field(static=True)
    points: Complex[_SymbolCountDim]
    bit_labels: Int32[_SymbolCountDim, _BitDim] = fixed_field()
    center: bool = eqx.field(static=True)
    normalize_energy: bool = eqx.field(static=True)
    constellation_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        kind: ConstellationKind,
        bits_per_symbol: int,
        /,
        *,
        points: ArrayLike | None = None,
        bit_labels: ArrayLike | None = None,
        center: bool = True,
        normalize_energy: bool = True,
    ) -> None:
        resolved_kind = parse(kind, ConstellationKind, "kind")
        bps = positive_integer(bits_per_symbol, "bits_per_symbol")
        if not isinstance(center, bool) or not isinstance(normalize_energy, bool):
            raise TypeError("center and normalize_energy must be bools.")
        count = 1 << bps

        if resolved_kind == "custom":
            if points is None:
                raise ValueError("custom constellations require explicit points.")
            raw_pts = jnp.asarray(points)
            if raw_pts.ndim != 1 or raw_pts.shape[0] != count:
                raise ValueError(
                    f"points must have shape ({count},); got {raw_pts.shape}."
                )
            c_dtype = (
                jnp.dtype(jnp.complex64)
                if raw_pts.dtype in (jnp.dtype(jnp.float32), jnp.dtype(jnp.complex64))
                else jnp.dtype(jnp.complex128)
            )
            pts = raw_pts.astype(c_dtype)
            if bit_labels is None:
                labels = jnp.asarray(
                    _int_to_bit_table(np.arange(count, dtype=np.int32), bps),
                    dtype=jnp.int32,
                )
            else:
                labels = jnp.asarray(bit_labels)
                if labels.dtype != jnp.dtype(jnp.bool_) and not jnp.issubdtype(
                    labels.dtype, jnp.integer
                ):
                    raise TypeError("bit_labels must contain integer or boolean bits.")
        else:
            if points is not None or bit_labels is not None:
                raise ValueError(
                    "Built-in constellation kinds do not accept custom points or bit_labels."
                )
            pts_np, labels_np = _builtin_constellation(resolved_kind, bps)
            pts = jnp.asarray(pts_np, dtype=jnp.complex128)
            labels = jnp.asarray(labels_np, dtype=jnp.int32)

        if labels.shape != (count, bps):
            raise ValueError(
                f"bit_labels must have shape {(count, bps)}; got {labels.shape}."
            )
        if resolved_kind == "custom" and bit_labels is not None:
            labels = _binary_bits(labels, "bit_labels")
            labels_codes = jnp.sum(labels * _bit_weights(bps)[None, :], axis=-1)
            labels = eqx.error_if(
                labels,
                jnp.any(jnp.sort(labels_codes) != jnp.arange(count, dtype=jnp.int32)),
                "bit_labels must contain every label exactly once.",
            )
        self.kind = resolved_kind
        self.bits_per_symbol = bps
        self.num_points = count
        self.points = pts
        self.bit_labels = labels
        self.center = center
        self.normalize_energy = normalize_energy
        self.constellation_id = canonical_fingerprint(
            {
                "kind": "constellation",
                "constellation_kind": resolved_kind,
                "bits_per_symbol": bps,
                "center": center,
                "normalize_energy": normalize_energy,
            }
        )

    def normalized_points(self) -> Array:
        """Return centered and/or unit-energy constellation points preserving AD gradients."""
        pts = self.points
        real_dtype = pts.real.dtype
        if self.center:
            pts = pts - jnp.mean(pts)
        if self.normalize_energy:
            mean_power = jnp.mean(jnp.real(pts * jnp.conj(pts))).astype(real_dtype)
            safe_power = eqx.error_if(
                mean_power,
                mean_power <= jnp.asarray(0.0, dtype=real_dtype),
                "Cannot normalize a zero-energy constellation.",
            )
            pts = pts / jnp.sqrt(safe_power).astype(pts.dtype)
        return pts


@final
class ModulationMapperPlan(StrictModule):
    """Map bit streams ``(..., N * bits_per_symbol)`` to complex constellation symbols."""

    constellation: Constellation
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(self, constellation: Constellation, /) -> None:
        self.constellation = constellation
        self.plan_id = canonical_fingerprint(
            {
                "kind": "modulation-mapper-plan",
                "constellation_id": constellation.constellation_id,
            }
        )

    def map_bits(self, bits: ArrayLike, /) -> Array:
        """Map binary bits ``(..., num_bits)`` to complex symbols ``(..., num_symbols)``."""
        raw = jnp.asarray(bits)
        if raw.ndim < 1:
            raise ValueError("bits must have at least one axis.")
        bps = self.constellation.bits_per_symbol
        if raw.shape[-1] == 0 or raw.shape[-1] % bps != 0:
            raise ValueError(
                f"Trailing bit length ({raw.shape[-1]}) must be a positive multiple of bits_per_symbol ({bps})."
            )
        bit_int = _binary_bits(raw, "bits")
        grouped = bit_int.reshape((*raw.shape[:-1], raw.shape[-1] // bps, bps))
        bit_weights = _bit_weights(bps)
        weights = bit_weights.reshape((1,) * (grouped.ndim - 1) + (bps,))
        symbol_indices = jnp.sum(grouped * weights, axis=-1)
        # Look up by matching integer label index (built-in tables are natural-order indexed).
        points = self.constellation.normalized_points()
        label_codes = jnp.sum(
            self.constellation.bit_labels * bit_weights[None, :], axis=-1
        )
        reorder = jnp.argsort(label_codes)
        ordered_points = points[reorder]
        return ordered_points[symbol_indices]


@final
class SoftDemapperPlan(StrictModule):
    """Exact-APP and max-log soft-bit LLR demapper with optional BICM-ID priors."""

    constellation: Constellation
    mode: DemappingMode = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        constellation: Constellation,
        /,
        *,
        mode: DemappingMode = "exact-app",
    ) -> None:
        resolved_mode = parse(mode, DemappingMode, "mode")
        self.constellation = constellation
        self.mode = resolved_mode
        self.plan_id = canonical_fingerprint(
            {
                "kind": "soft-demapper-plan",
                "constellation_id": constellation.constellation_id,
                "mode": resolved_mode,
            }
        )

    def demap(
        self,
        received: ArrayLike,
        noise_variance: ArrayLike,
        /,
        *,
        prior_llrs: ArrayLike | None = None,
        return_extrinsic: bool = False,
    ) -> Array:
        """Compute per-bit LLRs ``log(P(b=1|y) / P(b=0|y))`` of shape ``(..., num_symbols * bps)``."""
        if not isinstance(return_extrinsic, bool):
            raise TypeError("return_extrinsic must be a bool.")
        y = jnp.asarray(received)
        if y.ndim < 1:
            raise ValueError("received must have at least one axis.")
        points = self.constellation.normalized_points()
        real_dtype = (
            y.real.dtype if jnp.issubdtype(y.dtype, jnp.inexact) else points.real.dtype
        )
        complex_dtype = (
            jnp.dtype(jnp.complex128)
            if real_dtype == jnp.dtype(jnp.float64)
            else jnp.dtype(jnp.complex64)
        )
        y_c = y.astype(complex_dtype)
        pts = points.astype(complex_dtype)
        bps = self.constellation.bits_per_symbol
        count = self.constellation.num_points

        n0 = jnp.asarray(noise_variance, dtype=real_dtype)
        n0 = eqx.error_if(
            n0,
            ~jnp.all(jnp.isfinite(n0))
            | jnp.any(n0 <= jnp.asarray(0.0, dtype=real_dtype)),
            "noise_variance must be finite and strictly positive.",
        )
        n0_b = jnp.broadcast_to(n0, y_c.shape)

        # Squared Euclidean distance |y - x_s|^2 -> shape (*y.shape, M).
        diff = y_c[..., None] - pts.reshape((1,) * y_c.ndim + (count,))
        sq_dist = jnp.real(diff * jnp.conj(diff)).astype(real_dtype)
        metrics = -sq_dist / n0_b[..., None]

        labels = self.constellation.bit_labels.astype(real_dtype)  # (M, bps)
        priors_grouped: Array | None = None
        if prior_llrs is not None:
            raw_prior = jnp.asarray(prior_llrs, dtype=real_dtype)
            expected_shape = (*y_c.shape[:-1], y_c.shape[-1] * bps)
            if raw_prior.shape != expected_shape:
                raise ValueError(
                    f"prior_llrs must have shape {expected_shape}; got {raw_prior.shape}."
                )
            priors_grouped = raw_prior.reshape((*y_c.shape, bps))
            # Add sum_j b_{s,j} * L_a(b_j) to each symbol metric.
            prior_contrib = priors_grouped @ labels.T  # (*y.shape, M)
            metrics = metrics + prior_contrib

        bit_is_one = self.constellation.bit_labels == 1  # (M, bps)
        neg_inf = jnp.asarray(-jnp.inf, dtype=real_dtype)
        metrics_exp = metrics[..., :, None]  # (*y.shape, M, 1)
        mask_one = bit_is_one.reshape((1,) * y_c.ndim + (count, bps))
        one_metrics = jnp.where(mask_one, metrics_exp, neg_inf)
        zero_metrics = jnp.where(~mask_one, metrics_exp, neg_inf)

        match self.mode:
            case "exact-app":
                llrs = jax.scipy.special.logsumexp(
                    one_metrics, axis=-2
                ) - jax.scipy.special.logsumexp(zero_metrics, axis=-2)
            case "max-log":
                llrs = jnp.max(one_metrics, axis=-2) - jnp.max(zero_metrics, axis=-2)
            case _:
                assert_never(self.mode)

        if return_extrinsic and priors_grouped is not None:
            llrs = llrs - priors_grouped

        return llrs.reshape((*y_c.shape[:-1], y_c.shape[-1] * bps))


__all__ = [
    "Constellation",
    "ConstellationKind",
    "DemappingMode",
    "ModulationMapperPlan",
    "SoftDemapperPlan",
]
