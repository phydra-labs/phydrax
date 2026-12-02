#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Polar code specifications, differentiable butterfly BP, and compiled Fast-SSC/CRC-SCL."""

from __future__ import annotations

from collections.abc import Sequence
from enum import IntEnum
from math import isfinite
from numbers import Integral
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..typing import Bool, checked, Dim, Int32, parse, Size


class PolarBlockDim(Dim):
    """Polar codeword block length N = 2^n."""


class PolarInfoDim(Dim):
    """Number of unfrozen bit positions (payload + optional CRC)."""


class PolarOpDim(Dim):
    """Number of host-compiled Fast-SSC / Fast-SSCL tree operations."""


type PolarBPBoxplusRule = Literal["exact", "min-sum"]


class PolarOpKind(IntEnum):
    """Compiled Fast-SSC / Fast-SSCL polar tree operation codes."""

    DESCEND_LEFT = 0
    DESCEND_RIGHT = 1
    COMBINE = 2
    LEAF_R0 = 3
    LEAF_R1 = 4
    LEAF_REP = 5
    LEAF_SPC = 6


def _validate_power_of_two(name: str, value: int, /) -> tuple[int, int]:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < 2 or (value & (value - 1)) != 0:
        raise ValueError(f"{name} must be a power of two >= 2; got {value}.")
    return value, value.bit_length() - 1


def _validate_crc_polynomial(poly: Sequence[int], /) -> tuple[int, ...]:
    if any(not isinstance(c, Integral) or c not in (0, 1) for c in poly):
        raise ValueError("crc_polynomial coefficients must be binary (0 or 1).")
    coeffs = tuple(int(c) for c in poly)
    if not coeffs:
        return ()
    if len(coeffs) < 2:
        raise ValueError(
            "crc_polynomial must have degree >= 1 (at least 2 coefficients)."
        )
    if coeffs[0] != 1 or coeffs[-1] != 1:
        raise ValueError("crc_polynomial must start and end with 1.")
    return coeffs


def _crc_generator_matrix(payload_bits: int, poly: tuple[int, ...]) -> np.ndarray:
    """Host GF(2) CRC remainder matrix G_crc of shape (payload_bits, crc_len)."""
    crc_len = len(poly) - 1
    if crc_len <= 0:
        return np.zeros((payload_bits, 0), dtype=np.int32)
    matrix = np.zeros((payload_bits, crc_len), dtype=np.int32)
    gen = np.asarray(poly[1:], dtype=np.int32)
    reg = gen.copy()
    # The last payload impulse enters an empty register. Earlier impulses
    # differ only by one additional zero clock per row.
    for bit_idx in range(payload_bits - 1, -1, -1):
        matrix[bit_idx] = reg
        feedback = reg[0]
        reg[:-1] = reg[1:]
        reg[-1] = 0
        if feedback:
            reg ^= gen
    return matrix


@final
class PolarCodeSpec(StrictModule, NonTrainableState):
    """Frozen-mask and optional CRC specification for natural-order Arıkan polar codes."""

    __strict_contract__ = True

    frozen_mask: Bool[PolarBlockDim]
    info_indices: Int32[PolarInfoDim]
    crc_matrix: Array
    block_length: Size[PolarBlockDim] = eqx.field(static=True)
    num_unfrozen_bits: Size[PolarInfoDim] = eqx.field(static=True)
    stage_count: int = eqx.field(static=True)
    crc_polynomial: tuple[int, ...] = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        frozen_mask: ArrayLike,
        /,
        *,
        crc_polynomial: Sequence[int] = (),
    ) -> None:
        host = np.asarray(frozen_mask, dtype=np.bool_)
        if host.ndim != 1:
            raise ValueError("frozen_mask must be a 1D boolean array.")
        block_length, stages = _validate_power_of_two("block_length", host.shape[0])
        info_idx = np.flatnonzero(~host).astype(np.int32)
        if info_idx.size < 1:
            raise ValueError("PolarCodeSpec must have at least one unfrozen bit.")
        poly = _validate_crc_polynomial(crc_polynomial)
        crc_len = max(len(poly) - 1, 0)
        if crc_len >= info_idx.size:
            raise ValueError(
                f"CRC length {crc_len} must be strictly less than unfrozen count {info_idx.size}."
            )
        payload_bits = info_idx.size - crc_len
        crc_mat = _crc_generator_matrix(payload_bits, poly)
        self.frozen_mask = jnp.asarray(host, dtype=jnp.bool_)
        self.info_indices = jnp.asarray(info_idx, dtype=jnp.int32)
        self.crc_matrix = jnp.asarray(crc_mat, dtype=jnp.int32)
        self.block_length = block_length
        self.num_unfrozen_bits = info_idx.size
        self.stage_count = stages
        self.crc_polynomial = poly
        self.spec_id = canonical_fingerprint(
            {
                "kind": "polar-code-spec",
                "block_length": block_length,
                "frozen_mask": host.tolist(),
                "crc_polynomial": list(poly),
            }
        )

    @property
    def crc_length(self) -> int:
        return max(len(self.crc_polynomial) - 1, 0)

    @property
    def payload_bits(self) -> int:
        return self.num_unfrozen_bits - self.crc_length


def polar_code_from_bhattacharyya(
    block_length: int,
    payload_bits: int,
    /,
    *,
    design_snr_db: float = 0.0,
    crc_polynomial: Sequence[int] = (),
) -> PolarCodeSpec:
    """Build a PolarCodeSpec using recursive Bhattacharyya parameter bounds."""
    n_len, stages = _validate_power_of_two("block_length", block_length)
    poly = _validate_crc_polynomial(crc_polynomial)
    crc_len = max(len(poly) - 1, 0)
    if (
        isinstance(payload_bits, bool)
        or not isinstance(payload_bits, int)
        or payload_bits < 1
    ):
        raise ValueError("payload_bits must be a positive integer.")
    total_unfrozen = payload_bits + crc_len
    if total_unfrozen > n_len:
        raise ValueError(
            f"payload_bits + crc_length ({total_unfrozen}) exceeds block_length ({n_len})."
        )
    if not isfinite(float(design_snr_db)):
        raise ValueError("design_snr_db must be finite.")
    z_init = float(np.exp(-(10.0 ** (float(design_snr_db) / 10.0))))
    z_vals = np.asarray([z_init], dtype=np.float64)
    for _ in range(stages):
        left = np.minimum(2.0 * z_vals - z_vals * z_vals, 1.0)
        right = z_vals * z_vals
        z_vals = np.stack([left, right], axis=-1).reshape((-1,))
    order = np.argsort(z_vals, kind="mergesort")
    frozen = np.ones((n_len,), dtype=np.bool_)
    frozen[order[:total_unfrozen]] = False
    return PolarCodeSpec(frozen, crc_polynomial=poly)


def polar_code_from_reed_muller(
    block_length: int,
    payload_bits: int,
    /,
    *,
    crc_polynomial: Sequence[int] = (),
) -> PolarCodeSpec:
    """Build a PolarCodeSpec ranking channels by Reed-Muller binary Hamming weight."""
    n_len, _ = _validate_power_of_two("block_length", block_length)
    poly = _validate_crc_polynomial(crc_polynomial)
    crc_len = max(len(poly) - 1, 0)
    if (
        isinstance(payload_bits, bool)
        or not isinstance(payload_bits, int)
        or payload_bits < 1
    ):
        raise ValueError("payload_bits must be a positive integer.")
    total_unfrozen = payload_bits + crc_len
    if total_unfrozen > n_len:
        raise ValueError(
            f"payload_bits + crc_length ({total_unfrozen}) exceeds block_length ({n_len})."
        )
    ranked = sorted(range(n_len), key=lambda idx: (idx.bit_count(), idx), reverse=True)
    frozen = np.ones((n_len,), dtype=np.bool_)
    frozen[ranked[:total_unfrozen]] = False
    return PolarCodeSpec(frozen, crc_polynomial=poly)


def polar_code_from_reliability(
    block_length: int,
    payload_bits: int,
    reliability_order: Sequence[int],
    /,
    *,
    crc_polynomial: Sequence[int] = (),
) -> PolarCodeSpec:
    """Build a PolarCodeSpec from an ascending reliability-ordered channel permutation."""
    n_len, _ = _validate_power_of_two("block_length", block_length)
    poly = _validate_crc_polynomial(crc_polynomial)
    crc_len = max(len(poly) - 1, 0)
    if (
        isinstance(payload_bits, bool)
        or not isinstance(payload_bits, int)
        or payload_bits < 1
    ):
        raise ValueError("payload_bits must be a positive integer.")
    total_unfrozen = payload_bits + crc_len
    if total_unfrozen > n_len:
        raise ValueError(
            f"payload_bits + crc_length ({total_unfrozen}) exceeds block_length ({n_len})."
        )
    if any(isinstance(v, bool) or not isinstance(v, Integral) for v in reliability_order):
        raise TypeError("reliability_order must contain integer indices.")
    order = [int(v) for v in reliability_order]
    if len(order) != n_len or set(order) != set(range(n_len)):
        raise ValueError("reliability_order must be a permutation of 0..block_length-1.")
    frozen = np.ones((n_len,), dtype=np.bool_)
    frozen[order[n_len - total_unfrozen :]] = False
    return PolarCodeSpec(frozen, crc_polynomial=poly)


def polar_transform(bits: Array, stage_count: int, /) -> Array:
    """Apply natural-order Arikan butterfly transform G_N = F^(⊗n) over GF(2)."""
    current = bits.astype(jnp.int32) % 2
    batch_shape = current.shape[:-1]
    n_len = current.shape[-1]
    for stage in range(stage_count):
        stride = 1 << stage
        reshaped = current.reshape(batch_shape + (n_len // (2 * stride), 2, stride))
        top = reshaped[..., 0, :] ^ reshaped[..., 1, :]
        bot = reshaped[..., 1, :]
        current = jnp.stack([top, bot], axis=-2).reshape(batch_shape + (n_len,))
    return current


@checked
def polar_encode(
    spec: PolarCodeSpec,
    payload_bits: ArrayLike,
    /,
) -> Array:
    """Encode payload bits (with automatic CRC attachment when configured) into codewords."""
    bits = jnp.asarray(payload_bits, dtype=jnp.int32) % 2
    if bits.ndim < 1 or bits.shape[-1] != spec.payload_bits:
        raise ValueError(
            f"payload_bits must end with length {spec.payload_bits}; got {bits.shape}."
        )
    batch_shape = bits.shape[:-1]
    if spec.crc_length > 0:
        crc_bits = (bits @ spec.crc_matrix) % 2
        unfrozen = jnp.concatenate([bits, crc_bits], axis=-1)
    else:
        unfrozen = bits
    u_vec = jnp.zeros(batch_shape + (spec.block_length,), dtype=jnp.int32)
    u_vec = u_vec.at[..., spec.info_indices].set(unfrozen)
    return polar_transform(u_vec, spec.stage_count)


def _check_crc_bits(spec: PolarCodeSpec, unfrozen_bits: Array, /) -> Array:
    if spec.crc_length == 0:
        return jnp.ones(unfrozen_bits.shape[:-1], dtype=jnp.bool_)
    payload = unfrozen_bits[..., : spec.payload_bits]
    received_crc = unfrozen_bits[..., spec.payload_bits :]
    expected_crc = (payload @ spec.crc_matrix) % 2
    return jnp.all(received_crc == expected_crc, axis=-1)


def _boxplus_pair(
    a: Array, b: Array, rule: PolarBPBoxplusRule, llr_clip: float, min_sum_scale: float
) -> Array:
    dtype = a.dtype
    match rule:
        case "exact":
            eps = jnp.asarray(4.0 * float(jnp.finfo(dtype).eps), dtype=dtype)
            max_tanh = jnp.asarray(1.0, dtype=dtype) - eps
            half = jnp.asarray(0.5, dtype=dtype)
            ta = jnp.tanh(half * jnp.clip(a, -llr_clip, llr_clip))
            tb = jnp.tanh(half * jnp.clip(b, -llr_clip, llr_clip))
            prod = jnp.clip(ta * tb, -max_tanh, max_tanh)
            return jnp.clip(
                jnp.asarray(2.0, dtype=dtype) * jnp.arctanh(prod), -llr_clip, llr_clip
            )
        case "min-sum":
            zero = jnp.asarray(0.0, dtype=dtype)
            one = jnp.asarray(1.0, dtype=dtype)
            sa = jnp.where(a < zero, -one, one)
            sb = jnp.where(b < zero, -one, one)
            mag = jnp.asarray(min_sum_scale, dtype=dtype) * jnp.minimum(
                jnp.abs(a), jnp.abs(b)
            )
            return jnp.clip(sa * sb * mag, -llr_clip, llr_clip)
        case unreachable:
            assert_never(unreachable)


@final
class PolarDecodeResult(StrictModule, NonTrainableState):
    """Decoded polar payload bits, codeword bits, optional soft LLRs, and CRC evidence."""

    payload_bits: Array
    codeword_bits: Array
    info_llrs: Array | None
    codeword_llrs: Array | None
    path_metric: Array
    crc_passed: Array
    valid: Array
    plan_id: str = eqx.field(static=True)


@final
class PolarBeliefPropagationPlan(StrictModule, NonTrainableState):
    """Fully differentiable tensor-only butterfly factor-graph polar BP decoder."""

    spec: PolarCodeSpec
    max_iterations: int = eqx.field(static=True)
    rule: PolarBPBoxplusRule = eqx.field(static=True)
    damping: float = eqx.field(static=True)
    min_sum_scale: float = eqx.field(static=True)
    llr_clip: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        spec: PolarCodeSpec,
        /,
        *,
        max_iterations: int = 20,
        rule: PolarBPBoxplusRule = "exact",
        damping: float = 1.0,
        min_sum_scale: float = 0.9375,
        llr_clip: float = 30.0,
    ) -> None:
        parsed_rule = parse(rule, PolarBPBoxplusRule, "rule")
        if (
            isinstance(max_iterations, bool)
            or not isinstance(max_iterations, int)
            or max_iterations < 1
        ):
            raise ValueError("max_iterations must be a positive integer.")
        damp = float(damping)
        scale = float(min_sum_scale)
        clip = float(llr_clip)
        if not isfinite(damp) or not 0.0 < damp <= 1.0:
            raise ValueError("damping must lie in (0, 1].")
        if not isfinite(scale) or scale <= 0.0:
            raise ValueError("min_sum_scale must be finite and positive.")
        if not isfinite(clip) or clip <= 0.0:
            raise ValueError("llr_clip must be finite and positive.")
        self.spec = spec
        self.max_iterations = max_iterations
        self.rule = parsed_rule
        self.damping = damp
        self.min_sum_scale = scale
        self.llr_clip = clip
        self.plan_id = canonical_fingerprint(
            {
                "kind": "polar-bp-plan",
                "spec_id": spec.spec_id,
                "max_iterations": max_iterations,
                "rule": parsed_rule,
                "damping": damp,
                "min_sum_scale": scale,
                "llr_clip": clip,
            }
        )

    def decode(self, channel_llrs: ArrayLike, /) -> PolarDecodeResult:
        """Run differentiable polar butterfly factor-graph belief propagation."""
        llrs = jnp.asarray(channel_llrs)
        if jnp.iscomplexobj(llrs):
            raise TypeError("channel_llrs must be real-valued.")
        if not jnp.issubdtype(llrs.dtype, jnp.inexact):
            llrs = llrs.astype(jnp.float64)
        n_len = self.spec.block_length
        stages = self.spec.stage_count
        if llrs.ndim < 1 or llrs.shape[-1] != n_len:
            raise ValueError(
                f"channel_llrs must end with length {n_len}; got {llrs.shape}."
            )
        batch_shape = llrs.shape[:-1]
        dtype = llrs.dtype
        input_finite = jnp.all(jnp.isfinite(llrs), axis=-1)
        safe_llrs = jnp.where(jnp.isfinite(llrs), llrs, jnp.asarray(0.0, dtype=dtype))
        frozen_prior = jnp.where(
            self.spec.frozen_mask,
            jnp.asarray(self.llr_clip, dtype=dtype),
            jnp.asarray(0.0, dtype=dtype),
        )
        frozen_prior = jnp.broadcast_to(frozen_prior, batch_shape + (n_len,))
        left_init = jnp.zeros(batch_shape + (stages + 1, n_len), dtype=dtype)
        left_init = left_init.at[..., stages, :].set(safe_llrs)
        right_init = jnp.zeros(batch_shape + (stages + 1, n_len), dtype=dtype)
        right_init = right_init.at[..., 0, :].set(frozen_prior)
        damp = jnp.asarray(self.damping, dtype=dtype)
        one_minus = jnp.asarray(1.0, dtype=dtype) - damp

        def bp_iter(
            carry: tuple[Array, Array], _: None
        ) -> tuple[tuple[Array, Array], None]:
            left_m, right_m = carry
            # Right-to-left sweep: s = stages-1 down to 0
            for s in range(stages - 1, -1, -1):
                stride = 1 << s
                groups = n_len // (2 * stride)
                l_next = left_m[..., s + 1, :].reshape(batch_shape + (groups, 2, stride))
                r_cur = right_m[..., s, :].reshape(batch_shape + (groups, 2, stride))
                l_top = _boxplus_pair(
                    l_next[..., 0, :],
                    l_next[..., 1, :] + r_cur[..., 1, :],
                    self.rule,
                    self.llr_clip,
                    self.min_sum_scale,
                )
                l_bot = (
                    _boxplus_pair(
                        l_next[..., 0, :],
                        r_cur[..., 0, :],
                        self.rule,
                        self.llr_clip,
                        self.min_sum_scale,
                    )
                    + l_next[..., 1, :]
                )
                cand_l = jnp.clip(
                    jnp.stack([l_top, l_bot], axis=-2).reshape(batch_shape + (n_len,)),
                    -self.llr_clip,
                    self.llr_clip,
                )
                left_m = left_m.at[..., s, :].set(
                    one_minus * left_m[..., s, :] + damp * cand_l
                )
            # Left-to-right sweep: s = 0 up to stages-1
            for s in range(stages):
                stride = 1 << s
                groups = n_len // (2 * stride)
                l_next = left_m[..., s + 1, :].reshape(batch_shape + (groups, 2, stride))
                r_cur = right_m[..., s, :].reshape(batch_shape + (groups, 2, stride))
                r_top = _boxplus_pair(
                    r_cur[..., 0, :],
                    l_next[..., 1, :] + r_cur[..., 1, :],
                    self.rule,
                    self.llr_clip,
                    self.min_sum_scale,
                )
                r_bot = (
                    _boxplus_pair(
                        r_cur[..., 0, :],
                        l_next[..., 0, :],
                        self.rule,
                        self.llr_clip,
                        self.min_sum_scale,
                    )
                    + r_cur[..., 1, :]
                )
                cand_r = jnp.clip(
                    jnp.stack([r_top, r_bot], axis=-2).reshape(batch_shape + (n_len,)),
                    -self.llr_clip,
                    self.llr_clip,
                )
                right_m = right_m.at[..., s + 1, :].set(
                    one_minus * right_m[..., s + 1, :] + damp * cand_r
                )
            return (left_m, right_m), None

        (final_left, final_right), _ = jax.lax.scan(
            bp_iter, (left_init, right_init), xs=None, length=self.max_iterations
        )
        u_llrs = final_left[..., 0, :] + final_right[..., 0, :]
        x_llrs = final_left[..., stages, :] + final_right[..., stages, :]
        info_llrs = u_llrs[..., self.spec.info_indices]
        unfrozen_hard = jnp.where(info_llrs < jnp.asarray(0.0, dtype=dtype), 1, 0).astype(
            jnp.int32
        )
        payload = unfrozen_hard[..., : self.spec.payload_bits]
        u_hard = jnp.zeros(batch_shape + (n_len,), dtype=jnp.int32)
        u_hard = u_hard.at[..., self.spec.info_indices].set(unfrozen_hard)
        codeword = polar_transform(u_hard, stages)
        crc_ok = _check_crc_bits(self.spec, unfrozen_hard)
        pm = jnp.sum(
            jnp.where(
                (codeword == 1) & (safe_llrs > 0.0),
                safe_llrs,
                jnp.asarray(0.0, dtype=dtype),
            )
            + jnp.where(
                (codeword == 0) & (safe_llrs < 0.0),
                -safe_llrs,
                jnp.asarray(0.0, dtype=dtype),
            ),
            axis=-1,
        )
        finite_out = jnp.all(jnp.isfinite(info_llrs), axis=-1)
        return PolarDecodeResult(
            payload_bits=payload,
            codeword_bits=codeword,
            info_llrs=info_llrs,
            codeword_llrs=x_llrs,
            path_metric=pm,
            crc_passed=crc_ok & input_finite & finite_out,
            valid=input_finite & finite_out,
            plan_id=self.plan_id,
        )


@final
class CompiledPolarOpList(StrictModule, NonTrainableState):
    """Host-compiled Fast-SSC / Fast-SSCL operation schedule over a polar tree."""

    __strict_contract__ = True

    op_kinds: Int32[PolarOpDim]
    op_stages: Int32[PolarOpDim]
    op_offsets: Int32[PolarOpDim]
    num_ops: Size[PolarOpDim] = eqx.field(static=True)
    r0_count: int = eqx.field(static=True)
    r1_count: int = eqx.field(static=True)
    rep_count: int = eqx.field(static=True)
    spc_count: int = eqx.field(static=True)


def _compile_polar_ops(
    frozen_mask: np.ndarray,
    stage_count: int,
    *,
    fuse_special_nodes: bool = True,
) -> CompiledPolarOpList:
    kinds: list[int] = []
    stages: list[int] = []
    offsets: list[int] = []
    counts = [0, 0, 0, 0]  # R0, R1, REP, SPC

    def emit(kind: PolarOpKind, stage: int, offset: int) -> None:
        kinds.append(int(kind))
        stages.append(stage)
        offsets.append(offset)

    def visit(stage: int, offset: int) -> None:
        width = 1 << stage
        sub = frozen_mask[offset : offset + width]
        if stage == 0:
            if bool(sub[0]):
                counts[0] += 1
                emit(PolarOpKind.LEAF_R0, 0, offset)
            else:
                counts[1] += 1
                emit(PolarOpKind.LEAF_R1, 0, offset)
            return
        if fuse_special_nodes:
            if bool(np.all(sub)):
                counts[0] += 1
                emit(PolarOpKind.LEAF_R0, stage, offset)
                return
            if not bool(np.any(sub)):
                counts[1] += 1
                emit(PolarOpKind.LEAF_R1, stage, offset)
                return
            if bool(np.all(sub[:-1])) and not bool(sub[-1]):
                counts[2] += 1
                emit(PolarOpKind.LEAF_REP, stage, offset)
                return
            if bool(sub[0]) and not bool(np.any(sub[1:])):
                counts[3] += 1
                emit(PolarOpKind.LEAF_SPC, stage, offset)
                return
        half = width // 2
        emit(PolarOpKind.DESCEND_LEFT, stage, offset)
        visit(stage - 1, offset)
        emit(PolarOpKind.DESCEND_RIGHT, stage, offset)
        visit(stage - 1, offset + half)
        emit(PolarOpKind.COMBINE, stage, offset)

    visit(stage_count, 0)
    return CompiledPolarOpList(
        op_kinds=jnp.asarray(kinds, dtype=jnp.int32),
        op_stages=jnp.asarray(stages, dtype=jnp.int32),
        op_offsets=jnp.asarray(offsets, dtype=jnp.int32),
        num_ops=len(kinds),
        r0_count=counts[0],
        r1_count=counts[1],
        rep_count=counts[2],
        spc_count=counts[3],
    )


def _node_mask(n_len: int, stage: Array, offset: Array) -> tuple[Array, Array]:
    width = jnp.left_shift(jnp.asarray(1, dtype=jnp.int32), stage)
    idx = jnp.arange(n_len, dtype=jnp.int32)
    mask = (idx >= offset) & (idx < offset + width)
    return mask, width


def _prune_candidates(
    llr_cand: Array,
    beta_cand: Array,
    pm_cand: Array,
    list_size: int,
) -> tuple[Array, Array, Array]:
    order = jnp.argsort(pm_cand, axis=0)[:list_size]
    return llr_cand[order], beta_cand[order], pm_cand[order]


def _scl_descend_left(
    llr_tree: Array,
    beta_tree: Array,
    pm: Array,
    stage: Array,
    offset: Array,
    n_len: int,
) -> tuple[Array, Array, Array]:
    half = jnp.left_shift(jnp.asarray(1, dtype=jnp.int32), stage - 1)
    idx = jnp.arange(n_len, dtype=jnp.int32)
    mask = (idx >= offset) & (idx < offset + half)
    right_idx = jnp.clip(idx + half, 0, n_len - 1)
    parent_l = llr_tree[:, stage, :]
    a = parent_l
    b = parent_l[:, right_idx]
    dtype = llr_tree.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    f_val = (
        jnp.where(a < zero, -one, one)
        * jnp.where(b < zero, -one, one)
        * jnp.minimum(jnp.abs(a), jnp.abs(b))
    )
    child_l = jnp.where(mask[None, :], f_val, llr_tree[:, stage - 1, :])
    return llr_tree.at[:, stage - 1, :].set(child_l), beta_tree, pm


def _scl_descend_right(
    llr_tree: Array,
    beta_tree: Array,
    pm: Array,
    stage: Array,
    offset: Array,
    n_len: int,
) -> tuple[Array, Array, Array]:
    half = jnp.left_shift(jnp.asarray(1, dtype=jnp.int32), stage - 1)
    idx = jnp.arange(n_len, dtype=jnp.int32)
    mask = (idx >= offset + half) & (idx < offset + 2 * half)
    left_idx = jnp.clip(idx - half, 0, n_len - 1)
    parent_l = llr_tree[:, stage, :]
    a = parent_l[:, left_idx]
    b = parent_l
    beta_left = beta_tree[:, stage - 1, left_idx]
    dtype = llr_tree.dtype
    sign = jnp.where(
        beta_left == 0, jnp.asarray(1.0, dtype=dtype), jnp.asarray(-1.0, dtype=dtype)
    )
    g_val = b + sign * a
    child_l = jnp.where(mask[None, :], g_val, llr_tree[:, stage - 1, :])
    return llr_tree.at[:, stage - 1, :].set(child_l), beta_tree, pm


def _scl_combine(
    llr_tree: Array,
    beta_tree: Array,
    pm: Array,
    stage: Array,
    offset: Array,
    n_len: int,
) -> tuple[Array, Array, Array]:
    half = jnp.left_shift(jnp.asarray(1, dtype=jnp.int32), stage - 1)
    idx = jnp.arange(n_len, dtype=jnp.int32)
    left_mask = (idx >= offset) & (idx < offset + half)
    right_mask = (idx >= offset + half) & (idx < offset + 2 * half)
    right_idx = jnp.clip(idx + half, 0, n_len - 1)
    child_b = beta_tree[:, stage - 1, :]
    combined = jnp.where(
        left_mask[None, :],
        child_b ^ child_b[:, right_idx],
        jnp.where(right_mask[None, :], child_b, beta_tree[:, stage, :]),
    )
    return llr_tree, beta_tree.at[:, stage, :].set(combined), pm


def _scl_leaf_r0(
    llr_tree: Array,
    beta_tree: Array,
    pm: Array,
    stage: Array,
    offset: Array,
    n_len: int,
) -> tuple[Array, Array, Array]:
    mask, _ = _node_mask(n_len, stage, offset)
    dtype = llr_tree.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    node_l = llr_tree[:, stage, :]
    penalty = jnp.sum(jnp.where(mask[None, :] & (node_l < zero), -node_l, zero), axis=-1)
    updated_b = jnp.where(
        mask[None, :], jnp.asarray(0, dtype=jnp.int32), beta_tree[:, stage, :]
    )
    return llr_tree, beta_tree.at[:, stage, :].set(updated_b), pm + penalty


def _scl_leaf_rep(
    llr_tree: Array,
    beta_tree: Array,
    pm: Array,
    stage: Array,
    offset: Array,
    n_len: int,
    list_size: int,
) -> tuple[Array, Array, Array]:
    mask, _ = _node_mask(n_len, stage, offset)
    dtype = llr_tree.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    node_l = llr_tree[:, stage, :]
    pen_0 = jnp.sum(jnp.where(mask[None, :] & (node_l < zero), -node_l, zero), axis=-1)
    pen_1 = jnp.sum(jnp.where(mask[None, :] & (node_l > zero), node_l, zero), axis=-1)
    b0 = beta_tree.at[:, stage, :].set(
        jnp.where(mask[None, :], jnp.asarray(0, dtype=jnp.int32), beta_tree[:, stage, :])
    )
    b1 = beta_tree.at[:, stage, :].set(
        jnp.where(mask[None, :], jnp.asarray(1, dtype=jnp.int32), beta_tree[:, stage, :])
    )
    if list_size == 1:
        choose_1 = pen_1[0] < pen_0[0]
        return llr_tree, jnp.where(choose_1, b1, b0), pm + jnp.minimum(pen_0, pen_1)
    return _prune_candidates(
        jnp.concatenate([llr_tree, llr_tree], axis=0),
        jnp.concatenate([b0, b1], axis=0),
        jnp.concatenate([pm + pen_0, pm + pen_1], axis=0),
        list_size,
    )


def _scl_leaf_r1(
    llr_tree: Array,
    beta_tree: Array,
    pm: Array,
    stage: Array,
    offset: Array,
    n_len: int,
    list_size: int,
) -> tuple[Array, Array, Array]:
    mask, width = _node_mask(n_len, stage, offset)
    dtype = llr_tree.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    node_l = llr_tree[:, stage, :]
    hard = jnp.where(
        node_l < zero, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)
    )
    beta_cur = beta_tree.at[:, stage, :].set(
        jnp.where(mask[None, :], hard, beta_tree[:, stage, :])
    )
    if list_size == 1:
        return llr_tree, beta_cur, pm

    max_splits = min(n_len, list_size)
    abs_l = jnp.where(mask[None, :], jnp.abs(node_l), inf)
    sorted_pos = jnp.argsort(abs_l, axis=-1)[:, :max_splits]
    sorted_mag = jnp.take_along_axis(abs_l, sorted_pos, axis=-1)

    def split_step(
        carry: tuple[Array, Array, Array, Array, Array], k: Array
    ) -> tuple[tuple[Array, Array, Array, Array, Array], None]:
        l_c, b_c, pm_c, s_pos, s_mag = carry
        active = k < width
        pos_k = s_pos[:, k]
        mag_k = s_mag[:, k]
        rows = jnp.arange(list_size, dtype=jnp.int32)
        flipped_bit = 1 - b_c[rows, stage, pos_k]
        b_flip = b_c.at[rows, stage, pos_k].set(flipped_bit)
        pm_flip = pm_c + jnp.where(active, mag_k, inf)
        all_pm = jnp.concatenate([pm_c, pm_flip], axis=0)
        order = jnp.argsort(all_pm, axis=0)[:list_size]
        next_carry = (
            jnp.concatenate([l_c, l_c], axis=0)[order],
            jnp.concatenate([b_c, b_flip], axis=0)[order],
            all_pm[order],
            jnp.concatenate([s_pos, s_pos], axis=0)[order],
            jnp.concatenate([s_mag, s_mag], axis=0)[order],
        )
        return next_carry, None

    (final_l, final_b, final_pm, _, _), _ = jax.lax.scan(
        split_step,
        (llr_tree, beta_cur, pm, sorted_pos, sorted_mag),
        jnp.arange(max_splits, dtype=jnp.int32),
    )
    return final_l, final_b, final_pm


def _scl_leaf_spc(
    llr_tree: Array,
    beta_tree: Array,
    pm: Array,
    stage: Array,
    offset: Array,
    n_len: int,
    list_size: int,
) -> tuple[Array, Array, Array]:
    mask, width = _node_mask(n_len, stage, offset)
    dtype = llr_tree.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    node_l = llr_tree[:, stage, :]
    hard = jnp.where(
        node_l < zero, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)
    )
    masked_hard = jnp.where(mask[None, :], hard, jnp.asarray(0, dtype=jnp.int32))
    parity = jnp.sum(masked_hard, axis=-1, dtype=jnp.int32) % 2
    abs_l = jnp.where(mask[None, :], jnp.abs(node_l), inf)
    max_splits = min(n_len, list_size + 1)
    sorted_pos = jnp.argsort(abs_l, axis=-1)[:, :max_splits]
    sorted_mag = jnp.take_along_axis(abs_l, sorted_pos, axis=-1)

    rows = jnp.arange(list_size, dtype=jnp.int32)
    pos0 = sorted_pos[:, 0]
    mag0 = sorted_mag[:, 0]
    beta_base = beta_tree.at[:, stage, :].set(
        jnp.where(mask[None, :], hard, beta_tree[:, stage, :])
    )
    bit0 = beta_base[rows, stage, pos0]
    beta_base = beta_base.at[rows, stage, pos0].set(bit0 ^ parity)
    pm_base = pm + jnp.where(parity == 1, mag0, zero)
    if list_size == 1:
        return llr_tree, beta_base, pm_base

    pf_init = parity
    extra_splits = max_splits - 1

    def spc_split_step(
        carry: tuple[Array, Array, Array, Array, Array, Array], k_idx: Array
    ) -> tuple[tuple[Array, Array, Array, Array, Array, Array], None]:
        l_c, b_c, pm_c, pf_c, p0_c, m0_c = carry
        k = k_idx + 1
        active = k < width
        # Re-read sorted positions of the surviving paths via their own node_l.
        cur_node_l = l_c[:, stage, :]
        cur_abs = jnp.where(mask[None, :], jnp.abs(cur_node_l), inf)
        cur_order = jnp.argsort(cur_abs, axis=-1)
        pos_k = cur_order[:, k]
        mag_k = cur_abs[rows, pos_k]
        b_flip = b_c.at[rows, stage, pos_k].set(1 - b_c[rows, stage, pos_k])
        b_flip = b_flip.at[rows, stage, p0_c].set(1 - b_flip[rows, stage, p0_c])
        delta_pm = mag_k + jnp.where(pf_c == 0, m0_c, -m0_c)
        pm_flip = pm_c + jnp.where(active, delta_pm, inf)
        pf_flip = 1 - pf_c
        all_pm = jnp.concatenate([pm_c, pm_flip], axis=0)
        order = jnp.argsort(all_pm, axis=0)[:list_size]
        next_carry = (
            jnp.concatenate([l_c, l_c], axis=0)[order],
            jnp.concatenate([b_c, b_flip], axis=0)[order],
            all_pm[order],
            jnp.concatenate([pf_c, pf_flip], axis=0)[order],
            jnp.concatenate([p0_c, p0_c], axis=0)[order],
            jnp.concatenate([m0_c, m0_c], axis=0)[order],
        )
        return next_carry, None

    (final_l, final_b, final_pm, _, _, _), _ = jax.lax.scan(
        spc_split_step,
        (llr_tree, beta_base, pm_base, pf_init, pos0, mag0),
        jnp.arange(extra_splits, dtype=jnp.int32),
    )
    return final_l, final_b, final_pm


def _run_compiled_polar_single(
    spec: PolarCodeSpec,
    ops: CompiledPolarOpList,
    channel_llrs: Array,
    list_size: int,
    plan_id: str,
) -> PolarDecodeResult:
    n_len = spec.block_length
    stages = spec.stage_count
    dtype = channel_llrs.dtype
    input_finite = jnp.all(jnp.isfinite(channel_llrs))
    safe_llrs = jnp.where(
        jnp.isfinite(channel_llrs), channel_llrs, jnp.asarray(0.0, dtype=dtype)
    )
    llr_tree = jnp.zeros((list_size, stages + 1, n_len), dtype=dtype)
    llr_tree = llr_tree.at[:, stages, :].set(safe_llrs[None, :])
    beta_tree = jnp.zeros((list_size, stages + 1, n_len), dtype=jnp.int32)
    pm_init = (
        jnp.full((list_size,), jnp.inf, dtype=dtype)
        .at[0]
        .set(jnp.asarray(0.0, dtype=dtype))
    )

    def op_step(
        carry: tuple[Array, Array, Array], op: tuple[Array, Array, Array]
    ) -> tuple[tuple[Array, Array, Array], None]:
        l_t, b_t, pm = carry
        kind, stg, off = op
        branches = [
            lambda: _scl_descend_left(l_t, b_t, pm, stg, off, n_len),
            lambda: _scl_descend_right(l_t, b_t, pm, stg, off, n_len),
            lambda: _scl_combine(l_t, b_t, pm, stg, off, n_len),
            lambda: _scl_leaf_r0(l_t, b_t, pm, stg, off, n_len),
            lambda: _scl_leaf_r1(l_t, b_t, pm, stg, off, n_len, list_size),
            lambda: _scl_leaf_rep(l_t, b_t, pm, stg, off, n_len, list_size),
            lambda: _scl_leaf_spc(l_t, b_t, pm, stg, off, n_len, list_size),
        ]
        next_carry = jax.lax.switch(kind, branches)
        return next_carry, None

    (_, final_beta, final_pm), _ = jax.lax.scan(
        op_step,
        (llr_tree, beta_tree, pm_init),
        (ops.op_kinds, ops.op_stages, ops.op_offsets),
    )
    codewords = final_beta[:, stages, :]
    u_candidates = polar_transform(codewords, stages)
    unfrozen = u_candidates[:, spec.info_indices]
    crc_valid = _check_crc_bits(spec, unfrozen) & jnp.isfinite(final_pm)
    any_crc = jnp.any(crc_valid)
    selection_pm = jnp.where(crc_valid, final_pm, jnp.asarray(jnp.inf, dtype=dtype))
    best_idx = jnp.where(any_crc, jnp.argmin(selection_pm), jnp.argmin(final_pm))
    best_payload = unfrozen[best_idx, : spec.payload_bits]
    best_codeword = codewords[best_idx]
    best_pm = final_pm[best_idx]
    best_crc = crc_valid[best_idx] & input_finite
    return PolarDecodeResult(
        payload_bits=best_payload,
        codeword_bits=best_codeword,
        info_llrs=None,
        codeword_llrs=None,
        path_metric=best_pm,
        crc_passed=best_crc,
        valid=input_finite & jnp.isfinite(best_pm),
        plan_id=plan_id,
    )


def _decode_compiled_batched(
    spec: PolarCodeSpec,
    ops: CompiledPolarOpList,
    channel_llrs: ArrayLike,
    list_size: int,
    plan_id: str,
) -> PolarDecodeResult:
    llrs = jnp.asarray(channel_llrs)
    if jnp.iscomplexobj(llrs):
        raise TypeError("channel_llrs must be real-valued.")
    if not jnp.issubdtype(llrs.dtype, jnp.inexact):
        llrs = llrs.astype(jnp.float64)
    if llrs.ndim < 1 or llrs.shape[-1] != spec.block_length:
        raise ValueError(
            f"channel_llrs must end with length {spec.block_length}; got {llrs.shape}."
        )
    batch_shape = llrs.shape[:-1]
    if not batch_shape:
        return _run_compiled_polar_single(spec, ops, llrs, list_size, plan_id)
    flat = llrs.reshape((-1, spec.block_length))
    batched = jax.vmap(
        lambda row: _run_compiled_polar_single(spec, ops, row, list_size, plan_id)
    )(flat)
    return PolarDecodeResult(
        payload_bits=batched.payload_bits.reshape(batch_shape + (spec.payload_bits,)),
        codeword_bits=batched.codeword_bits.reshape(batch_shape + (spec.block_length,)),
        info_llrs=None,
        codeword_llrs=None,
        path_metric=batched.path_metric.reshape(batch_shape),
        crc_passed=batched.crc_passed.reshape(batch_shape),
        valid=batched.valid.reshape(batch_shape),
        plan_id=plan_id,
    )


@final
class FastSSCPolarPlan(StrictModule, NonTrainableState):
    """Host-compiled Fast-SSC polar decoder fusing Rate-0, Rate-1, REP, and SPC subtrees."""

    spec: PolarCodeSpec
    compiled_ops: CompiledPolarOpList
    fuse_special_nodes: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        spec: PolarCodeSpec,
        /,
        *,
        fuse_special_nodes: bool = True,
    ) -> None:
        fuse = bool(fuse_special_nodes)
        ops = _compile_polar_ops(
            np.asarray(spec.frozen_mask, dtype=np.bool_),
            spec.stage_count,
            fuse_special_nodes=fuse,
        )
        self.spec = spec
        self.compiled_ops = ops
        self.fuse_special_nodes = fuse
        self.plan_id = canonical_fingerprint(
            {
                "kind": "fast-ssc-polar-plan",
                "spec_id": spec.spec_id,
                "fuse_special_nodes": fuse,
            }
        )

    def decode(self, channel_llrs: ArrayLike, /) -> PolarDecodeResult:
        """Execute compiled Fast-SSC decoding in a fixed-capacity JAX lax.scan."""
        return _decode_compiled_batched(
            self.spec, self.compiled_ops, channel_llrs, 1, self.plan_id
        )


@final
class CRCSCLPolarPlan(StrictModule, NonTrainableState):
    """Host-compiled Fast-SSCL polar list decoder with optional CRC path selection."""

    spec: PolarCodeSpec
    compiled_ops: CompiledPolarOpList
    list_size: int = eqx.field(static=True)
    fuse_special_nodes: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        spec: PolarCodeSpec,
        /,
        *,
        list_size: int = 8,
        fuse_special_nodes: bool = True,
    ) -> None:
        if isinstance(list_size, bool) or not isinstance(list_size, int) or list_size < 1:
            raise ValueError("list_size must be a positive integer.")
        fuse = bool(fuse_special_nodes)
        ops = _compile_polar_ops(
            np.asarray(spec.frozen_mask, dtype=np.bool_),
            spec.stage_count,
            fuse_special_nodes=fuse,
        )
        self.spec = spec
        self.compiled_ops = ops
        self.list_size = list_size
        self.fuse_special_nodes = fuse
        self.plan_id = canonical_fingerprint(
            {
                "kind": "crc-scl-polar-plan",
                "spec_id": spec.spec_id,
                "list_size": list_size,
                "fuse_special_nodes": fuse,
            }
        )

    def decode(self, channel_llrs: ArrayLike, /) -> PolarDecodeResult:
        """Execute compiled Fast-SSCL decoding with CRC candidate selection."""
        return _decode_compiled_batched(
            self.spec, self.compiled_ops, channel_llrs, self.list_size, self.plan_id
        )


__all__ = [
    "CRCSCLPolarPlan",
    "CompiledPolarOpList",
    "FastSSCPolarPlan",
    "PolarBPBoxplusRule",
    "PolarBeliefPropagationPlan",
    "PolarBlockDim",
    "PolarCodeSpec",
    "PolarDecodeResult",
    "PolarInfoDim",
    "PolarOpDim",
    "PolarOpKind",
    "polar_code_from_bhattacharyya",
    "polar_code_from_reed_muller",
    "polar_code_from_reliability",
    "polar_encode",
    "polar_transform",
]
