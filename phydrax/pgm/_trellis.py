#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Binary trellis specs, differentiable log-MAP BCJR, Viterbi MLSE, and Turbo decoding."""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite, prod
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..graph import segment_max, segment_min, segment_sum
from ..typing import checked, Dim, Int32, parse, Size


class TrellisStateDim(Dim):
    """Number of states in a binary finite-state trellis."""


class TrellisOutputDim(Dim):
    """Number of coded output bits per trellis transition."""


class TurboFrameDim(Dim):
    """Information frame length for an iterative turbo code."""


type TrellisMetricMode = Literal["log-map", "max-log"]


@final
class BinaryTrellisSpec(StrictModule, NonTrainableState):
    """Finite-state binary-input trellis specification for BCJR/Viterbi/Turbo inference."""

    __strict_contract__ = True

    next_state: Int32[TrellisStateDim, Literal[2]]
    output_bits: Int32[TrellisStateDim, Literal[2], TrellisOutputDim]
    num_states: Size[TrellisStateDim] = eqx.field(static=True)
    output_bits_per_step: Size[TrellisOutputDim] = eqx.field(static=True)
    terminated: bool = eqx.field(static=True)
    systematic_output_index: int | None = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        next_state: ArrayLike,
        output_bits: ArrayLike,
        /,
        *,
        terminated: bool = True,
        systematic_output_index: int | None = None,
    ) -> None:
        ns = np.asarray(next_state)
        ob = np.asarray(output_bits)
        if ns.ndim != 2 or ns.shape[1] != 2 or not np.issubdtype(ns.dtype, np.integer):
            raise ValueError("next_state must be an integer array of shape (S, 2).")
        num_states = ns.shape[0]
        if num_states < 1:
            raise ValueError("BinaryTrellisSpec requires at least one state.")
        if np.any(ns < 0) or np.any(ns >= num_states):
            raise ValueError("next_state entries must lie in [0, num_states).")
        if ob.ndim != 3 or ob.shape[:2] != (num_states, 2) or ob.shape[2] < 1:
            raise ValueError("output_bits must have shape (S, 2, n_out) with n_out >= 1.")
        if not (np.issubdtype(ob.dtype, np.integer) or np.issubdtype(ob.dtype, np.bool_)):
            raise TypeError("output_bits must have integer or boolean dtype.")
        bits_host = (ob.astype(np.int32) % 2).astype(np.int32)
        sys_idx: int | None = None
        if systematic_output_index is not None:
            if isinstance(systematic_output_index, bool) or not isinstance(
                systematic_output_index, int
            ):
                raise TypeError("systematic_output_index must be an int or None.")
            if not 0 <= systematic_output_index < ob.shape[2]:
                raise ValueError("systematic_output_index is out of bounds.")
            if not np.all(bits_host[:, :, systematic_output_index] == np.arange(2)):
                raise ValueError(
                    "The systematic output must equal the input bit on every transition."
                )
            sys_idx = systematic_output_index
        self.next_state = jnp.asarray(ns, dtype=jnp.int32)
        self.output_bits = jnp.asarray(bits_host, dtype=jnp.int32)
        self.num_states = num_states
        self.output_bits_per_step = ob.shape[2]
        self.terminated = bool(terminated)
        self.systematic_output_index = sys_idx
        self.spec_id = canonical_fingerprint(
            {
                "kind": "binary-trellis-spec",
                "next_state": ns.astype(np.int32).tolist(),
                "output_bits": bits_host.tolist(),
                "terminated": self.terminated,
                "systematic_output_index": sys_idx,
            }
        )


def convolutional_trellis(
    generators: Sequence[int],
    /,
    *,
    feedback: int | None = None,
    terminated: bool = True,
) -> BinaryTrellisSpec:
    """Build a BinaryTrellisSpec from feedforward/RSC binary generator polynomials.

    Each integer generator encodes taps from MSB (current input) to LSB (oldest shift-register bit),
    e.g., ``(0o7, 0o5)`` for constraint length K=3 rate-1/2 convolutional coding.
    """
    gens = tuple(int(g) for g in generators)
    if not gens or any(g <= 0 for g in gens):
        raise ValueError("generators must be a non-empty sequence of positive integers.")
    fb = 0 if feedback is None else int(feedback)
    if fb < 0:
        raise ValueError("feedback polynomial must be non-negative.")
    constraint_length = max(max(g.bit_length() for g in gens), fb.bit_length())
    memory = constraint_length - 1
    num_states = 1 << memory
    n_out = len(gens)
    next_state = np.zeros((num_states, 2), dtype=np.int32)
    output_bits = np.zeros((num_states, 2, n_out), dtype=np.int32)

    for state in range(num_states):
        for inp in (0, 1):
            if fb > 0:
                fb_taps = fb & ((1 << memory) - 1)
                fb_bit = (inp ^ (state & fb_taps).bit_count()) & 1
            else:
                fb_bit = inp
            reg = (fb_bit << memory) | state
            next_state[state, inp] = (reg >> 1) & ((1 << memory) - 1) if memory > 0 else 0
            for out_idx, poly in enumerate(gens):
                if fb > 0 and poly == fb:
                    output_bits[state, inp, out_idx] = inp
                else:
                    output_bits[state, inp, out_idx] = (reg & poly).bit_count() & 1

    sys_idx: int | None = None
    if fb > 0:
        for out_idx, poly in enumerate(gens):
            if poly == fb:
                sys_idx = out_idx
                break
    return BinaryTrellisSpec(
        next_state,
        output_bits,
        terminated=terminated,
        systematic_output_index=sys_idx,
    )


def _zero_tail_inputs(spec: BinaryTrellisSpec, state: Array) -> tuple[Array, Array]:
    """Compute tail bits returning a shift-register trellis to state 0."""
    memory = (spec.num_states - 1).bit_length()
    if memory == 0:
        return jnp.zeros((0,), dtype=jnp.int32), state
    ns = spec.next_state

    def step(cur_state: Array, _: None) -> tuple[Array, Array]:
        ns0 = ns[cur_state, 0]
        ns1 = ns[cur_state, 1]
        # Prefer the transition that decreases state toward 0 (clears MSB in RSC/FF).
        inp = jnp.where(
            ns1 < ns0, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)
        )
        nxt = ns[cur_state, inp]
        return nxt, inp

    final_state, tail_bits = jax.lax.scan(step, state, xs=None, length=memory)
    return tail_bits, final_state


@checked
def trellis_encode(
    spec: BinaryTrellisSpec,
    info_bits: ArrayLike,
    /,
    *,
    append_tail: bool = False,
) -> tuple[Array, Array]:
    """Encode binary information sequences through a BinaryTrellisSpec."""
    bits = jnp.asarray(info_bits, dtype=jnp.int32) % 2
    if bits.ndim < 1:
        raise ValueError("info_bits must have at least one time axis.")
    batch_shape = bits.shape[:-1]
    flat = bits.reshape((prod(batch_shape), bits.shape[-1]))
    ns = spec.next_state
    ob = spec.output_bits

    def encode_one(seq: Array) -> tuple[Array, Array]:
        def step(state: Array, u: Array) -> tuple[Array, Array]:
            out = ob[state, u]
            return ns[state, u], out

        mid_state, body_out = jax.lax.scan(step, jnp.asarray(0, dtype=jnp.int32), seq)
        if not append_tail or spec.num_states == 1:
            return body_out, mid_state
        tail_bits, end_state = _zero_tail_inputs(spec, mid_state)
        _, tail_out = jax.lax.scan(step, mid_state, tail_bits)
        return jnp.concatenate([body_out, tail_out], axis=0), end_state

    coded, final_states = jax.vmap(encode_one)(flat)
    out_len = coded.shape[1]
    return (
        coded.reshape(batch_shape + (out_len, spec.output_bits_per_step)),
        final_states.reshape(batch_shape),
    )


def _safe_reduce(values: Array, mode: TrellisMetricMode, /, *, axis: int = -1) -> Array:
    all_neg_inf = jnp.all(jnp.isneginf(values), axis=axis, keepdims=True)
    safe = jnp.where(all_neg_inf, jnp.asarray(0.0, dtype=values.dtype), values)
    match mode:
        case "log-map":
            reduced = jsp.special.logsumexp(safe, axis=axis)
        case "max-log":
            reduced = jnp.max(safe, axis=axis)
        case unreachable:
            assert_never(unreachable)
    return jnp.where(
        jnp.squeeze(all_neg_inf, axis=axis),
        jnp.asarray(-jnp.inf, dtype=values.dtype),
        reduced,
    )


def _branch_metrics(
    spec: BinaryTrellisSpec,
    channel_llrs: Array,
    prior_llrs: Array,
) -> Array:
    dtype = channel_llrs.dtype
    half = jnp.asarray(0.5, dtype=dtype)
    c_signs = jnp.asarray(1.0, dtype=dtype) - jnp.asarray(
        2.0, dtype=dtype
    ) * spec.output_bits.astype(dtype)
    u_signs = jnp.asarray([1.0, -1.0], dtype=dtype)
    # channel_llrs: (T, n_out), c_signs: (S, 2, n_out) -> (T, S, 2)
    flat_signs = c_signs.reshape((spec.num_states * 2, spec.output_bits_per_step))
    ch_term = half * (channel_llrs @ flat_signs.T).reshape(
        (channel_llrs.shape[0], spec.num_states, 2)
    )
    pr_term = half * prior_llrs[:, None, None] * u_signs[None, None, :]
    return ch_term + pr_term


@final
class TrellisBCJRResult(StrictModule, NonTrainableState):
    """Soft-in/soft-out log-MAP / max-log BCJR decoding outputs and validity."""

    posterior_llrs: Array
    extrinsic_llrs: Array
    hard_bits: Array
    coded_posterior_llrs: Array
    valid: Array
    plan_id: str = eqx.field(static=True)


@final
class TrellisBCJRPlan(StrictModule, NonTrainableState):
    """Exact differentiable forward-backward SISO BCJR decoder on BinaryTrellisSpec."""

    spec: BinaryTrellisSpec
    mode: TrellisMetricMode = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        spec: BinaryTrellisSpec,
        /,
        *,
        mode: TrellisMetricMode = "log-map",
    ) -> None:
        parsed_mode = parse(mode, TrellisMetricMode, "mode")
        self.spec = spec
        self.mode = parsed_mode
        self.plan_id = canonical_fingerprint(
            {
                "kind": "trellis-bcjr-plan",
                "spec_id": spec.spec_id,
                "mode": parsed_mode,
            }
        )

    def _decode_single(
        self,
        channel_llrs: Array,
        prior_llrs: Array,
    ) -> TrellisBCJRResult:
        spec = self.spec
        dtype = channel_llrs.dtype
        num_states = spec.num_states
        neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        input_finite = jnp.all(jnp.isfinite(channel_llrs)) & jnp.all(
            jnp.isfinite(prior_llrs)
        )
        safe_ch = jnp.where(jnp.isfinite(channel_llrs), channel_llrs, zero)
        safe_pr = jnp.where(jnp.isfinite(prior_llrs), prior_llrs, zero)
        gamma = _branch_metrics(spec, safe_ch, safe_pr)  # (T, S, 2)
        ns = spec.next_state  # (S, 2)
        destinations = ns.reshape((-1,))

        alpha_init = jnp.full((num_states,), neg_inf, dtype=dtype).at[0].set(zero)

        def fwd_step(alpha_prev: Array, gamma_t: Array) -> tuple[Array, Array]:
            scores = (alpha_prev[:, None] + gamma_t).reshape((-1,))
            maxima = segment_max(scores, destinations, num_states)
            if self.mode == "log-map":
                # Impossible destinations must not differentiate log(0) or
                # subtract -inf from -inf.
                offsets = jax.lax.stop_gradient(
                    jnp.where(jnp.isfinite(maxima), maxima, zero)
                )
                totals = segment_sum(
                    jnp.exp(scores - offsets[destinations]), destinations, num_states
                )
                raw = jnp.where(
                    totals > zero,
                    offsets + jnp.log(jnp.where(totals > zero, totals, 1)),
                    neg_inf,
                )
            else:
                raw = maxima
            norm = jnp.max(raw)
            alpha_next = jnp.where(jnp.isfinite(norm), raw - norm, neg_inf)
            return alpha_next, alpha_prev

        _, alphas = jax.lax.scan(fwd_step, alpha_init, gamma)  # (T, S)

        beta_init = (
            jnp.full((num_states,), neg_inf, dtype=dtype).at[0].set(zero)
            if spec.terminated
            else jnp.zeros((num_states,), dtype=dtype)
        )

        def bwd_step(beta_next: Array, gamma_t: Array) -> tuple[Array, Array]:
            scores = gamma_t + beta_next[ns]  # (S, 2)
            raw = _safe_reduce(scores, self.mode, axis=-1)
            norm = jnp.max(raw)
            beta_cur = jnp.where(jnp.isfinite(norm), raw - norm, neg_inf)
            return beta_cur, beta_next

        _, betas_rev = jax.lax.scan(bwd_step, beta_init, gamma[::-1])
        betas_next = betas_rev[::-1]  # (T, S), holds beta[t+1]

        # Joint transition metric sigma[t, s, u] = alpha[t, s] + gamma[t, s, u] + beta[t+1, ns[s, u]]
        sigma = alphas[:, :, None] + gamma + betas_next[:, ns]  # (T, S, 2)
        score_u0 = _safe_reduce(sigma[:, :, 0], self.mode, axis=-1)
        score_u1 = _safe_reduce(sigma[:, :, 1], self.mode, axis=-1)
        posterior = score_u0 - score_u1
        extrinsic = posterior - safe_pr
        if spec.systematic_output_index is not None:
            extrinsic = extrinsic - safe_ch[:, spec.systematic_output_index]

        # Coded bit posterior LLRs: (T, n_out)
        coded_scores: list[Array] = []
        for out_idx in range(spec.output_bits_per_step):
            is_zero = spec.output_bits[:, :, out_idx] == 0
            s0 = _safe_reduce(
                jnp.where(is_zero[None, :, :], sigma, neg_inf).reshape(
                    (sigma.shape[0], num_states * 2)
                ),
                self.mode,
                axis=-1,
            )
            s1 = _safe_reduce(
                jnp.where(~is_zero[None, :, :], sigma, neg_inf).reshape(
                    (sigma.shape[0], num_states * 2)
                ),
                self.mode,
                axis=-1,
            )
            coded_scores.append(s0 - s1)
        coded_post = jnp.stack(coded_scores, axis=-1)
        hard = jnp.where(
            posterior < zero,
            jnp.asarray(1, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        )
        valid = input_finite & ~jnp.any(jnp.isnan(posterior))
        return TrellisBCJRResult(
            posterior_llrs=posterior,
            extrinsic_llrs=extrinsic,
            hard_bits=hard,
            coded_posterior_llrs=coded_post,
            valid=valid,
            plan_id=self.plan_id,
        )

    def decode(
        self,
        channel_llrs: ArrayLike,
        /,
        *,
        prior_llrs: ArrayLike | None = None,
    ) -> TrellisBCJRResult:
        """Compute exact soft-in/soft-out posterior and extrinsic LLRs via BCJR."""
        ch = jnp.asarray(channel_llrs)
        if jnp.iscomplexobj(ch):
            raise TypeError("channel_llrs must be real-valued.")
        if not jnp.issubdtype(ch.dtype, jnp.inexact):
            ch = ch.astype(jnp.float64)
        if ch.ndim < 2 or ch.shape[-1] != self.spec.output_bits_per_step:
            raise ValueError(
                f"channel_llrs must end with shape (T, {self.spec.output_bits_per_step}); "
                f"got {ch.shape}."
            )
        batch_shape = ch.shape[:-2]
        time_steps = ch.shape[-2]
        pr = (
            jnp.zeros(batch_shape + (time_steps,), dtype=ch.dtype)
            if prior_llrs is None
            else jnp.asarray(prior_llrs, dtype=ch.dtype)
        )
        if pr.shape != batch_shape + (time_steps,):
            raise ValueError(
                f"prior_llrs must have shape {batch_shape + (time_steps,)}; got {pr.shape}."
            )
        if not batch_shape:
            return self._decode_single(ch, pr)
        batch_size = prod(batch_shape)
        flat_ch = ch.reshape((batch_size, time_steps, self.spec.output_bits_per_step))
        flat_pr = pr.reshape((batch_size, time_steps))
        res = jax.vmap(self._decode_single)(flat_ch, flat_pr)
        return TrellisBCJRResult(
            posterior_llrs=res.posterior_llrs.reshape(batch_shape + (time_steps,)),
            extrinsic_llrs=res.extrinsic_llrs.reshape(batch_shape + (time_steps,)),
            hard_bits=res.hard_bits.reshape(batch_shape + (time_steps,)),
            coded_posterior_llrs=res.coded_posterior_llrs.reshape(
                batch_shape + (time_steps, self.spec.output_bits_per_step)
            ),
            valid=res.valid.reshape(batch_shape),
            plan_id=self.plan_id,
        )


@final
class TrellisViterbiResult(StrictModule, NonTrainableState):
    """Exact maximum-likelihood Viterbi decoded bits, path states, and metric."""

    decoded_bits: Array
    decoded_states: Array
    path_metric: Array
    valid: Array
    plan_id: str = eqx.field(static=True)


@final
class TrellisViterbiPlan(StrictModule, NonTrainableState):
    """Exact Viterbi MLSE sequence decoder on BinaryTrellisSpec."""

    spec: BinaryTrellisSpec
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(self, spec: BinaryTrellisSpec, /) -> None:
        self.spec = spec
        self.plan_id = canonical_fingerprint(
            {"kind": "trellis-viterbi-plan", "spec_id": spec.spec_id}
        )

    def _decode_single(
        self, channel_llrs: Array, prior_llrs: Array
    ) -> TrellisViterbiResult:
        spec = self.spec
        dtype = channel_llrs.dtype
        num_states = spec.num_states
        neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        input_finite = jnp.all(jnp.isfinite(channel_llrs)) & jnp.all(
            jnp.isfinite(prior_llrs)
        )
        safe_ch = jnp.where(jnp.isfinite(channel_llrs), channel_llrs, zero)
        safe_pr = jnp.where(jnp.isfinite(prior_llrs), prior_llrs, zero)
        gamma = _branch_metrics(spec, safe_ch, safe_pr)  # (T, S, 2)
        destinations = spec.next_state.reshape((-1,))
        transition_ids = jnp.arange(2 * num_states, dtype=jnp.int32)
        no_transition = jnp.asarray(2 * num_states, dtype=jnp.int32)
        metric_init = jnp.full((num_states,), neg_inf, dtype=dtype).at[0].set(zero)

        def fwd_step(metric: Array, gamma_t: Array) -> tuple[Array, tuple[Array, Array]]:
            scores = (metric[:, None] + gamma_t).reshape((-1,))
            best_metric = segment_max(scores, destinations, num_states)
            best_flat = segment_min(
                jnp.where(
                    scores == best_metric[destinations], transition_ids, no_transition
                ),
                destinations,
                num_states,
            )
            best_flat = jnp.where(best_flat < no_transition, best_flat, 0)
            prev_state, prev_input = best_flat // 2, best_flat % 2
            return best_metric, (prev_state, prev_input)

        final_metric, (prev_states, prev_inputs) = jax.lax.scan(
            fwd_step, metric_init, gamma
        )
        end_state = (
            jnp.asarray(0, dtype=jnp.int32)
            if spec.terminated
            else jnp.argmax(final_metric).astype(jnp.int32)
        )
        best_score = final_metric[end_state]

        def tb_step(
            cur_state: Array, ptrs: tuple[Array, Array]
        ) -> tuple[Array, tuple[Array, Array]]:
            p_st, p_in = ptrs
            prev_s = p_st[cur_state]
            bit = p_in[cur_state]
            return prev_s, (bit, cur_state)

        _, (bits_rev, states_rev) = jax.lax.scan(
            tb_step, end_state, (prev_states[::-1], prev_inputs[::-1])
        )
        return TrellisViterbiResult(
            decoded_bits=bits_rev[::-1],
            decoded_states=states_rev[::-1],
            path_metric=best_score,
            valid=input_finite & jnp.isfinite(best_score),
            plan_id=self.plan_id,
        )

    def decode(
        self,
        channel_llrs: ArrayLike,
        /,
        *,
        prior_llrs: ArrayLike | None = None,
    ) -> TrellisViterbiResult:
        """Run exact Viterbi maximum-likelihood sequence decoding."""
        ch = jnp.asarray(channel_llrs)
        if jnp.iscomplexobj(ch):
            raise TypeError("channel_llrs must be real-valued.")
        if not jnp.issubdtype(ch.dtype, jnp.inexact):
            ch = ch.astype(jnp.float64)
        if ch.ndim < 2 or ch.shape[-1] != self.spec.output_bits_per_step:
            raise ValueError(
                f"channel_llrs must end with shape (T, {self.spec.output_bits_per_step}); "
                f"got {ch.shape}."
            )
        batch_shape = ch.shape[:-2]
        time_steps = ch.shape[-2]
        pr = (
            jnp.zeros(batch_shape + (time_steps,), dtype=ch.dtype)
            if prior_llrs is None
            else jnp.asarray(prior_llrs, dtype=ch.dtype)
        )
        if pr.shape != batch_shape + (time_steps,):
            raise ValueError(
                f"prior_llrs must have shape {batch_shape + (time_steps,)}; got {pr.shape}."
            )
        if not batch_shape:
            return self._decode_single(ch, pr)
        batch_size = prod(batch_shape)
        flat_ch = ch.reshape((batch_size, time_steps, self.spec.output_bits_per_step))
        flat_pr = pr.reshape((batch_size, time_steps))
        res = jax.vmap(self._decode_single)(flat_ch, flat_pr)
        return TrellisViterbiResult(
            decoded_bits=res.decoded_bits.reshape(batch_shape + (time_steps,)),
            decoded_states=res.decoded_states.reshape(batch_shape + (time_steps,)),
            path_metric=res.path_metric.reshape(batch_shape),
            valid=res.valid.reshape(batch_shape),
            plan_id=self.plan_id,
        )


@final
class IterativeTurboResult(StrictModule, NonTrainableState):
    """Coupled iterative turbo decoding posteriors, decisions, and residuals."""

    posterior_llrs: Array
    hard_bits: Array
    iteration_residuals: Array
    valid: Array
    plan_id: str = eqx.field(static=True)


@final
class IterativeTurboPlan(StrictModule, NonTrainableState):
    """Parallel concatenated iterative turbo decoder coupling two TrellisBCJRPlans."""

    __strict_contract__ = True

    upper: TrellisBCJRPlan
    lower: TrellisBCJRPlan
    interleaver: Int32[TurboFrameDim]
    deinterleaver: Int32[TurboFrameDim]
    frame_length: Size[TurboFrameDim] = eqx.field(static=True)
    num_iterations: int = eqx.field(static=True)
    extrinsic_scaling: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        upper: TrellisBCJRPlan,
        lower: TrellisBCJRPlan,
        interleaver: ArrayLike,
        /,
        *,
        num_iterations: int = 6,
        extrinsic_scaling: float = 0.75,
    ) -> None:
        if any(
            component.spec.output_bits_per_step != 2
            or component.spec.systematic_output_index is None
            for component in (upper, lower)
        ):
            raise ValueError(
                "Each Turbo component must have one systematic and one parity output."
            )
        perm = np.asarray(interleaver)
        if perm.ndim != 1 or not np.issubdtype(perm.dtype, np.integer):
            raise ValueError("interleaver must be a 1D integer permutation.")
        length = perm.shape[0]
        if length < 1 or set(perm.tolist()) != set(range(length)):
            raise ValueError(
                "interleaver must be a valid permutation of 0..frame_length-1."
            )
        if (
            isinstance(num_iterations, bool)
            or not isinstance(num_iterations, int)
            or num_iterations < 1
        ):
            raise ValueError("num_iterations must be a positive integer.")
        scale = float(extrinsic_scaling)
        if not isfinite(scale) or not 0.0 < scale <= 1.0:
            raise ValueError("extrinsic_scaling must lie in (0, 1].")
        inv = np.empty_like(perm, dtype=np.int32)
        inv[perm] = np.arange(length, dtype=np.int32)
        self.upper = upper
        self.lower = lower
        self.interleaver = jnp.asarray(perm, dtype=jnp.int32)
        self.deinterleaver = jnp.asarray(inv, dtype=jnp.int32)
        self.frame_length = length
        self.num_iterations = num_iterations
        self.extrinsic_scaling = scale
        self.plan_id = canonical_fingerprint(
            {
                "kind": "iterative-turbo-plan",
                "upper": upper.plan_id,
                "lower": lower.plan_id,
                "interleaver": perm.astype(np.int32).tolist(),
                "num_iterations": num_iterations,
                "extrinsic_scaling": scale,
            }
        )

    def decode(
        self,
        systematic_llrs: ArrayLike,
        parity1_llrs: ArrayLike,
        parity2_llrs: ArrayLike,
        /,
    ) -> IterativeTurboResult:
        """Run coupled iterative turbo decoding over systematic and two parity LLR streams."""
        sys_l = jnp.asarray(systematic_llrs)
        p1_l = jnp.asarray(parity1_llrs)
        p2_l = jnp.asarray(parity2_llrs)
        if jnp.iscomplexobj(sys_l) or jnp.iscomplexobj(p1_l) or jnp.iscomplexobj(p2_l):
            raise TypeError("Turbo channel LLRs must be real-valued.")
        dtype = jnp.result_type(sys_l, p1_l, p2_l)
        if not jnp.issubdtype(dtype, jnp.inexact):
            dtype = jnp.dtype(jnp.float64)
        sys_l, p1_l, p2_l = (llrs.astype(dtype) for llrs in (sys_l, p1_l, p2_l))
        if sys_l.ndim < 1 or sys_l.shape[-1] != self.frame_length:
            raise ValueError(
                f"systematic_llrs must end with length {self.frame_length}; got {sys_l.shape}."
            )
        if p1_l.shape != sys_l.shape or p2_l.shape != sys_l.shape:
            raise ValueError(
                "parity1_llrs and parity2_llrs must match systematic_llrs shape."
            )
        interleaved_sys = sys_l[..., self.interleaver]
        ch1 = jnp.stack(
            [p1_l, sys_l]
            if self.upper.spec.systematic_output_index == 1
            else [sys_l, p1_l],
            axis=-1,
        )
        ch2 = jnp.stack(
            [p2_l, interleaved_sys]
            if self.lower.spec.systematic_output_index == 1
            else [interleaved_sys, p2_l],
            axis=-1,
        )
        scale = jnp.asarray(self.extrinsic_scaling, dtype=dtype)
        prior1_init = jnp.zeros_like(sys_l)

        def turbo_iter(
            prior1: Array, _: None
        ) -> tuple[Array, tuple[Array, Array, Array]]:
            res1 = self.upper.decode(ch1, prior_llrs=prior1)
            prior2 = scale * res1.extrinsic_llrs[..., self.interleaver]
            res2 = self.lower.decode(ch2, prior_llrs=prior2)
            next_prior1 = scale * res2.extrinsic_llrs[..., self.deinterleaver]
            post_deint = res2.posterior_llrs[..., self.deinterleaver]
            residual = jnp.max(jnp.abs(next_prior1 - prior1), axis=-1)
            return next_prior1, (post_deint, residual, res1.valid & res2.valid)

        _, (posts, residuals, valids) = jax.lax.scan(
            turbo_iter, prior1_init, xs=None, length=self.num_iterations
        )
        final_post = posts[-1]
        hard = jnp.where(
            final_post < jnp.asarray(0.0, dtype=dtype),
            jnp.asarray(1, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        )
        return IterativeTurboResult(
            posterior_llrs=final_post,
            hard_bits=hard,
            iteration_residuals=jnp.moveaxis(residuals, 0, -1),
            valid=jnp.all(valids, axis=0),
            plan_id=self.plan_id,
        )


__all__ = [
    "BinaryTrellisSpec",
    "IterativeTurboPlan",
    "IterativeTurboResult",
    "TrellisBCJRPlan",
    "TrellisBCJRResult",
    "TrellisMetricMode",
    "TrellisOutputDim",
    "TrellisStateDim",
    "TrellisViterbiPlan",
    "TrellisViterbiResult",
    "TurboFrameDim",
    "convolutional_trellis",
    "trellis_encode",
]
