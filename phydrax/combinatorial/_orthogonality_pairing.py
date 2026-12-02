#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Incremental lower-triangular Gram state and semi-orthogonal weighted clique pairing."""

from __future__ import annotations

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
from ..typing import checked, Dim, Float, parse, Size


class EntityDim(Dim):
    """Number of candidate entities for orthogonality grouping."""


class PackedGramDim(Dim):
    """Packed lower-triangular length N * (N + 1) // 2."""


type OrthogonalityScoringMode = Literal["linear-weight", "sinr-sum-rate"]


def _packed_index(row: Array, col: Array) -> Array:
    hi = jnp.maximum(row, col)
    lo = jnp.minimum(row, col)
    return (hi * (hi + 1)) // 2 + lo


def _vector_norms(vectors: Array) -> Array:
    return jnp.sqrt(jnp.sum(jnp.real(vectors * jnp.conj(vectors)), axis=-1))


@final
class IncrementalGramState(StrictModule, NonTrainableState):
    """Packed lower-triangular normalized inner-product Gram matrix |<h_i, h_j>| / (||h_i|| ||h_j||)."""

    __strict_contract__ = True

    vectors: Array
    norms: Float[EntityDim]
    gram_packed: Float[PackedGramDim]
    num_entities: Size[EntityDim] = eqx.field(static=True)
    packed_size: Size[PackedGramDim] = eqx.field(static=True)
    zero_norm_tolerance: float = eqx.field(static=True)

    def __init__(
        self,
        vectors: Array,
        norms: Array,
        gram_packed: Array,
        /,
        *,
        zero_norm_tolerance: float = 1e-12,
    ) -> None:
        if vectors.ndim != 2 or vectors.shape[0] < 1 or vectors.shape[1] < 1:
            raise ValueError("vectors must have shape (N, D) with N >= 1, D >= 1.")
        n_ent = vectors.shape[0]
        tol = float(zero_norm_tolerance)
        if not isfinite(tol) or tol < 0.0:
            raise ValueError("zero_norm_tolerance must be finite and non-negative.")
        self.vectors = vectors
        self.norms = norms
        self.gram_packed = gram_packed
        self.num_entities = n_ent
        self.packed_size = (n_ent * (n_ent + 1)) // 2
        self.zero_norm_tolerance = tol


def initialize_incremental_gram(
    vectors: ArrayLike,
    /,
    *,
    zero_norm_tolerance: float = 1e-12,
) -> IncrementalGramState:
    """Construct packed lower-triangular normalized Gram state from (N, D) vectors."""
    vecs = jnp.asarray(vectors)
    if not jnp.issubdtype(vecs.dtype, jnp.inexact):
        vecs = vecs.astype(jnp.float64)
    if vecs.ndim != 2 or vecs.shape[0] < 1 or vecs.shape[1] < 1:
        raise ValueError("vectors must have shape (N, D) with N >= 1, D >= 1.")
    n_ent = vecs.shape[0]
    real_dtype = vecs.real.dtype
    tol = jnp.asarray(zero_norm_tolerance, dtype=real_dtype)
    norms = _vector_norms(vecs)
    rows_np, cols_np = np.tril_indices(n_ent)
    rows = jnp.asarray(rows_np, dtype=jnp.int32)
    cols = jnp.asarray(cols_np, dtype=jnp.int32)
    inner = jnp.sum(vecs[rows] * jnp.conj(vecs[cols]), axis=-1)
    denom = norms[rows] * norms[cols]
    valid_pair = (norms[rows] > tol) & (norms[cols] > tol)
    safe_denom = jnp.where(valid_pair, denom, jnp.asarray(1.0, dtype=real_dtype))
    corr = jnp.where(
        valid_pair,
        jnp.clip(
            jnp.abs(inner) / safe_denom,
            jnp.asarray(0.0, dtype=real_dtype),
            jnp.asarray(1.0, dtype=real_dtype),
        ),
        jnp.asarray(0.0, dtype=real_dtype),
    )
    diag_mask = rows == cols
    corr = jnp.where(
        diag_mask,
        jnp.where(
            norms[rows] > tol,
            jnp.asarray(1.0, dtype=real_dtype),
            jnp.asarray(0.0, dtype=real_dtype),
        ),
        corr,
    )
    return IncrementalGramState(
        vecs,
        norms,
        corr,
        zero_norm_tolerance=zero_norm_tolerance,
    )


@checked
def update_dirty_rows(
    state: IncrementalGramState,
    dirty_indices: ArrayLike,
    updated_vectors: ArrayLike,
    /,
) -> IncrementalGramState:
    """Recompute ONLY the dirty rows and columns of the packed normalized Gram matrix."""
    dirty = jnp.asarray(dirty_indices, dtype=jnp.int32)
    if dirty.ndim != 1:
        raise ValueError("dirty_indices must be a 1D integer array.")
    upd = jnp.asarray(updated_vectors, dtype=state.vectors.dtype)
    if upd.shape != (dirty.shape[0], state.vectors.shape[1]):
        raise ValueError(
            f"updated_vectors must have shape {(dirty.shape[0], state.vectors.shape[1])}; "
            f"got {upd.shape}."
        )
    if dirty.shape[0] == 0:
        return state
    real_dtype = state.norms.dtype
    tol = jnp.asarray(state.zero_norm_tolerance, dtype=real_dtype)
    new_vecs = state.vectors.at[dirty].set(upd)
    new_dirty_norms = _vector_norms(upd)
    new_norms = state.norms.at[dirty].set(new_dirty_norms)

    all_cols = jnp.arange(state.num_entities, dtype=jnp.int32)
    # Compute pairwise inner products only between dirty rows (K, D) and all vectors (N, D): O(K * N * D)
    # Use the exact same elementwise reduction order as initialize_incremental_gram for bitwise parity:
    # row_idx >= col_idx => vecs[row] * conj(vecs[col])
    hi = jnp.maximum(dirty[:, None], all_cols[None, :])
    lo = jnp.minimum(dirty[:, None], all_cols[None, :])
    inner = jnp.sum(new_vecs[hi] * jnp.conj(new_vecs[lo]), axis=-1)  # (K, N)
    denom = new_norms[hi] * new_norms[lo]
    valid_pair = (new_norms[hi] > tol) & (new_norms[lo] > tol)
    safe_denom = jnp.where(valid_pair, denom, jnp.asarray(1.0, dtype=real_dtype))
    corr = jnp.where(
        valid_pair,
        jnp.clip(
            jnp.abs(inner) / safe_denom,
            jnp.asarray(0.0, dtype=real_dtype),
            jnp.asarray(1.0, dtype=real_dtype),
        ),
        jnp.asarray(0.0, dtype=real_dtype),
    )
    diag_mask = hi == lo
    corr = jnp.where(
        diag_mask,
        jnp.where(
            new_norms[hi] > tol,
            jnp.asarray(1.0, dtype=real_dtype),
            jnp.asarray(0.0, dtype=real_dtype),
        ),
        corr,
    )
    packed_idx = _packed_index(hi, lo).reshape((-1,))
    new_gram = state.gram_packed.at[packed_idx].set(corr.reshape((-1,)))
    return IncrementalGramState(
        new_vecs,
        new_norms,
        new_gram,
        zero_norm_tolerance=state.zero_norm_tolerance,
    )


@checked
def unpack_gram_matrix(state: IncrementalGramState, /) -> Array:
    """Unpack the lower-triangular normalized Gram state into a symmetric (N, N) matrix."""
    n_ent = state.num_entities
    idx = jnp.arange(n_ent, dtype=jnp.int32)
    packed = _packed_index(idx[:, None], idx[None, :])
    return state.gram_packed[packed]


@final
class OrthogonalityPairingResult(StrictModule, NonTrainableState):
    """Co-scheduled semi-orthogonal groups, entity assignments, scores, and correlation evidence."""

    group_members: Array
    group_valid: Array
    entity_group: Array
    group_scores: Array
    max_within_group_correlation: Array
    num_groups_used: Array
    valid: Array
    plan_id: str = eqx.field(static=True)


@final
class OrthogonalityPairingPlan(StrictModule, NonTrainableState):
    """Weighted clique / semi-orthogonal grouping under correlation, size, and layer caps."""

    correlation_threshold: float = eqx.field(static=True)
    max_group_size: int = eqx.field(static=True)
    max_layers_per_group: int | None = eqx.field(static=True)
    max_groups: int | None = eqx.field(static=True)
    scoring_mode: OrthogonalityScoringMode = eqx.field(static=True)
    noise_variance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        correlation_threshold: float = 0.3,
        max_group_size: int = 4,
        max_layers_per_group: int | None = None,
        max_groups: int | None = None,
        scoring_mode: OrthogonalityScoringMode = "linear-weight",
        noise_variance: float = 0.1,
    ) -> None:
        parsed_mode = parse(scoring_mode, OrthogonalityScoringMode, "scoring_mode")
        rho = float(correlation_threshold)
        if not isfinite(rho) or not 0.0 <= rho <= 1.0:
            raise ValueError("correlation_threshold must lie in [0, 1].")
        if isinstance(max_group_size, bool) or not isinstance(max_group_size, Integral):
            raise TypeError("max_group_size must be a positive integer.")
        g_size = int(max_group_size)
        if g_size < 1:
            raise ValueError("max_group_size must be positive.")
        if max_layers_per_group is not None:
            if isinstance(max_layers_per_group, bool) or not isinstance(
                max_layers_per_group, Integral
            ):
                raise TypeError(
                    "max_layers_per_group must be a positive integer or None."
                )
            max_layers: int | None = int(max_layers_per_group)
            if max_layers < 1:
                raise ValueError("max_layers_per_group must be positive.")
        else:
            max_layers = None
        if max_groups is not None:
            if isinstance(max_groups, bool) or not isinstance(max_groups, Integral):
                raise TypeError("max_groups must be a positive integer or None.")
            m_groups: int | None = int(max_groups)
            if m_groups < 1:
                raise ValueError("max_groups must be positive.")
        else:
            m_groups = None
        nv = float(noise_variance)
        if not isfinite(nv) or nv <= 0.0:
            raise ValueError("noise_variance must be finite and positive.")
        self.correlation_threshold = rho
        self.max_group_size = g_size
        self.max_layers_per_group = max_layers
        self.max_groups = m_groups
        self.scoring_mode = parsed_mode
        self.noise_variance = nv
        self.plan_id = canonical_fingerprint(
            {
                "kind": "orthogonality-pairing-plan",
                "correlation_threshold": rho,
                "max_group_size": g_size,
                "max_layers_per_group": max_layers,
                "max_groups": m_groups,
                "scoring_mode": parsed_mode,
                "noise_variance": nv,
            }
        )

    def _candidate_sinr_scores(
        self,
        member_mask: Array,
        weights: Array,
        gram: Array,
        norms: Array,
    ) -> Array:
        dtype = weights.dtype
        nv = jnp.asarray(self.noise_variance, dtype=dtype)
        snr = jnp.square(norms) / nv
        identity = jnp.eye(weights.shape[0], dtype=jnp.bool_)
        rho_sq = jnp.where(identity, 0, jnp.square(gram))
        # Column j contributes only j's additional interference to every
        # member; candidate j itself sees the current interference.
        current = rho_sq @ member_mask.astype(dtype)
        with_candidate = current[:, None] + rho_sq
        sinr = snr[:, None] / (1 + snr[:, None] * with_candidate)
        rates = weights[:, None] * jnp.log1p(sinr)
        return jnp.sum(jnp.where(member_mask[:, None] | identity, rates, 0), axis=0)

    @checked
    def pair(
        self,
        gram_state: IncrementalGramState,
        /,
        *,
        weights: ArrayLike | None = None,
        entity_layers: ArrayLike | None = None,
        eligible_mask: ArrayLike | None = None,
    ) -> OrthogonalityPairingResult:
        """Form semi-orthogonal co-scheduled groups respecting correlation and layer caps."""
        n_ent = gram_state.num_entities
        dtype = gram_state.norms.dtype
        w = (
            jnp.ones((n_ent,), dtype=dtype)
            if weights is None
            else jnp.asarray(weights, dtype=dtype)
        )
        if w.shape != (n_ent,):
            raise ValueError(f"weights must have shape ({n_ent},); got {w.shape}.")
        layers = (
            jnp.ones((n_ent,), dtype=jnp.int32)
            if entity_layers is None
            else jnp.asarray(entity_layers)
        )
        if layers.shape != (n_ent,):
            raise ValueError(
                f"entity_layers must have shape ({n_ent},); got {layers.shape}."
            )
        if not jnp.issubdtype(layers.dtype, jnp.integer):
            raise TypeError("entity_layers must have an integer dtype.")
        elig = (
            jnp.ones((n_ent,), dtype=jnp.bool_)
            if eligible_mask is None
            else jnp.asarray(eligible_mask, dtype=jnp.bool_)
        )
        if elig.shape != (n_ent,):
            raise ValueError(
                f"eligible_mask must have shape ({n_ent},); got {elig.shape}."
            )

        input_finite = (
            jnp.all(jnp.isfinite(w))
            & jnp.all(jnp.isfinite(gram_state.gram_packed))
            & jnp.all(jnp.isfinite(gram_state.norms))
            & jnp.all(layers >= 0)
        )
        gram = unpack_gram_matrix(gram_state)
        num_groups = n_ent if self.max_groups is None else min(self.max_groups, n_ent)
        max_g_size = min(self.max_group_size, n_ent)
        layer_cap = self.max_layers_per_group
        rho_max = jnp.asarray(self.correlation_threshold, dtype=dtype)
        neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        compatible = gram <= rho_max + jnp.asarray(1e-12, dtype=dtype)

        def build_group(
            unassigned: Array, group_idx: Array
        ) -> tuple[Array, tuple[Array, Array, Array, Array]]:
            init_members = jnp.full((max_g_size,), -1, dtype=jnp.int32)
            init_valid = jnp.zeros((max_g_size,), dtype=jnp.bool_)
            init_mask = jnp.zeros((n_ent,), dtype=jnp.bool_)
            init_layers = jnp.asarray(0, dtype=layers.dtype)
            init_score = zero

            def add_member(
                carry: tuple[Array, Array, Array, Array, Array, Array], slot: Array
            ) -> tuple[tuple[Array, Array, Array, Array, Array, Array], None]:
                rem, mem, m_valid, m_mask, used_l, cur_score = carry
                # Candidate i must be unassigned, eligible, fit layer cap, and orthogonal to all m_mask
                fits_layer = True if layer_cap is None else layers <= layer_cap - used_l
                # Compatible with every current member in m_mask
                ortho_ok = jnp.all(compatible | ~m_mask[None, :], axis=-1)
                cand_ok = rem & elig & fits_layer & ortho_ok

                match self.scoring_mode:
                    case "linear-weight":
                        gains = w
                    case "sinr-sum-rate":
                        gains = (
                            self._candidate_sinr_scores(m_mask, w, gram, gram_state.norms)
                            - cur_score
                        )
                    case unreachable:
                        assert_never(unreachable)

                # For slot > 0 in sinr-sum-rate mode, require positive marginal gain
                positive_gain = (slot == 0) | (gains > zero)
                effective_ok = cand_ok & (
                    positive_gain
                    if self.scoring_mode == "sinr-sum-rate"
                    else jnp.asarray(True)
                )
                scored = jnp.where(effective_ok, gains, neg_inf)
                best_i = jnp.argmax(scored).astype(jnp.int32)
                best_gain = scored[best_i]
                take = jnp.isfinite(best_gain)
                next_rem = rem.at[best_i].set(rem[best_i] & ~take)
                next_mem = mem.at[slot].set(jnp.where(take, best_i, mem[slot]))
                next_valid = m_valid.at[slot].set(take)
                next_mask = m_mask.at[best_i].set(m_mask[best_i] | take)
                next_l = used_l
                if layer_cap is not None:
                    next_l = used_l + jnp.where(take, layers[best_i], 0)
                next_score = cur_score + jnp.where(take, best_gain, zero)
                return (
                    next_rem,
                    next_mem,
                    next_valid,
                    next_mask,
                    next_l,
                    next_score,
                ), None

            (next_unassigned, mem, m_valid, m_mask, _, final_score), _ = jax.lax.scan(
                add_member,
                (
                    unassigned,
                    init_members,
                    init_valid,
                    init_mask,
                    init_layers,
                    init_score,
                ),
                jnp.arange(max_g_size, dtype=jnp.int32),
            )
            # Compute max off-diagonal correlation within this group
            pair_mask = (m_mask[:, None] & m_mask[None, :]) & ~jnp.eye(
                n_ent, dtype=jnp.bool_
            )
            max_corr = jnp.max(jnp.where(pair_mask, gram, zero))
            del group_idx
            return next_unassigned, (mem, m_valid, final_score, max_corr)

        _, (g_members, g_valid, g_scores, g_max_corrs) = jax.lax.scan(
            build_group,
            jnp.ones((n_ent,), dtype=jnp.bool_),
            jnp.arange(num_groups, dtype=jnp.int32),
        )

        # Build entity_group map (-1 if unassigned)
        entity_group = jnp.full((n_ent,), -1, dtype=jnp.int32)
        group_ids = jnp.broadcast_to(
            jnp.arange(num_groups, dtype=jnp.int32)[:, None], (num_groups, max_g_size)
        )
        flat_ent = jnp.where(g_valid, g_members, jnp.asarray(0, dtype=jnp.int32)).reshape(
            (-1,)
        )
        flat_gid = jnp.where(
            g_valid, group_ids, jnp.asarray(-1, dtype=jnp.int32)
        ).reshape((-1,))
        flat_val = g_valid.reshape((-1,))

        def assign_ent(eg: Array, item: tuple[Array, Array, Array]) -> tuple[Array, None]:
            e_idx, gid, is_v = item
            return eg.at[e_idx].set(jnp.where(is_v, gid, eg[e_idx])), None

        entity_group, _ = jax.lax.scan(
            assign_ent, entity_group, (flat_ent, flat_gid, flat_val)
        )
        overall_max_corr = jnp.max(g_max_corrs)
        groups_used = jnp.sum(
            jnp.any(g_valid, axis=-1).astype(jnp.int32), dtype=jnp.int32
        )
        valid = input_finite & (
            overall_max_corr <= rho_max + jnp.asarray(1e-9, dtype=dtype)
        )
        return OrthogonalityPairingResult(
            group_members=g_members,
            group_valid=g_valid,
            entity_group=entity_group,
            group_scores=g_scores,
            max_within_group_correlation=overall_max_corr,
            num_groups_used=groups_used,
            valid=valid,
            plan_id=self.plan_id,
        )


__all__ = [
    "EntityDim",
    "IncrementalGramState",
    "OrthogonalityPairingPlan",
    "OrthogonalityPairingResult",
    "OrthogonalityScoringMode",
    "PackedGramDim",
    "initialize_incremental_gram",
    "unpack_gram_matrix",
    "update_dirty_rows",
]
