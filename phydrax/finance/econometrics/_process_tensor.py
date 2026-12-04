#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Non-Markovian multi-time MPO process-tensor memory for discrete market sequences (WS-10)."""

from __future__ import annotations

import math
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ...tensor_network._causal_process import CausalProcessTensor, CombLegSpec
from ...tensor_network._process_causality import (
    ProcessCombCausalityReport,
    ProcessSequenceLikelihood,
    validate_process_comb_causality,
)
from ...tensor_network._process_compression import (
    ProcessMemoryProjectionResult,
    project_process_memory_subspace,
)
from ...tensor_network._process_tensor import ProcessTensorMPO, QuantumIntervention
from ...typing import checked
from ..core import FinanceEvidenceBinding, PhysicalLaw


def _process_tensor_evidence(
    data_id: str, spec_id: str, route: str
) -> FinanceEvidenceBinding:
    return FinanceEvidenceBinding(
        (
            canonical_fingerprint(
                {"kind": "process-tensor-data-evidence", "data": data_id}
            ),
        ),
        (
            canonical_fingerprint(
                {"kind": "process-tensor-model-evidence", "model": spec_id}
            ),
        ),
        (
            canonical_fingerprint(
                {"kind": "process-tensor-numerical-evidence", "route": route}
            ),
        ),
        (
            canonical_fingerprint(
                {
                    "kind": "process-tensor-use-evidence",
                    "trade_emission": False,
                    "candidate_only": True,
                }
            ),
        ),
    )


def _positive_int(value: int, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < 1:
        raise ValueError(f"{name} must be positive.")
    return value


def _positive_float(value: float, name: str, /) -> float:
    resolved = float(value)
    if not math.isfinite(resolved) or resolved <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return resolved


def _nonnegative_float(value: float, name: str, /) -> float:
    resolved = float(value)
    if not math.isfinite(resolved) or resolved < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return resolved


def _nonempty_token(value: str, name: str, /) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value.strip()


@final
class MarketProcessTensorSpec(StrictModule):
    """Specification for discrete-alphabet multi-time MPO process-tensor memory."""

    alphabet_size: int = eqx.field(static=True)
    memory_length: int = eqx.field(static=True)
    max_bond_dimension: int = eqx.field(static=True)
    smoothing: float = eqx.field(static=True)
    causality_tolerance: float = eqx.field(static=True)
    compression_tolerance: float = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        alphabet_size: int,
        memory_length: int,
        /,
        *,
        max_bond_dimension: int = 8,
        smoothing: float = 1.0e-2,
        causality_tolerance: float = 1.0e-10,
        compression_tolerance: float = 1.0e-3,
    ) -> None:
        alpha_sz = _positive_int(alphabet_size, "alphabet_size")
        mem_len = _positive_int(memory_length, "memory_length")
        if alpha_sz < 2:
            raise ValueError("alphabet_size must be at least 2.")
        if mem_len < 2:
            raise ValueError("memory_length must be at least 2.")
        if alpha_sz**mem_len > 65_536:
            raise ValueError(
                "alphabet_size ** memory_length exceeds bounded dense joint-table capacity (65536)."
            )
        bond = _positive_int(max_bond_dimension, "max_bond_dimension")
        smooth = _positive_float(smoothing, "smoothing")
        caus_tol = _positive_float(causality_tolerance, "causality_tolerance")
        comp_tol = _nonnegative_float(compression_tolerance, "compression_tolerance")
        self.alphabet_size = alpha_sz
        self.memory_length = mem_len
        self.max_bond_dimension = bond
        self.smoothing = smooth
        self.causality_tolerance = caus_tol
        self.compression_tolerance = comp_tol
        self.spec_id = canonical_fingerprint(
            {
                "kind": "finance-market-process-tensor-spec",
                "alphabet_size": alpha_sz,
                "memory_length": mem_len,
                "max_bond_dimension": bond,
                "smoothing": smooth,
                "causality_tolerance": caus_tol,
                "compression_tolerance": comp_tol,
            }
        )


@final
class MarketProcessTensorResult(StrictModule):
    """Fitted non-Markovian MPO process tensor with comb causality and log-loss evidence."""

    process_tensor: ProcessTensorMPO
    causal_process: CausalProcessTensor | None
    compression_result: ProcessMemoryProjectionResult | None
    causality_report: ProcessCombCausalityReport
    sequence_likelihood: ProcessSequenceLikelihood
    transition_kernels: tuple[Array, ...]
    hankel_singular_values: tuple[Array, ...]
    causality_residual: Array
    training_log_loss: Array
    held_out_log_loss: Array
    markov1_baseline_log_loss: Array
    valid: Array
    bond_dimensions: tuple[int, ...] = eqx.field(static=True)
    candidate_only: bool = eqx.field(static=True)
    spec: MarketProcessTensorSpec
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    data_id: str = eqx.field(static=True)
    law_id: str = eqx.field(static=True)


@final
class NonMarkovianPredictionResult(StrictModule):
    """Conditional next-state distributions predicted by a fitted market process tensor."""

    next_state_probabilities: Array
    prefix_probabilities: Array
    memory_posteriors: Array
    valid: Array
    prefix_length: int = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)


def _extract_windows_and_bigrams(
    sequences: ArrayLike, alphabet_size: int, memory_length: int, name: str, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.asarray(sequences)
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"{name} must contain integer discrete symbols.")
    arr = arr.astype(np.int64, copy=False)
    if arr.ndim == 1:
        if arr.shape[0] < memory_length:
            raise ValueError(
                f"1D {name} length ({arr.shape[0]}) must be >= memory_length ({memory_length})."
            )
        count = arr.shape[0] - memory_length + 1
        windows = np.lib.stride_tricks.sliding_window_view(arr, memory_length).copy()
        if windows.shape != (count, memory_length):
            raise ValueError("Unexpected sliding-window shape.")
        prev_syms = arr[:-1].copy()
        next_syms = arr[1:].copy()
    elif arr.ndim == 2:
        if arr.shape[0] < 1 or arr.shape[1] != memory_length:
            raise ValueError(
                f"2D {name} must have shape (num_windows, {memory_length}); got {arr.shape}."
            )
        windows = arr.copy()
        prev_syms = windows[:, :-1].reshape((-1,)).copy()
        next_syms = windows[:, 1:].reshape((-1,)).copy()
    else:
        raise ValueError(f"{name} must be 1D or 2D integer sequences.")
    if np.any(windows < 0) or np.any(windows >= alphabet_size):
        raise ValueError(f"{name} symbols must lie in [0, {alphabet_size - 1}].")
    return windows, prev_syms, next_syms


def _empirical_joint_counts(
    windows: np.ndarray, alphabet_size: int, memory_length: int, /
) -> np.ndarray:
    shape = (alphabet_size,) * memory_length
    counts = np.zeros((alphabet_size**memory_length,), dtype=np.float64)
    strides = alphabet_size ** np.arange(memory_length - 1, -1, -1, dtype=np.int64)
    flat_indices = windows @ strides
    np.add.at(counts, flat_indices, 1.0)
    return counts.reshape(shape)


def _cluster_predictive_states(
    joint_prob: np.ndarray,
    cut: int,
    max_bond: int,
    tolerance: float,
    /,
) -> tuple[np.ndarray, int]:
    """Deterministically lump prefix histories with matching future predictive laws."""
    alphabet = joint_prob.shape[0]
    length = joint_prob.ndim
    past_size = alphabet**cut
    future_size = alphabet ** (length - cut)
    unfolding = joint_prob.reshape((past_size, future_size))
    prefix_mass = np.sum(unfolding, axis=1)
    predictive = unfolding / np.maximum(prefix_mass[:, None], 1.0e-300)

    clusters: list[list[int]] = [[idx] for idx in range(past_size)]
    masses = prefix_mass.astype(np.float64, copy=True)
    means = predictive.astype(np.float64, copy=True)
    active = np.ones((past_size,), dtype=np.bool_)
    num_active = past_size

    if past_size * past_size * future_size <= 4_000_000:
        raw_dist = np.linalg.norm(means[:, None, :] - means[None, :, :], axis=-1)
    else:
        sq_norms = np.sum(means * means, axis=1)
        sq_dist = np.maximum(
            sq_norms[:, None] + sq_norms[None, :] - 2.0 * (means @ means.T), 0.0
        )
        raw_dist = np.sqrt(sq_dist)
    tri_mask = np.triu(np.ones((past_size, past_size), dtype=np.bool_), k=1)
    dist_mat = np.where(tri_mask, raw_dist, np.inf)

    while num_active > 1:
        flat_idx = int(np.argmin(dist_mat))
        left_i, right_j = divmod(flat_idx, past_size)
        best_dist = float(dist_mat[left_i, right_j])
        if num_active <= max_bond and best_dist > tolerance:
            break
        new_mass = float(masses[left_i] + masses[right_j])
        new_mean = (
            masses[left_i] * means[left_i] + masses[right_j] * means[right_j]
        ) / max(new_mass, 1.0e-300)
        clusters[left_i] = sorted(clusters[left_i] + clusters[right_j])
        clusters[right_j] = []
        masses[left_i] = new_mass
        means[left_i] = new_mean
        active[right_j] = False
        num_active -= 1

        dist_mat[right_j, :] = np.inf
        dist_mat[:, right_j] = np.inf
        updated = np.linalg.norm(means - new_mean[None, :], axis=1)
        if left_i > 0:
            dist_mat[:left_i, left_i] = np.where(
                active[:left_i], updated[:left_i], np.inf
            )
        if left_i + 1 < past_size:
            dist_mat[left_i, left_i + 1 :] = np.where(
                active[left_i + 1 :], updated[left_i + 1 :], np.inf
            )

    active_clusters = [members for members in clusters if members]
    active_clusters.sort(key=lambda members: members[0])
    assignment = np.zeros((past_size,), dtype=np.int32)
    for cluster_id, members in enumerate(active_clusters):
        for member in members:
            assignment[member] = cluster_id
    return assignment, len(active_clusters)


def _build_transition_kernels(
    joint_prob: np.ndarray,
    assignments: list[np.ndarray],
    bond_dims: list[int],
    /,
) -> tuple[np.ndarray, ...]:
    """Compute exact normalized non-negative slot transition kernels Gamma^(k)[l, x, r]."""
    alphabet = joint_prob.shape[0]
    length = joint_prob.ndim
    kernels: list[np.ndarray] = []
    for slot in range(length):
        chi_l = bond_dims[slot]
        chi_r = bond_dims[slot + 1]
        # Marginal joint distribution over prefix x_0..x_slot.
        sum_axes = tuple(range(slot + 1, length))
        marginal = np.sum(joint_prob, axis=sum_axes) if sum_axes else joint_prob
        marginal_2d = marginal.reshape((alphabet**slot, alphabet))
        left_assign = assignments[slot]
        right_assign = assignments[slot + 1]
        mass = np.zeros((chi_l, alphabet, chi_r), dtype=np.float64)
        for prefix_idx in range(alphabet**slot):
            l_state = int(left_assign[prefix_idx])
            base = prefix_idx * alphabet
            for sym in range(alphabet):
                r_state = int(right_assign[base + sym])
                mass[l_state, sym, r_state] += float(marginal_2d[prefix_idx, sym])
        row_totals = np.sum(mass, axis=(1, 2), keepdims=True)
        uniform = np.full(
            (chi_l, alphabet, chi_r), 1.0 / float(alphabet * chi_r), dtype=np.float64
        )
        gamma = np.where(
            row_totals > 0.0,
            mass / np.where(row_totals > 0.0, row_totals, 1.0),
            uniform,
        )
        kernels.append(gamma)
    return tuple(kernels)


def _mpo_tensors_from_kernels(
    kernels: tuple[Array, ...], alphabet_size: int, /
) -> list[Array]:
    """Embed classical slot kernels Gamma^(k)[l, b, r] into causal ProcessTensorMPO slots."""
    phys_dim = alphabet_size * alphabet_size
    trace_vec = jnp.eye(alphabet_size, dtype=jnp.float64).reshape((phys_dim,))
    idx = jnp.arange(alphabet_size, dtype=jnp.int32)
    diag_basis = (
        jnp.zeros((alphabet_size, phys_dim), dtype=jnp.float64)
        .at[idx, idx * alphabet_size + idx]
        .set(1.0)
    )
    mpo_tensors: list[Array] = []
    for gamma in kernels:
        # W[l, o, i, r] = sum_b Gamma[l, b, r] * e_{b,b}[o] * trace_vec[i].
        out_part = ein.contract("lbr,bo->lor", gamma, diag_basis)
        slot_tensor = ein.contract("lor,i->loir", out_part, trace_vec)
        mpo_tensors.append(slot_tensor)
    return mpo_tensors


def _build_causal_process_tensor(
    kernels: tuple[np.ndarray, ...],
    alphabet_size: int,
    process_id: str,
    /,
) -> tuple[CausalProcessTensor | None, ProcessMemoryProjectionResult | None]:
    """Construct exact CPTP CausalProcessTensor realization and verify memory projection."""
    max_bond = max(max(k.shape[0], k.shape[2]) for k in kernels)
    if alphabet_size * max_bond > 16:
        return None, None
    slot_count = len(kernels)
    spec = CombLegSpec(
        alphabet_size,
        max_bond,
        slot_count,
        spec_id=f"{process_id}:comb",
    )
    composite = alphabet_size * max_bond
    # Initial state: maximally mixed system tensor memory state |0><0|.
    init_state = np.zeros((composite, composite), dtype=np.float64)
    for a in range(alphabet_size):
        idx = a * max_bond + 0
        init_state[idx, idx] = 1.0 / float(alphabet_size)

    channels: list[Array] = []
    for gamma in kernels:
        chi_l, _, chi_r = gamma.shape
        padded = np.zeros((max_bond, alphabet_size, max_bond), dtype=np.float64)
        padded[:chi_l, :, :chi_r] = gamma
        for unused in range(chi_l, max_bond):
            padded[unused, 0, unused] = 1.0
        # Exact rank-1 CPTP Kraus operators K_{a,l,b,r} = sqrt(P(b,r|l)) |b,r><a,l|.
        kraus_ops: list[np.ndarray] = []
        for l_idx in range(max_bond):
            for b in range(alphabet_size):
                for r in range(max_bond):
                    weight = float(padded[l_idx, b, r])
                    if weight <= 0.0:
                        continue
                    amp = math.sqrt(weight)
                    row = b * max_bond + r
                    for a in range(alphabet_size):
                        op = np.zeros((composite, composite), dtype=np.float64)
                        op[row, a * max_bond + l_idx] = amp
                        kraus_ops.append(op)
        channels.append(jnp.asarray(np.stack(kraus_ops, axis=0), dtype=jnp.float64))

    causal = CausalProcessTensor(
        spec,
        jnp.asarray(init_state, dtype=jnp.float64),
        channels,
        process_id=process_id,
    )
    projection = project_process_memory_subspace(causal, max_bond)
    return causal, projection


def _predict_batch_from_kernels(
    kernels: tuple[Array, ...],
    prefixes: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Pure-JAX exact conditional next-state probabilities from MPO slot kernels."""
    prefix_len = prefixes.shape[-1]
    batch_size = prefixes.shape[0]
    tiny = jnp.asarray(jnp.finfo(jnp.float64).tiny, dtype=jnp.float64)

    def predict_one(seq: Array) -> tuple[Array, Array, Array]:
        state = jnp.ones((1,), dtype=jnp.float64)
        prefix_prob = jnp.asarray(1.0, dtype=jnp.float64)
        for slot in range(prefix_len):
            # Select slice Gamma^(slot)[:, x_slot, :] -> shape (chi_l, chi_r).
            step_mat = kernels[slot][:, seq[slot], :]
            unnorm = ein.contract("l,lr->r", state, step_mat)
            step_mass = jnp.sum(unnorm)
            positive = step_mass > jnp.asarray(0.0, dtype=jnp.float64)
            prefix_prob = prefix_prob * jnp.maximum(
                step_mass, jnp.asarray(0.0, dtype=jnp.float64)
            )
            state = jnp.where(
                positive,
                unnorm
                / jnp.where(positive, step_mass, jnp.asarray(1.0, dtype=jnp.float64)),
                jnp.full_like(unnorm, 1.0 / float(unnorm.shape[0])),
            )
        next_joint = ein.contract("l,lbr->br", state, kernels[prefix_len])
        next_probs = jnp.sum(next_joint, axis=-1)
        total = jnp.sum(next_probs)
        next_probs = next_probs / jnp.maximum(total, tiny)
        return next_probs, prefix_prob, state

    del batch_size
    return jax.vmap(predict_one)(prefixes)


def _evaluate_terminal_log_loss(
    kernels: tuple[Array, ...], windows: np.ndarray, /
) -> Array:
    prefixes = jnp.asarray(windows[:, :-1], dtype=jnp.int32)
    targets = jnp.asarray(windows[:, -1], dtype=jnp.int32)
    probs, _, _ = _predict_batch_from_kernels(kernels, prefixes)
    chosen = probs[jnp.arange(targets.shape[0], dtype=jnp.int32), targets]
    tiny = jnp.asarray(jnp.finfo(jnp.float64).tiny, dtype=jnp.float64)
    return -jnp.mean(jnp.log(jnp.maximum(chosen, tiny)))


def _evaluate_markov1_log_loss(
    prev_syms: np.ndarray,
    next_syms: np.ndarray,
    eval_windows: np.ndarray,
    alphabet_size: int,
    smoothing: float,
    /,
) -> Array:
    counts = np.full((alphabet_size, alphabet_size), smoothing, dtype=np.float64)
    np.add.at(counts, (prev_syms, next_syms), 1.0)
    trans = counts / np.sum(counts, axis=1, keepdims=True)
    eval_prev = eval_windows[:, -2]
    eval_next = eval_windows[:, -1]
    probs = jnp.asarray(trans[eval_prev, eval_next], dtype=jnp.float64)
    tiny = jnp.asarray(jnp.finfo(jnp.float64).tiny, dtype=jnp.float64)
    return -jnp.mean(jnp.log(jnp.maximum(probs, tiny)))


def _all_joint_probabilities(kernels: tuple[Array, ...], alphabet_size: int, /) -> Array:
    """Contract all L slots to recover the exact normalized d^L joint distribution."""
    # Start with bond vector (1,) and expand physical axes one slot at a time.
    state = jnp.ones((1,), dtype=jnp.float64)
    for gamma in kernels:
        # state has shape (..., chi_l); gamma has shape (chi_l, d, chi_r).
        state = jnp.tensordot(state, gamma, axes=([-1], [0]))
    # Final bond dimension is 1; squeeze it out.
    return state[..., 0].reshape((alphabet_size ** len(kernels),))


def contract_sequence_probability(
    result: MarketProcessTensorResult,
    sequence: ArrayLike,
    /,
) -> Array:
    """Contract ProcessTensorMPO with projective QuantumInterventions for one symbol sequence."""
    if not isinstance(result, MarketProcessTensorResult):
        raise TypeError("result must be a MarketProcessTensorResult.")
    seq = np.asarray(sequence)
    if not np.issubdtype(seq.dtype, np.integer) or seq.shape != (
        result.spec.memory_length,
    ):
        raise ValueError(
            f"sequence must be an integer vector of length {result.spec.memory_length}."
        )
    d = result.spec.alphabet_size
    if np.any(seq < 0) or np.any(seq >= d):
        raise ValueError(f"sequence symbols must lie in [0, {d - 1}].")
    interventions: list[QuantumIntervention] = []
    for slot, symbol in enumerate(seq):
        proj = jnp.zeros((1, d, d), dtype=jnp.float64)
        proj = proj.at[0, int(symbol), int(symbol)].set(1.0)
        interventions.append(
            QuantumIntervention(proj, intervention_id=f"measure:{slot}:{int(symbol)}")
        )
    contracted = result.process_tensor.contract(interventions)
    return jnp.where(
        contracted.valid, contracted.probability, jnp.asarray(0.0, dtype=jnp.float64)
    )


@checked
def fit_market_process_tensor(
    sequences: ArrayLike,
    spec: MarketProcessTensorSpec,
    law: PhysicalLaw,
    /,
    *,
    held_out_sequences: ArrayLike | None = None,
    data_id: str = "discrete-market-sequence",
) -> MarketProcessTensorResult:
    """Fit a causal non-Markovian MPO process tensor on discrete market/regime sequences."""
    resolved_data = _nonempty_token(data_id, "data_id")
    train_windows, train_prev, train_next = _extract_windows_and_bigrams(
        sequences, spec.alphabet_size, spec.memory_length, "sequences"
    )
    eval_windows = (
        None
        if held_out_sequences is None
        else _extract_windows_and_bigrams(
            held_out_sequences,
            spec.alphabet_size,
            spec.memory_length,
            "held_out_sequences",
        )[0]
    )

    counts = _empirical_joint_counts(
        train_windows, spec.alphabet_size, spec.memory_length
    )
    smoothed = counts + spec.smoothing
    joint_prob = smoothed / float(np.sum(smoothed))

    # Compute Hankel singular values across every temporal cut k = 1 .. L-1.
    hankel_svals: list[Array] = []
    assignments: list[np.ndarray] = [np.zeros((1,), dtype=np.int32)]
    bond_dims: list[int] = [1]
    for cut in range(1, spec.memory_length):
        unfold = joint_prob.reshape(
            (spec.alphabet_size**cut, spec.alphabet_size ** (spec.memory_length - cut))
        )
        svals = np.linalg.svd(unfold, compute_uv=False)
        hankel_svals.append(jnp.asarray(svals, dtype=jnp.float64))
        assign, chi = _cluster_predictive_states(
            joint_prob, cut, spec.max_bond_dimension, spec.compression_tolerance
        )
        assignments.append(assign)
        bond_dims.append(chi)
    assignments.append(
        np.zeros((spec.alphabet_size**spec.memory_length,), dtype=np.int32)
    )
    bond_dims.append(1)

    np_kernels = _build_transition_kernels(joint_prob, assignments, bond_dims)
    jax_kernels = tuple(jnp.asarray(k, dtype=jnp.float64) for k in np_kernels)
    mpo_tensors = _mpo_tensors_from_kernels(jax_kernels, spec.alphabet_size)
    initial_density = jnp.eye(spec.alphabet_size, dtype=jnp.float64) / jnp.asarray(
        float(spec.alphabet_size), dtype=jnp.float64
    )
    process_id = f"market-process-tensor:{resolved_data}:{spec.spec_id[:12]}"
    mpo = ProcessTensorMPO(mpo_tensors, initial_density, process_id=process_id)
    causality_report = validate_process_comb_causality(
        mpo, tolerance=spec.causality_tolerance
    )
    causal_process, compression = _build_causal_process_tensor(
        np_kernels, spec.alphabet_size, process_id
    )

    model_joint = _all_joint_probabilities(jax_kernels, spec.alphabet_size)
    seq_likelihood = ProcessSequenceLikelihood(
        model_joint, jnp.asarray(counts.reshape((-1,)), dtype=jnp.float64)
    )
    train_loss = _evaluate_terminal_log_loss(jax_kernels, train_windows)
    if eval_windows is not None:
        held_out_loss = _evaluate_terminal_log_loss(jax_kernels, eval_windows)
        markov1_loss = _evaluate_markov1_log_loss(
            train_prev, train_next, eval_windows, spec.alphabet_size, spec.smoothing
        )
    else:
        held_out_loss = jnp.asarray(jnp.nan, dtype=jnp.float64)
        markov1_loss = _evaluate_markov1_log_loss(
            train_prev, train_next, train_windows, spec.alphabet_size, spec.smoothing
        )

    valid = (
        causality_report.valid
        & seq_likelihood.valid
        & jnp.isfinite(train_loss)
        & (jnp.asarray(True) if causal_process is None else causal_process.valid)
        & (jnp.asarray(True) if compression is None else compression.valid)
    )
    return MarketProcessTensorResult(
        process_tensor=mpo,
        causal_process=causal_process,
        compression_result=compression,
        causality_report=causality_report,
        sequence_likelihood=seq_likelihood,
        transition_kernels=jax_kernels,
        hankel_singular_values=tuple(hankel_svals),
        causality_residual=causality_report.maximum_residual,
        training_log_loss=train_loss,
        held_out_log_loss=held_out_loss,
        markov1_baseline_log_loss=markov1_loss,
        valid=valid,
        bond_dimensions=mpo.temporal_bond_dimensions,
        candidate_only=True,
        spec=spec,
        evidence=_process_tensor_evidence(
            resolved_data, spec.spec_id, "mpo-process-tensor-causal-comb"
        ),
        data_id=resolved_data,
        law_id=law.law_id,
    )


@checked
def predict_non_markovian_transitions(
    result: MarketProcessTensorResult,
    prefixes: ArrayLike,
    /,
) -> NonMarkovianPredictionResult:
    """Predict conditional next-state distributions P(x_t | x_0..x_{t-1}) via MPO memory."""
    arr = jnp.asarray(prefixes)
    if not jnp.issubdtype(arr.dtype, jnp.integer):
        raise TypeError("prefixes must contain integer discrete symbols.")
    arr_int = arr.astype(jnp.int32)
    single = arr_int.ndim == 1
    if single:
        batch = arr_int[None, :]
    elif arr_int.ndim == 2:
        batch = arr_int
    else:
        raise ValueError("prefixes must have shape (prefix_len,) or (batch, prefix_len).")
    prefix_len = batch.shape[1]
    if prefix_len >= result.spec.memory_length:
        raise ValueError(
            f"prefix length ({prefix_len}) must be strictly less than memory_length ({result.spec.memory_length})."
        )
    d = result.spec.alphabet_size
    in_range = jnp.all((batch >= 0) & (batch < d))
    safe_batch = jnp.clip(batch, jnp.int32(0), jnp.int32(d - 1))
    next_probs, prefix_probs, mem_post = _predict_batch_from_kernels(
        result.transition_kernels, safe_batch
    )
    valid = (
        result.valid
        & in_range
        & jnp.all(jnp.isfinite(next_probs))
        & jnp.all(next_probs >= 0.0)
    )
    return NonMarkovianPredictionResult(
        next_state_probabilities=next_probs[0] if single else next_probs,
        prefix_probabilities=prefix_probs[0] if single else prefix_probs,
        memory_posteriors=mem_post[0] if single else mem_post,
        valid=valid,
        prefix_length=prefix_len,
        spec_id=result.spec.spec_id,
    )


__all__ = [
    "MarketProcessTensorResult",
    "MarketProcessTensorSpec",
    "NonMarkovianPredictionResult",
    "contract_sequence_probability",
    "fit_market_process_tensor",
    "predict_non_markovian_transitions",
]
