#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Differentiable Integrated Sensing and Communications (ISAC) and Bayesian digital twins.

Composes Phydrax's coherent EM ray tracing (:mod:`phydrax.electromagnetics.propagation`),
differentiable OFDM/constellation/Tukey-filter DSP (:mod:`phydrax.signal`),
radar echo synthesis / RF front-end / CFAR / DOA (:mod:`phydrax.sensing`),
factor-graph LLR BP & Expectation Propagation (:mod:`phydrax.pgm`),
native Cholesky linear algebra (:mod:`phydrax.linalg`), and Bayesian Laplace +
active experimental design (:mod:`phydrax.uq`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState, ParameterOwner
from ..._validation import (
    nonnegative_integer,
    positive_finite_float,
    positive_integer,
)
from ...ein import contract
from ...electromagnetics.propagation import (
    CalibrationGroupDim,
    CalibrationParameterSpec,
    CoherentChannelPaths,
    CoherentFieldReplayPlan,
    PropagationScene,
    RayBulkCalibrationPlan,
    replay_coherent_paths,
    trace_coherent_channel,
    TxElemDim,
)
from ...geometry import (
    FermatStationPlan,
    PathDiscoveryPlan,
    PathDiscoveryPolicy,
    RefinedWavePaths,
)
from ...linalg import (
    DenseLinearOperator,
    FactorizationPolicy,
    factorize,
    FailurePolicy,
    OperatorProperties,
)
from ...pgm import (
    ExpectationPropagationPlan,
    LLRBeliefPropagationPlan,
    ParityCheckGraph,
    prepare_llr_belief_propagation,
    PreparedLLRBeliefPropagation,
    run_llr_belief_propagation,
)
from ...sensing import (
    CFARPlan,
    OFDMRadarWaveform,
    RadarEchoSynthesisPlan,
    RFFrontEndChainPlan,
    SignalDescription,
    SparseDetectionTable,
    SpatialSpectrumPlan,
    SpatialSpectrumResult,
)
from ...signal import (
    Constellation,
    DelayDomainTukeyFilter,
    DemappingMode,
    ModulationMapperPlan,
    OFDMChannelEstimateResult,
    OFDMChannelEstimatorPlan,
    OFDMPlan,
    OFDMResourceGrid,
    SoftDemapperPlan,
)
from ...typing import (
    Bool,
    checked,
    Complex128,
    Dim,
    Float64,
    Identifier,
    Int32,
    parse,
    PRNGKey,
    Scalar,
    Size,
)
from ...uq import (
    ExpectedUtilityResult,
    ExperimentalBatchConstraints,
    ExperimentalBatchPlan,
    ExperimentalDesignCandidate,
    find_map,
    fit_laplace,
    LaplaceResult,
    PosteriorProblem,
    select_experimental_batch,
)


type ISACCommDetectorKind = Literal["lmmse", "zero-forcing", "ep"]
type ISACSensingMetricKind = Literal["target-snr", "sidelobe-ratio", "cramer-rao"]
type WaypointAcquisitionKind = Literal["expected-information-gain", "fisher-d-optimal"]


class ISACDataDim(Dim, minimum=1):
    """Number of active non-pilot data resource elements on an OFDM grid."""


class ISACBitDim(Dim, minimum=1):
    """Number of transmitted communication bits in one ISAC evaluation."""


class ISACPulseDim(Dim, minimum=1):
    """Number of radar CPI pulses in an ISAC range-Doppler map."""


class ISACSubcarrierDim(Dim, minimum=1):
    """Number of OFDM subcarriers / range bins in an ISAC evaluation."""


class CalibrationParamDim(Dim, minimum=1):
    """Flattened unconstrained material calibration parameter dimension."""


class WaypointCandidateDim(Dim, minimum=1):
    """Number of candidate drive-test measurement waypoints."""


class SelectedWaypointDim(Dim, minimum=1):
    """Number of selected active measurement waypoints."""


def _nonnegative_finite_float(value: float, name: str, /) -> float:
    resolved = float(value)
    if not math.isfinite(resolved) or resolved < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return resolved


def _extract_data_re_coordinates(grid: OFDMResourceGrid, /) -> tuple[Array, Array, int]:
    """Host-extract active non-pilot ``(symbol_idx, subcarrier_idx)`` coordinates."""
    active_sc = np.asarray(jax.device_get(grid.active_mask), dtype=np.bool_)
    pilot_mask = np.asarray(jax.device_get(grid.pilot_mask), dtype=np.bool_)
    data_mask = active_sc[None, :] & (~pilot_mask)
    sym_idx, sc_idx = np.nonzero(data_mask)
    if sym_idx.size < 1:
        raise ValueError(
            "OFDMResourceGrid must leave at least one active non-pilot data element."
        )
    return (
        jnp.asarray(sym_idx, dtype=jnp.int32),
        jnp.asarray(sc_idx, dtype=jnp.int32),
        int(sym_idx.size),
    )


@final
class ISACJointParameters(StrictModule, ParameterOwner):
    """Trainable joint ISAC parameter bundle for end-to-end autodiff co-design."""

    __strict_contract__ = True

    constellation: Constellation
    tukey_tau: Float64[Scalar]
    tukey_alpha: Float64[Scalar]
    tx_precoding: Complex128[TxElemDim] | None

    @checked
    def __init__(
        self,
        constellation: Constellation,
        *,
        tukey_tau: ArrayLike = 8.0,
        tukey_alpha: ArrayLike = 0.25,
        tx_precoding: ArrayLike | None = None,
    ) -> None:
        tau_arr = jnp.asarray(tukey_tau, dtype=jnp.float64)
        alpha_arr = jnp.asarray(tukey_alpha, dtype=jnp.float64)
        if tau_arr.ndim != 0 or alpha_arr.ndim != 0:
            raise ValueError("tukey_tau and tukey_alpha must be scalar arrays.")
        prec: Array | None = None
        if tx_precoding is not None:
            prec = jnp.asarray(tx_precoding, dtype=jnp.complex128)
            if prec.ndim != 1 or prec.shape[0] < 1:
                raise ValueError("tx_precoding must be a nonempty 1D complex array.")
        self.constellation = constellation
        self.tukey_tau = tau_arr
        self.tukey_alpha = alpha_arr
        self.tx_precoding = prec


@final
class ISACEvaluationResult(StrictModule, NonTrainableState):
    """Differentiable joint ISAC objective, comms/sensing metrics, and evidence."""

    __strict_contract__ = True

    joint_objective: Float64[Scalar]
    comm_loss: Float64[Scalar]
    sensing_loss: Float64[Scalar]
    mutual_information_bps: Float64[Scalar]
    post_eq_sinr_db: Float64[Scalar]
    sensing_target_snr_db: Float64[Scalar]
    sensing_sidelobe_ratio_db: Float64[Scalar]
    sensing_delay_crlb_s2: Float64[Scalar]
    channel_llrs: Float64[ISACBitDim]
    decoded_bits: Int32[ISACBitDim]
    bit_error_rate: Float64[Scalar]
    syndrome_satisfied: Bool[Scalar]
    channel_estimate: OFDMChannelEstimateResult
    range_doppler_power: Float64[ISACPulseDim, ISACSubcarrierDim]
    cfar_detections: SparseDetectionTable
    doa_result: SpatialSpectrumResult | None
    rf_frontend_clipped_fraction: Float64[Scalar]
    finite: Bool[Scalar]
    plan_id: Identifier = eqx.field(static=True)


@final
class ISACDesignPlan(StrictModule, NonTrainableState):
    """End-to-end differentiable Joint Communication and Radar Sensing co-design plan."""

    __strict_contract__ = True

    ofdm_grid: OFDMResourceGrid
    ofdm_plan: OFDMPlan
    channel_estimator: OFDMChannelEstimatorPlan
    replay_plan: CoherentFieldReplayPlan
    echo_plan: RadarEchoSynthesisPlan
    cfar_plan: CFARPlan
    rf_frontend: RFFrontEndChainPlan | None
    doa_plan: SpatialSpectrumPlan | None
    prepared_bp: PreparedLLRBeliefPropagation | None
    ep_plan: ExpectationPropagationPlan | None
    data_symbol_indices: Int32[ISACDataDim]
    data_subcarrier_indices: Int32[ISACDataDim]
    num_data_re: Size[ISACDataDim] = eqx.field(static=True)
    comm_detector: ISACCommDetectorKind = eqx.field(static=True)
    demapping_mode: DemappingMode = eqx.field(static=True)
    sensing_metric: ISACSensingMetricKind = eqx.field(static=True)
    comm_weight: float = eqx.field(static=True)
    sensing_weight: float = eqx.field(static=True)
    comm_noise_variance: float = eqx.field(static=True)
    sensing_noise_variance: float = eqx.field(static=True)
    guard_doppler_cells: int = eqx.field(static=True)
    guard_range_cells: int = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        ofdm_grid: OFDMResourceGrid,
        replay_plan: CoherentFieldReplayPlan,
        echo_plan: RadarEchoSynthesisPlan,
        cfar_plan: CFARPlan,
        /,
        *,
        channel_estimator: OFDMChannelEstimatorPlan | None = None,
        rf_frontend: RFFrontEndChainPlan | None = None,
        doa_plan: SpatialSpectrumPlan | None = None,
        parity_graph: ParityCheckGraph | None = None,
        llr_bp_plan: LLRBeliefPropagationPlan | None = None,
        ep_plan: ExpectationPropagationPlan | None = None,
        comm_detector: ISACCommDetectorKind = "lmmse",
        demapping_mode: DemappingMode = "exact-app",
        sensing_metric: ISACSensingMetricKind = "sidelobe-ratio",
        comm_weight: float = 1.0,
        sensing_weight: float = 1.0,
        comm_noise_variance: float = 1.0e-3,
        sensing_noise_variance: float = 1.0e-8,
        guard_doppler_cells: int = 1,
        guard_range_cells: int = 1,
    ) -> None:
        if echo_plan.domain != "fd-stepped":
            raise ValueError(
                "ISACDesignPlan requires RadarEchoSynthesisPlan(domain='fd-stepped') "
                "for OFDM frequency-domain echo synthesis."
            )
        detector = parse(comm_detector, ISACCommDetectorKind, "comm_detector")
        demap = parse(demapping_mode, DemappingMode, "demapping_mode")
        s_metric = parse(sensing_metric, ISACSensingMetricKind, "sensing_metric")
        w_comm = _nonnegative_finite_float(comm_weight, "comm_weight")
        w_sens = _nonnegative_finite_float(sensing_weight, "sensing_weight")
        n0_comm = positive_finite_float(comm_noise_variance, "comm_noise_variance")
        n0_sens = positive_finite_float(sensing_noise_variance, "sensing_noise_variance")
        g_dop = nonnegative_integer(guard_doppler_cells, "guard_doppler_cells")
        g_rng = nonnegative_integer(guard_range_cells, "guard_range_cells")

        estimator = (
            OFDMChannelEstimatorPlan(
                ofdm_grid,
                interpolation="linear",
                delay_filter=DelayDomainTukeyFilter(ofdm_grid.fft_size),
            )
            if channel_estimator is None
            else channel_estimator
        )
        if estimator.grid.grid_id != ofdm_grid.grid_id:
            raise ValueError("channel_estimator must use the same OFDMResourceGrid.")
        if llr_bp_plan is not None and parity_graph is None:
            raise ValueError("parity_graph is required when llr_bp_plan is provided.")
        prep_bp = (
            None
            if parity_graph is None
            else prepare_llr_belief_propagation(parity_graph, llr_bp_plan)
        )
        resolved_ep = (
            ExpectationPropagationPlan(prior_kind="discrete")
            if detector == "ep" and ep_plan is None
            else ep_plan
        )
        sym_idx, sc_idx, n_data = _extract_data_re_coordinates(ofdm_grid)
        ofdm_p = OFDMPlan(ofdm_grid, unit_power_fft=True)

        self.ofdm_grid = ofdm_grid
        self.ofdm_plan = ofdm_p
        self.channel_estimator = estimator
        self.replay_plan = replay_plan
        self.echo_plan = echo_plan
        self.cfar_plan = cfar_plan
        self.rf_frontend = rf_frontend
        self.doa_plan = doa_plan
        self.prepared_bp = prep_bp
        self.ep_plan = resolved_ep
        self.data_symbol_indices = sym_idx
        self.data_subcarrier_indices = sc_idx
        self.num_data_re = n_data
        self.comm_detector = detector
        self.demapping_mode = demap
        self.sensing_metric = s_metric
        self.comm_weight = w_comm
        self.sensing_weight = w_sens
        self.comm_noise_variance = n0_comm
        self.sensing_noise_variance = n0_sens
        self.guard_doppler_cells = g_dop
        self.guard_range_cells = g_rng
        self.plan_id = canonical_fingerprint(
            {
                "kind": "rf-isac-design-plan",
                "grid_id": ofdm_grid.grid_id,
                "estimator_id": estimator.plan_id,
                "replay_id": replay_plan.plan_id,
                "echo_id": echo_plan.plan_id,
                "cfar_id": cfar_plan.plan_id,
                "rf_frontend_id": None if rf_frontend is None else rf_frontend.plan_id,
                "doa_id": None if doa_plan is None else doa_plan.plan_id,
                "bp_id": None if prep_bp is None else prep_bp.prepared_id,
                "ep_id": None if resolved_ep is None else resolved_ep.plan_id,
                "comm_detector": detector,
                "demapping_mode": demap,
                "sensing_metric": s_metric,
                "comm_weight": w_comm,
                "sensing_weight": w_sens,
                "comm_noise_variance": n0_comm,
                "sensing_noise_variance": n0_sens,
                "guard_cells": [g_dop, g_rng],
            }
        )

    @checked
    def evaluate(
        self,
        scene: PropagationScene,
        constellation: Constellation,
        tx_bits: ArrayLike,
        /,
        *,
        comm_paths: CoherentChannelPaths | None = None,
        refined_comm_paths: RefinedWavePaths | None = None,
        sensing_paths: CoherentChannelPaths | None = None,
        comm_tx_index: int = 0,
        comm_rx_index: int = 0,
        tx_precoding: ArrayLike | None = None,
        tukey_tau: ArrayLike | None = None,
        tukey_alpha: ArrayLike | None = None,
        target_doppler_bin: int | None = None,
        target_range_bin: int | None = None,
        doa_angles_rad: ArrayLike | None = None,
        key: PRNGKey | None = None,
        discovery_plan: PathDiscoveryPlan | None = None,
        fermat_plan: FermatStationPlan | None = None,
    ) -> ISACEvaluationResult:
        """Evaluate joint differentiable communication and radar sensing metrics."""
        bits_arr = jnp.asarray(tx_bits, dtype=jnp.int32)
        tx_grid, n_payload_syms = _build_isac_tx_grid(self, constellation, bits_arr)
        waveform = OFDMRadarWaveform(
            self.ofdm_grid,
            tx_grid,
            carrier_frequency_hz=self.replay_plan.frequency_hz,
            unit_power_fft=True,
        )
        resolved_comm = _resolve_comm_paths(
            self,
            scene,
            comm_paths,
            refined_comm_paths,
            comm_tx_index,
            comm_rx_index,
            discovery_plan,
            fermat_plan,
        )
        rx_grid, eff_n0, clipped_frac = _apply_comm_channel_and_frontend(
            self, resolved_comm, waveform, tx_grid, tx_precoding, key
        )
        est_res = self.channel_estimator.estimate(
            rx_grid,
            noise_variance=eff_n0,
            tau=tukey_tau,
            alpha=tukey_alpha,
        )
        channel_llrs, post_eq_sinr_db = _equalize_and_demap(
            self,
            constellation,
            rx_grid,
            est_res.channel_estimate,
            eff_n0,
            n_payload_syms,
        )
        comm_loss, mi_bps, decoded_bits, ber, syndrome_ok = _decode_and_score_comm(
            self, channel_llrs, bits_arr, constellation.bits_per_symbol
        )
        resolved_sensing = resolved_comm if sensing_paths is None else sensing_paths
        (
            rd_power,
            cfar_res,
            doa_res,
            target_snr_db,
            sidelobe_db,
            crlb_s2,
            sensing_loss,
        ) = _evaluate_sensing_branch(
            self,
            waveform,
            resolved_sensing,
            tx_grid,
            target_doppler_bin,
            target_range_bin,
            doa_angles_rad,
        )
        joint_obj = (
            jnp.asarray(self.comm_weight, dtype=jnp.float64) * comm_loss
            + jnp.asarray(self.sensing_weight, dtype=jnp.float64) * sensing_loss
        )
        finite = (
            jnp.isfinite(joint_obj)
            & jnp.isfinite(comm_loss)
            & jnp.isfinite(sensing_loss)
            & est_res.successful
            & jnp.all(jnp.isfinite(rd_power))
        )
        return ISACEvaluationResult(
            joint_objective=joint_obj,
            comm_loss=comm_loss,
            sensing_loss=sensing_loss,
            mutual_information_bps=mi_bps,
            post_eq_sinr_db=post_eq_sinr_db,
            sensing_target_snr_db=target_snr_db,
            sensing_sidelobe_ratio_db=sidelobe_db,
            sensing_delay_crlb_s2=crlb_s2,
            channel_llrs=channel_llrs.astype(jnp.float64),
            decoded_bits=decoded_bits,
            bit_error_rate=ber,
            syndrome_satisfied=syndrome_ok,
            channel_estimate=est_res,
            range_doppler_power=rd_power.astype(jnp.float64),
            cfar_detections=cfar_res,
            doa_result=doa_res,
            rf_frontend_clipped_fraction=clipped_frac.astype(jnp.float64),
            finite=finite,
            plan_id=self.plan_id,
        )


def _build_isac_tx_grid(
    plan: ISACDesignPlan,
    constellation: Constellation,
    tx_bits: Array,
    /,
) -> tuple[Array, int]:
    """Map payload bits to complex constellation symbols and populate OFDM grid."""
    if tx_bits.ndim != 1 or tx_bits.shape[0] < 1:
        raise ValueError("tx_bits must be a nonempty 1D binary array.")
    bps = constellation.bits_per_symbol
    if tx_bits.shape[0] % bps != 0:
        raise ValueError(
            f"tx_bits length ({tx_bits.shape[0]}) must be a multiple of "
            f"bits_per_symbol ({bps})."
        )
    n_payload_syms = tx_bits.shape[0] // bps
    if n_payload_syms > plan.num_data_re:
        raise ValueError(
            f"tx_bits encodes {n_payload_syms} symbols, exceeding grid capacity "
            f"{plan.num_data_re}."
        )
    mapper = ModulationMapperPlan(constellation)
    mapped = mapper.map_bits(tx_bits).astype(jnp.complex128)
    reps = (plan.num_data_re + n_payload_syms - 1) // n_payload_syms
    tiled = jnp.tile(mapped, (reps,))[: plan.num_data_re]

    grid = plan.ofdm_grid
    tx_grid = jnp.where(
        grid.pilot_mask,
        grid.pilot_values.astype(jnp.complex128),
        jnp.zeros((grid.num_symbols, grid.fft_size), dtype=jnp.complex128),
    )
    tx_grid = tx_grid.at[plan.data_symbol_indices, plan.data_subcarrier_indices].set(
        tiled
    )
    return tx_grid, n_payload_syms


def _resolve_comm_paths(
    plan: ISACDesignPlan,
    scene: PropagationScene,
    comm_paths: CoherentChannelPaths | None,
    refined_comm_paths: RefinedWavePaths | None,
    comm_tx_index: int,
    comm_rx_index: int,
    discovery_plan: PathDiscoveryPlan | None,
    fermat_plan: FermatStationPlan | None,
    /,
) -> CoherentChannelPaths:
    if comm_paths is not None:
        return comm_paths
    if refined_comm_paths is not None:
        return replay_coherent_paths(
            scene, refined_comm_paths, comm_tx_index, comm_rx_index, plan.replay_plan
        )
    disc = (
        PathDiscoveryPlan(PathDiscoveryPolicy(max_bounces=2, max_paths=16, num_rays=128))
        if discovery_plan is None
        else discovery_plan
    )
    fermat = (
        FermatStationPlan(derivative_mode="detached")
        if fermat_plan is None
        else fermat_plan
    )
    return trace_coherent_channel(
        scene, comm_tx_index, comm_rx_index, disc, fermat, plan.replay_plan
    )


def _apply_comm_channel_and_frontend(
    plan: ISACDesignPlan,
    comm_paths: CoherentChannelPaths,
    waveform: OFDMRadarWaveform,
    tx_grid: Array,
    tx_precoding: ArrayLike | None,
    key: PRNGKey | None,
    /,
) -> tuple[Array, Array, Array]:
    """Propagate OFDM frame through coherent CFR, optional RF front-end, and AWGN."""
    cfr = comm_paths.to_cfr(
        waveform.subcarrier_frequencies_hz, normalize_delays=True
    ).astype(jnp.complex128)
    num_tx = comm_paths.num_tx
    if tx_precoding is None:
        w_tx = jnp.full(
            (num_tx,),
            1.0 / math.sqrt(float(num_tx)),
            dtype=jnp.complex128,
        )
    else:
        w_tx = jnp.asarray(tx_precoding, dtype=jnp.complex128)
        if w_tx.shape != (num_tx,):
            raise ValueError(
                f"tx_precoding must have shape ({num_tx},); got {w_tx.shape}."
            )
    # Effective channel per RX element and subcarrier: (R, F).
    h_rx = contract("rtf,t->rf", cfr, w_tx)
    clean_rx_grid = h_rx[:, None, :] * tx_grid[None, :, :]

    fe_key: PRNGKey | None = None
    awgn_key: PRNGKey | None = None
    if key is not None:
        prng = parse(key, PRNGKey, "key")
        fe_key, awgn_key = jr.split(prng)

    clipped = jnp.asarray(0.0, dtype=jnp.float64)
    eff_n0 = jnp.asarray(plan.comm_noise_variance, dtype=jnp.float64)
    if plan.rf_frontend is not None:
        rx_time = plan.ofdm_plan.modulate(clean_rx_grid)
        init_desc = SignalDescription(
            sample_rate_hz=plan.ofdm_grid.sample_rate_hz,
            noise_power_w=0.0,
            is_complex=True,
        )
        fe_res = plan.rf_frontend.apply(rx_time, init_desc, key=fe_key)
        rx_grid = plan.ofdm_plan.demodulate(fe_res.signal).astype(jnp.complex128)
        clipped = fe_res.clipped_fraction.astype(jnp.float64)
        gain_sq = fe_res.description.gain_linear * fe_res.description.gain_linear
        eff_n0 = jnp.asarray(
            plan.comm_noise_variance * gain_sq + fe_res.description.noise_power_w,
            dtype=jnp.float64,
        )
    else:
        rx_grid = clean_rx_grid

    if awgn_key is not None and plan.comm_noise_variance > 0.0:
        re_key, im_key = jr.split(awgn_key)
        std = jnp.sqrt(jnp.asarray(0.5 * plan.comm_noise_variance, dtype=jnp.float64))
        noise = jax.lax.complex(
            std * jr.normal(re_key, shape=rx_grid.shape, dtype=jnp.float64),
            std * jr.normal(im_key, shape=rx_grid.shape, dtype=jnp.float64),
        )
        rx_grid = rx_grid + noise
    return rx_grid, eff_n0, clipped


def _equalize_and_demap(
    plan: ISACDesignPlan,
    constellation: Constellation,
    rx_grid: Array,
    h_est: Array,
    eff_n0: Array,
    n_payload_syms: int,
    /,
) -> tuple[Array, Array]:
    """Equalize payload REs (LMMSE, ZF, or EP) and compute soft-bit LLRs."""
    sym_idx = plan.data_symbol_indices[:n_payload_syms]
    sc_idx = plan.data_subcarrier_indices[:n_payload_syms]
    y_data = rx_grid[:, sym_idx, sc_idx]  # (R, S)
    h_data = h_est[:, sym_idx, sc_idx]  # (R, S)
    h_pow = jnp.sum(jnp.real(h_data * jnp.conj(h_data)), axis=0)  # (S,)
    tiny = jnp.asarray(1.0e-15, dtype=jnp.float64)

    match plan.comm_detector:
        case "lmmse":
            # Unbiased LMMSE combining preserving constellation scale.
            denom = jnp.maximum(
                h_pow, jnp.asarray(1.0e-6, dtype=jnp.float64) * (h_pow + eff_n0)
            )
            x_eq = jnp.sum(jnp.conj(h_data) * y_data, axis=0) / denom.astype(
                jnp.complex128
            )
            var_eq = eff_n0 / jnp.maximum(h_pow, tiny)
        case "zero-forcing":
            safe_pow = jnp.maximum(h_pow, tiny)
            x_eq = jnp.sum(jnp.conj(h_data) * y_data, axis=0) / safe_pow.astype(
                jnp.complex128
            )
            var_eq = eff_n0 / safe_pow
        case "ep":
            if plan.ep_plan is None:
                raise RuntimeError(
                    "ExpectationPropagationPlan is required for comm_detector='ep'."
                )
            design = jnp.swapaxes(h_data, 0, 1)[..., None]  # (S, R, 1)
            obs = jnp.swapaxes(y_data, 0, 1)  # (S, R)
            ep_res = plan.ep_plan.solve(
                design,
                obs,
                eff_n0,
                support=constellation.normalized_points(),
            )
            x_eq = ep_res.cavity_mean[:, 0]
            var_eq = jnp.maximum(ep_res.cavity_variance[:, 0], tiny)
        case unreachable:
            assert_never(unreachable)

    demapper = SoftDemapperPlan(constellation, mode=plan.demapping_mode)
    llrs = demapper.demap(x_eq, var_eq)
    mean_sinr = jnp.mean(jnp.maximum(h_pow / jnp.maximum(eff_n0, tiny), tiny))
    sinr_db = jnp.asarray(10.0, dtype=jnp.float64) * jnp.log10(mean_sinr)
    return llrs, sinr_db


def _decode_and_score_comm(
    plan: ISACDesignPlan,
    channel_llrs: Array,
    tx_bits: Array,
    bits_per_symbol: int,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Compute soft-bit BCE, BICM mutual information surrogate, and optional LDPC BP."""
    bits_f = tx_bits.astype(jnp.float64)
    llrs_f = channel_llrs.astype(jnp.float64)
    # SoftDemapperPlan convention: llr = log(P(b=1|y) / P(b=0|y)).
    bce_per_bit = jax.nn.softplus(llrs_f) - bits_f * llrs_f
    comm_loss = jnp.mean(bce_per_bit)
    mi_bps = jnp.asarray(float(bits_per_symbol), dtype=jnp.float64) * (
        jnp.asarray(1.0, dtype=jnp.float64)
        - comm_loss / jnp.asarray(math.log(2.0), dtype=jnp.float64)
    )

    if plan.prepared_bp is not None:
        n_var = plan.prepared_bp.graph.num_variables
        if tx_bits.shape[0] % n_var != 0:
            raise ValueError(
                f"tx_bits length ({tx_bits.shape[0]}) must be a multiple of "
                f"parity_graph.num_variables ({n_var})."
            )
        # LLRBeliefPropagationPlan convention: LLR = log(P(b=0|y) / P(b=1|y)).
        blocks = (-llrs_f).reshape((-1, n_var))
        bp_res = run_llr_belief_propagation(plan.prepared_bp, blocks)
        decoded_bits = bp_res.hard_bits.reshape(tx_bits.shape).astype(jnp.int32)
        syndrome_ok = jnp.all(bp_res.syndrome_satisfied)
    else:
        decoded_bits = (llrs_f > jnp.asarray(0.0, dtype=jnp.float64)).astype(jnp.int32)
        syndrome_ok = jnp.asarray(True, dtype=jnp.bool_)

    ber = jnp.mean((decoded_bits != tx_bits).astype(jnp.float64))
    return comm_loss, mi_bps, decoded_bits, ber, syndrome_ok


def _evaluate_sensing_branch(
    plan: ISACDesignPlan,
    waveform: OFDMRadarWaveform,
    sensing_paths: CoherentChannelPaths,
    tx_grid: Array,
    target_doppler_bin: int | None,
    target_range_bin: int | None,
    doa_angles_rad: ArrayLike | None,
    /,
) -> tuple[
    Array,
    SparseDetectionTable,
    SpatialSpectrumResult | None,
    Array,
    Array,
    Array,
    Array,
]:
    """Run OFDM radar echo synthesis, 2D range-Doppler map, CFAR, and optional DOA."""
    echo = plan.echo_plan.synthesize_from_paths(waveform, sensing_paths)
    num_pulses = echo.baseband.shape[1]
    sym_idx = jnp.mod(
        jnp.arange(num_pulses, dtype=jnp.int32),
        jnp.asarray(plan.ofdm_grid.num_symbols, dtype=jnp.int32),
    )
    tx_ref = tx_grid[sym_idx]  # (P, F)
    matched_fd = echo.baseband * jnp.conj(tx_ref)[None, :, :]  # (R, P, F)
    range_profiles = jnp.fft.ifft(matched_fd, axis=-1)
    rd_cube = jnp.fft.fftshift(jnp.fft.fft(range_profiles, axis=-2), axes=-2)
    rd_power = jnp.sum(jnp.real(rd_cube * jnp.conj(rd_cube)), axis=0).astype(jnp.float64)

    if len(plan.cfar_plan.guard_cells) == 2:
        cfar_res = plan.cfar_plan.detect(rd_power, input_is_power=True)
    else:
        cfar_res = plan.cfar_plan.detect(jnp.max(rd_power, axis=0), input_is_power=True)

    d_pk, r_pk = _resolve_target_bins(rd_power, target_doppler_bin, target_range_bin)
    doa_res: SpatialSpectrumResult | None = None
    run_doa = plan.doa_plan is not None and (
        doa_angles_rad is not None or plan.doa_plan.method in ("esprit", "root-music")
    )
    if run_doa and plan.doa_plan is not None:
        if echo.baseband.shape[0] < 2:
            raise ValueError("SpatialSpectrumPlan DOA requires at least 2 RX elements.")
        spatial_snaps = range_profiles[:, :, r_pk]  # (R, P)
        doa_res = plan.doa_plan.estimate(
            snapshots=spatial_snaps, angles_rad=doa_angles_rad
        )

    target_snr_db, sidelobe_db, crlb_s2, sensing_loss = _score_sensing_metrics(
        plan, rd_power, tx_grid, waveform, d_pk, r_pk
    )
    return rd_power, cfar_res, doa_res, target_snr_db, sidelobe_db, crlb_s2, sensing_loss


def _resolve_target_bins(
    rd_power: Array,
    target_doppler_bin: int | None,
    target_range_bin: int | None,
    /,
) -> tuple[Array, Array]:
    n_dop, n_rng = rd_power.shape
    flat_pk = jax.lax.stop_gradient(jnp.argmax(rd_power.reshape((-1,))))
    auto_d = (flat_pk // n_rng).astype(jnp.int32)
    auto_r = (flat_pk % n_rng).astype(jnp.int32)
    d_bin = (
        auto_d
        if target_doppler_bin is None
        else jnp.asarray(
            nonnegative_integer(target_doppler_bin, "target_doppler_bin") % n_dop,
            dtype=jnp.int32,
        )
    )
    r_bin = (
        auto_r
        if target_range_bin is None
        else jnp.asarray(
            nonnegative_integer(target_range_bin, "target_range_bin") % n_rng,
            dtype=jnp.int32,
        )
    )
    return d_bin, r_bin


def _score_sensing_metrics(
    plan: ISACDesignPlan,
    rd_power: Array,
    tx_grid: Array,
    waveform: OFDMRadarWaveform,
    d_bin: Array,
    r_bin: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Compute smooth differentiable target SNR, ISL/PSLR, and analytical delay CRLB."""
    n_dop, n_rng = rd_power.shape
    tiny = jnp.asarray(1.0e-30, dtype=jnp.float64)
    n0 = jnp.asarray(plan.sensing_noise_variance, dtype=jnp.float64)
    peak_power = jnp.maximum(rd_power[d_bin, r_bin], tiny)

    d_idx = jnp.arange(n_dop, dtype=jnp.int32)[:, None]
    r_idx = jnp.arange(n_rng, dtype=jnp.int32)[None, :]
    d_dist = jnp.minimum(jnp.abs(d_idx - d_bin), n_dop - jnp.abs(d_idx - d_bin))
    r_dist = jnp.minimum(jnp.abs(r_idx - r_bin), n_rng - jnp.abs(r_idx - r_bin))
    sidelobe_mask = (d_dist > plan.guard_doppler_cells) | (
        r_dist > plan.guard_range_cells
    )
    sl_count = jnp.maximum(
        jnp.sum(sidelobe_mask.astype(jnp.float64)), jnp.asarray(1.0, dtype=jnp.float64)
    )
    mean_sidelobe = (
        jnp.sum(jnp.where(sidelobe_mask, rd_power, jnp.asarray(0.0, dtype=jnp.float64)))
        / sl_count
    )
    sidelobe_ratio = (mean_sidelobe + tiny) / peak_power
    snr_linear = peak_power / (n0 + mean_sidelobe)

    # Analytical OFDM delay CRLB: 1 / (8 * pi^2 * rms_bw^2 * SNR).
    sc_pow = jnp.mean(jnp.real(tx_grid * jnp.conj(tx_grid)), axis=0)
    freqs = waveform.subcarrier_frequencies_hz.astype(jnp.float64)
    total_sc_pow = jnp.maximum(jnp.sum(sc_pow), tiny)
    rms_bw_sq = jnp.maximum(jnp.sum(sc_pow * (freqs * freqs)) / total_sc_pow, tiny)
    crlb_s2 = jnp.asarray(1.0 / (8.0 * math.pi * math.pi), dtype=jnp.float64) / (
        rms_bw_sq * jnp.maximum(snr_linear, tiny)
    )

    ten = jnp.asarray(10.0, dtype=jnp.float64)
    snr_db = ten * jnp.log10(jnp.maximum(snr_linear, tiny))
    sidelobe_db = ten * jnp.log10(jnp.maximum(sidelobe_ratio, tiny))

    match plan.sensing_metric:
        case "target-snr":
            sensing_loss = -jnp.log1p(snr_linear)
        case "sidelobe-ratio":
            sensing_loss = jnp.log(sidelobe_ratio)
        case "cramer-rao":
            sensing_loss = jnp.log(crlb_s2)
        case unreachable:
            assert_never(unreachable)
    return snr_db, sidelobe_db, crlb_s2, sensing_loss


@final
class BayesianCalibrationResult(StrictModule, NonTrainableState):
    """Laplace posterior uncertainty over spatial-surface-hash material clusters."""

    __strict_contract__ = True

    laplace: LaplaceResult
    permittivity_a: Float64[CalibrationGroupDim]
    conductivity_c: Float64[CalibrationGroupDim]
    scattering_coefficient: Float64[CalibrationGroupDim]
    roughness_rms_m: Float64[CalibrationGroupDim]
    posterior_covariance: Float64[CalibrationParamDim, CalibrationParamDim]
    physical_covariance: Float64[CalibrationParamDim, CalibrationParamDim]
    posterior_std: Float64[CalibrationParamDim]
    log_det_covariance: Float64[Scalar]
    gradient_norm: Float64[Scalar]
    map_converged: Bool[Scalar]
    num_groups: Size[CalibrationGroupDim] = eqx.field(static=True)
    param_dimension: Size[CalibrationParamDim] = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)

    def to_parameter_spec(self) -> CalibrationParameterSpec:
        """Materialize MAP material estimates as a ``CalibrationParameterSpec``."""
        return CalibrationParameterSpec(
            self.permittivity_a,
            self.conductivity_c,
            scattering_coefficient=self.scattering_coefficient,
            roughness_rms_m=self.roughness_rms_m,
        )


@final
class ActiveWaypointSelectionResult(StrictModule, NonTrainableState):
    """Optimal next measurement waypoints via Gaussian EIG / Fisher D-optimality."""

    __strict_contract__ = True

    batch_plan: ExperimentalBatchPlan
    utility_result: ExpectedUtilityResult
    expected_information_gains: Float64[WaypointCandidateDim]
    fisher_logdet_gains: Float64[WaypointCandidateDim]
    fisher_traces: Float64[WaypointCandidateDim]
    selected_indices: Int32[SelectedWaypointDim]
    selected_ids: tuple[str, ...] = eqx.field(static=True)
    acquisition: WaypointAcquisitionKind = eqx.field(static=True)
    valid: Bool[Scalar]


def _cholesky_logdet_pd(matrix: Array, /) -> tuple[Array, Array]:
    """Compute ``log det(M)`` for a symmetric PD matrix via ``phydrax.linalg``."""
    sym = jnp.asarray(0.5, dtype=jnp.float64) * (matrix + matrix.T)
    op = DenseLinearOperator(
        sym,
        properties=OperatorProperties(
            self_adjoint=True,
            positive_definite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_definite": "construction",
            },
        ),
    )
    fact = factorize(op, FactorizationPolicy("cholesky", failure=FailurePolicy("status")))
    logdet = fact.log_abs_determinant()
    sign = fact.determinant_sign()
    ok = (sign > jnp.asarray(0.0, dtype=jnp.float64)) & jnp.isfinite(logdet)
    return logdet, ok


def _candidate_fisher_metrics(
    laplace: LaplaceResult,
    candidate_plan: RayBulkCalibrationPlan,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Compute exact linearized Jacobian, Gaussian EIG, D-opt gain, and Fisher trace."""
    theta_map = laplace.flat_map_position.astype(jnp.float64)
    sigma_post = laplace.covariance.astype(jnp.float64)

    def forward_real(flat_theta: Array) -> Array:
        params = laplace.problem.parameter_space.constrain(laplace.unravel(flat_theta))
        raw = candidate_plan.predict(params)
        if jnp.issubdtype(raw.dtype, jnp.complexfloating):
            return jnp.concatenate((jnp.real(raw), jnp.imag(raw)), axis=0).astype(
                jnp.float64
            )
        return raw.astype(jnp.float64)

    jac = jax.jacfwd(forward_real)(theta_map)  # (K_obs, D)
    inv_r = jnp.asarray(1.0 / (candidate_plan.noise_std**2), dtype=jnp.float64)
    k_obs = jac.shape[0]
    pred_cov = inv_r * (jac @ sigma_post @ jac.T)
    info_ratio = jnp.eye(k_obs, dtype=jnp.float64) + pred_cov
    logdet, ok = _cholesky_logdet_pd(info_ratio)
    eig_nats = jnp.asarray(0.5, dtype=jnp.float64) * jnp.maximum(
        logdet, jnp.asarray(0.0, dtype=jnp.float64)
    )
    d_opt = jnp.maximum(logdet, jnp.asarray(0.0, dtype=jnp.float64))
    fisher_trace = inv_r * jnp.sum(jac * jac)
    return jac, eig_nats, d_opt, fisher_trace, ok & jnp.all(jnp.isfinite(jac))


def _pairwise_fisher_redundancy(
    jacobians: Sequence[Array],
    sigma_post: Array,
    /,
) -> Array:
    """Compute symmetric [0, 1] predictive-covariance overlap between waypoints."""
    n_cand = len(jacobians)
    if n_cand <= 1:
        return jnp.zeros((n_cand, n_cand), dtype=jnp.float64)
    # Posterior-metric Gram matrix G Sigma_post G^T where g_m = sum_k J_m[k, :].
    sym_sigma = jnp.asarray(0.5, dtype=jnp.float64) * (sigma_post + sigma_post.T)
    grads = jnp.stack([jnp.sum(j_m, axis=0) for j_m in jacobians], axis=0)
    gram = grads @ sym_sigma @ grads.T
    diag = jnp.maximum(jnp.diag(gram), jnp.asarray(1.0e-30, dtype=jnp.float64))
    denom = jnp.sqrt(diag[:, None] * diag[None, :])
    overlap = jnp.clip(
        jnp.abs(gram) / denom,
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(1.0, dtype=jnp.float64),
    )
    return overlap * (
        jnp.asarray(1.0, dtype=jnp.float64) - jnp.eye(n_cand, dtype=jnp.float64)
    )


@checked
def select_active_measurement_waypoints(
    laplace: LaplaceResult,
    candidate_plans: Sequence[RayBulkCalibrationPlan],
    /,
    *,
    waypoint_ids: Sequence[str] | None = None,
    waypoint_costs: Sequence[float] | None = None,
    acquisition: WaypointAcquisitionKind = "expected-information-gain",
    budget: float | None = None,
    max_waypoints: int = 1,
    redundancy_weight: float = 0.0,
    analysis_id: str = "rf-digital-twin-active-calibration",
) -> ActiveWaypointSelectionResult:
    """Select optimal next drive-test waypoints via Laplace EIG / Fisher D-optimality."""
    acq = parse(acquisition, WaypointAcquisitionKind, "acquisition")
    plans = tuple(candidate_plans)
    if not plans:
        raise ValueError("candidate_plans must contain at least one waypoint plan.")
    for plan in plans:
        if not isinstance(plan, RayBulkCalibrationPlan):
            raise TypeError(
                "candidate_plans entries must be RayBulkCalibrationPlan; "
                f"got {type(plan).__name__}."
            )
    n_cand = len(plans)
    ids = (
        tuple(f"waypoint-{idx}" for idx in range(n_cand))
        if waypoint_ids is None
        else tuple(waypoint_ids)
    )
    if len(ids) != n_cand:
        raise ValueError("waypoint_ids length must match candidate_plans.")
    costs = (
        (1.0,) * n_cand
        if waypoint_costs is None
        else tuple(_nonnegative_finite_float(c, "waypoint_costs") for c in waypoint_costs)
    )
    if len(costs) != n_cand:
        raise ValueError("waypoint_costs length must match candidate_plans.")
    max_k = positive_integer(max_waypoints, "max_waypoints")
    if max_k > n_cand:
        raise ValueError("max_waypoints must not exceed number of candidate_plans.")
    red_w = _nonnegative_finite_float(redundancy_weight, "redundancy_weight")
    resolved_budget = (
        float(sum(sorted(costs)[:max_k]))
        if budget is None
        else _nonnegative_finite_float(budget, "budget")
    )

    jacs: list[Array] = []
    eigs: list[Array] = []
    d_opts: list[Array] = []
    f_traces: list[Array] = []
    oks: list[Array] = []
    for plan in plans:
        jac, eig_val, d_opt_val, f_tr, ok_val = _candidate_fisher_metrics(laplace, plan)
        jacs.append(jac)
        eigs.append(eig_val)
        d_opts.append(d_opt_val)
        f_traces.append(f_tr)
        oks.append(ok_val)

    eig_arr = jnp.stack(eigs, axis=0)
    d_opt_arr = jnp.stack(d_opts, axis=0)
    trace_arr = jnp.stack(f_traces, axis=0)
    valid_arr = jnp.stack(oks, axis=0)
    match acq:
        case "expected-information-gain":
            scores = eig_arr
            method_id = "laplace-gaussian-expected-information-gain"
            unit_id = "nat"
        case "fisher-d-optimal":
            scores = d_opt_arr
            method_id = "laplace-fisher-d-optimal-logdet"
            unit_id = "logdet"
        case unreachable:
            assert_never(unreachable)

    candidates = tuple(
        ExperimentalDesignCandidate(
            w_id,
            plan.plan_id,
            cost,
            "rf-drive-test",
            plan.plan_id,
        )
        for w_id, plan, cost in zip(ids, plans, costs, strict=True)
    )
    model_ids = ("ray-bulk-laplace-digital-twin",)
    utility_res = ExpectedUtilityResult(
        expected_utility=scores,
        estimator_standard_error=jnp.zeros_like(scores),
        estimator_bias_bound=jnp.zeros_like(scores),
        valid=valid_arr,
        candidates=candidates,
        model_ids=model_ids,
        utility_target="parameter",
        method_id=method_id,
        approximation="linearized_laplace_gaussian_channel",
        error_basis="exact closed-form linearized Gaussian information gain",
        outer_sample_count=0,
        inner_sample_count=0,
        unit_id=unit_id,
    )
    constraints = ExperimentalBatchConstraints(
        resolved_budget,
        max_k,
        minimum_batch_size=1,
    )
    redundancy = (
        _pairwise_fisher_redundancy(jacs, laplace.covariance.astype(jnp.float64))
        if red_w > 0.0
        else None
    )
    batch_plan = select_experimental_batch(
        candidates,
        utility_res,
        constraints,
        objective_id=f"rf-waypoint-selection:{acq}",
        model_ids=model_ids,
        analysis_id=analysis_id,
        pairwise_redundancy=redundancy,
        redundancy_weight=red_w,
    )
    id_to_idx = {w_id: idx for idx, w_id in enumerate(ids)}
    sel_idx = jnp.asarray(
        [id_to_idx[w_id] for w_id in batch_plan.selected_candidate_ids],
        dtype=jnp.int32,
    )
    return ActiveWaypointSelectionResult(
        batch_plan=batch_plan,
        utility_result=utility_res,
        expected_information_gains=eig_arr,
        fisher_logdet_gains=d_opt_arr,
        fisher_traces=trace_arr,
        selected_indices=sel_idx,
        selected_ids=batch_plan.selected_candidate_ids,
        acquisition=acq,
        valid=jnp.all(valid_arr),
    )


@final
class _JitSafeCalibrationLogLikelihood(StrictModule):
    """JIT-safe Gaussian log-likelihood matching ``RayBulkCalibrationPlan`` exactly."""

    plan: RayBulkCalibrationPlan
    observations: Array
    log_normalizer: float = eqx.field(static=True)

    def __call__(self, parameters: CalibrationParameterSpec) -> Array:
        res = self.plan.residual(parameters, self.observations)
        return jnp.asarray(-0.5, dtype=jnp.float64) * jnp.sum(res * res) + jnp.asarray(
            self.log_normalizer, dtype=jnp.float64
        )


def _jit_safe_calibration_posterior(
    plan: RayBulkCalibrationPlan,
    observations: ArrayLike,
    prior_mean: CalibrationParameterSpec | None,
    prior_std: float,
) -> PosteriorProblem:
    """Wrap ``build_posterior_problem`` with a JIT-safe Gaussian log-likelihood."""
    base = plan.build_posterior_problem(
        observations, prior_mean=prior_mean, prior_std=prior_std
    )
    obs_dtype = jnp.complex128 if plan.observable == "cir-complex" else jnp.float64
    obs_arr = jnp.asarray(observations, dtype=obs_dtype)
    n_real = 2 * obs_arr.size if plan.observable == "cir-complex" else obs_arr.size
    log_norm = -0.5 * float(n_real) * math.log(2.0 * math.pi * (plan.noise_std**2))
    return PosteriorProblem(
        base.parameter_space,
        _JitSafeCalibrationLogLikelihood(plan, obs_arr, log_norm),
        predict=base.predict,
        gauss_newton_residual=base.gauss_newton_residual,
    )


@final
class BayesianDigitalTwinCalibrationPlan(StrictModule):
    """Bayesian urban digital-twin calibration via ``RayBulkCalibrationPlan`` + UQ."""

    calibration_plan: RayBulkCalibrationPlan
    prior_std: float = eqx.field(static=True)
    laplace_damping: float = eqx.field(static=True)
    map_max_steps: int = eqx.field(static=True)
    map_gradient_tolerance: float = eqx.field(static=True)
    acquisition: WaypointAcquisitionKind = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        calibration_plan: RayBulkCalibrationPlan,
        /,
        *,
        prior_std: float = 1.5,
        laplace_damping: float = 1.0e-3,
        map_max_steps: int = 80,
        map_gradient_tolerance: float = 1.0e-5,
        acquisition: WaypointAcquisitionKind = "expected-information-gain",
    ) -> None:
        p_std = positive_finite_float(prior_std, "prior_std")
        damp = _nonnegative_finite_float(laplace_damping, "laplace_damping")
        steps = positive_integer(map_max_steps, "map_max_steps")
        gtol = positive_finite_float(map_gradient_tolerance, "map_gradient_tolerance")
        acq = parse(acquisition, WaypointAcquisitionKind, "acquisition")
        self.calibration_plan = calibration_plan
        self.prior_std = p_std
        self.laplace_damping = damp
        self.map_max_steps = steps
        self.map_gradient_tolerance = gtol
        self.acquisition = acq
        self.plan_id = canonical_fingerprint(
            {
                "kind": "bayesian-digital-twin-calibration-plan",
                "calibration_plan_id": calibration_plan.plan_id,
                "prior_std": p_std,
                "laplace_damping": damp,
                "map_max_steps": steps,
                "map_gradient_tolerance": gtol,
                "acquisition": acq,
            }
        )

    def calibrate(
        self,
        observations: ArrayLike,
        /,
        *,
        prior_mean: CalibrationParameterSpec | None = None,
        initial_parameters: CalibrationParameterSpec | None = None,
        run_map: bool = True,
    ) -> BayesianCalibrationResult:
        """Fit MAP and dense Laplace posterior uncertainty over surface-hash groups."""
        if not isinstance(run_map, bool):
            raise TypeError("run_map must be a bool.")
        posterior = _jit_safe_calibration_posterior(
            self.calibration_plan,
            observations,
            prior_mean,
            self.prior_std,
        )
        init_pos = (
            posterior.initial_position
            if initial_parameters is None
            else posterior.parameter_space.unconstrain(initial_parameters)
        )
        if run_map:
            map_res = find_map(
                posterior,
                init_pos,
                max_steps=self.map_max_steps,
                gradient_tolerance=self.map_gradient_tolerance,
                raise_on_failure=False,
            )
            center = map_res.position
            map_converged = jnp.asarray(map_res.converged, dtype=jnp.bool_)
        else:
            center = init_pos
            map_converged = jnp.asarray(True, dtype=jnp.bool_)

        laplace = fit_laplace(
            posterior,
            center,
            damping=self.laplace_damping,
            stationarity_tolerance=None,
        )
        params = laplace.map_parameters
        if not isinstance(params, CalibrationParameterSpec):
            raise RuntimeError(
                "Expected CalibrationParameterSpec from Laplace posterior."
            )
        cov = laplace.covariance.astype(jnp.float64)
        phys_cov = laplace.physical_covariance().astype(jnp.float64)
        post_std = jnp.sqrt(
            jnp.maximum(jnp.diag(cov), jnp.asarray(0.0, dtype=jnp.float64))
        )
        logdet_cov, _ = _cholesky_logdet_pd(cov)
        return BayesianCalibrationResult(
            laplace=laplace,
            permittivity_a=params.permittivity_a.astype(jnp.float64),
            conductivity_c=params.conductivity_c.astype(jnp.float64),
            scattering_coefficient=params.scattering_coefficient.astype(jnp.float64),
            roughness_rms_m=params.roughness_rms_m.astype(jnp.float64),
            posterior_covariance=cov,
            physical_covariance=phys_cov,
            posterior_std=post_std,
            log_det_covariance=logdet_cov,
            gradient_norm=laplace.gradient_norm.astype(jnp.float64),
            map_converged=map_converged,
            num_groups=params.num_groups,
            param_dimension=cov.shape[0],
            plan_id=self.plan_id,
        )

    @checked
    def select_active_measurement_waypoints(
        self,
        calibration: BayesianCalibrationResult,
        candidate_plans: Sequence[RayBulkCalibrationPlan],
        /,
        *,
        waypoint_ids: Sequence[str] | None = None,
        waypoint_costs: Sequence[float] | None = None,
        budget: float | None = None,
        max_waypoints: int = 1,
        redundancy_weight: float = 0.0,
        analysis_id: str = "rf-digital-twin-active-calibration",
    ) -> ActiveWaypointSelectionResult:
        """Select optimal next drive-test waypoints from a fitted calibration."""
        return select_active_measurement_waypoints(
            calibration.laplace,
            candidate_plans,
            waypoint_ids=waypoint_ids,
            waypoint_costs=waypoint_costs,
            acquisition=self.acquisition,
            budget=budget,
            max_waypoints=max_waypoints,
            redundancy_weight=redundancy_weight,
            analysis_id=analysis_id,
        )


__all__ = [
    "ActiveWaypointSelectionResult",
    "BayesianCalibrationResult",
    "BayesianDigitalTwinCalibrationPlan",
    "CalibrationParamDim",
    "ISACBitDim",
    "ISACCommDetectorKind",
    "ISACDataDim",
    "ISACDesignPlan",
    "ISACEvaluationResult",
    "ISACJointParameters",
    "ISACPulseDim",
    "ISACSensingMetricKind",
    "ISACSubcarrierDim",
    "SelectedWaypointDim",
    "WaypointAcquisitionKind",
    "WaypointCandidateDim",
    "select_active_measurement_waypoints",
]
