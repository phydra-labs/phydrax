#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Phase-separated Chebyshev BBFMM / nested H² operator, GMRES, and Cholesky scaling.

Run ``.venv/bin/python benchmarks/h2_bbfmm_scaling.py`` for the compact default
CPU envelope (``N in (64, 128, 256)``) or pass ``--full`` for larger particle
capacities. Three workloads are measured across controlling particle capacities:

1. Kernel-independent Chebyshev BBFMM / nested H² matvec comparing M2L
   compression modes (``none``, ``svd``, ``aca``) on 3D Laplace (scalar) and 3D
   Stokeslet (3x3 matrix-valued) kernels against exact O(N^2) direct matvecs.
2. Right-preconditioned GMRES on an ill-conditioned 3D Matérn-3/2 Gaussian
   process kernel system comparing unpreconditioned GMRES,
   ``CardinalRBFPreconditioner``, and ``ExtendedSparseFormPreconditioner``.
3. Hierarchical ``h2_cholesky_logdet`` compared against dense ``jnp.linalg.slogdet``
   on an SPD 3D Matérn-5/2 covariance matrix.

Cold preparation/build, host lowering, XLA compilation, first execution, and
warmed steady-state execution are measured as distinct phases via
``benchmarks._runtime``. Compiler memory analyses and logical retained array
bytes are reported as structural estimates, not process peak RSS.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, assert_never, get_args, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from benchmarks._io import write_json_atomic
from benchmarks._runtime import (
    benchmark_driver_fingerprint,
    capture_environment,
    CompilationTiming,
    compiler_evidence,
    CompilerEvidence,
    DurationDistribution,
    logical_array_bytes,
    measure_lower_and_compile,
    measure_repeated,
    measure_synchronized,
)
from phydrax import config as pxconfig
from phydrax.linalg import (
    AbstractPreconditioner,
    GMRES,
    LinearSolvePolicy,
    LinearSolveResult,
    LinearSystem,
    OperatorProperties,
    PreconditioningPolicy,
    solve,
    TolerancePolicy,
)
from phydrax.operators.integral import (
    CardinalRBFPreconditioner,
    ChebyshevBBFMMPlan,
    ChebyshevBBFMMTopology,
    ExtendedSparseFormPreconditioner,
    h2_cholesky_logdet,
    H2CholeskyResult,
    M2LCompressionKind,
    NestedH2LinearOperator,
)
from phydrax.typing import parse


OutputFormat: TypeAlias = Literal["both", "table", "json"]
MatvecKernelKind: TypeAlias = Literal["laplace_3d", "stokeslet_3d"]
GMRESPreconditionerKind: TypeAlias = Literal[
    "none", "cardinal_rbf", "extended_sparse_form"
]

type _KernelFn = Callable[[Array, Array], Array]

DEFAULT_CAPACITIES: tuple[int, ...] = (64, 128, 256)
FULL_CAPACITIES: tuple[int, ...] = (64, 128, 256, 512)

_INTERPOLATION_ORDER = 3
_GMRES_INTERPOLATION_ORDER = 2
_ADMISSIBILITY = 0.60
_MATVEC_COMPRESSION_TOLERANCE = 3.0e-4
_MATVEC_SCALAR_MAX_M2L_RANK = 6
_MATVEC_TENSOR_MAX_M2L_RANK = 14
_GMRES_LENGTHSCALE = 0.10
_GMRES_SHIFT = 3.0e-3
_GMRES_RESTART = 20
_GMRES_MAX_STEPS = 160
_GMRES_STENCIL_SIZE = 24
_GMRES_EXTENDED_TOLERANCE = 1.0e-10
_CHOLESKY_LENGTHSCALE = 0.35
_CHOLESKY_SHIFT = 0.20
_COMPILER_UNAVAILABLE_REASON = "Selected backend does not expose compiler estimates."

_CLUSTER_CENTERS = np.asarray(
    (
        (0.15, 0.15, 0.15),
        (0.85, 0.85, 0.15),
        (0.85, 0.15, 0.85),
        (0.15, 0.85, 0.85),
    ),
    dtype=np.float64,
)

EVIDENCE_FIELDS = (
    "benchmark",
    "command",
    "configuration",
    "dtype",
    "environment",
    "units",
    "nonfinite_evidence",
    "matvec_cases",
    "gmres_cases",
    "cholesky_cases",
    "total_wall_seconds",
    "passed",
)


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Validated CLI configuration for one H²/BBFMM scaling campaign."""

    capacities: tuple[int, ...]
    full: bool
    warmup: int
    repeats: int
    interpolation_order: int
    leaf_size: int
    admissibility: float
    maximum_depth: int
    output_format: OutputFormat
    output_path: Path | None


def _finite_or_none(value: float, /) -> float | None:
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _sample_3d_point_cloud(seed: int, count: int, /) -> np.ndarray:
    """Sample a deterministic 4-lobe 3D particle cloud with balanced cluster occupancy."""
    rng = np.random.default_rng(seed)
    lobe_count = _CLUSTER_CENTERS.shape[0]
    base_size = count // lobe_count
    remainder = count - base_size * lobe_count
    blocks: list[np.ndarray] = []
    for idx in range(lobe_count):
        block_size = base_size + (1 if idx < remainder else 0)
        jitter = rng.uniform(-0.08, 0.08, size=(block_size, 3)).astype(np.float64)
        blocks.append(_CLUSTER_CENTERS[idx][None, :] + jitter)
    return np.concatenate(blocks, axis=0).astype(np.float64)


@jax.jit
def _laplace_3d_kernel(x: Array, y: Array) -> Array:
    diff = x[:, None, :] - y[None, :, :]
    dist = jnp.sqrt(jnp.sum(diff * diff, axis=-1))
    safe_dist = jnp.where(dist > 0.0, dist, jnp.asarray(1.0, dtype=x.dtype))
    return jnp.where(dist > 0.0, 1.0 / safe_dist, jnp.asarray(0.0, dtype=x.dtype))


@jax.jit
def _stokeslet_3d_kernel(x: Array, y: Array) -> Array:
    diff = x[:, None, :] - y[None, :, :]
    dist_sq = jnp.sum(diff * diff, axis=-1)
    safe_dist = jnp.sqrt(
        jnp.where(dist_sq > 0.0, dist_sq, jnp.asarray(1.0, dtype=x.dtype))
    )
    eye = jnp.eye(3, dtype=x.dtype)[None, None, :, :]
    outer = diff[:, :, :, None] * diff[:, :, None, :]
    value = eye / safe_dist[:, :, None, None] + outer / (safe_dist[:, :, None, None] ** 3)
    return jnp.where(
        (dist_sq > 0.0)[:, :, None, None], value, jnp.asarray(0.0, dtype=x.dtype)
    )


def _make_matern32_kernel(lengthscale: float, /) -> _KernelFn:
    scale_factor = math.sqrt(3.0) / float(lengthscale)

    @jax.jit
    def kernel(x: Array, y: Array) -> Array:
        diff = x[:, None, :] - y[None, :, :]
        dist_sq = jnp.sum(diff * diff, axis=-1)
        dist = jnp.sqrt(jnp.maximum(dist_sq, jnp.asarray(0.0, dtype=x.dtype)))
        scaled = scale_factor * dist
        return (1.0 + scaled) * jnp.exp(-scaled)

    return kernel


def _make_matern52_kernel(lengthscale: float, /) -> _KernelFn:
    scale_factor = math.sqrt(5.0) / float(lengthscale)

    @jax.jit
    def kernel(x: Array, y: Array) -> Array:
        diff = x[:, None, :] - y[None, :, :]
        dist_sq = jnp.sum(diff * diff, axis=-1)
        dist = jnp.sqrt(jnp.maximum(dist_sq, jnp.asarray(0.0, dtype=x.dtype)))
        scaled = scale_factor * dist
        return (1.0 + scaled + (scaled * scaled) / 3.0) * jnp.exp(-scaled)

    return kernel


def _direct_matvec_numpy(
    kind: MatvecKernelKind,
    points: np.ndarray,
    weights: np.ndarray,
    /,
) -> np.ndarray:
    """Independent NumPy O(N^2) direct matvec reference."""
    diff = points[:, None, :] - points[None, :, :]
    dist_sq = np.sum(diff * diff, axis=-1, dtype=np.float64)
    safe_dist = np.sqrt(np.where(dist_sq > 0.0, dist_sq, 1.0))
    match kind:
        case "laplace_3d":
            kernel_mat = np.where(dist_sq > 0.0, 1.0 / safe_dist, 0.0)
            return np.asarray(kernel_mat @ weights, dtype=np.float64)
        case "stokeslet_3d":
            eye = np.eye(3, dtype=np.float64)[None, None, :, :]
            outer = diff[:, :, :, None] * diff[:, :, None, :]
            tensor = np.where(
                (dist_sq > 0.0)[:, :, None, None],
                eye / safe_dist[:, :, None, None]
                + outer / (safe_dist[:, :, None, None] ** 3),
                0.0,
            )
            count = points.shape[0]
            block_mat = np.transpose(tensor, (0, 2, 1, 3)).reshape((count * 3, count * 3))
            return np.asarray(
                (block_mat @ weights.reshape((count * 3,))).reshape((count, 3)),
                dtype=np.float64,
            )
        case unknown:
            assert_never(unknown)


def _matvec_kernel_fn(kind: MatvecKernelKind, /) -> _KernelFn:
    match kind:
        case "laplace_3d":
            return _laplace_3d_kernel
        case "stokeslet_3d":
            return _stokeslet_3d_kernel
        case unknown:
            assert_never(unknown)


def _compiler_report(executable: jax.stages.Compiled, /) -> CompilerEvidence:
    return compiler_evidence(
        executable.cost_analysis(),
        executable.memory_analysis(),
        source="jax-compiled-executable",
        unavailable_reason=_COMPILER_UNAVAILABLE_REASON,
    )


def _measure_direct_matvec(
    kind: MatvecKernelKind,
    points: np.ndarray,
    weights: np.ndarray,
    /,
    *,
    warmup: int,
    repeats: int,
) -> tuple[Array, DurationDistribution]:
    out_np, dist = measure_repeated(
        lambda: _direct_matvec_numpy(kind, points, weights),
        warmup=warmup,
        repeats=repeats,
        synchronizer=lambda value: value,
    )
    return jnp.asarray(out_np, dtype=jnp.float64), dist


def _measure_compiled_h2_mv(
    operator: NestedH2LinearOperator,
    weights: Array,
    /,
    *,
    warmup: int,
    repeats: int,
) -> tuple[Array, CompilationTiming, float, DurationDistribution, CompilerEvidence]:
    dynamic, static = eqx.partition(operator, eqx.is_array)

    def apply_mv(dyn_op: NestedH2LinearOperator, vec: Array) -> Array:
        combined = eqx.combine(dyn_op, static)
        return combined.mv(vec)

    executable, compilation = measure_lower_and_compile(
        lambda: jax.jit(apply_mv).lower(dynamic, weights),
        lambda lowered: lowered.compile(),
    )
    first_out, first_seconds = measure_synchronized(lambda: executable(dynamic, weights))
    _, warm_timing = measure_repeated(
        lambda: executable(dynamic, weights),
        warmup=max(warmup - 1, 0),
        repeats=repeats,
    )
    return (
        first_out,
        compilation,
        first_seconds,
        warm_timing,
        _compiler_report(executable),
    )


def _measure_one_matvec_case(
    topology: ChebyshevBBFMMTopology,
    topology_prepare_seconds: float,
    kernel_kind: MatvecKernelKind,
    weights: Array,
    direct_exact: Array,
    direct_timing: DurationDistribution,
    /,
    *,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    kernel = _matvec_kernel_fn(kernel_kind)
    operator, assemble_seconds = measure_synchronized(lambda: topology.assemble(kernel))
    approx, compilation, first_mv_seconds, warm_mv, comp_evidence = (
        _measure_compiled_h2_mv(operator, weights, warmup=warmup, repeats=repeats)
    )
    exact_norm = float(jnp.linalg.norm(direct_exact))
    rel_error = float(jnp.linalg.norm(approx - direct_exact)) / max(exact_norm, 1.0e-30)
    ev = operator.evidence
    return {
        "particle_count": ev.source_count,
        "kernel": kernel_kind,
        "m2l_compression": ev.m2l_compression,
        "output_channels": ev.output_channels,
        "input_channels": ev.input_channels,
        "topology_prepare_seconds": topology_prepare_seconds,
        "assemble_seconds": assemble_seconds,
        "build_seconds": topology_prepare_seconds + assemble_seconds,
        "compilation": asdict(compilation),
        "first_mv_seconds": first_mv_seconds,
        "warm_mv": warm_mv.to_seconds_dict(),
        "direct_matvec": direct_timing.to_seconds_dict(),
        "relative_error": _finite_or_none(rel_error),
        "logical_retained_bytes": logical_array_bytes(operator),
        "evidence": {
            "source_cluster_count": ev.source_cluster_count,
            "source_leaf_count": ev.source_leaf_count,
            "tree_depth": ev.tree_depth,
            "far_block_count": ev.far_block_count,
            "near_block_count": ev.near_block_count,
            "nodes_per_cell": ev.nodes_per_cell,
            "maximum_m2l_rank": ev.maximum_m2l_rank,
            "uncompressed_m2l_bytes": ev.uncompressed_m2l_bytes,
            "resident_m2l_bytes": ev.resident_m2l_bytes,
            "total_resident_bytes": ev.total_resident_bytes,
            "m2l_compression_ratio": _finite_or_none(ev.m2l_compression_ratio),
            "maximum_m2l_relative_error": _finite_or_none(ev.maximum_m2l_relative_error),
            "evidence_id": ev.evidence_id,
        },
        "compiler": asdict(comp_evidence),
    }


def _matvec_max_rank(kind: MatvecKernelKind, /) -> int:
    match kind:
        case "laplace_3d":
            return _MATVEC_SCALAR_MAX_M2L_RANK
        case "stokeslet_3d":
            return _MATVEC_TENSOR_MAX_M2L_RANK
        case unknown:
            assert_never(unknown)


def _run_matvec_suite(
    clouds: dict[int, np.ndarray],
    config: BenchmarkConfig,
    /,
) -> tuple[
    list[dict[str, Any]],
    dict[int, ChebyshevBBFMMTopology],
]:
    """Run Chebyshev BBFMM / nested H² matvec suite and retain topologies for reuse."""
    compressions: tuple[M2LCompressionKind, ...] = get_args(M2LCompressionKind)
    kernel_kinds: tuple[MatvecKernelKind, ...] = get_args(MatvecKernelKind)
    records: list[dict[str, Any]] = []
    base_topologies: dict[int, ChebyshevBBFMMTopology] = {}

    for count in config.capacities:
        pts_host = clouds[count]
        rng = np.random.default_rng(2000 + count)
        weights_host_by_kind: dict[MatvecKernelKind, np.ndarray] = {
            "laplace_3d": rng.standard_normal(count).astype(np.float64),
            "stokeslet_3d": rng.standard_normal((count, 3)).astype(np.float64),
        }
        weights_by_kind: dict[MatvecKernelKind, Array] = {
            kind: jnp.asarray(arr, dtype=jnp.float64)
            for kind, arr in weights_host_by_kind.items()
        }
        direct_ref: dict[MatvecKernelKind, tuple[Array, DurationDistribution]] = {}
        for kind in kernel_kinds:
            exact_out, direct_dist = _measure_direct_matvec(
                kind,
                pts_host,
                weights_host_by_kind[kind],
                warmup=config.warmup,
                repeats=config.repeats,
            )
            direct_ref[kind] = (exact_out, direct_dist)

        base_plan = ChebyshevBBFMMPlan(
            interpolation_order=config.interpolation_order,
            leaf_size=config.leaf_size,
            admissibility=config.admissibility,
            m2l_compression="none",
            compression_tolerance=_MATVEC_COMPRESSION_TOLERANCE,
            maximum_depth=config.maximum_depth,
        )
        base_topology, base_prepare_seconds = measure_synchronized(
            lambda plan=base_plan, pts=pts_host: plan.prepare(pts)
        )
        base_topologies[count] = base_topology

        for compression in compressions:
            for kind in kernel_kinds:
                if compression == "none":
                    topology = base_topology
                    prepare_seconds = base_prepare_seconds
                else:
                    plan = ChebyshevBBFMMPlan(
                        interpolation_order=config.interpolation_order,
                        leaf_size=config.leaf_size,
                        admissibility=config.admissibility,
                        m2l_compression=compression,
                        compression_tolerance=_MATVEC_COMPRESSION_TOLERANCE,
                        maximum_m2l_rank=_matvec_max_rank(kind),
                        maximum_depth=config.maximum_depth,
                    )
                    topology, prepare_seconds = measure_synchronized(
                        lambda plan=plan, pts=pts_host: plan.prepare(pts)
                    )
                exact_out, direct_dist = direct_ref[kind]
                records.append(
                    _measure_one_matvec_case(
                        topology,
                        prepare_seconds,
                        kind,
                        weights_by_kind[kind],
                        exact_out,
                        direct_dist,
                        warmup=config.warmup,
                        repeats=config.repeats,
                    )
                )
    return records, base_topologies


def _build_gmres_preconditioner(
    kind: GMRESPreconditionerKind,
    points: np.ndarray,
    kernel: _KernelFn,
    operator: NestedH2LinearOperator,
    /,
) -> tuple[AbstractPreconditioner | None, float, dict[str, Any]]:
    match kind:
        case "none":
            return None, 0.0, {}
        case "cardinal_rbf":
            stencil = min(_GMRES_STENCIL_SIZE, points.shape[0])
            precond, setup_seconds = measure_synchronized(
                lambda: CardinalRBFPreconditioner(
                    points,
                    kernel,
                    stencil_size=stencil,
                    diagonal_shift=_GMRES_SHIFT,
                    polynomial_degree=-1,
                )
            )
            return precond, setup_seconds, {"stencil_size": precond.stencil_size}
        case "extended_sparse_form":
            precond, setup_seconds = measure_synchronized(
                lambda: ExtendedSparseFormPreconditioner(
                    operator,
                    compression_tolerance=_GMRES_EXTENDED_TOLERANCE,
                    ordering="natural",
                )
            )
            meta = {
                "extended_size": precond.extended_size,
                "extended_nnz": precond.extended_nnz,
                "ordering": precond.ordering,
            }
            return precond, setup_seconds, meta
        case unknown:
            assert_never(unknown)


def _measure_compiled_gmres_solve(
    operator: NestedH2LinearOperator,
    rhs: Array,
    preconditioner: AbstractPreconditioner | None,
    /,
    *,
    warmup: int,
    repeats: int,
) -> tuple[
    LinearSolveResult,
    CompilationTiming,
    float,
    DurationDistribution,
    CompilerEvidence,
]:
    tolerance = TolerancePolicy(
        relative=1.0e-8,
        absolute=1.0e-10,
        max_steps=_GMRES_MAX_STEPS,
    )
    method = GMRES(restart=_GMRES_RESTART)
    op_dyn, op_static = eqx.partition(operator, eqx.is_array)

    if preconditioner is None:

        def run_unpreconditioned(
            dyn_op: NestedH2LinearOperator, vec: Array
        ) -> LinearSolveResult:
            combined_op = eqx.combine(dyn_op, op_static)
            policy = LinearSolvePolicy(method, tolerance=tolerance)
            return solve(LinearSystem(combined_op), vec, policy=policy)

        executable, compilation = measure_lower_and_compile(
            lambda: jax.jit(run_unpreconditioned).lower(op_dyn, rhs),
            lambda lowered: lowered.compile(),
        )
        first_res, first_seconds = measure_synchronized(lambda: executable(op_dyn, rhs))
        _, warm_timing = measure_repeated(
            lambda: executable(op_dyn, rhs),
            warmup=max(warmup - 1, 0),
            repeats=repeats,
        )
        return (
            first_res,
            compilation,
            first_seconds,
            warm_timing,
            _compiler_report(executable),
        )

    prec_dyn, prec_static = eqx.partition(preconditioner, eqx.is_array)

    def run_preconditioned(
        dyn_op: NestedH2LinearOperator,
        dyn_prec: AbstractPreconditioner,
        vec: Array,
    ) -> LinearSolveResult:
        combined_op = eqx.combine(dyn_op, op_static)
        combined_prec = eqx.combine(dyn_prec, prec_static)
        policy = LinearSolvePolicy(
            method,
            tolerance=tolerance,
            preconditioning=PreconditioningPolicy(combined_prec, side="right"),
        )
        return solve(LinearSystem(combined_op), vec, policy=policy)

    executable, compilation = measure_lower_and_compile(
        lambda: jax.jit(run_preconditioned).lower(op_dyn, prec_dyn, rhs),
        lambda lowered: lowered.compile(),
    )
    first_res, first_seconds = measure_synchronized(
        lambda: executable(op_dyn, prec_dyn, rhs)
    )
    _, warm_timing = measure_repeated(
        lambda: executable(op_dyn, prec_dyn, rhs),
        warmup=max(warmup - 1, 0),
        repeats=repeats,
    )
    return (
        first_res,
        compilation,
        first_seconds,
        warm_timing,
        _compiler_report(executable),
    )


def _run_gmres_suite(
    clouds: dict[int, np.ndarray],
    config: BenchmarkConfig,
    /,
) -> list[dict[str, Any]]:
    """Compare unpreconditioned and H²-preconditioned GMRES on a 3D Matérn-3/2 GP."""
    precond_kinds: tuple[GMRESPreconditionerKind, ...] = get_args(GMRESPreconditionerKind)
    kernel = _make_matern32_kernel(_GMRES_LENGTHSCALE)
    spd_props = OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        evidence={"self_adjoint": "asserted", "positive_definite": "asserted"},
    )
    gmres_plan = ChebyshevBBFMMPlan(
        interpolation_order=_GMRES_INTERPOLATION_ORDER,
        leaf_size=config.leaf_size,
        admissibility=config.admissibility,
        m2l_compression="none",
        maximum_depth=config.maximum_depth,
    )
    records: list[dict[str, Any]] = []

    for count in config.capacities:
        pts_host = clouds[count]
        rng = np.random.default_rng(4000 + count)
        rhs = jnp.asarray(rng.standard_normal(count), dtype=jnp.float64)
        operator, op_build_seconds = measure_synchronized(
            lambda pts=pts_host: gmres_plan.build(
                pts, kernel, diagonal_shift=_GMRES_SHIFT, properties=spd_props
            )
        )
        op_bytes = logical_array_bytes(operator)

        for kind in precond_kinds:
            precond, setup_seconds, precond_meta = _build_gmres_preconditioner(
                kind, pts_host, kernel, operator
            )
            prec_bytes = 0 if precond is None else logical_array_bytes(precond)
            result, compilation, first_seconds, warm_timing, comp_evidence = (
                _measure_compiled_gmres_solve(
                    operator,
                    rhs,
                    precond,
                    warmup=config.warmup,
                    repeats=config.repeats,
                )
            )
            rel_res = float(np.asarray(result.diagnostics.relative_residual))
            cold_total = (
                setup_seconds
                + compilation.lowering_seconds
                + compilation.compilation_seconds
                + first_seconds
            )
            records.append(
                {
                    "particle_count": count,
                    "preconditioner": kind,
                    "lengthscale": _GMRES_LENGTHSCALE,
                    "diagonal_shift": _GMRES_SHIFT,
                    "far_block_count": operator.evidence.far_block_count,
                    "near_block_count": operator.evidence.near_block_count,
                    "operator_build_seconds": op_build_seconds,
                    "preconditioner_setup_seconds": setup_seconds,
                    "compilation": asdict(compilation),
                    "first_solve_seconds": first_seconds,
                    "warm_solve": warm_timing.to_seconds_dict(),
                    "total_cold_wall_seconds": cold_total,
                    "iterations": int(np.asarray(result.diagnostics.iterations)),
                    "matvec_count": int(np.asarray(result.diagnostics.matvec_count)),
                    "relative_residual": _finite_or_none(rel_res),
                    "converged": bool(np.asarray(result.diagnostics.converged)),
                    "successful": bool(np.asarray(result.successful)),
                    "operator_retained_bytes": op_bytes,
                    "preconditioner_retained_bytes": prec_bytes,
                    "preconditioner_details": precond_meta,
                    "compiler": asdict(comp_evidence),
                }
            )
    return records


def _measure_compiled_h2_cholesky(
    operator: NestedH2LinearOperator,
    shift: Array,
    rhs: Array,
    /,
    *,
    warmup: int,
    repeats: int,
) -> tuple[
    H2CholeskyResult,
    Array,
    CompilationTiming,
    float,
    DurationDistribution,
    CompilerEvidence,
]:
    op_dyn, op_static = eqx.partition(operator, eqx.is_array)

    def factor_and_solve(
        dyn_op: NestedH2LinearOperator, diag_shift: Array, vec: Array
    ) -> tuple[H2CholeskyResult, Array]:
        combined = eqx.combine(dyn_op, op_static)
        res = h2_cholesky_logdet(combined, diagonal_shift=diag_shift, tolerance=1.0e-6)
        return res, res.solve(vec)

    executable, compilation = measure_lower_and_compile(
        lambda: jax.jit(factor_and_solve).lower(op_dyn, shift, rhs),
        lambda lowered: lowered.compile(),
    )
    (first_res, first_sol), first_seconds = measure_synchronized(
        lambda: executable(op_dyn, shift, rhs)
    )
    _, warm_timing = measure_repeated(
        lambda: executable(op_dyn, shift, rhs),
        warmup=max(warmup - 1, 0),
        repeats=repeats,
    )
    return (
        first_res,
        first_sol,
        compilation,
        first_seconds,
        warm_timing,
        _compiler_report(executable),
    )


def _measure_compiled_dense_cholesky(
    dense_matrix: Array,
    rhs: Array,
    /,
    *,
    warmup: int,
    repeats: int,
) -> tuple[
    tuple[Array, Array, Array],
    CompilationTiming,
    float,
    DurationDistribution,
    CompilerEvidence,
]:
    def factor_and_solve(matrix: Array, vec: Array) -> tuple[Array, Array, Array]:
        chol = jnp.linalg.cholesky(matrix)
        diag = jnp.diag(chol)
        sign = jnp.where(
            jnp.all(jnp.isfinite(diag) & (diag > 0.0)),
            jnp.asarray(1.0, dtype=matrix.dtype),
            jnp.asarray(0.0, dtype=matrix.dtype),
        )
        logdet = jnp.asarray(2.0, dtype=matrix.dtype) * jnp.sum(
            jnp.log(jnp.where(diag > 0.0, diag, jnp.asarray(1.0, dtype=matrix.dtype)))
        )
        sol = jax.scipy.linalg.cho_solve((chol, True), vec)
        return sign, logdet, sol

    executable, compilation = measure_lower_and_compile(
        lambda: jax.jit(factor_and_solve).lower(dense_matrix, rhs),
        lambda lowered: lowered.compile(),
    )
    first_res, first_seconds = measure_synchronized(lambda: executable(dense_matrix, rhs))
    _, warm_timing = measure_repeated(
        lambda: executable(dense_matrix, rhs),
        warmup=max(warmup - 1, 0),
        repeats=repeats,
    )
    return (
        first_res,
        compilation,
        first_seconds,
        warm_timing,
        _compiler_report(executable),
    )


def _run_cholesky_suite(
    clouds: dict[int, np.ndarray],
    topologies: dict[int, ChebyshevBBFMMTopology],
    config: BenchmarkConfig,
    /,
) -> list[dict[str, Any]]:
    """Compare ``h2_cholesky_logdet`` against dense ``slogdet`` on SPD Matérn-5/2 GP."""
    kernel = _make_matern52_kernel(_CHOLESKY_LENGTHSCALE)
    spd_props = OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        evidence={"self_adjoint": "asserted", "positive_definite": "asserted"},
    )
    shift_arr = jnp.asarray(_CHOLESKY_SHIFT, dtype=jnp.float64)
    records: list[dict[str, Any]] = []

    for count in config.capacities:
        pts_host = clouds[count]
        pts_jax = jnp.asarray(pts_host, dtype=jnp.float64)
        rng = np.random.default_rng(6000 + count)
        rhs = jnp.asarray(rng.standard_normal(count), dtype=jnp.float64)
        rhs_norm = float(jnp.linalg.norm(rhs))

        operator, op_build_seconds = measure_synchronized(
            lambda topo=topologies[count]: topo.assemble(kernel, properties=spd_props)
        )
        h2_res, sol_h2, h2_comp, h2_first, h2_warm, h2_comp_ev = (
            _measure_compiled_h2_cholesky(
                operator, shift_arr, rhs, warmup=config.warmup, repeats=config.repeats
            )
        )

        k_exact = kernel(pts_jax, pts_jax) + shift_arr * jnp.eye(count, dtype=jnp.float64)
        (sign_ref, logdet_ref, sol_ref), d_comp, d_first, d_warm, d_comp_ev = (
            _measure_compiled_dense_cholesky(
                k_exact, rhs, warmup=config.warmup, repeats=config.repeats
            )
        )

        exact_res = float(jnp.linalg.norm(k_exact @ sol_h2 - rhs)) / max(
            rhs_norm, 1.0e-30
        )
        dense_solve_res = float(jnp.linalg.norm(k_exact @ sol_ref - rhs)) / max(
            rhs_norm, 1.0e-30
        )
        logdet_h2_val = float(np.asarray(h2_res.logdet))
        logdet_ref_val = float(np.asarray(logdet_ref))
        logdet_abs_err = abs(logdet_h2_val - logdet_ref_val)
        logdet_rel_err = logdet_abs_err / max(abs(logdet_ref_val), 1.0)
        h2_cold_total = h2_comp.lowering_seconds + h2_comp.compilation_seconds + h2_first
        dense_cold_total = d_comp.lowering_seconds + d_comp.compilation_seconds + d_first

        records.append(
            {
                "particle_count": count,
                "lengthscale": _CHOLESKY_LENGTHSCALE,
                "diagonal_shift": _CHOLESKY_SHIFT,
                "far_block_count": operator.evidence.far_block_count,
                "near_block_count": operator.evidence.near_block_count,
                "operator_build_seconds": op_build_seconds,
                "operator_retained_bytes": logical_array_bytes(operator),
                "h2_cholesky": {
                    "compilation": asdict(h2_comp),
                    "first_execution_seconds": h2_first,
                    "cold_factor_seconds": h2_cold_total,
                    "warm_factor": h2_warm.to_seconds_dict(),
                    "factor_retained_bytes": logical_array_bytes(h2_res.factor),
                    "maximum_factor_block_size": h2_res.factor.maximum_factor_block_size,
                    "logdet": _finite_or_none(logdet_h2_val),
                    "sign": _finite_or_none(float(np.asarray(h2_res.sign))),
                    "successful": bool(np.asarray(h2_res.successful)),
                    "internal_relative_residual": _finite_or_none(
                        float(np.asarray(h2_res.relative_residual))
                    ),
                    "exact_solve_relative_residual": _finite_or_none(exact_res),
                    "compiler": asdict(h2_comp_ev),
                },
                "dense_cholesky": {
                    "compilation": asdict(d_comp),
                    "first_execution_seconds": d_first,
                    "cold_factor_seconds": dense_cold_total,
                    "warm_factor": d_warm.to_seconds_dict(),
                    "dense_matrix_bytes": logical_array_bytes(k_exact),
                    "logdet": _finite_or_none(logdet_ref_val),
                    "sign": _finite_or_none(float(np.asarray(sign_ref))),
                    "solve_relative_residual": _finite_or_none(dense_solve_res),
                    "compiler": asdict(d_comp_ev),
                },
                "logdet_relative_error": _finite_or_none(logdet_rel_err),
                "logdet_absolute_error": _finite_or_none(logdet_abs_err),
            }
        )
    return records


def _format_ms(seconds: float | None, /) -> str:
    if seconds is None:
        return "n/a"
    return f"{seconds * 1_000.0:7.2f}"


def _format_sci(value: float | None, /) -> str:
    if value is None:
        return "n/a"
    return f"{value:9.2e}"


def _print_matvec_table(rows: list[dict[str, Any]], /) -> None:
    print("\n=== 1. Chebyshev BBFMM / Nested H² Matvec Scaling ===")
    header = (
        f"{'N':>5} {'Kernel':<12} {'Comp':<5} {'Far':>4} {'Rank':>4} "
        f"{'Build(ms)':>9} {'JIT(ms)':>8} {'Warm(ms)':>8} "
        f"{'M2L_KB':>8} {'Raw_KB':>8} {'Ratio':>6} {'RelErr':>10}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        ev = row["evidence"]
        comp_s = (
            row["compilation"]["lowering_seconds"]
            + row["compilation"]["compilation_seconds"]
        )
        warm_s = row["warm_mv"]["median_seconds"]
        m2l_kb = ev["resident_m2l_bytes"] / 1024.0
        raw_kb = ev["uncompressed_m2l_bytes"] / 1024.0
        ratio = ev["m2l_compression_ratio"]
        ratio_txt = "n/a" if ratio is None else f"{ratio:5.2f}x"
        print(
            f"{row['particle_count']:>5} {row['kernel']:<12} {row['m2l_compression']:<5} "
            f"{ev['far_block_count']:>4} {ev['maximum_m2l_rank']:>4} "
            f"{_format_ms(row['build_seconds']):>9} {_format_ms(comp_s):>8} "
            f"{_format_ms(warm_s):>8} {m2l_kb:8.1f} {raw_kb:8.1f} {ratio_txt:>6} "
            f"{_format_sci(row['relative_error']):>10}"
        )


def _print_gmres_table(rows: list[dict[str, Any]], /) -> None:
    print("\n=== 2. Preconditioned GMRES (3D Matérn-3/2 GP) ===")
    header = (
        f"{'N':>5} {'Preconditioner':<21} {'Iters':>5} {'OK':>5} "
        f"{'Setup(ms)':>9} {'JIT(ms)':>8} {'Warm(ms)':>8} "
        f"{'Prec_KB':>8} {'RelRes':>10}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        comp_s = (
            row["compilation"]["lowering_seconds"]
            + row["compilation"]["compilation_seconds"]
        )
        warm_s = row["warm_solve"]["median_seconds"]
        prec_kb = row["preconditioner_retained_bytes"] / 1024.0
        print(
            f"{row['particle_count']:>5} {row['preconditioner']:<21} "
            f"{row['iterations']:>5} {str(row['successful']):>5} "
            f"{_format_ms(row['preconditioner_setup_seconds']):>9} "
            f"{_format_ms(comp_s):>8} {_format_ms(warm_s):>8} "
            f"{prec_kb:8.1f} {_format_sci(row['relative_residual']):>10}"
        )


def _print_cholesky_table(rows: list[dict[str, Any]], /) -> None:
    print(
        "\n=== 3. H² Cholesky Factor+Solve vs Dense Cholesky (3D SPD Matérn-5/2 GP) ==="
    )
    header = (
        f"{'N':>5} {'OK':>5} {'MaxBlk':>6} {'H2Cold(ms)':>10} {'H2Warm(ms)':>10} "
        f"{'DnsWarm(ms)':>11} {'LogDetErr':>10} {'H2Res':>10} {'ExactRes':>10}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        h2 = row["h2_cholesky"]
        dense = row["dense_cholesky"]
        print(
            f"{row['particle_count']:>5} {str(h2['successful']):>5} "
            f"{h2['maximum_factor_block_size']:>6} "
            f"{_format_ms(h2['cold_factor_seconds']):>10} "
            f"{_format_ms(h2['warm_factor']['median_seconds']):>10} "
            f"{_format_ms(dense['warm_factor']['median_seconds']):>11} "
            f"{_format_sci(row['logdet_relative_error']):>10} "
            f"{_format_sci(h2['internal_relative_residual']):>10} "
            f"{_format_sci(h2['exact_solve_relative_residual']):>10}"
        )


def _parse_config(argv: list[str] | None = None) -> BenchmarkConfig:
    parser = argparse.ArgumentParser(
        description=(
            "Phase-separated Chebyshev BBFMM / nested H² matvec, preconditioned GMRES, "
            "and H² Cholesky log-determinant scaling benchmark."
        )
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run larger capacities (64, 128, 256, 512) with deeper tree and more repeats.",
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=None,
        help="Explicit particle capacities N (default: 64 128 256, or 64..512 with --full).",
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--leaf-size", type=int, default=16)
    parser.add_argument(
        "--format",
        dest="output_format",
        type=str,
        default="both",
        choices=get_args(OutputFormat),
        help="Stdout presentation: 'both' (tables + JSON), 'table', or 'json'.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write canonical JSON evidence atomically.",
    )
    args = parser.parse_args(argv)
    capacities = (
        tuple(args.sizes)
        if args.sizes is not None
        else (FULL_CAPACITIES if args.full else DEFAULT_CAPACITIES)
    )
    repeats = args.repeats if args.repeats is not None else (5 if args.full else 3)
    output_format = parse(args.output_format, OutputFormat, "format")
    if not capacities or any(size < 32 for size in capacities):
        raise ValueError("All particle capacities N must be integers >= 32.")
    if args.warmup < 0 or repeats < 1 or args.leaf_size < 4:
        raise ValueError("Require warmup >= 0, repeats >= 1, and leaf_size >= 4.")
    return BenchmarkConfig(
        capacities=capacities,
        full=bool(args.full),
        warmup=args.warmup,
        repeats=repeats,
        interpolation_order=_INTERPOLATION_ORDER,
        leaf_size=args.leaf_size,
        admissibility=_ADMISSIBILITY,
        maximum_depth=3,
        output_format=output_format,
        output_path=args.output,
    )


def run_benchmark(config: BenchmarkConfig, /) -> dict[str, Any]:
    """Execute all three H²/BBFMM scaling suites and return canonical JSON evidence."""
    pxconfig.configure(pxconfig.RuntimeConfig(enable_x64=True))
    started = time.perf_counter_ns()
    clouds = {
        count: _sample_3d_point_cloud(1000 + count, count) for count in config.capacities
    }
    matvec_cases, base_topologies = _run_matvec_suite(clouds, config)
    gmres_cases = _run_gmres_suite(clouds, config)
    cholesky_cases = _run_cholesky_suite(clouds, base_topologies, config)
    total_wall_seconds = (time.perf_counter_ns() - started) / 1_000_000_000.0

    driver_path = Path(__file__).resolve()
    project_root = driver_path.parents[1]
    environment = capture_environment()
    matvec_ok = all(
        row["relative_error"] is not None and float(row["relative_error"]) < 1.0e-1
        for row in matvec_cases
    )
    gmres_ok = all(
        bool(row["successful"])
        and row["relative_residual"] is not None
        and float(row["relative_residual"]) < 1.0e-5
        for row in gmres_cases
        if row["preconditioner"] != "none"
    )
    cholesky_ok = all(
        bool(row["h2_cholesky"]["successful"])
        and row["logdet_relative_error"] is not None
        and float(row["logdet_relative_error"]) < 1.0e-1
        and row["h2_cholesky"]["exact_solve_relative_residual"] is not None
        and float(row["h2_cholesky"]["exact_solve_relative_residual"]) < 1.0e-1
        for row in cholesky_cases
    )
    passed = bool(matvec_ok and gmres_ok and cholesky_ok)
    record: dict[str, Any] = {
        "benchmark": "h2-bbfmm-scaling",
        "identity": {
            "benchmark_driver_fingerprint": benchmark_driver_fingerprint(
                project_root, driver_path
            ),
            "package_fingerprint": environment.package_fingerprint,
            "evidence_fields": sorted(EVIDENCE_FIELDS),
        },
        "environment": environment.to_dict(),
        "command": [sys.executable, *sys.argv],
        "configuration": {
            "capacities": list(config.capacities),
            "full": config.full,
            "warmup": config.warmup,
            "repeats": config.repeats,
            "interpolation_order": config.interpolation_order,
            "leaf_size": config.leaf_size,
            "admissibility": config.admissibility,
            "maximum_depth": config.maximum_depth,
            "matvec_compression_tolerance": _MATVEC_COMPRESSION_TOLERANCE,
            "matvec_scalar_maximum_m2l_rank": _MATVEC_SCALAR_MAX_M2L_RANK,
            "matvec_tensor_maximum_m2l_rank": _MATVEC_TENSOR_MAX_M2L_RANK,
            "gmres_lengthscale": _GMRES_LENGTHSCALE,
            "gmres_diagonal_shift": _GMRES_SHIFT,
            "gmres_restart": _GMRES_RESTART,
            "gmres_max_steps": _GMRES_MAX_STEPS,
            "gmres_interpolation_order": _GMRES_INTERPOLATION_ORDER,
            "gmres_cardinal_stencil_size": _GMRES_STENCIL_SIZE,
            "gmres_extended_tolerance": _GMRES_EXTENDED_TOLERANCE,
            "cholesky_lengthscale": _CHOLESKY_LENGTHSCALE,
            "cholesky_diagonal_shift": _CHOLESKY_SHIFT,
            "cwd": str(Path.cwd()),
            "pythonpath": os.environ.get("PYTHONPATH"),
            "backend": jax.default_backend(),
        },
        "dtype": "float64",
        "units": {"durations": "seconds", "memory": "bytes"},
        "nonfinite_evidence": "Nonfinite scalar residuals or errors serialize as null.",
        "matvec_cases": matvec_cases,
        "gmres_cases": gmres_cases,
        "cholesky_cases": cholesky_cases,
        "total_wall_seconds": total_wall_seconds,
        "passed": passed,
    }
    return record


def _emit_output(record: dict[str, Any], config: BenchmarkConfig, /) -> None:
    if config.output_path is not None:
        write_json_atomic(config.output_path, record)
    match config.output_format:
        case "table":
            _print_matvec_table(record["matvec_cases"])
            _print_gmres_table(record["gmres_cases"])
            _print_cholesky_table(record["cholesky_cases"])
            print(f"\nTotal benchmark wall time: {record['total_wall_seconds']:.2f}s")
        case "json":
            print(json.dumps(record, allow_nan=False, indent=2, sort_keys=True))
        case "both":
            _print_matvec_table(record["matvec_cases"])
            _print_gmres_table(record["gmres_cases"])
            _print_cholesky_table(record["cholesky_cases"])
            print(f"\nTotal benchmark wall time: {record['total_wall_seconds']:.2f}s\n")
            print(json.dumps(record, allow_nan=False, indent=2, sort_keys=True))
        case unknown:
            assert_never(unknown)


def main(argv: list[str] | None = None) -> None:
    config = _parse_config(argv)
    record = run_benchmark(config)
    _emit_output(record, config)
    if not bool(record["passed"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
