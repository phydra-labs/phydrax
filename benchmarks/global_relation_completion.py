#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Phase-separated scientific benchmark suite for Global Relation completion.

Covers six scientific and performance regimes with strict phase separation
between offline preparation, cold compilation (first JIT call), and steady-state
execution (median of warm synchronized repeats):

1. Stationary 2D disk elliptic & optimization ablation (pure Neumann nonlinear
   Poisson ``-Δu + 0.5 u + 0.25 u³ = F`` comparing Coupled ELM -> Jet-Factored
   Gauss--Newton -> SSBroyden against standalone Adam and L-BFGS, plus
   partial-arc ``A_α`` mixed boundary conditions with SVD auxiliary annihilation).
2. Oscillatory 2D square (``ν ∈ {32, 64}``) comparing standard ``24 × 24``
   Gauss--Legendre quadrature against ``prepare_interpolatory_moments``
   (Appendix B.2 Eq. 119).
3. 3D ball pure Neumann (``κ = 0.0``) and shifted modified Helmholtz
   (``κ = 1.5``) via ``HarmonicBallLift`` and ``ModifiedHelmholtzRadialBasis``.
4. Evolution: implicit stage time-stepping (``prepare_stage_global_relation``,
   ``ς ∈ {0, 1}``) and nested ``L = 2`` space--time multi-window propagation
   (``GlobalRelationWindowAdapter`` + ``FunctionalTimeWindowPlan``) for 2D disk
   heat and 1D conservative-flux KdV.
5. FONet (``BoundaryCompletedOperator`` wrapping ``DeepONet`` and grid-mode
   ``FNO``) plus Wave 1 shared-trunk and ``prepare_operator_context`` batch
   caching speedups.
6. Arbitrary non-convex and 3D mesh Calderón BEM bridge (2D L-shape
   ``"polygon-2d"``, 2D multiply-connected polygonal annulus
   ``"multi-polygon-2d"``, and 3D watertight cube ``"surface-mesh-3d"`` for
   Laplace and modified Helmholtz kernels).

Run from the repository root::

    python benchmarks/global_relation_completion.py --profile quick
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, assert_never, final, Literal, TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
from jax import Array

import phydrax as phx
import phydrax.typing as pxtyping
from benchmarks._io import write_json_atomic
from benchmarks._runtime import (
    capture_environment,
    DurationDistribution,
    measure_repeated,
    measure_synchronized,
)
from phydrax._fingerprint import canonical_fingerprint
from phydrax.conditions import (
    CallableConditionOperator,
    Condition,
    ConditionQuantifier,
    Equality,
    FieldCodomain,
    FieldSpec,
    ProductFieldSpec,
)
from phydrax.domain import DomainFunction, GeometryDomain, Interval1d, TimeInterval
from phydrax.enforcement import (
    BoundaryPatchQuadrature,
    ConditionEvaluationContext,
    EnforcementProgram,
    EnforcementSpec,
    GlobalRelationCompletion,
    GlobalRelationEvidence,
    GlobalRelationPlan,
    GlobalRelationSolverConfig,
    prepare_global_relation,
    prepare_stage_global_relation,
    solve_global_relation,
    VolumeQuadrature,
)
from phydrax.equations import (
    BoundaryPartition,
    EllipticGreenIdentity,
    OrderR1DGreenIdentity,
    TraceComponent,
)
from phydrax.equations.trefftz import (
    DispersionExponentialTestBasis,
    ModifiedHelmholtzRadialBasis,
    SeparatedHarmonicTestBasis,
    SpaceTimeDispersionBasis,
    SpaceTimeHeatRadialBasis,
)
from phydrax.geometry import (
    AbstractAffineTraceLift,
    Circle,
    EndpointHermiteLift,
    HarmonicBallLift,
    HarmonicDiskLift,
    MeshRegion,
    TransfiniteCoonsLift,
)
from phydrax.integration import (
    fixed,
    from_samples,
    InterpolatoryAxisSpec,
    InterpolatoryMomentPlan,
    mean_over,
    prepare_interpolatory_moments,
)
from phydrax.linalg import DenseSVD, LinearSolvePolicy, RankPolicy
from phydrax.nn.operator import (
    BoundaryCompletedOperator,
    FunctionSamples,
    MappingBoundaryDataExtractor,
    OperatorAxis,
    OperatorBatch,
    OperatorFieldBatch,
    OperatorFieldSpec,
    OperatorOutputSpec,
    OperatorProblemSpec,
    OperatorQuerySpec,
    OperatorTargetBatch,
    OperatorTask,
    OperatorTrainingEvidence,
)
from phydrax.nn.operator.adapters import (
    OperatorContextModel,
    prepare_operator_context,
)
from phydrax.nn.operator.architectures import DeepONet, FNO
from phydrax.nn.operator.training import (
    fit_operator,
    OperatorDataset,
    OperatorDTypePolicy,
)
from phydrax.nn.parameters import ParameterSubspace
from phydrax.operators.integral.layer_potential import (
    audit_calderon_bridge,
    CalderonBoundaryPartition,
    CalderonGlobalRelationPlan,
    ClosedPolygonalCurve2D,
    LaplaceSingleLayerDP0GalerkinPolicy3D,
    prepare_calderon_global_relation,
    prepare_closed_scalar_calderon_3d,
    prepare_scalar_laplace_galerkin_2d,
    ScalarKernelFamily3D,
)
from phydrax.optim import GaussNewton, SSBroyden
from phydrax.sampling.collocation import CausalTimeSlabSchedule
from phydrax.solver import (
    build_global_relation_enforcement,
    build_spacetime_window_plan,
    FunctionalSolver,
    FunctionalTimeWindowPlan,
    FunctionalTrainingPlan,
    GlobalRelationWindowAdapter,
    GlobalRelationWindowProblem,
    JetFactoredLinearizationPolicy,
    prepare_spacetime_global_relation,
    train_functional_time_windows,
)


type BenchmarkProfile = Literal["quick", "full"]
_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class _ProfileConfig:
    """Profile-calibrated problem sizes, iteration budgets, and warm repeats."""

    profile: BenchmarkProfile
    warm_repeats: int
    # Benchmark 1: Stationary 2D disk
    disk_vol_nr: int
    disk_vol_ntheta: int
    disk_bnd_ntheta: int
    disk_hidden_width: int
    disk_colloc_nr: int
    disk_colloc_ntheta: int
    disk_elm_iters: int
    disk_gn_iters: int
    disk_ssb_iters: int
    disk_adam_iters: int
    disk_lbfgs_iters: int
    arc_nr: int
    arc_nd: int
    arc_nn: int
    # Benchmark 2: Oscillatory 2D square
    osc_grid_n: int
    osc_frequencies: tuple[int, ...]
    osc_bnd_order: int
    # Benchmark 3: 3D ball
    ball_max_degree: int
    ball_vol_nr: int
    ball_vol_nmu: int
    ball_vol_nphi: int
    ball_bnd_nmu: int
    ball_bnd_nphi: int
    # Benchmark 4: Evolution
    stage_disk_nr: int
    stage_disk_ntheta: int
    stage_kdv_vol_n: int
    heat_vol_nr: int
    heat_vol_ntheta: int
    heat_bnd_ntheta: int
    heat_time_modes: int
    heat_time_quad: int
    heat_col_nr: int
    heat_col_ntheta: int
    heat_col_nt: int
    heat_hidden_width: int
    heat_window_steps: int
    kdv_vol_n: int
    kdv_time_quad: int
    kdv_col_nx: int
    kdv_col_nt: int
    kdv_hidden_width: int
    kdv_window_steps: int
    # Benchmark 5: FONet & Wave 1 caching
    fonet_vol_nr: int
    fonet_vol_ntheta: int
    fonet_bnd_ntheta: int
    fonet_cases: int
    fonet_queries: int
    fonet_fit_epochs: int
    fno_grid_nx: int
    fno_cases: int
    wave1_shared_cases: int
    wave1_shared_queries: int
    wave1_cache_cases: int
    wave1_cache_queries: int
    # Benchmark 6: Calderón BEM bridge
    l_shape_per_edge: int
    l_shape_vol_n: int
    annulus_per_edge: int
    annulus_vol_n: int
    cube_vol_n: int
    cube_bem_order: int


def _profile_config(profile: BenchmarkProfile) -> _ProfileConfig:
    match profile:
        case "quick":
            return _ProfileConfig(
                profile="quick",
                warm_repeats=3,
                disk_vol_nr=7,
                disk_vol_ntheta=14,
                disk_bnd_ntheta=20,
                disk_hidden_width=8,
                disk_colloc_nr=4,
                disk_colloc_ntheta=6,
                disk_elm_iters=3,
                disk_gn_iters=3,
                disk_ssb_iters=6,
                disk_adam_iters=12,
                disk_lbfgs_iters=4,
                arc_nr=8,
                arc_nd=16,
                arc_nn=20,
                osc_grid_n=24,
                osc_frequencies=(32, 64),
                osc_bnd_order=16,
                ball_max_degree=2,
                ball_vol_nr=6,
                ball_vol_nmu=8,
                ball_vol_nphi=14,
                ball_bnd_nmu=10,
                ball_bnd_nphi=16,
                stage_disk_nr=7,
                stage_disk_ntheta=14,
                stage_kdv_vol_n=16,
                heat_vol_nr=6,
                heat_vol_ntheta=12,
                heat_bnd_ntheta=16,
                heat_time_modes=3,
                heat_time_quad=5,
                heat_col_nr=3,
                heat_col_ntheta=5,
                heat_col_nt=2,
                heat_hidden_width=5,
                heat_window_steps=3,
                kdv_vol_n=8,
                kdv_time_quad=4,
                kdv_col_nx=4,
                kdv_col_nt=2,
                kdv_hidden_width=4,
                kdv_window_steps=3,
                fonet_vol_nr=6,
                fonet_vol_ntheta=12,
                fonet_bnd_ntheta=16,
                fonet_cases=16,
                fonet_queries=32,
                fonet_fit_epochs=3,
                fno_grid_nx=7,
                fno_cases=6,
                wave1_shared_cases=16,
                wave1_shared_queries=64,
                wave1_cache_cases=8,
                wave1_cache_queries=64,
                l_shape_per_edge=4,
                l_shape_vol_n=4,
                annulus_per_edge=8,
                annulus_vol_n=5,
                cube_vol_n=4,
                cube_bem_order=2,
            )
        case "full":
            return _ProfileConfig(
                profile="full",
                warm_repeats=11,
                disk_vol_nr=8,
                disk_vol_ntheta=16,
                disk_bnd_ntheta=24,
                disk_hidden_width=16,
                disk_colloc_nr=7,
                disk_colloc_ntheta=12,
                disk_elm_iters=6,
                disk_gn_iters=8,
                disk_ssb_iters=45,
                disk_adam_iters=250,
                disk_lbfgs_iters=60,
                arc_nr=16,
                arc_nd=28,
                arc_nn=36,
                osc_grid_n=24,
                osc_frequencies=(32, 64),
                osc_bnd_order=24,
                ball_max_degree=3,
                ball_vol_nr=10,
                ball_vol_nmu=12,
                ball_vol_nphi=20,
                ball_bnd_nmu=16,
                ball_bnd_nphi=24,
                stage_disk_nr=10,
                stage_disk_ntheta=20,
                stage_kdv_vol_n=24,
                heat_vol_nr=8,
                heat_vol_ntheta=16,
                heat_bnd_ntheta=24,
                heat_time_modes=4,
                heat_time_quad=6,
                heat_col_nr=4,
                heat_col_ntheta=6,
                heat_col_nt=3,
                heat_hidden_width=6,
                heat_window_steps=6,
                kdv_vol_n=12,
                kdv_time_quad=5,
                kdv_col_nx=5,
                kdv_col_nt=3,
                kdv_hidden_width=6,
                kdv_window_steps=12,
                fonet_vol_nr=8,
                fonet_vol_ntheta=16,
                fonet_bnd_ntheta=20,
                fonet_cases=64,
                fonet_queries=64,
                fonet_fit_epochs=20,
                fno_grid_nx=15,
                fno_cases=16,
                wave1_shared_cases=32,
                wave1_shared_queries=128,
                wave1_cache_cases=16,
                wave1_cache_queries=128,
                l_shape_per_edge=8,
                l_shape_vol_n=8,
                annulus_per_edge=14,
                annulus_vol_n=10,
                cube_vol_n=6,
                cube_bem_order=3,
            )
        case _:
            assert_never(profile)


# ---------------------------------------------------------------------------
# Phase-Separated Timing & JSON Serialization Helpers
# ---------------------------------------------------------------------------


def _json_float(value: float) -> float | None:
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _measure_cold_and_steady(
    operation: Callable[[], _T],
    repeats: int,
    /,
) -> tuple[_T, float, DurationDistribution]:
    """Measure first (cold compile + execute) call and median of warm steady calls."""
    first_result, cold_seconds = measure_synchronized(operation)
    _, steady = measure_repeated(operation, warmup=2, repeats=repeats)
    return first_result, cold_seconds, steady


def _timing_record(
    *,
    offline_prep_seconds: float,
    cold_compile_seconds: float,
    steady: DurationDistribution,
) -> dict[str, Any]:
    return {
        "offline_prep_seconds": float(offline_prep_seconds),
        "cold_compile_seconds": float(cold_compile_seconds),
        "steady_median_seconds": steady.median_seconds,
        "steady_distribution": steady.to_seconds_dict(),
    }


# ---------------------------------------------------------------------------
# Shared Quadrature & Analytic Helpers
# ---------------------------------------------------------------------------


def _gl_interval(a: float, b: float, order: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(order)
    half = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    return (mid + half * nodes).astype(np.float64), (half * weights).astype(np.float64)


def _disk_volume_quadrature(n_r: int, n_theta: int) -> VolumeQuadrature:
    r, wr = _gl_interval(0.0, 1.0, n_r)
    theta = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float64)
    w_theta = np.full((n_theta,), 2.0 * math.pi / n_theta, dtype=np.float64)
    rr, tt = np.meshgrid(r, theta, indexing="ij")
    coords = np.stack((rr * np.cos(tt), rr * np.sin(tt)), axis=-1).reshape((-1, 2))
    weights = ((r * wr)[:, None] * w_theta[None, :]).reshape((-1,))
    return VolumeQuadrature(coords, weights)


def _disk_boundary_quadrature(n_theta: int) -> BoundaryPatchQuadrature:
    theta = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float64)
    coords = np.stack((np.cos(theta), np.sin(theta)), axis=-1)
    weights = np.full((n_theta,), 2.0 * math.pi / n_theta, dtype=np.float64)
    return BoundaryPatchQuadrature(coords, coords, weights)


def _disk_arc_quadrature(
    theta_a: float,
    theta_b: float,
    n_pts: int,
    *,
    aux_bases: Mapping[str, np.ndarray] | None = None,
) -> BoundaryPatchQuadrature:
    theta, weights = _gl_interval(theta_a, theta_b, n_pts)
    coords = np.stack((np.cos(theta), np.sin(theta)), axis=-1)
    return BoundaryPatchQuadrature(coords, coords, weights, aux_bases=aux_bases)


def _disk_interior_grid(n_r: int, n_theta: int) -> Array:
    r, _ = _gl_interval(0.08, 0.94, n_r)
    theta = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float64)
    rr, tt = np.meshgrid(r, theta, indexing="ij")
    coords = np.stack((rr * np.cos(tt), rr * np.sin(tt)), axis=-1).reshape((-1, 2))
    return jnp.asarray(coords, dtype=jnp.float64)


def _ball_volume_quadrature(n_r: int, n_mu: int, n_phi: int) -> VolumeQuadrature:
    r, wr = _gl_interval(0.0, 1.0, n_r)
    mu, wmu = _gl_interval(-1.0, 1.0, n_mu)
    phi = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False, dtype=np.float64)
    wphi = np.full((n_phi,), 2.0 * math.pi / n_phi, dtype=np.float64)
    rr, mm, pp = np.meshgrid(r, mu, phi, indexing="ij")
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - mm * mm))
    coords = np.stack(
        (rr * sin_th * np.cos(pp), rr * sin_th * np.sin(pp), rr * mm), axis=-1
    ).reshape((-1, 3))
    weights = (
        (r * r * wr)[:, None, None] * wmu[None, :, None] * wphi[None, None, :]
    ).reshape((-1,))
    return VolumeQuadrature(coords, weights)


def _ball_boundary_quadrature(n_mu: int, n_phi: int) -> BoundaryPatchQuadrature:
    mu, wmu = _gl_interval(-1.0, 1.0, n_mu)
    phi = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False, dtype=np.float64)
    wphi = np.full((n_phi,), 2.0 * math.pi / n_phi, dtype=np.float64)
    mm, pp = np.meshgrid(mu, phi, indexing="ij")
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - mm * mm))
    coords = np.stack((sin_th * np.cos(pp), sin_th * np.sin(pp), mm), axis=-1).reshape(
        (-1, 3)
    )
    weights = (wmu[:, None] * wphi[None, :]).reshape((-1,))
    return BoundaryPatchQuadrature(coords, coords, weights)


def _fit_time_increment(
    fn: Callable[[float], float],
    t0: float,
    t1: float,
    num_modes: int,
) -> np.ndarray:
    """Fit ``f(t) - f(t0) = sum_{p=1}^P c_p s P_{p-1}(2s - 1)`` via Gauss least squares."""
    tq, wq = _gl_interval(t0, t1, 20)
    s = (tq - t0) / (t1 - t0)
    tau = 2.0 * s - 1.0
    psi = s[:, None] * np.polynomial.legendre.legvander(tau, num_modes - 1)
    y = np.asarray([fn(float(t)) - fn(t0) for t in tq], dtype=np.float64)
    sqrt_w = np.sqrt(wq)
    coeffs, *_ = np.linalg.lstsq(psi * sqrt_w[:, None], y * sqrt_w, rcond=None)
    return coeffs.astype(np.float64)


def _j0_of_z2(z2: Array) -> Array:
    """Entire series for ``J_0(sqrt(z2))`` avoiding polar singularities at ``r = 0``."""
    u = jnp.asarray(-0.25, dtype=jnp.float64) * z2
    total = jnp.ones_like(z2)
    term = jnp.ones_like(z2)
    for n in range(1, 16):
        denom = jnp.asarray(float(n * n), dtype=jnp.float64)
        term = term * u / denom
        total = total + term
    return total


def _j1_over_z_of_z2(z2: Array) -> Array:
    """Entire series for ``J_1(sqrt(z2)) / sqrt(z2)``."""
    u = jnp.asarray(-0.25, dtype=jnp.float64) * z2
    total = jnp.full_like(z2, 0.5)
    term = jnp.full_like(z2, 0.5)
    for n in range(1, 16):
        denom = jnp.asarray(float(n * (n + 1)), dtype=jnp.float64)
        term = term * u / denom
        total = total + term
    return total


# ---------------------------------------------------------------------------
# Custom Benchmark Lifts (Partial-Arc Disk & Polygonal Annulus)
# ---------------------------------------------------------------------------


@final
class _DiskPartialArcLift(AbstractAffineTraceLift):
    """Smooth disk lift whose unknown basis vanishes to order 3 on ``|theta| <= alpha``."""

    alpha: float = eqx.field(static=True)
    spatial_dim: int = eqx.field(static=True)
    num_unknowns: int = eqx.field(static=True)
    gate_vanishing_order: int = eqx.field(static=True)
    lift_id: str = eqx.field(static=True)

    def __init__(self, alpha: float, num_unknowns: int) -> None:
        if not (0.0 < alpha < math.pi):
            raise ValueError("alpha must lie strictly in (0, pi).")
        if num_unknowns < 1 or num_unknowns > 3:
            raise ValueError("num_unknowns must lie in {1, 2, 3}.")
        self.alpha = float(alpha)
        self.spatial_dim = 2
        self.num_unknowns = num_unknowns
        self.gate_vanishing_order = 1
        self.lift_id = canonical_fingerprint(
            {
                "kind": "benchmark-disk-partial-arc-lift",
                "alpha": float(alpha),
                "num_unknowns": num_unknowns,
            }
        )

    def particular(self, coords: Array, boundary_data: Mapping[str, Any], /) -> Array:
        fn = boundary_data.get("dirichlet_fn")
        if fn is None:
            return jnp.zeros(coords.shape[:-1], dtype=coords.dtype)
        return jnp.asarray(fn(coords), dtype=coords.dtype)

    def basis(self, coords: Array, /) -> Array:
        x = coords[..., 0]
        y = coords[..., 1]
        r2 = x * x + y * y
        r = jnp.sqrt(r2 + jnp.asarray(1e-30, dtype=coords.dtype))
        cos_th = x / r
        sin_th = y / r
        gap = jnp.maximum(
            jnp.asarray(math.cos(self.alpha), dtype=coords.dtype) - cos_th,
            jnp.asarray(0.0, dtype=coords.dtype),
        )
        env = (r2 * r2) * (gap * gap * gap)
        cols = [env]
        if self.num_unknowns >= 2:
            cols.append(env * sin_th)
        if self.num_unknowns >= 3:
            cols.append(env * cos_th)
        return jnp.stack(cols[: self.num_unknowns], axis=-1)

    def gate(self, coords: Array, /) -> Array:
        r2 = jnp.sum(coords * coords, axis=-1)
        return jnp.asarray(1.0, dtype=coords.dtype) - r2


@final
class _AnnulusLogHarmonicLift(AbstractAffineTraceLift):
    """Affine trace lift on a 2D polygonal annulus with basis ``[1, log(r), x, y]``."""

    outer_half: float = eqx.field(static=True)
    inner_half: float = eqx.field(static=True)
    spatial_dim: int = eqx.field(static=True)
    num_unknowns: int = eqx.field(static=True)
    gate_vanishing_order: int = eqx.field(static=True)
    lift_id: str = eqx.field(static=True)

    def __init__(self, *, outer_half: float = 2.0, inner_half: float = 0.5) -> None:
        if not (0.0 < inner_half < outer_half):
            raise ValueError("Annulus requires 0 < inner_half < outer_half.")
        self.outer_half = float(outer_half)
        self.inner_half = float(inner_half)
        self.spatial_dim = 2
        self.num_unknowns = 4
        self.gate_vanishing_order = 2
        self.lift_id = canonical_fingerprint(
            {
                "kind": "benchmark-annulus-log-harmonic-lift",
                "outer_half": float(outer_half),
                "inner_half": float(inner_half),
            }
        )

    def particular(self, coords: Array, boundary_data: Mapping[str, Any], /) -> Array:
        fn = boundary_data.get("particular_fn")
        if callable(fn):
            return jnp.asarray(fn(coords), dtype=coords.dtype)
        return jnp.zeros(coords.shape[:-1], dtype=coords.dtype)

    def basis(self, coords: Array, /) -> Array:
        x = coords[..., 0]
        y = coords[..., 1]
        r_sq = x * x + y * y
        log_r = jnp.asarray(0.5, dtype=coords.dtype) * jnp.log(r_sq)
        ones = jnp.ones_like(x)
        return jnp.stack((ones, log_r, x, y), axis=-1)

    def gate(self, coords: Array, /) -> Array:
        x = coords[..., 0]
        y = coords[..., 1]
        o_sq = jnp.asarray(self.outer_half * self.outer_half, dtype=coords.dtype)
        i_sq = jnp.asarray(self.inner_half * self.inner_half, dtype=coords.dtype)
        g = (o_sq - x * x) * (o_sq - y * y) * (x * x - i_sq) * (y * y - i_sq)
        return g * g


# ---------------------------------------------------------------------------
# Benchmark 1: Stationary 2D Disk Elliptic & Optimization Ablation
# ---------------------------------------------------------------------------

_DISK_SHIFT = 0.5
_DISK_CUBIC = 0.25
_DISK_Z_EXACT = jnp.asarray([0.60, 0.35, -0.25, 0.20, 0.15], dtype=jnp.float64)


def _disk_bubble_profile(x: Array, y: Array) -> tuple[Array, Array, Array]:
    c0 = jnp.asarray(0.30, dtype=jnp.float64)
    c1 = jnp.asarray(0.25, dtype=jnp.float64)
    g = c0 * jnp.cos(x) + c1 * jnp.sin(y)
    gx = -c0 * jnp.sin(x)
    gy = c1 * jnp.cos(y)
    return g, gx, gy


def _disk_u_exact(coords: Array, lift: HarmonicDiskLift) -> Array:
    x = coords[..., 0]
    y = coords[..., 1]
    r2 = x * x + y * y
    g, _, _ = _disk_bubble_profile(x, y)
    return (
        lift.basis(coords) @ _DISK_Z_EXACT
        + (jnp.asarray(1.0, dtype=jnp.float64) - r2) * g
    )


def _disk_forcing_exact(coords: Array, lift: HarmonicDiskLift) -> Array:
    x = coords[..., 0]
    y = coords[..., 1]
    r2 = x * x + y * y
    one_m_r2 = jnp.asarray(1.0, dtype=jnp.float64) - r2
    g, gx, gy = _disk_bubble_profile(x, y)
    lap_u = (
        jnp.asarray(-4.0, dtype=jnp.float64) * g
        - jnp.asarray(4.0, dtype=jnp.float64) * (x * gx + y * gy)
        - one_m_r2 * g
    )
    u_val = lift.basis(coords) @ _DISK_Z_EXACT + one_m_r2 * g
    return (
        -lap_u
        + jnp.asarray(_DISK_SHIFT, dtype=jnp.float64) * u_val
        + jnp.asarray(_DISK_CUBIC, dtype=jnp.float64) * (u_val * u_val * u_val)
    )


def _disk_dn_exact(coords: Array, normals: Array, lift: HarmonicDiskLift) -> Array:
    dn_harm = lift.basis_traces(coords, normals, ("neumann",))["neumann"] @ _DISK_Z_EXACT
    g, _, _ = _disk_bubble_profile(coords[..., 0], coords[..., 1])
    return dn_harm - jnp.asarray(2.0, dtype=jnp.float64) * g


def _disk_field_condition(domain: GeometryDomain, condition_id: str) -> Condition:
    support = domain.component()
    codomain = FieldCodomain(support)
    spec = ProductFieldSpec((FieldSpec("u", codomain),))

    def _identity_op(
        values: Mapping[str, Any], *, key: Any | None = None, **kwargs: Any
    ) -> DomainFunction:
        del key, kwargs
        return values["u"]

    return Condition(
        condition_id,
        spec,
        CallableConditionOperator(_identity_op),
        codomain,
        Equality(),
        quantifier=ConditionQuantifier.deterministic,
    )


def _output_layer_paths(functions: Mapping[str, DomainFunction]) -> tuple[str, ...]:
    leaves_with_paths, _ = jax.tree_util.tree_flatten_with_path(functions)
    return tuple(
        jax.tree_util.keystr(path)
        for path, leaf in leaves_with_paths
        if eqx.is_inexact_array(leaf) and "layers[1]" in jax.tree_util.keystr(path)
    )


def _solver_profile_timings(solver: FunctionalSolver) -> dict[str, float]:
    diag = solver.training_diagnostics
    return {
        "cold_first_step_seconds": float(diag["optimizer_first_step_wall_time_seconds"]),
        "steady_step_seconds": float(diag["optimizer_steady_step_wall_time_seconds"]),
        "optimizer_wall_seconds": float(diag["optimizer_wall_time_seconds"]),
    }


def _evaluate_disk_accuracy(
    solver: FunctionalSolver,
    completion: GlobalRelationCompletion,
    cond: Condition,
    disk_domain: GeometryDomain,
    lift: HarmonicDiskLift,
    test_coords: Array,
    bnd_coords: Array,
) -> dict[str, Any]:
    realized = completion.realize(
        solver.functions,
        state=None,
        context=ConditionEvaluationContext(cond, accepted_step=0),
    )
    if not realized.successful or realized.fields is None:
        raise RuntimeError(f"Global Relation realization failed: {realized.message}")
    u_completed = realized.fields["u"]
    test_batch = disk_domain.component().points({"x": test_coords})
    u_pred = jnp.asarray(u_completed(test_batch).data, dtype=jnp.float64).reshape((-1,))
    u_ref = _disk_u_exact(test_coords, lift)
    err = u_pred - u_ref

    bnd_batch = disk_domain.component().points({"x": bnd_coords})
    u_bnd_pred = jnp.asarray(u_completed(bnd_batch).data, dtype=jnp.float64).reshape(
        (-1,)
    )
    u_bnd_ref = _disk_u_exact(bnd_coords, lift)

    gr_residual = None
    gr_status = None
    gr_iterations = None
    if isinstance(realized.evidence, GlobalRelationEvidence):
        gr_residual = float(realized.evidence.residual_norm)
        gr_status = realized.evidence.status.name
        gr_iterations = int(realized.evidence.iterations)
    return {
        "interior_l2_error": float(jnp.sqrt(jnp.mean(err * err))),
        "interior_linf_error": float(jnp.max(jnp.abs(err))),
        "boundary_linf_error": float(jnp.max(jnp.abs(u_bnd_pred - u_bnd_ref))),
        "gr_residual_norm": gr_residual,
        "gr_status": gr_status,
        "gr_iterations": gr_iterations,
    }


@dataclass(frozen=True, slots=True)
class _DiskPureNeumannSetup:
    prepared: Any
    audit: Any
    offline_prep_s: float
    gr_cold_s: float
    gr_steady: DurationDistribution
    base_solver: FunctionalSolver
    completion: GlobalRelationCompletion
    cond: Condition
    disk_domain: GeometryDomain
    lift: HarmonicDiskLift
    bnd_coords: Array


def _prepare_disk_pure_neumann_setup(cfg: _ProfileConfig) -> _DiskPureNeumannSetup:
    kappa = math.sqrt(_DISK_SHIFT)
    lift = HarmonicDiskLift(center=(0.0, 0.0), radius=1.0, max_mode=2, gate_order=1)
    identity = EllipticGreenIdentity(2, shift=_DISK_SHIFT)
    partition = BoundaryPartition(
        prescribed={"boundary": (TraceComponent("neumann", 1, "dn_u"),)},
        unknown_encoded={"boundary": (TraceComponent("dirichlet", 0, "u"),)},
        patch_order=("boundary",),
    )
    test_basis = ModifiedHelmholtzRadialBasis((0.0, 0.0), 1.0, kappa, max_order=2)
    vol_quad = _disk_volume_quadrature(n_r=cfg.disk_vol_nr, n_theta=cfg.disk_vol_ntheta)
    bnd_quad = {"boundary": _disk_boundary_quadrature(n_theta=cfg.disk_bnd_ntheta)}
    plan = GlobalRelationPlan(
        green_identity=identity,
        partition=partition,
        test_basis=test_basis,
        lift=lift,
        volume_quadrature=vol_quad,
        boundary_quadrature=bnd_quad,
        rule="root",
        is_linear=False,
    )
    prepared, offline_prep_s = measure_synchronized(lambda: prepare_global_relation(plan))
    forcing_at_vol = _disk_forcing_exact(prepared.volume_coords, lift)

    def _q_nl(u: Array, coords: Array) -> Array:
        del coords
        return jnp.asarray(_DISK_CUBIC, dtype=jnp.float64) * (u * u * u) - forcing_at_vol

    def _u_exact(coords: Array) -> Array:
        return _disk_u_exact(coords, lift)

    def _dn_exact(coords: Array, normals: Array) -> Array:
        return _disk_dn_exact(coords, normals, lift)

    audit = prepared.audit_exact_solution(
        _u_exact, _q_nl, {"dn_u": _dn_exact}, z_exact=_DISK_Z_EXACT, tolerance=1e-10
    )

    dn_values = _dn_exact(bnd_quad["boundary"].coords, bnd_quad["boundary"].normals)
    v_zero = jnp.zeros((prepared.volume_coords.shape[0],), dtype=jnp.float64)
    gr_cfg = GlobalRelationSolverConfig(max_iterations=25, residual_tolerance=1e-12)
    jit_gr_solve = eqx.filter_jit(
        lambda v_vol: solve_global_relation(
            prepared, v_vol, _q_nl, {"dn_u": dn_values}, config=gr_cfg
        )
    )
    _, gr_cold_s, gr_steady = _measure_cold_and_steady(
        lambda: jit_gr_solve(v_zero), cfg.warm_repeats
    )

    disk_domain = GeometryDomain(
        Circle(center=(0.0, 0.0), radius=1.0).compile(), label="x"
    )
    base_model = phx.nn.models.MLP(
        in_size=2,
        out_size="scalar",
        hidden_sizes=(cfg.disk_hidden_width,),
        activation=jnp.tanh,
        rwf=False,
        key=jr.key(42),
    )
    functions = {"u": disk_domain.Model("x")(base_model)}
    completion = GlobalRelationCompletion(
        prepared,
        source_field="u",
        nonlinear_term=_q_nl,
        boundary_data={"dn_u": dn_values},
        solver_config=gr_cfg,
    )
    cond = _disk_field_condition(disk_domain, "bench-disk-pure-neumann")
    program = EnforcementProgram.build(
        functions=functions,
        specs=(EnforcementSpec(cond, realization=completion),),
    )
    f_field = disk_domain.Function("x")(lambda pt: _disk_forcing_exact(pt, lift))

    def _pde_residual(u: DomainFunction) -> DomainFunction:
        lap_u = phx.operators.differential.laplacian(u, var="x")
        return (
            -lap_u
            + jnp.asarray(_DISK_SHIFT, dtype=jnp.float64) * u
            + jnp.asarray(_DISK_CUBIC, dtype=jnp.float64) * (u * u * u)
            - f_field
        )

    colloc_coords = _disk_interior_grid(cfg.disk_colloc_nr, cfg.disk_colloc_ntheta)
    colloc_batch = disk_domain.component().points({"x": colloc_coords})
    source = fixed(from_samples(mean_over(disk_domain.component()), colloc_batch))
    pde_term = phx.terms.ResidualPenalty(
        phx.conditions.Residual("u", disk_domain.component(), _pde_residual),
        source,
        label="nonlinear_poisson",
    )
    base_solver = FunctionalSolver(
        functions=functions, terms=(pde_term,), enforcement=program
    )
    return _DiskPureNeumannSetup(
        prepared=prepared,
        audit=audit,
        offline_prep_s=offline_prep_s,
        gr_cold_s=gr_cold_s,
        gr_steady=gr_steady,
        base_solver=base_solver,
        completion=completion,
        cond=cond,
        disk_domain=disk_domain,
        lift=lift,
        bnd_coords=bnd_quad["boundary"].coords,
    )


def _run_disk_pipeline_stages(
    cfg: _ProfileConfig,
    setup: _DiskPureNeumannSetup,
    eval_key: Array,
    test_coords: Array,
) -> dict[str, Any]:
    base_solver = setup.base_solver
    dense_policy = JetFactoredLinearizationPolicy(storage="dense", sweep_mode="auto")
    elm_subspace = ParameterSubspace.from_leaf_paths(
        base_solver.functions, _output_layer_paths(base_solver.functions)
    )
    gn_elm = GaussNewton(
        linear_policy=LinearSolvePolicy(
            DenseSVD(),
            rank=RankPolicy(relative_cutoff=1e-5, require_full_rank=False),
        )
    )
    gn_full = GaussNewton(
        linear_policy=LinearSolvePolicy(
            DenseSVD(),
            rank=RankPolicy(relative_cutoff=1e-6, require_full_rank=False),
        )
    )
    stage1, s1_wall = measure_synchronized(
        lambda: base_solver.solve(
            num_iter=cfg.disk_elm_iters,
            optim=gn_elm,
            parameter_subspace=elm_subspace,
            residual_linearization_policy=dense_policy,
            training=FunctionalTrainingPlan(),
            seed=1,
            jit=True,
            keep_best=True,
            log_every=0,
            profile_adaptive=True,
        )
    )
    loss_s1 = float(stage1.loss(key=eval_key))
    stage2, s2_wall = measure_synchronized(
        lambda: stage1.solve(
            num_iter=cfg.disk_gn_iters,
            optim=gn_full,
            residual_linearization_policy=dense_policy,
            training=FunctionalTrainingPlan(),
            seed=2,
            jit=True,
            keep_best=True,
            log_every=0,
            profile_adaptive=True,
        )
    )
    loss_s2 = float(stage2.loss(key=eval_key))
    stage3, s3_wall = measure_synchronized(
        lambda: stage2.solve(
            num_iter=cfg.disk_ssb_iters,
            optim=SSBroyden(),
            training=FunctionalTrainingPlan(),
            seed=3,
            jit=True,
            keep_best=True,
            log_every=0,
            profile_adaptive=True,
        )
    )
    loss_s3 = float(stage3.loss(key=eval_key))
    pipeline_acc = _evaluate_disk_accuracy(
        stage3,
        setup.completion,
        setup.cond,
        setup.disk_domain,
        setup.lift,
        test_coords,
        setup.bnd_coords,
    )
    return {
        "stages": {
            "stage1_coupled_elm_gn": {
                "iterations": cfg.disk_elm_iters,
                "loss": loss_s1,
                "wall_seconds": s1_wall,
                **_solver_profile_timings(stage1),
            },
            "stage2_jet_factored_gn": {
                "iterations": cfg.disk_gn_iters,
                "loss": loss_s2,
                "wall_seconds": s2_wall,
                **_solver_profile_timings(stage2),
            },
            "stage3_ssbroyden_polish": {
                "iterations": cfg.disk_ssb_iters,
                "loss": loss_s3,
                "wall_seconds": s3_wall,
                **_solver_profile_timings(stage3),
            },
        },
        "final_loss": loss_s3,
        "total_wall_seconds": s1_wall + s2_wall + s3_wall,
        **pipeline_acc,
    }


def _run_disk_optimization_strategies(
    cfg: _ProfileConfig,
    setup: _DiskPureNeumannSetup,
    eval_key: Array,
    test_coords: Array,
) -> dict[str, Any]:
    base_solver = setup.base_solver
    pipeline_result = _run_disk_pipeline_stages(cfg, setup, eval_key, test_coords)

    adam_solver, adam_wall = measure_synchronized(
        lambda: base_solver.solve(
            num_iter=cfg.disk_adam_iters,
            optim=optax.adam(1e-2),
            training=FunctionalTrainingPlan(),
            seed=1,
            jit=True,
            keep_best=True,
            log_every=0,
            profile_adaptive=True,
        )
    )
    adam_acc = _evaluate_disk_accuracy(
        adam_solver,
        setup.completion,
        setup.cond,
        setup.disk_domain,
        setup.lift,
        test_coords,
        setup.bnd_coords,
    )

    lbfgs_solver, lbfgs_wall = measure_synchronized(
        lambda: base_solver.solve(
            num_iter=cfg.disk_lbfgs_iters,
            optim=optax.lbfgs(),
            training=FunctionalTrainingPlan(),
            seed=1,
            jit=True,
            keep_best=True,
            log_every=0,
            profile_adaptive=True,
        )
    )
    lbfgs_acc = _evaluate_disk_accuracy(
        lbfgs_solver,
        setup.completion,
        setup.cond,
        setup.disk_domain,
        setup.lift,
        test_coords,
        setup.bnd_coords,
    )
    return {
        "elm_jet_gn_ssbroyden": pipeline_result,
        "optax_adam": {
            "iterations": cfg.disk_adam_iters,
            "final_loss": float(adam_solver.loss(key=eval_key)),
            "total_wall_seconds": adam_wall,
            **_solver_profile_timings(adam_solver),
            **adam_acc,
        },
        "optax_lbfgs": {
            "iterations": cfg.disk_lbfgs_iters,
            "final_loss": float(lbfgs_solver.loss(key=eval_key)),
            "total_wall_seconds": lbfgs_wall,
            **_solver_profile_timings(lbfgs_solver),
            **lbfgs_acc,
        },
    }


def _run_disk_pure_neumann_ablation(cfg: _ProfileConfig) -> dict[str, Any]:
    setup = _prepare_disk_pure_neumann_setup(cfg)
    eval_key = jr.key(0)
    loss_init = float(setup.base_solver.loss(key=eval_key))
    test_coords = _disk_interior_grid(14, 28)
    ablation = _run_disk_optimization_strategies(cfg, setup, eval_key, test_coords)
    return {
        "num_unknowns": setup.prepared.num_unknowns,
        "num_tests": setup.prepared.num_tests,
        "linear_kernel_dim": setup.prepared.linear_kernel_dim,
        "cond_K": _json_float(setup.prepared.cond_K),
        "gr_audit_certified": bool(setup.audit.certified),
        "gr_audit_residual": float(setup.audit.residual_norm),
        "gr_audit_z_error": float(setup.audit.z_error),
        "gr_kernel_timing": _timing_record(
            offline_prep_seconds=setup.offline_prep_s,
            cold_compile_seconds=setup.gr_cold_s,
            steady=setup.gr_steady,
        ),
        "initial_loss": loss_init,
        "optimization_ablation": ablation,
    }


def _run_disk_partial_arc_mixed_bc(cfg: _ProfileConfig) -> dict[str, Any]:
    alpha = math.pi / 3.0
    m = 3
    m_aux = 10
    n_arc_d = cfg.arc_nd
    n_arc_n = cfg.arc_nn

    th_d, w_d = _gl_interval(-alpha, alpha, n_arc_d)
    leg_d = np.polynomial.legendre.legvander(th_d / alpha, m_aux - 1).astype(np.float64)
    coords_d = np.stack((np.cos(th_d), np.sin(th_d)), axis=-1)
    patch_d = BoundaryPatchQuadrature(coords_d, coords_d, w_d, aux_bases={"dn_u": leg_d})
    patch_n = _disk_arc_quadrature(alpha, 2.0 * math.pi - alpha, n_arc_n)

    r_q, wr_q = _gl_interval(0.0, 1.0, cfg.arc_nr)
    th_n, w_n = _gl_interval(alpha, 2.0 * math.pi - alpha, n_arc_n)
    th_all = np.concatenate((th_d, th_n))
    wth_all = np.concatenate((w_d, w_n))
    rr, tt = np.meshgrid(r_q, th_all, indexing="ij")
    vol_coords = np.stack((rr * np.cos(tt), rr * np.sin(tt)), axis=-1).reshape((-1, 2))
    vol_weights = ((r_q * wr_q)[:, None] * wth_all[None, :]).reshape((-1,))
    vol_q = VolumeQuadrature(vol_coords, vol_weights)

    identity = EllipticGreenIdentity(2, shift=0.0)
    partition = BoundaryPartition(
        prescribed={
            "dirichlet_arc": (TraceComponent("dirichlet", 0, "u"),),
            "neumann_arc": (TraceComponent("neumann", 1, "dn_u"),),
        },
        unknown_encoded={"neumann_arc": (TraceComponent("dirichlet", 0, "u"),)},
        unknown_auxiliary={"dirichlet_arc": (TraceComponent("neumann", 1, "dn_u"),)},
        patch_order=("dirichlet_arc", "neumann_arc"),
    )
    basis = ModifiedHelmholtzRadialBasis((0.0, 0.0), 1.0, 0.0, max_order=8)
    lift = _DiskPartialArcLift(alpha, num_unknowns=m)
    plan = GlobalRelationPlan(
        green_identity=identity,
        partition=partition,
        test_basis=basis,
        lift=lift,
        volume_quadrature=vol_q,
        boundary_quadrature={"dirichlet_arc": patch_d, "neumann_arc": patch_n},
        rule="projected",
        is_linear=False,
    )
    prepared, offline_prep_s = measure_synchronized(lambda: prepare_global_relation(plan))
    annihilator_defect = float(
        np.linalg.norm(np.asarray(prepared.T @ prepared.B_prime, dtype=np.float64))
    )

    z_exact = jnp.asarray([0.6, -0.35, 0.25], dtype=jnp.float64)

    def _g_dirichlet(xy: Array) -> Array:
        return (
            jnp.asarray(0.5, dtype=jnp.float64)
            + jnp.asarray(0.3, dtype=jnp.float64) * xy[..., 0]
            - jnp.asarray(0.2, dtype=jnp.float64) * xy[..., 1]
        )

    def _u_exact_pt(pt: Array) -> Array:
        return (
            _g_dirichlet(pt)
            + jnp.dot(lift.basis(pt), z_exact)
            + jnp.asarray(0.15, dtype=jnp.float64) * lift.gate(pt)
        )

    def _u_exact(xy: Array) -> Array:
        return (
            _g_dirichlet(xy)
            + lift.basis(xy) @ z_exact
            + jnp.asarray(0.15, dtype=jnp.float64) * lift.gate(xy)
        )

    @jax.jit
    def _lap_u_exact(xy: Array) -> Array:
        def _lap_pt(pt: Array) -> Array:
            return jnp.trace(jax.jacfwd(jax.jacfwd(_u_exact_pt))(pt))

        return jax.vmap(_lap_pt)(xy)

    @jax.jit
    def _dn_neumann(xy: Array, normals: Array) -> Array:
        grads = jax.vmap(jax.grad(_u_exact_pt))(xy)
        return jnp.sum(grads * normals, axis=-1)

    forcing_vol = -_lap_u_exact(prepared.volume_coords) + jnp.asarray(
        0.2, dtype=jnp.float64
    ) * (_u_exact(prepared.volume_coords) ** 2)

    def _q_nl(u: Array, xy: Array) -> Array:
        del xy
        return jnp.asarray(0.2, dtype=jnp.float64) * (u * u) - forcing_vol

    bd: dict[str, Any] = {
        "dirichlet_fn": _g_dirichlet,
        "neumann_arc": {"dn_u": _dn_neumann},
    }
    audit = prepared.audit_exact_solution(
        _u_exact, _q_nl, bd, z_exact=z_exact, tolerance=1e-7
    )

    v_exact = jnp.full((prepared.volume_coords.shape[0],), 0.15, dtype=jnp.float64)
    bd_eval = {
        "dirichlet_fn": _g_dirichlet,
        "neumann_arc": {"dn_u": _dn_neumann(patch_n.coords, patch_n.normals)},
    }
    jit_solve = eqx.filter_jit(
        lambda v_vol: solve_global_relation(prepared, v_vol, _q_nl, bd_eval)
    )
    sol, cold_s, steady = _measure_cold_and_steady(
        lambda: jit_solve(v_exact), cfg.warm_repeats
    )

    probe = _disk_interior_grid(12, 24)
    u_recovered = lift.evaluate(
        probe, sol.z, {"dirichlet_fn": _g_dirichlet}
    ) + jnp.asarray(0.15, dtype=jnp.float64) * lift.gate(probe)
    field_err = u_recovered - _u_exact(probe)
    return {
        "alpha_radians": alpha,
        "num_unknowns": prepared.num_unknowns,
        "num_aux": prepared.num_aux,
        "num_reduced": prepared.num_reduced,
        "cond_K": _json_float(prepared.cond_K),
        "annihilator_defect": annihilator_defect,
        "gr_audit_certified": bool(audit.certified),
        "gr_audit_residual": float(audit.residual_norm),
        "gr_audit_z_error": float(audit.z_error),
        "contraction_rate": _json_float(float(sol.evidence.contraction_rate)),
        "field_l2_error": float(jnp.sqrt(jnp.mean(field_err * field_err))),
        "field_linf_error": float(jnp.max(jnp.abs(field_err))),
        "timing": _timing_record(
            offline_prep_seconds=offline_prep_s,
            cold_compile_seconds=cold_s,
            steady=steady,
        ),
    }


def _benchmark_stationary_2d_disk(cfg: _ProfileConfig) -> dict[str, Any]:
    return {
        "pure_neumann_disk": _run_disk_pure_neumann_ablation(cfg),
        "partial_arc_mixed_bc": _run_disk_partial_arc_mixed_bc(cfg),
    }


# ---------------------------------------------------------------------------
# Benchmark 2: Oscillatory 2D Square (nu = 32, 64)
# ---------------------------------------------------------------------------


def _stable_cosh_ratio(nu: float, y: np.ndarray) -> np.ndarray:
    alpha = nu * math.pi
    return (np.exp(alpha * (y - 1.0)) + np.exp(-alpha * (y + 1.0))) / (
        1.0 + math.exp(-2.0 * alpha)
    )


def _exact_oscillatory_2d_integral(nu: int) -> float:
    """Closed-form ``∫_{[0,1]^2} sin(νπx)[cosh(νπy)/cosh(νπ)][e^x cos(2y) + x³ y²] dx dy``."""
    alpha = nu * math.pi
    sign = -1.0 if nu % 2 else 1.0
    ix1 = alpha * (1.0 - sign * math.e) / (1.0 + alpha * alpha)
    iy1 = (alpha * math.tanh(alpha) * math.cos(2.0) + 2.0 * math.sin(2.0)) / (
        alpha * alpha + 4.0
    )
    ix2 = sign * (6.0 / (alpha**3) - 1.0 / alpha)
    iy2 = math.tanh(alpha) * (1.0 / alpha + 2.0 / (alpha**3)) - 2.0 / (alpha * alpha)
    return ix1 * iy1 + ix2 * iy2


def _exact_unit_oscillatory_integral(nu: int) -> float:
    """Closed-form ``∫_{[0,1]^2} sin(νπx) cos(2y) [e^x cos(2y) + x³ y²] dx dy``."""
    alpha = nu * math.pi
    sign = -1.0 if nu % 2 else 1.0
    ix1 = alpha * (1.0 - sign * math.e) / (1.0 + alpha * alpha)
    iy1 = 0.5 + 0.125 * math.sin(4.0)
    ix2 = sign * (6.0 / (alpha**3) - 1.0 / alpha)
    iy2 = (math.sin(2.0) / 2.0) + (math.cos(2.0) / 2.0) - (math.sin(2.0) / 4.0)
    return ix1 * iy1 + ix2 * iy2


def _benchmark_oscillatory_single_mode(
    nu: int,
    grid_n: int,
    axis_x: InterpolatoryAxisSpec,
    axis_y: InterpolatoryAxisSpec,
    repeats: int,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    plan_pair = InterpolatoryMomentPlan.from_separable_factors(
        (axis_x, axis_y),
        (
            lambda x: np.stack(
                (np.sin(nu * math.pi * x), np.sin(nu * math.pi * x)), axis=0
            ),
            lambda y: np.stack(
                (_stable_cosh_ratio(float(nu), y), np.cos(2.0 * y)), axis=0
            ),
        ),
        num_tests=2,
    )
    prep_pair, pair_prep_s = measure_synchronized(
        lambda: prepare_interpolatory_moments(plan_pair)
    )
    coords = prep_pair.coordinates()
    xg = coords[:, 0].reshape((grid_n, grid_n))
    yg = coords[:, 1].reshape((grid_n, grid_n))
    q_grid = jnp.exp(xg) * jnp.cos(2.0 * yg) + (xg**3) * (yg**2)

    jit_pair = eqx.filter_jit(prep_pair.moments)
    computed_pair, pair_cold_s, pair_steady = _measure_cold_and_steady(
        lambda: jit_pair(q_grid), repeats
    )
    exact_harmonic = _exact_oscillatory_2d_integral(nu)
    exact_unit = _exact_unit_oscillatory_integral(nu)
    interp_harmonic_err = abs(float(computed_pair[0]) - exact_harmonic)
    interp_unit_err = abs(float(computed_pair[1]) - exact_unit)

    gl_x, gl_wx = _gl_interval(0.0, 1.0, grid_n)
    xx, yy = np.meshgrid(gl_x, gl_x, indexing="ij")
    w2d = gl_wx[:, None] * gl_wx[None, :]
    q_host = np.exp(xx) * np.cos(2.0 * yy) + (xx**3) * (yy**2)
    direct_harmonic = float(
        np.sum(
            w2d * np.sin(nu * math.pi * xx) * _stable_cosh_ratio(float(nu), yy) * q_host
        )
    )
    direct_unit = float(
        np.sum(w2d * np.sin(nu * math.pi * xx) * np.cos(2.0 * yy) * q_host)
    )
    gl_harmonic_err = abs(direct_harmonic - exact_harmonic)
    gl_unit_err = abs(direct_unit - exact_unit)
    record = {
        "harmonic_boundary_peaked": {
            "exact_integral": exact_harmonic,
            "standard_gl_abs_error": gl_harmonic_err,
            "standard_gl_rel_error": gl_harmonic_err / abs(exact_harmonic),
            "interpolatory_abs_error": interp_harmonic_err,
            "interpolatory_rel_error": interp_harmonic_err / abs(exact_harmonic),
            "error_reduction_factor": gl_harmonic_err / max(interp_harmonic_err, 1e-16),
        },
        "unit_amplitude_sin_cos": {
            "exact_integral": exact_unit,
            "standard_gl_abs_error": gl_unit_err,
            "standard_gl_rel_error": gl_unit_err / abs(exact_unit),
            "interpolatory_abs_error": interp_unit_err,
            "interpolatory_rel_error": interp_unit_err / abs(exact_unit),
            "error_reduction_factor": gl_unit_err / max(interp_unit_err, 1e-16),
        },
        "timing": _timing_record(
            offline_prep_seconds=pair_prep_s,
            cold_compile_seconds=pair_cold_s,
            steady=pair_steady,
        ),
    }
    return record, xx, yy, w2d


def _oscillatory_square_boundary_quad(
    bnd_order: int, sub: int
) -> dict[str, BoundaryPatchQuadrature]:
    ref_t, ref_w = np.polynomial.legendre.leggauss(bnd_order)
    edges_s: list[np.ndarray] = []
    edges_w: list[np.ndarray] = []
    for k in range(sub):
        ak = k / sub
        bk = (k + 1) / sub
        edges_s.append(0.5 * (bk - ak) * ref_t + 0.5 * (ak + bk))
        edges_w.append(0.5 * (bk - ak) * ref_w)
    sb = np.concatenate(edges_s).astype(np.float64)
    wb = np.concatenate(edges_w).astype(np.float64)
    zeros = np.zeros_like(sb)
    ones = np.ones_like(sb)
    return {
        "west": BoundaryPatchQuadrature(
            np.stack((zeros, sb), axis=-1), np.stack((-ones, zeros), axis=-1), wb
        ),
        "east": BoundaryPatchQuadrature(
            np.stack((ones, sb), axis=-1), np.stack((ones, zeros), axis=-1), wb
        ),
        "south": BoundaryPatchQuadrature(
            np.stack((sb, zeros), axis=-1), np.stack((zeros, -ones), axis=-1), wb
        ),
        "north": BoundaryPatchQuadrature(
            np.stack((sb, ones), axis=-1), np.stack((zeros, ones), axis=-1), wb
        ),
    }


def _benchmark_oscillatory_full_basis(
    nu: int,
    bnd_order: int,
    sub: int,
    axis_x: InterpolatoryAxisSpec,
    axis_y: InterpolatoryAxisSpec,
    xx: np.ndarray,
    yy: np.ndarray,
    w2d: np.ndarray,
    repeats: int,
) -> tuple[SeparatedHarmonicTestBasis, Any, Any, dict[str, Any]]:
    basis = SeparatedHarmonicTestBasis((0.0, 1.0), (0.0, 1.0), max_frequency=nu)
    factors = basis.separable_factors()

    def _fx_all(x_np: np.ndarray) -> np.ndarray:
        x_j = jnp.asarray(x_np, dtype=jnp.float64)
        return np.stack(
            [np.asarray(fx(x_j), dtype=np.float64) for fx, _ in factors], axis=0
        )

    def _fy_all(y_np: np.ndarray) -> np.ndarray:
        y_j = jnp.asarray(y_np, dtype=jnp.float64)
        return np.stack(
            [np.asarray(fy(y_j), dtype=np.float64) for _, fy in factors], axis=0
        )

    interp_all, full_moment_prep_s = measure_synchronized(
        lambda: prepare_interpolatory_moments(
            InterpolatoryMomentPlan.from_separable_factors(
                (axis_x, axis_y), (_fx_all, _fy_all), num_tests=basis.rank
            )
        )
    )
    bnd_quad = _oscillatory_square_boundary_quad(bnd_order, sub)
    identity = EllipticGreenIdentity(2, shift=0.0)
    partition = BoundaryPartition(
        prescribed={
            edge: (
                TraceComponent("dirichlet", 0, "u"),
                TraceComponent("neumann", 1, "dn_u"),
            )
            for edge in ("west", "east", "south", "north")
        },
        patch_order=("west", "east", "south", "north"),
    )
    lift = TransfiniteCoonsLift(x_bounds=(0.0, 1.0), y_bounds=(0.0, 1.0))

    def _u_osc(xy: Array) -> Array:
        x_v, y_v = xy[..., 0], xy[..., 1]
        return jnp.exp(0.6 * x_v) * jnp.cos(2.0 * y_v) + 0.5 * (x_v * x_v) * (y_v * y_v)

    def _dn_osc(xy: Array, normals: Array) -> Array:
        x_v, y_v = xy[..., 0], xy[..., 1]
        du_dx = 0.6 * jnp.exp(0.6 * x_v) * jnp.cos(2.0 * y_v) + x_v * (y_v * y_v)
        du_dy = -2.0 * jnp.exp(0.6 * x_v) * jnp.sin(2.0 * y_v) + (x_v * x_v) * y_v
        return normals[..., 0] * du_dx + normals[..., 1] * du_dy

    def _q_poisson(u: Array, xy: Array) -> Array:
        del u
        x_v, y_v = xy[..., 0], xy[..., 1]
        return (
            (0.36 - 4.0) * jnp.exp(0.6 * x_v) * jnp.cos(2.0 * y_v) + y_v * y_v + x_v * x_v
        )

    corner_report = lift.audit_corner_compatibility({"dirichlet_fn": _u_osc})
    prep_gr_interp, gr_prep_s = measure_synchronized(
        lambda: prepare_global_relation(
            GlobalRelationPlan(
                green_identity=identity,
                partition=partition,
                test_basis=basis,
                lift=lift,
                volume_quadrature=interp_all,
                boundary_quadrature=bnd_quad,
                rule="root",
                is_linear=True,
            )
        )
    )
    audit_interp = prep_gr_interp.audit_exact_solution(
        _u_osc, _q_poisson, {"dirichlet_fn": _u_osc, "dn_u": _dn_osc}, tolerance=1e-10
    )

    gl_vol_quad = VolumeQuadrature(
        np.stack((xx.ravel(), yy.ravel()), axis=-1), w2d.ravel()
    )
    prep_gr_gl = prepare_global_relation(
        GlobalRelationPlan(
            green_identity=identity,
            partition=partition,
            test_basis=basis,
            lift=lift,
            volume_quadrature=gl_vol_quad,
            boundary_quadrature=bnd_quad,
            rule="root",
            is_linear=True,
        )
    )
    audit_gl = prep_gr_gl.audit_exact_solution(
        _u_osc, _q_poisson, {"dirichlet_fn": _u_osc, "dn_u": _dn_osc}, tolerance=1e-10
    )

    q_flat = _q_poisson(
        jnp.zeros((prep_gr_interp.volume_coords.shape[0],), dtype=jnp.float64),
        prep_gr_interp.volume_coords,
    )
    jit_all_moments = eqx.filter_jit(prep_gr_interp.reduced_volume_moments)
    _, full_cold_s, full_steady = _measure_cold_and_steady(
        lambda: jit_all_moments(q_flat), repeats
    )
    full_record = {
        "standard_gl_gr_residual": float(audit_gl.residual_norm),
        "interpolatory_gr_residual": float(audit_interp.residual_norm),
        "interpolatory_gr_certified": bool(audit_interp.certified),
        "offline_moment_prep_seconds": full_moment_prep_s,
        "offline_gr_prep_seconds": gr_prep_s,
        "timing": _timing_record(
            offline_prep_seconds=full_moment_prep_s + gr_prep_s,
            cold_compile_seconds=full_cold_s,
            steady=full_steady,
        ),
    }
    return basis, interp_all, corner_report, full_record


def _run_oscillatory_square_frequency(
    nu: int,
    grid_n: int,
    bnd_order: int,
    repeats: int,
) -> dict[str, Any]:
    base_axis = InterpolatoryAxisSpec(
        0.0, 1.0, grid_n, node_rule="gauss-legendre", fine_quadrature_order=32
    )
    sub = base_axis.auto_fine_subintervals(float(nu))
    axis_x = InterpolatoryAxisSpec(
        0.0,
        1.0,
        grid_n,
        node_rule="gauss-legendre",
        fine_subintervals=sub,
        fine_quadrature_order=32,
    )
    axis_y = InterpolatoryAxisSpec(
        0.0,
        1.0,
        grid_n,
        node_rule="gauss-legendre",
        fine_subintervals=sub,
        fine_quadrature_order=32,
    )
    single_mode_record, xx, yy, w2d = _benchmark_oscillatory_single_mode(
        nu, grid_n, axis_x, axis_y, repeats
    )
    basis, interp_all, corner_report, full_basis_record = (
        _benchmark_oscillatory_full_basis(
            nu, bnd_order, sub, axis_x, axis_y, xx, yy, w2d, repeats
        )
    )
    return {
        "nu": nu,
        "grid_shape": [grid_n, grid_n],
        "num_tests": basis.rank,
        "fine_subintervals": sub,
        "fine_points_per_axis": list(interp_all.audit.fine_points_per_axis),
        "fine_convergence_defect": float(interp_all.audit.fine_convergence_defect),
        "max_lebesgue_estimate": float(interp_all.audit.max_lebesgue_estimate),
        "corner_compatible": bool(corner_report.compatible),
        "single_mode_aliasing": single_mode_record,
        "full_basis_global_relation": full_basis_record,
    }


def _benchmark_oscillatory_2d_square(cfg: _ProfileConfig) -> dict[str, Any]:
    return {
        f"nu_{nu}": _run_oscillatory_square_frequency(
            nu, cfg.osc_grid_n, cfg.osc_bnd_order, cfg.warm_repeats
        )
        for nu in cfg.osc_frequencies
    }


# ---------------------------------------------------------------------------
# Benchmark 3: 3D Ball Pure Neumann & Shifted Modified Helmholtz
# ---------------------------------------------------------------------------


def _run_3d_ball_case(
    *,
    kappa: float,
    max_degree: int,
    vol_q: VolumeQuadrature,
    bnd_q: BoundaryPatchQuadrature,
    is_linear: bool,
    repeats: int,
) -> dict[str, Any]:
    lift = HarmonicBallLift(
        center=(0.0, 0.0, 0.0), radius=1.0, max_degree=max_degree, gate_order=1
    )
    m = lift.num_unknowns
    partition = BoundaryPartition(
        prescribed={"boundary": (TraceComponent("neumann", 1, "dn_u"),)},
        unknown_encoded={"boundary": (TraceComponent("dirichlet", 0, "u"),)},
        patch_order=("boundary",),
    )
    basis = ModifiedHelmholtzRadialBasis(
        (0.0, 0.0, 0.0), 1.0, kappa, max_order=max_degree
    )
    plan = GlobalRelationPlan(
        green_identity=EllipticGreenIdentity(3, shift=kappa * kappa),
        partition=partition,
        test_basis=basis,
        lift=lift,
        volume_quadrature=vol_q,
        boundary_quadrature={"boundary": bnd_q},
        rule="root",
        is_linear=is_linear,
    )
    prepared, offline_prep_s = measure_synchronized(lambda: prepare_global_relation(plan))

    rng = np.random.default_rng(300 + max_degree)
    z_exact_np = rng.uniform(-0.4, 0.5, size=(m,)).astype(np.float64)
    z_exact_np[0] = 1.1
    z_exact = jnp.asarray(z_exact_np, dtype=jnp.float64)

    def _u_exact(xyz: Array) -> Array:
        r2 = jnp.sum(xyz * xyz, axis=-1)
        return lift.basis(xyz) @ z_exact + jnp.asarray(0.2, dtype=jnp.float64) * (
            jnp.asarray(1.0, dtype=jnp.float64) - r2
        )

    def _dn_exact(xyz: Array, normals: Array) -> Array:
        def _u_pt(pt: Array) -> Array:
            return jnp.dot(lift.basis(pt), z_exact) + jnp.asarray(
                0.2, dtype=jnp.float64
            ) * (jnp.asarray(1.0, dtype=jnp.float64) - jnp.sum(pt * pt))

        grads = jax.vmap(jax.grad(_u_pt))(xyz)
        return jnp.sum(grads * normals, axis=-1)

    u_ex_vol = _u_exact(prepared.volume_coords)
    # -Delta(0.2 (1 - r^2)) = 1.2 in 3D
    if is_linear:
        forcing_vol = (
            jnp.asarray(1.2, dtype=jnp.float64)
            + jnp.asarray(kappa * kappa, dtype=jnp.float64) * u_ex_vol
        )

        def _q_term(u: Array, xyz: Array) -> Array:
            del u, xyz
            return -forcing_vol
    else:
        forcing_vol = (
            jnp.asarray(1.2, dtype=jnp.float64)
            + jnp.asarray(kappa * kappa, dtype=jnp.float64) * u_ex_vol
            + u_ex_vol
            + u_ex_vol * u_ex_vol * u_ex_vol
        )

        def _q_term(u: Array, xyz: Array) -> Array:
            del xyz
            return u + u * u * u - forcing_vol

    audit = prepared.audit_exact_solution(
        _u_exact, _q_term, {"dn_u": _dn_exact}, z_exact=z_exact, tolerance=1e-10
    )

    dn_vals = _dn_exact(bnd_q.coords, bnd_q.normals)
    v_exact = jnp.full((prepared.volume_coords.shape[0],), 0.2, dtype=jnp.float64)
    jit_solve = eqx.filter_jit(
        lambda v_vol: solve_global_relation(prepared, v_vol, _q_term, {"dn_u": dn_vals})
    )
    sol, cold_s, steady = _measure_cold_and_steady(lambda: jit_solve(v_exact), repeats)

    probe_rng = np.random.default_rng(311)
    dirs = probe_rng.normal(size=(128, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    radii = (probe_rng.uniform(0.02, 0.95, size=(128, 1))) ** (1.0 / 3.0)
    probe = jnp.asarray(dirs * radii, dtype=jnp.float64)
    u_rec = lift.evaluate(probe, sol.z, {}) + jnp.asarray(
        0.2, dtype=jnp.float64
    ) * lift.gate(probe)
    err = u_rec - _u_exact(probe)
    return {
        "kappa": kappa,
        "max_degree": max_degree,
        "num_unknowns": m,
        "is_linear": is_linear,
        "linear_kernel_dim": prepared.linear_kernel_dim,
        "cond_K": _json_float(prepared.cond_K),
        "sigma_min_K": float(prepared.sigma_min_K),
        "defining_jacobian_cond": _json_float(float(sol.evidence.condition_number)),
        "iterations": int(sol.evidence.iterations),
        "gr_audit_certified": bool(audit.certified),
        "gr_audit_residual": float(audit.residual_norm),
        "z_recovery_error": float(jnp.linalg.norm(sol.z - z_exact)),
        "field_l2_error": float(jnp.sqrt(jnp.mean(err * err))),
        "field_linf_error": float(jnp.max(jnp.abs(err))),
        "timing": _timing_record(
            offline_prep_seconds=offline_prep_s,
            cold_compile_seconds=cold_s,
            steady=steady,
        ),
    }


def _benchmark_3d_ball_elliptic(cfg: _ProfileConfig) -> dict[str, Any]:
    vol_q = _ball_volume_quadrature(cfg.ball_vol_nr, cfg.ball_vol_nmu, cfg.ball_vol_nphi)
    bnd_q = _ball_boundary_quadrature(cfg.ball_bnd_nmu, cfg.ball_bnd_nphi)
    return {
        "pure_neumann_nonlinear_kappa_0": _run_3d_ball_case(
            kappa=0.0,
            max_degree=cfg.ball_max_degree,
            vol_q=vol_q,
            bnd_q=bnd_q,
            is_linear=False,
            repeats=cfg.warm_repeats,
        ),
        "shifted_helmholtz_linear_kappa_1_5": _run_3d_ball_case(
            kappa=1.5,
            max_degree=cfg.ball_max_degree,
            vol_q=vol_q,
            bnd_q=bnd_q,
            is_linear=True,
            repeats=cfg.warm_repeats,
        ),
        "shifted_helmholtz_nonlinear_kappa_1_5": _run_3d_ball_case(
            kappa=1.5,
            max_degree=cfg.ball_max_degree,
            vol_q=vol_q,
            bnd_q=bnd_q,
            is_linear=False,
            repeats=cfg.warm_repeats,
        ),
    }


# ---------------------------------------------------------------------------
# Benchmark 4: Evolution (Implicit Stage & Space-Time Multi-Window)
# ---------------------------------------------------------------------------


def _run_disk_heat_implicit_stage(
    theta_shift: float, cfg: _ProfileConfig
) -> dict[str, Any]:
    dt = 0.2
    spatial_id = EllipticGreenIdentity(2, shift=0.0)
    partition = BoundaryPartition(
        prescribed={"boundary": (TraceComponent("neumann", 1, "dn_u"),)},
        unknown_encoded={"boundary": (TraceComponent("dirichlet", 0, "u"),)},
        patch_order=("boundary",),
    )
    lift = HarmonicDiskLift(center=(0.0, 0.0), radius=1.0, max_mode=2, gate_order=1)
    vol_q = _disk_volume_quadrature(n_r=cfg.stage_disk_nr, n_theta=cfg.stage_disk_ntheta)
    bnd_q = {"boundary": _disk_boundary_quadrature(n_theta=cfg.stage_disk_ntheta + 6)}

    def _basis_factory(total_shift: float | complex) -> ModifiedHelmholtzRadialBasis:
        shift_val = float(np.real(total_shift))
        return ModifiedHelmholtzRadialBasis(
            (0.0, 0.0), 1.0, math.sqrt(max(0.0, shift_val)), max_order=2
        )

    prepared, offline_prep_s = measure_synchronized(
        lambda: prepare_stage_global_relation(
            spatial_id,
            partition,
            _basis_factory,
            lift,
            vol_q,
            bnd_q,
            dt=dt,
            theta_shift=theta_shift,
            rule="root",
            is_linear=True,
        )
    )
    z_exact = jnp.asarray([0.8, 0.3, -0.25, 0.15, -0.1], dtype=jnp.float64)

    def _u_exact(xy: Array) -> Array:
        r2 = jnp.sum(xy * xy, axis=-1)
        return lift.basis(xy) @ z_exact + jnp.asarray(0.25, dtype=jnp.float64) * (
            jnp.asarray(1.0, dtype=jnp.float64) - r2
        )

    def _dn_exact(xy: Array, normals: Array) -> Array:
        dn_h = lift.basis_traces(xy, normals, ("neumann",))["neumann"] @ z_exact
        return dn_h - jnp.asarray(0.5, dtype=jnp.float64)

    # -Delta(0.25 (1 - r^2)) = 1.0 in 2D
    f_stage = jnp.asarray(1.0, dtype=jnp.float64) + _u_exact(prepared.volume_coords) / dt

    def _q_stage(u: Array, xy: Array) -> Array:
        del u, xy
        return -f_stage

    audit = prepared.audit_exact_solution(
        _u_exact, _q_stage, {"dn_u": _dn_exact}, z_exact=z_exact, tolerance=1e-10
    )
    dn_vals = _dn_exact(bnd_q["boundary"].coords, bnd_q["boundary"].normals)
    v_exact = jnp.full((prepared.volume_coords.shape[0],), 0.25, dtype=jnp.float64)
    jit_solve = eqx.filter_jit(
        lambda v_vol: solve_global_relation(prepared, v_vol, _q_stage, {"dn_u": dn_vals})
    )
    sol, cold_s, steady = _measure_cold_and_steady(
        lambda: jit_solve(v_exact), cfg.warm_repeats
    )
    return {
        "theta_shift": theta_shift,
        "dt": dt,
        "cond_K_star": _json_float(prepared.cond_K_star),
        "iterations": int(sol.evidence.iterations),
        "gr_audit_certified": bool(audit.certified),
        "gr_audit_residual": float(audit.residual_norm),
        "z_recovery_error": float(jnp.linalg.norm(sol.z - z_exact)),
        "timing": _timing_record(
            offline_prep_seconds=offline_prep_s,
            cold_compile_seconds=cold_s,
            steady=steady,
        ),
    }


def _run_kdv_implicit_stage(theta_shift: float, cfg: _ProfileConfig) -> dict[str, Any]:
    dt = 0.25
    vol_x, vol_w = _gl_interval(0.0, 1.0, cfg.stage_kdv_vol_n)
    vol_q = VolumeQuadrature(vol_x[:, None], vol_w)
    kdv_id = OrderR1DGreenIdentity(
        (0.0, 0.0, 0.0, 1.0),
        shift=0.0,
        conservative_flux=lambda u: jnp.asarray(3.0, dtype=jnp.float64) * u * u,
        flux_id="bench-kdv-3u2",
    )
    partition = BoundaryPartition(
        prescribed={
            "left": (TraceComponent("dirichlet", 0, "u"),),
            "right": (
                TraceComponent("derivative", 1, "d1_u"),
                TraceComponent("derivative", 2, "d2_u"),
            ),
        },
        unknown_encoded={"right": (TraceComponent("dirichlet", 0, "u"),)},
        unknown_auxiliary={
            "left": (
                TraceComponent("derivative", 1, "d1_u"),
                TraceComponent("derivative", 2, "d2_u"),
            )
        },
        patch_order=("left", "right"),
    )
    lift = EndpointHermiteLift(
        0.0, 1.0, order=3, left_order=1, right_order=2, unknown_jets=(("right", 0),)
    )
    bnd_q = {
        "left": BoundaryPatchQuadrature(
            np.asarray([[0.0]], dtype=np.float64),
            np.asarray([[-1.0]], dtype=np.float64),
            np.asarray([1.0], dtype=np.float64),
            aux_bases={
                "d1_u": np.ones((1, 1), dtype=np.float64),
                "d2_u": np.ones((1, 1), dtype=np.float64),
            },
        ),
        "right": BoundaryPatchQuadrature(
            np.asarray([[1.0]], dtype=np.float64),
            np.asarray([[1.0]], dtype=np.float64),
            np.asarray([1.0], dtype=np.float64),
        ),
    }

    def _basis_factory(total_shift: float | complex) -> DispersionExponentialTestBasis:
        return DispersionExponentialTestBasis(
            (0.0, 1.0), (0.0, 0.0, 0.0, 1.0), shift=total_shift
        )

    prepared, offline_prep_s = measure_synchronized(
        lambda: prepare_stage_global_relation(
            kdv_id,
            partition,
            _basis_factory,
            lift,
            vol_q,
            bnd_q,
            dt=dt,
            theta_shift=theta_shift,
            rule="root",
            is_linear=False,
        )
    )

    def _u_exact(x: Array) -> Array:
        xv = x[..., 0]
        return 0.25 * (1.0 + 0.5 * xv + 0.3 * xv**2 - 0.2 * xv**3 + 0.1 * xv**4)

    def _u_x(x: Array) -> Array:
        xv = x[..., 0]
        return 0.25 * (0.5 + 0.6 * xv - 0.6 * xv**2 + 0.4 * xv**3)

    def _u_xx(x: Array) -> Array:
        xv = x[..., 0]
        return 0.25 * (0.6 - 1.2 * xv + 1.2 * xv**2)

    def _u_xxx(x: Array) -> Array:
        xv = x[..., 0]
        return 0.25 * (-1.2 + 2.4 * xv)

    f_stage = (
        _u_xxx(prepared.volume_coords)
        + _u_exact(prepared.volume_coords) / dt
        + 6.0 * _u_exact(prepared.volume_coords) * _u_x(prepared.volume_coords)
    )

    def _q_stage(u: Array, x: Array) -> Array:
        del u, x
        return -f_stage

    x0 = jnp.asarray([[0.0]], dtype=jnp.float64)
    x1 = jnp.asarray([[1.0]], dtype=jnp.float64)
    z_exact = jnp.asarray([float(_u_exact(x1)[0])], dtype=jnp.float64)
    bd = {
        "left_0": float(_u_exact(x0)[0]),
        "right_1": float(_u_x(x1)[0]),
        "right:d2_u": float(_u_xx(x1)[0]),
    }
    audit = prepared.audit_exact_solution(
        _u_exact, _q_stage, bd, z_exact=z_exact, tolerance=1e-10
    )
    u_diff = _u_exact(prepared.volume_coords) - lift.evaluate(
        prepared.volume_coords, z_exact, bd
    )
    gate_vals = lift.gate(prepared.volume_coords)
    v_exact = jnp.where(jnp.abs(gate_vals) > 1e-14, u_diff / gate_vals, 0.0)
    jit_solve = eqx.filter_jit(
        lambda v_vol: solve_global_relation(
            prepared,
            v_vol,
            _q_stage,
            bd,
            config=GlobalRelationSolverConfig(
                max_iterations=15, residual_tolerance=1e-12
            ),
        )
    )
    sol, cold_s, steady = _measure_cold_and_steady(
        lambda: jit_solve(v_exact), cfg.warm_repeats
    )
    return {
        "theta_shift": theta_shift,
        "dt": dt,
        "cond_K_star": _json_float(prepared.cond_K_star),
        "iterations": int(sol.evidence.iterations),
        "gr_audit_certified": bool(audit.certified),
        "gr_audit_residual": float(audit.residual_norm),
        "z_recovery_error": float(jnp.linalg.norm(sol.z - z_exact)),
        "timing": _timing_record(
            offline_prep_seconds=offline_prep_s,
            cold_compile_seconds=cold_s,
            steady=steady,
        ),
    }


def _eval_completed_spacetime(
    solver: FunctionalSolver, x_pts: Array, t_pts: Array
) -> Array:
    completed = solver.ansatz_functions()["u"]
    batch = completed.domain.component().points({"x": x_pts, "t": t_pts})
    return jnp.asarray(completed(batch).data, dtype=jnp.float64).reshape((-1,))


def _heat_residual(u: DomainFunction) -> DomainFunction:
    return phx.operators.differential.dt(u) - phx.operators.differential.laplacian(
        u, var="x"
    )


def _prepare_disk_heat_nested_relations(
    cfg: _ProfileConfig,
    spatial_id: EllipticGreenIdentity,
    partition: BoundaryPartition,
    spatial_lift: HarmonicDiskLift,
    vol_q: VolumeQuadrature,
    bnd_q: Mapping[str, BoundaryPatchQuadrature],
    kappas: tuple[float, ...],
) -> tuple[Any, Any, float]:
    plan_l1 = build_spacetime_window_plan(
        spatial_identity=spatial_id,
        partition=partition,
        test_basis=SpaceTimeHeatRadialBasis(
            (0.0, 0.0), 1.0, kappas, max_order=1, t_start=0.0, t_end=0.25
        ),
        spatial_lift=spatial_lift,
        spatial_volume_quadrature=vol_q,
        spatial_boundary_quadrature=bnd_q,
        t_start=0.0,
        t_end=0.25,
        num_nested_windows=1,
        num_time_modes=cfg.heat_time_modes,
        time_quadrature_order=cfg.heat_time_quad,
        rule="projected",
        is_linear=True,
    )
    plan_l2 = build_spacetime_window_plan(
        spatial_identity=spatial_id,
        partition=partition,
        test_basis=SpaceTimeHeatRadialBasis(
            (0.0, 0.0), 1.0, kappas, max_order=1, t_start=0.0, t_end=0.25
        ),
        spatial_lift=spatial_lift,
        spatial_volume_quadrature=vol_q,
        spatial_boundary_quadrature=bnd_q,
        t_start=0.0,
        t_end=0.25,
        num_nested_windows=2,
        num_time_modes=cfg.heat_time_modes,
        time_quadrature_order=cfg.heat_time_quad,
        rule="projected",
        is_linear=True,
    )
    prep_l1 = prepare_spacetime_global_relation(plan_l1)
    prep_l2, offline_prep_s = measure_synchronized(
        lambda: prepare_spacetime_global_relation(plan_l2)
    )
    return prep_l1, prep_l2, offline_prep_s


def _build_disk_heat_window_problem(
    *,
    cfg: _ProfileConfig,
    window_index: int,
    t0: float,
    t1: float,
    u0_fn: Callable[[Array], Array],
    dn_exact: Callable[[Array, Array], Array],
    prep_l2: Any,
    spatial_id: EllipticGreenIdentity,
    partition: BoundaryPartition,
    spatial_lift: HarmonicDiskLift,
    vol_q: VolumeQuadrature,
    bnd_q: Mapping[str, BoundaryPatchQuadrature],
    kappas: tuple[float, ...],
    disk_domain: GeometryDomain,
    col_xy: np.ndarray,
    probe_xy: np.ndarray,
) -> GlobalRelationWindowProblem:
    if window_index == 0:
        prepared = prep_l2
    else:
        st_plan = build_spacetime_window_plan(
            spatial_identity=spatial_id,
            partition=partition,
            test_basis=SpaceTimeHeatRadialBasis(
                (0.0, 0.0), 1.0, kappas, max_order=1, t_start=t0, t_end=t1
            ),
            spatial_lift=spatial_lift,
            spatial_volume_quadrature=vol_q,
            spatial_boundary_quadrature=bnd_q,
            t_start=t0,
            t_end=t1,
            num_nested_windows=2,
            num_time_modes=cfg.heat_time_modes,
            time_quadrature_order=cfg.heat_time_quad,
            rule="projected",
            is_linear=True,
        )
        prepared = prepare_spacetime_global_relation(st_plan)
    completion = GlobalRelationCompletion(
        prepared,
        source_field="u",
        nonlinear_term=None,
        boundary_data={"initial_fn": u0_fn, "dn_u": dn_exact},
        solver_config=GlobalRelationSolverConfig(residual_tolerance=1e-12),
    )
    st_domain = disk_domain @ TimeInterval(t0, t1, label="t")
    model = phx.nn.models.MLP(
        in_size=3,
        out_size="scalar",
        hidden_sizes=(cfg.heat_hidden_width,),
        activation=jnp.tanh,
        rwf=False,
        key=jr.key(10 + window_index),
    )
    functions = {"u": st_domain.Model("x", "t")(model)}
    cond, program = build_global_relation_enforcement(functions, completion)
    col_t, _ = _gl_interval(t0 + 0.02 * (t1 - t0), t1, cfg.heat_col_nt)
    x_rep = np.tile(col_xy, (col_t.shape[0], 1))
    t_rep = np.repeat(col_t, col_xy.shape[0])
    batch = st_domain.component().points(
        {
            "x": jnp.asarray(x_rep, dtype=jnp.float64),
            "t": jnp.asarray(t_rep, dtype=jnp.float64),
        }
    )
    source = fixed(from_samples(mean_over(st_domain.component()), batch))
    term = phx.terms.ResidualPenalty(
        phx.conditions.Residual("u", st_domain.component(), _heat_residual),
        source,
        label="heat_pde",
    )
    solver = FunctionalSolver(functions=functions, terms=(term,), enforcement=program)
    return GlobalRelationWindowProblem(
        solver=solver,
        completion=completion,
        condition=cond,
        seam_probe_coords=probe_xy,
    )


def _disk_heat_probe_and_collocation_grids(
    cfg: _ProfileConfig,
) -> tuple[np.ndarray, np.ndarray]:
    probe_r = np.linspace(0.05, 0.95, 5, dtype=np.float64)
    probe_th = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False, dtype=np.float64)
    pr, pth = np.meshgrid(probe_r, probe_th, indexing="ij")
    probe_xy = np.stack((pr * np.cos(pth), pr * np.sin(pth)), axis=-1).reshape((-1, 2))
    col_r, _ = _gl_interval(0.1, 0.9, cfg.heat_col_nr)
    col_th = np.linspace(
        0.0, 2.0 * math.pi, cfg.heat_col_ntheta, endpoint=False, dtype=np.float64
    )
    cr, cth = np.meshgrid(col_r, col_th, indexing="ij")
    col_xy = np.stack((cr * np.cos(cth), cr * np.sin(cth)), axis=-1).reshape((-1, 2))
    return probe_xy, col_xy


def _run_spacetime_disk_heat_multiwindow(cfg: _ProfileConfig) -> dict[str, Any]:
    lam = 1.5
    lam_arr = jnp.asarray(lam, dtype=jnp.float64)

    def _u_exact(xyt: Array) -> Array:
        r2 = xyt[..., 0] ** 2 + xyt[..., 1] ** 2
        return jnp.exp(-lam_arr * xyt[..., 2]) * _j0_of_z2(lam_arr * r2)

    def _u0_exact(xy: Array) -> Array:
        return _j0_of_z2(lam_arr * (xy[..., 0] ** 2 + xy[..., 1] ** 2))

    def _dn_exact(xyt: Array, normals: Array) -> Array:
        r2 = xyt[..., 0] ** 2 + xyt[..., 1] ** 2
        r_dot_n = xyt[..., 0] * normals[..., 0] + xyt[..., 1] * normals[..., 1]
        return (
            -lam_arr
            * r_dot_n
            * jnp.exp(-lam_arr * xyt[..., 2])
            * _j1_over_z_of_z2(lam_arr * r2)
        )

    spatial_id = EllipticGreenIdentity(2, shift=0.0)
    partition = BoundaryPartition(
        prescribed={"boundary": (TraceComponent("neumann", 1, "dn_u"),)},
        unknown_encoded={"boundary": (TraceComponent("dirichlet", 0, "u"),)},
        patch_order=("boundary",),
    )
    spatial_lift = HarmonicDiskLift(
        center=(0.0, 0.0), radius=1.0, max_mode=1, gate_order=1
    )
    vol_q = _disk_volume_quadrature(n_r=cfg.heat_vol_nr, n_theta=cfg.heat_vol_ntheta)
    bnd_q = {"boundary": _disk_boundary_quadrature(n_theta=cfg.heat_bnd_ntheta)}
    kappas = (0.0, 1.2, 2.4, 3.6)

    prep_l1, prep_l2, offline_prep_s = _prepare_disk_heat_nested_relations(
        cfg, spatial_id, partition, spatial_lift, vol_q, bnd_q, kappas
    )
    v_zero = jnp.zeros((prep_l2.volume_coords.shape[0],), dtype=jnp.float64)
    jit_w0 = eqx.filter_jit(
        lambda v_vol: solve_global_relation(
            prep_l2, v_vol, None, {"initial_fn": _u0_exact, "dn_u": _dn_exact}
        )
    )
    _, cold_s, steady = _measure_cold_and_steady(lambda: jit_w0(v_zero), cfg.warm_repeats)

    disk_domain = GeometryDomain(
        Circle(center=(0.0, 0.0), radius=1.0).compile(), label="x"
    )
    probe_xy, col_xy = _disk_heat_probe_and_collocation_grids(cfg)

    def _build_window(
        window_index: int,
        bounds: tuple[Array, Array],
        u0_fn: Callable[[Array], Array],
        previous_terminal: Mapping[str, DomainFunction] | None,
    ) -> GlobalRelationWindowProblem:
        del previous_terminal
        return _build_disk_heat_window_problem(
            cfg=cfg,
            window_index=window_index,
            t0=float(jax.device_get(bounds[0])),
            t1=float(jax.device_get(bounds[1])),
            u0_fn=u0_fn,
            dn_exact=_dn_exact,
            prep_l2=prep_l2,
            spatial_id=spatial_id,
            partition=partition,
            spatial_lift=spatial_lift,
            vol_q=vol_q,
            bnd_q=bnd_q,
            kappas=kappas,
            disk_domain=disk_domain,
            col_xy=col_xy,
            probe_xy=probe_xy,
        )

    schedule = CausalTimeSlabSchedule((0.0, 0.25, 0.5))
    adapter = GlobalRelationWindowAdapter(
        field_name="u",
        initial_condition=_u0_exact,
        window_builder=_build_window,
        seam_probe_coords=probe_xy,
        transfer_parameters=True,
    )
    window_plan = FunctionalTimeWindowPlan(
        schedule,
        adapter,
        lambda _: GaussNewton(),
        steps=cfg.heat_window_steps,
        training=FunctionalTrainingPlan(),
    )
    result, train_wall_s = measure_synchronized(
        lambda: train_functional_time_windows(None, window_plan)
    )
    seam = result.seam_metrics[0]
    window_l2: list[float] = []
    for idx, (t_lo, t_hi) in enumerate(((0.02, 0.25), (0.27, 0.50))):
        t_eval = jnp.linspace(t_lo, t_hi, 5, dtype=jnp.float64)
        x_grid = jnp.tile(jnp.asarray(probe_xy, dtype=jnp.float64), (t_eval.shape[0], 1))
        t_grid = jnp.repeat(t_eval, probe_xy.shape[0])
        xyt = jnp.concatenate((x_grid, t_grid[:, None]), axis=-1)
        u_pred = _eval_completed_spacetime(result.solvers[idx], x_grid, t_grid)
        window_l2.append(float(jnp.sqrt(jnp.mean((u_pred - _u_exact(xyt)) ** 2))))

    return {
        "nested_windows": 2,
        "cond_K_star_L1": _json_float(prep_l1.cond_K_star),
        "cond_K_star_L2": _json_float(prep_l2.cond_K_star),
        "successful": bool(result.successful),
        "train_wall_seconds": train_wall_s,
        "seam_max_error": float(seam["seam_max_error"]),
        "seam_l2_error": float(seam["seam_l2_error"]),
        "global_relation_residual": float(seam["global_relation_residual"]),
        "global_relation_stationarity": float(seam["global_relation_stationarity"]),
        "contraction_rate": _json_float(float(seam["global_relation_contraction_rate"])),
        "window_l2_errors": window_l2,
        "gr_kernel_timing": _timing_record(
            offline_prep_seconds=offline_prep_s,
            cold_compile_seconds=cold_s,
            steady=steady,
        ),
    }


def _kdv_residual(u: DomainFunction) -> DomainFunction:
    u_t = phx.operators.differential.dt(u)
    u_x = phx.operators.differential.partial_x(u, var="x")
    u_xxx = phx.operators.differential.partial_n(u, order=3, var="x")
    return u_t + u_xxx + u * u_x


def _setup_kdv_benchmark_components() -> tuple[
    OrderR1DGreenIdentity,
    BoundaryPartition,
    EndpointHermiteLift,
    dict[str, BoundaryPatchQuadrature],
]:
    kdv_spatial_id = OrderR1DGreenIdentity(
        (0.0, 0.0, 0.0, 1.0),
        conservative_flux=lambda u: jnp.asarray(0.5, dtype=jnp.float64) * u * u,
        flux_id="bench-kdv-flux",
    )
    kdv_partition = BoundaryPartition(
        prescribed={
            "left": (TraceComponent("dirichlet", 0, "u"),),
            "right": (
                TraceComponent("dirichlet", 0, "u"),
                TraceComponent("derivative", 1, "d1_u"),
            ),
        },
        unknown_encoded={"left": (TraceComponent("derivative", 1, "d1_u"),)},
        unknown_auxiliary={
            "left": (TraceComponent("derivative", 2, "d2_u"),),
            "right": (TraceComponent("derivative", 2, "d2_u"),),
        },
        patch_order=("left", "right"),
    )
    kdv_lift = EndpointHermiteLift(
        -1.0, 1.0, order=3, left_order=2, right_order=2, unknown_jets=(("left", 1),)
    )
    bnd_kdv = {
        "left": BoundaryPatchQuadrature(
            np.asarray([[-1.0]], dtype=np.float64),
            np.asarray([[-1.0]], dtype=np.float64),
            np.asarray([1.0], dtype=np.float64),
            aux_bases={"d2_u": np.ones((1, 1), dtype=np.float64)},
        ),
        "right": BoundaryPatchQuadrature(
            np.asarray([[1.0]], dtype=np.float64),
            np.asarray([[1.0]], dtype=np.float64),
            np.asarray([1.0], dtype=np.float64),
            aux_bases={"d2_u": np.ones((1, 1), dtype=np.float64)},
        ),
    }
    return kdv_spatial_id, kdv_partition, kdv_lift, bnd_kdv


def _run_kdv_offline_audit(
    cfg: _ProfileConfig,
    kdv_spatial_id: OrderR1DGreenIdentity,
    kdv_partition: BoundaryPartition,
    kdv_lift: EndpointHermiteLift,
    bnd_kdv: Mapping[str, BoundaryPatchQuadrature],
    u_soliton: Callable[[Array], Array],
    ux_soliton: Callable[[float, Array], Array],
    u0_soliton: Callable[[Array], Array],
    kdv_boundary_data: Callable[[Array], dict[str, Array]],
) -> tuple[Any, Any, float, float, DurationDistribution]:
    wavenumbers_audit = (
        (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
        if cfg.profile == "quick"
        else (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)
    )
    audit_time_modes = 3 if cfg.profile == "quick" else 4
    audit_time_quad = 6 if cfg.profile == "quick" else 10
    audit_aux_modes = 5 if cfg.profile == "quick" else 6
    x_vol_a, w_vol_a = _gl_interval(-1.0, 1.0, 14 if cfg.profile == "quick" else 20)
    audit_plan = build_spacetime_window_plan(
        spatial_identity=kdv_spatial_id,
        partition=kdv_partition,
        test_basis=SpaceTimeDispersionBasis(
            (-1.0, 1.0), (0.0, 0.0, 0.0, 1.0), wavenumbers_audit, t_start=0.0, t_end=0.1
        ),
        spatial_lift=kdv_lift,
        spatial_volume_quadrature=VolumeQuadrature(x_vol_a[:, None], w_vol_a),
        spatial_boundary_quadrature=bnd_kdv,
        t_start=0.0,
        t_end=0.1,
        num_nested_windows=2,
        num_time_modes=audit_time_modes,
        time_quadrature_order=audit_time_quad,
        auxiliary_time_modes=audit_aux_modes,
        rule="projected",
        is_linear=False,
    )
    prep_audit, offline_prep_s = measure_synchronized(
        lambda: prepare_spacetime_global_relation(audit_plan)
    )
    z_exact_w0 = _fit_time_increment(
        lambda t: float(ux_soliton(-1.0, jnp.asarray(t, dtype=jnp.float64))),
        0.0,
        0.1,
        audit_time_modes,
    )
    audit = prep_audit.audit_exact_solution(
        u_soliton,
        None,
        {"initial_fn": u0_soliton, "boundary_data_fn": kdv_boundary_data},
        z_exact=z_exact_w0,
        tolerance=1e-8,
    )
    v_zero = jnp.zeros((prep_audit.volume_coords.shape[0],), dtype=jnp.float64)
    jit_w0 = eqx.filter_jit(
        lambda v_vol: solve_global_relation(
            prep_audit,
            v_vol,
            None,
            {"initial_fn": u0_soliton, "boundary_data_fn": kdv_boundary_data},
        )
    )
    _, cold_s, steady = _measure_cold_and_steady(lambda: jit_w0(v_zero), cfg.warm_repeats)
    return prep_audit, audit, offline_prep_s, cold_s, steady


def _build_kdv_window_problem(
    *,
    cfg: _ProfileConfig,
    window_index: int,
    t0: float,
    t1: float,
    u0_fn: Callable[[Array], Array],
    kdv_boundary_data: Callable[[Array], dict[str, Array]],
    kdv_spatial_id: OrderR1DGreenIdentity,
    kdv_partition: BoundaryPartition,
    kdv_lift: EndpointHermiteLift,
    vol_train: VolumeQuadrature,
    bnd_kdv: Mapping[str, BoundaryPatchQuadrature],
    iv_domain: Interval1d,
    col_x: np.ndarray,
    probe_x: np.ndarray,
) -> GlobalRelationWindowProblem:
    wavenumbers_train = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
    st_plan = build_spacetime_window_plan(
        spatial_identity=kdv_spatial_id,
        partition=kdv_partition,
        test_basis=SpaceTimeDispersionBasis(
            (-1.0, 1.0), (0.0, 0.0, 0.0, 1.0), wavenumbers_train, t_start=t0, t_end=t1
        ),
        spatial_lift=kdv_lift,
        spatial_volume_quadrature=vol_train,
        spatial_boundary_quadrature=bnd_kdv,
        t_start=t0,
        t_end=t1,
        num_nested_windows=2,
        num_time_modes=2,
        time_quadrature_order=cfg.kdv_time_quad,
        auxiliary_time_modes=4,
        rule="projected",
        is_linear=False,
    )
    prepared = prepare_spacetime_global_relation(st_plan)
    completion = GlobalRelationCompletion(
        prepared,
        source_field="u",
        nonlinear_term=None,
        boundary_data={"initial_fn": u0_fn, "boundary_data_fn": kdv_boundary_data},
        solver_config=GlobalRelationSolverConfig(
            max_iterations=25, residual_tolerance=1e-12
        ),
    )
    st_domain = iv_domain @ TimeInterval(t0, t1, label="t")
    model = phx.nn.models.MLP(
        in_size=2,
        out_size="scalar",
        hidden_sizes=(cfg.kdv_hidden_width,),
        activation=jnp.tanh,
        rwf=False,
        key=jr.key(30 + window_index),
    )
    functions = {"u": st_domain.Model("x", "t")(model)}
    cond, program = build_global_relation_enforcement(functions, completion)
    col_t, _ = _gl_interval(t0 + 0.02 * (t1 - t0), t1, cfg.kdv_col_nt)
    x_rep = np.tile(col_x[:, None], (col_t.shape[0], 1))
    t_rep = np.repeat(col_t, col_x.shape[0])
    batch = st_domain.component().points(
        {
            "x": jnp.asarray(x_rep, dtype=jnp.float64),
            "t": jnp.asarray(t_rep, dtype=jnp.float64),
        }
    )
    source = fixed(from_samples(mean_over(st_domain.component()), batch))
    pde_term = phx.terms.ResidualPenalty(
        phx.conditions.Residual("u", st_domain.component(), _kdv_residual),
        source,
        label="kdv_pde",
    )
    solver = FunctionalSolver(functions=functions, terms=(pde_term,), enforcement=program)
    return GlobalRelationWindowProblem(
        solver=solver,
        completion=completion,
        condition=cond,
        seam_probe_coords=probe_x,
    )


def _run_spacetime_kdv_multiwindow(cfg: _ProfileConfig) -> dict[str, Any]:
    k_sol = 0.35
    c_sol = 4.0 * k_sol * k_sol
    a_sol = 12.0 * k_sol * k_sol
    k_arr = jnp.asarray(k_sol, dtype=jnp.float64)
    c_arr = jnp.asarray(c_sol, dtype=jnp.float64)
    a_arr = jnp.asarray(a_sol, dtype=jnp.float64)

    def _u_soliton(xt: Array) -> Array:
        xi = k_arr * (xt[..., 0] - c_arr * xt[..., 1])
        return a_arr / (jnp.cosh(xi) ** 2)

    def _ux_soliton(x_val: float, t: Array) -> Array:
        xi = k_arr * (jnp.asarray(x_val, dtype=jnp.float64) - c_arr * t)
        sech2 = jnp.asarray(1.0, dtype=jnp.float64) / (jnp.cosh(xi) ** 2)
        return jnp.asarray(-2.0, dtype=jnp.float64) * k_arr * a_arr * sech2 * jnp.tanh(xi)

    def _u0_soliton(x: Array) -> Array:
        return a_arr / (jnp.cosh(k_arr * x[..., 0]) ** 2)

    def _kdv_boundary_data(t_scalar: Array) -> dict[str, Array]:
        neg_one = jnp.asarray(-1.0, dtype=jnp.float64)
        pos_one = jnp.asarray(1.0, dtype=jnp.float64)
        return {
            "left_0": _u_soliton(jnp.stack((neg_one, t_scalar))),
            "right_0": _u_soliton(jnp.stack((pos_one, t_scalar))),
            "right_1": _ux_soliton(1.0, t_scalar),
        }

    kdv_spatial_id, kdv_partition, kdv_lift, bnd_kdv = _setup_kdv_benchmark_components()
    prep_audit, audit, offline_prep_s, cold_s, steady = _run_kdv_offline_audit(
        cfg,
        kdv_spatial_id,
        kdv_partition,
        kdv_lift,
        bnd_kdv,
        _u_soliton,
        _ux_soliton,
        _u0_soliton,
        _kdv_boundary_data,
    )

    iv_domain = Interval1d(-1.0, 1.0, label="x")
    probe_x = np.linspace(-1.0, 1.0, 17, dtype=np.float64)[:, None]
    col_x, _ = _gl_interval(-0.92, 0.92, cfg.kdv_col_nx)
    x_vol_t, w_vol_t = _gl_interval(-1.0, 1.0, cfg.kdv_vol_n)
    vol_train = VolumeQuadrature(x_vol_t[:, None], w_vol_t)

    def _build_kdv_window(
        window_index: int,
        bounds: tuple[Array, Array],
        u0_fn: Callable[[Array], Array],
        previous_terminal: Mapping[str, DomainFunction] | None,
    ) -> GlobalRelationWindowProblem:
        del previous_terminal
        return _build_kdv_window_problem(
            cfg=cfg,
            window_index=window_index,
            t0=float(jax.device_get(bounds[0])),
            t1=float(jax.device_get(bounds[1])),
            u0_fn=u0_fn,
            kdv_boundary_data=_kdv_boundary_data,
            kdv_spatial_id=kdv_spatial_id,
            kdv_partition=kdv_partition,
            kdv_lift=kdv_lift,
            vol_train=vol_train,
            bnd_kdv=bnd_kdv,
            iv_domain=iv_domain,
            col_x=col_x,
            probe_x=probe_x,
        )

    schedule = CausalTimeSlabSchedule((0.0, 0.1, 0.2))
    adapter = GlobalRelationWindowAdapter(
        field_name="u",
        initial_condition=_u0_soliton,
        window_builder=_build_kdv_window,
        seam_probe_coords=probe_x,
        transfer_parameters=True,
    )
    window_plan = FunctionalTimeWindowPlan(
        schedule,
        adapter,
        lambda _: SSBroyden(),
        steps=cfg.kdv_window_steps,
        training=FunctionalTrainingPlan(),
    )
    result, train_wall_s = measure_synchronized(
        lambda: train_functional_time_windows(None, window_plan)
    )
    seam = result.seam_metrics[0]
    window_l2: list[float] = []
    for idx, (t_lo, t_hi) in enumerate(((0.01, 0.10), (0.11, 0.20))):
        t_eval = jnp.linspace(t_lo, t_hi, 5, dtype=jnp.float64)
        x_grid = jnp.tile(jnp.asarray(probe_x, dtype=jnp.float64), (t_eval.shape[0], 1))
        t_grid = jnp.repeat(t_eval, probe_x.shape[0])
        xt_grid = jnp.concatenate((x_grid, t_grid[:, None]), axis=-1)
        u_pred = _eval_completed_spacetime(result.solvers[idx], x_grid, t_grid)
        window_l2.append(float(jnp.sqrt(jnp.mean((u_pred - _u_soliton(xt_grid)) ** 2))))

    return {
        "nested_windows": 2,
        "cond_K_star": _json_float(prep_audit.cond_K_star),
        "annihilator_defect": float(jnp.linalg.norm(prep_audit.T @ prep_audit.B_prime)),
        "audit_certified": bool(audit.certified),
        "audit_residual": float(audit.residual_norm),
        "audit_z_error": float(audit.z_error),
        "audit_contraction_rate": _json_float(
            float(audit.solution.evidence.contraction_rate)
        ),
        "successful": bool(result.successful),
        "train_wall_seconds": train_wall_s,
        "seam_max_error": float(seam["seam_max_error"]),
        "seam_l2_error": float(seam["seam_l2_error"]),
        "global_relation_residual": float(seam["global_relation_residual"]),
        "global_relation_stationarity": float(seam["global_relation_stationarity"]),
        "contraction_rate": _json_float(float(seam["global_relation_contraction_rate"])),
        "window_l2_errors": window_l2,
        "gr_kernel_timing": _timing_record(
            offline_prep_seconds=offline_prep_s,
            cold_compile_seconds=cold_s,
            steady=steady,
        ),
    }


def _benchmark_evolution(cfg: _ProfileConfig) -> dict[str, Any]:
    return {
        "implicit_stage": {
            "disk_heat_theta_0": _run_disk_heat_implicit_stage(0.0, cfg),
            "disk_heat_theta_1": _run_disk_heat_implicit_stage(1.0, cfg),
            "kdv_1d_theta_0": _run_kdv_implicit_stage(0.0, cfg),
            "kdv_1d_theta_1": _run_kdv_implicit_stage(1.0, cfg),
        },
        "spacetime_multiwindow": {
            "disk_heat_2d": _run_spacetime_disk_heat_multiwindow(cfg),
            "kdv_1d_soliton": _run_spacetime_kdv_multiwindow(cfg),
        },
    }


# ---------------------------------------------------------------------------
# Benchmark 5: FONet (BoundaryCompletedOperator) & Wave 1 Caching Speedups
# ---------------------------------------------------------------------------


def _make_deeponet(
    *,
    sensor_count: int,
    latent: int,
    width: int,
    depth: int,
    source_key: str,
    seed: int,
) -> DeepONet:
    k_branch, k_trunk = jr.split(jr.key(seed), 2)
    branch = phx.nn.models.MLP(
        in_size=sensor_count,
        out_size=latent,
        width_size=width,
        depth=depth,
        activation=jnp.tanh,
        key=k_branch,
    )
    trunk = phx.nn.models.MLP(
        in_size=2,
        out_size=latent,
        width_size=width,
        depth=depth,
        activation=jnp.tanh,
        key=k_trunk,
    )
    return DeepONet(
        branch=branch,
        trunk=trunk,
        coord_dim=2,
        latent_size=latent,
        out_size="scalar",
        source_key=source_key,
        use_bias=True,
    )


def _disk_query_points(n_pts: int, seed: int) -> Array:
    rng = np.random.default_rng(seed)
    radii = np.sqrt(rng.uniform(0.05, 0.90, size=(n_pts,)))
    angles = rng.uniform(0.0, 2.0 * math.pi, size=(n_pts,))
    coords = np.stack((radii * np.cos(angles), radii * np.sin(angles)), axis=-1)
    return jnp.asarray(coords, dtype=jnp.float64)


def _manufactured_fonet_cases(
    lift: HarmonicDiskLift,
    bnd_quad: BoundaryPatchQuadrature,
    vol_coords: Array,
    query_coords: Array,
    *,
    kappa: float,
    cubic_coeff: float,
    num_cases: int,
    seed: int,
) -> tuple[OperatorBatch, OperatorTargetBatch]:
    rng = np.random.default_rng(seed)
    z_cases = jnp.asarray(
        rng.normal(scale=0.30, size=(num_cases, lift.num_unknowns)), dtype=jnp.float64
    )
    bubble = jnp.asarray(0.25, dtype=jnp.float64) * z_cases[:, 0] + jnp.asarray(
        0.15, dtype=jnp.float64
    ) * (z_cases[:, 1] - z_cases[:, 2])

    def _eval_u(coords: Array) -> Array:
        return (
            z_cases @ lift.basis(coords).T + bubble[:, None] * lift.gate(coords)[None, :]
        )

    dn_basis = lift.basis_traces(bnd_quad.coords, bnd_quad.normals, ("neumann",))[
        "neumann"
    ]
    dn_vals = z_cases @ dn_basis.T - jnp.asarray(2.0, dtype=jnp.float64) * bubble[:, None]
    u_vol = _eval_u(vol_coords)
    forcing_vol = (
        jnp.asarray(4.0, dtype=jnp.float64) * bubble[:, None]
        + jnp.asarray(kappa * kappa, dtype=jnp.float64) * u_vol
        + jnp.asarray(cubic_coeff, dtype=jnp.float64) * (u_vol * u_vol * u_vol)
    )
    u_query = _eval_u(query_coords)
    batch = OperatorBatch(
        inputs={
            "dn_u": FunctionSamples(values=dn_vals, coordinates=bnd_quad.coords),
            "forcing": FunctionSamples(values=forcing_vol, coordinates=vol_coords),
        },
        queries={"query": FunctionSamples(values=None, coordinates=query_coords)},
        case_axes=("case",),
        case_shape=(num_cases,),
    )
    targets = OperatorTargetBatch(
        {
            "u": OperatorFieldBatch(
                u_query, query_name="query", spec=OperatorOutputSpec("scalar")
            )
        },
        case_axes=("case",),
        case_shape=(num_cases,),
    )
    return batch, targets


def _run_fonet_deeponet(cfg: _ProfileConfig) -> dict[str, Any]:
    kappa = 1.2
    cubic_coeff = 0.25
    lift = HarmonicDiskLift(center=(0.0, 0.0), radius=1.0, max_mode=2, gate_order=1)
    identity = EllipticGreenIdentity(2, shift=kappa * kappa)
    partition = BoundaryPartition(
        prescribed={"boundary": (TraceComponent("neumann", 1, "dn_u"),)},
        unknown_encoded={"boundary": (TraceComponent("dirichlet", 0, "u"),)},
        patch_order=("boundary",),
    )
    basis = ModifiedHelmholtzRadialBasis((0.0, 0.0), 1.0, kappa, max_order=2)
    vol_quad = _disk_volume_quadrature(n_r=cfg.fonet_vol_nr, n_theta=cfg.fonet_vol_ntheta)
    bnd_quad = _disk_boundary_quadrature(n_theta=cfg.fonet_bnd_ntheta)
    plan = GlobalRelationPlan(
        green_identity=identity,
        partition=partition,
        test_basis=basis,
        lift=lift,
        volume_quadrature=vol_quad,
        boundary_quadrature={"boundary": bnd_quad},
        rule="root",
        is_linear=False,
    )
    prepared, offline_prep_s = measure_synchronized(lambda: prepare_global_relation(plan))

    def _nl_term(u: Array, coords: Array, bd: Mapping[str, Any]) -> Array:
        del coords
        forcing = jnp.asarray(bd["forcing"], dtype=jnp.float64)
        return jnp.asarray(cubic_coeff, dtype=jnp.float64) * (u * u * u) - forcing

    base = _make_deeponet(
        sensor_count=bnd_quad.coords.shape[0],
        latent=8,
        width=16,
        depth=2,
        source_key="dn_u",
        seed=21,
    )
    extractor = MappingBoundaryDataExtractor({"dn_u": "dn_u", "forcing": "forcing"})
    model = BoundaryCompletedOperator(
        base,
        prepared,
        extractor,
        nonlinear_term=_nl_term,
        case_conditioned_nonlinear=True,
        query_mode="point",
        solver_config=GlobalRelationSolverConfig(
            max_iterations=25, residual_tolerance=1e-12
        ),
    )

    query_pts = _disk_query_points(cfg.fonet_queries, seed=10)
    inf_batch, _ = _manufactured_fonet_cases(
        lift,
        bnd_quad,
        prepared.volume_coords,
        query_pts,
        kappa=kappa,
        cubic_coeff=cubic_coeff,
        num_cases=cfg.fonet_cases,
        seed=91,
    )
    jit_eval = eqx.filter_jit(lambda b: model(b))
    _, cold_s, steady = _measure_cold_and_steady(
        lambda: jit_eval(inf_batch), cfg.warm_repeats
    )
    sol_batch = model.complete_batch(inf_batch)
    median_s = steady.median_seconds
    throughput = (
        None if median_s is None or median_s <= 0.0 else cfg.fonet_cases / median_s
    )

    # Short supervised fit_operator check on unseen cases
    train_pts = _disk_query_points(16, seed=12)
    train_batch, train_targets = _manufactured_fonet_cases(
        lift,
        bnd_quad,
        prepared.volume_coords,
        train_pts,
        kappa=kappa,
        cubic_coeff=cubic_coeff,
        num_cases=8,
        seed=13,
    )
    test_batch, test_targets = _manufactured_fonet_cases(
        lift,
        bnd_quad,
        prepared.volume_coords,
        train_pts,
        kappa=kappa,
        cubic_coeff=cubic_coeff,
        num_cases=4,
        seed=99,
    )
    task = OperatorTask(
        "bench-fonet-disk-neumann",
        dimension_basis=("length",),
        fields=(
            OperatorFieldSpec(
                "dn_u",
                role="source",
                source_name="dn_u",
                channels="scalar",
                dimension=phx.units.DIMENSIONLESS,
            ),
            OperatorFieldSpec(
                "forcing",
                role="source",
                source_name="forcing",
                channels="scalar",
                dimension=phx.units.DIMENSIONLESS,
            ),
            OperatorFieldSpec(
                "u",
                role="target",
                query_name="query",
                channels="scalar",
                dimension=phx.units.DIMENSIONLESS,
            ),
        ),
        queries=(
            OperatorQuerySpec(
                "query",
                geometry_kind="point_cloud",
                coordinate_components=("x", "y"),
                coordinate_dimensions=(phx.units.LENGTH, phx.units.LENGTH),
            ),
        ),
        problem=OperatorProblemSpec(
            source_query_relation="independent", query_is_fixed=False
        ),
    )
    target_port = task.field_by_name["u"].value_port()
    fit_result, fit_wall_s = measure_synchronized(
        lambda: fit_operator(
            model,
            OperatorDataset(train_batch, train_targets),
            task=task,
            training_evidence=OperatorTrainingEvidence(regime="task_specific"),
            output_ports={"output": target_port},
            port_mapping=phx.PortMapping(
                outputs=((target_port.port_id, target_port.port_id),)
            ),
            learning_rate=3e-2,
            epochs=cfg.fonet_fit_epochs,
            batch_size=8,
            shuffle=False,
            seed=7,
            dtype_policy=OperatorDTypePolicy(
                parameter_dtype="float64",
                compute_dtype="float64",
                reduction_dtype="float64",
            ),
        )
    )
    trained = fit_result.trained_operator
    if trained is None or not isinstance(
        trained.execution_model, BoundaryCompletedOperator
    ):
        raise RuntimeError("fit_operator did not return a BoundaryCompletedOperator.")
    u_test_pred = trained.predict(test_batch).field("u").values
    u_test_ref = test_targets.field("u").values
    test_l2 = float(jnp.sqrt(jnp.mean((u_test_pred - u_test_ref) ** 2)))
    unseen_sol = trained.execution_model.complete_batch(test_batch)

    return {
        "num_cases": cfg.fonet_cases,
        "num_queries": cfg.fonet_queries,
        "cond_K": _json_float(prepared.cond_K),
        "all_certified": bool(sol_batch.all_certified),
        "max_gr_residual": float(jnp.max(sol_batch.evidence.residual_norm)),
        "throughput_cases_per_second": throughput,
        "inference_timing": _timing_record(
            offline_prep_seconds=offline_prep_s,
            cold_compile_seconds=cold_s,
            steady=steady,
        ),
        "supervised_fit": {
            "epochs": cfg.fonet_fit_epochs,
            "wall_seconds": fit_wall_s,
            "initial_loss": float(fit_result.initial_loss),
            "final_loss": float(fit_result.final_loss),
            "unseen_test_l2_error": test_l2,
            "unseen_all_certified": bool(unseen_sol.all_certified),
            "unseen_max_gr_residual": float(jnp.max(unseen_sol.evidence.residual_norm)),
        },
    }


def _run_fonet_fno_grid(cfg: _ProfileConfig) -> dict[str, Any]:
    nx = cfg.fno_grid_nx
    grid_1d = np.linspace(-1.0, 1.0, nx, dtype=np.float64)
    xx, yy = np.meshgrid(grid_1d, grid_1d, indexing="ij")
    flat_grid = np.stack((xx, yy), axis=-1).reshape((-1, 2))
    inside_indices = np.nonzero(np.sum(flat_grid**2, axis=-1) < 0.92**2)[0].astype(
        np.int32
    )
    disk_coords = flat_grid[inside_indices]
    dx = float(grid_1d[1] - grid_1d[0])
    disk_weights = np.full((disk_coords.shape[0],), dx * dx, dtype=np.float64)

    kappa = 1.4
    identity = EllipticGreenIdentity(2, shift=kappa * kappa)
    partition = BoundaryPartition(
        prescribed={"boundary": (TraceComponent("neumann", 1, "dn_u"),)},
        unknown_encoded={"boundary": (TraceComponent("dirichlet", 0, "u"),)},
        patch_order=("boundary",),
    )
    basis = ModifiedHelmholtzRadialBasis((0.0, 0.0), 1.0, kappa, max_order=1)
    lift = HarmonicDiskLift(center=(0.0, 0.0), radius=1.0, max_mode=1, gate_order=1)
    bnd_quad = _disk_boundary_quadrature(n_theta=20)
    plan = GlobalRelationPlan(
        green_identity=identity,
        partition=partition,
        test_basis=basis,
        lift=lift,
        volume_quadrature=VolumeQuadrature(disk_coords, disk_weights),
        boundary_quadrature={"boundary": bnd_quad},
        rule="root",
        is_linear=False,
    )
    prepared, offline_prep_s = measure_synchronized(lambda: prepare_global_relation(plan))

    fno_2d = FNO(
        in_channels="scalar",
        out_channels="scalar",
        n_modes=(3, 3),
        width=8,
        depth=2,
        source_key="forcing",
        key=jr.key(45),
    )
    op = BoundaryCompletedOperator(
        fno_2d,
        prepared,
        MappingBoundaryDataExtractor({"dn_u": "dn_u"}),
        nonlinear_term=lambda u, x: jnp.asarray(0.2, dtype=jnp.float64) * (u * u * u),
        query_mode="grid",
        grid_quadrature_indices=inside_indices,
        solver_config=GlobalRelationSolverConfig(
            max_iterations=25, residual_tolerance=1e-12
        ),
    )
    ax_x = OperatorAxis("x", jnp.asarray(grid_1d, dtype=jnp.float64))
    ax_y = OperatorAxis("y", jnp.asarray(grid_1d, dtype=jnp.float64))
    forcing = jr.normal(jr.key(46), (cfg.fno_cases, nx, nx), dtype=jnp.float64) * 0.2
    dn_u = (
        jr.normal(
            jr.key(47), (cfg.fno_cases, bnd_quad.coords.shape[0]), dtype=jnp.float64
        )
        * 0.2
    )
    batch = OperatorBatch(
        inputs={
            "forcing": FunctionSamples(values=forcing, axes=(ax_x, ax_y)),
            "dn_u": FunctionSamples(values=dn_u),
        },
        queries={"query": FunctionSamples(values=None, axes=(ax_x, ax_y))},
        case_axes=("case",),
        case_shape=(cfg.fno_cases,),
    )
    jit_eval = eqx.filter_jit(lambda b: op(b))
    _, cold_s, steady = _measure_cold_and_steady(
        lambda: jit_eval(batch), cfg.warm_repeats
    )
    sol_batch = op.complete_batch(batch)
    median_s = steady.median_seconds
    throughput = None if median_s is None or median_s <= 0.0 else cfg.fno_cases / median_s
    return {
        "grid_shape": [nx, nx],
        "interior_quadrature_nodes": disk_coords.shape[0],
        "num_cases": cfg.fno_cases,
        "cond_K": _json_float(prepared.cond_K),
        "all_certified": bool(sol_batch.all_certified),
        "max_gr_residual": float(jnp.max(sol_batch.evidence.residual_norm)),
        "throughput_cases_per_second": throughput,
        "inference_timing": _timing_record(
            offline_prep_seconds=offline_prep_s,
            cold_compile_seconds=cold_s,
            steady=steady,
        ),
    }


def _run_wave1_shared_trunk_speedup(cfg: _ProfileConfig) -> dict[str, Any]:
    num_cases = cfg.wave1_shared_cases
    num_queries = cfg.wave1_shared_queries
    sensor_count = 20
    model = _make_deeponet(
        sensor_count=sensor_count,
        latent=16,
        width=32,
        depth=3,
        source_key="input",
        seed=51,
    )
    src_vals = jr.normal(jr.key(52), (num_cases, sensor_count), dtype=jnp.float64)
    shared_coords = _disk_query_points(num_queries, seed=53)
    per_case_coords = jnp.broadcast_to(shared_coords, (num_cases, num_queries, 2))
    src_samples = FunctionSamples(values=src_vals)
    shared_batch = OperatorBatch(
        inputs={"input": src_samples},
        queries={"query": FunctionSamples(values=None, coordinates=shared_coords)},
        case_axes=("case",),
        case_shape=(num_cases,),
    )
    per_case_batch = OperatorBatch(
        inputs={"input": src_samples},
        queries={"query": FunctionSamples(values=None, coordinates=per_case_coords)},
        case_axes=("case",),
        case_shape=(num_cases,),
    )
    jit_shared = eqx.filter_jit(lambda b: model(b))
    jit_per_case = eqx.filter_jit(lambda b: model(b))
    out_shared, shared_cold_s, shared_steady = _measure_cold_and_steady(
        lambda: jit_shared(shared_batch), cfg.warm_repeats
    )
    out_per_case, per_case_cold_s, per_case_steady = _measure_cold_and_steady(
        lambda: jit_per_case(per_case_batch), cfg.warm_repeats
    )
    max_diff = float(jnp.max(jnp.abs(out_shared - out_per_case)))
    s_med = shared_steady.median_seconds
    p_med = per_case_steady.median_seconds
    speedup = None if s_med is None or p_med is None or s_med <= 0.0 else p_med / s_med
    return {
        "num_cases": num_cases,
        "num_queries": num_queries,
        "max_abs_equivalence_diff": max_diff,
        "shared_trunk_speedup": speedup,
        "shared_query": {
            "cold_compile_seconds": shared_cold_s,
            "steady_median_seconds": s_med,
            "steady_distribution": shared_steady.to_seconds_dict(),
        },
        "per_case_broadcast_query": {
            "cold_compile_seconds": per_case_cold_s,
            "steady_median_seconds": p_med,
            "steady_distribution": per_case_steady.to_seconds_dict(),
        },
    }


def _run_wave1_context_cache_speedup(cfg: _ProfileConfig) -> dict[str, Any]:
    kappa = 1.3
    num_cases = cfg.wave1_cache_cases
    num_queries = cfg.wave1_cache_queries
    lift = HarmonicDiskLift(center=(0.0, 0.0), radius=1.0, max_mode=2, gate_order=1)
    identity = EllipticGreenIdentity(2, shift=kappa * kappa)
    partition = BoundaryPartition(
        prescribed={"boundary": (TraceComponent("neumann", 1, "dn_u"),)},
        unknown_encoded={"boundary": (TraceComponent("dirichlet", 0, "u"),)},
        patch_order=("boundary",),
    )
    basis = ModifiedHelmholtzRadialBasis((0.0, 0.0), 1.0, kappa, max_order=2)
    vol_quad = _disk_volume_quadrature(n_r=cfg.fonet_vol_nr, n_theta=cfg.fonet_vol_ntheta)
    bnd_quad = _disk_boundary_quadrature(n_theta=cfg.fonet_bnd_ntheta)
    prepared = prepare_global_relation(
        GlobalRelationPlan(
            green_identity=identity,
            partition=partition,
            test_basis=basis,
            lift=lift,
            volume_quadrature=vol_quad,
            boundary_quadrature={"boundary": bnd_quad},
            rule="root",
            is_linear=False,
        )
    )
    base = _make_deeponet(
        sensor_count=bnd_quad.coords.shape[0],
        latent=8,
        width=16,
        depth=2,
        source_key="dn_u",
        seed=61,
    )
    op = BoundaryCompletedOperator(
        base,
        prepared,
        MappingBoundaryDataExtractor({"dn_u": "dn_u"}),
        nonlinear_term=lambda u, x: jnp.asarray(0.2, dtype=jnp.float64) * (u * u * u),
        query_mode="point",
        solver_config=GlobalRelationSolverConfig(
            max_iterations=25, residual_tolerance=1e-12
        ),
    )
    dn_vals = (
        jr.normal(jr.key(62), (num_cases, bnd_quad.coords.shape[0]), dtype=jnp.float64)
        * 0.2
    )
    q_pts = _disk_query_points(num_queries, seed=63)
    batch = OperatorBatch(
        inputs={"dn_u": FunctionSamples(values=dn_vals)},
        queries={"query": FunctionSamples(values=None, coordinates=q_pts)},
        case_axes=("case",),
        case_shape=(num_cases,),
    )
    disk_domain = phx.domain.HyperRectangle(
        jnp.asarray([-1.0, -1.0], dtype=jnp.float64),
        jnp.asarray([1.0, 1.0], dtype=jnp.float64),
        label="x",
    )
    eval_key = jr.key(64)

    @eqx.filter_jit
    def _eval_cached(b: OperatorBatch, pts: Array) -> tuple[Array, Array]:
        ctx = prepare_operator_context(op, b, key=eval_key)
        df = ctx.domain_function(disk_domain, "x")
        lap_fn = phx.operators.laplacian(df, var="x").func
        vals = jax.vmap(ctx)(pts)
        laps = jax.vmap(lap_fn)(pts)
        return vals, laps

    @eqx.filter_jit
    def _eval_uncached(b: OperatorBatch, pts: Array) -> tuple[Array, Array]:
        ctx = OperatorContextModel(op, b)
        df = ctx.domain_function(disk_domain, "x")
        lap_fn = phx.operators.laplacian(df, var="x").func
        vals = jax.vmap(lambda pt: ctx(pt, key=eval_key))(pts)
        laps = jax.vmap(lambda pt: lap_fn(pt, key=eval_key))(pts)
        return vals, laps

    # Separate multi-chunk regime (where XLA cannot CSE across separate calls):
    # prepare context once for the batch, then evaluate K disjoint query chunks.
    num_chunks = 4
    chunks = jnp.array_split(q_pts, num_chunks, axis=0)

    @eqx.filter_jit
    def _prep_ctx(b: OperatorBatch) -> Any:
        return prepare_operator_context(op, b, key=eval_key)

    @eqx.filter_jit
    def _eval_prepared_chunk(ctx: Any, pts: Array) -> tuple[Array, Array]:
        df = ctx.domain_function(disk_domain, "x")
        lap_fn = phx.operators.laplacian(df, var="x").func
        return jax.vmap(ctx)(pts), jax.vmap(lap_fn)(pts)

    def _run_multi_chunk_cached() -> tuple[Array, Array]:
        ctx = _prep_ctx(batch)
        outs = [_eval_prepared_chunk(ctx, ch) for ch in chunks]
        return (
            jnp.concatenate([o[0] for o in outs], axis=0),
            jnp.concatenate([o[1] for o in outs], axis=0),
        )

    def _run_multi_chunk_uncached() -> tuple[Array, Array]:
        outs = [_eval_uncached(batch, ch) for ch in chunks]
        return (
            jnp.concatenate([o[0] for o in outs], axis=0),
            jnp.concatenate([o[1] for o in outs], axis=0),
        )

    (v_cached, l_cached), cached_cold_s, cached_steady = _measure_cold_and_steady(
        lambda: _eval_cached(batch, q_pts), cfg.warm_repeats
    )
    (v_uncached, l_uncached), uncached_cold_s, uncached_steady = _measure_cold_and_steady(
        lambda: _eval_uncached(batch, q_pts), cfg.warm_repeats
    )
    (vm_cached, lm_cached), mc_cached_cold_s, mc_cached_steady = _measure_cold_and_steady(
        _run_multi_chunk_cached, cfg.warm_repeats
    )
    (
        (vm_uncached, lm_uncached),
        mc_uncached_cold_s,
        mc_uncached_steady,
    ) = _measure_cold_and_steady(_run_multi_chunk_uncached, cfg.warm_repeats)

    c_med = cached_steady.median_seconds
    u_med = uncached_steady.median_seconds
    mc_c_med = mc_cached_steady.median_seconds
    mc_u_med = mc_uncached_steady.median_seconds
    cold_speedup = (
        None if cached_cold_s <= 0.0 else float(uncached_cold_s / cached_cold_s)
    )
    multi_chunk_speedup = (
        None
        if mc_c_med is None or mc_u_med is None or mc_c_med <= 0.0
        else mc_u_med / mc_c_med
    )
    return {
        "num_cases": num_cases,
        "num_collocation_points": num_queries,
        "num_chunks": num_chunks,
        "max_value_equivalence_diff": float(jnp.max(jnp.abs(v_cached - v_uncached))),
        "max_laplacian_equivalence_diff": float(jnp.max(jnp.abs(l_cached - l_uncached))),
        "multi_chunk_value_equivalence_diff": float(
            jnp.max(jnp.abs(vm_cached - vm_uncached))
        ),
        "multi_chunk_laplacian_equivalence_diff": float(
            jnp.max(jnp.abs(lm_cached - lm_uncached))
        ),
        "single_jit_cold_compile_speedup": cold_speedup,
        "multi_chunk_steady_speedup": multi_chunk_speedup,
        "prepared_context_cached": {
            "cold_compile_seconds": cached_cold_s,
            "steady_median_seconds": c_med,
            "steady_distribution": cached_steady.to_seconds_dict(),
        },
        "per_point_uncached": {
            "cold_compile_seconds": uncached_cold_s,
            "steady_median_seconds": u_med,
            "steady_distribution": uncached_steady.to_seconds_dict(),
        },
        "multi_chunk_prepared_cached": {
            "cold_compile_seconds": mc_cached_cold_s,
            "steady_median_seconds": mc_c_med,
            "steady_distribution": mc_cached_steady.to_seconds_dict(),
        },
        "multi_chunk_uncached": {
            "cold_compile_seconds": mc_uncached_cold_s,
            "steady_median_seconds": mc_u_med,
            "steady_distribution": mc_uncached_steady.to_seconds_dict(),
        },
    }


def _benchmark_fonet_and_wave1(cfg: _ProfileConfig) -> dict[str, Any]:
    return {
        "fonet_deeponet_disk_neumann": _run_fonet_deeponet(cfg),
        "fonet_fno_disk_grid": _run_fonet_fno_grid(cfg),
        "wave1_shared_trunk_speedup": _run_wave1_shared_trunk_speedup(cfg),
        "wave1_context_cache_speedup": _run_wave1_context_cache_speedup(cfg),
    }


# ---------------------------------------------------------------------------
# Benchmark 6: Arbitrary Non-Convex & 3D Mesh Calderón BEM Bridge
# ---------------------------------------------------------------------------


def _subdivide_polygon(corners: list[tuple[float, float]], per_edge: int) -> np.ndarray:
    points: list[np.ndarray] = []
    count = len(corners)
    for idx in range(count):
        start = np.asarray(corners[idx], dtype=np.float64)
        stop = np.asarray(corners[(idx + 1) % count], dtype=np.float64)
        for step in range(per_edge):
            points.append(start + (step / per_edge) * (stop - start))
    return np.asarray(points, dtype=np.float64)


def _gl_box_2d(
    x0: float, x1: float, y0: float, y1: float, nx: int, ny: int
) -> tuple[np.ndarray, np.ndarray]:
    x, wx = _gl_interval(x0, x1, nx)
    y, wy = _gl_interval(y0, y1, ny)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    weights = wx[:, None] * wy[None, :]
    coords = np.stack((xx.ravel(), yy.ravel()), axis=-1).astype(np.float64)
    return coords, weights.ravel().astype(np.float64)


def _gl_boxes_2d(
    boxes: list[tuple[float, float, float, float]], n_per_axis: int
) -> tuple[np.ndarray, np.ndarray]:
    coords_list: list[np.ndarray] = []
    weights_list: list[np.ndarray] = []
    for box in boxes:
        c, w = _gl_box_2d(*box, n_per_axis, n_per_axis)
        coords_list.append(c)
        weights_list.append(w)
    return np.concatenate(coords_list, axis=0), np.concatenate(weights_list, axis=0)


def _l_shape_vertices(per_edge: int) -> np.ndarray:
    return _subdivide_polygon(
        [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0), (1.0, 2.0), (0.0, 2.0)],
        per_edge,
    )


def _l_shape_mixed_partition(per_edge: int) -> CalderonBoundaryPartition:
    n_total = 6 * per_edge
    dir_panels = list(range(0, 2 * per_edge)) + list(range(5 * per_edge, 6 * per_edge))
    neu_panels = list(range(2 * per_edge, 5 * per_edge))
    enc_verts = list(range(2 * per_edge + 1, 5 * per_edge))
    pre_verts = [v for v in range(n_total) if v not in enc_verts]
    return CalderonBoundaryPartition(
        n_total,
        n_total,
        prescribed_dirichlet=pre_verts,
        unknown_encoded_dirichlet=enc_verts,
        prescribed_neumann=neu_panels,
        unknown_auxiliary_neumann=dir_panels,
    )


def _square_ccw(half: float, per_edge: int) -> np.ndarray:
    return _subdivide_polygon(
        [(-half, -half), (half, -half), (half, half), (-half, half)], per_edge
    )


def _cube_mesh() -> tuple[np.ndarray, np.ndarray]:
    vertices = np.asarray(
        [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    faces = np.asarray(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int32,
    )
    return vertices, faces


def _cube_volume_quadrature(n_per_axis: int) -> tuple[np.ndarray, np.ndarray]:
    t, w = np.polynomial.legendre.leggauss(n_per_axis)
    xx, yy, zz = np.meshgrid(t, t, t, indexing="ij")
    coords = np.stack((xx.ravel(), yy.ravel(), zz.ravel()), axis=-1).astype(np.float64)
    weights = (w[:, None, None] * w[None, :, None] * w[None, None, :]).ravel()
    return coords, weights.astype(np.float64)


def _run_calderon_l_shape(cfg: _ProfileConfig) -> dict[str, Any]:
    per_edge = cfg.l_shape_per_edge
    curve = ClosedPolygonalCurve2D(
        _l_shape_vertices(per_edge), source_id=f"bench-l-shape-{per_edge}"
    )
    galerkin, gal_s = measure_synchronized(
        lambda: prepare_scalar_laplace_galerkin_2d(curve)
    )
    vol_coords, vol_weights = _gl_boxes_2d(
        [(0.0, 1.0, 0.0, 1.0), (1.0, 2.0, 0.0, 1.0), (0.0, 1.0, 1.0, 2.0)],
        n_per_axis=cfg.l_shape_vol_n,
    )
    partition = _l_shape_mixed_partition(per_edge)
    lift = HarmonicDiskLift(center=(0.75, 0.75), radius=2.0, max_mode=1)
    plan = CalderonGlobalRelationPlan(
        geometry_kind="polygon-2d",
        galerkin_2d=galerkin,
        partition=partition,
        lift=lift,
        volume_coords=vol_coords,
        volume_weights=vol_weights,
        rule="least-squares",
        is_linear=False,
        verify_gate=False,
    )
    bridge_ev = audit_calderon_bridge(plan, tolerance=1e-10)
    prepared, gr_prep_s = measure_synchronized(
        lambda: prepare_calderon_global_relation(plan)
    )

    z_exact = jnp.asarray([0.4, 0.8, -0.6], dtype=jnp.float64)

    def _u_exact(pts: Array) -> Array:
        return lift.evaluate(pts, z_exact, {})

    def _nl_cubic(u: Array, pts: Array) -> Array:
        u_ref = _u_exact(pts)
        return jnp.asarray(0.5, dtype=jnp.float64) * (u**3 - u_ref**3)

    verts_pre = jnp.asarray(
        np.asarray(galerkin.curve.vertices, dtype=np.float64)[
            list(partition.prescribed_dirichlet)
        ],
        dtype=jnp.float64,
    )
    normals_pre = jnp.asarray(
        np.asarray(galerkin.curve.normals, dtype=np.float64)[
            list(partition.prescribed_neumann)
        ],
        dtype=jnp.float64,
    )
    g_pre = _u_exact(verts_pre)
    h_pre = (
        jnp.asarray(0.4, dtype=jnp.float64) * normals_pre[:, 0]
        - jnp.asarray(0.3, dtype=jnp.float64) * normals_pre[:, 1]
    )
    bd: dict[str, Any] = {"prescribed_dirichlet": g_pre, "prescribed_neumann": h_pre}
    v_zero = jnp.zeros((vol_coords.shape[0],), dtype=jnp.float64)
    jit_solve = eqx.filter_jit(
        lambda v_vol: solve_global_relation(prepared, v_vol, _nl_cubic, bd)
    )
    sol, cold_s, steady = _measure_cold_and_steady(
        lambda: jit_solve(v_zero), cfg.warm_repeats
    )
    probe = jnp.asarray(vol_coords, dtype=jnp.float64)
    field_err = lift.evaluate(probe, sol.z, {}) - _u_exact(probe)
    return {
        "geometry_kind": "polygon-2d",
        "per_edge_panels": per_edge,
        "panel_count": bridge_ev.panel_count,
        "boundary_dofs": bridge_ev.boundary_dofs,
        "equation_count": bridge_ev.equation_count,
        "identity_certified": bool(bridge_ev.identity_certified),
        "constant_harmonic_defect": float(bridge_ev.constant_harmonic_defect),
        "linear_harmonic_defect": float(bridge_ev.linear_harmonic_defect),
        "cond_K": _json_float(prepared.cond_K),
        "gr_residual_norm": float(sol.evidence.residual_norm),
        "z_recovery_error": float(jnp.linalg.norm(sol.z - z_exact)),
        "field_l2_error": float(jnp.sqrt(jnp.mean(field_err * field_err))),
        "field_linf_error": float(jnp.max(jnp.abs(field_err))),
        "offline_galerkin_seconds": gal_s,
        "offline_gr_prep_seconds": gr_prep_s,
        "timing": _timing_record(
            offline_prep_seconds=gal_s + gr_prep_s,
            cold_compile_seconds=cold_s,
            steady=steady,
        ),
    }


def _run_calderon_polygonal_annulus(cfg: _ProfileConfig) -> dict[str, Any]:
    outer_half, inner_half = 2.0, 0.5
    per_edge = cfg.annulus_per_edge
    outer = _square_ccw(outer_half, per_edge=per_edge)
    inner = _square_ccw(inner_half, per_edge=per_edge)[::-1].copy()
    xs = [(-outer_half, -inner_half), (-inner_half, inner_half), (inner_half, outer_half)]
    ys = [(-outer_half, -inner_half), (-inner_half, inner_half), (inner_half, outer_half)]
    boxes = [
        (x0, x1, y0, y1)
        for ix, (x0, x1) in enumerate(xs)
        for iy, (y0, y1) in enumerate(ys)
        if not (ix == 1 and iy == 1)
    ]
    vol_coords, vol_weights = _gl_boxes_2d(boxes, n_per_axis=cfg.annulus_vol_n)
    n_o = outer.shape[0]
    n_tot = n_o + inner.shape[0]
    partition = CalderonBoundaryPartition(
        n_tot,
        n_tot,
        prescribed_dirichlet=range(0, n_o),
        unknown_encoded_dirichlet=range(n_o, n_tot),
        prescribed_neumann=range(n_o, n_tot),
        unknown_auxiliary_neumann=range(0, n_o),
    )
    lift = _AnnulusLogHarmonicLift(outer_half=outer_half, inner_half=inner_half)
    plan = CalderonGlobalRelationPlan(
        geometry_kind="multi-polygon-2d",
        outer_vertices_2d=outer,
        hole_vertices_2d=(inner,),
        partition=partition,
        lift=lift,
        volume_coords=vol_coords,
        volume_weights=vol_weights,
        rule="least-squares",
        is_linear=True,
    )
    bridge_ev = audit_calderon_bridge(plan, tolerance=1e-10)
    prepared, offline_prep_s = measure_synchronized(
        lambda: prepare_calderon_global_relation(plan)
    )

    # Poisson on annulus: u = 0.2 + 0.5*log(r) + 0.3*x - 0.2*y + 0.25*(x^2 + y^2)
    z_pois = jnp.asarray([0.2, 0.5, 0.3, -0.2], dtype=jnp.float64)

    def _u_part(pts: Array) -> Array:
        return jnp.asarray(0.25, dtype=jnp.float64) * (
            pts[..., 0] ** 2 + pts[..., 1] ** 2
        )

    def _u_pois(pts: Array) -> Array:
        return lift.evaluate(pts, z_pois, {"particular_fn": _u_part})

    def _dn_pois(pts: Array, normals: Array) -> Array:
        r_sq = pts[:, 0] ** 2 + pts[:, 1] ** 2
        gx = (
            jnp.asarray(0.5, dtype=jnp.float64) * pts[:, 0] / r_sq
            + jnp.asarray(0.3, dtype=jnp.float64)
            + jnp.asarray(0.5, dtype=jnp.float64) * pts[:, 0]
        )
        gy = (
            jnp.asarray(0.5, dtype=jnp.float64) * pts[:, 1] / r_sq
            - jnp.asarray(0.2, dtype=jnp.float64)
            + jnp.asarray(0.5, dtype=jnp.float64) * pts[:, 1]
        )
        return gx * normals[:, 0] + gy * normals[:, 1]

    def _q_const(u: Array, pts: Array) -> Array:
        del pts
        return jnp.ones_like(u)

    bd: dict[str, Any] = {
        "prescribed_dirichlet": _u_pois,
        "prescribed_neumann": _dn_pois,
        "particular_fn": _u_part,
    }
    v_zero = jnp.zeros((vol_coords.shape[0],), dtype=jnp.float64)
    jit_solve = eqx.filter_jit(
        lambda v_vol: solve_global_relation(prepared, v_vol, _q_const, bd)
    )
    sol, cold_s, steady = _measure_cold_and_steady(
        lambda: jit_solve(v_zero), cfg.warm_repeats
    )
    probe = jnp.asarray(vol_coords, dtype=jnp.float64)
    field_err = lift.evaluate(probe, sol.z, {"particular_fn": _u_part}) - _u_pois(probe)
    return {
        "geometry_kind": "multi-polygon-2d",
        "per_edge_panels": per_edge,
        "panel_count": bridge_ev.panel_count,
        "boundary_dofs": bridge_ev.boundary_dofs,
        "equation_count": bridge_ev.equation_count,
        "identity_certified": bool(bridge_ev.identity_certified),
        "constant_harmonic_defect": float(bridge_ev.constant_harmonic_defect),
        "linear_harmonic_defect": float(bridge_ev.linear_harmonic_defect),
        "cond_K": _json_float(prepared.cond_K),
        "gr_residual_norm": float(sol.evidence.residual_norm),
        "z_recovery_error": float(jnp.linalg.norm(sol.z - z_pois)),
        "field_l2_error": float(jnp.sqrt(jnp.mean(field_err * field_err))),
        "field_linf_error": float(jnp.max(jnp.abs(field_err))),
        "timing": _timing_record(
            offline_prep_seconds=offline_prep_s,
            cold_compile_seconds=cold_s,
            steady=steady,
        ),
    }


def _run_calderon_3d_cube(kappa: float, cfg: _ProfileConfig) -> dict[str, Any]:
    verts, faces = _cube_mesh()
    region = MeshRegion(
        jnp.asarray(verts, dtype=jnp.float64), jnp.asarray(faces, dtype=jnp.int32)
    )
    kernel = (
        ScalarKernelFamily3D.laplace()
        if kappa == 0.0
        else ScalarKernelFamily3D.modified_helmholtz(kappa)
    )
    policy = LaplaceSingleLayerDP0GalerkinPolicy3D(
        regular_order=cfg.cube_bem_order,
        singular_order=cfg.cube_bem_order,
        near_order=cfg.cube_bem_order,
        near_ratio=1.0,
        absolute_tolerance=1.0e-1,
        relative_tolerance=1.0e-1,
        target_block_size=4,
        source_block_size=4,
    )
    closed_3d, cald_s = measure_synchronized(
        lambda: prepare_closed_scalar_calderon_3d(region, kernel=kernel, policy=policy)
    )
    n_verts = closed_3d.calderon.spaces.vertex_count
    n_faces = closed_3d.calderon.spaces.face_count
    vol_coords, vol_weights = _cube_volume_quadrature(cfg.cube_vol_n)
    lift = HarmonicBallLift(center=(0.0, 0.0, 0.0), radius=2.0, max_degree=1)

    if kappa == 0.0:
        partition = CalderonBoundaryPartition(
            n_verts,
            n_faces,
            prescribed_dirichlet=(0, 1, 2),
            unknown_encoded_dirichlet=(3, 4, 5, 6, 7),
            prescribed_neumann=range(2, n_faces),
            unknown_auxiliary_neumann=(0, 1),
        )
        z_exact = jnp.asarray([0.5, 0.8, -0.6, 0.4], dtype=jnp.float64)
        cubic_c = 0.25
        audit_tol = 1e-3
    else:
        partition = CalderonBoundaryPartition(
            n_verts,
            n_faces,
            unknown_encoded_dirichlet=range(n_verts),
            prescribed_neumann=range(n_faces),
        )
        z_exact = jnp.asarray([0.6, 0.5, -0.4, 0.3], dtype=jnp.float64)
        cubic_c = 0.20
        audit_tol = 5e-3

    plan = CalderonGlobalRelationPlan(
        geometry_kind="surface-mesh-3d",
        calderon_3d=closed_3d,
        partition=partition,
        lift=lift,
        volume_coords=vol_coords,
        volume_weights=vol_weights,
        include_adjoint_double_layer=True,
        rule="least-squares",
        is_linear=False,
        verify_gate=False,
    )
    bridge_ev = audit_calderon_bridge(plan, tolerance=audit_tol)
    prepared, gr_prep_s = measure_synchronized(
        lambda: prepare_calderon_global_relation(plan)
    )

    sigma = kappa * kappa

    def _u_exact(pts: Array) -> Array:
        return lift.evaluate(pts, z_exact, {})

    def _nl_cube(u: Array, pts: Array) -> Array:
        u_ref = _u_exact(pts)
        forcing = jnp.asarray(sigma, dtype=jnp.float64) * u_ref + jnp.asarray(
            cubic_c, dtype=jnp.float64
        ) * (u_ref**3)
        return jnp.asarray(cubic_c, dtype=jnp.float64) * (u**3) - forcing

    def _dn_exact(pts: Array, normals: Array) -> Array:
        del pts
        grad_basis = lift.basis_traces(jnp.zeros_like(normals), normals, ("neumann",))[
            "neumann"
        ]
        return grad_basis @ z_exact

    if kappa == 0.0:
        bd: dict[str, Any] = {
            "prescribed_dirichlet": _u_exact,
            "prescribed_neumann": _dn_exact,
        }
    else:
        tris = verts[faces]
        cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        face_normals = jnp.asarray(
            cross / np.linalg.norm(cross, axis=1, keepdims=True), dtype=jnp.float64
        )
        h_exact = _dn_exact(jnp.zeros_like(face_normals), face_normals)
        bd = {"prescribed_neumann": h_exact}

    v_zero = jnp.zeros((vol_coords.shape[0],), dtype=jnp.float64)
    jit_solve = eqx.filter_jit(
        lambda v_vol: solve_global_relation(prepared, v_vol, _nl_cube, bd)
    )
    sol, cold_s, steady = _measure_cold_and_steady(
        lambda: jit_solve(v_zero), cfg.warm_repeats
    )
    probe = jnp.asarray(vol_coords, dtype=jnp.float64)
    field_err = lift.evaluate(probe, sol.z, {}) - _u_exact(probe)
    return {
        "geometry_kind": "surface-mesh-3d",
        "kernel_family": bridge_ev.kernel_family,
        "kappa": kappa,
        "panel_count": bridge_ev.panel_count,
        "boundary_dofs": bridge_ev.boundary_dofs,
        "equation_count": bridge_ev.equation_count,
        "identity_certified": bool(bridge_ev.identity_certified),
        "constant_harmonic_defect": float(bridge_ev.constant_harmonic_defect),
        "linear_harmonic_defect": float(bridge_ev.linear_harmonic_defect),
        "cond_K": _json_float(prepared.cond_K),
        "gr_residual_norm": float(sol.evidence.residual_norm),
        "z_recovery_error": float(jnp.linalg.norm(sol.z - z_exact)),
        "field_l2_error": float(jnp.sqrt(jnp.mean(field_err * field_err))),
        "field_linf_error": float(jnp.max(jnp.abs(field_err))),
        "offline_calderon_3d_seconds": cald_s,
        "offline_gr_prep_seconds": gr_prep_s,
        "timing": _timing_record(
            offline_prep_seconds=cald_s + gr_prep_s,
            cold_compile_seconds=cold_s,
            steady=steady,
        ),
    }


def _benchmark_calderon_bem_bridge(cfg: _ProfileConfig) -> dict[str, Any]:
    return {
        "l_shape_polygon_2d": _run_calderon_l_shape(cfg),
        "polygonal_annulus_multi_polygon_2d": _run_calderon_polygonal_annulus(cfg),
        "cube_surface_mesh_3d_laplace": _run_calderon_3d_cube(0.0, cfg),
        "cube_surface_mesh_3d_modified_helmholtz": _run_calderon_3d_cube(0.7, cfg),
    }


# ---------------------------------------------------------------------------
# Suite Entrypoint & CLI
# ---------------------------------------------------------------------------


def run_benchmarks(profile: BenchmarkProfile) -> dict[str, Any]:
    """Run all six phase-separated Global Relation completion benchmarks."""
    cfg = _profile_config(profile)
    b1, t1 = measure_synchronized(lambda: _benchmark_stationary_2d_disk(cfg))
    b2, t2 = measure_synchronized(lambda: _benchmark_oscillatory_2d_square(cfg))
    b3, t3 = measure_synchronized(lambda: _benchmark_3d_ball_elliptic(cfg))
    b4, t4 = measure_synchronized(lambda: _benchmark_evolution(cfg))
    b5, t5 = measure_synchronized(lambda: _benchmark_fonet_and_wave1(cfg))
    b6, t6 = measure_synchronized(lambda: _benchmark_calderon_bem_bridge(cfg))
    return {
        "benchmark": "global-relation-completion",
        "profile": profile,
        "units": {"durations": "seconds", "throughput": "cases_per_second"},
        "environment": capture_environment().to_dict(),
        "section_wall_seconds": {
            "stationary_2d_disk_elliptic": t1,
            "oscillatory_2d_square": t2,
            "ball_3d_elliptic": t3,
            "evolution_stage_and_spacetime": t4,
            "fonet_and_wave1_caching": t5,
            "calderon_bem_bridge": t6,
            "total": t1 + t2 + t3 + t4 + t5 + t6,
        },
        "benchmarks": {
            "stationary_2d_disk_elliptic": b1,
            "oscillatory_2d_square": b2,
            "ball_3d_elliptic": b3,
            "evolution_stage_and_spacetime": b4,
            "fonet_and_wave1_caching": b5,
            "calderon_bem_bridge": b6,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Phase-separated scientific benchmark suite for Phydrax "
            "Global Relation boundary completion."
        )
    )
    parser.add_argument(
        "--profile",
        type=str,
        default="quick",
        choices=("quick", "full"),
        help="Benchmark profile controlling resolution, iterations, and repeats.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write deterministic sorted JSON output atomically.",
    )
    args = parser.parse_args()
    profile = pxtyping.parse(args.profile, BenchmarkProfile, "profile")
    payload = run_benchmarks(profile)
    if args.output is not None:
        write_json_atomic(args.output, payload)
    print(json.dumps(payload, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
