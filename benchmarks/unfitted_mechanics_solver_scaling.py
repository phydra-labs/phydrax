#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Phase-separated solver scaling benchmarks for unfitted mechanics, AMG, and design.

Measures plan/setup, symbolic assembly, numeric refresh, compilation, and solve
phases alongside numerical quality, iteration count, and fidelity evidence across
four workloads:

1. Sparse MPC & nonlinear CSR tangent refresh on 3D Q1 decoupled neo-Hookean
   elasticity with combined Dirichlet and hanging-node multi-point constraints
   (``plan_finite_element_tangent`` + ``refresh_finite_element_tangent`` vs
   matrix-free AD Newton-Krylov).
2. Nodal-block SA-AMG (``block_size=3`` with 6 rigid-body near-nullspace modes)
   vs scalar SA-AMG (``block_size=1``) on 3D Q1 linear elasticity, both
   un-equilibrated and with ``EquilibrationPolicy("symmetric-jacobi")``.
3. Sharp CutFEM + ghost penalty (``SharpMeasureFidelity.EXACT``) vs diffuse
   Nitsche (``SharpMeasureFidelity.UNQUALIFIED``) on a curved unfitted 2D
   Poisson disk across two mesh resolutions.
4. Pullback-metric natural gradient reusing a single ``PreparedLinearization``
   across CG iterations vs a naive repeated-VJP Gauss-Newton baseline.

Run directly on CPU:
    .venv/bin/python benchmarks/unfitted_mechanics_solver_scaling.py
    .venv/bin/python benchmarks/unfitted_mechanics_solver_scaling.py --quick
    .venv/bin/python benchmarks/unfitted_mechanics_solver_scaling.py \\
        --profile standard --output /tmp/scaling.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, assert_never, get_args, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

import phydrax as phx
from benchmarks._io import write_json_atomic
from benchmarks._runtime import (
    benchmark_driver_fingerprint,
    capture_environment,
    logical_array_bytes,
    measure_host,
    measure_lower_and_compile,
    measure_repeated,
    measure_synchronized,
    synchronize,
)
from phydrax.applications.solid_mechanics import neo_hookean_form, NeoHookeanParameters
from phydrax.discretization import (
    CellBlock,
    CellMesh,
    CutCellStatus,
    CutFiniteElementPlan,
    DiffuseDomainPlan,
    evaluate_diffuse_fields_at_points,
    FiniteElementDiscretization,
    FiniteElementFieldSpec,
    FiniteElementPlan,
    lagrange_element,
    prepare_cut_finite_element_plan,
    trim_inactive_cells,
    TrimmedMeshPlan,
)
from phydrax.equations.fem import (
    diffusion_nitsche_flux,
    ExteriorNitscheAction,
    GhostPenaltyFacetAction,
    linear_elasticity_form,
    plan_finite_element_tangent,
    PreparedFiniteElementTangent,
    refresh_finite_element_tangent,
)
from phydrax.geometry import SharpMeasureFidelity
from phydrax.typing import parse


la = phx.linalg

type BenchmarkProfile = Literal["quick", "standard"]
type SuiteName = Literal[
    "sparse_mpc_newton",
    "nodal_block_amg",
    "unfitted_cut_vs_diffuse",
    "pullback_natural_gradient",
]
type EquilibrationVariant = Literal["none", "symmetric-jacobi"]


@dataclass(frozen=True, slots=True)
class _ProfileConfig:
    suite1_cells: tuple[int, int, int]
    suite2_cells: tuple[int, int, int]
    suite3_resolutions: tuple[int, int]
    suite4_shapes: tuple[tuple[int, int, int], ...]
    warmup: int
    repeats: int


@dataclass(frozen=True, slots=True)
class _CSRNewtonMetrics:
    symbolic_tangent_plan_seconds: float
    symbolic_lu_plan_seconds: float
    symbolic_assembly_seconds: float
    jit_compile_seconds: float
    numeric_refresh_total_seconds: float
    numeric_refresh_per_step_seconds: float
    numeric_refresh_count: int
    solve_total_seconds: float
    solve_per_step_seconds: float
    steady_newton_total_seconds: float
    newton_iterations: int
    initial_residual_norm: float
    final_residual_norm: float
    pattern_preserved: bool
    csr_nnz: int
    converged: bool


@dataclass(frozen=True, slots=True)
class _MFNewtonMetrics:
    symbolic_assembly_seconds: float
    jit_compile_seconds: float
    numeric_refresh_total_seconds: float
    solve_total_seconds: float
    solve_per_step_seconds: float
    steady_newton_total_seconds: float
    newton_iterations: int
    total_krylov_iterations: int
    krylov_iterations_per_step: list[int]
    initial_residual_norm: float
    final_residual_norm: float
    converged: bool


@dataclass(frozen=True, slots=True)
class _AMGVariantMetrics:
    block_size: int
    near_nullspace_modes: int
    equilibration: str
    setup_seconds: float
    solve_seconds: float
    operator_complexity: float | None
    grid_complexity: float
    level_dimensions: list[int]
    pcg_iterations: int
    final_relative_residual: float
    equilibration_materialization_bytes: int
    converged: bool


@dataclass(frozen=True, slots=True)
class _UnfittedCaseMetrics:
    formulation: str
    fidelity: str
    resolution: int
    mesh_spacing: float
    active_dofs: int
    csr_nnz: int
    plan_setup_seconds: float
    symbolic_assembly_seconds: float
    solve_seconds: float
    l2_error: float
    condition_estimate: float
    minimum_eigenvalue: float
    converged: bool
    diffuse_bandwidth: float | None = None


def _profile_config(profile: BenchmarkProfile, /) -> _ProfileConfig:
    match profile:
        case "quick":
            return _ProfileConfig(
                suite1_cells=(4, 2, 2),
                suite2_cells=(6, 4, 4),
                suite3_resolutions=(8, 16),
                suite4_shapes=((32, 128, 1024),),
                warmup=1,
                repeats=3,
            )
        case "standard":
            return _ProfileConfig(
                suite1_cells=(4, 2, 2),
                suite2_cells=(8, 5, 5),
                suite3_resolutions=(8, 16),
                suite4_shapes=((32, 128, 1024), (64, 256, 2048)),
                warmup=2,
                repeats=5,
            )
        case _ as unreachable:
            assert_never(unreachable)


def _require_array(value: object, name: str, /) -> Array:
    if not isinstance(value, Array):
        raise TypeError(f"{name} must be a JAX Array, got {type(value).__name__}.")
    return value


def _l2_norm(value: Array, /) -> float:
    return float(jnp.sqrt(jnp.sum(value * value)))


def _hex_beam_mesh(
    cells: tuple[int, int, int],
    lengths: tuple[float, float, float],
    *,
    graded_x: bool = False,
) -> CellMesh:
    """Build a structured 3D hexahedral mesh on ``[0, Lx] x [0, Ly] x [0, Lz]``."""
    nx, ny, nz = cells
    lx, ly, lz = lengths
    tx = np.linspace(0.0, 1.0, nx + 1, dtype=np.float64)
    xs = lx * (0.2 * tx + 0.8 * (tx**2)) if graded_x else lx * tx
    ys = np.linspace(0.0, ly, ny + 1, dtype=np.float64)
    zs = np.linspace(0.0, lz, nz + 1, dtype=np.float64)
    points = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape((-1, 3))
    grid_idx = np.arange((nx + 1) * (ny + 1) * (nz + 1), dtype=np.int32).reshape(
        (nx + 1, ny + 1, nz + 1)
    )
    connectivity = np.stack(
        (
            grid_idx[:-1, :-1, :-1].ravel(),
            grid_idx[1:, :-1, :-1].ravel(),
            grid_idx[1:, 1:, :-1].ravel(),
            grid_idx[:-1, 1:, :-1].ravel(),
            grid_idx[:-1, :-1, 1:].ravel(),
            grid_idx[1:, :-1, 1:].ravel(),
            grid_idx[1:, 1:, 1:].ravel(),
            grid_idx[:-1, 1:, 1:].ravel(),
        ),
        axis=-1,
    )
    return CellMesh(
        points, (CellBlock("cells", "hexahedron", connectivity.astype(np.int32)),)
    )


def _tri_square_mesh(count: int, low: float = -1.0, high: float = 1.0) -> CellMesh:
    """Build a structured 2D triangular mesh on ``[low, high]^2``."""
    axis = np.linspace(low, high, count + 1, dtype=np.float64)
    points = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape((-1, 2))
    idx = np.arange((count + 1) ** 2, dtype=np.int32).reshape((count + 1, count + 1))
    a = idx[:-1, :-1].ravel()
    b = idx[1:, :-1].ravel()
    c = idx[1:, 1:].ravel()
    d = idx[:-1, 1:].ravel()
    cells = np.concatenate((np.stack((a, b, c), -1), np.stack((a, c, d), -1)), axis=0)
    return CellMesh.from_triangles(
        jnp.asarray(points, dtype=jnp.float64), jnp.asarray(cells, dtype=np.int32)
    )


# ---------------------------------------------------------------------------
# Suite 1: Sparse MPC & Nonlinear CSR Tangent Refresh
# ---------------------------------------------------------------------------


def _hanging_slave_table(
    grid_idx: np.ndarray,
    mid_x: int,
    ny: int,
    nz: int,
) -> dict[int, tuple[tuple[int, float], ...]]:
    """Map interior-plane hanging slave vertices to master vertex weights."""
    slaves: dict[int, tuple[tuple[int, float], ...]] = {}
    for j in range(ny + 1):
        for k in range(nz + 1):
            node = int(grid_idx[mid_x, j, k])
            if j % 2 == 1 and k % 2 == 0:
                slaves[node] = (
                    (int(grid_idx[mid_x, j - 1, k]), 0.5),
                    (int(grid_idx[mid_x, j + 1, k]), 0.5),
                )
            elif j % 2 == 0 and k % 2 == 1:
                slaves[node] = (
                    (int(grid_idx[mid_x, j, k - 1]), 0.5),
                    (int(grid_idx[mid_x, j, k + 1]), 0.5),
                )
            elif j % 2 == 1 and k % 2 == 1:
                slaves[node] = (
                    (int(grid_idx[mid_x, j - 1, k - 1]), 0.25),
                    (int(grid_idx[mid_x, j + 1, k - 1]), 0.25),
                    (int(grid_idx[mid_x, j - 1, k + 1]), 0.25),
                    (int(grid_idx[mid_x, j + 1, k + 1]), 0.25),
                )
    return slaves


def _build_hanging_node_mpc(
    space: FiniteElementDiscretization,
    cells: tuple[int, int, int],
) -> tuple[la.ConstraintMap, int, dict[int, tuple[tuple[int, float], ...]]]:
    """Build combined x=0 Dirichlet clamp + interior-plane 2:1 hanging-node MPC."""
    nx, ny, nz = cells
    if ny % 2 != 0 or nz % 2 != 0:
        raise ValueError("Hanging-node MPC plane requires even ny and nz cell counts.")
    grid_idx = np.arange((nx + 1) * (ny + 1) * (nz + 1), dtype=np.int32).reshape(
        (nx + 1, ny + 1, nz + 1)
    )
    clamped: set[int] = set(grid_idx[0, :, :].ravel().tolist())
    slaves = _hanging_slave_table(grid_idx, nx // 2, ny, nz)

    node_count = space.mesh.coordinates.shape[0]
    masters = [
        node for node in range(node_count) if node not in clamped and node not in slaves
    ]
    master_col = {node: col for col, node in enumerate(masters)}

    src_cols: list[int] = []
    tgt_rows: list[int] = []
    weights: list[float] = []
    for master in masters:
        col = master_col[master]
        for comp in range(3):
            src_cols.append(3 * col + comp)
            tgt_rows.append(3 * master + comp)
            weights.append(1.0)
    for slave, terms in slaves.items():
        for master, weight in terms:
            col = master_col[master]
            for comp in range(3):
                src_cols.append(3 * col + comp)
                tgt_rows.append(3 * slave + comp)
                weights.append(weight)

    full_space = space.field_spaces[0].vector_space
    reduced_space = la.ArraySpace((3 * len(masters),), dtype=jnp.float64)
    prolongation = phx.sparse.SparseCoordinateOperator(
        phx.sparse.EdgeRelation(
            np.asarray(src_cols, dtype=np.int32),
            np.asarray(tgt_rows, dtype=np.int32),
            source_size=3 * len(masters),
            target_size=3 * node_count,
        ),
        jnp.asarray(weights, dtype=jnp.float64),
        source=reduced_space,
        target=full_space,
    )
    constraint_map = la.ConstraintMap(full_space, reduced_space, prolongation)
    if constraint_map.coordinate_selection() is not None:
        raise RuntimeError(
            "Hanging-node MPC unexpectedly collapsed to a pure coordinate selection."
        )
    return constraint_map, len(masters), slaves


def _verify_hanging_constraints(
    expanded_displacement: np.ndarray,
    slaves: dict[int, tuple[tuple[int, float], ...]],
) -> float:
    max_error = 0.0
    for slave, terms in slaves.items():
        target = np.zeros((3,), dtype=np.float64)
        for master, weight in terms:
            target = target + weight * expanded_displacement[master]
        err = float(np.max(np.abs(expanded_displacement[slave] - target)))
        max_error = max(max_error, err)
    return max_error


def _run_csr_refresh_newton(
    problem: phx.equations.CompiledFiniteElementProblem,
    residual_fn: Callable[[Array], Array],
    tolerance: float,
    max_steps: int,
) -> tuple[Array, _CSRNewtonMetrics]:
    """Run Newton using cached symbolic CSR tangent plan + O(nnz) numeric refresh."""
    u0 = _require_array(problem.state_space.zeros(), "u0")
    prepared, tangent_plan_seconds = measure_synchronized(
        lambda: plan_finite_element_tangent(problem, u0)
    )
    lu_policy = la.SparseFactorizationPolicy("lu", ordering="nested-dissection")
    lu_plan, lu_plan_seconds = measure_host(
        lambda: la.prepare_sparse_factorization(prepared.operator, lu_policy)
    )

    def refresh_step(
        state_prep: PreparedFiniteElementTangent, u_val: Array
    ) -> PreparedFiniteElementTangent:
        return refresh_finite_element_tangent(state_prep, problem, u_val)

    def factor_solve_step(values: Array, rhs_val: Array) -> Array:
        return (
            la.refresh_sparse_factorization_values(lu_plan, values).solve(rhs_val).value
        )

    refresh_jit = eqx.filter_jit(refresh_step)
    solve_jit = eqx.filter_jit(factor_solve_step)

    compile_started = time.perf_counter()
    warm_1 = synchronize(refresh_jit(prepared, u0))
    warm_2 = synchronize(refresh_jit(warm_1, u0))
    _ = synchronize(solve_jit(warm_2.operator.sparse_storage().values, -residual_fn(u0)))
    compile_seconds = time.perf_counter() - compile_started

    base_storage = prepared.operator.sparse_storage()
    u_curr = u0
    prep_curr = prepared
    refresh_samples: list[float] = []
    solve_samples: list[float] = []
    residual_history: list[float] = []
    pattern_preserved = True

    for step in range(max_steps):
        res = synchronize(residual_fn(u_curr))
        res_norm = _l2_norm(res)
        residual_history.append(res_norm)
        if res_norm < tolerance:
            break
        if step > 0:
            prep_curr, dt_refresh = measure_synchronized(
                lambda p=prep_curr, u=u_curr: refresh_jit(p, u)
            )
            refresh_samples.append(dt_refresh)
            curr_storage = prep_curr.operator.sparse_storage()
            if not (
                bool(jnp.array_equal(base_storage.indptr, curr_storage.indptr))
                and bool(jnp.array_equal(base_storage.indices, curr_storage.indices))
            ):
                pattern_preserved = False
        values = prep_curr.operator.sparse_storage().values
        delta, dt_solve = measure_synchronized(lambda v=values, r=-res: solve_jit(v, r))
        solve_samples.append(dt_solve)
        u_curr = u_curr + delta

    final_res = _l2_norm(synchronize(residual_fn(u_curr)))
    residual_history.append(final_res)
    total_refresh = float(sum(refresh_samples))
    total_solve = float(sum(solve_samples))
    newton_steps = len(solve_samples)
    metrics = _CSRNewtonMetrics(
        symbolic_tangent_plan_seconds=tangent_plan_seconds,
        symbolic_lu_plan_seconds=lu_plan_seconds,
        symbolic_assembly_seconds=tangent_plan_seconds + lu_plan_seconds,
        jit_compile_seconds=compile_seconds,
        numeric_refresh_total_seconds=total_refresh,
        numeric_refresh_per_step_seconds=(
            total_refresh / len(refresh_samples) if refresh_samples else 0.0
        ),
        numeric_refresh_count=len(refresh_samples),
        solve_total_seconds=total_solve,
        solve_per_step_seconds=(total_solve / newton_steps if newton_steps > 0 else 0.0),
        steady_newton_total_seconds=total_refresh + total_solve,
        newton_iterations=newton_steps,
        initial_residual_norm=residual_history[0],
        final_residual_norm=final_res,
        pattern_preserved=pattern_preserved,
        csr_nnz=base_storage.nnz,
        converged=final_res < tolerance,
    )
    return u_curr, metrics


def _run_matrix_free_ad_newton(
    problem: phx.equations.CompiledFiniteElementProblem,
    residual_fn: Callable[[Array], Array],
    tolerance: float,
    max_steps: int,
) -> tuple[Array, _MFNewtonMetrics]:
    """Run matrix-free AD Newton-GMRES baseline on the same constrained problem."""
    gmres_policy = la.LinearSolvePolicy(
        la.GMRES(restart=60),
        tolerance=la.TolerancePolicy(relative=1.0e-9, absolute=1.0e-12, max_steps=300),
        differentiation=la.DifferentiationPolicy("none"),
    )

    def linear_step(u_val: Array, rhs_val: Array) -> la.LinearSolveResult:
        lin = problem.linearization_operator(u_val, None)
        endomorphism = la.FunctionLinearOperator(
            lin.mv,
            source=problem.state_space,
            target=problem.state_space,
            transpose_action=lin.transpose_mv,
            closure_convert=False,
        )
        return la.solve(la.LinearSystem(endomorphism), rhs_val, policy=gmres_policy)

    step_jit = eqx.filter_jit(linear_step)
    u0 = _require_array(problem.state_space.zeros(), "u0")
    _, compile_seconds = measure_synchronized(lambda: step_jit(u0, -residual_fn(u0)))

    u_curr = u0
    solve_samples: list[float] = []
    krylov_iters: list[int] = []
    residual_history: list[float] = []

    for _ in range(max_steps):
        res = synchronize(residual_fn(u_curr))
        res_norm = _l2_norm(res)
        residual_history.append(res_norm)
        if res_norm < tolerance:
            break
        result, dt_solve = measure_synchronized(lambda u=u_curr, r=-res: step_jit(u, r))
        solve_samples.append(dt_solve)
        krylov_iters.append(int(result.diagnostics.iterations))
        u_curr = u_curr + _require_array(result.value, "newton_step")

    final_res = _l2_norm(synchronize(residual_fn(u_curr)))
    residual_history.append(final_res)
    total_solve = float(sum(solve_samples))
    newton_steps = len(solve_samples)
    metrics = _MFNewtonMetrics(
        symbolic_assembly_seconds=0.0,
        jit_compile_seconds=compile_seconds,
        numeric_refresh_total_seconds=0.0,
        solve_total_seconds=total_solve,
        solve_per_step_seconds=(total_solve / newton_steps if newton_steps > 0 else 0.0),
        steady_newton_total_seconds=total_solve,
        newton_iterations=newton_steps,
        total_krylov_iterations=sum(krylov_iters),
        krylov_iterations_per_step=krylov_iters,
        initial_residual_norm=residual_history[0],
        final_residual_norm=final_res,
        converged=final_res < tolerance,
    )
    return u_curr, metrics


def benchmark_sparse_mpc_newton(cells: tuple[int, int, int]) -> dict[str, object]:
    """Suite 1: 3D Q1 decoupled neo-Hookean elasticity with hanging-node/Dirichlet MPC."""
    setup_started = time.perf_counter()
    mesh = _hex_beam_mesh(cells, (2.0, 1.0, 1.0), graded_x=False)
    space = FiniteElementPlan(
        mesh,
        FiniteElementFieldSpec(
            "u", lagrange_element("hexahedron", 1), component_shape=(3,)
        ),
    ).prepare()
    mpc, master_count, slaves = _build_hanging_node_mpc(space, cells)
    params = NeoHookeanParameters.from_shear_bulk(1.0, 4.0)
    nh_form = neo_hookean_form("u", params, formulation="decoupled_isochoric")
    body_load = phx.equations.SourceAction(
        "u", jnp.asarray([0.0, 0.0, -0.06], dtype=jnp.float64)
    )
    form = phx.equations.FiniteElementForm(
        "nh-3d-decoupled-mpc", "u", nh_form.actions + (body_load,)
    )
    problem = phx.equations.compile_finite_element_problem(form, space, constraint=mpc)
    plan_setup_seconds = time.perf_counter() - setup_started

    def residual_eval(state: Array) -> Array:
        return _require_array(problem.residual(state), "residual")

    residual_jit = eqx.filter_jit(residual_eval)
    _ = synchronize(residual_jit(_require_array(problem.state_space.zeros(), "u0")))

    tolerance = 1.0e-11
    max_steps = 10
    u_csr, csr_metrics = _run_csr_refresh_newton(
        problem, residual_jit, tolerance, max_steps
    )
    u_mf, mf_metrics = _run_matrix_free_ad_newton(
        problem, residual_jit, tolerance, max_steps
    )

    expanded_csr = np.asarray(problem.expand(u_csr), dtype=np.float64)
    mpc_error = _verify_hanging_constraints(expanded_csr, slaves)
    solution_diff = _l2_norm(u_csr - u_mf)
    speedup = (
        mf_metrics.steady_newton_total_seconds / csr_metrics.steady_newton_total_seconds
        if csr_metrics.steady_newton_total_seconds > 0.0
        else math.nan
    )

    successful = (
        csr_metrics.converged
        and mf_metrics.converged
        and csr_metrics.pattern_preserved
        and mpc_error < 1.0e-12
        and solution_diff < 1.0e-8
    )
    return {
        "suite": "sparse_mpc_newton",
        "cells": list(cells),
        "formulation": "decoupled_isochoric_neo_hookean_q1_3d",
        "total_nodes": mesh.coordinates.shape[0],
        "master_nodes": master_count,
        "hanging_slave_nodes": len(slaves),
        "reduced_dofs": problem.state_space.size,
        "plan_setup_seconds": plan_setup_seconds,
        "sparse_csr_refresh": asdict(csr_metrics),
        "matrix_free_ad_newton": asdict(mf_metrics),
        "mpc_constraint_max_error": mpc_error,
        "solution_l2_difference": solution_diff,
        "steady_solve_speedup_csr_over_mf": speedup,
        "successful": successful,
    }


# ---------------------------------------------------------------------------
# Suite 2: Nodal-Block SA-AMG vs Scalar SA-AMG
# ---------------------------------------------------------------------------


def _build_3d_elasticity_system(
    cells: tuple[int, int, int],
) -> tuple[phx.sparse.SparseCoordinateOperator, Array, np.ndarray]:
    """Assemble 3D Q1 linear elasticity SPD sparse operator on a graded cantilever."""
    mesh = _hex_beam_mesh(cells, (3.0, 1.0, 1.0), graded_x=True)
    space = FiniteElementPlan(
        mesh,
        FiniteElementFieldSpec(
            "u", lagrange_element("hexahedron", 1), component_shape=(3,)
        ),
    ).prepare()
    coords = np.asarray(space.dof_maps[0].dof_coordinates, dtype=np.float64)
    left_mask = coords[:, 0] < 1.0e-12
    constraint = phx.discretization.dirichlet_constraint(
        space, "u", boundary_mask=left_mask
    )
    youngs = 10.0
    poisson = 0.33
    shear_mu = youngs / (2.0 * (1.0 + poisson))
    lame_lambda = youngs * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    elasticity = linear_elasticity_form("u", lame_lambda, shear_mu)
    load = phx.equations.SourceAction(
        "u", jnp.asarray([0.0, 0.0, -1.0], dtype=jnp.float64)
    )
    form = phx.equations.FiniteElementForm(
        "elasticity-3d-amg-bench", "u", elasticity.actions + (load,)
    )
    problem = phx.equations.compile_finite_element_problem(
        form, space, constraint=constraint, dirichlet_values=0.0
    )
    system, raw_rhs = problem.linear_system(storage="sparse")
    rhs = _require_array(raw_rhs, "elasticity_rhs")
    raw_op = system.operator
    if not isinstance(raw_op, phx.sparse.SparseCoordinateOperator):
        raise TypeError("Expected SparseCoordinateOperator from sparse linear_system.")
    operator = _certify_spd_operator(raw_op)
    free_coords = coords[~left_mask]
    return operator, rhs, free_coords


def _rigid_body_modes_3d(free_coords: np.ndarray, /) -> np.ndarray:
    """Construct the 6 linearized 3D rigid-body modes (3 translations + 3 rotations)."""
    node_count = free_coords.shape[0]
    basis = np.zeros((3 * node_count, 6), dtype=np.float64)
    for comp in range(3):
        basis[comp::3, comp] = 1.0
    x = free_coords[:, 0]
    y = free_coords[:, 1]
    z = free_coords[:, 2]
    basis[0::3, 3] = -y
    basis[1::3, 3] = x
    basis[1::3, 4] = -z
    basis[2::3, 4] = y
    basis[0::3, 5] = z
    basis[2::3, 5] = -x
    return basis


def _run_amg_variant(
    operator: phx.sparse.SparseCoordinateOperator,
    rhs: Array,
    rbm_raw: la.LinearSubspace,
    rbm_equilibrated: la.LinearSubspace,
    *,
    block_size: int,
    equilibration: EquilibrationVariant,
) -> _AMGVariantMetrics:
    """Time setup and PCG solve for one (block_size, equilibration) AMG configuration."""
    eq_mode = parse(equilibration, EquilibrationVariant, "equilibration")
    coarse_mat = la.MaterializationPolicy(max_entries=1_000_000, max_bytes=100_000_000)
    pc_props = la.PreconditionerProperties(
        linear=True,
        stationary=True,
        self_adjoint=True,
        positive_definite=True,
        evidence={
            "linear": "construction",
            "stationary": "construction",
            "self_adjoint": "construction",
            "positive_definite": "construction",
        },
    )
    # 3D Q1 elasticity has rho(D^-1 A) ~ 3.67; omega=0.45 < 2/rho keeps V-cycle SPD.
    smoother = la.JacobiPreconditionerBuilder(relaxation=0.45)
    near_nullspaces: tuple[la.LinearSubspace, ...]
    if block_size == 3:
        near_nullspaces = (
            (rbm_equilibrated,) if eq_mode == "symmetric-jacobi" else (rbm_raw,)
        )
    else:
        near_nullspaces = ()

    builder = la.SmoothedAggregationHierarchyBuilder(
        la.SmoothedAggregationPolicy(
            strength_threshold=0.08,
            max_levels=6,
            minimum_coarse_size=24 if block_size == 3 else 16,
            block_size=block_size,
        ),
        smoother,
        la.DenseInversePreconditionerBuilder(),
        near_nullspaces=near_nullspaces,
        properties=pc_props,
    )
    solve_tol = la.TolerancePolicy(relative=1.0e-8, absolute=0.0, max_steps=300)
    base_policy = la.LinearSolvePolicy(
        la.PCG(),
        preconditioning=la.PreconditioningPolicy(builder),
        tolerance=solve_tol,
        differentiation=la.DifferentiationPolicy("none"),
        materialization=coarse_mat,
        failure=la.FailurePolicy("status"),
    )
    system = la.LinearSystem(operator)

    match eq_mode:
        case "none":
            prepared, setup_seconds = measure_synchronized(
                lambda: la.prepare(system, base_policy)
            )
            pc_state = prepared.preconditioning_state
            if pc_state is None or not isinstance(
                pc_state.action, la.MultigridPreconditioner
            ):
                raise RuntimeError("Expected MultigridPreconditioner state.")
            hierarchy = pc_state.action.hierarchy
            result, solve_seconds = measure_synchronized(lambda: la.solve(prepared, rhs))
            pcg_iterations = int(result.diagnostics.iterations)
            final_rel_res = float(result.diagnostics.relative_residual)
            converged = bool(result.successful)
            eq_mat_bytes = 0
        case "symmetric-jacobi":
            refinement_policy = la.LinearSolvePolicy(
                la.IterativeRefinement(
                    base_policy,
                    equilibration=la.EquilibrationPolicy(
                        "symmetric-jacobi",
                        materialization=la.MaterializationPolicy(
                            max_entries=1, max_bytes=8
                        ),
                    ),
                    acceptance=la.RefinementAcceptancePolicy(
                        dynamic_child_tolerance=False,
                    ),
                ),
                tolerance=la.TolerancePolicy(
                    relative=solve_tol.relative,
                    absolute=solve_tol.absolute,
                    max_steps=1,
                ),
                differentiation=la.DifferentiationPolicy("none"),
                failure=la.FailurePolicy("status"),
            )
            r_plan = la.plan(system, refinement_policy)
            eq_mat_bytes = r_plan.candidates[-1].additional_matrix_bytes
            r_prepared, setup_seconds = measure_synchronized(
                lambda: la.prepare(system, r_plan)
            )
            pc_state = r_prepared.state.child_prepared.preconditioning_state
            if pc_state is None or not isinstance(
                pc_state.action, la.MultigridPreconditioner
            ):
                raise RuntimeError("Expected MultigridPreconditioner state.")
            hierarchy = pc_state.action.hierarchy
            r_result, solve_seconds = measure_synchronized(
                lambda: la.solve(r_prepared, rhs)
            )
            if r_result.refinement is None:
                raise RuntimeError("Expected RefinementDiagnostics.")
            pcg_iterations = int(r_result.refinement.child_iterations)
            final_rel_res = float(r_result.diagnostics.relative_residual)
            converged = bool(r_result.successful)
        case _ as unreachable:
            assert_never(unreachable)

    op_complexity = hierarchy.diagnostics.operator_complexity
    return _AMGVariantMetrics(
        block_size=block_size,
        near_nullspace_modes=6 if block_size == 3 else 1,
        equilibration=eq_mode,
        setup_seconds=setup_seconds,
        solve_seconds=solve_seconds,
        operator_complexity=None if op_complexity is None else float(op_complexity),
        grid_complexity=float(hierarchy.diagnostics.grid_complexity),
        level_dimensions=list(hierarchy.diagnostics.level_dimensions),
        pcg_iterations=pcg_iterations,
        final_relative_residual=final_rel_res,
        equilibration_materialization_bytes=eq_mat_bytes,
        converged=converged,
    )


def benchmark_nodal_block_amg(cells: tuple[int, int, int]) -> dict[str, object]:
    """Suite 2: 3D Q1 linear elasticity nodal-block SA-AMG vs scalar SA-AMG."""
    (operator, rhs, free_coords), assembly_seconds = measure_synchronized(
        lambda: _build_3d_elasticity_system(cells)
    )
    rbm_basis = _rigid_body_modes_3d(free_coords)
    rbm_raw = la.LinearSubspace(
        operator.source, jnp.asarray(rbm_basis, dtype=jnp.float64)
    )
    diag = np.asarray(la.assemble_diagonal(operator), dtype=np.float64)
    scale_inv = np.sqrt(np.maximum(np.abs(diag), 1.0e-30))
    rbm_equilibrated = la.LinearSubspace(
        operator.source,
        jnp.asarray(scale_inv[:, None] * rbm_basis, dtype=jnp.float64),
    )

    variants: list[tuple[int, EquilibrationVariant]] = [
        (3, "none"),
        (3, "symmetric-jacobi"),
        (1, "none"),
        (1, "symmetric-jacobi"),
    ]
    cases = [
        _run_amg_variant(
            operator,
            rhs,
            rbm_raw,
            rbm_equilibrated,
            block_size=block_size,
            equilibration=eq_mode,
        )
        for block_size, eq_mode in variants
    ]
    block3_none = cases[0]
    block1_none = cases[2]
    iter_reduction = (
        float(block1_none.pcg_iterations) / float(block3_none.pcg_iterations)
        if block3_none.pcg_iterations > 0
        else math.nan
    )
    successful = all(case.converged for case in cases) and (
        block3_none.pcg_iterations < block1_none.pcg_iterations
    )
    return {
        "suite": "nodal_block_amg",
        "cells": list(cells),
        "free_nodes": free_coords.shape[0],
        "free_dofs": operator.source.size,
        "csr_nnz": operator.sparse_storage().nnz,
        "plan_setup_seconds": assembly_seconds,
        "cases": [asdict(case) for case in cases],
        "iteration_reduction_block3_vs_block1": iter_reduction,
        "successful": successful,
    }


# ---------------------------------------------------------------------------
# Suite 3: Sharp CutFEM (+ Ghost Penalty) vs Diffuse Nitsche
# ---------------------------------------------------------------------------


def _cut_domain_l2_error(
    cut_space: FiniteElementDiscretization,
    volume_quadrature: phx.discretization.EmbeddedQuadrature,
    nodal_solution: np.ndarray,
    radius: float,
) -> float:
    """Compute true continuous L2 error on the sharp clipped physical disk."""
    coords = np.asarray(cut_space.mesh.coordinates, dtype=np.float64)
    cell_verts = np.asarray(cut_space.mesh.blocks[0].vertices, dtype=np.int32)
    cell_dofs = np.asarray(cut_space.dof_maps[0].cell_dofs[0], dtype=np.int32)
    ref_pts = np.asarray(volume_quadrature.reference_points, dtype=np.float64)
    ref_wts = np.asarray(volume_quadrature.reference_weights, dtype=np.float64)
    valid = np.asarray(volume_quadrature.valid, dtype=np.bool_)

    b0 = 1.0 - ref_pts[..., 0] - ref_pts[..., 1]
    b1 = ref_pts[..., 0]
    b2 = ref_pts[..., 1]
    basis = np.stack((b0, b1, b2), axis=-1)

    v_coords = coords[cell_verts]
    edge1 = v_coords[:, 1, :] - v_coords[:, 0, :]
    edge2 = v_coords[:, 2, :] - v_coords[:, 0, :]
    det_j = np.abs(edge1[:, 0] * edge2[:, 1] - edge1[:, 1] * edge2[:, 0])
    phys_wts = np.where(valid, ref_wts * det_j[:, None], 0.0)

    phys_pts = np.asarray(
        phx.ein.contract("cqi,cid->cqd", basis, v_coords), dtype=np.float64
    )
    u_local = nodal_solution[cell_dofs]
    u_h = np.asarray(phx.ein.contract("cqi,ci->cq", basis, u_local), dtype=np.float64)
    u_exact = radius**2 - (phys_pts[..., 0] ** 2 + phys_pts[..., 1] ** 2)
    sq_err = float(np.sum(phys_wts * ((u_h - u_exact) ** 2)))
    return math.sqrt(max(sq_err, 0.0))


def _spd_condition_estimate(
    operator: phx.sparse.SparseCoordinateOperator,
) -> tuple[float, float]:
    """Compute exact 2-norm condition number and minimum eigenvalue for SPD matrices."""
    storage = operator.sparse_storage()
    size = operator.source.size
    dense = np.zeros((size, size), dtype=np.float64)
    indptr = np.asarray(storage.indptr, dtype=np.int32)
    indices = np.asarray(storage.indices, dtype=np.int32)
    values = np.asarray(storage.values, dtype=np.float64)
    for row in range(size):
        start = int(indptr[row])
        stop = int(indptr[row + 1])
        dense[row, indices[start:stop]] = values[start:stop]
    sym = 0.5 * (dense + dense.T)
    eigvals = np.linalg.eigvalsh(sym)
    min_ev = float(eigvals[0])
    max_ev = float(eigvals[-1])
    cond = max_ev / min_ev if min_ev > 0.0 else float(np.linalg.cond(dense))
    return cond, min_ev


def _certify_spd_operator(
    operator: phx.sparse.SparseCoordinateOperator, /
) -> phx.sparse.SparseCoordinateOperator:
    """Attach certified SPD properties to an assembled symmetric stiffness operator."""
    spd_properties = la.OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        positive_semidefinite=True,
        evidence={
            "self_adjoint": "construction",
            "positive_definite": "construction",
            "positive_semidefinite": "construction",
        },
    )
    return phx.sparse.SparseCoordinateOperator(
        operator.relation,
        operator.coefficients,
        source=operator.source,
        target=operator.target,
        properties=spd_properties,
        accumulation_dtype=operator.accumulation_dtype,
        block_shape=operator.block_shape,
    )


def _run_sharp_cutfem_case(
    count: int,
    spacing: float,
    radius: float,
    bg_mesh: CellMesh,
    bg_space: FiniteElementDiscretization,
    bg_sdf: np.ndarray,
    cholesky_policy: la.SparseFactorizationPolicy,
) -> tuple[
    _UnfittedCaseMetrics,
    FiniteElementDiscretization,
    CutFiniteElementPlan,
    TrimmedMeshPlan,
]:
    """Run Sharp CutFEM + ExteriorNitscheAction + GhostPenaltyFacetAction."""
    setup_started = time.perf_counter()
    bg_cut_plan = prepare_cut_finite_element_plan(bg_space, bg_sdf, quadrature_order=1)
    active_mask = np.asarray(bg_cut_plan.cell_status) != int(CutCellStatus.EXTERIOR)
    trim_plan = trim_inactive_cells(bg_mesh, active_mask)
    trimmed_mesh = trim_plan.trimmed_mesh
    trimmed_coords = np.asarray(trimmed_mesh.coordinates, dtype=np.float64)
    trimmed_sdf = np.sqrt(trimmed_coords[:, 0] ** 2 + trimmed_coords[:, 1] ** 2) - radius
    cut_space = FiniteElementPlan(
        trimmed_mesh,
        FiniteElementFieldSpec("u", lagrange_element("triangle", 1)),
    ).prepare()
    cut_plan = prepare_cut_finite_element_plan(cut_space, trimmed_sdf, quadrature_order=2)
    if cut_plan.fidelity is not SharpMeasureFidelity.EXACT:
        raise RuntimeError(
            f"Expected SharpMeasureFidelity.EXACT, got {cut_plan.fidelity}."
        )
    if cut_plan.ghost_facet_domain is None:
        raise RuntimeError("Sharp CutFEM plan is missing its ghost_facet_domain.")
    cut_block = cut_space.mesh.blocks[0].name
    cut_form = phx.equations.FiniteElementForm(
        f"sharp-cutfem-disk-{count}",
        "u",
        (
            phx.equations.DiffusionAction(
                "u", 1.0, rules={cut_block: cut_plan.volume_quadrature}
            ),
            phx.equations.SourceAction(
                "u", 4.0, rules={cut_block: cut_plan.volume_quadrature}
            ),
            ExteriorNitscheAction(
                "u",
                0.0,
                diffusion_nitsche_flux(1.0),
                25.0 / spacing,
                flux_id="diff-1",
                surface_quadrature=cut_plan.surface_quadrature,
                action_id=f"sharp-nitsche-{count}",
            ),
            GhostPenaltyFacetAction(
                "u",
                0.05,
                cut_plan.ghost_facet_domain,
                action_id=f"sharp-ghost-{count}",
            ),
        ),
    )
    cut_problem = phx.equations.compile_finite_element_problem(cut_form, cut_space)
    setup_seconds = time.perf_counter() - setup_started

    (cut_system, raw_cut_rhs), assembly_seconds = measure_synchronized(
        lambda: cut_problem.linear_system(storage="sparse")
    )
    cut_rhs = _require_array(raw_cut_rhs, "cut_rhs")
    raw_cut_op = cut_system.operator
    if not isinstance(raw_cut_op, phx.sparse.SparseCoordinateOperator):
        raise TypeError("Expected SparseCoordinateOperator for Sharp CutFEM.")
    cut_op = _certify_spd_operator(raw_cut_op)

    cut_solution, solve_seconds = measure_synchronized(
        lambda: la.factorize_sparse(cut_op, cholesky_policy).solve(cut_rhs)
    )
    sharp_l2 = _cut_domain_l2_error(
        cut_space,
        cut_plan.volume_quadrature,
        np.asarray(cut_solution.value, dtype=np.float64),
        radius,
    )
    sharp_cond, sharp_min_ev = _spd_condition_estimate(cut_op)
    metrics = _UnfittedCaseMetrics(
        formulation="sharp_cut_ghost",
        fidelity=cut_plan.fidelity.value,
        resolution=count,
        mesh_spacing=spacing,
        active_dofs=cut_op.source.size,
        csr_nnz=cut_op.sparse_storage().nnz,
        plan_setup_seconds=setup_seconds,
        symbolic_assembly_seconds=assembly_seconds,
        solve_seconds=solve_seconds,
        l2_error=sharp_l2,
        condition_estimate=sharp_cond,
        minimum_eigenvalue=sharp_min_ev,
        converged=bool(cut_solution.success) and sharp_min_ev > 0.0,
    )
    return metrics, cut_space, cut_plan, trim_plan


def _run_diffuse_nitsche_case(
    count: int,
    spacing: float,
    radius: float,
    bg_space: FiniteElementDiscretization,
    bg_sdf: np.ndarray,
    cut_space: FiniteElementDiscretization,
    cut_plan: CutFiniteElementPlan,
    trim_plan: TrimmedMeshPlan,
    cholesky_policy: la.SparseFactorizationPolicy,
) -> _UnfittedCaseMetrics:
    """Run DiffuseDomainPlan + ExteriorNitscheAction and evaluate L2 on the sharp disk."""
    setup_started = time.perf_counter()
    diffuse_plan = DiffuseDomainPlan(
        0.75 * spacing, minimum_density=1.0e-4, profile="tanh"
    )
    if diffuse_plan.fidelity is not SharpMeasureFidelity.UNQUALIFIED:
        raise RuntimeError(
            f"Expected SharpMeasureFidelity.UNQUALIFIED, got {diffuse_plan.fidelity}."
        )
    nodal_sdf = jnp.asarray(bg_sdf, dtype=jnp.float64)

    def heaviside_coeff(points: Array, context: object) -> Array:
        del context
        rad = jnp.sqrt(points[..., 0] ** 2 + points[..., 1] ** 2)
        sdf_vals = rad - radius
        sdf_grads = points / jnp.maximum(rad, 1.0e-12)[..., None]
        return evaluate_diffuse_fields_at_points(
            diffuse_plan, sdf_vals, sdf_grads
        ).heaviside

    def diffuse_source(points: Array, context: object) -> Array:
        return 4.0 * heaviside_coeff(points, context)

    diffuse_form = phx.equations.FiniteElementForm(
        f"diffuse-nitsche-disk-{count}",
        "u",
        (
            phx.equations.DiffusionAction(
                "u",
                phx.equations.coefficient(heaviside_coeff, coefficient_id=f"H-{count}"),
            ),
            phx.equations.SourceAction(
                "u",
                phx.equations.coefficient(diffuse_source, coefficient_id=f"fH-{count}"),
            ),
            ExteriorNitscheAction(
                "u",
                0.0,
                diffusion_nitsche_flux(1.0),
                25.0 / spacing,
                flux_id="diff-1",
                variant="symmetric",
                diffuse_plan=diffuse_plan,
                diffuse_sdf=nodal_sdf,
                action_id=f"diffuse-nitsche-{count}",
            ),
        ),
    )
    diffuse_problem = phx.equations.compile_finite_element_problem(diffuse_form, bg_space)
    setup_seconds = time.perf_counter() - setup_started

    (diffuse_system, raw_diffuse_rhs), assembly_seconds = measure_synchronized(
        lambda: diffuse_problem.linear_system(storage="sparse")
    )
    diffuse_rhs = _require_array(raw_diffuse_rhs, "diffuse_rhs")
    raw_diffuse_op = diffuse_system.operator
    if not isinstance(raw_diffuse_op, phx.sparse.SparseCoordinateOperator):
        raise TypeError("Expected SparseCoordinateOperator for Diffuse Nitsche.")
    diffuse_op = _certify_spd_operator(raw_diffuse_op)

    diffuse_solution, solve_seconds = measure_synchronized(
        lambda: la.factorize_sparse(diffuse_op, cholesky_policy).solve(diffuse_rhs)
    )
    active_vertices = np.asarray(trim_plan.active_vertex_indices, dtype=np.int32)
    u_diffuse_restricted = np.asarray(diffuse_solution.value, dtype=np.float64)[
        active_vertices
    ]
    diffuse_l2 = _cut_domain_l2_error(
        cut_space, cut_plan.volume_quadrature, u_diffuse_restricted, radius
    )
    diffuse_cond, diffuse_min_ev = _spd_condition_estimate(diffuse_op)
    return _UnfittedCaseMetrics(
        formulation="diffuse_nitsche",
        fidelity=diffuse_plan.fidelity.value,
        resolution=count,
        mesh_spacing=spacing,
        active_dofs=diffuse_op.source.size,
        csr_nnz=diffuse_op.sparse_storage().nnz,
        plan_setup_seconds=setup_seconds,
        symbolic_assembly_seconds=assembly_seconds,
        solve_seconds=solve_seconds,
        l2_error=diffuse_l2,
        condition_estimate=diffuse_cond,
        minimum_eigenvalue=diffuse_min_ev,
        converged=bool(diffuse_solution.success) and diffuse_min_ev > 0.0,
        diffuse_bandwidth=diffuse_plan.bandwidth,
    )


def benchmark_unfitted_cut_vs_diffuse(
    resolutions: tuple[int, int],
) -> dict[str, object]:
    """Suite 3: Sharp CutFEM + ghost penalty vs diffuse Nitsche across two resolutions."""
    radius = 0.65
    cholesky_policy = la.SparseFactorizationPolicy(
        "cholesky", ordering="nested-dissection"
    )
    sharp_cases: list[_UnfittedCaseMetrics] = []
    diffuse_cases: list[_UnfittedCaseMetrics] = []

    for count in resolutions:
        spacing = 2.0 / count
        bg_mesh = _tri_square_mesh(count, -1.0, 1.0)
        bg_coords = np.asarray(bg_mesh.coordinates, dtype=np.float64)
        bg_sdf = np.sqrt(bg_coords[:, 0] ** 2 + bg_coords[:, 1] ** 2) - radius
        bg_space = FiniteElementPlan(
            bg_mesh,
            FiniteElementFieldSpec("u", lagrange_element("triangle", 1)),
        ).prepare()
        sharp_rec, cut_space, cut_plan, trim_plan = _run_sharp_cutfem_case(
            count, spacing, radius, bg_mesh, bg_space, bg_sdf, cholesky_policy
        )
        diffuse_rec = _run_diffuse_nitsche_case(
            count,
            spacing,
            radius,
            bg_space,
            bg_sdf,
            cut_space,
            cut_plan,
            trim_plan,
            cholesky_policy,
        )
        sharp_cases.append(sharp_rec)
        diffuse_cases.append(diffuse_rec)

    h_ratio = sharp_cases[0].mesh_spacing / sharp_cases[1].mesh_spacing
    sharp_rate = math.log(sharp_cases[0].l2_error / sharp_cases[1].l2_error) / math.log(
        h_ratio
    )
    diffuse_rate = math.log(
        diffuse_cases[0].l2_error / diffuse_cases[1].l2_error
    ) / math.log(h_ratio)

    all_cases = sharp_cases + diffuse_cases
    successful = (
        all(case.converged for case in all_cases)
        and sharp_rate > 1.75
        and sharp_cases[-1].l2_error < diffuse_cases[-1].l2_error
    )
    return {
        "suite": "unfitted_cut_vs_diffuse",
        "geometry": "2d_embedded_disk_poisson",
        "radius": radius,
        "resolutions": list(resolutions),
        "sharp_cut_cases": [asdict(case) for case in sharp_cases],
        "diffuse_nitsche_cases": [asdict(case) for case in diffuse_cases],
        "sharp_l2_convergence_order": sharp_rate,
        "diffuse_l2_convergence_order": diffuse_rate,
        "fine_accuracy_advantage_diffuse_over_sharp": (
            diffuse_cases[-1].l2_error / sharp_cases[-1].l2_error
        ),
        "successful": successful,
    }


# ---------------------------------------------------------------------------
# Suite 4: Pullback-Metric Natural Gradient
# ---------------------------------------------------------------------------


def _make_nonlinear_decoder(
    n_latent: int, n_hidden: int, n_phys: int, seed: int
) -> Callable[[Array], Array]:
    """Construct a smooth 3-layer residual MLP decoder from latent to physical space."""
    rng = np.random.default_rng(seed)
    w1 = jnp.asarray(
        rng.normal(scale=1.0 / math.sqrt(n_latent), size=(n_hidden, n_latent)),
        dtype=jnp.float64,
    )
    b1 = jnp.asarray(rng.normal(scale=0.1, size=(n_hidden,)), dtype=jnp.float64)
    w2 = jnp.asarray(
        rng.normal(scale=1.0 / math.sqrt(n_hidden), size=(n_hidden, n_hidden)),
        dtype=jnp.float64,
    )
    b2 = jnp.asarray(rng.normal(scale=0.1, size=(n_hidden,)), dtype=jnp.float64)
    w3 = jnp.asarray(
        rng.normal(scale=1.0 / math.sqrt(n_hidden), size=(n_phys, n_hidden)),
        dtype=jnp.float64,
    )

    def decode(latent: Array) -> Array:
        h1 = jnp.tanh(w1 @ latent + b1)
        h2 = jnp.tanh(w2 @ h1 + b2) + 0.5 * h1
        linear = w3 @ h2
        return jnp.sin(linear) + 0.3 * linear

    return decode


def _naive_repeated_vjp_pullback(
    decode: Callable[[Array], Array],
    latent: Array,
    physical_gradient: Array,
    weight_mask: Array,
    damping: float,
    linear_policy: la.LinearSolvePolicy,
) -> la.LinearSolveResult:
    """Naive Gauss-Newton baseline re-running primal inside every CG JVP/VJP matvec."""
    _, vjp_rhs = jax.vjp(decode, latent)
    raw_gradient = vjp_rhs(physical_gradient)[0]

    def matvec(tangent: Array) -> Array:
        _, pushed = jax.jvp(decode, (latent,), (tangent,))
        weighted = weight_mask * pushed
        _, vjp_pull = jax.vjp(decode, latent)
        return vjp_pull(weighted)[0] + damping * tangent

    space = la.ArraySpace(latent.shape, dtype=latent.dtype)
    operator = la.FunctionLinearOperator(
        matvec,
        source=space,
        target=space,
        transpose_action=matvec,
        properties=la.OperatorProperties(
            self_adjoint=True,
            positive_definite=True,
            positive_semidefinite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_definite": "construction",
                "positive_semidefinite": "construction",
            },
        ),
        closure_convert=False,
    )
    return la.solve(la.LinearSystem(operator), raw_gradient, policy=linear_policy)


def _count_pullback_primal_evals(
    decode: Callable[[Array], Array],
    latent: Array,
    physical_gradient: Array,
    weight_mask: Array,
    damping: float,
    metric_policy: phx.optim.PullbackMetricPolicy,
    linear_policy: la.LinearSolvePolicy,
) -> tuple[
    int,
    phx.optim.PullbackNaturalGradientResult,
    int,
    la.LinearSolveResult,
]:
    """Measure exact runtime primal evaluation counts for prepared vs naive routes."""
    prepared_counter = [0]

    def counted_prepared(z_val: Array) -> Array:
        jax.debug.callback(
            lambda: prepared_counter.__setitem__(0, prepared_counter[0] + 1)
        )
        return decode(z_val)

    prep_result = synchronize(
        phx.optim.pullback_natural_gradient(
            counted_prepared,
            latent,
            physical_gradient,
            policy=metric_policy,
            weight_mask=weight_mask,
        )
    )

    naive_counter = [0]

    def counted_naive(z_val: Array) -> Array:
        jax.debug.callback(lambda: naive_counter.__setitem__(0, naive_counter[0] + 1))
        return decode(z_val)

    naive_result = synchronize(
        _naive_repeated_vjp_pullback(
            counted_naive,
            latent,
            physical_gradient,
            weight_mask,
            damping,
            linear_policy,
        )
    )
    return prepared_counter[0], prep_result, naive_counter[0], naive_result


def _time_compiled_pullback_route(
    solve_fn: Callable[[Array, Array, Array], Array],
    latent: Array,
    physical_gradient: Array,
    weight_mask: Array,
    step_ref: np.ndarray,
    ref_norm: float,
    *,
    primal_evals: int,
    cg_iterations: int,
    matvec_count: int,
    accepted: bool,
    warmup: int,
    repeats: int,
) -> tuple[float, float, dict[str, object]]:
    """Measure lowering, compilation, steady-state solve, and accuracy for one route."""
    compiled_fn = jax.jit(solve_fn)
    executable, compile_timing = measure_lower_and_compile(
        lambda: compiled_fn.lower(latent, physical_gradient, weight_mask),
        lambda lowered: lowered.compile(),
    )
    step, distribution = measure_repeated(
        lambda: executable(latent, physical_gradient, weight_mask),
        warmup=warmup,
        repeats=repeats,
    )
    rel_err = (
        float(np.linalg.norm(np.asarray(step, dtype=np.float64) - step_ref)) / ref_norm
    )
    median = distribution.median_seconds
    if median is None:
        raise RuntimeError("Missing median solve duration.")
    record: dict[str, object] = {
        "primal_evaluation_count": primal_evals,
        "cg_iterations": cg_iterations,
        "matvec_count": matvec_count,
        "lowering_seconds": compile_timing.lowering_seconds,
        "compilation_seconds": compile_timing.compilation_seconds,
        "solve_seconds": distribution.to_seconds_dict(),
        "step_relative_error": rel_err,
        "output_logical_bytes": logical_array_bytes(step),
        "accepted": accepted,
    }
    return median, rel_err, record


def _run_pullback_case(
    shape: tuple[int, int, int],
    *,
    warmup: int,
    repeats: int,
) -> dict[str, object]:
    """Compare single-PreparedLinearization pullback natural gradient vs naive VJP."""
    n_latent, n_hidden, n_phys = shape
    decode = _make_nonlinear_decoder(n_latent, n_hidden, n_phys, seed=700 + n_latent)
    rng = np.random.default_rng(900 + n_latent)
    latent = jnp.asarray(rng.normal(scale=0.4, size=(n_latent,)), dtype=jnp.float64)
    physical_gradient = jnp.asarray(
        rng.normal(scale=1.0, size=(n_phys,)), dtype=jnp.float64
    )
    weight_mask = jnp.asarray(
        np.where(rng.uniform(size=(n_phys,)) > 0.25, 1.0, 0.0), dtype=jnp.float64
    )
    damping = 1.0e-2

    def compute_dense_reference() -> np.ndarray:
        jac = np.asarray(jax.jacfwd(decode)(latent), dtype=np.float64)
        w_vec = np.asarray(weight_mask, dtype=np.float64)
        raw_grad = jac.T @ np.asarray(physical_gradient, dtype=np.float64)
        metric = (jac.T * w_vec[None, :]) @ jac + damping * np.eye(
            n_latent, dtype=np.float64
        )
        return np.linalg.solve(metric, raw_grad)

    step_ref, reference_seconds = measure_host(compute_dense_reference)
    ref_norm = float(np.linalg.norm(step_ref))

    linear_policy = la.LinearSolvePolicy(
        la.PCG(),
        tolerance=la.TolerancePolicy(relative=1.0e-10, absolute=1.0e-12, max_steps=128),
        differentiation=la.DifferentiationPolicy("none"),
    )
    metric_policy = phx.optim.PullbackMetricPolicy(
        damping=damping,
        damping_mode="fixed",
        linear_policy=linear_policy,
        use_warm_start=False,
    )
    prep_evals, prep_res, naive_evals, naive_res = _count_pullback_primal_evals(
        decode,
        latent,
        physical_gradient,
        weight_mask,
        damping,
        metric_policy,
        linear_policy,
    )

    def solve_prepared_fn(z_val: Array, g_val: Array, w_val: Array) -> Array:
        return _require_array(
            phx.optim.pullback_natural_gradient(
                decode,
                z_val,
                g_val,
                policy=metric_policy,
                weight_mask=w_val,
            ).step,
            "prepared_step",
        )

    def solve_naive_fn(z_val: Array, g_val: Array, w_val: Array) -> Array:
        return _require_array(
            _naive_repeated_vjp_pullback(
                decode, z_val, g_val, w_val, damping, linear_policy
            ).value,
            "naive_step",
        )

    prep_median, prep_err, prep_record = _time_compiled_pullback_route(
        solve_prepared_fn,
        latent,
        physical_gradient,
        weight_mask,
        step_ref,
        ref_norm,
        primal_evals=prep_evals,
        cg_iterations=int(prep_res.linear_result.diagnostics.iterations),
        matvec_count=int(prep_res.linear_result.diagnostics.matvec_count),
        accepted=bool(prep_res.accepted),
        warmup=warmup,
        repeats=repeats,
    )
    naive_median, naive_err, naive_record = _time_compiled_pullback_route(
        solve_naive_fn,
        latent,
        physical_gradient,
        weight_mask,
        step_ref,
        ref_norm,
        primal_evals=naive_evals,
        cg_iterations=int(naive_res.diagnostics.iterations),
        matvec_count=int(naive_res.diagnostics.matvec_count),
        accepted=bool(naive_res.successful),
        warmup=warmup,
        repeats=repeats,
    )
    solve_speedup = naive_median / prep_median if prep_median > 0.0 else math.nan
    successful = (
        bool(prep_res.accepted)
        and bool(naive_res.successful)
        and prep_evals == 1
        and naive_evals > prep_evals
        and prep_err < 1.0e-8
        and naive_err < 1.0e-8
    )
    return {
        "latent_dim": n_latent,
        "hidden_dim": n_hidden,
        "physical_dim": n_phys,
        "dense_reference_seconds": reference_seconds,
        "prepared_linearization": prep_record,
        "naive_repeated_vjp": naive_record,
        "primal_eval_reduction_factor": float(naive_evals) / float(prep_evals),
        "steady_solve_speedup": solve_speedup,
        "successful": successful,
    }


def benchmark_pullback_natural_gradient(
    shapes: tuple[tuple[int, int, int], ...],
    *,
    warmup: int,
    repeats: int,
) -> dict[str, object]:
    """Suite 4: Pullback-metric natural gradient single linearization vs naive VJP."""
    cases = [
        _run_pullback_case(shape, warmup=warmup, repeats=repeats) for shape in shapes
    ]
    return {
        "suite": "pullback_natural_gradient",
        "cases": cases,
        "successful": all(bool(case["successful"]) for case in cases),
    }


# ---------------------------------------------------------------------------
# Driver & CLI
# ---------------------------------------------------------------------------


def _dispatch_suite(
    suite: SuiteName,
    config: _ProfileConfig,
    *,
    warmup: int,
    repeats: int,
) -> dict[str, object]:
    match suite:
        case "sparse_mpc_newton":
            return benchmark_sparse_mpc_newton(config.suite1_cells)
        case "nodal_block_amg":
            return benchmark_nodal_block_amg(config.suite2_cells)
        case "unfitted_cut_vs_diffuse":
            return benchmark_unfitted_cut_vs_diffuse(config.suite3_resolutions)
        case "pullback_natural_gradient":
            return benchmark_pullback_natural_gradient(
                config.suite4_shapes, warmup=warmup, repeats=repeats
            )
        case _ as unreachable:
            assert_never(unreachable)


def _parse_arguments() -> argparse.Namespace:
    all_suites: tuple[str, ...] = get_args(SuiteName.__value__)
    all_profiles: tuple[str, ...] = get_args(BenchmarkProfile.__value__)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        type=str,
        choices=all_profiles,
        default="standard",
        help="Benchmark workload profile (default: standard).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Shorthand for --profile quick.",
    )
    parser.add_argument(
        "--suites",
        type=str,
        default=",".join(all_suites),
        help="Comma-separated subset of suites to run.",
    )
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--contended",
        action="store_true",
        help="Record concurrent machine load honestly in the output payload.",
    )
    return parser.parse_args()


def _parse_suites(raw: str, /) -> tuple[SuiteName, ...]:
    names = tuple(item.strip() for item in raw.split(",") if item.strip())
    if not names:
        raise ValueError("At least one benchmark suite must be selected.")
    parsed = tuple(parse(name, SuiteName, "suite") for name in names)
    return tuple(dict.fromkeys(parsed))


def main() -> None:
    args = _parse_arguments()
    profile_raw = "quick" if args.quick else args.profile
    profile = parse(profile_raw, BenchmarkProfile, "profile")
    config = _profile_config(profile)
    suites = _parse_suites(args.suites)
    warmup: int = config.warmup if args.warmup is None else args.warmup
    repeats: int = config.repeats if args.repeats is None else args.repeats
    if warmup < 0 or repeats < 1:
        raise ValueError("warmup must be nonnegative and repeats must be positive.")

    total_started = time.perf_counter()
    results: dict[str, dict[str, object]] = {}
    for suite in suites:
        results[suite] = _dispatch_suite(suite, config, warmup=warmup, repeats=repeats)
    total_wall_seconds = time.perf_counter() - total_started

    driver_path = Path(__file__).resolve()
    project_root = driver_path.parents[1]
    environment = capture_environment()
    evidence_fields = (
        "benchmark",
        "contended",
        "environment",
        "passed",
        "profile",
        "suites",
        "total_wall_seconds",
    )
    payload: dict[str, Any] = {
        "benchmark": "unfitted_mechanics_solver_scaling",
        "identity": {
            "benchmark_driver_fingerprint": benchmark_driver_fingerprint(
                project_root, driver_path
            ),
            "package_fingerprint": environment.package_fingerprint,
            "evidence_fields": sorted(evidence_fields),
        },
        "environment": environment.to_dict(),
        "profile": profile,
        "contended": bool(args.contended),
        "total_wall_seconds": total_wall_seconds,
        "suites": results,
        "passed": all(bool(section["successful"]) for section in results.values()),
    }
    if args.output is not None:
        write_json_atomic(args.output, payload)
    else:
        print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    if not payload["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
