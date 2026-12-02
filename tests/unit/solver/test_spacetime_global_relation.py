#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for space-time multi-window Global Relation completion."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array

import phydrax as phx
import phydrax.typing as pxtyping
from phydrax._trainable import partition_parameters
from phydrax.conditions import (
    CallableConditionOperator,
    Condition,
    ConditionQuantifier,
    ConditionRealizationStamp,
    Equality,
    FieldCodomain,
    FieldSpec,
    ProductFieldSpec,
)
from phydrax.domain import DomainFunction, GeometryDomain, Interval1d, TimeInterval
from phydrax.enforcement import (
    AbstractFieldRealization,
    BoundaryPatchQuadrature,
    ConditionEvaluationContext,
    EnforcementProgram,
    EnforcementSpec,
    FieldMap,
    FieldRealizationResult,
    GlobalRelationCompletion,
    GlobalRelationSolverConfig,
    PerStepRealizationSource,
    prepare_global_relation,
    PreparedGlobalRelation,
    RealizationAdmission,
    RealizationLifecycleState,
    VolumeQuadrature,
)
from phydrax.equations import (
    BoundaryPartition,
    EllipticGreenIdentity,
    EvolutionGreenIdentity,
    OrderR1DGreenIdentity,
    TraceComponent,
)
from phydrax.equations.trefftz import (
    SpaceTimeDispersionBasis,
    SpaceTimeHeatRadialBasis,
)
from phydrax.geometry import (
    EndpointHermiteLift,
    HarmonicDiskLift,
    SpaceTimeIncrementalLift,
)
from phydrax.geometry.analytic import Circle
from phydrax.integration import fixed, from_samples, mean_over
from phydrax.sampling.collocation import CausalTimeSlabSchedule
from phydrax.solver import (
    build_global_relation_enforcement,
    build_spacetime_window_plan,
    FunctionalSolver,
    FunctionalTimeWindowPlan,
    FunctionalTrainingPlan,
    GlobalRelationWindowAdapter,
    GlobalRelationWindowProblem,
    NestedWindowDim,
    prepare_spacetime_global_relation,
    SeamProbeDim,
    SpaceTimeWindowPlan,
    SpatialCoordDim,
    train_functional_time_windows,
)
from phydrax.solver._global_relation_windows import (
    _default_probe_coords_from_completion,
    _unique_first_spatial_block,
)


# ---------------------------------------------------------------------------
# Quadrature & Analytic Solution Helpers
# ---------------------------------------------------------------------------


def _gl_interval(a: float, b: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(n)
    half = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    return (mid + half * nodes).astype(np.float64), (half * weights).astype(np.float64)


def _fit_time_increment(
    fn: Callable[[float], float],
    t0: float,
    t1: float,
    num_modes: int,
) -> np.ndarray:
    """Fit ``f(t) - f(t0) = sum_{p=1}^P c_p s P_{p-1}(2s - 1)`` by weighted least squares."""
    tq, wq = _gl_interval(t0, t1, 20)
    s = (tq - t0) / (t1 - t0)
    tau = 2.0 * s - 1.0
    psi = s[:, None] * np.polynomial.legendre.legvander(tau, num_modes - 1)
    y = np.asarray([fn(float(t)) - fn(t0) for t in tq], dtype=np.float64)
    sqrt_w = np.sqrt(wq)
    coeffs, *_ = np.linalg.lstsq(psi * sqrt_w[:, None], y * sqrt_w, rcond=None)
    return coeffs.astype(np.float64)


def _disk_spatial_quadrature(
    n_r: int = 12,
    n_theta: int = 24,
    n_bnd: int = 32,
) -> tuple[VolumeQuadrature, dict[str, BoundaryPatchQuadrature]]:
    r, wr = _gl_interval(0.0, 1.0, n_r)
    theta = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float64)
    w_theta = np.full((n_theta,), 2.0 * math.pi / n_theta, dtype=np.float64)
    rr, tt = np.meshgrid(r, theta, indexing="ij")
    vol_coords = np.stack([rr * np.cos(tt), rr * np.sin(tt)], axis=-1).reshape((-1, 2))
    vol_weights = ((r * wr)[:, None] * w_theta[None, :]).reshape((-1,))

    th_b = np.linspace(0.0, 2.0 * math.pi, n_bnd, endpoint=False, dtype=np.float64)
    bnd_coords = np.stack([np.cos(th_b), np.sin(th_b)], axis=-1)
    bnd_weights = np.full((n_bnd,), 2.0 * math.pi / n_bnd, dtype=np.float64)
    return (
        VolumeQuadrature(vol_coords, vol_weights),
        {"boundary": BoundaryPatchQuadrature(bnd_coords, bnd_coords, bnd_weights)},
    )


def _j0_of_z2(z2: Array) -> Array:
    """Entire smooth series for ``J_0(sqrt(z2))`` free of polar singularity at ``r = 0``."""
    u = jnp.asarray(-0.25, dtype=jnp.float64) * z2
    total = jnp.ones_like(z2)
    term = jnp.ones_like(z2)
    for n in range(1, 16):
        denom = jnp.asarray(float(n * n), dtype=jnp.float64)
        term = term * u / denom
        total = total + term
    return total


def _j1_over_z_of_z2(z2: Array) -> Array:
    """Entire smooth series for ``J_1(sqrt(z2)) / sqrt(z2)``."""
    u = jnp.asarray(-0.25, dtype=jnp.float64) * z2
    total = jnp.full_like(z2, 0.5)
    term = jnp.full_like(z2, 0.5)
    for n in range(1, 16):
        denom = jnp.asarray(float(n * (n + 1)), dtype=jnp.float64)
        term = term * u / denom
        total = total + term
    return total


def _eval_completed_spacetime(
    solver: FunctionalSolver,
    x_pts: Array,
    t_pts: Array,
) -> Array:
    completed = solver.ansatz_functions()["u"]
    batch = completed.domain.component().points({"x": x_pts, "t": t_pts})
    return jnp.asarray(completed(batch).data, dtype=jnp.float64).reshape((-1,))


# ---------------------------------------------------------------------------
# Test 1: Exact Space-Time 2D Disk Heat Multi-Window (FunctionalTimeWindowPlan)
# ---------------------------------------------------------------------------


def _disk_heat_reference() -> tuple[
    float,
    Array,
    Callable[[Array], Array],
    Callable[[Array], Array],
    Callable[[Array, Array], Array],
    EllipticGreenIdentity,
    BoundaryPartition,
    HarmonicDiskLift,
]:
    """Bessel heat eigenmode and its spatial relation on the unit disk."""
    lam = 1.5
    lam_arr = jnp.asarray(lam, dtype=jnp.float64)

    def u_exact(xyt: Array) -> Array:
        x = xyt[..., 0]
        y = xyt[..., 1]
        t = xyt[..., 2]
        r2 = x * x + y * y
        return jnp.exp(-lam_arr * t) * _j0_of_z2(lam_arr * r2)

    def u0_exact(xy: Array) -> Array:
        r2 = xy[..., 0] ** 2 + xy[..., 1] ** 2
        return _j0_of_z2(lam_arr * r2)

    def dn_exact(xyt: Array, normals: Array) -> Array:
        # On unit disk r = 1: grad(J_0(sqrt(lam) r)) . n = -lam * (J_1(sqrt(lam)) / sqrt(lam))
        t = xyt[..., 2]
        r2 = xyt[..., 0] ** 2 + xyt[..., 1] ** 2
        r_dot_n = xyt[..., 0] * normals[..., 0] + xyt[..., 1] * normals[..., 1]
        return -lam_arr * r_dot_n * jnp.exp(-lam_arr * t) * _j1_over_z_of_z2(lam_arr * r2)

    spatial_id = EllipticGreenIdentity(2, shift=0.0)
    partition = BoundaryPartition(
        prescribed={"boundary": (TraceComponent("neumann", 1, "dn_u"),)},
        unknown_encoded={"boundary": (TraceComponent("dirichlet", 0, "u"),)},
        patch_order=("boundary",),
    )
    spatial_lift = HarmonicDiskLift(
        center=(0.0, 0.0), radius=1.0, max_mode=1, gate_order=1
    )
    return lam, lam_arr, u_exact, u0_exact, dn_exact, spatial_id, partition, spatial_lift


@pytest.mark.strict_jax
def test_spacetime_2d_disk_heat_exact_audit_improves_with_nested_windows() -> None:
    lam, lam_arr, u_exact, u0_exact, dn_exact, spatial_id, partition, spatial_lift = (
        _disk_heat_reference()
    )
    vol_q, bnd_q = _disk_spatial_quadrature(n_r=10, n_theta=20, n_bnd=28)

    # 1. Exact Global Relation audit with nested L=2 vs L=1 conditioning improvement.
    num_time_modes = 6
    kappas = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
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
        num_time_modes=num_time_modes,
        time_quadrature_order=10,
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
        num_time_modes=num_time_modes,
        time_quadrature_order=10,
        rule="projected",
        is_linear=True,
    )
    pxtyping.validate(plan_l2)
    prep_l1 = prepare_spacetime_global_relation(plan_l1)
    prep_l2 = prepare_spacetime_global_relation(plan_l2)
    assert prep_l2.num_tests == 2 * prep_l1.num_tests
    assert prep_l2.cond_K_star < prep_l1.cond_K_star

    j0_at_1 = float(_j0_of_z2(lam_arr))
    z_exact = np.zeros((spatial_lift.num_unknowns * num_time_modes,), dtype=np.float64)
    z_exact[:num_time_modes] = _fit_time_increment(
        lambda t: math.exp(-lam * t) * j0_at_1, 0.0, 0.25, num_time_modes
    )
    audit = prep_l2.audit_exact_solution(
        u_exact,
        None,
        {"initial_fn": u0_exact, "dn_u": dn_exact},
        z_exact=z_exact,
        tolerance=1e-9,
    )
    assert bool(audit.certified)
    assert float(audit.residual_norm) < 1e-10
    assert float(audit.z_error) < 1e-9
    assert float(audit.solution.evidence.contraction_rate) < 1.0


@pytest.mark.strict_jax
def test_spacetime_2d_disk_heat_trains_across_two_causal_windows() -> None:
    _, _, u_exact, u0_exact, dn_exact, spatial_id, partition, spatial_lift = (
        _disk_heat_reference()
    )
    disk_domain = GeometryDomain(
        Circle(center=(0.0, 0.0), radius=1.0).compile(), label="x"
    )
    probe_r = np.linspace(0.05, 0.95, 5, dtype=np.float64)
    probe_th = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False, dtype=np.float64)
    pr, pth = np.meshgrid(probe_r, probe_th, indexing="ij")
    probe_xy = np.stack([pr * np.cos(pth), pr * np.sin(pth)], axis=-1).reshape((-1, 2))

    # Collocation grid inside disk for interior PDE residual (ZERO soft IC or BC penalty!).
    col_r, _ = _gl_interval(0.1, 0.9, 4)
    col_th = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False, dtype=np.float64)
    cr, cth = np.meshgrid(col_r, col_th, indexing="ij")
    col_xy = np.stack([cr * np.cos(cth), cr * np.sin(cth)], axis=-1).reshape((-1, 2))

    train_kappas = (0.0, 1.2, 2.4, 3.6)
    train_vol_q, train_bnd_q = _disk_spatial_quadrature(n_r=8, n_theta=16, n_bnd=24)

    def _heat_residual(u: DomainFunction) -> DomainFunction:
        return phx.operators.differential.dt(u) - phx.operators.differential.laplacian(
            u, var="x"
        )

    def build_heat_window(
        window_index: int,
        bounds: tuple[Array, Array],
        u0_fn: Callable[[Array], Array],
        previous_terminal: Mapping[str, DomainFunction] | None,
    ) -> GlobalRelationWindowProblem:
        del previous_terminal
        t0 = float(jax.device_get(bounds[0]))
        t1 = float(jax.device_get(bounds[1]))
        st_plan = build_spacetime_window_plan(
            spatial_identity=spatial_id,
            partition=partition,
            test_basis=SpaceTimeHeatRadialBasis(
                (0.0, 0.0), 1.0, train_kappas, max_order=1, t_start=t0, t_end=t1
            ),
            spatial_lift=spatial_lift,
            spatial_volume_quadrature=train_vol_q,
            spatial_boundary_quadrature=train_bnd_q,
            t_start=t0,
            t_end=t1,
            num_nested_windows=2,
            num_time_modes=4,
            time_quadrature_order=6,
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
            hidden_sizes=(6,),
            activation=jnp.tanh,
            rwf=False,
            key=jr.key(10 + window_index),
        )
        functions = {"u": st_domain.Model("x", "t")(model)}
        cond, program = build_global_relation_enforcement(functions, completion)

        col_t, _ = _gl_interval(t0 + 0.02 * (t1 - t0), t1, 3)
        n_x = col_xy.shape[0]
        n_t = col_t.shape[0]
        x_rep = np.tile(col_xy, (n_t, 1))
        t_rep = np.repeat(col_t, n_x)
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

    schedule = CausalTimeSlabSchedule((0.0, 0.25, 0.5))
    adapter = GlobalRelationWindowAdapter(
        field_name="u",
        initial_condition=u0_exact,
        window_builder=build_heat_window,
        seam_probe_coords=probe_xy,
        transfer_parameters=True,
    )
    # Record untrained window-0 L2 error before optimization.
    untrained_w0 = adapter.build_solver(None, 0, schedule.bounds(0), None)
    eval_t0 = jnp.linspace(0.02, 0.25, 5, dtype=jnp.float64)
    eval_x_grid = jnp.tile(
        jnp.asarray(probe_xy, dtype=jnp.float64), (eval_t0.shape[0], 1)
    )
    eval_t0_grid = jnp.repeat(eval_t0, probe_xy.shape[0])
    eval_xyt0 = jnp.concatenate([eval_x_grid, eval_t0_grid[:, None]], axis=-1)
    u0_pred_before = _eval_completed_spacetime(untrained_w0, eval_x_grid, eval_t0_grid)
    l2_before_w0 = float(jnp.sqrt(jnp.mean((u0_pred_before - u_exact(eval_xyt0)) ** 2)))

    plan = FunctionalTimeWindowPlan(
        schedule,
        adapter,
        lambda _: phx.optim.GaussNewton(),
        steps=5,
        training=FunctionalTrainingPlan(),
    )
    result = train_functional_time_windows(None, plan)

    assert bool(result.successful)
    assert len(result.solvers) == 2
    assert len(result.terminal_fields) == 2
    assert len(result.seam_metrics) == 1
    assert result.solver_at(jnp.asarray(0.1)) is result.solvers[0]
    assert result.solver_at(jnp.asarray(0.4)) is result.solvers[1]

    seam = result.seam_metrics[0]
    assert float(seam["seam_max_error"]) < 1e-13
    assert float(seam["seam_l2_error"]) < 1e-13
    assert float(seam["global_relation_stationarity"]) < 1e-11
    assert float(seam["global_relation_residual"]) < 5e-3
    assert float(seam["global_relation_contraction_rate"]) < 1.0

    # Verify physical L2 error dropped sharply on both windows.
    u0_pred_after = _eval_completed_spacetime(
        result.solvers[0], eval_x_grid, eval_t0_grid
    )
    l2_after_w0 = float(jnp.sqrt(jnp.mean((u0_pred_after - u_exact(eval_xyt0)) ** 2)))
    assert l2_after_w0 < 0.05 * l2_before_w0
    assert l2_after_w0 < 5e-3

    eval_t1 = jnp.linspace(0.27, 0.50, 5, dtype=jnp.float64)
    eval_t1_grid = jnp.repeat(eval_t1, probe_xy.shape[0])
    eval_xyt1 = jnp.concatenate([eval_x_grid, eval_t1_grid[:, None]], axis=-1)
    u1_pred_after = _eval_completed_spacetime(
        result.solvers[1], eval_x_grid, eval_t1_grid
    )
    l2_after_w1 = float(jnp.sqrt(jnp.mean((u1_pred_after - u_exact(eval_xyt1)) ** 2)))
    assert l2_after_w1 < 1.5e-2


# ---------------------------------------------------------------------------
# Test 2: 1D KdV Space-Time Multi-Window with Conservative Flux IBP
# ---------------------------------------------------------------------------


def _kdv_soliton_reference() -> tuple[
    Callable[[Array], Array],
    Callable[[float, Array], Array],
    Callable[[Array], Array],
    Callable[[Array], dict[str, Array]],
    OrderR1DGreenIdentity,
    BoundaryPartition,
    EndpointHermiteLift,
    dict[str, BoundaryPatchQuadrature],
]:
    """KdV soliton with FokasNets prescribed traces and conservative flux."""
    k_sol = 0.35
    c_sol = 4.0 * k_sol * k_sol
    a_sol = 12.0 * k_sol * k_sol
    k_arr = jnp.asarray(k_sol, dtype=jnp.float64)
    c_arr = jnp.asarray(c_sol, dtype=jnp.float64)
    a_arr = jnp.asarray(a_sol, dtype=jnp.float64)

    def u_soliton(xt: Array) -> Array:
        xi = k_arr * (xt[..., 0] - c_arr * xt[..., 1])
        return a_arr / (jnp.cosh(xi) ** 2)

    def ux_soliton(x_val: float, t: Array) -> Array:
        xi = k_arr * (jnp.asarray(x_val, dtype=jnp.float64) - c_arr * t)
        sech2 = jnp.asarray(1.0, dtype=jnp.float64) / (jnp.cosh(xi) ** 2)
        return jnp.asarray(-2.0, dtype=jnp.float64) * k_arr * a_arr * sech2 * jnp.tanh(xi)

    def u0_soliton(x: Array) -> Array:
        xi = k_arr * x[..., 0]
        return a_arr / (jnp.cosh(xi) ** 2)

    def kdv_boundary_data_fn(t_scalar: Array) -> dict[str, Array]:
        neg_one = jnp.asarray(-1.0, dtype=jnp.float64)
        pos_one = jnp.asarray(1.0, dtype=jnp.float64)
        return {
            "left_0": u_soliton(jnp.stack((neg_one, t_scalar))),
            "right_0": u_soliton(jnp.stack((pos_one, t_scalar))),
            "right_1": ux_soliton(1.0, t_scalar),
        }

    def kdv_flux(u: Array) -> Array:
        return jnp.asarray(0.5, dtype=jnp.float64) * u * u

    kdv_spatial_id = OrderR1DGreenIdentity(
        (0.0, 0.0, 0.0, 1.0),
        conservative_flux=kdv_flux,
        flux_id="kdv_quadratic_flux",
    )
    # FokasNets exact prescribed subset: u(-1, t), u(1, t), u_x(1, t);
    # unknown encoded u_x(-1, t); auxiliary u_xx(-1, t), u_xx(1, t) annihilated by T.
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
    return (
        u_soliton,
        ux_soliton,
        u0_soliton,
        kdv_boundary_data_fn,
        kdv_spatial_id,
        kdv_partition,
        kdv_lift,
        bnd_kdv,
    )


@pytest.mark.strict_jax
def test_spacetime_1d_kdv_soliton_exact_audit_annihilates_auxiliary_traces() -> None:
    (
        u_soliton,
        ux_soliton,
        u0_soliton,
        kdv_boundary_data_fn,
        kdv_spatial_id,
        kdv_partition,
        kdv_lift,
        bnd_kdv,
    ) = _kdv_soliton_reference()
    x_vol, w_vol = _gl_interval(-1.0, 1.0, 20)
    vol_kdv = VolumeQuadrature(x_vol[:, None], w_vol)
    wavenumbers = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)

    # 1. Exact Global Relation audit on [0.0, 0.1] with nested sub-windows L=2.
    audit_plan = build_spacetime_window_plan(
        spatial_identity=kdv_spatial_id,
        partition=kdv_partition,
        test_basis=SpaceTimeDispersionBasis(
            (-1.0, 1.0), (0.0, 0.0, 0.0, 1.0), wavenumbers, t_start=0.0, t_end=0.1
        ),
        spatial_lift=kdv_lift,
        spatial_volume_quadrature=vol_kdv,
        spatial_boundary_quadrature=bnd_kdv,
        t_start=0.0,
        t_end=0.1,
        num_nested_windows=2,
        num_time_modes=4,
        time_quadrature_order=10,
        auxiliary_time_modes=6,
        rule="projected",
        is_linear=False,
    )
    prep_audit = prepare_spacetime_global_relation(audit_plan)
    assert prep_audit.has_conservative_flux
    assert prep_audit.num_aux == 12
    assert prep_audit.rank_B_prime == 12
    assert float(jnp.linalg.norm(prep_audit.T @ prep_audit.B_prime)) < 1e-12

    z_kdv_exact = _fit_time_increment(
        lambda t: float(ux_soliton(-1.0, jnp.asarray(t, dtype=jnp.float64))),
        0.0,
        0.1,
        4,
    )
    audit = prep_audit.audit_exact_solution(
        u_soliton,
        None,
        {"initial_fn": u0_soliton, "boundary_data_fn": kdv_boundary_data_fn},
        z_exact=z_kdv_exact,
        tolerance=1e-9,
    )
    assert bool(audit.certified)
    assert float(audit.residual_norm) < 1e-10
    assert float(audit.z_error) < 1e-9
    assert 0.0 < float(audit.solution.evidence.contraction_rate) < 1.0


@pytest.mark.strict_jax
def test_spacetime_1d_kdv_soliton_propagates_across_two_causal_windows() -> None:
    (
        u_soliton,
        _,
        u0_soliton,
        kdv_boundary_data_fn,
        kdv_spatial_id,
        kdv_partition,
        kdv_lift,
        bnd_kdv,
    ) = _kdv_soliton_reference()
    wavenumbers = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)
    iv_domain = Interval1d(-1.0, 1.0, label="x")
    probe_x = np.linspace(-1.0, 1.0, 17, dtype=np.float64)[:, None]
    col_x, _ = _gl_interval(-0.92, 0.92, 6)
    train_x_vol, train_w_vol = _gl_interval(-1.0, 1.0, 14)
    train_vol_kdv = VolumeQuadrature(train_x_vol[:, None], train_w_vol)

    def _kdv_residual(u: DomainFunction) -> DomainFunction:
        u_t = phx.operators.differential.dt(u)
        u_x = phx.operators.differential.partial_x(u, var="x")
        u_xxx = phx.operators.differential.partial_n(u, order=3, var="x")
        return u_t + u_xxx + u * u_x

    def build_kdv_window(
        window_index: int,
        bounds: tuple[Array, Array],
        u0_fn: Callable[[Array], Array],
        previous_terminal: Mapping[str, DomainFunction] | None,
    ) -> GlobalRelationWindowProblem:
        del previous_terminal
        t0 = float(jax.device_get(bounds[0]))
        t1 = float(jax.device_get(bounds[1]))
        st_plan = build_spacetime_window_plan(
            spatial_identity=kdv_spatial_id,
            partition=kdv_partition,
            test_basis=SpaceTimeDispersionBasis(
                (-1.0, 1.0), (0.0, 0.0, 0.0, 1.0), wavenumbers, t_start=t0, t_end=t1
            ),
            spatial_lift=kdv_lift,
            spatial_volume_quadrature=train_vol_kdv,
            spatial_boundary_quadrature=bnd_kdv,
            t_start=t0,
            t_end=t1,
            num_nested_windows=2,
            num_time_modes=3,
            time_quadrature_order=6,
            auxiliary_time_modes=5,
            rule="projected",
            is_linear=False,
        )
        prepared = prepare_spacetime_global_relation(st_plan)
        completion = GlobalRelationCompletion(
            prepared,
            source_field="u",
            nonlinear_term=None,
            boundary_data={"initial_fn": u0_fn, "boundary_data_fn": kdv_boundary_data_fn},
            solver_config=GlobalRelationSolverConfig(
                max_iterations=25, residual_tolerance=1e-12
            ),
        )
        st_domain = iv_domain @ TimeInterval(t0, t1, label="t")
        model = phx.nn.models.MLP(
            in_size=2,
            out_size="scalar",
            hidden_sizes=(6,),
            activation=jnp.tanh,
            rwf=False,
            key=jr.key(30 + window_index),
        )
        functions = {"u": st_domain.Model("x", "t")(model)}
        cond, program = build_global_relation_enforcement(functions, completion)

        col_t, _ = _gl_interval(t0 + 0.02 * (t1 - t0), t1, 4)
        x_rep = np.tile(col_x[:, None], (col_t.shape[0], 1))
        t_rep = np.repeat(col_t, col_x.shape[0])
        batch = st_domain.component().points(
            {
                "x": jnp.asarray(x_rep, dtype=jnp.float64),
                "t": jnp.asarray(t_rep, dtype=jnp.float64),
            }
        )
        source = fixed(from_samples(mean_over(st_domain.component()), batch))
        term = phx.terms.ResidualPenalty(
            phx.conditions.Residual("u", st_domain.component(), _kdv_residual),
            source,
            label="kdv_pde",
        )
        solver = FunctionalSolver(functions=functions, terms=(term,), enforcement=program)
        return GlobalRelationWindowProblem(
            solver=solver,
            completion=completion,
            condition=cond,
            seam_probe_coords=probe_x,
        )

    schedule = CausalTimeSlabSchedule((0.0, 0.1, 0.2))
    adapter = GlobalRelationWindowAdapter(
        field_name="u",
        initial_condition=u0_soliton,
        window_builder=build_kdv_window,
        seam_probe_coords=probe_x,
        transfer_parameters=True,
    )

    untrained_w0 = adapter.build_solver(None, 0, schedule.bounds(0), None)
    eval_t0 = jnp.linspace(0.01, 0.1, 5, dtype=jnp.float64)
    eval_x_grid = jnp.tile(jnp.asarray(probe_x, dtype=jnp.float64), (eval_t0.shape[0], 1))
    eval_t0_grid = jnp.repeat(eval_t0, probe_x.shape[0])
    eval_xt0 = jnp.concatenate([eval_x_grid, eval_t0_grid[:, None]], axis=-1)
    l2_before_w0 = float(
        jnp.sqrt(
            jnp.mean(
                (
                    _eval_completed_spacetime(untrained_w0, eval_x_grid, eval_t0_grid)
                    - u_soliton(eval_xt0)
                )
                ** 2
            )
        )
    )

    plan = FunctionalTimeWindowPlan(
        schedule,
        adapter,
        lambda _: phx.optim.SSBroyden(),
        steps=15,
        training=FunctionalTrainingPlan(),
    )
    result = train_functional_time_windows(None, plan)

    assert bool(result.successful)
    assert len(result.solvers) == 2
    assert len(result.terminal_fields) == 2
    assert len(result.seam_metrics) == 1

    seam = result.seam_metrics[0]
    assert float(seam["seam_max_error"]) < 1e-13
    assert float(seam["seam_l2_error"]) < 1e-13
    assert float(seam["global_relation_stationarity"]) < 1e-11
    assert float(seam["global_relation_residual"]) < 5e-3
    assert 0.0 < float(seam["global_relation_contraction_rate"]) < 1.0

    u0_after = _eval_completed_spacetime(result.solvers[0], eval_x_grid, eval_t0_grid)
    l2_after_w0 = float(jnp.sqrt(jnp.mean((u0_after - u_soliton(eval_xt0)) ** 2)))
    assert l2_after_w0 < 0.08 * l2_before_w0
    assert l2_after_w0 < 1e-3

    eval_t1 = jnp.linspace(0.11, 0.2, 5, dtype=jnp.float64)
    eval_t1_grid = jnp.repeat(eval_t1, probe_x.shape[0])
    eval_xt1 = jnp.concatenate([eval_x_grid, eval_t1_grid[:, None]], axis=-1)
    u1_after = _eval_completed_spacetime(result.solvers[1], eval_x_grid, eval_t1_grid)
    l2_after_w1 = float(jnp.sqrt(jnp.mean((u1_after - u_soliton(eval_xt1)) ** 2)))
    assert l2_after_w1 < 2e-3


# ---------------------------------------------------------------------------
# Test 3: Single-Horizon Equivalence, Contracts, Determinism & Failure Refusals
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_spacetime_window_plan_single_horizon_matches_prepare_global_relation() -> None:
    """For L=1, prepare_spacetime_global_relation equals prepare_global_relation exactly."""
    assert issubclass(NestedWindowDim, pxtyping.Dim)
    assert issubclass(SeamProbeDim, pxtyping.Dim)
    assert issubclass(SpatialCoordDim, pxtyping.Dim)

    spatial_id = EllipticGreenIdentity(2, shift=0.0)
    partition = BoundaryPartition(
        prescribed={"boundary": (TraceComponent("neumann", 1, "dn_u"),)},
        unknown_encoded={"boundary": (TraceComponent("dirichlet", 0, "u"),)},
        patch_order=("boundary",),
    )
    spatial_lift = HarmonicDiskLift(center=(0.0, 0.0), radius=1.0, max_mode=1)
    vol_q, bnd_q = _disk_spatial_quadrature(n_r=6, n_theta=12, n_bnd=16)
    basis = SpaceTimeHeatRadialBasis(
        (0.0, 0.0), 1.0, (0.0, 1.5, 3.0), max_order=1, t_start=0.0, t_end=0.25
    )

    plan_a = build_spacetime_window_plan(
        spatial_identity=spatial_id,
        partition=partition,
        test_basis=basis,
        spatial_lift=spatial_lift,
        spatial_volume_quadrature=vol_q,
        spatial_boundary_quadrature=bnd_q,
        t_start=0.0,
        t_end=0.25,
        num_nested_windows=1,
        num_time_modes=2,
        time_quadrature_order=6,
        rule="projected",
        is_linear=True,
    )
    plan_b = build_spacetime_window_plan(
        spatial_identity=spatial_id,
        partition=partition,
        test_basis=basis,
        spatial_lift=spatial_lift,
        spatial_volume_quadrature=vol_q,
        spatial_boundary_quadrature=bnd_q,
        t_start=0.0,
        t_end=0.25,
        num_nested_windows=1,
        num_time_modes=2,
        time_quadrature_order=6,
        rule="projected",
        is_linear=True,
    )
    plan_diff = build_spacetime_window_plan(
        spatial_identity=spatial_id,
        partition=partition,
        test_basis=basis,
        spatial_lift=spatial_lift,
        spatial_volume_quadrature=vol_q,
        spatial_boundary_quadrature=bnd_q,
        t_start=0.0,
        t_end=0.25,
        num_nested_windows=2,
        num_time_modes=2,
        time_quadrature_order=6,
        rule="projected",
        is_linear=True,
    )
    assert isinstance(plan_a, SpaceTimeWindowPlan)
    assert plan_a.plan_id == plan_b.plan_id
    assert plan_a.plan_id != plan_diff.plan_id
    pxtyping.validate(plan_a)

    prep_st = plan_a.prepare()
    prep_direct = prepare_global_relation(plan_a.as_single_horizon_plan())
    assert prep_st.prepared_id == prep_direct.prepared_id
    np.testing.assert_allclose(prep_st.B, prep_direct.B, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(prep_st.K_star, prep_direct.K_star, rtol=1e-14, atol=1e-14)


@pytest.mark.strict_jax
def test_global_relation_window_adapter_determinism_and_parameter_transfer() -> None:
    """Verify deterministic adapter/plan IDs and transfer_parameters=True vs False."""
    iv_domain = Interval1d(0.0, 1.0, label="x")
    x_vol, w_vol = _gl_interval(0.0, 1.0, 10)
    vol_q = VolumeQuadrature(x_vol[:, None], w_vol)
    bnd_q = {
        "left": BoundaryPatchQuadrature(
            np.asarray([[0.0]], dtype=np.float64),
            np.asarray([[-1.0]], dtype=np.float64),
            np.asarray([1.0], dtype=np.float64),
            aux_bases={"d1_u": np.ones((1, 1), dtype=np.float64)},
        ),
        "right": BoundaryPatchQuadrature(
            np.asarray([[1.0]], dtype=np.float64),
            np.asarray([[1.0]], dtype=np.float64),
            np.asarray([1.0], dtype=np.float64),
        ),
    }
    spatial_id = OrderR1DGreenIdentity((0.0, 0.0, -0.5), shift=0.0)
    partition = BoundaryPartition(
        prescribed={
            "left": (TraceComponent("dirichlet", 0, "u"),),
            "right": (TraceComponent("derivative", 1, "d1_u"),),
        },
        unknown_encoded={"right": (TraceComponent("dirichlet", 0, "u"),)},
        unknown_auxiliary={"left": (TraceComponent("derivative", 1, "d1_u"),)},
        patch_order=("left", "right"),
    )
    sp_lift = EndpointHermiteLift(
        0.0, 1.0, order=2, left_order=1, right_order=1, unknown_jets=(("right", 0),)
    )
    probe_x = np.linspace(0.0, 1.0, 9, dtype=np.float64)[:, None]

    def _u0(x: Array) -> Array:
        return (
            jnp.asarray(1.0, dtype=jnp.float64)
            + jnp.asarray(0.2, dtype=jnp.float64) * x[..., 0]
        )

    def _pde_res(u: DomainFunction) -> DomainFunction:
        return phx.operators.differential.dt(u) - jnp.asarray(
            0.5, dtype=jnp.float64
        ) * phx.operators.differential.laplacian(u, var="x")

    def _build_window(
        window_index: int,
        bounds: tuple[Array, Array],
        u0_fn: Callable[[Array], Array],
        previous_terminal: Mapping[str, DomainFunction] | None,
    ) -> GlobalRelationWindowProblem:
        del previous_terminal
        t0 = float(jax.device_get(bounds[0]))
        t1 = float(jax.device_get(bounds[1]))
        st_plan = build_spacetime_window_plan(
            spatial_identity=spatial_id,
            partition=partition,
            test_basis=SpaceTimeDispersionBasis(
                (0.0, 1.0),
                (0.0, 0.0, -0.5),
                (1.0, 2.0, 3.0, 4.0, 5.0),
                t_start=t0,
                t_end=t1,
            ),
            spatial_lift=sp_lift,
            spatial_volume_quadrature=vol_q,
            spatial_boundary_quadrature=bnd_q,
            t_start=t0,
            t_end=t1,
            num_nested_windows=2,
            num_time_modes=2,
            time_quadrature_order=6,
            auxiliary_time_modes=3,
            rule="projected",
            is_linear=True,
        )
        prepared = prepare_spacetime_global_relation(st_plan)
        completion = GlobalRelationCompletion(
            prepared,
            source_field="u",
            nonlinear_term=None,
            boundary_data={"initial_fn": u0_fn, "right:d1_u": 0.2},
        )
        st_domain = iv_domain @ TimeInterval(t0, t1, label="t")
        model = phx.nn.models.MLP(
            in_size=2,
            out_size="scalar",
            hidden_sizes=(6,),
            activation=jnp.tanh,
            rwf=False,
            key=jr.key(100 + window_index),
        )
        functions = {"u": st_domain.Model("x", "t")(model)}
        cond, program = build_global_relation_enforcement(functions, completion)
        batch = st_domain.component().points(
            {
                "x": jnp.asarray(probe_x, dtype=jnp.float64),
                "t": jnp.full((probe_x.shape[0],), 0.5 * (t0 + t1), dtype=jnp.float64),
            }
        )
        term = phx.terms.ResidualPenalty(
            phx.conditions.Residual("u", st_domain.component(), _pde_res),
            fixed(from_samples(mean_over(st_domain.component()), batch)),
        )
        solver = FunctionalSolver(functions=functions, terms=(term,), enforcement=program)
        problem = GlobalRelationWindowProblem(
            solver=solver,
            completion=completion,
            condition=cond,
            seam_probe_coords=probe_x,
        )
        pxtyping.validate(problem)
        return problem

    adapter_true_a = GlobalRelationWindowAdapter(
        field_name="u",
        initial_condition=_u0,
        window_builder=_build_window,
        seam_probe_coords=probe_x,
        transfer_parameters=True,
    )
    adapter_true_b = GlobalRelationWindowAdapter(
        field_name="u",
        initial_condition=_u0,
        window_builder=_build_window,
        seam_probe_coords=probe_x,
        transfer_parameters=True,
    )
    adapter_false = GlobalRelationWindowAdapter(
        field_name="u",
        initial_condition=_u0,
        window_builder=_build_window,
        seam_probe_coords=probe_x,
        transfer_parameters=False,
    )
    assert adapter_true_a.adapter_id == adapter_true_b.adapter_id
    assert adapter_true_a.adapter_id != adapter_false.adapter_id

    schedule = CausalTimeSlabSchedule((0.0, 0.2, 0.4))
    plan_a = FunctionalTimeWindowPlan(
        schedule, adapter_true_a, lambda _: phx.optim.sgd(1e-2), steps=1
    )
    plan_b = FunctionalTimeWindowPlan(
        schedule, adapter_true_b, lambda _: phx.optim.sgd(1e-2), steps=1
    )
    plan_f = FunctionalTimeWindowPlan(
        schedule, adapter_false, lambda _: phx.optim.sgd(1e-2), steps=1
    )
    assert plan_a.plan_id == plan_b.plan_id
    assert plan_a.plan_id != plan_f.plan_id

    # Build and train window 0, then compare transfer_parameters=True vs False on window 1.
    w0 = adapter_true_a.build_solver(None, 0, schedule.bounds(0), None)
    trained_w0 = w0.solve(
        num_iter=2,
        optim=phx.optim.sgd(1e-2),
        training=FunctionalTrainingPlan(),
        log_every=0,
    )
    term_w0 = adapter_true_a.terminal_fields(trained_w0, 0, schedule.bounds(0))

    w1_warm = adapter_true_a.build_solver(trained_w0, 1, schedule.bounds(1), term_w0)
    w1_cold = adapter_false.build_solver(trained_w0, 1, schedule.bounds(1), term_w0)
    assert w1_warm.training_state is None
    assert w1_cold.training_state is None

    p_w0 = jax.tree.leaves(partition_parameters(trained_w0.functions)[0])
    p_warm = jax.tree.leaves(partition_parameters(w1_warm.functions)[0])
    p_cold = jax.tree.leaves(partition_parameters(w1_cold.functions)[0])
    for leaf_0, leaf_warm in zip(p_w0, p_warm, strict=True):
        np.testing.assert_array_equal(leaf_0, leaf_warm)
    diffs = [float(jnp.max(jnp.abs(a - b))) for a, b in zip(p_w0, p_cold, strict=True)]
    assert max(diffs) > 1e-3


@pytest.mark.strict_jax
def test_global_relation_window_validation_and_failure_refusals() -> None:
    """Refuse invalid window counts, bounds, field names, probe shapes, and bad gates."""
    spatial_id = EllipticGreenIdentity(2, shift=0.0)
    partition = BoundaryPartition(
        prescribed={"boundary": (TraceComponent("neumann", 1, "dn_u"),)},
        unknown_encoded={"boundary": (TraceComponent("dirichlet", 0, "u"),)},
        patch_order=("boundary",),
    )
    spatial_lift = HarmonicDiskLift(center=(0.0, 0.0), radius=1.0, max_mode=1)
    vol_q, bnd_q = _disk_spatial_quadrature(n_r=4, n_theta=8, n_bnd=12)
    basis = SpaceTimeHeatRadialBasis(
        (0.0, 0.0), 1.0, (0.0, 1.5), max_order=1, t_start=0.0, t_end=0.25
    )

    with pytest.raises(ValueError, match="num_nested_windows"):
        build_spacetime_window_plan(
            spatial_identity=spatial_id,
            partition=partition,
            test_basis=basis,
            spatial_lift=spatial_lift,
            spatial_volume_quadrature=vol_q,
            spatial_boundary_quadrature=bnd_q,
            t_start=0.0,
            t_end=0.25,
            num_nested_windows=0,
        )

    with pytest.raises(ValueError, match="t_end > t_start"):
        build_spacetime_window_plan(
            spatial_identity=spatial_id,
            partition=partition,
            test_basis=basis,
            spatial_lift=spatial_lift,
            spatial_volume_quadrature=vol_q,
            spatial_boundary_quadrature=bnd_q,
            t_start=0.5,
            t_end=0.25,
        )

    with pytest.raises(ValueError, match="spatial AbstractGreenIdentity"):
        build_spacetime_window_plan(
            spatial_identity=EvolutionGreenIdentity(spatial_id, (0.25,), t_start=0.0),
            partition=partition,
            test_basis=basis,
            spatial_lift=spatial_lift,
            spatial_volume_quadrature=vol_q,
            spatial_boundary_quadrature=bnd_q,
            t_start=0.0,
            t_end=0.25,
        )

    with pytest.raises(ValueError, match="spatial lift"):
        build_spacetime_window_plan(
            spatial_identity=spatial_id,
            partition=partition,
            test_basis=basis,
            spatial_lift=SpaceTimeIncrementalLift(spatial_lift, t0=0.0, t1=0.25),
            spatial_volume_quadrature=vol_q,
            spatial_boundary_quadrature=bnd_q,
            t_start=0.0,
            t_end=0.25,
        )

    with pytest.raises(ValueError, match="rule"):
        build_spacetime_window_plan(
            spatial_identity=spatial_id,
            partition=partition,
            test_basis=basis,
            spatial_lift=spatial_lift,
            spatial_volume_quadrature=vol_q,
            spatial_boundary_quadrature=bnd_q,
            t_start=0.0,
            t_end=0.25,
            rule="invalid-rule",  # ty: ignore[invalid-argument-type]
        )

    # Gate vanishing refusal on nested L=2 (dn_u unknown_encoded with gate_order=1).
    bad_part = BoundaryPartition(
        prescribed={"boundary": (TraceComponent("dirichlet", 0, "u"),)},
        unknown_encoded={"boundary": (TraceComponent("neumann", 1, "dn_u"),)},
        patch_order=("boundary",),
    )
    bad_plan = build_spacetime_window_plan(
        spatial_identity=spatial_id,
        partition=bad_part,
        test_basis=basis,
        spatial_lift=HarmonicDiskLift(max_mode=1, gate_order=1),
        spatial_volume_quadrature=vol_q,
        spatial_boundary_quadrature=bnd_q,
        t_start=0.0,
        t_end=0.25,
        num_nested_windows=2,
        num_time_modes=2,
    )
    with pytest.raises(ValueError, match="gate vanishes insufficiently"):
        prepare_spacetime_global_relation(bad_plan)

    # Adapter validation refusals: empty field_name, bad seam_probe_coords, missing terminal.
    def _dummy_ic(x: Array) -> Array:
        return jnp.zeros(x.shape[:-1], dtype=jnp.float64)

    def _dummy_builder(
        idx: int,
        bounds: tuple[Array, Array],
        u0_fn: Callable[[Array], Array],
        prev: Mapping[str, DomainFunction] | None,
    ) -> GlobalRelationWindowProblem:
        del idx, bounds, u0_fn, prev
        raise RuntimeError("Should not be reached.")

    with pytest.raises(ValueError, match="field_name"):
        GlobalRelationWindowAdapter(
            field_name="   ",
            initial_condition=_dummy_ic,
            window_builder=_dummy_builder,
        )

    with pytest.raises(ValueError, match="seam_probe_coords"):
        GlobalRelationWindowAdapter(
            field_name="u",
            initial_condition=_dummy_ic,
            window_builder=_dummy_builder,
            seam_probe_coords=np.asarray([0.0, 1.0], dtype=np.float64),
        )

    with pytest.raises(ValueError, match="finite"):
        GlobalRelationWindowAdapter(
            field_name="u",
            initial_condition=_dummy_ic,
            window_builder=_dummy_builder,
            seam_probe_coords=np.asarray([[0.0, np.nan]], dtype=np.float64),
        )

    valid_adapter = GlobalRelationWindowAdapter(
        field_name="u",
        initial_condition=_dummy_ic,
        window_builder=_dummy_builder,
    )
    with pytest.raises(ValueError, match="previous_terminal"):
        valid_adapter.build_solver(
            None,
            1,
            (jnp.asarray(0.25, dtype=jnp.float64), jnp.asarray(0.5, dtype=jnp.float64)),
            None,
        )

    with pytest.raises(ValueError, match="t_start < t_end"):
        valid_adapter.build_solver(
            None,
            0,
            (jnp.asarray(0.5, dtype=jnp.float64), jnp.asarray(0.25, dtype=jnp.float64)),
            None,
        )


# ---------------------------------------------------------------------------
# Test 4: Audit Regressions — M1 (Probe Honoring, Deduplication, Step, IC, ID, initial_fn)
# ---------------------------------------------------------------------------


def _seam_probe_case() -> tuple[
    np.ndarray,
    VolumeQuadrature,
    dict[str, BoundaryPatchQuadrature],
    OrderR1DGreenIdentity,
    BoundaryPartition,
    EndpointHermiteLift,
]:
    x_vol, w_vol = _gl_interval(0.0, 1.0, 8)
    vol_q = VolumeQuadrature(x_vol[:, None], w_vol)
    bnd_q = {
        "left": BoundaryPatchQuadrature(
            np.asarray([[0.0]], dtype=np.float64),
            np.asarray([[-1.0]], dtype=np.float64),
            np.asarray([1.0], dtype=np.float64),
            aux_bases={"d1_u": np.ones((1, 1), dtype=np.float64)},
        ),
        "right": BoundaryPatchQuadrature(
            np.asarray([[1.0]], dtype=np.float64),
            np.asarray([[1.0]], dtype=np.float64),
            np.asarray([1.0], dtype=np.float64),
        ),
    }
    spatial_id = OrderR1DGreenIdentity((0.0, 0.0, -0.5), shift=0.0)
    partition = BoundaryPartition(
        prescribed={
            "left": (TraceComponent("dirichlet", 0, "u"),),
            "right": (TraceComponent("derivative", 1, "d1_u"),),
        },
        unknown_encoded={"right": (TraceComponent("dirichlet", 0, "u"),)},
        unknown_auxiliary={"left": (TraceComponent("derivative", 1, "d1_u"),)},
        patch_order=("left", "right"),
    )
    sp_lift = EndpointHermiteLift(
        0.0, 1.0, order=2, left_order=1, right_order=1, unknown_jets=(("right", 0),)
    )
    return x_vol, vol_q, bnd_q, spatial_id, partition, sp_lift


def _prepare_seam_probe_reference() -> tuple[np.ndarray, PreparedGlobalRelation]:
    x_vol, vol_q, bnd_q, spatial_id, partition, sp_lift = _seam_probe_case()
    st_plan = build_spacetime_window_plan(
        spatial_identity=spatial_id,
        partition=partition,
        test_basis=SpaceTimeDispersionBasis(
            (0.0, 1.0), (0.0, 0.0, -0.5), (1.0, 2.0, 3.0, 4.0), t_start=0.0, t_end=0.2
        ),
        spatial_lift=sp_lift,
        spatial_volume_quadrature=vol_q,
        spatial_boundary_quadrature=bnd_q,
        t_start=0.0,
        t_end=0.2,
        num_nested_windows=3,
        num_time_modes=2,
        time_quadrature_order=5,
        auxiliary_time_modes=3,
        rule="projected",
        is_linear=True,
    )
    return x_vol, prepare_spacetime_global_relation(st_plan)


@pytest.mark.strict_jax
def test_spacetime_default_probes_deduplicate_nested_horizons() -> None:
    x_vol, prepared = _prepare_seam_probe_reference()
    assert prepared.end_coords is not None
    # L=3 nested horizons -> end_coords has 3 * n_x rows, default probes deduplicate to n_x!
    assert prepared.end_coords.shape[0] == 3 * x_vol.shape[0]
    completion = GlobalRelationCompletion(
        prepared,
        source_field="u",
        nonlinear_term=None,
        boundary_data={
            "initial_fn": lambda x: jnp.ones(x.shape[:-1], dtype=jnp.float64),
            "right:d1_u": 0.0,
        },
    )
    dedup_probes = _default_probe_coords_from_completion(completion)
    assert dedup_probes.shape == (x_vol.shape[0], 1)
    np.testing.assert_allclose(dedup_probes[:, 0], x_vol, rtol=1e-14, atol=1e-14)


def _seam_initial_condition(x: Array) -> Array:
    return (
        jnp.asarray(1.0, dtype=jnp.float64)
        + jnp.asarray(0.25, dtype=jnp.float64) * x[..., 0]
    )


def _seam_probe_adapter() -> GlobalRelationWindowAdapter:
    _, vol_q, bnd_q, spatial_id, partition, sp_lift = _seam_probe_case()
    iv_domain = Interval1d(0.0, 1.0, label="x")
    custom_probe = np.asarray([[0.75]], dtype=np.float64)

    def _build(
        window_index: int,
        bounds: tuple[Array, Array],
        u0_fn: Callable[[Array], Array],
        previous_terminal: Mapping[str, DomainFunction] | None,
    ) -> GlobalRelationWindowProblem:
        del previous_terminal
        if window_index == 0:
            # Scalar, 1D point, and batched 2D array must all evaluate cleanly!
            assert u0_fn(jnp.asarray(0.5, dtype=jnp.float64)).shape == ()
            assert u0_fn(jnp.asarray([0.5], dtype=jnp.float64)).shape == ()
            assert u0_fn(jnp.asarray([[0.2], [0.8]], dtype=jnp.float64)).shape == (2,)
        t0 = float(jax.device_get(bounds[0]))
        t1 = float(jax.device_get(bounds[1]))
        plan = build_spacetime_window_plan(
            spatial_identity=spatial_id,
            partition=partition,
            test_basis=SpaceTimeDispersionBasis(
                (0.0, 1.0), (0.0, 0.0, -0.5), (1.0, 2.0, 3.0, 4.0), t_start=t0, t_end=t1
            ),
            spatial_lift=sp_lift,
            spatial_volume_quadrature=vol_q,
            spatial_boundary_quadrature=bnd_q,
            t_start=t0,
            t_end=t1,
            num_nested_windows=2,
            num_time_modes=2,
            time_quadrature_order=5,
            auxiliary_time_modes=3,
            rule="projected",
            is_linear=True,
        )
        prep_w = prepare_spacetime_global_relation(plan)
        comp_w = GlobalRelationCompletion(
            prep_w,
            source_field="u",
            nonlinear_term=None,
            boundary_data={"initial_fn": u0_fn, "right:d1_u": 0.25},
        )
        st_domain = iv_domain @ TimeInterval(t0, t1, label="t")
        model = phx.nn.models.MLP(
            in_size=2,
            out_size="scalar",
            hidden_sizes=(4,),
            activation=jnp.tanh,
            rwf=False,
            key=jr.key(200 + window_index),
        )
        fns = {"u": st_domain.Model("x", "t")(model)}
        cond, program = build_global_relation_enforcement(fns, comp_w)
        batch = st_domain.component().points(
            {
                "x": jnp.asarray([[0.5]], dtype=jnp.float64),
                "t": jnp.asarray([0.5 * (t0 + t1)], dtype=jnp.float64),
            }
        )
        term = phx.terms.ResidualPenalty(
            phx.conditions.Residual(
                "u",
                st_domain.component(),
                lambda u: phx.operators.differential.dt(u),
            ),
            fixed(from_samples(mean_over(st_domain.component()), batch)),
        )
        solver = FunctionalSolver(functions=fns, terms=(term,), enforcement=program)
        return GlobalRelationWindowProblem(
            solver=solver,
            completion=comp_w,
            condition=cond,
            seam_probe_coords=custom_probe,
        )

    return GlobalRelationWindowAdapter(
        field_name="u",
        initial_condition=_seam_initial_condition,
        window_builder=_build,
        seam_probe_coords=None,
    )


@pytest.mark.strict_jax
def test_spacetime_terminal_field_uses_committed_enforcement_step() -> None:
    adapter = _seam_probe_adapter()
    schedule = CausalTimeSlabSchedule((0.0, 0.2, 0.4))
    _, prepared = _prepare_seam_probe_reference()
    iv_domain = Interval1d(0.0, 1.0, label="x")
    # Verify _realize_completed_window_field preserves committed accepted_step (NOT +1)
    # via a PerStepRealizationSource that would refresh if accepted_step incremented to 3!
    refreshed_steps: list[int] = []

    def _per_step_bd(ctx: Any) -> dict[str, Any]:
        refreshed_steps.append(ctx.accepted_step)
        return {"initial_fn": _seam_initial_condition, "right:d1_u": 0.25}

    st_dom_step = iv_domain @ TimeInterval(0.0, 0.2, label="t")
    per_step_comp = GlobalRelationCompletion(
        prepared,
        source_field="u",
        nonlinear_term=None,
        boundary_data_source=PerStepRealizationSource("boundary_data", _per_step_bd),
    )
    per_step_model = phx.nn.models.MLP(
        in_size=2,
        out_size="scalar",
        hidden_sizes=(4,),
        activation=jnp.tanh,
        rwf=False,
        key=jr.key(215),
    )
    per_step_fns = {"u": st_dom_step.Model("x", "t")(per_step_model)}
    _, per_step_prog = build_global_relation_enforcement(per_step_fns, per_step_comp)
    per_step_batch = st_dom_step.component().points(
        {
            "x": jnp.asarray([[0.5]], dtype=jnp.float64),
            "t": jnp.asarray([0.1], dtype=jnp.float64),
        }
    )
    per_step_term = phx.terms.ResidualPenalty(
        phx.conditions.Residual(
            "u", st_dom_step.component(), lambda u: phx.operators.differential.dt(u)
        ),
        fixed(from_samples(mean_over(st_dom_step.component()), per_step_batch)),
    )
    per_step_solver = FunctionalSolver(
        functions=per_step_fns, terms=(per_step_term,), enforcement=per_step_prog
    ).solve(
        num_iter=2,
        optim=phx.optim.sgd(1e-2),
        training=FunctionalTrainingPlan(),
        jit=False,
        log_every=0,
    )
    assert per_step_solver.training_state is not None
    assert per_step_solver.training_state.enforcement_state is not None
    assert per_step_solver.training_state.enforcement_state.accepted_step == 2
    refreshed_steps.clear()
    terminal_ps = adapter.terminal_fields(per_step_solver, 0, schedule.bounds(0))
    assert isinstance(terminal_ps["u"], DomainFunction)
    # Zero spurious step-3 refresh because accepted_step stayed at committed step 2!
    assert refreshed_steps == []


@pytest.mark.strict_jax
def test_spacetime_seam_metrics_use_window_local_probe() -> None:
    adapter = _seam_probe_adapter()
    schedule = CausalTimeSlabSchedule((0.0, 0.2, 0.4))
    w0 = adapter.build_solver(None, 0, schedule.bounds(0), None)
    trained_w0 = w0.solve(
        num_iter=2,
        optim=phx.optim.sgd(1e-2),
        training=FunctionalTrainingPlan(),
        log_every=0,
    )
    # Verify build_window + seam_metrics_with_context honors problem.seam_probe_coords
    # (custom_probe=[[0.75]]) with zero global adapter cache!
    # Construct a mismatched previous_terminal whose error at x=0.75 is distinct (3.0)
    # from its error elsewhere so the probe choice is observable!
    true_term = adapter.terminal_fields(trained_w0, 0, schedule.bounds(0))["u"]
    w1, window_ctx = adapter.build_window(
        trained_w0,
        1,
        schedule.bounds(1),
        {"u": true_term},
    )
    perturbed_term = DomainFunction(
        domain=true_term.domain,
        deps=true_term.deps,
        func=lambda x: (
            true_term.func(x)
            + jnp.asarray(4.0, dtype=jnp.float64) * jnp.asarray(x, dtype=jnp.float64)
        ),
    )
    seam = adapter.seam_metrics_with_context(
        {"u": perturbed_term}, w1, 1, schedule.bounds(1), window_ctx
    )
    # At custom_probe x=0.75, |4.0 * 0.75| == 3.0 exactly!
    np.testing.assert_allclose(seam["seam_max_error"], 3.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(seam["seam_l2_error"], 3.0, rtol=1e-12, atol=1e-12)
    # Without window_context, seam_metrics falls back cleanly to deduplicated completion probes.
    fallback_seam = adapter.seam_metrics({"u": perturbed_term}, w1, 1, schedule.bounds(1))
    assert float(fallback_seam["seam_max_error"]) > 3.0


@pytest.mark.strict_jax
def test_spacetime_adapter_id_tracks_closed_over_initial_amplitude() -> None:
    builder = _seam_probe_adapter().window_builder

    def _make_ic(amp: float) -> Callable[[Array], Array]:
        def _ic(x: Array) -> Array:
            return jnp.asarray(amp, dtype=jnp.float64) * x[..., 0]

        return _ic

    ad_a = GlobalRelationWindowAdapter(
        field_name="u", initial_condition=_make_ic(1.0), window_builder=builder
    )
    ad_b = GlobalRelationWindowAdapter(
        field_name="u", initial_condition=_make_ic(2.0), window_builder=builder
    )
    ad_a2 = GlobalRelationWindowAdapter(
        field_name="u", initial_condition=_make_ic(1.0), window_builder=builder
    )
    assert ad_a.adapter_id == ad_a2.adapter_id
    assert ad_a.adapter_id != ad_b.adapter_id


@pytest.mark.strict_jax
def test_spacetime_multi_horizon_rhs_prefers_initial_fn_to_stale_u0() -> None:
    _, prepared = _prepare_seam_probe_reference()
    rhs_with_initial = prepared.rhs_evaluator(
        {
            "initial_fn": lambda x: jnp.full(x.shape[:-1], 2.0, dtype=jnp.float64),
            "right:d1_u": 0.0,
        }
    )
    rhs_with_stale_u0 = prepared.rhs_evaluator(
        {
            "initial_fn": lambda x: jnp.full(x.shape[:-1], 2.0, dtype=jnp.float64),
            "u0": lambda x: jnp.full(x.shape[:-1], 999.0, dtype=jnp.float64),
            "right:d1_u": 0.0,
        }
    )
    np.testing.assert_allclose(
        rhs_with_initial, rhs_with_stale_u0, rtol=1e-14, atol=1e-14
    )


@dataclasses.dataclass(frozen=True)
class _WindowIcConfig:
    amplitude: float
    active_modes: frozenset[int]


@final
class _ConstantOffsetRealization(AbstractFieldRealization):
    """Suffix realization shifting field 'u' by a fixed scalar offset."""

    offset: float = eqx.field(static=True)
    provider_id: str = eqx.field(static=True)

    def __init__(self, offset: float, /) -> None:
        self.offset = float(offset)
        self.provider_id = "test:window-constant-offset"

    def admission(self, condition: Condition, /) -> RealizationAdmission:
        return RealizationAdmission(
            reads=condition.fields.sources,
            writes=condition.fields.sources,
            establishes=(condition.condition_id,),
        )

    def realize(
        self,
        fields: FieldMap,
        state: RealizationLifecycleState | None = None,
        *,
        context: ConditionEvaluationContext,
    ) -> FieldRealizationResult:
        current = RealizationLifecycleState.initial() if state is None else state
        u_fn = fields["u"]
        delta = jnp.asarray(self.offset, dtype=jnp.float64)
        shifted = DomainFunction(
            domain=u_fn.domain,
            deps=u_fn.deps,
            func=lambda *args, **kwargs: u_fn.func(*args, **kwargs) + delta,
            metadata=u_fn.metadata,
        )
        stamp = ConditionRealizationStamp(
            context.condition_id,
            "window-offset",
            f"offset-{self.offset}",
            self.provider_id,
            quantifier=context.quantifier,
            exact=True,
        )
        return FieldRealizationResult.success(
            {**dict(fields), "u": shifted}, state=current, stamp=stamp
        )


def _optimizer_window_initial_value(x: Array) -> Array:
    return (
        jnp.asarray(1.0, dtype=jnp.float64)
        + jnp.asarray(0.2, dtype=jnp.float64) * x[..., 0]
    )


def _make_builder(
    attach_suffix: bool, *, suffix_offset: float = 2.5
) -> Callable[..., GlobalRelationWindowProblem]:
    spatial_id = OrderR1DGreenIdentity((0.0, 0.0, -0.5), shift=0.0)
    partition = BoundaryPartition(
        prescribed={
            "left": (TraceComponent("dirichlet", 0, "u"),),
            "right": (TraceComponent("derivative", 1, "d1_u"),),
        },
        unknown_encoded={"right": (TraceComponent("dirichlet", 0, "u"),)},
        unknown_auxiliary={"left": (TraceComponent("derivative", 1, "d1_u"),)},
        patch_order=("left", "right"),
    )
    sp_lift = EndpointHermiteLift(
        0.0, 1.0, order=2, left_order=1, right_order=1, unknown_jets=(("right", 0),)
    )
    x_vol, w_vol = _gl_interval(0.0, 1.0, 6)
    vol_q = VolumeQuadrature(x_vol[:, None], w_vol)
    bnd_q = {
        "left": BoundaryPatchQuadrature(
            np.asarray([[0.0]], dtype=np.float64),
            np.asarray([[-1.0]], dtype=np.float64),
            np.asarray([1.0], dtype=np.float64),
            aux_bases={"d1_u": np.ones((1, 1), dtype=np.float64)},
        ),
        "right": BoundaryPatchQuadrature(
            np.asarray([[1.0]], dtype=np.float64),
            np.asarray([[1.0]], dtype=np.float64),
            np.asarray([1.0], dtype=np.float64),
        ),
    }
    iv_domain = Interval1d(0.0, 1.0, label="x")
    custom_probe = np.asarray([[0.65]], dtype=np.float64)

    def _build(
        window_index: int,
        bounds: tuple[Array, Array],
        u0_fn: Callable[[Array], Array],
        previous_terminal: Mapping[str, DomainFunction] | None,
    ) -> GlobalRelationWindowProblem:
        del previous_terminal
        t0 = float(jax.device_get(bounds[0]))
        t1 = float(jax.device_get(bounds[1]))
        plan = build_spacetime_window_plan(
            spatial_identity=spatial_id,
            partition=partition,
            test_basis=SpaceTimeDispersionBasis(
                (0.0, 1.0),
                (0.0, 0.0, -0.5),
                (1.0, 2.0, 3.0, 4.0),
                t_start=t0,
                t_end=t1,
            ),
            spatial_lift=sp_lift,
            spatial_volume_quadrature=vol_q,
            spatial_boundary_quadrature=bnd_q,
            t_start=t0,
            t_end=t1,
            num_nested_windows=2,
            num_time_modes=2,
            time_quadrature_order=5,
            auxiliary_time_modes=3,
            rule="projected",
            is_linear=True,
        )
        prep = prepare_spacetime_global_relation(plan)
        comp = GlobalRelationCompletion(
            prep,
            source_field="u",
            nonlinear_term=None,
            boundary_data={"initial_fn": u0_fn, "left:u": 1.0, "right:d1_u": 0.2},
        )
        st_domain = iv_domain @ TimeInterval(t0, t1, label="t")
        model = phx.nn.models.MLP(
            in_size=2,
            out_size="scalar",
            hidden_sizes=(4,),
            activation=jnp.tanh,
            rwf=False,
            key=jr.key(300 + window_index),
        )
        fns = {"u": st_domain.Model("x", "t")(model)}
        cond, base_prog = build_global_relation_enforcement(fns, comp)
        if attach_suffix:
            zero_fn = st_domain.Function("x", "t")(
                lambda _x, _t: jnp.asarray(0.0, dtype=jnp.float64)
            )
            suffix_cond = Condition(
                "suffix-offset",
                ProductFieldSpec((FieldSpec("u", FieldCodomain(st_domain.component())),)),
                CallableConditionOperator(lambda _vals, **_kw: zero_fn),
                FieldCodomain(st_domain.component()),
                Equality(zero_fn),
                quantifier=ConditionQuantifier.deterministic,
            )
            program = EnforcementProgram.build(
                functions=fns,
                specs=(
                    *base_prog.realization_specs,
                    EnforcementSpec(
                        suffix_cond,
                        realization=_ConstantOffsetRealization(suffix_offset),
                    ),
                ),
            )
        else:
            program = base_prog
        batch = st_domain.component().points(
            {
                "x": jnp.asarray([[0.5]], dtype=jnp.float64),
                "t": jnp.asarray([0.5 * (t0 + t1)], dtype=jnp.float64),
            }
        )
        term = phx.terms.ResidualPenalty(
            phx.conditions.Residual(
                "u",
                st_domain.component(),
                lambda u: phx.operators.differential.dt(u),
            ),
            fixed(from_samples(mean_over(st_domain.component()), batch)),
        )
        solver = FunctionalSolver(functions=fns, terms=(term,), enforcement=program)
        return GlobalRelationWindowProblem(
            solver=solver,
            completion=comp,
            condition=cond,
            seam_probe_coords=custom_probe,
        )

    return _build


@pytest.mark.strict_jax
def test_multiwindow_optimizer_transfer_roundtrip_resets_enforcement_steps() -> None:
    schedule = CausalTimeSlabSchedule((0.0, 0.2, 0.4))
    adapter = GlobalRelationWindowAdapter(
        field_name="u",
        initial_condition=_optimizer_window_initial_value,
        window_builder=_make_builder(attach_suffix=False),
        seam_probe_coords=None,
        transfer_parameters=True,
    )
    # 1. C4: Adapter survives JAX PyTree roundtrip cleanly with zero global state!
    leaves, treedef = jax.tree.flatten(adapter)
    roundtripped = jax.tree.unflatten(treedef, leaves)
    assert isinstance(roundtripped, GlobalRelationWindowAdapter)
    assert roundtripped.adapter_id == adapter.adapter_id

    # 2. C3 + C4: transfer_optimizer_state=True resets Window 1 enforcement_state cleanly
    # (no accepted_step rewind!) and honors stack-threaded problem.seam_probe_coords.
    window_plan = FunctionalTimeWindowPlan(
        schedule,
        roundtripped,
        lambda _: phx.optim.sgd(1e-2, momentum=0.9),
        steps=2,
        training=FunctionalTrainingPlan(),
        transfer_optimizer_state=True,
    )
    result = train_functional_time_windows(None, window_plan)
    assert result.successful
    assert len(result.solvers) == 2
    assert len(result.seam_metrics) == 1
    assert np.isfinite(float(result.seam_metrics[0]["seam_max_error"]))
    for s_win in result.solvers:
        assert s_win.training_state is not None
        assert s_win.training_state.enforcement_state is not None
        assert s_win.training_state.enforcement_state.accepted_step == 2


@pytest.mark.strict_jax
def test_spacetime_terminal_field_includes_suffix_realization() -> None:
    schedule = CausalTimeSlabSchedule((0.0, 0.2, 0.4))
    suffix_offset = 2.5
    adapter_base = GlobalRelationWindowAdapter(
        field_name="u",
        initial_condition=_optimizer_window_initial_value,
        window_builder=_make_builder(attach_suffix=False),
    )
    adapter_suffix = GlobalRelationWindowAdapter(
        field_name="u",
        initial_condition=_optimizer_window_initial_value,
        window_builder=_make_builder(attach_suffix=True, suffix_offset=suffix_offset),
    )
    s_base, _ = adapter_base.build_window(None, 0, schedule.bounds(0), None)
    s_suffix, _ = adapter_suffix.build_window(None, 0, schedule.bounds(0), None)
    term_base = adapter_base.terminal_fields(s_base, 0, schedule.bounds(0))["u"]
    term_suffix = adapter_suffix.terminal_fields(s_suffix, 0, schedule.bounds(0))["u"]
    x_test = jnp.asarray(0.4, dtype=jnp.float64)
    np.testing.assert_allclose(
        term_suffix.func(x_test) - term_base.func(x_test),
        suffix_offset,
        rtol=1e-12,
        atol=1e-12,
    )
    assert isinstance(eqx.filter(s_base, eqx.is_array), FunctionalSolver)


@pytest.mark.strict_jax
def test_spacetime_adapter_id_canonicalizes_frozenset_closure_config() -> None:
    builder = _make_builder(attach_suffix=False)

    def _make_cfg_ic(cfg: _WindowIcConfig) -> Callable[[Array], Array]:
        def _ic(x: Array) -> Array:
            scale = cfg.amplitude if 1 in cfg.active_modes else 0.0
            return jnp.asarray(scale, dtype=jnp.float64) * x[..., 0]

        return _ic

    ad_dc_1 = GlobalRelationWindowAdapter(
        field_name="u",
        initial_condition=_make_cfg_ic(_WindowIcConfig(1.5, frozenset({0, 1}))),
        window_builder=builder,
    )
    ad_dc_2 = GlobalRelationWindowAdapter(
        field_name="u",
        initial_condition=_make_cfg_ic(_WindowIcConfig(1.5, frozenset({1, 0}))),
        window_builder=builder,
    )
    ad_dc_diff = GlobalRelationWindowAdapter(
        field_name="u",
        initial_condition=_make_cfg_ic(_WindowIcConfig(2.5, frozenset({0, 1}))),
        window_builder=builder,
    )
    assert ad_dc_1.adapter_id == ad_dc_2.adapter_id
    assert ad_dc_1.adapter_id != ad_dc_diff.adapter_id


@pytest.mark.strict_jax
def test_spacetime_probe_deduplication_rejects_nonfinite_coordinates() -> None:
    with pytest.raises(ValueError, match="finite"):
        _unique_first_spatial_block(
            jnp.asarray([[0.0, jnp.nan], [0.5, 0.2]], dtype=jnp.float64)
        )
