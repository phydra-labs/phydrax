#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""1D KdV 1-soliton across 2 causal space-time windows via Global Relation completion.

Solves the third-order nonlinear dispersive Korteweg--de Vries equation

    ∂_t u + ∂_x³ u + ∂_x(0.5 u²) = 0,    (x, t) ∈ [-1, 1] × [0, 0.2],

across two causal time windows [0.0, 0.1] and [0.1, 0.2] using:
- `OrderR1DGreenIdentity` with conservative flux integration by parts
  `F(u) = 0.5 u²` (eliminating spatial derivative evaluation on the nonlinear
  term inside the Global Relation);
- `SpaceTimeDispersionBasis` over `num_nested_windows=2` nested horizons;
- exact SVD annihilation of the two auxiliary traces u_xx(-1, t) and u_xx(1, t)
  so only the single unknown trace u_x(-1, t) is completed via `"projected"`
  fixed-point iteration;
- `GlobalRelationWindowAdapter` + `FunctionalTimeWindowPlan`
  (`train_functional_time_windows`) with zero soft initial-condition or
  boundary-condition penalty terms.

Prints the offline exact-solution audit, inter-window seam continuity
(`seam_max_error`), `global_relation_residual`, contraction rate `q`, and
space-time `L²` accuracy across both windows.

Run from the repository root::

    python examples/global_relation_spacetime_kdv.py
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array

import phydrax as phx
from phydrax.domain import DomainFunction, Interval1d, TimeInterval
from phydrax.enforcement import (
    BoundaryPatchQuadrature,
    GlobalRelationCompletion,
    GlobalRelationSolverConfig,
    VolumeQuadrature,
)
from phydrax.equations import (
    BoundaryPartition,
    OrderR1DGreenIdentity,
    TraceComponent,
)
from phydrax.equations.trefftz import SpaceTimeDispersionBasis
from phydrax.geometry import EndpointHermiteLift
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
    prepare_spacetime_global_relation,
    train_functional_time_windows,
)


K_SOL = 0.35
C_SOL = 4.0 * K_SOL * K_SOL
A_SOL = 12.0 * K_SOL * K_SOL
AUDIT_WAVENUMBERS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)
TRAIN_WAVENUMBERS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)


def _gauss_legendre_interval(
    a: float, b: float, order: int
) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(order)
    half = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    return (mid + half * nodes).astype(np.float64), (half * weights).astype(np.float64)


def _fit_time_increment(
    fn: Callable[[float], float],
    t0: float,
    t1: float,
    num_modes: int,
) -> np.ndarray:
    """Fit ``f(t) - f(t0) = sum_{p=1}^P c_p s P_{p-1}(2s - 1)`` by Gauss least squares."""
    tq, wq = _gauss_legendre_interval(t0, t1, 20)
    s = (tq - t0) / (t1 - t0)
    tau = 2.0 * s - 1.0
    psi = s[:, None] * np.polynomial.legendre.legvander(tau, num_modes - 1)
    y = np.asarray([fn(float(t)) - fn(t0) for t in tq], dtype=np.float64)
    sqrt_w = np.sqrt(wq)
    coeffs, *_ = np.linalg.lstsq(psi * sqrt_w[:, None], y * sqrt_w, rcond=None)
    return coeffs.astype(np.float64)


def _u_soliton(xt: Array) -> Array:
    k_arr = jnp.asarray(K_SOL, dtype=jnp.float64)
    c_arr = jnp.asarray(C_SOL, dtype=jnp.float64)
    a_arr = jnp.asarray(A_SOL, dtype=jnp.float64)
    xi = k_arr * (xt[..., 0] - c_arr * xt[..., 1])
    return a_arr / (jnp.cosh(xi) ** 2)


def _ux_soliton(x_val: float, t: Array) -> Array:
    k_arr = jnp.asarray(K_SOL, dtype=jnp.float64)
    c_arr = jnp.asarray(C_SOL, dtype=jnp.float64)
    a_arr = jnp.asarray(A_SOL, dtype=jnp.float64)
    xi = k_arr * (jnp.asarray(x_val, dtype=jnp.float64) - c_arr * t)
    sech2 = jnp.asarray(1.0, dtype=jnp.float64) / (jnp.cosh(xi) ** 2)
    return jnp.asarray(-2.0, dtype=jnp.float64) * k_arr * a_arr * sech2 * jnp.tanh(xi)


def _u0_soliton(x: Array) -> Array:
    k_arr = jnp.asarray(K_SOL, dtype=jnp.float64)
    a_arr = jnp.asarray(A_SOL, dtype=jnp.float64)
    xi = k_arr * x[..., 0]
    return a_arr / (jnp.cosh(xi) ** 2)


def _kdv_boundary_data(t_scalar: Array) -> dict[str, Array]:
    neg_one = jnp.asarray(-1.0, dtype=jnp.float64)
    pos_one = jnp.asarray(1.0, dtype=jnp.float64)
    return {
        "left_0": _u_soliton(jnp.stack((neg_one, t_scalar))),
        "right_0": _u_soliton(jnp.stack((pos_one, t_scalar))),
        "right_1": _ux_soliton(1.0, t_scalar),
    }


def _kdv_flux(u: Array) -> Array:
    return jnp.asarray(0.5, dtype=jnp.float64) * u * u


def _kdv_pde_residual(u: DomainFunction) -> DomainFunction:
    u_t = phx.operators.differential.dt(u)
    u_x = phx.operators.differential.partial_x(u, var="x")
    u_xxx = phx.operators.differential.partial_n(u, order=3, var="x")
    return u_t + u_xxx + u * u_x


def _eval_completed_spacetime(
    solver: FunctionalSolver,
    x_pts: Array,
    t_pts: Array,
) -> Array:
    completed = solver.ansatz_functions()["u"]
    batch = completed.domain.component().points({"x": x_pts, "t": t_pts})
    return jnp.asarray(completed(batch).data, dtype=jnp.float64).reshape((-1,))


def _build_kdv_setup() -> tuple[
    OrderR1DGreenIdentity,
    BoundaryPartition,
    EndpointHermiteLift,
    dict[str, BoundaryPatchQuadrature],
]:
    """Build the 1D KdV Green identity, FokasNets boundary partition, lift, and endpoint quads."""
    kdv_spatial_id = OrderR1DGreenIdentity(
        (0.0, 0.0, 0.0, 1.0),
        conservative_flux=_kdv_flux,
        flux_id="kdv_quadratic_flux",
    )
    # FokasNets well-posed boundary partition for KdV on [-1, 1]:
    # prescribed: u(-1, t), u(1, t), u_x(1, t);
    # unknown encoded: u_x(-1, t);
    # unknown auxiliary (annihilated by T): u_xx(-1, t), u_xx(1, t).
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
        -1.0,
        1.0,
        order=3,
        left_order=2,
        right_order=2,
        unknown_jets=(("left", 1),),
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


def _run_offline_audit(
    kdv_spatial_id: OrderR1DGreenIdentity,
    kdv_partition: BoundaryPartition,
    kdv_lift: EndpointHermiteLift,
    bnd_kdv: Mapping[str, BoundaryPatchQuadrature],
) -> None:
    """Run the offline exact-solution audit on Window 0 ([0.0, 0.1]) with nested L=2 horizons."""
    x_vol_audit, w_vol_audit = _gauss_legendre_interval(-1.0, 1.0, 20)
    audit_plan = build_spacetime_window_plan(
        spatial_identity=kdv_spatial_id,
        partition=kdv_partition,
        test_basis=SpaceTimeDispersionBasis(
            (-1.0, 1.0),
            (0.0, 0.0, 0.0, 1.0),
            AUDIT_WAVENUMBERS,
            t_start=0.0,
            t_end=0.1,
        ),
        spatial_lift=kdv_lift,
        spatial_volume_quadrature=VolumeQuadrature(x_vol_audit[:, None], w_vol_audit),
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
    z_exact_w0 = _fit_time_increment(
        lambda t: float(_ux_soliton(-1.0, jnp.asarray(t, dtype=jnp.float64))),
        0.0,
        0.1,
        4,
    )
    audit = prep_audit.audit_exact_solution(
        _u_soliton,
        None,
        {"initial_fn": _u0_soliton, "boundary_data_fn": _kdv_boundary_data},
        z_exact=z_exact_w0,
        tolerance=1e-9,
    )
    print("=== Offline Space-Time KdV Audit (Window 0: [0.0, 0.1]) ===")
    print(
        f"m={prep_audit.num_unknowns}, m_aux={prep_audit.num_aux}, "
        f"n_reduced={prep_audit.num_reduced}, cond(K*)={prep_audit.cond_K_star:.3e}, "
        f"||T B'||={float(jnp.linalg.norm(prep_audit.T @ prep_audit.B_prime)):.2e}"
    )
    print(
        f"certified={bool(audit.certified)}, "
        f"residual_norm={float(audit.residual_norm):.3e}, "
        f"z_error={float(audit.z_error):.3e}, "
        f"contraction_rate q={float(audit.solution.evidence.contraction_rate):.4f}"
    )


def _build_kdv_window_problem(
    *,
    kdv_spatial_id: OrderR1DGreenIdentity,
    kdv_partition: BoundaryPartition,
    kdv_lift: EndpointHermiteLift,
    vol_train: VolumeQuadrature,
    bnd_kdv: Mapping[str, BoundaryPatchQuadrature],
    iv_domain: Interval1d,
    col_x: np.ndarray,
    probe_x: np.ndarray,
    window_index: int,
    t0: float,
    t1: float,
    u0_fn: Callable[[Array], Array],
) -> GlobalRelationWindowProblem:
    """Build one KdV space-time Global Relation window problem."""
    st_plan = build_spacetime_window_plan(
        spatial_identity=kdv_spatial_id,
        partition=kdv_partition,
        test_basis=SpaceTimeDispersionBasis(
            (-1.0, 1.0),
            (0.0, 0.0, 0.0, 1.0),
            TRAIN_WAVENUMBERS,
            t_start=t0,
            t_end=t1,
        ),
        spatial_lift=kdv_lift,
        spatial_volume_quadrature=vol_train,
        spatial_boundary_quadrature=bnd_kdv,
        t_start=t0,
        t_end=t1,
        num_nested_windows=2,
        num_time_modes=2,
        time_quadrature_order=5,
        auxiliary_time_modes=4,
        rule="projected",
        is_linear=False,
    )
    prepared = prepare_spacetime_global_relation(st_plan)
    completion = GlobalRelationCompletion(
        prepared,
        source_field="u",
        nonlinear_term=None,
        boundary_data={"initial_fn": u0_fn, "boundary_data_fn": _kdv_boundary_data},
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

    col_t, _ = _gauss_legendre_interval(t0 + 0.02 * (t1 - t0), t1, 3)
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
        phx.conditions.Residual("u", st_domain.component(), _kdv_pde_residual),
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


def _run_multiwindow_training(
    kdv_spatial_id: OrderR1DGreenIdentity,
    kdv_partition: BoundaryPartition,
    kdv_lift: EndpointHermiteLift,
    bnd_kdv: Mapping[str, BoundaryPatchQuadrature],
) -> None:
    """Propagate the 1-soliton across [0.0, 0.1] and [0.1, 0.2] and print accuracy."""
    iv_domain = Interval1d(-1.0, 1.0, label="x")
    probe_x = np.linspace(-1.0, 1.0, 17, dtype=np.float64)[:, None]
    col_x, _ = _gauss_legendre_interval(-0.92, 0.92, 5)
    x_vol_train, w_vol_train = _gauss_legendre_interval(-1.0, 1.0, 12)
    vol_train = VolumeQuadrature(x_vol_train[:, None], w_vol_train)

    def build_kdv_window(
        window_index: int,
        bounds: tuple[Array, Array],
        u0_fn: Callable[[Array], Array],
        previous_terminal: Mapping[str, DomainFunction] | None,
    ) -> GlobalRelationWindowProblem:
        del previous_terminal
        return _build_kdv_window_problem(
            kdv_spatial_id=kdv_spatial_id,
            kdv_partition=kdv_partition,
            kdv_lift=kdv_lift,
            vol_train=vol_train,
            bnd_kdv=bnd_kdv,
            iv_domain=iv_domain,
            col_x=col_x,
            probe_x=probe_x,
            window_index=window_index,
            t0=float(jax.device_get(bounds[0])),
            t1=float(jax.device_get(bounds[1])),
            u0_fn=u0_fn,
        )

    schedule = CausalTimeSlabSchedule((0.0, 0.1, 0.2))
    adapter = GlobalRelationWindowAdapter(
        field_name="u",
        initial_condition=_u0_soliton,
        window_builder=build_kdv_window,
        seam_probe_coords=probe_x,
        transfer_parameters=True,
    )
    window_plan = FunctionalTimeWindowPlan(
        schedule,
        adapter,
        lambda _: phx.optim.SSBroyden(),
        steps=10,
        training=FunctionalTrainingPlan(),
    )
    result = train_functional_time_windows(None, window_plan)
    if not bool(result.successful):
        raise RuntimeError("Space-time KdV multi-window training failed.")

    seam = result.seam_metrics[0]
    print("\n=== Inter-Window Seam & Global Relation Diagnostics (t = 0.1) ===")
    print(f"seam_max_error                 : {float(seam['seam_max_error']):.3e}")
    print(f"seam_l2_error                  : {float(seam['seam_l2_error']):.3e}")
    print(
        f"global_relation_residual       : {float(seam['global_relation_residual']):.3e}"
    )
    print(
        f"global_relation_stationarity   : "
        f"{float(seam['global_relation_stationarity']):.3e}"
    )
    print(
        f"contraction_rate q             : "
        f"{float(seam['global_relation_contraction_rate']):.4f}"
    )

    print("\n=== Window L2 Accuracy ===")
    for idx, (t_lo, t_hi) in enumerate(((0.01, 0.10), (0.11, 0.20))):
        t_eval = jnp.linspace(t_lo, t_hi, 5, dtype=jnp.float64)
        x_grid = jnp.tile(jnp.asarray(probe_x, dtype=jnp.float64), (t_eval.shape[0], 1))
        t_grid = jnp.repeat(t_eval, probe_x.shape[0])
        xt_grid = jnp.concatenate((x_grid, t_grid[:, None]), axis=-1)
        u_pred = _eval_completed_spacetime(result.solvers[idx], x_grid, t_grid)
        u_ref = _u_soliton(xt_grid)
        l2_err = float(jnp.sqrt(jnp.mean((u_pred - u_ref) ** 2)))
        linf_err = float(jnp.max(jnp.abs(u_pred - u_ref)))
        print(
            f"Window {idx} [{t_lo - 0.01:.2f}, {t_hi:.2f}]: "
            f"L2 error = {l2_err:.3e}, L_inf error = {linf_err:.3e}"
        )


def main() -> None:
    """Audit and propagate a 1D KdV 1-soliton across two causal space-time windows."""
    kdv_spatial_id, kdv_partition, kdv_lift, bnd_kdv = _build_kdv_setup()
    _run_offline_audit(kdv_spatial_id, kdv_partition, kdv_lift, bnd_kdv)
    _run_multiwindow_training(kdv_spatial_id, kdv_partition, kdv_lift, bnd_kdv)


if __name__ == "__main__":
    main()
