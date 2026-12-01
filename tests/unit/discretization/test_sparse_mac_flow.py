#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._admissibility import collect_switches
from phydrax.discretization import (
    SparseBlockTopologyPlan,
    TensorGridPlan,
    UniformCellAxisSpec,
)
from phydrax.discretization.finite_volume._sparse_mac_flow import (
    compute_velocity_divergence,
    PhenomenologicalPlumeCombustionPlan,
    PlumeCombustionState,
    SparseMACAdvectionPlan,
    SparseMultigridPoissonPlan,
    SparseVorticityConfinementPlan,
    VORTICITY_NORM_SWITCH,
)
from phydrax.discretization.spatial._halo_sparse_blocks import (
    HaloSparseBlockTopologyPlan,
    HaloSparseBlockTopologyState,
)
from phydrax.linalg import ArraySpace, MultigridHierarchy, MultigridPreconditioner


pytestmark = pytest.mark.strict_jax


def _make_sparse_flow_grid(
    *,
    grid_n: int = 16,
    block_n: int = 4,
    periodic: bool = True,
    active_subset: list[list[int]] | None = None,
) -> tuple[HaloSparseBlockTopologyPlan, HaloSparseBlockTopologyState]:
    grid_plan = TensorGridPlan(
        (
            UniformCellAxisSpec(grid_n, periodic=periodic),
            UniformCellAxisSpec(grid_n, periodic=periodic),
            UniformCellAxisSpec(grid_n, periodic=periodic),
        ),
        axis_names=("x", "y", "z"),
    )
    index_space = grid_plan.prepare_index_space(
        jnp.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=jnp.float64)
    )
    g = grid_n // block_n
    if active_subset is None:
        coords_list = [[x, y, z] for x in range(g) for y in range(g) for z in range(g)]
    else:
        coords_list = active_subset
    topo_plan = SparseBlockTopologyPlan(
        index_space,
        (block_n, block_n, block_n),
        len(coords_list),
        layout=index_space.primary_entity_layout,
    )
    halo_plan = HaloSparseBlockTopologyPlan(
        topo_plan,
        halo_width=1,
        default_boundary_mode="periodic" if periodic else "ambient",
    )
    state = halo_plan.build_from_block_coordinates(
        jnp.asarray(coords_list, dtype=jnp.int32)
    )
    return halo_plan, state


def test_sparse_maccormack_and_bfecc_advection_accuracy_and_clamping() -> None:
    halo_plan, state = _make_sparse_flow_grid(grid_n=16, block_n=4, periodic=True)
    xyz = state.voxel_coordinates(dtype=jnp.float64)
    r2 = (xyz[..., 0] - 0.5) ** 2 + (xyz[..., 1] - 0.5) ** 2 + (xyz[..., 2] - 0.5) ** 2
    puff = jnp.exp(-r2 / (2.0 * 0.14**2))

    vel = halo_plan.allocate_interior(trailing_shape=(3,), dtype=jnp.float64)
    vel = vel.at[..., 0].set(jnp.asarray(0.5, dtype=jnp.float64))
    dt = jnp.asarray(0.06, dtype=jnp.float64)  # CFL = 0.5 * 0.06 * 16 = 0.48 <= 1

    sl = SparseMACAdvectionPlan(
        halo_plan, scheme="semi-lagrangian", sampling_mode="halo-local"
    ).prepare()
    mc = SparseMACAdvectionPlan(
        halo_plan, scheme="maccormack", sampling_mode="halo-local"
    ).prepare()
    bfecc = SparseMACAdvectionPlan(
        halo_plan, scheme="bfecc", sampling_mode="halo-local"
    ).prepare()

    q_sl, q_mc, q_bf = puff, puff, puff
    step_sl = jax.jit(lambda s, q, v, d: sl.advect_scalar(s, q, v, d))
    step_mc = jax.jit(lambda s, q, v, d: mc.advect_scalar(s, q, v, d))
    step_bf = jax.jit(lambda s, q, v, d: bfecc.advect_scalar(s, q, v, d))
    for _ in range(4):
        res_sl = step_sl(state, q_sl, vel, dt)
        res_mc = step_mc(state, q_mc, vel, dt)
        res_bf = step_bf(state, q_bf, vel, dt)
        assert bool(res_mc.successful) and not bool(res_mc.halo_exceeded)
        assert bool(res_bf.successful) and not bool(res_bf.halo_exceeded)
        q_sl, q_mc, q_bf = res_sl.values, res_mc.values, res_bf.values

    # Second-order MacCormack and BFECC preserve puff peak far better than 1st-order SL.
    assert float(jnp.max(q_mc)) > float(jnp.max(q_sl)) + 0.02
    assert float(jnp.max(q_bf)) > float(jnp.max(q_sl)) + 0.02

    # Sharp top-hat step respects strict 8-corner donor [0, 1] bounds (no overshoot/undershoot)
    tophat = jnp.where(
        r2 < 0.18**2,
        jnp.asarray(1.0, dtype=jnp.float64),
        jnp.asarray(0.0, dtype=jnp.float64),
    )
    th_res = step_mc(state, tophat, vel, dt)
    assert float(jnp.min(th_res.values)) >= -1.0e-14
    assert float(jnp.max(th_res.values)) <= 1.0 + 1.0e-14
    assert bool(jnp.all(th_res.values >= th_res.donor_lower - 1.0e-14))
    assert bool(jnp.all(th_res.values <= th_res.donor_upper + 1.0e-14))

    # Exponential damping decays constant excess toward ambient_value
    damped_plan = SparseMACAdvectionPlan(
        halo_plan, scheme="maccormack", damping_rate=2.0
    ).prepare()
    const_field = halo_plan.allocate_interior(dtype=jnp.float64, fill_value=5.0)
    damped_res = damped_plan.advect_scalar(state, const_field, vel, dt, ambient_value=1.0)
    expected = 1.0 + 4.0 * np.exp(-2.0 * 0.06)
    np.testing.assert_allclose(damped_res.values, expected, rtol=1.0e-12, atol=1.0e-12)

    # Large-CFL (> 1 voxel) advection works seamlessly via adaptive-halo fallback
    big_dt = jnp.asarray(0.3, dtype=jnp.float64)  # CFL = 2.4 voxels
    adaptive = SparseMACAdvectionPlan(
        halo_plan, scheme="maccormack", sampling_mode="adaptive-halo"
    ).prepare()
    big_res = adaptive.advect_scalar(state, puff, vel, big_dt)
    assert bool(big_res.successful)
    assert bool(big_res.halo_exceeded)
    assert float(big_res.max_cfl) > 2.0
    # Verify puff peak translated by ~0.5 * 0.3 = 0.15 along +X
    dense_big = np.asarray(state.materialize_dense(big_res.values))
    peak_ix = int(np.unravel_index(int(np.argmax(dense_big)), dense_big.shape)[0])
    peak_x = (peak_ix + 0.5) / 16.0
    assert abs(peak_x - 0.65) < 0.08


def test_sparse_vorticity_confinement_curl_modulation_and_switch_audit() -> None:
    halo_plan, state = _make_sparse_flow_grid(grid_n=16, block_n=4, periodic=True)
    xyz = state.voxel_coordinates(dtype=jnp.float64)
    # Periodic sinusoidal shear vortex: u_x = -sin(2*pi*y), u_y = sin(2*pi*x), u_z = 0
    # Analytic curl: omega_z = 2*pi*(cos(2*pi*x) + cos(2*pi*y))
    two_pi = 2.0 * np.pi
    vel = jnp.stack(
        (
            -jnp.sin(two_pi * xyz[..., 1]),
            jnp.sin(two_pi * xyz[..., 0]),
            jnp.zeros_like(xyz[..., 0]),
        ),
        axis=-1,
    )
    vort_plan = SparseVorticityConfinementPlan(
        halo_plan,
        confinement_strength=0.4,
        velocity_layout="collocated",
        speed_modulation_scale=0.5,
    )
    with collect_switches() as records:
        res = vort_plan.evaluate(state, vel)

    assert bool(res.successful)
    assert any(rec.owner == VORTICITY_NORM_SWITCH.owner for rec in records)
    # Central difference curl of sin(2*pi*x) has exact discrete factor sin(2*pi*h) / h
    h = 1.0 / 16.0
    k_disc = np.sin(two_pi * h) / h
    expected_wz = k_disc * (jnp.cos(two_pi * xyz[..., 0]) + jnp.cos(two_pi * xyz[..., 1]))
    np.testing.assert_allclose(res.vorticity[..., 2], expected_wz, atol=1.0e-12)
    np.testing.assert_allclose(res.vorticity[..., 0], 0.0, atol=1.0e-12)
    np.testing.assert_allclose(res.vorticity[..., 1], 0.0, atol=1.0e-12)
    # Force is nonzero and orthogonal to both N and omega
    assert float(jnp.max(jnp.abs(res.force))) > 0.05
    dot_omega = jnp.sum(res.force * res.vorticity, axis=-1)
    np.testing.assert_allclose(dot_omega, 0.0, atol=1.0e-12)

    # Zero velocity produces exact zero force without NaNs
    zero_vel = halo_plan.allocate_interior(trailing_shape=(3,), dtype=jnp.float64)
    zero_res = jax.jit(lambda s, v: vort_plan.evaluate(s, v))(state, zero_vel)
    assert bool(zero_res.successful)
    np.testing.assert_allclose(zero_res.force, 0.0, atol=0.0)

    # Field modulation suppresses confinement force where modulation_field == 0
    zero_mod = halo_plan.allocate_interior(dtype=jnp.float64)
    mod_res = vort_plan.evaluate(state, vel, modulation_field=zero_mod)
    np.testing.assert_allclose(mod_res.force, 0.0, atol=0.0)


@pytest.mark.parametrize(
    ("periodic", "boundary_mode", "smoother", "outer_solver"),
    [
        pytest.param(
            False,
            "ambient",
            "red-black-gauss-seidel",
            "stationary-cycle",
            id="open-rbgs-vcycle",
        ),
        pytest.param(False, "ambient", "damped-jacobi", "pcg", id="open-jacobi-pcg"),
        pytest.param(
            True,
            "periodic",
            "red-black-gauss-seidel",
            "fgmres",
            id="periodic-rbgs-fgmres",
        ),
        pytest.param(
            False,
            "zero-gradient",
            "red-black-gauss-seidel",
            "stationary-cycle",
            id="neumann-rbgs-vcycle",
        ),
    ],
)
def test_sparse_multigrid_poisson_composes_linalg_and_projects_divergence(
    periodic: bool,
    boundary_mode: str,
    smoother: str,
    outer_solver: str,
) -> None:
    # For open/neumann sparse tests use a non-trivial 2x2x2 active block sub-domain inside 16^3;
    # for periodic use all 4x4x4 = 64 blocks (3 levels: 16^3 -> 8^3 -> 4^3).
    subset = (
        None if periodic else [[x, y, z] for x in (1, 2) for y in (1, 2) for z in (1, 2)]
    )
    halo_plan, state = _make_sparse_flow_grid(
        grid_n=16, block_n=4, periodic=periodic, active_subset=subset
    )
    poisson_plan = SparseMultigridPoissonPlan(
        halo_plan,
        boundary_mode=boundary_mode,  # ty: ignore[invalid-argument-type]
        smoother=smoother,  # ty: ignore[invalid-argument-type]
        outer_solver=outer_solver,  # ty: ignore[invalid-argument-type]
        cycles=14,
        relative_tolerance=1.0e-6,
    )
    prepared = poisson_plan.prepare(state)
    assert isinstance(prepared.hierarchy, MultigridHierarchy)
    assert isinstance(prepared.preconditioner, MultigridPreconditioner)
    assert prepared.level_count == 3

    # Construct a strongly divergent 3D MAC velocity field
    xyz = state.voxel_coordinates(dtype=jnp.float64)
    two_pi = 2.0 * np.pi
    vel = jnp.stack(
        (
            jnp.sin(two_pi * xyz[..., 0]) * jnp.cos(two_pi * xyz[..., 1]),
            jnp.sin(two_pi * xyz[..., 1]) * jnp.cos(two_pi * xyz[..., 2]),
            jnp.sin(two_pi * xyz[..., 2]) * jnp.cos(two_pi * xyz[..., 0]),
        ),
        axis=-1,
    )
    result = jax.jit(lambda v: prepared.project_velocity(v, dt=0.1, density=1.2))(vel)
    assert bool(result.successful)
    assert bool(result.converged)
    assert float(result.divergence_before_l2) > 1.0
    assert float(result.divergence_after_l2) < 1.0e-5 * float(result.divergence_before_l2)
    rhs_l2 = (1.2 / 0.1) * float(result.divergence_before_l2)
    assert float(result.poisson_residual_l2) <= 2.0e-6 * rhs_l2


def test_phenomenological_plume_combustion_surrogate_and_coupled_projection() -> None:
    subset = [[x, y, z] for x in (1, 2) for y in (1, 2) for z in (1, 2)]
    halo_plan, state = _make_sparse_flow_grid(
        grid_n=16, block_n=4, periodic=False, active_subset=subset
    )
    plume_plan = PhenomenologicalPlumeCombustionPlan(
        halo_plan,
        ambient_temperature=300.0,
        ignition_temperature=450.0,
        burn_rate=5.0,
        heat_release_per_fuel=900.0,
        smoke_yield_per_fuel=0.6,
        thermal_buoyancy=0.03,
        smoke_weight=0.2,
        expansion_coefficient=2.0,
    )
    # Explicit capability distinction from Cantera LowMachReactingFlowPlan
    assert plume_plan.model_fidelity == "reduced-order-phenomenological-surrogate"
    assert "not-cantera-low-mach-reacting-flow" in plume_plan.scientific_capability_tag
    assert len(plume_plan.declared_assumptions) >= 2
    assert len(plume_plan.neglected_terms) >= 2

    # Cold fuel does not ignite
    cold_state = plume_plan.initial_state()
    cold_state = PlumeCombustionState(
        temperature=cold_state.temperature,
        fuel=halo_plan.allocate_interior(dtype=jnp.float64, fill_value=1.0),
        burn=cold_state.burn,
        smoke=cold_state.smoke,
    )
    cold_step = plume_plan.evaluate_step(state, cold_state, 0.05)
    assert bool(cold_step.successful)
    assert float(cold_step.total_fuel_burned) == pytest.approx(0.0)
    assert float(jnp.max(jnp.abs(cold_step.expansion_divergence))) == pytest.approx(0.0)

    # Hot fuel pocket ignites, releases heat/smoke, drives upward buoyancy and positive v_div
    xyz = state.voxel_coordinates(dtype=jnp.float64)
    r2 = (xyz[..., 0] - 0.5) ** 2 + (xyz[..., 1] - 0.45) ** 2 + (xyz[..., 2] - 0.5) ** 2
    pocket = r2 < 0.12**2
    hot_state = PlumeCombustionState(
        temperature=jnp.where(pocket, 700.0, 300.0),
        fuel=jnp.where(pocket, 1.0, 0.0),
        burn=halo_plan.allocate_interior(dtype=jnp.float64),
        smoke=halo_plan.allocate_interior(dtype=jnp.float64),
    )
    advection = SparseMACAdvectionPlan(halo_plan, scheme="maccormack").prepare()
    poisson = SparseMultigridPoissonPlan(
        halo_plan, boundary_mode="ambient", cycles=14, relative_tolerance=1.0e-6
    ).prepare(state)
    vorticity = SparseVorticityConfinementPlan(halo_plan, confinement_strength=0.15)
    vel0 = halo_plan.allocate_interior(trailing_shape=(3,), dtype=jnp.float64)

    plume_step, poisson_res = jax.jit(
        lambda s, p, u: plume_plan.advance_coupled_step(
            s, p, u, advection, poisson, 0.02, vorticity_plan=vorticity
        )
    )(state, hot_state, vel0)

    assert bool(plume_step.successful)
    assert bool(plume_step.validity.all_within_regime)
    assert float(plume_step.total_fuel_burned) > 0.0
    assert float(plume_step.peak_temperature) > 700.0
    assert float(jnp.max(plume_step.state.smoke)) > 0.0
    assert float(jnp.max(plume_step.buoyancy_acceleration[..., 1])) > 0.0
    assert float(jnp.max(plume_step.expansion_divergence)) > 0.0

    # Projected velocity achieves the prescribed combustion expansion divergence v_div!
    assert bool(poisson_res.successful)
    assert bool(poisson_res.converged)
    div_proj = compute_velocity_divergence(
        state,
        poisson_res.projected_velocity,
        boundary_mode="ambient",
        pressure=poisson_res.pressure,
        dt=0.02,
    )
    np.testing.assert_allclose(
        div_proj, plume_step.expansion_divergence, rtol=1.0e-4, atol=1.0e-4
    )


@pytest.mark.parametrize(
    ("periodic", "boundary_mode"),
    [
        pytest.param(False, "ambient", id="ambient"),
        pytest.param(True, "periodic", id="periodic"),
        pytest.param(False, "zero-gradient", id="zero-gradient"),
    ],
)
def test_multigrid_transfer_adjoint_identities_and_smoother_cost(
    periodic: bool,
    boundary_mode: str,
) -> None:
    subset = (
        None if periodic else [[x, y, z] for x in (1, 2) for y in (1, 2) for z in (1, 2)]
    )
    halo_plan, state = _make_sparse_flow_grid(
        grid_n=16, block_n=4, periodic=periodic, active_subset=subset
    )
    poisson_plan = SparseMultigridPoissonPlan(
        halo_plan,
        boundary_mode=boundary_mode,  # ty: ignore[invalid-argument-type]
    )
    prepared = poisson_plan.prepare(state)
    rng = np.random.default_rng(2026)

    # Check both block-grid and in-block coarsening levels in the hierarchy.
    for level in prepared.hierarchy.levels[:-1]:
        prolong = level.prolongation
        restrict = level.restriction
        assert prolong is not None and restrict is not None
        assert isinstance(prolong.source, ArraySpace)
        assert isinstance(prolong.target, ArraySpace)
        x = jnp.asarray(rng.standard_normal(prolong.source.shape), dtype=jnp.float64)
        y = jnp.asarray(rng.standard_normal(prolong.target.shape), dtype=jnp.float64)
        px = prolong.mv(x)
        pt_y = prolong.transpose_mv(y)
        pa_y = prolong.adjoint_mv(y)
        lhs_p = float(jnp.sum(px * y))
        rhs_pt = float(jnp.sum(x * pt_y))
        rhs_pa = float(jnp.sum(x * pa_y))
        assert abs(lhs_p - rhs_pt) < 1.0e-12
        assert abs(lhs_p - rhs_pa) < 1.0e-12

        ry = restrict.mv(y)
        rt_x = restrict.transpose_mv(x)
        ra_x = restrict.adjoint_mv(x)
        lhs_r = float(jnp.sum(ry * x))
        rhs_rt = float(jnp.sum(y * rt_x))
        rhs_ra = float(jnp.sum(y * ra_x))
        assert abs(lhs_r - rhs_rt) < 1.0e-12
        assert abs(lhs_r - rhs_ra) < 1.0e-12

        if boundary_mode == "zero-gradient":
            # Exact constant preservation and zero-mean compatibility without boundary leakage.
            ones_c = jnp.ones(prolong.source.shape, dtype=jnp.float64)
            ones_f = prolong.mv(ones_c)
            np.testing.assert_allclose(
                jnp.sum(ry), 0.125 * jnp.sum(y * ones_f), rtol=1.0e-12, atol=1.0e-12
            )

    cost = prepared.preconditioner.cost_for(prepared.fine_operator)
    assert cost.storage_bytes > 0
    assert cost.apply_workspace_bytes_per_rhs > 0


def test_boundary_mode_override_recomputes_neighbor_slots() -> None:
    halo_plan, state_amb = _make_sparse_flow_grid(grid_n=8, block_n=4, periodic=False)
    coords = jnp.asarray(
        [[x, y, z] for x in range(2) for y in range(2) for z in range(2)],
        dtype=jnp.int32,
    )
    state_per = halo_plan.build_from_block_coordinates(coords, boundary_mode="periodic")
    rng = np.random.default_rng(17)
    vel = jnp.asarray(rng.standard_normal((8, 4, 4, 4, 3)), dtype=jnp.float64)
    pressure = jnp.asarray(rng.standard_normal((8, 4, 4, 4)), dtype=jnp.float64)

    # Overriding periodic state -> ambient must match native ambient state (including open-face pressure).
    div_per_as_amb = compute_velocity_divergence(
        state_per, vel, boundary_mode="ambient", pressure=pressure, dt=0.1, density=1.2
    )
    div_amb_native = compute_velocity_divergence(
        state_amb, vel, boundary_mode="ambient", pressure=pressure, dt=0.1, density=1.2
    )
    np.testing.assert_allclose(div_per_as_amb, div_amb_native, rtol=1.0e-13, atol=1.0e-13)

    # Overriding ambient state -> periodic must match native periodic state.
    div_amb_as_per = compute_velocity_divergence(state_amb, vel, boundary_mode="periodic")
    div_per_native = compute_velocity_divergence(state_per, vel, boundary_mode="periodic")
    np.testing.assert_allclose(div_amb_as_per, div_per_native, rtol=1.0e-13, atol=1.0e-13)

    # Overriding periodic state -> zero-gradient must mask solid walls identically to native ambient state.
    div_per_as_ng = compute_velocity_divergence(
        state_per, vel, boundary_mode="zero-gradient"
    )
    div_amb_as_ng = compute_velocity_divergence(
        state_amb, vel, boundary_mode="zero-gradient"
    )
    np.testing.assert_allclose(div_per_as_ng, div_amb_as_ng, rtol=1.0e-13, atol=1.0e-13)


@pytest.mark.parametrize(
    ("periodic", "boundary_mode"),
    [
        pytest.param(False, "ambient", id="jit-prepare-ambient"),
        pytest.param(True, "periodic", id="jit-prepare-periodic"),
        pytest.param(False, "zero-gradient", id="jit-prepare-zero-gradient"),
    ],
)
def test_sparse_multigrid_poisson_prepare_executes_under_jax_jit(
    periodic: bool,
    boundary_mode: str,
) -> None:
    subset = (
        None if periodic else [[x, y, z] for x in (1, 2) for y in (1, 2) for z in (1, 2)]
    )
    halo_plan, state = _make_sparse_flow_grid(
        grid_n=16, block_n=4, periodic=periodic, active_subset=subset
    )
    poisson_plan = SparseMultigridPoissonPlan(
        halo_plan,
        boundary_mode=boundary_mode,  # ty: ignore[invalid-argument-type]
        cycles=14,
        relative_tolerance=1.0e-6,
    )
    xyz = state.voxel_coordinates(dtype=jnp.float64)
    two_pi = 2.0 * np.pi
    vel = jnp.stack(
        (
            jnp.sin(two_pi * xyz[..., 0]),
            jnp.cos(two_pi * xyz[..., 1]),
            jnp.sin(two_pi * xyz[..., 2]),
        ),
        axis=-1,
    )

    eager = poisson_plan.prepare(state).project_velocity(vel, dt=0.1, density=1.0)
    jitted = jax.jit(
        lambda s, v: poisson_plan.prepare(s).project_velocity(v, dt=0.1, density=1.0)
    )(state, vel)
    assert bool(jitted.successful)
    assert bool(jitted.converged)
    np.testing.assert_allclose(
        jitted.projected_velocity, eager.projected_velocity, rtol=1.0e-12, atol=1.0e-12
    )


def test_poisson_project_velocity_and_plume_step_validate_positive_scalars() -> None:
    halo_plan, state = _make_sparse_flow_grid(grid_n=8, block_n=4, periodic=False)
    poisson = SparseMultigridPoissonPlan(halo_plan, boundary_mode="ambient").prepare(
        state
    )
    vel = halo_plan.allocate_interior(trailing_shape=(3,), dtype=jnp.float64)
    for bad_dt in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="strictly positive"):
            poisson.project_velocity(vel, dt=bad_dt, density=1.0)
    for bad_rho in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="strictly positive"):
            poisson.project_velocity(vel, dt=0.1, density=bad_rho)

    plume_plan = PhenomenologicalPlumeCombustionPlan(halo_plan)
    plume_state = plume_plan.initial_state()
    for bad_dt in (0.0, -0.05, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="strictly positive"):
            plume_plan.evaluate_step(state, plume_state, bad_dt)
