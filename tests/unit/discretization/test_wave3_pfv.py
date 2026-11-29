#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for Wave 3 native Laguerre PFV topology and differentiable flow."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._meshcore import MeshcoreError, MeshcoreStatus
from phydrax.discretization.particle import (
    advance_capillary_invasion,
    build_dfn_facet_bond_map,
    build_pfv_topology,
    compute_grain_pressure_forces,
    compute_msp_entry_pressures,
    crack_aperture_from_positions,
    DFNFacetBondMap,
    DFNFlowExtension,
    evaluate_dfn_fracture_conductance,
    evaluate_dfn_from_bond_state,
    evaluate_pfv_geometry,
    FixedBondGraphPlan,
    ParticleBox,
    ParticleSetPlan,
    PFV_FACE_Z_MAX,
    PFV_FACE_Z_MIN,
    PFV_INTERIOR_FACET,
    PFVBoundaryConditions,
    PFVFlowPlan,
    PFVSolverKind,
    PFVThermalCouplingPlan,
    PFVThermalState,
    PFVTopologyEpoch,
    PFVTopologyPlan,
    RigidBodySetPlan,
    solve_pfv_pressure,
    step_pfv_thermal,
    TwoPhaseMSPCapillaryPlan,
)


def _jittered_grid_packing(
    nx: int,
    ny: int,
    nz: int,
    *,
    spacing: float = 0.35,
    radius: float = 0.13,
    jitter: float = 0.025,
    seed: int = 11,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    xs = (np.arange(nx, dtype=np.float64) + 0.5) * spacing
    ys = (np.arange(ny, dtype=np.float64) + 0.5) * spacing
    zs = (np.arange(nz, dtype=np.float64) + 0.5) * spacing
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack((gx.ravel(), gy.ravel(), gz.ravel()), axis=-1)
    pts = pts + rng.uniform(-jitter, jitter, size=pts.shape)
    radii = np.full((pts.shape[0],), radius, dtype=np.float64)
    lower = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    upper = np.array([nx * spacing, ny * spacing, nz * spacing], dtype=np.float64)
    return pts, radii, (lower, upper)


def _periodic_packing(
    *,
    seed: int = 23,
    radius_range: tuple[float, float] = (0.09, 0.13),
) -> tuple[np.ndarray, np.ndarray, ParticleBox]:
    rng = np.random.default_rng(seed)
    coords = np.linspace(1.0 / 6.0, 5.0 / 6.0, 3, dtype=np.float64)
    gx, gy, gz = np.meshgrid(coords, coords, coords, indexing="ij")
    pts = np.stack((gx.ravel(), gy.ravel(), gz.ravel()), axis=-1)
    pts = pts + rng.uniform(-0.04, 0.04, size=pts.shape)
    radii = rng.uniform(radius_range[0], radius_range[1], size=(pts.shape[0],))
    box = ParticleBox(
        np.array([0.0, 0.0, 0.0], dtype=np.float64),
        np.array([1.0, 1.0, 1.0], dtype=np.float64),
        periodic_axes=(True, True, True),
    )
    return pts, radii, box


@pytest.mark.meshcore
@pytest.mark.strict_jax
def test_bounded_topology_determinism_and_face_classification() -> None:
    pts, radii, bounds = _jittered_grid_packing(3, 3, 3, seed=7)
    epoch_a = build_pfv_topology(pts, radii, bounds=bounds)
    epoch_b = PFVTopologyPlan(bounds=bounds).build(pts, radii)

    assert epoch_a.epoch_id == epoch_b.epoch_id
    assert epoch_a.boundary_mode == "bounding_spheres"
    assert epoch_a.grain_count == 27
    assert epoch_a.cell_count > 0
    assert epoch_a.redundant_grain_count == 0
    np.testing.assert_array_equal(
        np.asarray(epoch_a.tetrahedra), np.asarray(epoch_b.tetrahedra)
    )
    np.testing.assert_array_equal(
        np.asarray(epoch_a.facet_neighbors), np.asarray(epoch_b.facet_neighbors)
    )

    # All tetrahedra are strictly positively oriented.
    tets = np.asarray(epoch_a.tetrahedra)
    p = pts[tets]
    signed_6v = np.sum(
        (p[:, 1] - p[:, 0]) * np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]), axis=-1
    )
    assert np.all(signed_6v > 0.0)

    # Interior adjacency is strictly symmetric; all 6 box faces are represented.
    nbr = np.asarray(epoch_a.facet_neighbors)
    nbr_loc = np.asarray(epoch_a.facet_neighbor_local_index)
    face_id = np.asarray(epoch_a.boundary_face_id)
    for ti in range(epoch_a.cell_count):
        for k in range(4):
            j = int(nbr[ti, k])
            if j >= 0:
                assert int(nbr[j, nbr_loc[ti, k]]) == ti
                assert int(face_id[ti, k]) == PFV_INTERIOR_FACET
            else:
                assert 0 <= int(face_id[ti, k]) <= 5

    for face in range(6):
        assert np.sum(face_id == face) == 8
    np.testing.assert_array_equal(
        np.asarray(epoch_a.boundary_cell_mask),
        np.any(face_id >= 0, axis=-1),
    )

    # Convex hull mode also builds deterministically without virtual spheres.
    epoch_hull = build_pfv_topology(pts, radii)
    assert epoch_hull.boundary_mode == "convex_hull"
    assert epoch_hull.cell_count >= epoch_a.cell_count


@pytest.mark.meshcore
def test_pfv_tetrahedron_limit_counts_virtual_wall_cells() -> None:
    pts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    radii = np.full(4, 0.1, dtype=np.float64)
    hull = build_pfv_topology(pts, radii, max_tetrahedra=1)
    assert hull.cell_count == 1
    np.testing.assert_array_equal(np.sort(np.asarray(hull.tetrahedra)[0]), [0, 1, 2, 3])
    bounds = (np.full(3, -1.0, dtype=np.float64), np.full(3, 2.0, dtype=np.float64))
    with pytest.raises(MeshcoreError, match="max_tetrahedra=1") as failure:
        build_pfv_topology(pts, radii, bounds=bounds, max_tetrahedra=1)
    assert failure.value.status == MeshcoreStatus.CAPACITY_EXCEEDED


@pytest.mark.meshcore
def test_pfv_tetrahedron_limit_counts_periodic_images() -> None:
    pts, radii, box = _periodic_packing()
    epoch = build_pfv_topology(pts, radii, periodic_box=box)
    with pytest.raises(MeshcoreError) as failure:
        build_pfv_topology(pts, radii, periodic_box=box, max_tetrahedra=epoch.cell_count)
    assert failure.value.status == MeshcoreStatus.CAPACITY_EXCEEDED


@pytest.mark.meshcore
def test_redundant_sphere_flagged_in_epoch_evidence() -> None:
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, math.sqrt(3.0) / 2.0, 0.0],
            [0.5, math.sqrt(3.0) / 6.0, math.sqrt(2.0 / 3.0)],
            [0.5, math.sqrt(3.0) / 6.0, math.sqrt(2.0 / 3.0) / 4.0],
        ],
        dtype=np.float64,
    )
    radii = np.array([0.75, 0.75, 0.75, 0.75, 0.02], dtype=np.float64)
    epoch = build_pfv_topology(pts, radii, boundary_mode="convex_hull")

    redundant = np.asarray(epoch.redundant_grain_mask)
    assert epoch.redundant_grain_count == 1
    assert bool(redundant[4]) is True
    assert not np.any(redundant[:4])
    assert 4 not in set(np.asarray(epoch.tetrahedra).ravel().tolist())


@pytest.mark.meshcore
def test_periodic_topology_exact_pairing_and_volume() -> None:
    pts, radii, box = _periodic_packing(seed=29)
    epoch = build_pfv_topology(pts, radii, periodic_box=box)

    assert epoch.boundary_mode == "periodic"
    assert epoch.periodic_axes == (True, True, True)
    assert epoch.redundant_grain_count == 0
    assert np.all(np.asarray(epoch.boundary_face_id) == PFV_INTERIOR_FACET)
    assert not np.any(np.asarray(epoch.boundary_cell_mask))

    nbr = np.asarray(epoch.facet_neighbors)
    nbr_loc = np.asarray(epoch.facet_neighbor_local_index)
    shifts = np.asarray(epoch.periodic_facet_shift)
    assert np.all(nbr >= 0)
    for ti in range(epoch.cell_count):
        for k in range(4):
            j = int(nbr[ti, k])
            k_opp = int(nbr_loc[ti, k])
            assert int(nbr[j, k_opp]) == ti
            np.testing.assert_allclose(shifts[ti, k], -shifts[j, k_opp], atol=1.0e-14)
    # Periodic boundary crossings exist along every axis.
    for axis in range(3):
        assert np.any(np.abs(shifts[..., axis]) > 0.5)

    # Exact unit-cell volume tessellation.
    p = pts[np.asarray(epoch.tetrahedra)] + np.asarray(epoch.vertex_shifts)
    vols = (
        np.sum(
            (p[:, 1] - p[:, 0]) * np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]), axis=-1
        )
        / 6.0
    )
    assert np.all(vols > 0.0)
    assert abs(float(np.sum(vols)) - 1.0) < 1.0e-13

    # Partially periodic (x, y periodic; z bounded).
    box_xy = ParticleBox(
        np.array([0.0, 0.0, 0.0], dtype=np.float64),
        np.array([1.0, 1.0, 1.0], dtype=np.float64),
        periodic_axes=(True, True, False),
    )
    epoch_xy = build_pfv_topology(pts, radii, periodic_box=box_xy)
    face_xy = np.asarray(epoch_xy.boundary_face_id)
    assert np.sum(face_xy == PFV_FACE_Z_MIN) > 0
    assert np.sum(face_xy == PFV_FACE_Z_MAX) > 0
    for lateral in (0, 1, 2, 3):
        assert np.sum(face_xy == lateral) == 0


@pytest.mark.meshcore
def test_topology_fail_closed_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="at least 4"):
        build_pfv_topology(np.zeros((3, 3), dtype=np.float64), np.ones((3,)))

    coplanar = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    with pytest.raises(ValueError):
        build_pfv_topology(coplanar, np.full((4,), 0.1))

    pts, radii, bounds = _jittered_grid_packing(2, 2, 2)
    bad_radii = radii.copy()
    bad_radii[0] = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        build_pfv_topology(pts, bad_radii, bounds=bounds)

    box = ParticleBox(
        np.array([0.0, 0.0, 0.0], dtype=np.float64),
        np.array([1.0, 1.0, 1.0], dtype=np.float64),
        periodic_axes=(True, True, True),
    )
    with pytest.raises(ValueError, match="together with periodic_box"):
        build_pfv_topology(pts, radii, bounds=bounds, periodic_box=box)

    monkeypatch.setattr(
        "phydrax.discretization.particle._pfv_topology.meshcore_available",
        lambda: False,
    )
    with pytest.raises(RuntimeError, match="meshcore"):
        build_pfv_topology(pts, radii, bounds=bounds)


@pytest.mark.meshcore
@pytest.mark.strict_jax
def test_van_oosterom_strackee_solid_angle_sum_equals_four_pi() -> None:
    plan = PFVFlowPlan()

    # 1. Bounded 3x3x3 packing: interior center vertex (index 13).
    pts_b, rad_b, bounds = _jittered_grid_packing(3, 3, 3, seed=5)
    epoch_b = build_pfv_topology(pts_b, rad_b, bounds=bounds)
    geom_b = evaluate_pfv_geometry(epoch_b, jnp.asarray(pts_b), jnp.asarray(rad_b), plan)
    omega_sum_b = np.bincount(
        np.asarray(epoch_b.tetrahedra).ravel(),
        weights=np.asarray(geom_b.solid_angles).ravel(),
        minlength=epoch_b.grain_count,
    )
    assert abs(float(omega_sum_b[13]) - 4.0 * math.pi) < 1.0e-12

    # 2. Periodic packing: EVERY grain is an interior vertex -> sum(Omega) == 4*pi.
    pts_p, rad_p, box = _periodic_packing(seed=31)
    epoch_p = build_pfv_topology(pts_p, rad_p, periodic_box=box)
    geom_p = evaluate_pfv_geometry(epoch_p, jnp.asarray(pts_p), jnp.asarray(rad_p), plan)
    omega_sum_p = np.bincount(
        np.asarray(epoch_p.tetrahedra).ravel(),
        weights=np.asarray(geom_p.solid_angles).ravel(),
        minlength=epoch_p.grain_count,
    )
    np.testing.assert_allclose(omega_sum_p, 4.0 * math.pi, rtol=0.0, atol=1.0e-12)

    # 3. Overlapping spheres in periodic packing: exact sphere-lens subtraction check.
    pts_ov, _, box_ov = _periodic_packing(seed=37)
    rad_ov = np.full((pts_ov.shape[0],), 0.175, dtype=np.float64)
    epoch_ov = build_pfv_topology(pts_ov, rad_ov, periodic_box=box_ov)
    geom_ov = evaluate_pfv_geometry(
        epoch_ov, jnp.asarray(pts_ov), jnp.asarray(rad_ov), plan
    )
    # Analytical total solid volume = sum(4/3 pi R^3) - sum_{overlaps} V_lens.
    edges = np.asarray(epoch_ov.edge_pairs)
    e_shifts = np.asarray(epoch_ov.edge_shifts)
    dists = np.linalg.norm(pts_ov[edges[:, 1]] + e_shifts - pts_ov[edges[:, 0]], axis=-1)
    r_u = rad_ov[edges[:, 0]]
    r_v = rad_ov[edges[:, 1]]
    ov = np.maximum(r_u + r_v - dists, 0.0)
    assert np.any(ov > 0.0)
    v_lens = (
        (np.pi / 12.0)
        * ov**2
        * (dists**2 + 2.0 * dists * (r_u + r_v) - 3.0 * (r_u - r_v) ** 2)
        / dists
    )
    expected_solid = float(np.sum((4.0 * np.pi / 3.0) * rad_ov**3) - np.sum(v_lens))
    assert abs(float(jnp.sum(geom_ov.solid_volume)) - expected_solid) < 1.0e-12


@pytest.mark.meshcore
@pytest.mark.strict_jax
@pytest.mark.parametrize("mode", ["bounded", "periodic", "overlapping"])
def test_exact_discrete_work_duality_and_hydrostatic_invariance(mode: str) -> None:
    rng = np.random.default_rng(101)
    if mode == "bounded":
        pts, radii, bounds = _jittered_grid_packing(3, 3, 3, seed=13)
        epoch = build_pfv_topology(pts, radii, bounds=bounds)
    elif mode == "periodic":
        pts, radii, box = _periodic_packing(seed=17)
        epoch = build_pfv_topology(pts, radii, periodic_box=box)
    else:
        pts, _, box = _periodic_packing(seed=19)
        radii = np.full((pts.shape[0],), 0.175, dtype=np.float64)
        epoch = build_pfv_topology(pts, radii, periodic_box=box)

    pos = jnp.asarray(pts, dtype=jnp.float64)
    rad = jnp.asarray(radii, dtype=jnp.float64)
    vel = jnp.asarray(rng.normal(size=pts.shape), dtype=jnp.float64)
    pressure = jnp.asarray(rng.uniform(100.0, 5000.0, size=(epoch.cell_count,)))

    plan = PFVFlowPlan()
    geom = evaluate_pfv_geometry(epoch, pos, rad, plan, velocities=vel)
    f_grain = compute_grain_pressure_forces(
        epoch, pos, rad, pressure, min_pore_volume_fraction=plan.min_pore_volume_fraction
    )

    grain_power = float(jnp.sum(vel * f_grain))
    pore_power = float(jnp.sum(pressure * geom.pore_volume_rate))
    scale = max(abs(grain_power), abs(pore_power), 1.0)
    assert abs(grain_power - pore_power) / scale < 1.0e-12

    # Uniform hydrostatic pressure exerts zero net force on interior / periodic grains.
    uniform_p = jnp.full((epoch.cell_count,), 2500.0, dtype=jnp.float64)
    f_hydro = compute_grain_pressure_forces(
        epoch,
        pos,
        rad,
        uniform_p,
        min_pore_volume_fraction=plan.min_pore_volume_fraction,
    )
    if mode == "periodic":
        np.testing.assert_allclose(np.asarray(f_hydro), 0.0, atol=1.0e-12)
    elif mode == "overlapping":
        # Overlapping spheres have dry contact patches (Terzaghi effective stress),
        # so pairwise repulsive forces are non-zero while global net force vanishes.
        assert float(np.linalg.norm(np.asarray(f_hydro))) > 0.0
        np.testing.assert_allclose(np.sum(np.asarray(f_hydro), axis=0), 0.0, atol=1.0e-12)
    else:
        np.testing.assert_allclose(np.asarray(f_hydro[13]), 0.0, atol=1.0e-12)


@pytest.mark.meshcore
@pytest.mark.strict_jax
@pytest.mark.parametrize("solver", ["cg", "pcg", "dense_cholesky"])
def test_darcy_1d_flow_flux_conservation_monotonicity_and_scaling(
    solver: PFVSolverKind,
) -> None:
    pts, radii, bounds = _jittered_grid_packing(3, 3, 4, seed=41)
    epoch = build_pfv_topology(pts, radii, bounds=bounds)
    pos = jnp.asarray(pts, dtype=jnp.float64)
    rad = jnp.asarray(radii, dtype=jnp.float64)

    p_in = 2000.0
    p_out = 1000.0
    bc = PFVBoundaryConditions.darcy_pressure_drop(2, p_in, p_out)
    # Lineax CG checks componentwise atol + rtol * |b_i| and interior cells have b_i = 0.
    abs_tol = 1.0e-8 if solver == "cg" else 1.0e-13
    plan = PFVFlowPlan(
        fluid_viscosity=1.0e-3,
        solver=solver,
        relative_tolerance=1.0e-11,
        absolute_tolerance=abs_tol,
        max_steps=800,
    )
    res = jax.jit(solve_pfv_pressure)(epoch, pos, rad, plan, bc)
    assert bool(res.successful)

    # Exact inlet == outlet flux conservation; zero lateral wall flux.
    face_flux = np.asarray(res.boundary_face_flux)
    q_in = -float(face_flux[PFV_FACE_Z_MIN])
    q_out = float(face_flux[PFV_FACE_Z_MAX])
    assert q_in > 0.0
    assert abs(q_in - q_out) / q_in < 1.0e-10
    np.testing.assert_allclose(face_flux[:4], 0.0, atol=1.0e-15)

    # Pressure bounds and monotonic decrease along z.
    p_vals = np.asarray(res.pressure)
    assert float(np.min(p_vals)) >= p_out - 1.0e-8
    assert float(np.max(p_vals)) <= p_in + 1.0e-8
    z_centers = np.asarray(res.geometry.circumcenter[:, 2])
    bins = np.linspace(float(z_centers.min()), float(z_centers.max()) + 1.0e-9, 4)
    layer_means = [
        float(np.mean(p_vals[(z_centers >= bins[i]) & (z_centers < bins[i + 1])]))
        for i in range(3)
    ]
    assert layer_means[0] > layer_means[1] > layer_means[2]

    # Exact linear Darcy scaling: Q proportional to Delta_p / mu_fluid.
    bc_double = PFVBoundaryConditions.darcy_pressure_drop(2, 3000.0, 1000.0)
    res_double = solve_pfv_pressure(epoch, pos, rad, plan, bc_double)
    q_double = float(res_double.boundary_face_flux[PFV_FACE_Z_MAX])
    assert abs(q_double / q_out - 2.0) < 1.0e-10

    plan_visc = PFVFlowPlan(
        fluid_viscosity=3.5e-3,
        solver=solver,
        relative_tolerance=1.0e-11,
        absolute_tolerance=abs_tol,
        max_steps=800,
    )
    res_visc = solve_pfv_pressure(epoch, pos, rad, plan_visc, bc)
    q_visc = float(res_visc.boundary_face_flux[PFV_FACE_Z_MAX])
    assert abs(q_visc / q_out - (1.0 / 3.5)) < 1.0e-10
    np.testing.assert_allclose(np.asarray(res_visc.pressure), p_vals, rtol=1.0e-10)


@pytest.mark.meshcore
@pytest.mark.strict_jax
@pytest.mark.parametrize("solver", ["pcg", "dense_cholesky"])
def test_implicit_diff_grain_forces_wrt_positions(solver: PFVSolverKind) -> None:
    pts, radii, bounds = _jittered_grid_packing(3, 3, 3, seed=53)
    epoch = build_pfv_topology(pts, radii, bounds=bounds)
    pos = jnp.asarray(pts, dtype=jnp.float64)
    rad = jnp.asarray(radii, dtype=jnp.float64)

    rng = np.random.default_rng(55)
    vel = jnp.asarray(rng.uniform(-0.02, 0.02, size=pts.shape), dtype=jnp.float64)
    weights = jnp.asarray(rng.normal(size=pts.shape), dtype=jnp.float64)

    bc = PFVBoundaryConditions.darcy_pressure_drop(2, 1500.0, 500.0)
    plan = PFVFlowPlan(
        fluid_viscosity=1.0e-3,
        solver=solver,
        relative_tolerance=1.0e-12,
        absolute_tolerance=1.0e-14,
        max_steps=800,
    )

    def objective(x: jax.Array) -> jax.Array:
        result = solve_pfv_pressure(epoch, x, rad, plan, bc, velocities=vel)
        return jnp.sum(weights * result.grain_total_force)

    grad_ad = np.asarray(jax.jit(jax.grad(objective))(pos))
    assert np.all(np.isfinite(grad_ad))

    eps = 1.0e-6
    probe_indices = [(13, 0), (13, 2), (4, 1), (22, 2)]
    for grain_idx, axis in probe_indices:
        delta = np.zeros_like(pts)
        delta[grain_idx, axis] = eps
        f_plus = float(objective(pos + jnp.asarray(delta)))
        f_minus = float(objective(pos - jnp.asarray(delta)))
        fd = (f_plus - f_minus) / (2.0 * eps)
        ad = float(grad_ad[grain_idx, axis])
        scale = max(abs(fd), abs(ad), 1.0)
        assert abs(ad - fd) / scale < 1.0e-6


@pytest.mark.meshcore
@pytest.mark.strict_jax
def test_periodic_pfv_gradient_invariance_and_flux_conservation() -> None:
    pts, radii, box = _periodic_packing(seed=61)
    epoch = build_pfv_topology(pts, radii, periodic_box=box)
    pos = jnp.asarray(pts, dtype=jnp.float64)
    rad = jnp.asarray(radii, dtype=jnp.float64)

    grad_p = np.array([0.0, 0.0, -1000.0], dtype=np.float64)
    bc = PFVBoundaryConditions.periodic_gradient(grad_p, reference_pressure=250.0)
    plan = PFVFlowPlan(
        fluid_viscosity=1.0e-3,
        solver="pcg",
        relative_tolerance=1.0e-12,
        absolute_tolerance=1.0e-14,
        max_steps=800,
    )
    res = solve_pfv_pressure(epoch, pos, rad, plan, bc)
    assert bool(res.successful)

    # Exact local mass balance in every periodic cell + mean gauge pinned.
    cell_div = np.sum(np.asarray(res.facet_flux), axis=-1)
    flux_scale = float(np.max(np.abs(np.asarray(res.facet_flux))))
    assert flux_scale > 0.0
    assert float(np.max(np.abs(cell_div))) / flux_scale < 1.0e-9
    assert abs(float(jnp.mean(res.pressure)) - 250.0) < 1.0e-10

    # Macroscopic Darcy flux vector: Q_macro = (1 / V_box) sum_{i, k} 0.5 q_{i,k} (c_j - c_i).
    def _macro_darcy_flux(
        ep: PFVTopologyEpoch,
        result: object,
    ) -> np.ndarray:
        assert isinstance(result, type(res))
        c = np.asarray(result.geometry.circumcenter)
        nbr = np.asarray(ep.facet_neighbors)
        d_shift = np.asarray(ep.periodic_facet_shift)
        q = np.asarray(result.facet_flux)
        disp = (c[nbr] + d_shift) - c[:, None, :]
        return 0.5 * np.sum(q[..., None] * disp, axis=(0, 1))

    q_macro_1 = _macro_darcy_flux(epoch, res)
    # Negative pressure gradient in z drives positive macroscopic flow in +z.
    assert q_macro_1[2] > 0.0

    # Translate all grains by an arbitrary shift and wrap into [0, 1)^3 -> invariant!
    shift_vec = np.array([0.37, -0.21, 0.43], dtype=np.float64)
    pts_shifted = np.mod(pts + shift_vec, 1.0)
    epoch_2 = build_pfv_topology(pts_shifted, radii, periodic_box=box)
    res_2 = solve_pfv_pressure(epoch_2, jnp.asarray(pts_shifted), rad, plan, bc)
    assert bool(res_2.successful)
    q_macro_2 = _macro_darcy_flux(epoch_2, res_2)
    assert (
        float(np.linalg.norm(q_macro_2 - q_macro_1)) / float(np.linalg.norm(q_macro_1))
        < 1.0e-10
    )
    np.testing.assert_allclose(q_macro_2, q_macro_1, rtol=1.0e-8, atol=1.0e-9)


@pytest.mark.meshcore
@pytest.mark.strict_jax
def test_dfn_cubic_law_scaling_and_permeability_increase() -> None:
    pts, radii, bounds = _jittered_grid_packing(3, 3, 4, seed=71)
    epoch = build_pfv_topology(pts, radii, bounds=bounds)
    pos = jnp.asarray(pts, dtype=jnp.float64)
    rad = jnp.asarray(radii, dtype=jnp.float64)

    # Wire a real FixedBondGraphPlan / PreparedFixedBondGraph / DEMBondState from _bond.py.
    edges = np.asarray(epoch.edge_pairs)
    left_idx = edges[:, 0]
    right_idx = edges[:, 1]
    bond_count = edges.shape[0]
    n_grains = pts.shape[0]
    particle_ids = np.arange(n_grains, dtype=np.int64)
    masses = (4.0 * np.pi / 3.0) * radii**3 * 2650.0
    particles = ParticleSetPlan(particle_ids, masses, ambient_dimension=3).prepare()
    inertia = (0.4 * masses * radii**2)[:, None, None] * np.eye(3, dtype=np.float64)[
        None, :, :
    ]
    bodies = RigidBodySetPlan(np.zeros((n_grains,), dtype=np.int32), inertia).prepare(
        particles
    )
    rest_vec = pts[right_idx] - pts[left_idx]
    bond_plan = FixedBondGraphPlan(
        left_idx.astype(np.int64),
        right_idx.astype(np.int64),
        np.arange(bond_count, dtype=np.int64),
        np.zeros((bond_count, 3), dtype=np.float64),
        np.zeros((bond_count, 3), dtype=np.float64),
        rest_vec,
        cross_section=np.full((bond_count,), 0.01, dtype=np.float64),
        normal_stiffness=np.full((bond_count,), 1.0e6, dtype=np.float64),
        shear_stiffness=np.full((bond_count,), 5.0e5, dtype=np.float64),
        bending_stiffness=np.full((bond_count,), 1.0e4, dtype=np.float64),
        twisting_stiffness=np.full((bond_count,), 1.0e4, dtype=np.float64),
    )
    prepared_bonds = bond_plan.prepare(bodies)
    bond_state = prepared_bonds.initialize_state(dtype=jnp.float64)
    bond_map = DFNFacetBondMap.from_bond_graph(epoch, prepared_bonds)

    dfn = DFNFlowExtension(fracture_conductance_factor=1.0)
    flow_plan = PFVFlowPlan(
        fluid_viscosity=1.0e-3,
        solver="pcg",
        relative_tolerance=1.0e-12,
        absolute_tolerance=1.0e-14,
        max_steps=800,
    )
    geom = evaluate_pfv_geometry(epoch, pos, rad, flow_plan)

    # All bonds intact -> zero fracture conductance.
    k_intact = evaluate_dfn_from_bond_state(
        dfn,
        bond_map,
        epoch,
        geom,
        pos,
        rad,
        bond_state,
        fluid_viscosity=flow_plan.fluid_viscosity,
        crack_aperture=jnp.full((bond_count,), 0.05, dtype=jnp.float64),
    )
    np.testing.assert_array_equal(np.asarray(k_intact), 0.0)

    # Exact cubic scaling k_frac(2 a) / k_frac(a) == 8 and inverse viscosity scaling.
    broken_one = jnp.zeros((bond_count,), dtype=jnp.bool_).at[0].set(True)
    a1 = jnp.full((bond_count,), 0.02, dtype=jnp.float64)
    a2 = jnp.full((bond_count,), 0.04, dtype=jnp.float64)
    k1 = evaluate_dfn_fracture_conductance(
        dfn,
        bond_map,
        epoch,
        geom,
        pos,
        broken_one,
        a1,
        fluid_viscosity=flow_plan.fluid_viscosity,
    )
    k2 = evaluate_dfn_fracture_conductance(
        dfn,
        bond_map,
        epoch,
        geom,
        pos,
        broken_one,
        a2,
        fluid_viscosity=flow_plan.fluid_viscosity,
    )
    active_facets = np.asarray(k1) > 0.0
    assert np.any(active_facets)
    np.testing.assert_allclose(
        np.asarray(k2)[active_facets] / np.asarray(k1)[active_facets],
        8.0,
        rtol=1.0e-13,
    )

    # Breaking bonds measurably increases macroscopic Darcy permeability.
    bc = PFVBoundaryConditions.darcy_pressure_drop(2, 2000.0, 1000.0)
    res_base = solve_pfv_pressure(epoch, pos, rad, flow_plan, bc)
    broken_all = jnp.ones((bond_count,), dtype=jnp.bool_)
    apertures = jnp.full((bond_count,), 0.08, dtype=jnp.float64)
    k_frac_all = evaluate_dfn_fracture_conductance(
        dfn,
        bond_map,
        epoch,
        geom,
        pos,
        broken_all,
        apertures,
        fluid_viscosity=flow_plan.fluid_viscosity,
    )
    res_frac = solve_pfv_pressure(
        epoch, pos, rad, flow_plan, bc, extra_conductance=k_frac_all
    )
    assert bool(res_frac.successful)
    q_base = float(res_base.boundary_face_flux[PFV_FACE_Z_MAX])
    q_frac = float(res_frac.boundary_face_flux[PFV_FACE_Z_MAX])
    assert q_frac > 1.3 * q_base
    q_frac_in = -float(res_frac.boundary_face_flux[PFV_FACE_Z_MIN])
    assert abs(q_frac_in - q_frac) / q_frac < 1.0e-10

    # End-to-end differentiability wrt crack aperture matches finite differences.
    def _flux_of_aperture(a_scalar: jax.Array) -> jax.Array:
        k_f = evaluate_dfn_fracture_conductance(
            dfn,
            bond_map,
            epoch,
            geom,
            pos,
            broken_all,
            jnp.full((bond_count,), a_scalar, dtype=jnp.float64),
            fluid_viscosity=flow_plan.fluid_viscosity,
        )
        r_f = solve_pfv_pressure(epoch, pos, rad, flow_plan, bc, extra_conductance=k_f)
        return r_f.boundary_face_flux[PFV_FACE_Z_MAX]

    a0 = jnp.asarray(0.08, dtype=jnp.float64)
    dq_da = float(jax.jit(jax.grad(_flux_of_aperture))(a0))
    eps_a = 1.0e-6
    fd_a = (
        float(_flux_of_aperture(a0 + eps_a)) - float(_flux_of_aperture(a0 - eps_a))
    ) / (2.0 * eps_a)
    assert dq_da > 0.0
    assert abs(dq_da - fd_a) / abs(fd_a) < 1.0e-6

    # Also verify standalone build_dfn_facet_bond_map works identically.
    bond_map_direct = build_dfn_facet_bond_map(epoch, left_idx, right_idx)
    np.testing.assert_array_equal(
        np.asarray(bond_map_direct.facet_edge_bond_index),
        np.asarray(bond_map.facet_edge_bond_index),
    )


@pytest.mark.meshcore
@pytest.mark.strict_jax
def test_pfv_thm_energy_conservation_and_undrained_heating() -> None:
    # Slightly overlapping grains so Hertzian grain-grain conduction is active.
    pts, _, bounds = _jittered_grid_packing(
        3, 3, 3, spacing=0.30, radius=0.155, jitter=0.01, seed=83
    )
    radii = np.full((pts.shape[0],), 0.155, dtype=np.float64)
    epoch = build_pfv_topology(pts, radii, bounds=bounds)
    pos = jnp.asarray(pts, dtype=jnp.float64)
    rad = jnp.asarray(radii, dtype=jnp.float64)

    # Undrained compressible flow with non-zero internal pressure gradients.
    flow_plan = PFVFlowPlan(
        fluid_viscosity=0.25,
        fluid_bulk_modulus=1.0e7,
        solver="pcg",
        relative_tolerance=1.0e-11,
        absolute_tolerance=1.0e-13,
        max_steps=800,
    )
    bc_undrained = PFVBoundaryConditions.undrained()
    rng = np.random.default_rng(89)
    p_init = jnp.asarray(rng.uniform(0.0, 1.0e4, size=(epoch.cell_count,)))
    dt = 1.0e-3
    flow_res = solve_pfv_pressure(
        epoch, pos, rad, flow_plan, bc_undrained, previous_pressure=p_init, dt=dt
    )
    assert bool(flow_res.successful)

    thm_plan = PFVThermalCouplingPlan(
        fluid_density=1000.0,
        fluid_specific_heat=4184.0,
        fluid_thermal_conductivity=0.6,
        fluid_thermal_expansion=2.5e-4,
        solid_density=2650.0,
        solid_specific_heat=800.0,
        solid_thermal_conductivity=3.0,
        solid_linear_thermal_expansion=1.2e-5,
        nusselt_number=2.5,
    )
    t_fluid_0 = jnp.asarray(rng.uniform(290.0, 310.0, size=(epoch.cell_count,)))
    t_grain_0 = jnp.asarray(rng.uniform(330.0, 360.0, size=(epoch.grain_count,)))
    state = PFVThermalState(t_fluid_0, t_grain_0)

    # Insulated multi-step thermal evolution conserves total energy to machine precision.
    step_fn = jax.jit(step_pfv_thermal)
    e0: float | None = None
    for _ in range(5):
        step_res = step_fn(
            thm_plan, epoch, flow_res.geometry, flow_res, state, pos, rad, dt
        )
        if e0 is None:
            e0 = float(step_res.initial_total_energy)
        assert float(step_res.boundary_energy_out) == 0.0
        assert abs(float(step_res.energy_conservation_error)) < 1.0e-12 * e0
        state = step_res.state

    assert float(jnp.mean(state.fluid_temperature)) > float(jnp.mean(t_fluid_0))
    assert float(jnp.mean(state.grain_temperature)) < float(jnp.mean(t_grain_0))

    # Undrained heating produces positive pore-pressure generation (dp > 0) and
    # matches exact analytical undrained thermal pressurization dp = K_f * beta_f * dT.
    hot_grains = jnp.full((epoch.grain_count,), 360.0, dtype=jnp.float64)
    cool_fluid = jnp.full((epoch.cell_count,), 300.0, dtype=jnp.float64)
    p_zero = jnp.zeros((epoch.cell_count,), dtype=jnp.float64)
    flow_zero = solve_pfv_pressure(
        epoch, pos, rad, flow_plan, bc_undrained, previous_pressure=p_zero, dt=dt
    )
    thm_heat = step_pfv_thermal(
        thm_plan,
        epoch,
        flow_zero.geometry,
        flow_zero,
        PFVThermalState(cool_fluid, hot_grains),
        pos,
        rad,
        dt,
    )
    assert bool(jnp.all(thm_heat.fluid_thermal_volume_source > 0.0))
    flow_heated = solve_pfv_pressure(
        epoch,
        pos,
        rad,
        flow_plan,
        bc_undrained,
        previous_pressure=p_zero,
        dt=dt,
        volumetric_source=thm_heat.fluid_thermal_volume_source,
    )
    assert bool(flow_heated.successful)
    assert float(jnp.min(flow_heated.pressure)) > 0.0

    # Uniform heating source S_i = beta_f * V_pore_i * dT / dt -> exact dp_i = K_f * beta_f * dT.
    delta_t = 10.0
    bulk_modulus = 1.0e7
    uniform_src = (
        thm_plan.fluid_thermal_expansion * flow_zero.geometry.pore_volume * delta_t / dt
    )
    direct_plan = PFVFlowPlan(
        fluid_viscosity=0.25,
        fluid_bulk_modulus=bulk_modulus,
        solver="dense_cholesky",
        relative_tolerance=1.0e-8,
        absolute_tolerance=1.0e-10,
    )
    flow_uniform = solve_pfv_pressure(
        epoch,
        pos,
        rad,
        direct_plan,
        bc_undrained,
        previous_pressure=p_zero,
        dt=dt,
        volumetric_source=uniform_src,
    )
    assert bool(flow_uniform.successful)
    expected_dp = bulk_modulus * thm_plan.fluid_thermal_expansion * delta_t
    np.testing.assert_allclose(
        np.asarray(flow_uniform.pressure), expected_dp, rtol=1.0e-10
    )


@pytest.mark.meshcore
@pytest.mark.strict_jax
def test_two_phase_msp_entry_pressure_and_selective_invasion() -> None:
    # Build 3 tetrahedra sharing a central pore:
    # Central tet (0, 1, 2, 3), large-throat neighbor across face (0, 1, 2) with apex 4,
    # small-throat neighbor across face (0, 1, 3) with apex 5.
    # Make edge (0, 2) wider than edge (0, 3) so face (0, 1, 2) has a much larger throat!
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.42, 0.0, 0.0],
            [0.21, 0.65, 0.0],
            [0.21, 0.14, 0.36],
            [0.21, 0.35, -0.55],
            [0.21, -0.25, 0.25],
        ],
        dtype=np.float64,
    )
    radii = np.full((6,), 0.18, dtype=np.float64)
    epoch = build_pfv_topology(pts, radii, boundary_mode="convex_hull")
    pos = jnp.asarray(pts, dtype=jnp.float64)
    rad = jnp.asarray(radii, dtype=jnp.float64)

    flow_plan = PFVFlowPlan()
    geom = evaluate_pfv_geometry(epoch, pos, rad, flow_plan)

    gamma = 0.0728
    theta_c = 0.25
    cap_plan = TwoPhaseMSPCapillaryPlan(
        surface_tension=gamma,
        contact_angle=theta_c,
        gap_perimeter_factor=1.0,
    )
    entry = np.asarray(compute_msp_entry_pressures(cap_plan, epoch, geom, pos, rad))

    # Verify Young-Laplace / MS-P exact limit p_entry == 2 * gamma * cos(theta) / r_h
    # when gap_perimeter_factor = 0 (touching-sphere solid-arc limit).
    cap_solid_only = TwoPhaseMSPCapillaryPlan(
        surface_tension=gamma,
        contact_angle=theta_c,
        gap_perimeter_factor=0.0,
    )
    entry_solid = np.asarray(
        compute_msp_entry_pressures(cap_solid_only, epoch, geom, pos, rad)
    )
    r_h = np.asarray(geom.facet_hydraulic_radius)
    open_mask = np.asarray(geom.facet_fluid_area) > cap_solid_only.min_throat_area
    np.testing.assert_allclose(
        entry_solid[open_mask],
        2.0 * gamma * math.cos(theta_c) / r_h[open_mask],
        rtol=1.0e-12,
    )

    # Locate a cell with at least two interior neighbors of distinct throat entry pressures.
    nbr = np.asarray(epoch.facet_neighbors)
    seed_cell = -1
    large_nbr = -1
    small_nbr = -1
    p_large = 0.0
    p_small = 0.0
    for ci in range(epoch.cell_count):
        int_facets = [
            (int(nbr[ci, k]), float(entry[ci, k]))
            for k in range(4)
            if int(nbr[ci, k]) >= 0 and math.isfinite(float(entry[ci, k]))
        ]
        if len(int_facets) >= 2:
            int_facets.sort(key=lambda item: item[1])
            if int_facets[-1][1] > 1.15 * int_facets[0][1]:
                seed_cell = ci
                large_nbr, p_large = int_facets[0]
                small_nbr, p_small = int_facets[-1]
                break
    assert seed_cell >= 0
    assert p_large < p_small

    # 1. Zero invaded cells -> zero capillary grain force and zero saturation.
    empty_inv = jnp.zeros((epoch.cell_count,), dtype=jnp.bool_)
    state_empty = advance_capillary_invasion(
        cap_plan, epoch, geom, pos, rad, empty_inv, 0.5 * p_large
    )
    assert float(state_empty.nonwetting_saturation) == 0.0
    np.testing.assert_allclose(np.asarray(state_empty.capillary_grain_force), 0.0)

    # 2. Seed cell only, p_c below smallest entry pressure -> no advance.
    seed_inv = empty_inv.at[seed_cell].set(True)
    state_low = advance_capillary_invasion(
        cap_plan, epoch, geom, pos, rad, seed_inv, 0.5 * p_large
    )
    assert bool(state_low.invaded_mask[seed_cell])
    assert not bool(state_low.invaded_mask[large_nbr])
    assert not bool(state_low.invaded_mask[small_nbr])

    # 3. Intermediate p_c: invades large throat, keeps small throat uninvaded!
    p_mid = 0.5 * (p_large + p_small)
    state_mid = jax.jit(advance_capillary_invasion)(
        cap_plan, epoch, geom, pos, rad, seed_inv, p_mid
    )
    assert bool(state_mid.invaded_mask[large_nbr])
    assert not bool(state_mid.invaded_mask[small_nbr])
    assert (
        float(state_low.nonwetting_saturation)
        < float(state_mid.nonwetting_saturation)
        < 1.0
    )
    # Interfacial grains experience non-zero capillary force.
    assert bool(jnp.any(state_mid.interface_facet_mask))
    assert float(jnp.linalg.norm(state_mid.capillary_grain_force)) > 0.0

    # 4. High p_c above p_small: invades small throat as well!
    state_high = advance_capillary_invasion(
        cap_plan, epoch, geom, pos, rad, seed_inv, 1.5 * p_small
    )
    assert bool(state_high.invaded_mask[large_nbr])
    assert bool(state_high.invaded_mask[small_nbr])
    assert float(state_high.nonwetting_saturation) > float(
        state_mid.nonwetting_saturation
    )

    # 5. Inlet-face seeding on a 3x3x3 packing with optional trapping.
    pts_b, rad_b, bounds_b = _jittered_grid_packing(3, 3, 3, seed=97)
    epoch_b = build_pfv_topology(pts_b, rad_b, bounds=bounds_b)
    pos_b = jnp.asarray(pts_b, dtype=jnp.float64)
    rad_bj = jnp.asarray(rad_b, dtype=jnp.float64)
    geom_b = evaluate_pfv_geometry(epoch_b, pos_b, rad_bj, flow_plan)
    inlet_z_min = jnp.zeros((6,), dtype=jnp.bool_).at[PFV_FACE_Z_MIN].set(True)
    outlet_z_max = jnp.zeros((6,), dtype=jnp.bool_).at[PFV_FACE_Z_MAX].set(True)
    entry_b = np.asarray(
        compute_msp_entry_pressures(cap_plan, epoch_b, geom_b, pos_b, rad_bj)
    )
    finite_entries = entry_b[np.isfinite(entry_b)]
    p_drain = float(np.percentile(finite_entries, 75))
    drained = advance_capillary_invasion(
        cap_plan,
        epoch_b,
        geom_b,
        pos_b,
        rad_bj,
        jnp.zeros((epoch_b.cell_count,), dtype=jnp.bool_),
        p_drain,
        inlet_face_mask=inlet_z_min,
        outlet_face_mask=outlet_z_max,
        allow_trapping=True,
    )
    assert 0.0 < float(drained.nonwetting_saturation) <= 1.0


def test_pfv_plan_input_validation_fails_closed() -> None:
    with pytest.raises(ValueError, match="fluid_viscosity"):
        PFVFlowPlan(fluid_viscosity=0.0)
    with pytest.raises(ValueError, match="solver"):
        PFVFlowPlan(solver="invalid")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="fracture_conductance_factor"):
        DFNFlowExtension(fracture_conductance_factor=-1.0)
    with pytest.raises(ValueError, match="at most one"):
        PFVThermalCouplingPlan(nusselt_number=2.0, convective_htc=10.0)
    with pytest.raises(ValueError, match="contact_angle"):
        TwoPhaseMSPCapillaryPlan(contact_angle=math.pi / 2.0)
    with pytest.raises(ValueError, match="axis"):
        PFVBoundaryConditions.darcy_pressure_drop(3, 1.0, 0.0)


@pytest.mark.meshcore
@pytest.mark.strict_jax
def test_two_phase_capillary_grain_forces_obey_newtons_third_law_and_torque() -> None:
    """Isolated static invaded bubble exerts zero net force and zero net torque."""
    pts, radii, bounds = _jittered_grid_packing(
        2, 2, 3, spacing=0.35, radius=0.14, seed=41
    )
    epoch = build_pfv_topology(pts, radii, bounds=bounds)
    pos = jnp.asarray(pts, dtype=jnp.float64)
    rad = jnp.asarray(radii, dtype=jnp.float64)
    geom = evaluate_pfv_geometry(epoch, pos, rad, PFVFlowPlan())
    cap_plan = TwoPhaseMSPCapillaryPlan(surface_tension=0.0728, contact_angle=0.0)

    # Pick an interior cell (all 4 facets have interior neighbors, or maximum neighbor count).
    nbr = np.asarray(epoch.facet_neighbors)
    best_cell = int(np.argmax(np.sum(nbr >= 0, axis=-1)))
    inv_one = jnp.zeros((epoch.cell_count,), dtype=jnp.bool_).at[best_cell].set(True)
    # p_c = 0.01 below entry pressures so only the single isolated bubble remains invaded.
    state = advance_capillary_invasion(cap_plan, epoch, geom, pos, rad, inv_one, 0.01)
    f_cap = np.asarray(state.capillary_grain_force)
    max_grain_f = float(np.max(np.linalg.norm(f_cap, axis=-1)))
    net_force = float(np.linalg.norm(np.sum(f_cap, axis=0)))
    net_torque = float(np.linalg.norm(np.sum(np.cross(pts, f_cap), axis=0)))
    assert max_grain_f > 1.0e-4
    assert net_force < 1.0e-13 * max(1.0, max_grain_f)
    assert net_torque < 1.0e-13 * max(1.0, max_grain_f)


@pytest.mark.meshcore
@pytest.mark.strict_jax
def test_capillary_invasion_dynamic_trapping_pinches_off_wetting_pocket() -> None:
    """Dynamic connectivity recomputation inside invasion traps pinched-off wetting pockets."""
    # 3x3x4 jittered packing drained from z_min to z_max at high capillary pressure:
    # bypass throats invade in ascending entry-pressure order and pinch off tighter pockets.
    pts, radii, bounds = _jittered_grid_packing(
        3, 3, 4, spacing=0.36, radius=0.14, jitter=0.045, seed=103
    )
    epoch = build_pfv_topology(pts, radii, bounds=bounds)
    pos = jnp.asarray(pts, dtype=jnp.float64)
    rad = jnp.asarray(radii, dtype=jnp.float64)
    geom = evaluate_pfv_geometry(epoch, pos, rad, PFVFlowPlan())
    cap_plan = TwoPhaseMSPCapillaryPlan(surface_tension=0.0728, contact_angle=0.2)
    entry = np.asarray(compute_msp_entry_pressures(cap_plan, epoch, geom, pos, rad))
    p_high = float(np.max(entry[np.isfinite(entry)])) * 1.5
    inlet_z_min = jnp.zeros((6,), dtype=jnp.bool_).at[PFV_FACE_Z_MIN].set(True)
    outlet_z_max = jnp.zeros((6,), dtype=jnp.bool_).at[PFV_FACE_Z_MAX].set(True)

    # Without trapping, p_high > all entry pressures invades 100% of cells.
    no_trap = advance_capillary_invasion(
        cap_plan,
        epoch,
        geom,
        pos,
        rad,
        jnp.zeros((epoch.cell_count,), dtype=jnp.bool_),
        p_high,
        inlet_face_mask=inlet_z_min,
        allow_trapping=False,
    )
    # With dynamic trapping enabled, cells pinched off from outlet_z_max mid-invasion
    # CANNOT drain and stay trapped!
    trapped = advance_capillary_invasion(
        cap_plan,
        epoch,
        geom,
        pos,
        rad,
        jnp.zeros((epoch.cell_count,), dtype=jnp.bool_),
        p_high,
        inlet_face_mask=inlet_z_min,
        outlet_face_mask=outlet_z_max,
        allow_trapping=True,
    )
    assert float(no_trap.nonwetting_saturation) > 0.99
    assert (
        0.0 < float(trapped.nonwetting_saturation) < float(no_trap.nonwetting_saturation)
    )
    # Verify every trapped uninvaded cell is genuinely disconnected from outlet_z_max!
    inv_host = np.asarray(trapped.invaded_mask)
    uninvaded = np.flatnonzero(~inv_host)
    assert uninvaded.size > 0
    bf = np.asarray(epoch.boundary_face_id)
    nbr = np.asarray(epoch.facet_neighbors)
    queue = [int(ci) for ci in uninvaded if np.any(bf[ci] == PFV_FACE_Z_MAX)]
    visited = set(queue)
    while queue:
        cur = queue.pop()
        for nb in nbr[cur]:
            if nb >= 0 and (not inv_host[nb]) and int(nb) not in visited:
                visited.add(int(nb))
                queue.append(int(nb))
    # Zero uninvaded cells remain connected to outlet (all remaining wetting cells are trapped)!
    assert len(visited) == 0


@pytest.mark.meshcore
@pytest.mark.strict_jax
def test_periodic_dfn_crack_aperture_applies_periodic_shifts() -> None:
    """Periodic DFN bond map derives periodic shifts so seam-crossing bonds use minimum image."""
    pts, radii, _ = _jittered_grid_packing(
        3, 3, 3, spacing=1.0 / 3.0, radius=0.12, jitter=0.02, seed=53
    )
    box = ParticleBox(
        np.array([0.0, 0.0, 0.0], dtype=np.float64),
        np.array([1.0, 1.0, 1.0], dtype=np.float64),
        periodic_axes=(True, True, True),
    )
    epoch = build_pfv_topology(pts, radii, periodic_box=box)
    edges = np.asarray(epoch.edge_pairs)
    edge_shifts = np.asarray(epoch.edge_shifts)
    seam_mask = np.linalg.norm(edge_shifts, axis=-1) > 0.5
    assert np.any(seam_mask)

    bond_map = build_dfn_facet_bond_map(
        epoch, edges[:, 0], edges[:, 1], bond_shifts=edge_shifts
    )
    pos = jnp.asarray(pts, dtype=jnp.float64)
    rad = jnp.asarray(radii, dtype=jnp.float64)
    ap_periodic = crack_aperture_from_positions(
        bond_map.left_indices,
        bond_map.right_indices,
        pos,
        rad,
        bond_shifts=bond_map.bond_shifts,
    )
    ap_unshifted = crack_aperture_from_positions(
        bond_map.left_indices, bond_map.right_indices, pos, rad
    )
    # Without periodic shifts, seam-crossing bond aperture is inflated by O(L_box ~ 0.67);
    # with periodic shifts, it matches the exact minimum-image geometric gap!
    assert float(jnp.max(ap_unshifted[seam_mask])) > 0.45
    assert float(jnp.max(ap_unshifted[seam_mask] - ap_periodic[seam_mask])) > 0.25
    # Verify exact agreement with manual minimum-image distance.
    true_dist = np.linalg.norm(pts[edges[:, 1]] + edge_shifts - pts[edges[:, 0]], axis=-1)
    true_ap = np.maximum(true_dist - (radii[edges[:, 0]] + radii[edges[:, 1]]), 0.0)
    np.testing.assert_allclose(np.asarray(ap_periodic), true_ap, atol=1.0e-14)


@pytest.mark.meshcore
@pytest.mark.strict_jax
def test_pfv_2d_facet_circle_overlap_correction_and_ad() -> None:
    """Overlapping DEM spheres subtract exact 2D half-lens area & buried arc on PFV facets."""
    # Regular tetrahedron of edge length d = 0.30 with equal spheres of radius R = 0.17 (overlap 0.04).
    d = 0.30
    r_val = 0.17
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [d, 0.0, 0.0],
            [0.5 * d, 0.5 * math.sqrt(3.0) * d, 0.0],
            [0.5 * d, d / (2.0 * math.sqrt(3.0)), d * math.sqrt(2.0 / 3.0)],
        ],
        dtype=np.float64,
    )
    radii = np.full((4,), r_val, dtype=np.float64)
    epoch = build_pfv_topology(pts, radii, boundary_mode="convex_hull")
    plan = PFVFlowPlan()
    pos = jnp.asarray(pts, dtype=jnp.float64)
    rad = jnp.asarray(radii, dtype=jnp.float64)
    geom = evaluate_pfv_geometry(epoch, pos, rad, plan)

    # Exact analytical 2D equilateral facet (side d, 3 overlapping circles of radius R):
    tri_area = 0.25 * math.sqrt(3.0) * d * d
    alpha = math.acos(d / (2.0 * r_val))
    half_lens = r_val * r_val * alpha - 0.5 * d * math.sqrt(r_val * r_val - 0.25 * d * d)
    buried_arc = 2.0 * r_val * alpha
    # 3 vertices of angle pi/3 minus 3 half-lenses / 3 buried arcs:
    expected_solid = 0.5 * math.pi * r_val * r_val - 3.0 * half_lens
    expected_fluid = tri_area - expected_solid
    expected_perim = math.pi * r_val - 3.0 * buried_arc

    np.testing.assert_allclose(
        np.asarray(geom.facet_fluid_area), expected_fluid, rtol=1.0e-11
    )
    np.testing.assert_allclose(
        np.asarray(geom.facet_wetted_perimeter), expected_perim, rtol=1.0e-12
    )

    # Reverse-mode AD through overlapping 2D facet geometry matches central FD!
    def loss_fn(p_in: jax.Array) -> jax.Array:
        g = evaluate_pfv_geometry(epoch, p_in, rad, plan)
        return jnp.sum(g.facet_fluid_area) + jnp.sum(g.facet_wetted_perimeter)

    g_ad = jax.grad(loss_fn)(pos)
    assert bool(jnp.all(jnp.isfinite(g_ad)))
    eps = 1.0e-6
    delta = jnp.zeros_like(pos).at[1, 0].set(eps)
    fd_10 = float((loss_fn(pos + delta) - loss_fn(pos - delta)) / (2.0 * eps))
    assert abs(float(g_ad[1, 0]) - fd_10) / max(abs(fd_10), 1.0e-12) < 1.0e-6
