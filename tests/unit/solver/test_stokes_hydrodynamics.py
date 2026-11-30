#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for the canonical 6-DOF Stokes hydrodynamic resistance solver ladder."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
import phydrax.geometry as geom
from phydrax.linalg import (
    DifferentiationPolicy,
    FailurePolicy,
    GMRES,
    LinearSolvePolicy,
)
from phydrax.operators.integral.layer_potential._confined_stokes3d import (
    CircularTubeStokesWall3D,
    generate_unit_tube_stokes_table,
    PlaneWallBlakeKernel3D,
)
from phydrax.operators.integral.layer_potential._regularized_stokes3d import (
    rigid_velocity_modes,
)
from phydrax.operators.integral.layer_potential._stokes_cdl3d import (
    prepare_stokes_cdl_dp0_3d,
    StokesCDLPolicy3D,
)
from phydrax.solver._stokes_hydrodynamics import (
    AnalyticalStokesResistancePlan,
    analyze_resistance_matrix,
    CDLBEMHydrodynamicResistancePlan,
    GrandResistanceResult,
    LubricatedHydrodynamicResistancePlan,
    MRSHydrodynamicResistancePlan,
    ResistiveForceTheoryPlan,
    SlenderBodyTheoryPlan,
)


def _icosphere_region(
    radius: float,
    subdivisions: int,
    *,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    feature_id: str | None = None,
) -> phx.geometry.MeshRegion:
    """Build a watertight outward-oriented icosphere ``MeshRegion``."""
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    verts = np.asarray(
        [
            [-1.0, phi, 0.0],
            [1.0, phi, 0.0],
            [-1.0, -phi, 0.0],
            [1.0, -phi, 0.0],
            [0.0, -1.0, phi],
            [0.0, 1.0, phi],
            [0.0, -1.0, -phi],
            [0.0, 1.0, -phi],
            [phi, 0.0, -1.0],
            [phi, 0.0, 1.0],
            [-phi, 0.0, -1.0],
            [-phi, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    faces = np.asarray(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=np.int32,
    )
    verts = verts / np.linalg.norm(verts, axis=1, keepdims=True)
    for _ in range(subdivisions):
        edge_mid: dict[tuple[int, int], int] = {}
        new_verts = list(verts)
        new_faces: list[list[int]] = []

        def _mid(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in edge_mid:
                m = 0.5 * (new_verts[a] + new_verts[b])
                m = m / float(np.linalg.norm(m))
                edge_mid[key] = len(new_verts)
                new_verts.append(m)
            return edge_mid[key]

        for a, b, c in faces:
            ia, ib, ic = int(a), int(b), int(c)
            ab, bc, ca = _mid(ia, ib), _mid(ib, ic), _mid(ic, ia)
            new_faces.extend([[ia, ab, ca], [ib, bc, ab], [ic, ca, bc], [ab, bc, ca]])
        verts = np.asarray(new_verts, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.int32)

    origin = np.asarray(center, dtype=np.float64)[None, :]
    return phx.geometry.MeshRegion(
        jnp.asarray(verts * radius + origin, dtype=jnp.float64),
        jnp.asarray(faces, dtype=jnp.int32),
        feature_id=feature_id,
    )


def _rotation_y(angle: float) -> Array:
    c, s = math.cos(angle), math.sin(angle)
    return jnp.asarray([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=jnp.float64)


def _brenner_concentric_sphere_factor(lam: float) -> float:
    return (1.0 - lam**5) / (1.0 - 2.25 * lam + 2.5 * lam**3 - 2.25 * lam**5 + lam**6)


@pytest.mark.strict_jax
def test_analyze_resistance_matrix_audits_without_mutating() -> None:
    spd = jnp.diag(jnp.asarray([6.0, 6.0, 6.0, 8.0, 8.0, 8.0], dtype=jnp.float64))
    a_spd = analyze_resistance_matrix(spd)
    assert bool(a_spd.is_spd)
    assert float(a_spd.symmetry_defect) == 0.0
    assert abs(float(a_spd.min_eigenvalue) - 6.0) < 1.0e-13
    assert abs(float(a_spd.condition_number) - (8.0 / 6.0)) < 1.0e-13

    # Asymmetric matrix is flagged without symmetrization
    asym = spd.at[0, 3].set(2.0)
    a_asym = analyze_resistance_matrix(asym, symmetry_tolerance=1.0e-2)
    assert not bool(a_asym.is_spd)
    assert float(a_asym.symmetry_defect) > 0.1

    # Indefinite matrix is flagged without eigenvalue clipping
    indef = jnp.diag(jnp.asarray([6.0, 6.0, -1.0, 8.0, 8.0, 8.0], dtype=jnp.float64))
    a_indef = analyze_resistance_matrix(indef)
    assert not bool(a_indef.is_spd)
    assert float(a_indef.min_eigenvalue) == -1.0
    assert math.isinf(float(a_indef.condition_number))

    # Nonfinite matrix produces finite=False, is_spd=False
    bad = spd.at[0, 0].set(jnp.nan)
    a_bad = analyze_resistance_matrix(bad)
    assert not bool(a_bad.finite)
    assert not bool(a_bad.is_spd)


@pytest.mark.strict_jax
def test_analytical_stokes_sphere_spheroid_and_exact_faxen() -> None:
    mu = 1.4
    a = 0.75
    plan = AnalyticalStokesResistancePlan("sphere", viscosity=mu, radius=a)
    assert plan.includes_lubrication is False

    # Poiseuille pipe flow along +z: u_z(x, y, z) = U_max (1 - (x^2 + y^2) / R^2)
    u_max = 2.5
    r_pipe = 3.0

    def _poiseuille(point: Array) -> Array:
        zero = jnp.zeros((), dtype=point.dtype)
        uz = jnp.asarray(u_max, dtype=point.dtype) * (
            jnp.asarray(1.0, dtype=point.dtype)
            - (point[0] * point[0] + point[1] * point[1])
            / jnp.asarray(r_pipe * r_pipe, dtype=point.dtype)
        )
        return jnp.stack((zero, zero, uz))

    center = jnp.asarray([0.2, -0.1, 0.5], dtype=jnp.float64)
    quat = jnp.asarray([math.cos(0.35), 0.0, math.sin(0.35), 0.0], dtype=jnp.float64)
    res = plan.evaluate(center, quat, background_velocity_fn=_poiseuille)
    assert isinstance(res, GrandResistanceResult)
    assert bool(res.is_spd)
    assert bool(res.admissibility.globally_eligible)
    assert res.linear_result is None

    exact_f = 6.0 * math.pi * mu * a
    exact_t = 8.0 * math.pi * mu * (a**3)
    np.testing.assert_allclose(
        np.asarray(res.resistance_6x6),
        np.diag([exact_f, exact_f, exact_f, exact_t, exact_t, exact_t]),
        rtol=1.0e-14,
        atol=1.0e-14,
    )

    # Exact Faxen force: 6 pi mu a (u(c) + (a^2 / 6) laplacian u)
    # Exact Faxen torque: 8 pi mu a^3 * (1/2 curl u(c))
    u_c = u_max * (1.0 - (0.2**2 + 0.1**2) / (r_pipe**2))
    lap_uz = -4.0 * u_max / (r_pipe**2)
    expected_fz = exact_f * (u_c + (a * a / 6.0) * lap_uz)
    # curl u = (du_z/dy, -du_z/dx, 0) = (-2 u_max y / R^2, +2 u_max x / R^2, 0)
    omega_bg = np.asarray(
        [-u_max * (-0.1) / (r_pipe**2), u_max * 0.2 / (r_pipe**2), 0.0],
        dtype=np.float64,
    )
    expected_wrench = np.asarray(
        [0.0, 0.0, expected_fz, *(exact_t * omega_bg)], dtype=np.float64
    )
    np.testing.assert_allclose(
        np.asarray(res.background_wrench_6), expected_wrench, rtol=1.0e-13, atol=1.0e-13
    )

    # Prolate & oblate spheroids rotated by 90 deg around y (symmetry axis z -> +x)
    prolate = AnalyticalStokesResistancePlan(
        "spheroid",
        viscosity=mu,
        semi_axis_parallel=1.5,
        semi_axis_perpendicular=0.5,
    )
    oblate = AnalyticalStokesResistancePlan(
        "spheroid",
        viscosity=mu,
        semi_axis_parallel=0.4,
        semi_axis_perpendicular=1.2,
    )
    rot90 = _rotation_y(0.5 * math.pi)
    res_p = prolate.evaluate((0.0, 0.0, 0.0), rot90)
    res_o = oblate.evaluate((0.0, 0.0, 0.0), rot90)
    assert bool(res_p.is_spd) and bool(res_o.is_spd)
    # After 90 deg y-rotation, symmetry axis aligns with x:
    # Prolate has LOWER drag along symmetry axis (x) than transverse (y, z)
    assert float(res_p.resistance_6x6[0, 0]) < float(res_p.resistance_6x6[1, 1])
    np.testing.assert_allclose(
        float(res_p.resistance_6x6[1, 1]), float(res_p.resistance_6x6[2, 2]), rtol=1.0e-13
    )
    # Oblate has HIGHER drag along symmetry axis (x) than transverse (y, z)
    assert float(res_o.resistance_6x6[0, 0]) > float(res_o.resistance_6x6[1, 1])

    # Jeffery torque in simple shear u = (gamma * y, 0, 0) for spheroid tilted at 45 deg in xy
    gamma = 2.0

    def _shear(point: Array) -> Array:
        zero = jnp.zeros((), dtype=point.dtype)
        return jnp.stack((jnp.asarray(gamma, dtype=point.dtype) * point[1], zero, zero))

    # Orient symmetry axis along (cos(pi/4), sin(pi/4), 0)
    prolate_xy = AnalyticalStokesResistancePlan(
        "spheroid",
        viscosity=mu,
        semi_axis_parallel=1.5,
        semi_axis_perpendicular=0.5,
        symmetry_axis_body=(1.0, 1.0, 0.0),
    )
    res_shear = prolate_xy.evaluate(
        (0.0, 0.0, 0.0), jnp.eye(3, dtype=jnp.float64), background_velocity_fn=_shear
    )
    # Torque-free angular velocity: omega_z = -gamma/2 + ((a^2 - b^2)/(a^2 + b^2)) * (d x (E d))_z
    # With d = (1, 1, 0)/sqrt(2), E d = (gamma/2)(1, 1, 0)/sqrt(2) -> d x (E d) == 0 at 45 deg!
    # At d = (1, 0, 0): E d = (0, gamma/2, 0) -> (d x E d)_z = +gamma/2!
    prolate_x = AnalyticalStokesResistancePlan(
        "spheroid",
        viscosity=mu,
        semi_axis_parallel=1.5,
        semi_axis_perpendicular=0.5,
        symmetry_axis_body=(1.0, 0.0, 0.0),
    )
    res_shear_x = prolate_x.evaluate(
        (0.0, 0.0, 0.0), jnp.eye(3, dtype=jnp.float64), background_velocity_fn=_shear
    )
    omega_free_z = float(res_shear_x.background_wrench_6[5]) / float(
        res_shear_x.resistance_6x6[5, 5]
    )
    expected_jeffery_z = -0.5 * gamma + ((1.5**2 - 0.5**2) / (1.5**2 + 0.5**2)) * (
        0.5 * gamma
    )
    assert abs(omega_free_z - expected_jeffery_z) < 1.0e-13
    assert bool(jnp.all(jnp.isfinite(res_shear.background_wrench_6)))


@pytest.mark.strict_jax
def test_mrs_free_space_sphere_convergence_and_faxen_background_load() -> None:
    mu = 1.2
    radius = 0.85
    exact_f = 6.0 * math.pi * mu * radius
    exact_t = 8.0 * math.pi * mu * (radius**3)
    # Zero-length Capsule is an exact sphere with a strict-JAX equal-area BoundaryAtlas
    sphere = geom.Capsule((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, radius).compile()

    errors_f: list[float] = []
    errors_t: list[float] = []
    for spacing in (0.6, 0.35):
        disc = geom.SurfaceQuadraturePlan(
            spacing, mode="separated-quadrature", quadrature_refinement=3, chunk_size=32
        ).prepare(sphere)
        plan = MRSHydrodynamicResistancePlan(
            sphere, disc, viscosity=mu, blob_ratio=0.2, formulation="separated-quadrature"
        )
        res = plan.evaluate((0.0, 0.0, 0.0), jnp.eye(3, dtype=jnp.float64))
        assert bool(res.is_spd)
        assert bool(res.admissibility.globally_eligible)
        assert res.includes_lubrication is False
        errors_f.append(abs(float(res.resistance_6x6[0, 0]) - exact_f) / exact_f)
        errors_t.append(abs(float(res.resistance_6x6[3, 3]) - exact_t) / exact_t)

    # Clear convergence with spacing refinement
    assert errors_f[1] < 0.025
    assert errors_t[1] < 0.06
    assert errors_f[1] < errors_f[0]
    assert errors_t[1] < errors_t[0]

    # Point-force formulation is also exact symmetric SPD
    disc_pf = geom.SurfaceQuadraturePlan(
        0.45, mode="quasi-uniform-voronoi", quadrature_refinement=2, chunk_size=32
    ).prepare(sphere)
    plan_pf = MRSHydrodynamicResistancePlan(
        sphere, disc_pf, viscosity=mu, blob_ratio=0.45, formulation="point-force"
    )
    res_pf = plan_pf.evaluate((0.0, 0.0, 0.0), _rotation_y(0.4))
    assert bool(res_pf.is_spd)
    assert float(res_pf.symmetry_defect) < 1.0e-12

    # Multi-RHS Faxen background load in quadratic Poiseuille flow matches analytic Faxen theorem
    u_max = 1.8
    r_pipe = 2.5

    def _poiseuille(point: Array) -> Array:
        zero = jnp.zeros((), dtype=point.dtype)
        uz = jnp.asarray(u_max, dtype=point.dtype) * (
            jnp.asarray(1.0, dtype=point.dtype)
            - (point[0] * point[0] + point[1] * point[1])
            / jnp.asarray(r_pipe * r_pipe, dtype=point.dtype)
        )
        return jnp.stack((zero, zero, uz))

    disc_fax = geom.SurfaceQuadraturePlan(
        0.35, mode="separated-quadrature", quadrature_refinement=3, chunk_size=32
    ).prepare(sphere)
    plan_fax = MRSHydrodynamicResistancePlan(
        sphere, disc_fax, viscosity=mu, blob_ratio=0.2
    )
    res_bg = plan_fax.evaluate(
        (0.0, 0.0, 0.0), jnp.eye(3, dtype=jnp.float64), background_velocity_fn=_poiseuille
    )
    assert res_bg.linear_result is not None
    expected_fz = (
        exact_f * u_max * (1.0 - (2.0 * radius * radius) / (3.0 * r_pipe * r_pipe))
    )
    assert (
        abs(float(res_bg.background_wrench_6[2]) - expected_fz) / abs(expected_fz) < 0.03
    )
    np.testing.assert_allclose(
        np.asarray(res_bg.background_wrench_6[:2]), 0.0, atol=5.0e-2
    )
    np.testing.assert_allclose(
        np.asarray(res_bg.background_wrench_6[3:]), 0.0, atol=5.0e-2
    )


@pytest.mark.strict_jax
def test_mrs_plane_wall_blake_and_circular_tube_bohlin_enhancement() -> None:
    mu = 1.0
    a = 0.5
    sphere = geom.Capsule((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, a).compile()
    disc = geom.SurfaceQuadraturePlan(
        0.22, mode="separated-quadrature", quadrature_refinement=3, chunk_size=32
    ).prepare(sphere)

    # 1. Plane wall Blake enhancement at h / a = 2.0 (z = 1.0 above wall z = 0)
    h = 2.0 * a
    lam = a / h  # 0.5
    wall_plane = PlaneWallBlakeKernel3D(
        jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64),
        jnp.asarray([0.0, 0.0, 1.0], dtype=jnp.float64),
    )
    plan_free = MRSHydrodynamicResistancePlan(sphere, disc, viscosity=mu, blob_ratio=0.2)
    plan_wall = MRSHydrodynamicResistancePlan(
        sphere, disc, viscosity=mu, blob_ratio=0.2, wall=wall_plane, wall_refinement=1
    )
    plan_wall_cell = MRSHydrodynamicResistancePlan(
        sphere, disc, viscosity=mu, blob_ratio=0.2, wall=wall_plane, wall_refinement=2
    )

    res_free = plan_free.evaluate((0.0, 0.0, h), jnp.eye(3, dtype=jnp.float64))
    res_wall = plan_wall.evaluate((0.0, 0.0, h), jnp.eye(3, dtype=jnp.float64))
    res_wall_cell = plan_wall_cell.evaluate((0.0, 0.0, h), jnp.eye(3, dtype=jnp.float64))
    assert bool(res_wall.is_spd) and bool(res_wall.admissibility.globally_eligible)
    assert bool(res_wall_cell.is_spd) and bool(
        res_wall_cell.admissibility.globally_eligible
    )

    # Faxen (parallel) & Brenner (normal) asymptotic drag enhancement factors at h/a = 2
    faxen_par = 1.0 / (1.0 - (9.0 / 16.0) * lam + (1.0 / 8.0) * (lam**3))
    brenner_perp = 1.0 / (1.0 - (9.0 / 8.0) * lam + (1.0 / 2.0) * (lam**3))
    ratio_par = float(res_wall.resistance_6x6[0, 0] / res_free.resistance_6x6[0, 0])
    ratio_perp = float(res_wall.resistance_6x6[2, 2] / res_free.resistance_6x6[2, 2])
    assert ratio_par > 1.25
    assert ratio_perp > ratio_par
    assert abs(ratio_par - faxen_par) / faxen_par < 0.08
    assert abs(ratio_perp - brenner_perp) / brenner_perp < 0.12
    # wall_refinement=2 cell-integrated image agrees closely with single-point at h/a = 2
    np.testing.assert_allclose(
        np.asarray(res_wall_cell.resistance_6x6),
        np.asarray(res_wall.resistance_6x6),
        rtol=0.05,
        atol=1.0e-2,
    )

    # 2. Circular tube centerline sphere matches Bohlin (1960) axial drag enhancement
    r_tube = 2.5  # lam = a / r_tube = 0.2
    lam_tube = a / r_tube
    table, _ = generate_unit_tube_stokes_table(
        rho_knots=np.linspace(0.0, 0.6, 6, dtype=np.float64),
        dphi_knots=np.linspace(0.0, math.pi, 7, dtype=np.float64),
        dz_knots=np.linspace(0.0, 2.0, 8, dtype=np.float64),
        n_max=8,
        n_k=24,
        verify=False,
    )
    tube_wall = CircularTubeStokesWall3D(
        jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64),
        jnp.asarray([0.0, 0.0, 1.0], dtype=jnp.float64),
        r_tube,
        table=table,
    )
    plan_tube = MRSHydrodynamicResistancePlan(
        sphere, disc, viscosity=mu, blob_ratio=0.2, wall=tube_wall
    )
    res_tube = plan_tube.evaluate((0.0, 0.0, 0.0), jnp.eye(3, dtype=jnp.float64))
    assert bool(res_tube.is_spd) and bool(res_tube.admissibility.globally_eligible)

    bohlin = 1.0 / (
        1.0 - 2.10443 * lam_tube + 2.08877 * (lam_tube**3) - 0.94813 * (lam_tube**5)
    )
    ratio_axial = float(res_tube.resistance_6x6[2, 2] / res_free.resistance_6x6[2, 2])
    assert ratio_axial > 1.4
    assert abs(ratio_axial - bohlin) / bohlin < 0.06


@pytest.mark.strict_jax
def test_mrs_helical_screw_chiral_thrust_and_wavenumber_gradient() -> None:
    screw = geom.HelicalScrew(
        radius=0.22,
        length=0.9,
        normalized_wavenumber=1.2,
        modulation=0.28,
        starts=3,
        feature_id="hydro_screw",
    ).compile()
    disc = geom.SurfaceQuadraturePlan(
        0.22, mode="separated-quadrature", quadrature_refinement=2, chunk_size=32
    ).prepare(screw)
    plan = MRSHydrodynamicResistancePlan(screw, disc, viscosity=1.0, blob_ratio=0.25)

    res = plan.evaluate((0.0, 0.0, 0.0), jnp.eye(3, dtype=jnp.float64))
    assert bool(res.is_spd)
    r_mat = np.asarray(res.resistance_6x6)
    # Nonzero chiral coupling R_TR[0, 3] produces axial swimming speed under pure axial torque
    assert abs(r_mat[0, 3]) > 1.0e-3
    pure_axial_torque = np.asarray([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    twist = np.linalg.solve(r_mat, pure_axial_torque)
    assert abs(float(twist[0])) > 1.0e-3

    # Exact AD shape gradient d(R_TR[0, 3]) / d(nu) vs central finite differences
    nu_id = geom.ParameterId("hydro_screw", "normalized_wavenumber")

    def _chiral_entry(nu_val: Array) -> Array:
        live = screw.with_parameters({nu_id: nu_val})
        return plan.evaluate(
            (0.0, 0.0, 0.0), jnp.eye(3, dtype=jnp.float64), geometry=live
        ).resistance_6x6[0, 3]

    nu0 = jnp.asarray(1.2, dtype=jnp.float64)
    grad_nu = float(jax.grad(_chiral_entry)(nu0))
    eps_fd = 1.0e-5
    fd_nu = float(
        _chiral_entry(jnp.asarray(1.2 + eps_fd, dtype=jnp.float64))
        - _chiral_entry(jnp.asarray(1.2 - eps_fd, dtype=jnp.float64))
    ) / (2.0 * eps_fd)
    assert abs(grad_nu - fd_nu) / max(abs(fd_nu), 1.0e-8) < 1.0e-5


@pytest.mark.strict_jax
def test_rft_and_sbt_helical_filament_chiral_coupling_and_drag_pullback() -> None:
    mu = 1.1
    helix_rh = geom.HelicalFilament(
        helix_radius=0.2, pitch=0.6, turns=2.5, wire_radius=0.02, handedness=1
    )
    helix_lh = geom.HelicalFilament(
        helix_radius=0.2, pitch=0.6, turns=2.5, wire_radius=0.02, handedness=-1
    )

    rft_rh = ResistiveForceTheoryPlan.from_helical_filament(helix_rh, mu, num_samples=96)
    rft_lh = ResistiveForceTheoryPlan.from_helical_filament(helix_lh, mu, num_samples=96)
    res_rh = rft_rh.evaluate((0.0, 0.0, 0.0), jnp.eye(3, dtype=jnp.float64))
    res_lh = rft_lh.evaluate((0.0, 0.0, 0.0), jnp.eye(3, dtype=jnp.float64))
    assert bool(res_rh.is_spd) and bool(res_lh.is_spd)
    assert float(res_rh.symmetry_defect) < 1.0e-13

    # Opposite handedness flips sign of axial chiral coupling R_TR[2, 5]
    c_rh = float(res_rh.resistance_6x6[2, 5])
    c_lh = float(res_lh.resistance_6x6[2, 5])
    assert abs(c_rh) > 1.0e-2
    assert c_rh < 0.0 and c_lh > 0.0
    np.testing.assert_allclose(c_rh, -c_lh, rtol=1.0e-12)

    # Distributed drag density pullback for flexible Cosserat rods reproduces R @ U exactly
    twist = jnp.asarray([0.3, -0.2, 0.5, -0.4, 0.1, 0.8], dtype=jnp.float64)
    pts = rft_rh.centerline_points_body
    tans = rft_rh.centerline_tangents_body
    wts = rft_rh.ds_weights
    modes = rigid_velocity_modes(pts, (0.0, 0.0, 0.0))
    vel_rigid = (modes @ twist).reshape((-1, 3))
    f_drag = rft_rh.distributed_drag_density(pts, tans, vel_rigid)
    # Dissipative: integral v . f_drag ds < 0
    power = float(jnp.sum(wts * jnp.sum(vel_rigid * f_drag, axis=-1)))
    assert power < 0.0
    # Pullback -integral M^T f_drag ds == R @ U
    pulled_wrench = -(modes.reshape((-1, 3, 6)) * wts[:, None, None]).reshape(
        (-1, 6)
    ).T @ (f_drag.reshape((-1,)))
    np.testing.assert_allclose(
        np.asarray(pulled_wrench),
        np.asarray(res_rh.resistance_6x6 @ twist),
        rtol=1.0e-13,
        atol=1.0e-13,
    )
    # Zero drag when filament moves at background velocity
    f_zero = rft_rh.distributed_drag_density(
        pts, tans, vel_rigid, background_velocities=vel_rigid
    )
    np.testing.assert_allclose(np.asarray(f_zero), 0.0, atol=1.0e-14)

    # SlenderBodyTheoryPlan: nonlocal hydrodynamic interaction on same helix
    sbt_rh = SlenderBodyTheoryPlan.from_helical_filament(helix_rh, mu, num_samples=48)
    u_const = jnp.asarray([0.4, -0.2, 0.7], dtype=jnp.float64)
    res_sbt = sbt_rh.evaluate(
        (0.1, -0.2, 0.3),
        _rotation_y(0.3),
        background_velocity_fn=lambda _x: u_const,
    )
    assert bool(res_sbt.is_spd)
    assert float(res_sbt.symmetry_defect) < 1.0e-12
    assert res_sbt.linear_result is not None and bool(
        jnp.all(res_sbt.linear_result.successful)
    )
    # Uniform background flow satisfies exact force-free equilibrium W_bg == R @ [u_const, 0]
    expected_bg = res_sbt.resistance_6x6 @ jnp.concatenate(
        (u_const, jnp.zeros((3,), dtype=jnp.float64))
    )
    np.testing.assert_allclose(
        np.asarray(res_sbt.background_wrench_6),
        np.asarray(expected_bg),
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    # SBT captures non-local turn-to-turn hydrodynamic shielding (Rodenborn et al. 2013):
    # axial drag and chiral coupling are reduced relative to local RFT and match 3D MRS
    res_sbt_id = sbt_rh.evaluate((0.0, 0.0, 0.0), jnp.eye(3, dtype=jnp.float64))
    r_sbt_zz = float(res_sbt_id.resistance_6x6[2, 2])
    r_sbt_tr = float(res_sbt_id.resistance_6x6[2, 5])
    assert r_sbt_tr < 0.0
    assert r_sbt_zz < float(res_rh.resistance_6x6[2, 2])
    assert abs(r_sbt_tr) < abs(c_rh)

    helix_compiled = helix_rh.compile()
    helix_disc = geom.SurfaceQuadraturePlan(
        0.08, mode="separated-quadrature", quadrature_refinement=2, chunk_size=32
    ).prepare(helix_compiled)
    mrs_helix = MRSHydrodynamicResistancePlan(
        helix_compiled, helix_disc, viscosity=mu, blob_ratio=0.25
    )
    res_mrs = mrs_helix.evaluate((0.0, 0.0, 0.0), jnp.eye(3, dtype=jnp.float64))
    r_mrs_zz = float(res_mrs.resistance_6x6[2, 2])
    r_mrs_tr = float(res_mrs.resistance_6x6[2, 5])
    assert abs(r_sbt_zz - r_mrs_zz) / r_mrs_zz < 0.12
    assert abs(r_sbt_tr - r_mrs_tr) / abs(r_mrs_tr) < 0.15


@pytest.mark.strict_jax
def test_cdl_bem_hydrodynamic_resistance_exterior_concentric_and_multibody() -> None:
    mu = 1.3
    a = 0.8
    exact_f = 6.0 * math.pi * mu * a
    exact_t = 8.0 * math.pi * mu * (a**3)
    policy = StokesCDLPolicy3D(regular_order=3, singular_order=3, max_total_faces=320)

    # 1. Exterior sphere matches analytical drag & torque (both DenseLU and GMRES)
    sphere = _icosphere_region(a, 1, feature_id="cdl_ext_sphere")
    op_ext = prepare_stokes_cdl_dp0_3d([sphere], viscosity=mu, policy=policy)
    plan_lu = CDLBEMHydrodynamicResistancePlan(op_ext)
    u_const = jnp.asarray([0.5, -0.3, 0.2], dtype=jnp.float64)
    res_ext = plan_lu.evaluate(
        (0.2, 0.0, -0.1), _rotation_y(0.5), background_velocity_fn=lambda _x: u_const
    )
    assert bool(res_ext.is_spd) and bool(res_ext.admissibility.globally_eligible)
    assert res_ext.linear_result is not None
    assert abs(float(res_ext.resistance_6x6[0, 0]) - exact_f) / exact_f < 0.08
    assert abs(float(res_ext.resistance_6x6[5, 5]) - exact_t) / exact_t < 0.16
    expected_bg = res_ext.resistance_6x6 @ jnp.concatenate(
        (u_const, jnp.zeros((3,), dtype=jnp.float64))
    )
    np.testing.assert_allclose(
        np.asarray(res_ext.background_wrench_6),
        np.asarray(expected_bg),
        rtol=1.0e-11,
        atol=1.0e-11,
    )

    plan_gmres = CDLBEMHydrodynamicResistancePlan(
        op_ext,
        linear=LinearSolvePolicy(
            GMRES(),
            differentiation=DifferentiationPolicy("mathematical"),
            failure=FailurePolicy("status"),
        ),
    )
    res_gmres = plan_gmres.evaluate((0.0, 0.0, 0.0), jnp.eye(3, dtype=jnp.float64))
    np.testing.assert_allclose(
        np.asarray(res_gmres.resistance_6x6),
        np.asarray(
            plan_lu.evaluate(
                (0.0, 0.0, 0.0), jnp.eye(3, dtype=jnp.float64)
            ).resistance_6x6
        ),
        rtol=1.0e-5,
        atol=1.0e-5,
    )

    # 2. Concentric confinement inside spherical cavity exceeds free-space drag
    lam_conf = 0.35
    r_cav = a / lam_conf
    cavity = _icosphere_region(r_cav, 1, feature_id="cdl_cavity")
    op_conf = prepare_stokes_cdl_dp0_3d(
        [sphere], cavity_region=cavity, viscosity=mu, policy=policy
    )
    plan_conf = CDLBEMHydrodynamicResistancePlan(op_conf)
    res_conf = plan_conf.evaluate((0.0, 0.0, 0.0), jnp.eye(3, dtype=jnp.float64))
    assert bool(res_conf.is_spd)
    drag_ratio = float(res_conf.resistance_6x6[0, 0] / res_ext.resistance_6x6[0, 0])
    brenner_exact = _brenner_concentric_sphere_factor(lam_conf)
    assert drag_ratio > 2.0
    assert abs(drag_ratio - brenner_exact) / brenner_exact < 0.12

    # 3. Two-body system returns (12, 12) SPD grand resistance with cross-body coupling
    s1 = _icosphere_region(0.4, 1, center=(-1.0, 0.0, 0.0), feature_id="cdl_b1")
    s2 = _icosphere_region(0.4, 1, center=(1.0, 0.0, 0.0), feature_id="cdl_b2")
    op_two = prepare_stokes_cdl_dp0_3d([s1, s2], viscosity=mu, policy=policy)
    plan_two = CDLBEMHydrodynamicResistancePlan(op_two)
    res_two = plan_two.evaluate((0.0, 0.0, 0.0), jnp.eye(3, dtype=jnp.float64))
    assert res_two.resistance_6x6.shape == (12, 12)
    assert res_two.background_wrench_6.shape == (12,)
    assert res_two.reference_center.shape == (2, 3)
    assert bool(res_two.is_spd)
    # Cross-body hydrodynamic dragging coupling R_12[0, 0] is negative and symmetric
    assert float(res_two.resistance_6x6[0, 6]) < -0.5


@pytest.mark.strict_jax
def test_lubricated_hydrodynamic_plan_gcb_scaling_spd_and_double_count_refusal() -> None:
    mu = 1.5
    a = 0.4
    base = AnalyticalStokesResistancePlan("sphere", viscosity=mu, radius=a)
    wall = PlaneWallBlakeKernel3D(
        jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64),
        jnp.asarray([0.0, 0.0, 1.0], dtype=jnp.float64),
    )

    lub = LubricatedHydrodynamicResistancePlan(
        base,
        wall,
        effective_radius_m=a,
        viscosity=mu,
        cutoff_gap_m=0.2 * a,
        minimum_gap_m=1.0e-4 * a,
        blend_width_m=0.05 * a,
    )
    assert lub.includes_lubrication is True

    # Double-counting guard refuses wrapping an already-lubricated plan
    with pytest.raises(ValueError, match="already includes lubrication"):
        LubricatedHydrodynamicResistancePlan(
            lub,
            wall,
            effective_radius_m=a,
            viscosity=mu,
            cutoff_gap_m=0.2 * a,
            minimum_gap_m=1.0e-4 * a,
            blend_width_m=0.05 * a,
        )

    # 1. Outside cutoff gap: lubrication contribution vanishes identically
    pos_far = jnp.asarray([0.0, 0.0, a + 0.5 * a], dtype=jnp.float64)
    res_far = lub.evaluate(pos_far, jnp.eye(3, dtype=jnp.float64))
    res_base = base.evaluate(pos_far, jnp.eye(3, dtype=jnp.float64))
    np.testing.assert_allclose(
        np.asarray(res_far.resistance_6x6),
        np.asarray(res_base.resistance_6x6),
        atol=1.0e-14,
    )
    ev_far = lub.lubrication_evidence(pos_far)
    assert float(ev_far.wall_normal_lubrication_coef) == 0.0
    assert abs(float(ev_far.min_gap_m) - 0.5 * a) < 1.0e-14

    # 2. Inside full-weight lubrication zone (delta <= cutoff - blend = 0.15 a):
    #    exact Goldman-Cox-Brenner 1/delta and ln(a/delta) scaling + strict 6x6 SPD
    for gap_ratio in (0.02, 0.005):
        delta = gap_ratio * a
        pos_near = jnp.asarray([0.3, -0.2, a + delta], dtype=jnp.float64)
        res_near = lub.evaluate(pos_near, jnp.eye(3, dtype=jnp.float64))
        ev_near = lub.lubrication_evidence(pos_near)

        assert bool(res_near.is_spd)
        assert bool(res_near.admissibility.globally_eligible)
        assert float(res_near.symmetry_defect) < 1.0e-14
        assert abs(float(ev_near.min_gap_m) - delta) < 1.0e-14

        r_add = np.asarray(res_near.resistance_6x6 - res_base.resistance_6x6)
        expected_nn = 6.0 * math.pi * mu * (a**2) / delta
        log_val = math.log(a / delta)
        expected_tt = 6.0 * math.pi * mu * a * (8.0 / 15.0) * log_val
        expected_tr = 6.0 * math.pi * mu * (a**2) * (2.0 / 15.0) * log_val
        expected_rr = 8.0 * math.pi * mu * (a**3) * (2.0 / 5.0) * log_val

        assert (
            abs(float(ev_near.wall_normal_lubrication_coef) - expected_nn) / expected_nn
            < 1.0e-13
        )
        np.testing.assert_allclose(r_add[2, 2], expected_nn, rtol=1.0e-13)
        np.testing.assert_allclose(r_add[0, 0], expected_tt, rtol=1.0e-13)
        np.testing.assert_allclose(r_add[1, 1], expected_tt, rtol=1.0e-13)
        np.testing.assert_allclose(r_add[3, 3], expected_rr, rtol=1.0e-13)
        np.testing.assert_allclose(r_add[4, 4], expected_rr, rtol=1.0e-13)
        np.testing.assert_allclose(r_add[5, 5], 0.0, atol=1.0e-14)
        # Off-diagonal rolling block: R_TR[x, omega_y] = -c_tr, R_TR[y, omega_x] = +c_tr
        np.testing.assert_allclose(r_add[0, 4], -expected_tr, rtol=1.0e-13)
        np.testing.assert_allclose(r_add[4, 0], -expected_tr, rtol=1.0e-13)
        np.testing.assert_allclose(r_add[1, 3], expected_tr, rtol=1.0e-13)
        np.testing.assert_allclose(r_add[3, 1], expected_tr, rtol=1.0e-13)

        # Pure lubrication rolling ratio: a * omega_y / v_x = a * c_tr / c_rr = 1/4!
        assert abs(a * expected_tr / expected_rr - 0.25) < 1.0e-14

    # 3. VesselLumen curved/straight tube wall support
    lumen = geom.VesselLumen("straight-cylinder", radius=2.0, axis=(0.0, 0.0, 1.0))
    lub_tube = LubricatedHydrodynamicResistancePlan(
        base,
        lumen,
        effective_radius_m=a,
        viscosity=mu,
        cutoff_gap_m=0.2 * a,
        minimum_gap_m=1.0e-4 * a,
        blend_width_m=0.05 * a,
    )
    delta_t = 0.01 * a
    pos_tube = jnp.asarray([2.0 - a - delta_t, 0.0, 0.5], dtype=jnp.float64)
    res_tube = lub_tube.evaluate(pos_tube, jnp.eye(3, dtype=jnp.float64))
    ev_tube = lub_tube.lubrication_evidence(pos_tube)
    assert bool(res_tube.is_spd) and bool(res_tube.admissibility.globally_eligible)
    assert abs(float(ev_tube.min_gap_m) - delta_t) < 1.0e-12
    # Wall normal points inward (-x), so normal squeeze enhances R_TT[0, 0]
    assert float(res_tube.resistance_6x6[0, 0]) > float(res_tube.resistance_6x6[2, 2])


@pytest.mark.strict_jax
def test_analytical_sphere_admissibility_margin_grad_finite_and_spheroid_taylor_c1() -> (
    None
):
    pos = jnp.zeros((3,), dtype=jnp.float64)
    ori = jnp.eye(3, dtype=jnp.float64)
    mu = 1.0e-3

    # C3: exact symmetric resistance matrix must not yield sqrt(0) NaN gradient
    def _margin_of_radius(r_val: jax.Array) -> jax.Array:
        plan = AnalyticalStokesResistancePlan("sphere", viscosity=mu, radius=r_val)
        return plan.evaluate(pos, ori).admissibility.margin

    r0 = jnp.asarray(10.0e-6, dtype=jnp.float64)
    g_margin = jax.grad(_margin_of_radius)(r0)
    assert bool(jnp.isfinite(g_margin))
    # At r = 10 um, min eigenvalue is 8*pi*mu*r^3 -> d/dr = 24*pi*mu*r^2
    expected_g = 24.0 * math.pi * mu * (10.0e-6**2)
    np.testing.assert_allclose(float(g_margin), expected_g, rtol=1.0e-12)

    # C4: C^1 smooth jax.grad continuity across |a - b| / max(a, b) = 1e-4
    b0 = 1.0

    def _spheroid_diag(a_val: jax.Array) -> jax.Array:
        plan = AnalyticalStokesResistancePlan(
            "spheroid",
            viscosity=1.0,
            semi_axis_parallel=a_val,
            semi_axis_perpendicular=b0,
            symmetry_axis_body=(0.0, 0.0, 1.0),
        )
        res = plan.evaluate(pos, ori).resistance_6x6
        return jnp.asarray([res[2, 2], res[0, 0], res[5, 5], res[3, 3]])

    jac_fn = jax.jacfwd(_spheroid_diag)
    for sign in (1.0, -1.0):
        a_inside = jnp.asarray(b0 * (1.0 + sign * 0.99e-4), dtype=jnp.float64)
        a_outside = jnp.asarray(b0 * (1.0 + sign * 1.01e-4), dtype=jnp.float64)
        val_in = np.asarray(_spheroid_diag(a_inside))
        val_out = np.asarray(_spheroid_diag(a_outside))
        grad_in = np.asarray(jac_fn(a_inside))
        grad_out = np.asarray(jac_fn(a_outside))
        np.testing.assert_allclose(val_in, val_out, rtol=1.0e-5, atol=1.0e-8)
        np.testing.assert_allclose(grad_in, grad_out, rtol=2.0e-4, atol=1.0e-6)


@pytest.mark.strict_jax
def test_rft_zero_tangent_row_and_mrs_cdl_contracts() -> None:
    # H2: zero tangent row in RFT distributed_drag_density stays finite with finite grad
    pts = jnp.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=jnp.float64)
    tans_init = jnp.asarray([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=jnp.float64)
    rft = ResistiveForceTheoryPlan(
        1.0, 2.0, pts, tans_init, jnp.asarray([0.5, 0.5], dtype=jnp.float64)
    )
    tans_zero_row = jnp.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=jnp.float64)
    vels = jnp.asarray([[1.0, -0.5, 0.25], [0.3, 0.4, -0.2]], dtype=jnp.float64)
    drag = rft.distributed_drag_density(pts, tans_zero_row, vels)
    assert bool(jnp.all(jnp.isfinite(drag)))
    g_tan = jax.grad(lambda t: jnp.sum(rft.distributed_drag_density(pts, t, vels) ** 2))(
        tans_zero_row
    )
    assert bool(jnp.all(jnp.isfinite(g_tan)))

    # M1: MRSHydrodynamicResistancePlan refuses unsupported wall_refinement values
    sphere = geom.Capsule(
        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, 0.5, feature_id="mrs_ref_test"
    ).compile()
    disc = geom.SurfaceQuadraturePlan(
        0.3, mode="separated-quadrature", quadrature_refinement=2, chunk_size=32
    ).prepare(sphere)
    with pytest.raises(ValueError, match="wall_refinement"):
        MRSHydrodynamicResistancePlan(sphere, disc, viscosity=1.0, wall_refinement=8)

    # M2 & C9: cavity-confined CDL-BEM refuses shifted pose and lubrication double-wrap
    inner = _icosphere_region(0.35, 1, feature_id="cdl_m2_in")
    outer = _icosphere_region(1.0, 1, feature_id="cdl_m2_out")
    op_conf = prepare_stokes_cdl_dp0_3d(
        [inner],
        cavity_region=outer,
        viscosity=1.0,
        policy=StokesCDLPolicy3D(regular_order=3, singular_order=3, max_total_faces=256),
    )
    plan_conf = CDLBEMHydrodynamicResistancePlan(op_conf)
    with pytest.raises(ValueError, match="fixed to its prepared mesh configuration"):
        plan_conf.evaluate((0.1, 0.0, 0.0), jnp.eye(3, dtype=jnp.float64))
    with pytest.raises(ValueError, match="fixed to its prepared mesh configuration"):
        plan_conf.evaluate((0.0, 0.0, 0.0), _rotation_y(0.3))
    res_jit_bad = jax.jit(
        lambda p: plan_conf.evaluate(p, jnp.eye(3, dtype=jnp.float64)).admissibility
    )(jnp.asarray([0.1, 0.0, 0.0], dtype=jnp.float64))
    assert not bool(res_jit_bad.globally_eligible)

    plane_wall = PlaneWallBlakeKernel3D(
        jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64),
        jnp.asarray([0.0, 0.0, 1.0], dtype=jnp.float64),
    )
    with pytest.raises(ValueError, match="cavity-confined"):
        LubricatedHydrodynamicResistancePlan(
            plan_conf,
            plane_wall,
            effective_radius_m=0.35,
            viscosity=1.0,
            cutoff_gap_m=0.1,
            minimum_gap_m=1.0e-4,
            blend_width_m=0.02,
        )


@pytest.mark.strict_jax
def test_lubricated_confined_mrs_overlap_blending_and_tube_centerline_symmetry() -> None:
    mu = 1.0
    a = 0.4
    sphere = geom.Capsule(
        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, a, feature_id="lub_mrs_sphere"
    ).compile()
    disc = geom.SurfaceQuadraturePlan(
        0.24, mode="separated-quadrature", quadrature_refinement=2, chunk_size=32
    ).prepare(sphere)
    plane_wall = PlaneWallBlakeKernel3D(
        jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64),
        jnp.asarray([0.0, 0.0, 1.0], dtype=jnp.float64),
    )
    mrs_conf = MRSHydrodynamicResistancePlan(
        sphere, disc, viscosity=mu, wall=plane_wall, wall_refinement=2
    )
    lub_conf = LubricatedHydrodynamicResistancePlan(
        mrs_conf,
        plane_wall,
        effective_radius_m=a,
        viscosity=mu,
        cutoff_gap_m=0.3 * a,
        minimum_gap_m=1.0e-4 * a,
        blend_width_m=0.1 * a,
    )

    # C9: At h / a = 0.1 (full lubrication blend), Brenner exact is ~11.43 * R_0;
    # Brady-Bossis overlap blending avoids +52% double counting and stays SPD.
    r0_stokes = 6.0 * math.pi * mu * a
    pos_01 = jnp.asarray([0.0, 0.0, a + 0.1 * a], dtype=jnp.float64)
    res_01 = lub_conf.evaluate(pos_01, jnp.eye(3, dtype=jnp.float64))
    assert bool(res_01.is_spd) and bool(res_01.admissibility.globally_eligible)
    ratio_nn = float(res_01.resistance_6x6[2, 2]) / r0_stokes
    assert 10.0 < ratio_nn < 12.5

    # Mid-blend point stays strictly SPD
    pos_mid = jnp.asarray([0.0, 0.0, a + 0.25 * a], dtype=jnp.float64)
    res_mid = lub_conf.evaluate(pos_mid, jnp.eye(3, dtype=jnp.float64))
    assert bool(res_mid.is_spd) and bool(res_mid.admissibility.globally_eligible)

    # M3: CircularTubeStokesWall3D centered on axis (rho == 0) is axisymmetric and smooth
    rho_knots = np.linspace(0.0, 0.84, 6, dtype=np.float64)
    dphi_knots = np.linspace(0.0, math.pi, 7, dtype=np.float64)
    dz_knots = np.linspace(0.0, 2.0, 7, dtype=np.float64)
    from phydrax.operators.integral.layer_potential._confined_stokes3d import (
        CircularTubeStokesWall3D,
        generate_unit_tube_stokes_table,
    )

    table, _ = generate_unit_tube_stokes_table(
        rho_knots=rho_knots,
        dphi_knots=dphi_knots,
        dz_knots=dz_knots,
        n_max=6,
        n_k=24,
        verify=False,
    )
    tube_wall = CircularTubeStokesWall3D(
        jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64),
        jnp.asarray([0.0, 0.0, 1.0], dtype=jnp.float64),
        0.6,
        table=table,
    )
    base_sph = AnalyticalStokesResistancePlan("sphere", viscosity=mu, radius=a)
    lub_tube = LubricatedHydrodynamicResistancePlan(
        base_sph,
        tube_wall,
        effective_radius_m=a,
        viscosity=mu,
        cutoff_gap_m=0.3,
        minimum_gap_m=1.0e-4,
        blend_width_m=0.05,
    )
    pos_axis = jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64)
    res_axis = lub_tube.evaluate(pos_axis, jnp.eye(3, dtype=jnp.float64))
    np.testing.assert_allclose(
        float(res_axis.resistance_6x6[0, 0]),
        float(res_axis.resistance_6x6[1, 1]),
        rtol=1.0e-14,
        atol=1.0e-14,
    )
    g_axis = jax.grad(
        lambda p: jnp.trace(
            lub_tube.evaluate(p, jnp.eye(3, dtype=jnp.float64)).resistance_6x6
        )
    )(pos_axis)
    assert bool(jnp.all(jnp.isfinite(g_axis)))
    np.testing.assert_allclose(np.asarray(g_axis), 0.0, atol=1.0e-14)
