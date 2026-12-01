#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Strict-JAX unit tests for XPBD tetrahedral FEM, discrete-shell cloth, and unified attachments."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax.applications.solid_mechanics._xpbd_deformables import (
    project_cloth_self_collisions,
    XPBD_SHELL_CLOTH_CAPABILITY_ID,
    XPBD_TETRAHEDRAL_CAPABILITY_ID,
    XPBDShellClothMaterial,
    XPBDShellClothPlan,
    XPBDTetConstitutiveKind,
    XPBDTetrahedralMaterial,
    XPBDTetrahedralPlan,
)
from phydrax.discretization.contact._element_filter import (
    DeformableElementFilterPlan,
    ElementExclusionRule,
)
from phydrax.discretization.fem._rigid_coupling import (
    DeformableAttachmentAnchorSpec,
    UnifiedAttachmentSideState,
    UnifiedDeformableAttachmentPlan,
)
from phydrax.discretization.particle._reduced_articulation import (
    PreparedReducedArticulation,
    ReducedArticulationPlan,
)


pytestmark = pytest.mark.strict_jax


def _single_right_tet(edge_length: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    verts = (
        np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        * edge_length
    )
    tets = np.array([[0, 1, 2, 3]], dtype=np.int32)
    return verts, tets


def _voxel_grid(
    nx: int, ny: int, nz: int, spacing: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    coords: list[tuple[float, float, float]] = []
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                coords.append((i * spacing, j * spacing, k * spacing))

    def vid(i: int, j: int, k: int) -> int:
        return (k * (ny + 1) + j) * (nx + 1) + i

    hexes: list[list[int]] = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                hexes.append(
                    [
                        vid(i, j, k),
                        vid(i + 1, j, k),
                        vid(i, j + 1, k),
                        vid(i + 1, j + 1, k),
                        vid(i, j, k + 1),
                        vid(i + 1, j, k + 1),
                        vid(i, j + 1, k + 1),
                        vid(i + 1, j + 1, k + 1),
                    ]
                )
    return np.asarray(coords, dtype=np.float64), np.asarray(hexes, dtype=np.int32)


def _cloth_grid(
    nx: int, ny: int, lx: float = 1.0, ly: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    coords: list[tuple[float, float, float]] = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            coords.append((lx * i / nx, ly * j / ny, 0.0))

    def vid(i: int, j: int) -> int:
        return j * (nx + 1) + i

    tris: list[list[int]] = []
    for j in range(ny):
        for i in range(nx):
            v00 = vid(i, j)
            v10 = vid(i + 1, j)
            v01 = vid(i, j + 1)
            v11 = vid(i + 1, j + 1)
            tris.append([v00, v10, v11])
            tris.append([v00, v11, v01])
    return np.asarray(coords, dtype=np.float64), np.asarray(tris, dtype=np.int32)


def _sample_articulation() -> tuple[
    jnp.ndarray, phx.discretization.PreparedRigidBodySet, PreparedReducedArticulation
]:
    body_ids = jnp.asarray([100, 101, 102], dtype=jnp.int64)
    particles = phx.discretization.ParticleSetPlan(
        body_ids,
        jnp.asarray([1.0, 2.0, 1.5], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    inertia = jnp.broadcast_to(
        jnp.diag(jnp.asarray([0.2, 0.3, 0.4], dtype=jnp.float64)), (3, 3, 3)
    )
    bodies = phx.discretization.RigidBodySetPlan(
        jnp.zeros((3,), dtype=jnp.int32),
        inertia,
        fixed_mask=jnp.asarray([True, False, False], dtype=jnp.bool_),
    ).prepare(particles)
    positions = jnp.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=jnp.float64
    )
    orientation = jnp.broadcast_to(
        jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64), (3, 4)
    )
    reference = bodies.kinematics(
        positions,
        jnp.zeros((3, 3), dtype=jnp.float64),
        orientation,
        jnp.zeros((3, 3), dtype=jnp.float64),
    )
    graph = phx.discretization.RigidJointGraphPlan(
        hinge=phx.discretization.HingeJointSetPlan(
            jnp.asarray([11, 12], dtype=jnp.int64),
            jnp.asarray([100, 101], dtype=jnp.int64),
            jnp.asarray([101, 102], dtype=jnp.int64),
            jnp.asarray([[0.5, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=jnp.float64),
            jnp.asarray([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=jnp.float64),
        )
    ).prepare(bodies, reference)
    plan = ReducedArticulationPlan(
        100,
        jnp.asarray([11, 12], dtype=jnp.int64),
        jnp.asarray([100, 101], dtype=jnp.int64),
        jnp.asarray([101, 102], dtype=jnp.int64),
    )
    return body_ids, bodies, plan.prepare(graph, reference)


def test_xpbd_capability_ids_are_truthful() -> None:
    assert "xpbd" in XPBD_TETRAHEDRAL_CAPABILITY_ID
    assert "xpbd" in XPBD_SHELL_CLOTH_CAPABILITY_ID
    assert "newmark" not in XPBD_TETRAHEDRAL_CAPABILITY_ID
    assert "newmark" not in XPBD_SHELL_CLOTH_CAPABILITY_ID


@pytest.mark.parametrize(
    ("constitutive", "edge_length"),
    [
        ("co-rotational-arap", 1.0),
        ("co-rotational-arap", 0.5),
        ("neo-hookean", 1.0),
        ("neo-hookean", 0.5),
    ],
    ids=[
        "corot-L1.0",
        "corot-L0.5",
        "neohookean-L1.0",
        "neohookean-L0.5",
    ],
)
def test_single_tet_uniaxial_tension_and_shear_vs_analytical(
    constitutive: XPBDTetConstitutiveKind,
    edge_length: float,
) -> None:
    """Verify exact small-strain uniaxial & shear equilibrium and rest-volume scaling."""
    verts, tets = _single_right_tet(edge_length)
    young = 2.0e4
    nu = 0.25
    mu = young / (2.0 * (1.0 + nu))
    lam = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    volume = (edge_length**3) / 6.0

    material = XPBDTetrahedralMaterial(
        young,
        nu,
        100.0,
        constitutive=constitutive,
        rayleigh_damping=0.005,
        linear_damping=25.0,
    )
    fixed = np.array([True, True, True, False], dtype=np.bool_)
    prepared = XPBDTetrahedralPlan(
        verts,
        tets,
        material,
        fixed_mask=fixed,
        substeps=8,
        solver_iterations=6,
        enable_stress_output=True,
    ).prepare()

    # 1. Constrained uniaxial tension along +z: exact u_z = F_z * L^2 / ((2*mu + lam) * V)
    target_strain = 5.0e-4
    f_z = (2.0 * mu + lam) * volume * target_strain / edge_length
    ext_f_tens = jnp.array(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, f_z]],
        dtype=jnp.float64,
    )
    state_t, ev_t = prepared.rollout(
        prepared.initial_state(), 0.01, 50, external_forces=ext_f_tens
    )
    u_z_expected = target_strain * edge_length
    u_z_actual = float(state_t.positions[3, 2] - verts[3, 2])
    assert bool(jnp.all(ev_t.finite))
    assert u_z_actual == pytest.approx(u_z_expected, rel=0.02)
    assert state_t.stress is not None
    sigma_zz_expected = (2.0 * mu + lam) * target_strain
    assert float(state_t.stress.stress[0, 2, 2]) == pytest.approx(
        sigma_zz_expected, rel=0.03
    )

    # 2. Simple shear along +x: exact u_x = F_x * L^2 / (mu * V)
    f_x = mu * volume * target_strain / edge_length
    ext_f_shear = jnp.array(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [f_x, 0.0, 0.0]],
        dtype=jnp.float64,
    )
    state_s, ev_s = prepared.rollout(
        prepared.initial_state(), 0.01, 50, external_forces=ext_f_shear
    )
    u_x_expected = target_strain * edge_length
    u_x_actual = float(state_s.positions[3, 0] - verts[3, 0])
    assert bool(jnp.all(ev_s.finite))
    assert u_x_actual == pytest.approx(u_x_expected, rel=0.02)
    assert state_s.stress is not None
    assert float(state_s.stress.stress[0, 0, 2]) == pytest.approx(
        mu * target_strain, rel=0.03
    )


@pytest.mark.parametrize(
    "constitutive", ["co-rotational-arap", "neo-hookean"], ids=["corot", "neohookean"]
)
def test_inverted_tet_det_minus_half_smooth_recovery_and_finite_ad(
    constitutive: XPBDTetConstitutiveKind,
) -> None:
    """Start at det(F) == -0.5; recover smoothly to det(F) > 0 with finite gradients."""
    verts, tets = _single_right_tet(1.0)
    material = XPBDTetrahedralMaterial(
        5.0e4,
        0.3,
        1000.0,
        constitutive=constitutive,
        rayleigh_damping=0.01,
        linear_damping=10.0,
    )
    fixed = np.array([True, True, True, False], dtype=np.bool_)
    prepared = XPBDTetrahedralPlan(
        verts,
        tets,
        material,
        fixed_mask=fixed,
        substeps=6,
        solver_iterations=6,
        velocity_averaging="linear-blend",
        enable_stress_output=True,
    ).prepare()

    # Inverted apex at z = -0.5 -> deformation gradient diag(1, 1, -0.5), det(F) = -0.5.
    inverted_pos = jnp.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -0.5]],
        dtype=jnp.float64,
    )
    init_state = prepared.initial_state(positions=inverted_pos)
    stress0 = prepared.evaluate_cauchy_stress(init_state.positions)
    assert float(stress0.jacobian_determinant[0]) == pytest.approx(-0.5, abs=1e-12)

    final_state, evidence = prepared.rollout(init_state, 0.01, 25)
    assert bool(jnp.all(evidence.finite))
    assert float(evidence.min_determinant[-1]) > 0.9
    assert int(evidence.inverted_element_count[-1]) == 0
    assert float(final_state.positions[3, 2]) > 0.9

    # Differentiate directly through recovery from det(F) == -0.5 -> strictly finite!
    def recovery_loss(z0: jnp.ndarray) -> jnp.ndarray:
        p0 = inverted_pos.at[3, 2].set(z0)
        st, _ = prepared.step(prepared.initial_state(positions=p0), 0.01)
        return jnp.sum((st.positions[3] - jnp.asarray(verts[3])) ** 2)

    grad_z0 = jax.grad(recovery_loss)(jnp.asarray(-0.5, dtype=jnp.float64))
    assert bool(jnp.isfinite(grad_z0))


@pytest.mark.parametrize(
    "constitutive", ["co-rotational-arap", "neo-hookean"], ids=["corot", "neohookean"]
)
def test_incompressible_limit_nu_half_rest_stability_and_volume_preservation(
    constitutive: XPBDTetConstitutiveKind,
) -> None:
    """Exact nu == 0.5 must be rest-stable, NaN-free, and preserve det(F) == 1."""
    verts, tets = _single_right_tet(1.0)
    material = XPBDTetrahedralMaterial(
        2.0e4, 0.5, 1000.0, constitutive=constitutive, linear_damping=15.0
    )
    fixed = np.array([True, False, False, False], dtype=np.bool_)
    prepared = XPBDTetrahedralPlan(
        verts,
        tets,
        material,
        fixed_mask=fixed,
        substeps=6,
        solver_iterations=10,
        enable_stress_output=True,
    ).prepare()

    # Exact rest-pose fixed point with zero drift even at nu == 0.5
    rest_state, rest_ev = prepared.step(prepared.initial_state(), 0.01)
    assert bool(rest_ev.finite)
    np.testing.assert_allclose(
        np.asarray(rest_state.positions), verts, rtol=1e-12, atol=1e-12
    )

    # Apply volume-changing initial stretch -> hard incompressibility restores det(F) ~ 1
    stretched = jnp.asarray(verts * np.array([1.25, 1.0, 1.0]), dtype=jnp.float64)
    state_out, ev_out = prepared.rollout(
        prepared.initial_state(positions=stretched), 0.005, 8
    )
    assert bool(jnp.all(ev_out.finite))
    assert state_out.stress is not None
    assert float(state_out.stress.jacobian_determinant[0]) == pytest.approx(1.0, abs=1e-3)


def test_voxel_hex_5tet_vs_6tet_parity_and_jacobi_overflow() -> None:
    """5-tet and 6-tet register-local hex voxels preserve volume and agree under load."""
    coords, hexes = _voxel_grid(2, 1, 1, spacing=0.5)
    fixed = coords[:, 0] <= 1.0e-12
    material = XPBDTetrahedralMaterial(
        5.0e4, 0.3, 1000.0, constitutive="co-rotational-arap", linear_damping=15.0
    )
    prep5 = XPBDTetrahedralPlan(
        coords,
        hexes,
        material,
        topology="voxel-hex-5tet",
        fixed_mask=fixed,
        substeps=4,
        solver_iterations=6,
    ).prepare()
    prep6 = XPBDTetrahedralPlan(
        coords,
        hexes,
        material,
        topology="voxel-hex-6tet",
        fixed_mask=fixed,
        substeps=4,
        solver_iterations=6,
    ).prepare()
    # Also exercise damped Jacobi overflow path (max_color_partitions=1 on 2 adjacent hexes)
    prep6_ov = XPBDTetrahedralPlan(
        coords,
        hexes,
        material,
        topology="voxel-hex-6tet",
        fixed_mask=fixed,
        substeps=4,
        solver_iterations=6,
        max_color_partitions=1,
    ).prepare()

    assert prep5.tet_count == 10
    assert prep6.tet_count == 12
    assert prep6_ov.overflow_count >= 1
    expected_vol = 2.0 * (0.5**3)
    assert float(jnp.sum(prep5.rest_volume)) == pytest.approx(expected_vol, rel=1e-12)
    assert float(jnp.sum(prep6.rest_volume)) == pytest.approx(expected_vol, rel=1e-12)

    # Pure uniaxial tensile force on right face (x == 1.0)
    right_mask = coords[:, 0] >= 1.0 - 1.0e-12
    ext_f = np.zeros_like(coords)
    ext_f[right_mask, 0] = 200.0 / float(np.count_nonzero(right_mask))
    ext_f_jnp = jnp.asarray(ext_f, dtype=jnp.float64)

    st5, ev5 = prep5.rollout(prep5.initial_state(), 0.005, 30, external_forces=ext_f_jnp)
    st6, ev6 = prep6.rollout(prep6.initial_state(), 0.005, 30, external_forces=ext_f_jnp)
    st6_ov, ev6_ov = prep6_ov.rollout(
        prep6_ov.initial_state(), 0.005, 30, external_forces=ext_f_jnp
    )
    assert bool(jnp.all(ev5.finite))
    assert bool(jnp.all(ev6.finite))
    assert bool(jnp.all(ev6_ov.finite))

    dx5 = float(jnp.mean(st5.positions[right_mask, 0] - coords[right_mask, 0]))
    dx6 = float(jnp.mean(st6.positions[right_mask, 0] - coords[right_mask, 0]))
    dx6_ov = float(jnp.mean(st6_ov.positions[right_mask, 0] - coords[right_mask, 0]))
    assert dx5 > 0.0 and dx6 > 0.0
    assert dx5 == pytest.approx(dx6, rel=0.05)
    assert dx6_ov == pytest.approx(dx6, rel=0.05)


def test_cloth_anisotropic_warp_vs_weft_stretch_ratio() -> None:
    """Orthotropic cloth with E_warp / E_weft == 10 stretches 10x more along weft."""
    coords, tris = _cloth_grid(2, 2, lx=1.0, ly=1.0)
    e_warp = 1.0e5
    e_weft = 1.0e4
    thickness = 0.01
    mat = XPBDShellClothMaterial.anisotropic(
        e_warp,
        e_weft,
        5.0e3,
        0.0,
        thickness=thickness,
        density=100.0,
        bending_modulus=0.0,
        in_plane_damping=5.0,
        linear_damping=20.0,
    )

    # Pull along warp (+x), left edge fixed
    fixed_x = coords[:, 0] <= 1.0e-12
    right_x = coords[:, 0] >= 1.0 - 1.0e-12
    prep_x = XPBDShellClothPlan(
        coords,
        tris,
        mat,
        fixed_mask=fixed_x,
        warp_direction=np.array([1.0, 0.0, 0.0], dtype=np.float64),
        substeps=8,
        solver_iterations=8,
    ).prepare()
    # Distribute uniform traction F_total = 10 N with trapezoidal edge weights (1/4, 1/2, 1/4)
    f_x = np.zeros_like(coords)
    right_ids = np.flatnonzero(right_x)
    edge_wts = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    f_x[right_ids, 0] = 10.0 * edge_wts
    st_x, ev_x = prep_x.rollout(
        prep_x.initial_state(), 0.01, 50, external_forces=jnp.asarray(f_x)
    )

    # Pull along weft (+y), bottom edge fixed
    fixed_y = coords[:, 1] <= 1.0e-12
    top_y = coords[:, 1] >= 1.0 - 1.0e-12
    prep_y = XPBDShellClothPlan(
        coords,
        tris,
        mat,
        fixed_mask=fixed_y,
        warp_direction=np.array([1.0, 0.0, 0.0], dtype=np.float64),
        substeps=8,
        solver_iterations=8,
    ).prepare()
    f_y = np.zeros_like(coords)
    top_ids = np.flatnonzero(top_y)
    f_y[top_ids, 1] = 10.0 * edge_wts
    st_y, ev_y = prep_y.rollout(
        prep_y.initial_state(), 0.01, 50, external_forces=jnp.asarray(f_y)
    )

    assert bool(jnp.all(ev_x.finite)) and bool(jnp.all(ev_y.finite))
    stretch_warp = float(jnp.mean(st_x.positions[right_ids, 0] - coords[right_ids, 0]))
    stretch_weft = float(jnp.mean(st_y.positions[top_ids, 1] - coords[top_ids, 1]))
    # Analytical uniform tension: dL = F / (E * h)
    assert stretch_warp == pytest.approx(10.0 / (e_warp * thickness), rel=0.03)
    assert stretch_weft == pytest.approx(10.0 / (e_weft * thickness), rel=0.03)
    assert (stretch_weft / stretch_warp) == pytest.approx(e_warp / e_weft, rel=0.03)


def test_cloth_velocity_damping_zero_momentum_and_angular_momentum_drift() -> None:
    """In-plane + hinge velocity damping dissipates energy with zero momentum drift."""
    coords, tris = _cloth_grid(2, 2, lx=1.0, ly=1.0)
    mat = XPBDShellClothMaterial.isotropic(
        2.0e4,
        0.25,
        thickness=0.01,
        density=400.0,
        in_plane_damping=8.0,
        bending_damping=6.0,
        linear_damping=0.0,
    )
    prepared = XPBDShellClothPlan(
        coords,
        tris,
        mat,
        fixed_mask=None,
        substeps=4,
        solver_iterations=6,
    ).prepare()

    masses, _ = prepared.nodal_masses()
    # Combine rigid translation + rigid rotation + in-plane breathing + out-of-plane flap
    com = jnp.sum(masses[:, None] * prepared.rest_positions, axis=0) / jnp.sum(masses)
    rel = prepared.rest_positions - com[None, :]
    v_rigid = jnp.asarray([0.4, -0.3, 0.2], dtype=jnp.float64)[None, :] + jnp.cross(
        jnp.broadcast_to(
            jnp.asarray([0.15, -0.25, 0.5], dtype=jnp.float64)[None, :], rel.shape
        ),
        rel,
    )
    rng = np.random.default_rng(7)
    v_internal = jnp.asarray(rng.normal(scale=0.35, size=coords.shape), dtype=jnp.float64)
    v0 = v_rigid + v_internal
    state0 = prepared.initial_state(velocities=v0)

    def linear_momentum(v: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(masses[:, None] * v, axis=0)

    def angular_momentum(p: jnp.ndarray, v: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(masses[:, None] * jnp.cross(p, v), axis=0)

    p_init = linear_momentum(state0.velocities)
    l_init = angular_momentum(state0.positions, state0.velocities)
    ke_init = float(0.5 * jnp.sum(masses * jnp.sum(state0.velocities**2, axis=-1)))

    # 1. Velocity-space in-plane + hinge damping conserves P and L to machine precision
    #    on unequal-valence meshes and leaves pure rigid-body motion strictly invariant.
    v_rigid_damped = prepared.apply_velocity_damping(state0.positions, v_rigid, 0.01)
    np.testing.assert_allclose(
        np.asarray(v_rigid_damped), np.asarray(v_rigid), atol=1e-12
    )
    v_damped = prepared.apply_velocity_damping(state0.positions, state0.velocities, 0.01)
    ke_damped = float(0.5 * jnp.sum(masses * jnp.sum(v_damped**2, axis=-1)))
    np.testing.assert_allclose(
        np.asarray(linear_momentum(v_damped)), np.asarray(p_init), atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(angular_momentum(state0.positions, v_damped)),
        np.asarray(l_init),
        atol=1e-12,
    )
    assert ke_damped < ke_init

    # 2. Full substepped XPBD rollout conserves P to machine precision, tightly bounds L,
    #    and dissipates internal vibrational kinetic energy.
    state_f, ev = prepared.rollout(state0, 0.004, 15)
    assert bool(jnp.all(ev.finite))
    p_final = linear_momentum(state_f.velocities)
    l_final = angular_momentum(state_f.positions, state_f.velocities)
    ke_final = float(0.5 * jnp.sum(masses * jnp.sum(state_f.velocities**2, axis=-1)))

    np.testing.assert_allclose(np.asarray(p_final), np.asarray(p_init), atol=1e-11)
    np.testing.assert_allclose(np.asarray(l_final), np.asarray(l_init), atol=5e-4)
    assert ke_final < ke_init


def test_cloth_non_manifold_t_junction_and_self_collision_ownership() -> None:
    """Handle non-manifold T-junction edges cleanly and project VT + EE self-collision."""
    # 3 triangles meeting along shared non-manifold seam edge (0, 1), plus 1 manifold extension.
    coords = np.array(
        [
            [0.0, 0.0, 0.0],  # 0 (seam start)
            [1.0, 0.0, 0.0],  # 1 (seam end)
            [0.5, 1.0, 0.0],  # 2 (wing +y)
            [0.5, -1.0, 0.0],  # 3 (wing -y)
            [0.5, 0.0, 1.0],  # 4 (vertical fin +z)
            [1.5, 1.0, 0.0],  # 5 (2-manifold extension on wing +y)
        ],
        dtype=np.float64,
    )
    tris = np.array(
        [
            [0, 1, 2],
            [1, 0, 3],
            [0, 1, 4],
            [1, 5, 2],
        ],
        dtype=np.int32,
    )
    mat = XPBDShellClothMaterial.isotropic(
        1.0e4, 0.25, thickness=0.01, density=500.0, bending_damping=1.0
    )
    fixed = np.array([True, True, False, False, False, False], dtype=np.bool_)

    prep_skip = XPBDShellClothPlan(
        coords,
        tris,
        mat,
        fixed_mask=fixed,
        non_manifold_edge_policy="skip-hinge",
    ).prepare()
    prep_dom = XPBDShellClothPlan(
        coords,
        tris,
        mat,
        fixed_mask=fixed,
        non_manifold_edge_policy="dominant-pair",
    ).prepare()

    assert prep_skip.non_manifold_edge_count == 1
    assert prep_skip.hinge_count == 1  # only the 2-manifold edge (1, 2)
    assert prep_dom.hinge_count == 2  # edge (1, 2) + dominant pair on seam (0, 1)

    # 3-bit edge ownership invariant: total owned edge bits == unique undirected edges!
    ownership = np.asarray(prep_skip.triangle_edge_ownership, dtype=np.uint8)
    owned_bit_total = sum(int(mask).bit_count() for mask in ownership.tolist())
    assert owned_bit_total == prep_skip.unique_edge_count

    st, ev = prep_skip.step(
        prep_skip.initial_state(),
        0.005,
        external_acceleration=jnp.array([0.0, 0.0, -9.81], dtype=jnp.float64),
    )
    assert bool(ev.finite)
    assert bool(jnp.all(jnp.isfinite(st.positions)))

    # VT + EE self-collision test on two disjoint overlapping triangles
    sc_coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.2, 0.2, 0.01],  # vertex 3 penetrates triangle 0 (thickness 0.05)
            [1.2, 0.2, 0.02],
            [0.2, 1.2, 0.02],
        ],
        dtype=np.float64,
    )
    sc_tris = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    prep_sc = XPBDShellClothPlan(
        sc_coords,
        sc_tris,
        mat,
        contact_thickness=0.05,
        enable_self_collision=True,
    ).prepare()
    _, inv_m = prep_sc.nodal_masses()
    proj_pos, active_count = project_cloth_self_collisions(
        prep_sc, prep_sc.rest_positions, inv_m, jnp.asarray(0.05, dtype=jnp.float64)
    )
    assert int(active_count) > 0
    # Vertex 3 should separate upward away from triangle 0 along +z
    assert float(proj_pos[3, 2] - proj_pos[0, 2]) > float(
        sc_coords[3, 2] - sc_coords[0, 2]
    )

    # Filtering out triangle 0 vs triangle 1 suppresses ALL VT & EE self-collisions!
    filt = DeformableElementFilterPlan(
        [
            ElementExclusionRule(
                0, "triangle", 0, "triangle", left_indices=[0], right_indices=[1]
            )
        ],
        triangle_meshes={0: sc_tris},
    ).prepare()
    proj_filt, active_filt = project_cloth_self_collisions(
        prep_sc,
        prep_sc.rest_positions,
        inv_m,
        jnp.asarray(0.05, dtype=jnp.float64),
        element_filter=filt,
        body_id=0,
    )
    assert int(active_filt) == 0
    np.testing.assert_allclose(np.asarray(proj_filt), sc_coords, atol=1e-14)


def test_ad_sensitivity_wrt_young_modulus_and_thickness_with_checkpointed_scan() -> None:
    """Verify exact AD sensitivities d(loss)/dE and d(loss)/d(thickness) vs central FD."""
    # 1. Tetrahedral XPBD sensitivity w.r.t. Young's modulus E through checkpointed_scan
    verts, tets = _single_right_tet(1.0)
    fixed_tet = np.array([True, True, True, False], dtype=np.bool_)
    base_tet_mat = XPBDTetrahedralMaterial(
        2.0e4, 0.3, 1000.0, constitutive="co-rotational-arap"
    )
    prep_tet = XPBDTetrahedralPlan(
        verts,
        tets,
        base_tet_mat,
        fixed_mask=fixed_tet,
        substeps=3,
        solver_iterations=4,
    ).prepare()
    init_tet = prep_tet.initial_state()
    pull_tet = jnp.array(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [150.0, 0.0, -250.0]],
        dtype=jnp.float64,
    )

    def tet_loss(young_val: jnp.ndarray) -> jnp.ndarray:
        mat = XPBDTetrahedralMaterial(
            young_val, 0.3, 1000.0, constitutive="co-rotational-arap"
        )
        st, _ = prep_tet.rollout(
            init_tet,
            0.01,
            4,
            external_forces=pull_tet,
            material=mat,
            checkpoint_mode="step",
        )
        return jnp.sum((st.positions[3] - jnp.asarray(verts[3])) ** 2)

    e0 = jnp.asarray(2.0e4, dtype=jnp.float64)
    grad_e = jax.grad(tet_loss)(e0)
    eps_e = jnp.asarray(1.0, dtype=jnp.float64)
    fd_e = (tet_loss(e0 + eps_e) - tet_loss(e0 - eps_e)) / (2.0 * eps_e)
    assert bool(jnp.isfinite(grad_e))
    assert float(grad_e) < 0.0  # Stiffer E reduces deflection
    assert float(grad_e) == pytest.approx(float(fd_e), rel=1e-4)

    # 2. Shell cloth sensitivity w.r.t. BOTH Young's modulus E and thickness h
    c_coords, c_tris = _cloth_grid(1, 1, lx=1.0, ly=1.0)
    fixed_cloth = c_coords[:, 0] <= 1.0e-12
    base_cloth_mat = XPBDShellClothMaterial.isotropic(
        1.0e4, 0.25, thickness=0.02, density=500.0
    )
    prep_cloth = XPBDShellClothPlan(
        c_coords,
        c_tris,
        base_cloth_mat,
        fixed_mask=fixed_cloth,
        substeps=3,
        solver_iterations=4,
    ).prepare()
    init_cloth = prep_cloth.initial_state()
    tip_load = jnp.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, -0.5], [0.0, 0.0, 0.0], [2.0, 0.0, -0.5]],
        dtype=jnp.float64,
    )

    def cloth_loss(young_val: jnp.ndarray, thick_val: jnp.ndarray) -> jnp.ndarray:
        mat = XPBDShellClothMaterial.isotropic(
            young_val, 0.25, thickness=thick_val, density=500.0
        )
        st, _ = prep_cloth.rollout(
            init_cloth,
            0.008,
            4,
            external_forces=tip_load,
            material=mat,
            checkpoint_mode="block",
            block_size=2,
        )
        return jnp.sum((st.positions - jnp.asarray(c_coords)) ** 2)

    ec0 = jnp.asarray(1.0e4, dtype=jnp.float64)
    h0 = jnp.asarray(0.02, dtype=jnp.float64)
    g_ec, g_h = jax.grad(cloth_loss, argnums=(0, 1))(ec0, h0)
    fd_ec = (cloth_loss(ec0 + 1.0, h0) - cloth_loss(ec0 - 1.0, h0)) / 2.0
    eps_h = jnp.asarray(1.0e-6, dtype=jnp.float64)
    fd_h = (cloth_loss(ec0, h0 + eps_h) - cloth_loss(ec0, h0 - eps_h)) / (2.0 * eps_h)
    assert bool(jnp.isfinite(g_ec)) and bool(jnp.isfinite(g_h))
    assert float(g_ec) < 0.0
    assert float(g_h) < 0.0  # Thicker shell is stiffer in membrane, bending, and inertia
    assert float(g_ec) == pytest.approx(float(fd_ec), rel=1e-4)
    assert float(g_h) == pytest.approx(float(fd_h), rel=1e-4)


def test_unified_articulation_and_rigid_attachment_duality_and_mass_splitting() -> None:
    """Certify unified articulation-link <-> tet-barycentric duality and mass-splitting."""
    body_ids, bodies, articulation = _sample_articulation()
    verts, tets = _single_right_tet(1.0)
    # Shift tet near the end effector of link 102
    q = jnp.asarray([0.35, -0.25], dtype=jnp.float64)
    qdot = jnp.asarray([0.2, -0.15], dtype=jnp.float64)
    art_kin = articulation.forward_kinematics(q, qdot)
    link2_pos = np.asarray(art_kin.bodies.position[2])

    tet_pos = jnp.asarray(
        verts + link2_pos - np.array([0.25, 0.25, 0.25]), dtype=jnp.float64
    )
    inv_masses = jnp.full((4,), 0.5, dtype=jnp.float64)

    # Two attachments on the SAME articulation link 102 (exercises mass-splitting ref_count=2!)
    left_spec = DeformableAttachmentAnchorSpec.articulation_link(
        np.array([102, 102], dtype=np.int64),
        np.array([[0.15, 0.05, -0.02], [-0.1, 0.08, 0.04]], dtype=np.float64),
    )
    right_spec = DeformableAttachmentAnchorSpec.tetrahedron_barycentric(
        np.array([0, 0], dtype=np.int32),
        np.array([[0.25, 0.25, 0.25, 0.25], [0.4, 0.2, 0.2, 0.2]], dtype=np.float64),
        tets,
        vertex_count=4,
    )
    attachment = UnifiedDeformableAttachmentPlan(
        left_spec, right_spec, compliance=0.0
    ).prepare(left_articulation=articulation)

    # Mass-splitting ref_count must be 2 on both link-102 attachments
    np.testing.assert_allclose(
        np.asarray(attachment.left_body_ref_counts), np.array([2.0, 2.0])
    )

    left_state = UnifiedAttachmentSideState(
        articulation_configuration=q, articulation_velocity=qdot
    )
    right_state = UnifiedAttachmentSideState(positions=tet_pos, inverse_masses=inv_masses)

    # 1. Exact virtual-work duality and equilibrium across articulation <-> tet barycentric
    rng = np.random.default_rng(31)
    multiplier = jnp.asarray(rng.normal(size=(2, 3)), dtype=jnp.float64)
    dq_var = jnp.asarray(rng.normal(size=(articulation.nv,)), dtype=jnp.float64)
    dx_var = jnp.asarray(rng.normal(size=(4, 3)), dtype=jnp.float64)
    duality = attachment.duality_evidence(
        left_state,
        right_state,
        multiplier,
        left_variation=dq_var,
        right_variation=dx_var,
    )
    assert bool(duality.finite)
    assert bool(duality.valid)
    assert float(duality.relative_residual) < 1e-12
    assert float(jnp.max(jnp.abs(duality.force_balance))) < 1e-12
    assert float(jnp.max(jnp.abs(duality.moment_balance))) < 1e-12

    # 2. Bilateral XPBD/TGS projection reduces gap and produces exact pulled-back impulses
    proj = attachment.project(
        left_state, right_state, jnp.asarray(0.01, dtype=jnp.float64)
    )
    assert bool(proj.finite)
    assert bool(proj.valid)
    assert proj.left_pullback.generalized_effort is not None
    assert proj.left_pullback.articulation_duality is not None
    assert bool(proj.left_pullback.articulation_duality.valid)
    assert proj.left_velocity_delta is not None
    assert proj.right_position_delta is not None
    # Applying deformable position delta moves right anchors strictly closer to left anchors
    gap_before = float(jnp.linalg.norm(proj.constraint_residual))
    tet_after = tet_pos + proj.right_position_delta
    r_after = jnp.sum(
        right_spec.barycentric_weights[:, :, None] * tet_after[right_spec.vertex_indices],
        axis=1,
    )
    gap_after = float(jnp.linalg.norm(proj.left_pullback.anchor_positions - r_after))
    assert gap_after < gap_before

    # 3. Rigid-body <-> triangle-barycentric and world <-> vertex attachments
    cloth_coords, cloth_tris = _cloth_grid(1, 1)
    rb_kin = bodies.kinematics(
        jnp.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.1], [2.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((3, 3), dtype=jnp.float64),
        jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64), (3, 4)),
        jnp.zeros((3, 3), dtype=jnp.float64),
    )
    rb_att = UnifiedDeformableAttachmentPlan(
        DeformableAttachmentAnchorSpec.rigid_body(
            np.array([int(body_ids[1])], dtype=np.int64),
            np.array([[0.05, -0.05, 0.0]], dtype=np.float64),
        ),
        DeformableAttachmentAnchorSpec.triangle_barycentric(
            np.array([0], dtype=np.int32),
            np.array([[0.4, 0.3, 0.3]], dtype=np.float64),
            cloth_tris,
            vertex_count=4,
        ),
    ).prepare(left_bodies=bodies)
    rb_duality = rb_att.duality_evidence(
        UnifiedAttachmentSideState(rigid_kinematics=rb_kin),
        UnifiedAttachmentSideState(
            positions=jnp.asarray(cloth_coords, dtype=jnp.float64),
            inverse_masses=jnp.ones((4,), dtype=jnp.float64),
        ),
        jnp.array([[1.5, -0.7, 2.2]], dtype=jnp.float64),
        left_variation=jnp.asarray(rng.normal(size=(3, 6)), dtype=jnp.float64),
        right_variation=jnp.asarray(rng.normal(size=(4, 3)), dtype=jnp.float64),
    )
    assert bool(rb_duality.valid)
    assert float(rb_duality.relative_residual) < 1e-12

    # World <-> vertex hard pin closes gap identically in 1 step
    world_att = UnifiedDeformableAttachmentPlan(
        DeformableAttachmentAnchorSpec.world(
            np.array([[0.2, 0.3, 0.4]], dtype=np.float64)
        ),
        DeformableAttachmentAnchorSpec.vertex(
            np.array([0], dtype=np.int32), vertex_count=4
        ),
    ).prepare()
    w_proj = world_att.project(
        UnifiedAttachmentSideState(),
        UnifiedAttachmentSideState(
            positions=jnp.asarray(cloth_coords, dtype=jnp.float64),
            inverse_masses=jnp.ones((4,), dtype=jnp.float64),
        ),
        jnp.asarray(0.01, dtype=jnp.float64),
    )
    assert bool(w_proj.valid)
    assert w_proj.right_position_delta is not None
    np.testing.assert_allclose(
        np.asarray(cloth_coords[0] + w_proj.right_position_delta[0]),
        np.array([0.2, 0.3, 0.4]),
        atol=1e-12,
    )


def test_xpbd_mass_splitting_conserves_momentum_in_vda_and_cloth_overflow() -> None:
    """True mass-splitting conserves P and L in tet VDA and cloth overflow Jacobi."""
    # 1. Free-floating 2-tet mesh with unequal vertex valences (2 on shared face, 1 on apices)
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    tets = np.array([[0, 1, 2, 3], [0, 2, 1, 4]], dtype=np.int32)
    deformed = verts.copy()
    deformed[3] += np.array([0.2, -0.1, 0.25], dtype=np.float64)
    deformed[4] += np.array([-0.15, 0.12, -0.18], dtype=np.float64)

    for constitutive, n_iter in (("neo-hookean", 20), ("co-rotational-arap", 1)):
        mat = XPBDTetrahedralMaterial(
            2.0e4, 0.3, 500.0, constitutive=constitutive, linear_damping=0.0
        )
        prep = XPBDTetrahedralPlan(
            verts,
            tets,
            mat,
            substeps=1,
            solver_iterations=n_iter,
            vertex_duplication_averaging=True,
        ).prepare()
        assert prep.overflow_count == 2
        masses, _ = prep.nodal_masses()
        st1, ev1 = prep.step(prep.initial_state(positions=deformed), 0.005)
        assert bool(ev1.finite)
        p_mom = jnp.sum(masses[:, None] * st1.velocities, axis=0)
        l_mom = jnp.sum(
            masses[:, None] * jnp.cross(st1.positions, st1.velocities), axis=0
        )
        assert float(jnp.linalg.norm(p_mom)) < 1.0e-11
        assert float(jnp.linalg.norm(l_mom)) < 1.0e-11

    # Multi-substep rollout preserves linear momentum identically.
    mat_nh = XPBDTetrahedralMaterial(2.0e4, 0.3, 500.0, constitutive="neo-hookean")
    prep_roll = XPBDTetrahedralPlan(
        verts,
        tets,
        mat_nh,
        substeps=4,
        solver_iterations=8,
        vertex_duplication_averaging=True,
    ).prepare()
    masses_r, _ = prep_roll.nodal_masses()
    st_r, ev_r = prep_roll.rollout(prep_roll.initial_state(positions=deformed), 0.005, 4)
    assert bool(jnp.all(ev_r.finite))
    p_roll = jnp.sum(masses_r[:, None] * st_r.velocities, axis=0)
    assert float(jnp.linalg.norm(p_roll)) < 1.0e-11

    # 2. Free-floating cloth with max_color_partitions=0 (overflow Jacobi):
    #    (a) 3-triangle fan sharing seam edge (0,1) -> unequal valences (3 vs 1), unmatched_tri_overflow
    fan_coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.5, -1.0, 0.0],
            [0.5, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    fan_tris = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]], dtype=np.int32)
    cmat = XPBDShellClothMaterial.isotropic(
        2.0e4, 0.25, thickness=0.01, density=400.0, linear_damping=0.0
    )
    fan_prep = XPBDShellClothPlan(
        fan_coords,
        fan_tris,
        cmat,
        substeps=1,
        solver_iterations=1,
        max_color_partitions=0,
        non_manifold_edge_policy="skip-hinge",
    ).prepare()
    fan_def = fan_coords.copy()
    fan_def[2] += np.array([0.1, 0.15, 0.05])
    fan_def[3] += np.array([-0.08, -0.12, 0.07])
    fan_def[4] += np.array([0.05, -0.06, 0.14])
    fan_m, _ = fan_prep.nodal_masses()
    fan_st, fan_ev = fan_prep.step(fan_prep.initial_state(positions=fan_def), 0.005)
    assert bool(fan_ev.finite)
    assert (
        float(jnp.linalg.norm(jnp.sum(fan_m[:, None] * fan_st.velocities, axis=0)))
        < 1e-11
    )
    assert (
        float(
            jnp.linalg.norm(
                jnp.sum(
                    fan_m[:, None] * jnp.cross(fan_st.positions, fan_st.velocities),
                    axis=0,
                )
            )
        )
        < 1e-11
    )

    #    (b) 2x2 cloth (shared_pair_overflow + nonshared_hinge_overflow, valences 1..4)
    c_coords, c_tris = _cloth_grid(2, 2, lx=1.0, ly=1.0)
    c_prep = XPBDShellClothPlan(
        c_coords,
        c_tris,
        cmat,
        substeps=2,
        solver_iterations=4,
        max_color_partitions=0,
    ).prepare()
    assert c_prep.shared_pair_overflow.shape[0] > 0
    assert c_prep.nonshared_hinge_overflow.shape[0] > 0
    c_def = c_coords.copy()
    c_def[:, 0] *= 1.15
    c_def[4, 2] = 0.08
    c_m, _ = c_prep.nodal_masses()
    c_st, c_ev = c_prep.step(c_prep.initial_state(positions=c_def), 0.005)
    assert bool(c_ev.finite)
    assert float(jnp.linalg.norm(jnp.sum(c_m[:, None] * c_st.velocities, axis=0))) < 1e-11
    assert (
        float(
            jnp.linalg.norm(
                jnp.sum(c_m[:, None] * jnp.cross(c_st.positions, c_st.velocities), axis=0)
            )
        )
        < 1e-4
    )

    #    (c) Isometric single-hinge fold on 2-tri cloth with max_color_partitions=0 -> |dP|, |dL| < 1e-11
    two_coords = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    two_tris = np.array([[0, 1, 3], [0, 3, 2]], dtype=np.int32)
    fold_prep = XPBDShellClothPlan(
        two_coords,
        two_tris,
        cmat,
        substeps=1,
        solver_iterations=1,
        max_color_partitions=0,
    ).prepare()
    # Rotate vertex 2 around diagonal (0,3) by 30 deg -> pure isometric bending (zero membrane strain).
    axis = np.array([1.0, 1.0, 0.0], dtype=np.float64) / np.sqrt(2.0)
    theta = 0.4
    p2 = two_coords[2]
    p2_rot = (
        p2 * np.cos(theta)
        + np.cross(axis, p2) * np.sin(theta)
        + axis * np.dot(axis, p2) * (1.0 - np.cos(theta))
    )
    fold_pos = two_coords.copy()
    fold_pos[2] = p2_rot
    fold_m, _ = fold_prep.nodal_masses()
    fold_st, fold_ev = fold_prep.step(fold_prep.initial_state(positions=fold_pos), 0.005)
    assert bool(fold_ev.finite)
    assert (
        float(jnp.linalg.norm(jnp.sum(fold_m[:, None] * fold_st.velocities, axis=0)))
        < 1e-11
    )
    assert (
        float(
            jnp.linalg.norm(
                jnp.sum(
                    fold_m[:, None] * jnp.cross(fold_st.positions, fold_st.velocities),
                    axis=0,
                )
            )
        )
        < 1e-11
    )


def test_stable_neo_hookean_exact_equilibrium_zero_drift_and_substep_invariance() -> None:
    """Stable Neo-Hookean maintains zero drift at static equilibrium and exact stiffness."""
    verts, tets = _single_right_tet(1.0)
    young = 2.0e4
    nu = 0.25
    mu = young / (2.0 * (1.0 + nu))
    lam_eff = mu / (1.0 - 2.0 * nu)
    lam_lame = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    gamma = 2.0 * (1.0 - nu)
    vol = 1.0 / 6.0

    # (a) Exact grad(Psi) static equilibrium at F = diag(1.01, 1.0, 1.0), v = 0, sub=1 -> |dx| < 1e-12
    f_eq = np.diag([1.01, 1.0, 1.0])
    p_eq = verts @ f_eq.T
    cof_eq = np.diag([1.0, 1.01, 1.01])
    pk1_eq = mu * f_eq + lam_eff * (1.01 - gamma) * cof_eq
    g_mat = np.array(
        [[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    f_ext_eq = jnp.asarray(vol * (g_mat @ pk1_eq.T), dtype=jnp.float64)

    mat_eq = XPBDTetrahedralMaterial(young, nu, 100.0, constitutive="neo-hookean")
    fixed_x = np.array([True, False, True, True], dtype=np.bool_)
    prep_eq = XPBDTetrahedralPlan(
        verts, tets, mat_eq, fixed_mask=fixed_x, substeps=1, solver_iterations=20
    ).prepare()
    st_eq, ev_eq = prep_eq.step(
        prep_eq.initial_state(positions=p_eq), 0.01, external_forces=f_ext_eq
    )
    assert bool(ev_eq.finite)
    assert float(jnp.max(jnp.abs(st_eq.positions - jnp.asarray(p_eq)))) < 1.0e-12

    # (b) Uniaxial tension for exact small strain eps = +1e-4 at BOTH sub=1 and sub=10
    eps_target = 1.0e-4
    f_z = (2.0 * mu + lam_lame) * vol * eps_target
    ext_f = jnp.array(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, f_z]],
        dtype=jnp.float64,
    )
    fixed_z = np.array([True, True, True, False], dtype=np.bool_)
    mat_tens = XPBDTetrahedralMaterial(
        young, nu, 100.0, constitutive="neo-hookean", linear_damping=30.0
    )
    for sub in (1, 10):
        prep_t = XPBDTetrahedralPlan(
            verts, tets, mat_tens, fixed_mask=fixed_z, substeps=sub, solver_iterations=20
        ).prepare()
        st_t, ev_t = prep_t.rollout(
            prep_t.initial_state(), 0.01, 120, external_forces=ext_f
        )
        assert bool(jnp.all(ev_t.finite))
        eps_actual = float(st_t.positions[3, 2] - 1.0)
        assert eps_actual > 0.0  # Never phantom compressive shrinkage!
        assert abs(eps_actual - eps_target) / eps_target < 1.0e-8

    # (c) Energy stability on undamped free vibration from stretched state
    prep_free = XPBDTetrahedralPlan(
        verts, tets, mat_eq, fixed_mask=fixed_z, substeps=4, solver_iterations=12
    ).prepare()
    p_stretch = verts.copy()
    p_stretch[3, 2] = 1.25
    st0 = prep_free.initial_state(positions=p_stretch)
    st_f, ev_f = prep_free.rollout(st0, 0.005, 10)
    assert bool(jnp.all(ev_f.finite))
    e_seq = np.asarray(ev_f.kinetic_energy + ev_f.elastic_potential_energy)
    assert np.all(np.diff(e_seq) <= 1.0e-9)


@pytest.mark.parametrize(
    "constitutive", ["co-rotational-arap", "neo-hookean"], ids=["corot", "neohookean"]
)
def test_incompressible_cauchy_stress_sign_magnitude_and_zero_rest_stress(
    constitutive: XPBDTetConstitutiveKind,
) -> None:
    """Incompressible (nu=0.5) stress has zero rest stress and matches nu=0.499 under load."""
    verts, tets = _single_right_tet(1.0)
    fixed = np.array([True, True, True, False], dtype=np.bool_)

    mat_incomp = XPBDTetrahedralMaterial(
        2.0e4, 0.5, 200.0, constitutive=constitutive, linear_damping=25.0
    )
    mat_near = XPBDTetrahedralMaterial(
        2.0e4, 0.499, 200.0, constitutive=constitutive, linear_damping=25.0
    )
    prep_incomp = XPBDTetrahedralPlan(
        verts,
        tets,
        mat_incomp,
        fixed_mask=fixed,
        substeps=4,
        solver_iterations=12,
        enable_stress_output=True,
    ).prepare()
    prep_near = XPBDTetrahedralPlan(
        verts,
        tets,
        mat_near,
        fixed_mask=fixed,
        substeps=4,
        solver_iterations=12,
        enable_stress_output=True,
    ).prepare()

    # 1. Exact zero Cauchy stress at rest pose for nu == 0.5 (both ARAP and Neo-Hookean)
    init_incomp = prep_incomp.initial_state()
    assert init_incomp.stress is not None
    np.testing.assert_allclose(
        np.asarray(init_incomp.stress.stress), np.zeros((1, 3, 3)), atol=1.0e-12
    )
    assert float(init_incomp.stress.von_mises[0]) == pytest.approx(0.0, abs=1.0e-12)
    assert float(init_incomp.stress.hydrostatic_pressure[0]) == pytest.approx(
        0.0, abs=1.0e-12
    )

    # 2. Compressive downward force on apex -> compressive stress (sigma_zz < 0, pressure > 0)
    #    matching nu == 0.499 in both sign and magnitude!
    f_comp = jnp.array(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, -50.0]],
        dtype=jnp.float64,
    )
    st_incomp, ev_i = prep_incomp.rollout(init_incomp, 0.01, 40, external_forces=f_comp)
    st_near, ev_n = prep_near.rollout(
        prep_near.initial_state(), 0.01, 40, external_forces=f_comp
    )
    assert bool(jnp.all(ev_i.finite)) and bool(jnp.all(ev_n.finite))
    assert st_incomp.stress is not None and st_near.stress is not None

    s_zz_incomp = float(st_incomp.stress.stress[0, 2, 2])
    s_zz_near = float(st_near.stress.stress[0, 2, 2])
    p_incomp = float(st_incomp.stress.hydrostatic_pressure[0])
    p_near = float(st_near.stress.hydrostatic_pressure[0])
    assert s_zz_incomp < -100.0
    assert p_incomp > 100.0
    assert s_zz_incomp == pytest.approx(s_zz_near, rel=0.05)
    assert p_incomp == pytest.approx(p_near, rel=0.05)


def test_velocity_averaging_linear_blend_damps_spikes_and_preserves_rigid_motion() -> (
    None
):
    """Linear-blend velocity averaging attenuates elastic snap-back but keeps rigid motion."""
    verts, tets = _single_right_tet(1.0)
    mat = XPBDTetrahedralMaterial(
        5.0e4, 0.3, 500.0, constitutive="neo-hookean", linear_damping=0.0
    )

    # 1. Under large initial deformation from rest, linear-blend damps velocity spikes vs none.
    fixed = np.array([True, True, True, False], dtype=np.bool_)
    prep_none = XPBDTetrahedralPlan(
        verts,
        tets,
        mat,
        fixed_mask=fixed,
        substeps=2,
        solver_iterations=8,
        velocity_averaging="none",
    ).prepare()
    prep_blend = XPBDTetrahedralPlan(
        verts,
        tets,
        mat,
        fixed_mask=fixed,
        substeps=2,
        solver_iterations=8,
        velocity_averaging="linear-blend",
    ).prepare()
    stretched = verts.copy()
    stretched[3, 2] = 1.6
    st_none, _ = prep_none.step(prep_none.initial_state(positions=stretched), 0.01)
    st_blend, _ = prep_blend.step(prep_blend.initial_state(positions=stretched), 0.01)
    speed_none = float(jnp.linalg.norm(st_none.velocities[3]))
    speed_blend = float(jnp.linalg.norm(st_blend.velocities[3]))
    assert speed_none > 1.0
    assert speed_blend < 0.85 * speed_none

    # 2. Under zero-force constant rigid-body translation, both preserve exact velocity!
    v_rigid = jnp.broadcast_to(
        jnp.asarray([0.7, -0.4, 0.3], dtype=jnp.float64), verts.shape
    )
    prep_free_blend = XPBDTetrahedralPlan(
        verts,
        tets,
        mat,
        fixed_mask=None,
        substeps=4,
        solver_iterations=6,
        velocity_averaging="linear-blend",
    ).prepare()
    st_rig, ev_rig = prep_free_blend.step(
        prep_free_blend.initial_state(velocities=v_rigid), 0.02
    )
    assert bool(ev_rig.finite)
    np.testing.assert_allclose(
        np.asarray(st_rig.velocities), np.asarray(v_rigid), atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(st_rig.positions), verts + 0.02 * np.asarray(v_rigid), atol=1e-12
    )


def test_cloth_self_collision_overflow_fails_closed_and_exact_ee_crossing_separates() -> (
    None
):
    """Cloth self-collision fails closed on pair overflow and separates exact EE crossings."""
    c_coords, c_tris = _cloth_grid(2, 2, lx=1.0, ly=1.0)
    mat = XPBDShellClothMaterial.isotropic(1.0e4, 0.25, thickness=0.01, density=400.0)

    # 1. Silent truncation is refused: max_self_collision_pairs overflow raises ValueError.
    with pytest.raises(ValueError, match="max_self_collision_pairs"):
        XPBDShellClothPlan(
            c_coords,
            c_tris,
            mat,
            enable_self_collision=True,
            contact_thickness=0.02,
            max_self_collision_pairs=2,
        ).prepare()

    # Calling project_cloth_self_collisions without explicit pairs when disabled fails closed.
    disabled_prep = XPBDShellClothPlan(
        c_coords, c_tris, mat, enable_self_collision=False
    ).prepare()
    _, inv_m_dis = disabled_prep.nodal_masses()
    with pytest.raises(ValueError, match="enable_self_collision"):
        project_cloth_self_collisions(
            disabled_prep, disabled_prep.rest_positions, inv_m_dis, 0.02
        )

    # 2. Exact edge-edge crossing (dist == 0): edge (0,1) on x-axis crosses edge (3,4) on y-axis.
    cross_coords = np.array(
        [
            [-0.5, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, -0.6, 0.4],
            [0.0, -0.5, 0.0],
            [0.0, 0.5, 0.0],
            [0.6, 0.0, -0.4],
        ],
        dtype=np.float64,
    )
    cross_tris = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    prep_cross = XPBDShellClothPlan(
        cross_coords,
        cross_tris,
        mat,
        enable_self_collision=True,
        contact_thickness=0.05,
    ).prepare()
    # Identify the owned-edge indices for edges (0,1) and (3,4)
    owned = np.asarray(prep_cross.owned_edges, dtype=np.int32).tolist()
    e_x = owned.index([0, 1])
    e_y = owned.index([3, 4])
    _, inv_m_c = prep_cross.nodal_masses()
    ee_only = jnp.asarray([[e_x, e_y]], dtype=jnp.int32)
    vt_empty = jnp.zeros((0, 2), dtype=jnp.int32)

    proj_pos, active = project_cloth_self_collisions(
        prep_cross,
        prep_cross.rest_positions,
        inv_m_c,
        jnp.asarray(0.05, dtype=jnp.float64),
        vt_pairs=vt_empty,
        ee_pairs=ee_only,
    )
    assert int(active) == 1
    mid_a = 0.5 * (proj_pos[0] + proj_pos[1])
    mid_b = 0.5 * (proj_pos[3] + proj_pos[4])
    sep_after = float(jnp.linalg.norm(mid_a - mid_b))
    assert sep_after == pytest.approx(0.05, rel=1e-6)
    # Separation must occur along +/-z = normalized cross(d1, d2)
    assert abs(float(mid_a[2] - mid_b[2])) == pytest.approx(0.05, rel=1e-6)

    # Differentiating through the exact crossing remains finite!
    def _ee_loss(z_shift: jnp.ndarray) -> jnp.ndarray:
        p = prep_cross.rest_positions.at[0:2, 2].add(z_shift)
        out, _ = project_cloth_self_collisions(
            prep_cross,
            p,
            inv_m_c,
            jnp.asarray(0.05, dtype=jnp.float64),
            vt_pairs=vt_empty,
            ee_pairs=ee_only,
        )
        return jnp.sum(out * out)

    grad_z = jax.grad(_ee_loss)(jnp.asarray(0.0, dtype=jnp.float64))
    assert bool(jnp.isfinite(grad_z))
