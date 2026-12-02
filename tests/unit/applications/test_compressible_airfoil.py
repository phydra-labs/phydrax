import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax.applications.compressible_flow import (
    AirfoilOGridPlan,
    AirfoilSectionPlan,
    closest_distance_to_loop,
    kulfan_cst_coordinates,
    naca4_coordinates,
    RAE2822CasePlan,
    TransonicFixedLiftPlan,
)
from phydrax.meshing import GeometricStretchingPlan, TanhStretchingPlan
from phydrax.qualification import ReferenceArtifactManifest


def _ellipse_section() -> AirfoilSectionPlan:
    angle = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    coordinates = np.stack((0.5 * np.cos(angle), 0.1 * np.sin(angle)), axis=-1)
    return AirfoilSectionPlan(coordinates)


def test_airfoil_section_distance_and_o_grid_are_finite() -> None:
    section = _ellipse_section()
    distance = section.closest_distance(jnp.asarray(((0.0, 0.0), (1.0, 0.0))))
    np.testing.assert_allclose(distance, (0.1, 0.5), atol=2.0e-3)

    prepared = AirfoilOGridPlan(section, 32, 8, 2.0).prepare(
        ("density", "momentum_x", "momentum_y", "total_energy")
    )
    assert bool(prepared.successful)
    assert prepared.discretization.cell_shape == (32, 8)
    assert jnp.all(prepared.wall_distance > 0.0)
    assert prepared.minimum_cell_volume > 0.0


def test_fixed_lift_uses_declared_bracket_and_residual() -> None:
    plan = TransonicFixedLiftPlan(0.5, (0.0, 0.5), tolerance=1.0e-10)
    result = plan.solve(lambda angle, args: 0.1 + 2.0 * angle)

    assert bool(result.successful)
    np.testing.assert_allclose(result.angle_of_attack, 0.2, atol=1.0e-9)
    np.testing.assert_allclose(result.lift_coefficient, 0.5, atol=1.0e-9)
    assert abs(float(result.residual)) <= 1.0e-10


def test_rae_case_binds_reference_rights_and_exact_conditions() -> None:
    manifest = ReferenceArtifactManifest(
        "rae2822-reference",
        checksum_algorithm="sha256",
        checksum="0" * 64,
        size_bytes=1,
        license_id="reference-only-test",
        commercial_use_permitted=True,
        redistribution_permitted=False,
        training_use_permitted=False,
        export_permitted=True,
        export_classification="public",
        nondimensionalization={"chord": 1.0},
        uncertainty=None,
        lineage_ids=("rae2822",),
    )
    case = RAE2822CasePlan(
        manifest,
        mach=0.729,
        reynolds_number=6.5e6,
        target_lift_coefficient=0.724,
        reference_temperature=288.15,
    )
    accepted = case.qualify_lift(0.7245, tolerance=1.0e-3)
    rejected = case.qualify_lift(0.73, tolerance=1.0e-3)

    assert bool(accepted.successful)
    assert not bool(rejected.successful)
    assert accepted.case_id == case.case_id


@pytest.mark.strict_jax
def test_naca4_closed_and_open_trailing_edge() -> None:
    closed = naca4_coordinates("0012", 48, closed_trailing_edge=True)
    assert closed.shape == (48, 2)
    section = AirfoilSectionPlan(closed)
    np.testing.assert_allclose(section.chord, 1.0, atol=1.0e-3)
    np.testing.assert_allclose(np.asarray(closed[0]), (1.0, 0.0), atol=1.0e-14)

    open_te = naca4_coordinates("0012", 48, closed_trailing_edge=False)
    assert open_te.shape == (48, 2)
    open_host = np.asarray(open_te)
    # Open TE must preserve symmetric lower and upper TE vertices at x == 1.
    np.testing.assert_allclose(open_host[0, 0], 1.0, atol=1.0e-14)
    np.testing.assert_allclose(open_host[-1, 0], 1.0, atol=1.0e-14)
    assert open_host[0, 1] < 0.0
    np.testing.assert_allclose(open_host[-1, 1], -open_host[0, 1], rtol=1.0e-12)
    assert AirfoilSectionPlan(open_te).chord > 0.99

    cambered = naca4_coordinates("2412", 48, closed_trailing_edge=True)
    assert float(jnp.max(cambered[:, 1])) > abs(float(jnp.min(cambered[:, 1])))

    with pytest.raises(ValueError):
        naca4_coordinates("００１２", 48)
    with pytest.raises(ValueError):
        naca4_coordinates("0000", 48)
    with pytest.raises(TypeError):
        naca4_coordinates(12, 48)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        naca4_coordinates("0012", True)


@pytest.mark.strict_jax
def test_kulfan_cst_open_trailing_edge_and_shape_ad() -> None:
    upper_w = jnp.asarray((0.18, 0.22, 0.16, 0.14), dtype=jnp.float64)
    lower_w = jnp.asarray((-0.18, -0.22, -0.16, -0.14), dtype=jnp.float64)
    blunt = kulfan_cst_coordinates(
        upper_w, lower_w, count=48, trailing_edge_thickness=0.004
    )
    assert blunt.shape == (48, 2)
    blunt_host = np.asarray(blunt)
    np.testing.assert_allclose(blunt_host[0], (1.0, -0.002), atol=1.0e-14)
    np.testing.assert_allclose(blunt_host[-1], (1.0, 0.002), atol=1.0e-14)
    assert AirfoilSectionPlan(blunt).chord > 0.99

    cst_coords = kulfan_cst_coordinates(upper_w, lower_w, count=48)
    cst_section = AirfoilSectionPlan(cst_coords)
    cst_plan = AirfoilOGridPlan(
        cst_section,
        48,
        12,
        8.0,
        radial_distribution=TanhStretchingPlan(12, 3.0),
        blending="orthogonal-blend",
    )
    cst_prepared = cst_plan.prepare(
        ("density", "momentum_x", "momentum_y", "total_energy")
    )
    np.testing.assert_allclose(
        np.asarray(cst_plan.vertices_for_coordinates(cst_coords)),
        np.asarray(cst_prepared.discretization.mapped_vertices),
        rtol=1.0e-12,
        atol=1.0e-12,
    )

    def shape_objective(weights: Array) -> Array:
        coords = kulfan_cst_coordinates(weights, lower_w, count=48)
        verts = cst_plan.vertices_for_coordinates(coords)
        centers = 0.25 * (
            verts[:-1, :-1] + verts[1:, :-1] + verts[:-1, 1:] + verts[1:, 1:]
        )
        dist = cst_plan.wall_distance_for_coordinates(coords, centers)
        return jnp.sum(dist)

    ad_grad = np.asarray(jax.grad(shape_objective)(upper_w))
    assert np.all(np.isfinite(ad_grad))
    eps = 1.0e-6
    fd_grad = np.zeros_like(ad_grad)
    for idx in range(upper_w.size):
        step = jnp.zeros_like(upper_w).at[idx].set(eps)
        fd_grad[idx] = float(
            (shape_objective(upper_w + step) - shape_objective(upper_w - step))
            / (2.0 * eps)
        )
    np.testing.assert_allclose(ad_grad, fd_grad, rtol=1.0e-5, atol=1.0e-7)

    perturbed_coords = kulfan_cst_coordinates(
        upper_w + jnp.asarray((0.0, 0.02, 0.0, 0.0), dtype=jnp.float64),
        lower_w,
        count=48,
    )
    updated_disc, updated_dist = cst_prepared.with_coordinates(perturbed_coords)
    assert updated_disc.cell_shape == cst_prepared.discretization.cell_shape
    assert bool(jnp.all(updated_dist > 0.0))
    assert not np.allclose(
        np.asarray(updated_disc.cell_volumes),
        np.asarray(cst_prepared.discretization.cell_volumes),
    )


@pytest.mark.strict_jax
def test_airfoil_o_grid_stretched_orthogonal_and_validation() -> None:
    naca0012 = naca4_coordinates("0012", 48, closed_trailing_edge=True)
    section = AirfoilSectionPlan(naca0012)
    stretching = GeometricStretchingPlan(16, 2.0e-4, length=1.0)
    plan = AirfoilOGridPlan(
        section,
        48,
        16,
        10.0,
        radial_distribution=stretching,
        blending="orthogonal-blend",
    )
    prepared = plan.prepare(("density", "momentum_x", "momentum_y", "total_energy"))
    assert bool(prepared.successful)
    assert prepared.discretization.cell_shape == (48, 16)
    assert float(jnp.min(prepared.wall_distance[:, 0])) < 5.0e-3
    assert float(jnp.min(prepared.wall_distance[:, 0])) < float(
        jnp.min(prepared.wall_distance[:, -1])
    )
    assert float(prepared.minimum_cell_volume) > 0.0

    with pytest.raises(TypeError):
        AirfoilOGridPlan("not-a-section", 48, 8, 10.0)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError):
        AirfoilOGridPlan(
            section, 48, 8, 10.0, center=np.asarray((float("nan"), 0.0), dtype=np.float64)
        )
    with pytest.raises(ValueError):
        AirfoilOGridPlan(
            section,
            48,
            4,
            10.0,
            radial_distribution=np.asarray(
                (1.0e-6, 0.25, 0.5, 0.75, 1.0), dtype=np.float64
            ),
        )


def test_airfoil_section_validation_rejects_short_closed_and_self_intersection() -> None:
    # 7 unique vertices plus duplicate closing vertex must be rejected (< 8 unique).
    angles = np.linspace(0.0, 2.0 * np.pi, 7, endpoint=False)
    heptagon = np.stack((0.5 * np.cos(angles), 0.1 * np.sin(angles)), axis=-1)
    closed_heptagon = np.vstack((heptagon, heptagon[:1]))
    with pytest.raises(ValueError):
        AirfoilSectionPlan(closed_heptagon)

    # Figure-8 self-intersecting loop must fail closed.
    t = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    figure_eight = np.stack((np.sin(t), np.sin(t) * np.cos(t)), axis=-1)
    with pytest.raises(ValueError):
        AirfoilSectionPlan(figure_eight)

    with pytest.raises(TypeError):
        AirfoilSectionPlan(
            naca4_coordinates("0012", 16),
            source_manifest="bad",  # ty: ignore[invalid-argument-type]
        )


@pytest.mark.strict_jax
def test_closest_distance_to_loop_chunked_and_ad_finite() -> None:
    coords = naca4_coordinates("0012", 32, closed_trailing_edge=True)
    # Surface point (distance == 0) must remain AD-finite.
    on_surface = coords[0:1]
    grad_surface = jax.grad(lambda pt: jnp.sum(closest_distance_to_loop(coords, pt)))(
        on_surface
    )
    assert bool(jnp.all(jnp.isfinite(grad_surface)))

    # Chunked path (> 256 points) must match unchunked reference exactly.
    theta = jnp.linspace(0.0, 2.0 * jnp.pi, 320, dtype=jnp.float64)
    query = jnp.stack((0.5 + 1.5 * jnp.cos(theta), 1.5 * jnp.sin(theta)), axis=-1)
    chunked = closest_distance_to_loop(coords, query)
    direct = jnp.concatenate(
        (
            closest_distance_to_loop(coords, query[:160]),
            closest_distance_to_loop(coords, query[160:]),
        ),
        axis=0,
    )
    np.testing.assert_allclose(np.asarray(chunked), np.asarray(direct), rtol=1.0e-14)
    assert bool(
        jnp.all(
            jnp.isfinite(
                jax.grad(lambda pts: jnp.sum(closest_distance_to_loop(coords, pts)))(
                    query
                )
            )
        )
    )

    with pytest.raises(ValueError):
        closest_distance_to_loop(coords, jnp.asarray(1.0, dtype=jnp.float64))
