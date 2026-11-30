#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax.geometry as G
import phydrax.geometry.implicit as G_implicit
from phydrax._trainable import resolve_array_roles
from phydrax.geometry._certificate import (
    DistanceSemantics,
    exact_signed_distance_certificate,
    ExactSDFEnclosureCertificate,
    FieldCertificate,
    FieldRegularity,
    SignReliability,
    ZeroSetAccuracy,
)
from phydrax.geometry.implicit import (
    AdaptiveImplicitSurfacePolicy,
    audit_surface_distance_trust,
    BoundaryPatchBlendProfile,
    ImplicitBoundaryPatchBlend,
    reinitialize_sdf_exact,
    reinitialize_sdf_pde,
    RussoSmerekaPolicy,
    SDFReinitializationEvidence,
    SDFReinitializationMethod,
    SurfaceDistanceTrustEvidence,
    SurfaceDistanceTrustPolicy,
)
from phydrax.geometry.simplicial import SegmentBVH, TriangleBVH, TriangleMesh


def _uv_sphere_mesh(
    longitudes: int = 16,
    latitudes: int = 10,
    *,
    radius: float = 1.0,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    source_id: str = "uv-sphere",
) -> TriangleMesh:
    cx, cy, cz = center
    vertices: list[tuple[float, float, float]] = [(cx, cy, cz + radius)]
    for row in range(1, latitudes):
        polar = np.pi * row / latitudes
        sin_p = float(np.sin(polar))
        cos_p = float(np.cos(polar))
        for col in range(longitudes):
            azimuth = 2.0 * np.pi * col / longitudes
            vertices.append(
                (
                    cx + radius * sin_p * float(np.cos(azimuth)),
                    cy + radius * sin_p * float(np.sin(azimuth)),
                    cz + radius * cos_p,
                )
            )
    vertices.append((cx, cy, cz - radius))
    faces: list[tuple[int, int, int]] = [
        (0, 1 + col, 1 + (col + 1) % longitudes) for col in range(longitudes)
    ]
    for row in range(latitudes - 2):
        for col in range(longitudes):
            a = 1 + row * longitudes + col
            b = 1 + row * longitudes + (col + 1) % longitudes
            faces.append((a, a + longitudes, b + longitudes))
            faces.append((a, b + longitudes, b))
    south = len(vertices) - 1
    base = 1 + (latitudes - 2) * longitudes
    for col in range(longitudes):
        faces.append((south, base + (col + 1) % longitudes, base + col))
    return TriangleMesh(
        np.asarray(vertices, dtype=np.float64),
        np.asarray(faces, dtype=np.int32),
        source_id=source_id,
    )


def _planar_patch_triangle_bvh() -> TriangleBVH:
    vertices = np.asarray(
        (
            (-0.5, -0.5, 0.0),
            (0.5, -0.5, 0.0),
            (0.5, 0.5, 0.0),
            (-0.5, 0.5, 0.0),
        ),
        dtype=np.float64,
    )
    faces = np.asarray(((0, 1, 2), (0, 2, 3)), dtype=np.int32)
    return TriangleBVH(TriangleMesh(vertices, faces, source_id="flat-patch"))


def _planar_segment_bvh() -> SegmentBVH:
    vertices = np.asarray(((-0.5, 0.0), (0.5, 0.0)), dtype=np.float64)
    edges = np.asarray(((0, 1),), dtype=np.int32)
    return SegmentBVH(vertices, edges)


def test_public_exports_and_non_trainable_roles() -> None:
    expected = (
        "BoundaryPatchBlendProfile",
        "ImplicitBoundaryPatchBlend",
        "RussoSmerekaPolicy",
        "SDFReinitializationEvidence",
        "SDFReinitializationMethod",
        "SurfaceDistanceTrustEvidence",
        "SurfaceDistanceTrustPolicy",
        "audit_surface_distance_trust",
        "reinitialize_sdf_exact",
        "reinitialize_sdf_pde",
    )
    for name in expected:
        assert name in G_implicit.__all__
        assert name in G.__all__
        assert getattr(G, name) is getattr(G_implicit, name)

    policy_a = RussoSmerekaPolicy(steps=25, cfl=0.4)
    policy_b = RussoSmerekaPolicy(steps=25, cfl=0.4)
    policy_c = RussoSmerekaPolicy(steps=30, cfl=0.4)
    assert policy_a.policy_id == policy_b.policy_id
    assert policy_a.policy_id != policy_c.policy_id

    blend = ImplicitBoundaryPatchBlend(_planar_segment_bvh(), 0.1, 0.4)
    trust_policy = SurfaceDistanceTrustPolicy(0.05, percentile=0.99)
    assert len(resolve_array_roles(policy_a).violations) == 0
    assert len(resolve_array_roles(blend).violations) == 0
    assert len(resolve_array_roles(trust_policy).violations) == 0
    assert SDFReinitializationMethod is not None
    assert BoundaryPatchBlendProfile is not None


def test_reinitialize_sdf_exact_ellipsoid_and_honest_certificate() -> None:
    ellipsoid = G.Ellipsoid((0.0, 0.0, 0.0), (0.7, 0.5, 0.4)).compile()
    assert ellipsoid.field_certificate.distance_semantics is DistanceSemantics.LEVEL_SET
    domain = np.asarray(((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)), dtype=np.float64)
    policy = AdaptiveImplicitSurfacePolicy(
        enclosure="interval",
        relative_cell_diameter=0.14,
    )
    # Arbitrary unstructured query points in batched shape (2, 4, 3): interior & exterior.
    query_points = np.asarray(
        (
            (
                (0.0, 0.0, 0.0),
                (0.2, 0.0, 0.0),
                (0.0, 0.15, 0.0),
                (0.0, 0.0, 0.1),
            ),
            (
                (0.95, 0.0, 0.0),
                (0.0, 0.85, 0.0),
                (0.0, 0.0, 0.75),
                (0.6, 0.6, 0.6),
            ),
        ),
        dtype=np.float64,
    )
    distances, evidence = reinitialize_sdf_exact(
        ellipsoid,
        query_points,
        domain=domain,
        discovery_policy=policy,
        source_id="ellipsoid-exact-reinit",
        sign="winding_number",
    )

    assert isinstance(evidence, SDFReinitializationEvidence)
    assert distances.shape == (2, 4)
    assert evidence.method == "exact_surface"
    assert int(evidence.iterations) == 0
    assert bool(evidence.accepted) is True
    assert float(evidence.zero_set_drift_max) < 1.0e-8
    assert float(evidence.eikonal_residual_l2) < 1.0e-3
    assert float(evidence.eikonal_residual_max) < 1.0e-2

    # Sign correctness inside vs outside the ellipsoid.
    dist_host = np.asarray(distances, dtype=np.float64)
    assert np.all(dist_host[0] < 0.0)
    assert np.all(dist_host[1] > 0.0)
    # Approximate distance along major axis (0.95, 0, 0) to surface at x=0.7 is ~0.25.
    assert abs(dist_host[1, 0] - 0.25) < 3.0e-2

    # Finite-difference Eikonal check at exterior query points.
    eps = 1.0e-5
    probe = np.asarray(((0.95, 0.1, -0.05), (-0.85, 0.2, 0.15)), dtype=np.float64)
    axes = np.eye(3, dtype=np.float64)
    stencil = np.concatenate(
        (
            probe[:, None, :] + eps * axes[None, :, :],
            probe[:, None, :] - eps * axes[None, :, :],
        ),
        axis=1,
    )
    stencil_vals, _ = reinitialize_sdf_exact(
        ellipsoid,
        stencil,
        domain=domain,
        discovery_policy=policy,
        source_id="ellipsoid-exact-reinit",
        sign="winding_number",
    )
    stencil_host = np.asarray(stencil_vals, dtype=np.float64)
    grad_fd = (stencil_host[:, :3] - stencil_host[:, 3:]) / (2.0 * eps)
    np.testing.assert_allclose(np.linalg.norm(grad_fd, axis=-1), 1.0, atol=1.0e-3)

    # Honest certificate checks: never claims ExactSDFEnclosureCertificate.
    cert = evidence.certificate
    assert cert.zero_set_accuracy is ZeroSetAccuracy.TOLERANCE_BOUND
    assert cert.sign_reliability is SignReliability.RELIABLE
    assert cert.distance_semantics is DistanceSemantics.APPROXIMATE
    assert cert.regularity is FieldRegularity.PIECEWISE_SMOOTH
    assert cert.validity_region == "declared_domain"
    assert cert.parameter_differentiable is False
    assert cert.provenance == ("reinitialize-sdf-exact:ellipsoid-exact-reinit",)
    with pytest.raises(ValueError, match="globally reliable exact signed-distance"):
        ExactSDFEnclosureCertificate(cert)


def test_reinitialize_sdf_exact_sampled_scaled_sphere_and_errors() -> None:
    scaled = G.Sphere((0.0, 0.0, 0.0), 0.6).scaled((1.2, 0.8, 1.0)).compile()
    domain = np.asarray(((-1.2, -1.2, -1.2), (1.2, 1.2, 1.2)), dtype=np.float64)
    policy = AdaptiveImplicitSurfacePolicy(
        enclosure="sampled",
        relative_cell_diameter=0.16,
    )
    probes = np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), dtype=np.float64)
    d_winding, ev_winding = reinitialize_sdf_exact(
        scaled,
        probes,
        domain=domain,
        discovery_policy=policy,
        source_id="scaled-sphere-sampled",
        sign="winding_number",
    )
    d_pseudo, _ = reinitialize_sdf_exact(
        scaled,
        probes,
        domain=domain,
        discovery_policy=policy,
        source_id="scaled-sphere-sampled",
        sign="pseudonormal",
    )
    assert ev_winding.certificate.zero_set_accuracy is ZeroSetAccuracy.APPROXIMATE
    np.testing.assert_allclose(np.asarray(d_winding), np.asarray(d_pseudo), atol=1.0e-10)
    assert float(d_winding[0]) < 0.0 < float(d_winding[1])

    # Empty domain (surface outside domain) raises ValueError.
    empty_domain = np.asarray(((2.0, 2.0, 2.0), (3.0, 3.0, 3.0)), dtype=np.float64)
    sphere = G.Sphere((0.0, 0.0, 0.0), 0.5).compile()
    with pytest.raises(ValueError, match="did not extract a mesh"):
        reinitialize_sdf_exact(
            sphere,
            probes,
            domain=empty_domain,
            discovery_policy=AdaptiveImplicitSurfacePolicy(relative_cell_diameter=0.25),
            source_id="empty-domain",
        )

    # Non-3D geometry refused.
    circle_2d = G.Circle((0.0, 0.0), 0.5).compile()
    with pytest.raises(ValueError, match="3D CompiledGeometry"):
        reinitialize_sdf_exact(
            circle_2d,
            probes,
            domain=domain,
            source_id="circle-2d",
        )

    # Non-finite or wrong-shape query points refused.
    with pytest.raises(ValueError, match="trailing dimension 3"):
        reinitialize_sdf_exact(
            sphere,
            np.zeros((4, 2), dtype=np.float64),
            domain=domain,
            source_id="bad-shape",
        )
    with pytest.raises(ValueError, match="finite"):
        reinitialize_sdf_exact(
            sphere,
            np.asarray(((0.0, np.nan, 0.0),), dtype=np.float64),
            domain=domain,
            source_id="nan-query",
        )


@pytest.mark.strict_jax
def test_reinitialize_sdf_pde_2d_jit_ellipse_and_active_mask() -> None:
    xs = jnp.linspace(-1.5, 1.5, 65, dtype=jnp.float64)
    ys = jnp.linspace(-1.5, 1.5, 65, dtype=jnp.float64)
    grid_x, grid_y = jnp.meshgrid(xs, ys, indexing="ij")
    h = float(xs[1] - xs[0])
    spacing = jnp.asarray((h, h), dtype=jnp.float64)
    phi0 = 2.5 * (jnp.sqrt((grid_x / 0.8) ** 2 + (grid_y / 0.5) ** 2) - 1.0)

    full_policy = RussoSmerekaPolicy(steps=80, cfl=0.45, eikonal_tolerance=5.0e-2)
    run_full = jax.jit(
        lambda field, sp: reinitialize_sdf_pde(field, sp, policy=full_policy)
    )
    phi_reinit, evidence = run_full(phi0, spacing)

    assert phi_reinit.shape == phi0.shape
    assert evidence.method == "russo_smereka_pde"
    assert int(evidence.iterations) == 80
    assert bool(evidence.accepted) is True
    assert float(evidence.eikonal_residual_l2) < 2.0e-2
    assert float(evidence.zero_set_drift_max) < 0.05 * h
    assert evidence.certificate.zero_set_accuracy is ZeroSetAccuracy.APPROXIMATE
    assert evidence.certificate.sign_reliability is SignReliability.LOCAL
    assert evidence.certificate.distance_semantics is DistanceSemantics.APPROXIMATE
    assert evidence.certificate.regularity is FieldRegularity.PIECEWISE_SMOOTH
    assert evidence.certificate.parameter_differentiable is False

    # Narrow-band active_mask works for both stretched (2.5x) and compressed (0.25x)
    # level sets under jax.jit, leaving inactive cells untouched.
    band_policy = RussoSmerekaPolicy(steps=20, cfl=0.45, eikonal_tolerance=5.0e-2)
    run_masked = jax.jit(
        lambda field, sp, m: reinitialize_sdf_pde(
            field, sp, policy=band_policy, active_mask=m
        )
    )
    for scale in (2.5, 0.25):
        raw = scale * (jnp.sqrt((grid_x / 0.8) ** 2 + (grid_y / 0.5) ** 2) - 1.0)
        approx_band = jnp.abs(raw) <= (scale * 5.0 * h)
        # Put extreme sentinel values outside the active mask to verify isolation.
        corrupted = jnp.where(approx_band, raw, jnp.asarray(1.0e6, dtype=jnp.float64))
        masked_out, masked_ev = run_masked(corrupted, spacing, approx_band)
        assert bool(masked_ev.accepted) is True
        assert float(masked_ev.eikonal_residual_l2) < 3.0e-2
        assert float(masked_ev.zero_set_drift_max) < 0.05 * h
        np.testing.assert_array_equal(
            np.asarray(masked_out)[~np.asarray(approx_band)],
            np.asarray(corrupted)[~np.asarray(approx_band)],
        )


@pytest.mark.strict_jax
def test_reinitialize_sdf_pde_3d_jit_and_exact_plane_fixed_point() -> None:
    # 3D distorted ellipsoid under jax.jit with anisotropic spacing.
    xs = jnp.linspace(-1.2, 1.2, 25, dtype=jnp.float64)
    ys = jnp.linspace(-1.0, 1.0, 21, dtype=jnp.float64)
    zs = jnp.linspace(-0.9, 0.9, 19, dtype=jnp.float64)
    gx, gy, gz = jnp.meshgrid(xs, ys, zs, indexing="ij")
    spacing = jnp.asarray(
        (xs[1] - xs[0], ys[1] - ys[0], zs[1] - zs[0]), dtype=jnp.float64
    )
    phi0 = 2.5 * (jnp.sqrt((gx / 0.7) ** 2 + (gy / 0.5) ** 2 + (gz / 0.4) ** 2) - 1.0)
    policy = RussoSmerekaPolicy(steps=45, cfl=0.45, eikonal_tolerance=8.0e-2)
    phi_3d, ev_3d = jax.jit(
        lambda field, sp: reinitialize_sdf_pde(field, sp, policy=policy)
    )(phi0, spacing)

    assert phi_3d.shape == phi0.shape
    assert bool(ev_3d.accepted) is True
    assert float(ev_3d.eikonal_residual_l2) < 8.0e-2
    assert float(ev_3d.zero_set_drift_max) < 0.1 * float(jnp.min(spacing))

    # Exact 2D axis-aligned planar SDF (pure outflow boundaries) is a fixed point.
    px = jnp.linspace(-1.0, 1.0, 21, dtype=jnp.float64)
    py = jnp.linspace(-1.0, 1.0, 21, dtype=jnp.float64)
    x2, y2 = jnp.meshgrid(px, py, indexing="ij")
    h2 = float(px[1] - px[0])
    plane = x2 - 0.17 + 0.0 * y2
    plane_out, plane_ev = reinitialize_sdf_pde(
        plane, h2, policy=RussoSmerekaPolicy(steps=20)
    )
    np.testing.assert_allclose(np.asarray(plane_out), np.asarray(plane), atol=1.0e-12)
    assert float(plane_ev.zero_set_drift_max) < 1.0e-12
    assert float(plane_ev.eikonal_residual_max) < 1.0e-12
    assert bool(plane_ev.accepted) is True


def test_russo_smereka_validation_errors() -> None:
    with pytest.raises(ValueError, match="positive"):
        RussoSmerekaPolicy(steps=0)
    with pytest.raises(ValueError, match="cfl"):
        RussoSmerekaPolicy(cfl=0.0)
    with pytest.raises(ValueError, match="cfl"):
        RussoSmerekaPolicy(cfl=0.55)
    with pytest.raises(ValueError, match="interface_tolerance"):
        RussoSmerekaPolicy(interface_tolerance=-1.0)
    with pytest.raises(ValueError, match="eikonal_tolerance"):
        RussoSmerekaPolicy(eikonal_tolerance=0.0)

    with pytest.raises(ValueError, match="2D or 3D"):
        reinitialize_sdf_pde(jnp.zeros((5,), dtype=jnp.float64), 0.1)
    with pytest.raises(ValueError, match="at least 3"):
        reinitialize_sdf_pde(jnp.zeros((2, 5), dtype=jnp.float64), 0.1)
    with pytest.raises(ValueError, match="positive"):
        reinitialize_sdf_pde(jnp.zeros((5, 5), dtype=jnp.float64), -0.1)
    with pytest.raises(ValueError, match="active_mask"):
        reinitialize_sdf_pde(
            jnp.zeros((5, 5), dtype=jnp.float64),
            0.1,
            active_mask=jnp.ones((4, 5), dtype=jnp.bool_),
        )


@pytest.mark.parametrize(
    "profile",
    ("cubic_smoothstep", "quintic_smoothstep"),
    ids=("cubic", "quintic"),
)
def test_implicit_boundary_patch_blend_2d_segment_bvh(
    profile: BoundaryPatchBlendProfile,
) -> None:
    bvh = _planar_segment_bvh()
    r_in, r_out = 0.2, 0.8
    blend = ImplicitBoundaryPatchBlend(bvh, r_in, r_out, profile=profile)

    # Distances from segment [(-0.5, 0), (0.5, 0)] at x=0 are simply |y|.
    ys = jnp.asarray((0.0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1.2), dtype=jnp.float64)
    points = jnp.stack((jnp.zeros_like(ys), ys), axis=-1)
    w = eqx.filter_jit(blend.weights)(points)
    w_pytree = jax.jit(lambda b, pts: b.weights(pts))(blend, points)
    np.testing.assert_array_equal(np.asarray(w), np.asarray(w_pytree))

    t = np.clip((np.asarray(ys) - r_in) / (r_out - r_in), 0.0, 1.0)
    expected_w = (
        3.0 * t**2 - 2.0 * t**3
        if profile == "cubic_smoothstep"
        else 6.0 * t**5 - 15.0 * t**4 + 10.0 * t**3
    )
    np.testing.assert_allclose(np.asarray(w), expected_w, atol=1.0e-14)

    s_ref = jnp.asarray(np.linspace(-1.0, 1.0, ys.shape[0]), dtype=jnp.float64)
    s_design = jnp.asarray(np.linspace(2.0, -3.0, ys.shape[0]), dtype=jnp.float64)
    blended = eqx.filter_jit(blend.blend)(points, s_ref, s_design)

    # Exact s_ref inside r_in and exact s_design outside r_out.
    np.testing.assert_array_equal(np.asarray(blended[:3]), np.asarray(s_ref[:3]))
    np.testing.assert_array_equal(np.asarray(blended[6:]), np.asarray(s_design[6:]))

    # Exact gradient wrt design_values: 0 inside r_in, 1 outside r_out, w in band.
    grad_design = jax.jit(
        jax.grad(lambda design: jnp.sum(blend.blend(points, s_ref, design)))
    )(s_design)
    np.testing.assert_array_equal(np.asarray(grad_design[:3]), np.zeros((3,)))
    np.testing.assert_array_equal(np.asarray(grad_design[6:]), np.ones((2,)))
    np.testing.assert_allclose(np.asarray(grad_design), expected_w, atol=1.0e-14)

    # Check spatial C1 (and C2 for quintic) smoothness near r_in and r_out.
    def weight_at_y(y_val: jax.Array) -> jax.Array:
        return blend.weights(jnp.stack((jnp.asarray(0.0, dtype=jnp.float64), y_val)))

    dw_dy = jax.grad(weight_at_y)
    eps = 1.0e-4
    assert abs(float(dw_dy(jnp.asarray(r_in + eps, dtype=jnp.float64)))) < 2.0e-3
    assert abs(float(dw_dy(jnp.asarray(r_out - eps, dtype=jnp.float64)))) < 2.0e-3
    if profile == "quintic_smoothstep":
        d2w_dy2 = jax.grad(dw_dy)
        assert abs(float(d2w_dy2(jnp.asarray(r_in + eps, dtype=jnp.float64)))) < 3.0e-2
        assert abs(float(d2w_dy2(jnp.asarray(r_out - eps, dtype=jnp.float64)))) < 3.0e-2


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "profile",
    ("cubic_smoothstep", "quintic_smoothstep"),
    ids=("cubic", "quintic"),
)
def test_implicit_boundary_patch_blend_3d_triangle_bvh_and_certificate(
    profile: BoundaryPatchBlendProfile,
) -> None:
    bvh = _planar_patch_triangle_bvh()
    r_in, r_out = 0.15, 0.55
    blend = ImplicitBoundaryPatchBlend(bvh, r_in, r_out, profile=profile)

    zs = jnp.asarray((0.0, 0.1, 0.15, 0.35, 0.55, 0.9), dtype=jnp.float64)
    points = jnp.stack((jnp.zeros_like(zs), jnp.zeros_like(zs), zs), axis=-1)
    s_ref = jnp.asarray((-0.4, -0.2, 0.0, 0.2, 0.4, 0.6), dtype=jnp.float64)
    s_design = jnp.asarray((1.1, 1.2, 1.3, 1.4, 1.5, 1.6), dtype=jnp.float64)

    blended = blend.blend(points, s_ref, s_design)
    np.testing.assert_array_equal(np.asarray(blended[:3]), np.asarray(s_ref[:3]))
    np.testing.assert_array_equal(np.asarray(blended[4:]), np.asarray(s_design[4:]))
    assert float(blended[3]) == pytest.approx(0.5 * (0.2 + 1.4), abs=1.0e-14)

    grad_design = jax.grad(lambda design: jnp.sum(blend.blend(points, s_ref, design)))(
        s_design
    )
    np.testing.assert_array_equal(np.asarray(grad_design[:3]), np.zeros((3,)))
    np.testing.assert_array_equal(np.asarray(grad_design[4:]), np.ones((2,)))
    assert float(grad_design[3]) == pytest.approx(0.5, abs=1.0e-14)

    # Honest certificate downgrade.
    exact_cert = exact_signed_distance_certificate(smooth=True)
    blended_cert = blend.certificate(exact_cert, exact_cert)
    assert blended_cert.distance_semantics is DistanceSemantics.LEVEL_SET
    assert blended_cert.regularity is FieldRegularity.PIECEWISE_SMOOTH
    assert blended_cert.safe_step_factor is None
    assert blended_cert.lipschitz_upper_bound is None
    assert blended_cert.evaluation_error is None
    assert blended_cert.topology_identity is None
    assert f"implicit-boundary-patch-blend:{profile}:{blend.blend_id}" in (
        blended_cert.provenance
    )

    approx_cert = FieldCertificate(
        zero_set_accuracy=ZeroSetAccuracy.APPROXIMATE,
        sign_reliability=SignReliability.LOCAL,
        distance_semantics=DistanceSemantics.APPROXIMATE,
        regularity=FieldRegularity.NONSMOOTH,
        safe_step_factor=None,
        validity_region="declared_domain",
        parameter_differentiable=False,
    )
    degraded = blend.certificate(exact_cert, approx_cert)
    assert degraded.zero_set_accuracy is ZeroSetAccuracy.APPROXIMATE
    assert degraded.sign_reliability is SignReliability.LOCAL
    assert degraded.regularity is FieldRegularity.NONSMOOTH
    assert degraded.parameter_differentiable is False
    assert degraded.validity_region == "common_validity_region"


def test_implicit_boundary_patch_blend_validation_errors() -> None:
    bvh = _planar_segment_bvh()
    with pytest.raises(ValueError, match="non-negative"):
        ImplicitBoundaryPatchBlend(bvh, -0.1, 0.5)
    with pytest.raises(ValueError, match="strictly greater"):
        ImplicitBoundaryPatchBlend(bvh, 0.5, 0.5)
    with pytest.raises(ValueError, match="profile"):
        ImplicitBoundaryPatchBlend(bvh, 0.1, 0.5, profile="linear")  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        ImplicitBoundaryPatchBlend("not-a-bvh", 0.1, 0.5)  # ty: ignore[invalid-argument-type]

    blend = ImplicitBoundaryPatchBlend(bvh, 0.1, 0.5)
    pts = jnp.zeros((4, 2), dtype=jnp.float64)
    with pytest.raises(ValueError, match="matching query points"):
        blend.blend(
            pts, jnp.zeros((3,), dtype=jnp.float64), jnp.zeros((4,), dtype=jnp.float64)
        )


def test_surface_distance_trust_guard_shift_and_certified_hausdorff() -> None:
    reference = _uv_sphere_mesh(longitudes=8, latitudes=5, source_id="ref-sphere")
    ref_verts = np.asarray(reference.vertices, dtype=np.float64)
    ref_faces = np.asarray(reference.faces, dtype=np.int32)

    # Identical meshes accepted with near-zero distance and exact zero Hausdorff.
    ident_ev = audit_surface_distance_trust(
        reference,
        reference,
        policy=SurfaceDistanceTrustPolicy(
            1.0e-12, percentile=0.99, certify_hausdorff_bounds=True
        ),
    )
    assert isinstance(ident_ev, SurfaceDistanceTrustEvidence)
    assert ident_ev.accepted is True
    assert ident_ev.hausdorff_certified is True
    assert ident_ev.percentile_distance <= 1.0e-14
    assert ident_ev.hausdorff_lower == 0.0
    assert ident_ev.hausdorff_upper == 0.0

    # Small rigid shift accepted on both D_99 and certified Hausdorff.
    small_shift = TriangleMesh(
        ref_verts + np.asarray((0.02, 0.0, 0.0), dtype=np.float64),
        ref_faces,
        source_id="small-shift",
    )
    strict_policy = SurfaceDistanceTrustPolicy(
        0.05,
        percentile=0.99,
        max_hausdorff_distance=0.05,
    )
    small_ev = audit_surface_distance_trust(small_shift, reference, policy=strict_policy)
    assert small_ev.accepted is True
    assert small_ev.hausdorff_certified is True
    assert small_ev.percentile_distance <= 0.02 + 1.0e-12
    assert 0.018 <= small_ev.hausdorff_lower <= 0.02 + 1.0e-12
    assert 0.02 - 1.0e-12 <= small_ev.hausdorff_upper <= 0.025

    # Large rigid shift rejected on D_99 and certified Hausdorff.
    large_shift = TriangleMesh(
        ref_verts + np.asarray((0.25, 0.0, 0.0), dtype=np.float64),
        ref_faces,
        source_id="large-shift",
    )
    large_ev = audit_surface_distance_trust(large_shift, reference, policy=strict_policy)
    assert large_ev.accepted is False
    assert large_ev.hausdorff_certified is True
    assert large_ev.percentile_distance > 0.20
    assert large_ev.hausdorff_lower >= 0.23
    assert large_ev.hausdorff_upper >= 0.25 - 1.0e-12

    # Localized spike on a single equatorial vertex (valence 6 => 7/90 samples < 10%):
    # passes D_90 without Hausdorff limit, but is caught and rejected by certified
    # directed_distance_bounds Hausdorff bound!
    spiked_verts = ref_verts.copy()
    eq_index = 1 + 8
    spiked_verts[eq_index] = spiked_verts[eq_index] * 1.30
    spiked_mesh = TriangleMesh(spiked_verts, ref_faces, source_id="spiked-sphere")

    percentile_only_policy = SurfaceDistanceTrustPolicy(
        0.05,
        percentile=0.90,
        certify_hausdorff_bounds=False,
    )
    spike_percentile_ev = audit_surface_distance_trust(
        spiked_mesh, reference, policy=percentile_only_policy
    )
    assert spike_percentile_ev.hausdorff_certified is False
    assert spike_percentile_ev.percentile_distance < 0.05
    assert spike_percentile_ev.accepted is True

    hausdorff_guarded_policy = SurfaceDistanceTrustPolicy(
        0.05,
        percentile=0.90,
        max_hausdorff_distance=0.10,
    )
    spike_hausdorff_ev = audit_surface_distance_trust(
        spiked_mesh, reference, policy=hausdorff_guarded_policy
    )
    assert spike_hausdorff_ev.hausdorff_certified is True
    assert spike_hausdorff_ev.percentile_distance < 0.05
    assert spike_hausdorff_ev.hausdorff_lower >= 0.20
    assert spike_hausdorff_ev.hausdorff_upper >= 0.30 - 1.0e-12
    assert spike_hausdorff_ev.accepted is False


def test_surface_distance_trust_validation_errors() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        SurfaceDistanceTrustPolicy(-0.01)
    with pytest.raises(ValueError, match="percentile"):
        SurfaceDistanceTrustPolicy(0.05, percentile=0.0)
    with pytest.raises(ValueError, match="percentile"):
        SurfaceDistanceTrustPolicy(0.05, percentile=1.1)
    with pytest.raises(ValueError, match="max_hausdorff_distance"):
        SurfaceDistanceTrustPolicy(0.05, max_hausdorff_distance=-0.1)
    with pytest.raises(TypeError, match="bool"):
        SurfaceDistanceTrustPolicy(0.05, certify_hausdorff_bounds="yes")  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    "profile",
    ("cubic_smoothstep", "quintic_smoothstep"),
    ids=("cubic", "quintic"),
)
@pytest.mark.parametrize("inner_radius", (0.0, 0.15), ids=("r_in_zero", "r_in_pos"))
def test_implicit_boundary_patch_blend_2d_zero_distance_grad_finite(
    profile: BoundaryPatchBlendProfile,
    inner_radius: float,
) -> None:
    blend = ImplicitBoundaryPatchBlend(
        _planar_segment_bvh(), inner_radius, 0.5, profile=profile
    )
    on_patch = jnp.asarray((0.0, 0.0), dtype=jnp.float64)
    on_vertex = jnp.asarray((0.5, 0.0), dtype=jnp.float64)
    in_band = jnp.asarray((0.0, 0.3), dtype=jnp.float64)
    grad_fn = jax.jit(jax.grad(lambda pts: blend.weights(pts)))
    grad_patch = grad_fn(on_patch)
    grad_vertex = grad_fn(on_vertex)
    grad_band = grad_fn(in_band)
    assert bool(jnp.all(jnp.isfinite(grad_patch)))
    assert bool(jnp.all(jnp.isfinite(grad_vertex)))
    assert bool(jnp.all(jnp.isfinite(grad_band)))
    np.testing.assert_array_equal(
        np.asarray(grad_patch), np.zeros_like(np.asarray(on_patch))
    )
    np.testing.assert_array_equal(
        np.asarray(grad_vertex), np.zeros_like(np.asarray(on_vertex))
    )
    assert float(jnp.linalg.norm(grad_band)) > 0.0


@pytest.mark.parametrize(
    "profile",
    ("cubic_smoothstep", "quintic_smoothstep"),
    ids=("cubic", "quintic"),
)
@pytest.mark.parametrize("inner_radius", (0.0, 0.15), ids=("r_in_zero", "r_in_pos"))
def test_implicit_boundary_patch_blend_3d_zero_distance_grad_finite(
    profile: BoundaryPatchBlendProfile,
    inner_radius: float,
) -> None:
    blend = ImplicitBoundaryPatchBlend(
        _planar_patch_triangle_bvh(), inner_radius, 0.5, profile=profile
    )
    on_patch = jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float64)
    on_vertex = jnp.asarray((0.5, 0.5, 0.0), dtype=jnp.float64)
    in_band = jnp.asarray((0.0, 0.0, 0.3), dtype=jnp.float64)
    grad_fn = jax.jit(jax.grad(lambda pts: blend.weights(pts)))
    grad_patch = grad_fn(on_patch)
    grad_vertex = grad_fn(on_vertex)
    grad_band = grad_fn(in_band)
    assert bool(jnp.all(jnp.isfinite(grad_patch)))
    assert bool(jnp.all(jnp.isfinite(grad_vertex)))
    assert bool(jnp.all(jnp.isfinite(grad_band)))
    np.testing.assert_array_equal(
        np.asarray(grad_patch), np.zeros_like(np.asarray(on_patch))
    )
    np.testing.assert_array_equal(
        np.asarray(grad_vertex), np.zeros_like(np.asarray(on_vertex))
    )
    assert float(jnp.linalg.norm(grad_band)) > 0.0


@pytest.mark.strict_jax
def test_reinitialize_sdf_pde_empty_border_mask_and_inf_spacing_fail_closed() -> None:
    xs = jnp.linspace(-1.0, 1.0, 9, dtype=jnp.float64)
    gx, gy = jnp.meshgrid(xs, xs, indexing="ij")
    phi0 = gx - 0.1 + 0.0 * gy
    h = jnp.asarray(float(xs[1] - xs[0]), dtype=jnp.float64)
    policy = RussoSmerekaPolicy(steps=8)

    run = jax.jit(
        lambda field, sp, mask: reinitialize_sdf_pde(
            field, sp, policy=policy, active_mask=mask
        )
    )

    empty_mask = jnp.zeros(phi0.shape, dtype=jnp.bool_)
    out_empty, ev_empty = run(phi0, h, empty_mask)
    assert bool(ev_empty.accepted) is False
    assert bool(jnp.isnan(ev_empty.eikonal_residual_l2))
    assert bool(jnp.isnan(ev_empty.eikonal_residual_max))
    np.testing.assert_array_equal(np.asarray(out_empty), np.asarray(phi0))

    border_mask = jnp.ones(phi0.shape, dtype=jnp.bool_).at[1:-1, 1:-1].set(False)
    out_border, ev_border = run(phi0, h, border_mask)
    assert bool(ev_border.accepted) is False
    assert bool(jnp.isnan(ev_border.eikonal_residual_l2))
    assert bool(jnp.isnan(ev_border.eikonal_residual_max))
    assert bool(jnp.all(jnp.isfinite(out_border)))

    full_mask = jnp.ones(phi0.shape, dtype=jnp.bool_)
    inf_spacing = jnp.asarray(jnp.inf, dtype=jnp.float64)
    out_inf, ev_inf = run(phi0, inf_spacing, full_mask)
    assert bool(ev_inf.accepted) is False
    assert bool(jnp.all(jnp.isfinite(out_inf)))


def test_reinitialize_sdf_exact_small_scale_invariance_and_unaccepted_certificate() -> (
    None
):
    radius = 5.0e-7
    sphere = G.Sphere((0.0, 0.0, 0.0), radius).compile()
    domain = np.asarray(
        ((-1.0e-6, -1.0e-6, -1.0e-6), (1.0e-6, 1.0e-6, 1.0e-6)), dtype=np.float64
    )
    policy = AdaptiveImplicitSurfacePolicy(
        enclosure="interval",
        relative_cell_diameter=0.10,
    )
    probes = np.asarray(((0.0, 0.0, 0.0), (8.0e-7, 0.0, 0.0)), dtype=np.float64)
    distances, evidence = reinitialize_sdf_exact(
        sphere,
        probes,
        domain=domain,
        discovery_policy=policy,
        source_id="micro-sphere",
        sign="winding_number",
    )
    assert bool(evidence.accepted) is True
    assert float(evidence.eikonal_residual_max) < 1.0e-2
    assert evidence.certificate.zero_set_accuracy is ZeroSetAccuracy.TOLERANCE_BOUND
    assert evidence.certificate.sign_reliability is SignReliability.RELIABLE
    assert float(distances[0]) == pytest.approx(-radius, rel=1.0e-1)
    assert float(distances[1]) == pytest.approx(3.0e-7, rel=1.0e-1)

    # Unaccepted interval-enclosed reinitialization (eikonal residual exceeds tolerance
    # across the thin slab medial plane) MUST downgrade zero_set_accuracy to APPROXIMATE.
    thin_box = G.Box((0.0, 0.0, 0.0), (0.6, 0.6, 0.004)).compile()
    _, thin_ev = reinitialize_sdf_exact(
        thin_box,
        np.asarray(((0.0, 0.0, 0.0), (0.9, 0.0, 0.0)), dtype=np.float64),
        domain=np.asarray(((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)), dtype=np.float64),
        discovery_policy=AdaptiveImplicitSurfacePolicy(
            enclosure="interval",
            relative_cell_diameter=0.25,
            allow_nonsmooth_field=True,
        ),
        source_id="thin-box-unaccepted",
    )
    assert bool(thin_ev.accepted) is False
    assert float(thin_ev.eikonal_residual_max) > 1.0e-2
    assert thin_ev.certificate.zero_set_accuracy is ZeroSetAccuracy.APPROXIMATE
    assert thin_ev.certificate.sign_reliability is SignReliability.LOCAL
