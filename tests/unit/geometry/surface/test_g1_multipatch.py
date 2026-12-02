#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.geometry.brep._certified_approximation import CertifiedApproximationPolicy
from phydrax.geometry.brep._patches import BSplineSurfacePatch
from phydrax.geometry.surface._g1_multipatch import (
    biquintic_patches_from_coefficients,
    BiquinticGluingBasis,
    BiquinticGluingConstraints,
    ExtraordinaryCornerBoundary,
    G1PatchStatus,
    GluingContinuity,
    PatchEdge,
    PatchTopologyError,
    PatchVertexKind,
    PreparedHalfEdgePatchTopology,
    synthesize_extraordinary_corner_cap,
    UnsupportedG1TopologyError,
)


def _two_patch_topology() -> Any:
    return PreparedHalfEdgePatchTopology(
        ("left", "right"),
        (
            ("a", "b", "e", "d"),
            ("b", "c", "f", "e"),
        ),
    )


def _planar_two_patch_coefficients() -> Any:
    parameter = jnp.linspace(0.0, 1.0, 6)
    u, v = jnp.meshgrid(parameter, parameter, indexing="ij")
    zero = jnp.zeros_like(u)
    left = jnp.stack((u, v, zero), axis=-1)
    right = jnp.stack((1.0 + u, v, zero), axis=-1)
    return jnp.stack((left, right))


def test_two_patch_shared_edge_has_canonical_reversed_halfedge_orientation() -> None:
    topology = _two_patch_topology()
    shared = np.asarray(topology.shared_halfedges)[0]

    assert topology.patch_labels == ("left", "right")
    assert tuple(np.asarray(topology.halfedge_orientation)[shared]) == (1, -1)
    assert tuple(np.asarray(topology.halfedge_local_edges)[shared]) == (
        int(PatchEdge.U_MAX),
        int(PatchEdge.U_MIN),
    )
    assert np.asarray(topology.halfedge_twins)[shared[0]] == shared[1]
    assert np.asarray(topology.halfedge_twins)[shared[1]] == shared[0]

    constraints = BiquinticGluingConstraints(topology, GluingContinuity.G0)
    residual = constraints.residual(_planar_two_patch_coefficients())
    assert constraints.constraint_count == 6
    assert jnp.allclose(residual, 0.0)


def test_g0_and_g1_constraints_and_sampled_seam_jets_vanish_for_planar_join() -> None:
    topology = _two_patch_topology()
    coefficients = _planar_two_patch_coefficients()
    g0 = BiquinticGluingConstraints(topology, GluingContinuity.G0)
    g1 = BiquinticGluingConstraints(topology, GluingContinuity.G1)

    assert g0.status is G1PatchStatus.SUPPORTED
    assert g1.status is G1PatchStatus.SUPPORTED
    assert jnp.allclose(g0.residual(coefficients), 0.0)
    assert jnp.allclose(g1.residual(coefficients), 0.0)

    evidence = g1.seam_evidence(
        coefficients,
        jnp.asarray([0.0, 0.13, 0.5, 0.81, 1.0]),
        tolerance=2.0e-6,
    )
    assert evidence.path_supported
    assert evidence.finite
    assert evidence.g0_geometry_accepted
    assert evidence.g1_geometry_accepted
    assert evidence.value_residual.shape == (1, 5, 3)
    assert evidence.tangent_residual.shape == (1, 5, 3)
    assert evidence.transverse_residual.shape == (1, 5, 3)
    assert evidence.maximum_value_residual == pytest.approx(0.0, abs=2.0e-6)
    assert evidence.maximum_first_derivative_residual == pytest.approx(0.0, abs=2.0e-6)


def test_regular_four_patch_vertex_is_supported() -> None:
    topology = PreparedHalfEdgePatchTopology(
        ("lower_left", "lower_right", "upper_left", "upper_right"),
        (
            ("a", "b", "e", "d"),
            ("b", "c", "f", "e"),
            ("d", "e", "h", "g"),
            ("e", "f", "i", "h"),
        ),
    )

    center = topology.vertex_labels.index("e")
    assert topology.vertex_kind("e") is PatchVertexKind.REGULAR_INTERIOR
    assert np.asarray(topology.vertex_valence)[center] == 4
    assert topology.status is G1PatchStatus.SUPPORTED
    assert topology.unsupported_vertex_labels == ()
    assert (
        BiquinticGluingConstraints(topology, GluingContinuity.G1).status
        is G1PatchStatus.SUPPORTED
    )


def test_extraordinary_boundary_vertex_is_classified_and_g1_basis_fails_closed() -> None:
    topology = PreparedHalfEdgePatchTopology(
        ("lower_left", "right", "upper"),
        (
            ("a", "b", "x", "d"),
            ("b", "c", "e", "x"),
            ("d", "x", "g", "f"),
        ),
    )
    constraints = BiquinticGluingConstraints(topology, GluingContinuity.G1)

    assert topology.vertex_kind("x") is PatchVertexKind.EXTRAORDINARY_BOUNDARY
    assert topology.status is G1PatchStatus.EXTRAORDINARY_BOUNDARY_UNSUPPORTED
    assert topology.unsupported_vertex_labels == ("x",)
    assert constraints.status is G1PatchStatus.EXTRAORDINARY_BOUNDARY_UNSUPPORTED
    with pytest.raises(UnsupportedG1TopologyError) as captured:
        BiquinticGluingBasis(constraints)
    assert captured.value.status is G1PatchStatus.EXTRAORDINARY_BOUNDARY_UNSUPPORTED
    assert captured.value.unsupported_vertex_labels == ("x",)


def test_native_nullspace_reconstructs_and_projects_g1_coefficients() -> None:
    constraints = BiquinticGluingConstraints(_two_patch_topology(), GluingContinuity.G1)
    basis = BiquinticGluingBasis(constraints, relative_rank_tolerance=1.0e-6)

    assert basis.rank == 12
    assert basis.nullity == 60
    assert basis.nullspace_residual < 2.0e-5

    free = jnp.linspace(-0.75, 1.25, basis.nullity * 2).reshape((basis.nullity, 2))
    reconstructed = basis.reconstruct(free)
    assert reconstructed.shape == (2, 6, 6, 2)
    assert jnp.max(jnp.abs(constraints.residual(reconstructed))) < 2.0e-5
    assert jnp.allclose(basis.coordinates(reconstructed), free, atol=2.0e-5)

    raw = jnp.sin(jnp.arange(2 * 6 * 6 * 2, dtype="float64")).reshape((2, 6, 6, 2))
    projection = basis.project(raw)
    assert projection.finite
    assert projection.coefficients.shape == raw.shape
    assert jnp.max(jnp.abs(projection.residual_after)) < 2.0e-5
    assert jnp.max(jnp.abs(projection.residual_after)) < jnp.max(
        jnp.abs(projection.residual_before)
    )


def test_malformed_shared_edge_orientation_is_rejected_before_preparation() -> None:
    with pytest.raises(PatchTopologyError, match="opposite") as captured:
        PreparedHalfEdgePatchTopology(
            ("first", "second"),
            (
                ("a", "b", "c", "d"),
                ("a", "b", "f", "e"),
            ),
        )
    assert captured.value.status is G1PatchStatus.MALFORMED_TOPOLOGY


def _bernstein_eval_1d(controls: np.ndarray, parameter: float) -> np.ndarray:
    degree = controls.shape[0] - 1
    weights = np.asarray(
        [
            math.comb(degree, index)
            * (parameter**index)
            * ((1.0 - parameter) ** (degree - index))
            for index in range(degree + 1)
        ],
        dtype=np.float64,
    )
    return np.einsum("i,ic->c", weights, controls)


def _bernstein_eval_2d(patch: np.ndarray, u: float, v: float) -> np.ndarray:
    du = patch.shape[0] - 1
    dv = patch.shape[1] - 1
    bu = np.asarray(
        [math.comb(du, i) * (u**i) * ((1.0 - u) ** (du - i)) for i in range(du + 1)],
        dtype=np.float64,
    )
    bv = np.asarray(
        [math.comb(dv, j) * (v**j) * ((1.0 - v) ** (dv - j)) for j in range(dv + 1)],
        dtype=np.float64,
    )
    return np.einsum("i,j,ijc->c", bu, bv, patch)


def _unequal_radius_box_corner(
    radii: tuple[float, float, float] = (0.4, 0.75, 1.15),
) -> tuple[np.ndarray, np.ndarray]:
    kappa = 4.0 * (math.sqrt(2.0) - 1.0) / 3.0

    def quarter_arc(start: np.ndarray, end: np.ndarray) -> np.ndarray:
        return np.asarray(
            [start, start + kappa * end, end + kappa * start, end], dtype=np.float64
        )

    base = np.stack(
        (
            quarter_arc(
                np.asarray([1.0, 0.0, 0.0], dtype=np.float64),
                np.asarray([0.0, 1.0, 0.0], dtype=np.float64),
            ),
            quarter_arc(
                np.asarray([0.0, 1.0, 0.0], dtype=np.float64),
                np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
            ),
            quarter_arc(
                np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
                np.asarray([1.0, 0.0, 0.0], dtype=np.float64),
            ),
        ),
        axis=0,
    )
    scales = np.asarray(radii, dtype=np.float64)
    curves = base * scales[None, None, :]
    cross = np.stack(
        (
            np.tile(np.asarray([0.0, 0.0, -1.0], dtype=np.float64), (4, 1)),
            np.tile(np.asarray([-1.0, 0.0, 0.0], dtype=np.float64), (4, 1)),
            np.tile(np.asarray([0.0, -1.0, 0.0], dtype=np.float64), (4, 1)),
        ),
        axis=0,
    )
    return curves, cross


def _asymmetric_surface_loop(
    radii: tuple[float, ...], degree: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    side_count = len(radii)

    def surface_jet(x: float, y: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z = -0.3 * x**2 - 0.15 * x * y - 0.45 * y**2 + 0.08 * x**3 - 0.05 * y**3
        gx = np.asarray([1.0, 0.0, -0.6 * x - 0.15 * y + 0.24 * x**2], dtype=np.float64)
        gy = np.asarray([0.0, 1.0, -0.15 * x - 0.9 * y - 0.15 * y**2], dtype=np.float64)
        return np.asarray([x, y, z], dtype=np.float64), gx, gy

    vertices = [
        np.asarray(
            [
                radii[k] * math.cos(2.0 * math.pi * k / side_count),
                radii[k] * math.sin(2.0 * math.pi * k / side_count),
            ],
            dtype=np.float64,
        )
        for k in range(side_count)
    ]
    nodes = np.linspace(0.0, 1.0, degree + 1, dtype=np.float64)
    vandermonde = np.asarray(
        [
            [
                math.comb(degree, i) * (t**i) * ((1.0 - t) ** (degree - i))
                for i in range(degree + 1)
            ]
            for t in nodes
        ],
        dtype=np.float64,
    )
    curves: list[np.ndarray] = []
    tangents: list[np.ndarray] = []
    for k in range(side_count):
        p0, p1 = vertices[k], vertices[(k + 1) % side_count]
        edge = p1 - p0
        outward = np.asarray([edge[1], -edge[0]], dtype=np.float64) / np.linalg.norm(edge)
        b_samples: list[np.ndarray] = []
        t_samples: list[np.ndarray] = []
        for s in nodes:
            xy = (1.0 - float(s)) * p0 + float(s) * p1
            pt, gx, gy = surface_jet(float(xy[0]), float(xy[1]))
            b_samples.append(pt)
            t_samples.append(outward[0] * gx + outward[1] * gy)
        curves.append(np.linalg.solve(vandermonde, np.stack(b_samples, axis=0)))
        tangents.append(np.linalg.solve(vandermonde, np.stack(t_samples, axis=0)))
    return np.stack(curves, axis=0), np.stack(tangents, axis=0)


def _assert_patches_match_coefficients_and_seams(
    patches: tuple[BSplineSurfacePatch, ...],
    coefficients: np.ndarray,
    boundary_curves: np.ndarray,
    cross_derivatives: np.ndarray,
    *,
    position_limit: float,
    angle_limit: float,
    jacobian_lower_bound: float,
) -> None:
    side_count = len(patches)
    assert coefficients.shape == (side_count, 6, 6, 3)
    sample_uv = jnp.asarray(
        [[0.0, 0.0], [0.23, 0.41], [0.5, 0.5], [0.77, 0.19], [1.0, 1.0]],
        dtype=jnp.float64,
    )
    for k, patch in enumerate(patches):
        evaluated = np.asarray(patch.evaluate(sample_uv), dtype=np.float64)
        expected = np.stack(
            [
                _bernstein_eval_2d(coefficients[k], float(uv[0]), float(uv[1]))
                for uv in np.asarray(sample_uv, dtype=np.float64)
            ],
            axis=0,
        )
        assert np.max(np.abs(evaluated - expected)) < 1.0e-12

    # Independently sample internal spokes and outer boundaries via BSplineSurfacePatch.
    deg_b = boundary_curves.shape[1] - 1
    db_mat = np.zeros((deg_b, deg_b + 1), dtype=np.float64)
    for i in range(deg_b):
        db_mat[i, i] = -float(deg_b)
        db_mat[i, i + 1] = float(deg_b)

    for k in range(side_count):
        kp1 = (k + 1) % side_count
        jac_k = jax.jacfwd(patches[k].evaluate)
        jac_kp1 = jax.jacfwd(patches[kp1].evaluate)
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            uv_l = jnp.asarray([0.0, t], dtype=jnp.float64)
            uv_r = jnp.asarray([t, 0.0], dtype=jnp.float64)
            pl = np.asarray(patches[k].evaluate(uv_l), dtype=np.float64)
            pr = np.asarray(patches[kp1].evaluate(uv_r), dtype=np.float64)
            assert float(np.linalg.norm(pl - pr)) <= position_limit + 1.0e-13
            jl = np.asarray(jac_k(uv_l), dtype=np.float64)
            jr = np.asarray(jac_kp1(uv_r), dtype=np.float64)
            nl = np.cross(jl[:, 0], jl[:, 1])
            nr = np.cross(jr[:, 0], jr[:, 1])
            assert float(np.linalg.norm(nl)) >= jacobian_lower_bound - 1.0e-12
            angle = math.atan2(
                float(np.linalg.norm(np.cross(nl, nr))), float(np.dot(nl, nr))
            )
            assert angle <= angle_limit + 1.0e-12

        bp_k = db_mat @ boundary_curves[k]
        for s in (0.0, 0.2, 0.5, 0.8, 1.0):
            target_pt = _bernstein_eval_1d(boundary_curves[k], s)
            target_n = np.cross(
                _bernstein_eval_1d(cross_derivatives[k], s),
                _bernstein_eval_1d(bp_k, s),
            )
            if s <= 0.5:
                uv = jnp.asarray([1.0 - 2.0 * s, 1.0], dtype=jnp.float64)
                pt = np.asarray(patches[k].evaluate(uv), dtype=np.float64)
                jmat = np.asarray(jac_k(uv), dtype=np.float64)
            else:
                uv = jnp.asarray([1.0, 2.0 * s - 1.0], dtype=jnp.float64)
                pt = np.asarray(patches[kp1].evaluate(uv), dtype=np.float64)
                jmat = np.asarray(jac_kp1(uv), dtype=np.float64)
            assert float(np.linalg.norm(pt - target_pt)) <= position_limit + 1.0e-13
            ns = np.cross(jmat[:, 0], jmat[:, 1])
            angle = math.atan2(
                float(np.linalg.norm(np.cross(ns, target_n))), float(np.dot(ns, target_n))
            )
            assert angle <= angle_limit + 1.0e-12


def test_biquintic_patches_from_coefficients_bridge_and_autodiff() -> None:
    coefficients = _planar_two_patch_coefficients()
    patches = biquintic_patches_from_coefficients(coefficients)
    assert len(patches) == 2
    for index, patch in enumerate(patches):
        assert isinstance(patch, BSplineSurfacePatch)
        assert patch.u_degree == 5
        assert patch.v_degree == 5
        assert patch.exact_control_point_bank is not None
        assert patch.exact_weight_bank is not None
        assert patch.exact_u_knot_bank is not None
        assert patch.exact_v_knot_bank is not None
        assert np.allclose(np.asarray(patch.weights, dtype=np.float64), 1.0)
        assert np.allclose(
            np.asarray(patch.u_knots, dtype=np.float64),
            np.asarray((0.0,) * 6 + (1.0,) * 6, dtype=np.float64),
        )
        uv = jnp.asarray([[0.25, 0.75], [0.6, 0.3]], dtype=jnp.float64)
        evaluated = np.asarray(patch.evaluate(uv), dtype=np.float64)
        expected = np.asarray(
            [[index + 0.25, 0.75, 0.0], [index + 0.6, 0.3, 0.0]], dtype=np.float64
        )
        assert np.allclose(evaluated, expected, atol=1.0e-12)

    uv_query = jnp.asarray([0.35, 0.65], dtype=jnp.float64)

    def traced_eval(ctrl: jax.Array) -> jax.Array:
        traced_patches = biquintic_patches_from_coefficients(ctrl)
        assert traced_patches[0].exact_control_point_bank is None
        return traced_patches[0].evaluate(uv_query)

    j_fwd = jax.jacfwd(traced_eval)(coefficients)
    j_rev = jax.jacrev(traced_eval)(coefficients)
    assert np.allclose(
        np.asarray(j_fwd, dtype=np.float64),
        np.asarray(j_rev, dtype=np.float64),
        atol=1.0e-12,
    )

    with pytest.raises(ValueError, match="shape"):
        biquintic_patches_from_coefficients(jnp.zeros((2, 5, 5, 3), dtype=jnp.float64))
    with pytest.raises(TypeError, match="real-valued"):
        biquintic_patches_from_coefficients(jnp.zeros((1, 6, 6, 3), dtype=jnp.complex128))


def test_extraordinary_corner_cap_n3_unequal_radius_box_setback() -> None:
    curves, cross = _unequal_radius_box_corner((0.4, 0.75, 1.15))
    result = synthesize_extraordinary_corner_cap(curves, cross)
    assert result.side_count == 3
    assert len(result.patches) == 3
    assert result.coefficients.shape == (3, 6, 6, 3)
    assert result.central_point.shape == (3,)
    assert result.central_normal.shape == (3,)
    assert result.position_gap_bound < 1.0e-12
    assert result.g1_angle_bound < 1.0e-6
    assert result.seam_evidence.central_g2_curvature_mismatch < 1.0e-9
    assert result.minimum_jacobian_lower_bound > 0.0
    assert result.regularity_certified is True
    assert result.evidence.status == "certified"
    assert result.evidence.within_policy(CertifiedApproximationPolicy())

    _assert_patches_match_coefficients_and_seams(
        result.patches,
        np.asarray(result.coefficients, dtype=np.float64),
        curves,
        cross,
        position_limit=result.position_gap_bound,
        angle_limit=result.g1_angle_bound,
        jacobian_lower_bound=result.minimum_jacobian_lower_bound,
    )

    exact_result = synthesize_extraordinary_corner_cap(curves, cross, exact_rational=True)
    assert exact_result.evidence.status == "certified"
    assert exact_result.position_gap_bound < 1.0e-12
    assert exact_result.g1_angle_bound < 1.0e-6
    assert exact_result.regularity_certified is True
    assert all(
        patch.exact_control_point_bank is not None for patch in exact_result.patches
    )


def test_extraordinary_corner_cap_n4_nonplanar_asymmetric_g1_and_g2() -> None:
    curves, cross = _asymmetric_surface_loop((1.0, 1.25, 0.9, 1.15))
    g1_res = synthesize_extraordinary_corner_cap(curves, cross, continuity="G1")
    g2_res = synthesize_extraordinary_corner_cap(curves, cross, continuity="G2")

    for res in (g1_res, g2_res):
        assert res.side_count == 4
        assert len(res.patches) == 4
        assert res.position_gap_bound < 1.0e-12
        assert res.g1_angle_bound < 1.0e-6
        assert res.seam_evidence.central_g2_curvature_mismatch < 1.0e-9
        assert res.minimum_jacobian_lower_bound > 0.0
        assert res.regularity_certified is True
        assert res.evidence.status == "certified"

    assert g1_res.curvature_bound is None
    assert g1_res.seam_evidence.spoke_g2_curvature_mismatch is None
    assert g2_res.curvature_bound is not None
    assert g2_res.seam_evidence.spoke_g2_curvature_mismatch is not None
    assert math.isfinite(g2_res.seam_evidence.spoke_g2_curvature_mismatch)
    assert g2_res.seam_evidence.spoke_g2_curvature_mismatch <= g2_res.curvature_bound
    _assert_patches_match_coefficients_and_seams(
        g2_res.patches,
        np.asarray(g2_res.coefficients, dtype=np.float64),
        curves,
        cross,
        position_limit=g2_res.position_gap_bound,
        angle_limit=g2_res.g1_angle_bound,
        jacobian_lower_bound=g2_res.minimum_jacobian_lower_bound,
    )


def test_extraordinary_corner_cap_n5_star_cap_and_n6_boundary_object() -> None:
    for radii in ((1.0, 1.2, 0.9, 1.15, 0.95), (1.0, 1.15, 0.9, 1.2, 0.85, 1.05)):
        curves, cross = _asymmetric_surface_loop(radii)
        boundary = ExtraordinaryCornerBoundary(curves, cross)
        assert boundary.side_count == len(radii)
        assert boundary.corners.shape == (len(radii), 3)
        assert boundary.midpoints.shape == (len(radii), 3)

        result = synthesize_extraordinary_corner_cap(boundary)
        assert result.side_count == len(radii)
        assert len(result.patches) == len(radii)
        assert result.position_gap_bound < 1.0e-12
        assert result.g1_angle_bound < 1.0e-6
        assert result.seam_evidence.central_g2_curvature_mismatch < 1.0e-9
        assert result.minimum_jacobian_lower_bound > 0.0
        assert result.regularity_certified is True
        assert result.evidence.status == "certified"

        _assert_patches_match_coefficients_and_seams(
            result.patches,
            np.asarray(result.coefficients, dtype=np.float64),
            curves,
            cross,
            position_limit=result.position_gap_bound,
            angle_limit=result.g1_angle_bound,
            jacobian_lower_bound=result.minimum_jacobian_lower_bound,
        )


def test_extraordinary_corner_cap_quintic_boundaries_and_central_constraints() -> None:
    curves5, cross5 = _asymmetric_surface_loop((1.0, 1.2, 0.9, 1.15, 0.95), degree=5)
    quintic_result = synthesize_extraordinary_corner_cap(curves5, cross5)
    assert quintic_result.position_gap_bound < 1.0e-12
    assert quintic_result.g1_angle_bound < 1.0e-6
    assert quintic_result.minimum_jacobian_lower_bound > 0.0
    assert quintic_result.regularity_certified is True
    assert quintic_result.evidence.status == "certified"

    curves3, cross3 = _unequal_radius_box_corner((0.4, 0.75, 1.15))
    target_center = jnp.asarray([0.22, 0.42, 0.65], dtype=jnp.float64)
    target_normal = jnp.asarray([0.6, 0.5, 0.6], dtype=jnp.float64)
    constrained = synthesize_extraordinary_corner_cap(
        curves3,
        cross3,
        central_point=target_center,
        central_normal=target_normal,
    )
    expected_unit = target_normal / jnp.linalg.norm(target_normal)
    assert float(jnp.linalg.norm(constrained.central_point - target_center)) < 1.0e-13
    assert float(jnp.linalg.norm(constrained.central_normal - expected_unit)) < 1.0e-13
    assert constrained.position_gap_bound < 1.0e-12
    assert constrained.g1_angle_bound < 1.0e-6
    assert constrained.regularity_certified is True
    assert constrained.evidence.status == "certified"


def test_extraordinary_corner_cap_jvp_and_vjp_finite_difference_gradients() -> None:
    curves_np, cross_np = _unequal_radius_box_corner((0.4, 0.75, 1.15))
    curves = jnp.asarray(curves_np, dtype=jnp.float64)
    cross = jnp.asarray(cross_np, dtype=jnp.float64)
    query = jnp.asarray([[0.25, 0.35], [0.62, 0.44]], dtype=jnp.float64)

    def evaluate_cap(b_ctrl: jax.Array, t_ctrl: jax.Array) -> jax.Array:
        cap = synthesize_extraordinary_corner_cap(b_ctrl, t_ctrl)
        return jnp.stack([patch.evaluate(query) for patch in cap.patches], axis=0)

    j_fwd_b, j_fwd_t = jax.jacfwd(evaluate_cap, argnums=(0, 1))(curves, cross)
    j_rev_b, j_rev_t = jax.jacrev(evaluate_cap, argnums=(0, 1))(curves, cross)
    assert np.allclose(
        np.asarray(j_fwd_b, dtype=np.float64),
        np.asarray(j_rev_b, dtype=np.float64),
        atol=1.0e-11,
    )
    assert np.allclose(
        np.asarray(j_fwd_t, dtype=np.float64),
        np.asarray(j_rev_t, dtype=np.float64),
        atol=1.0e-11,
    )

    rng = np.random.default_rng(7)
    delta_b = jnp.asarray(rng.normal(size=curves_np.shape) * 0.05, dtype=jnp.float64)
    delta_b = (
        delta_b.at[1, 0]
        .set(delta_b[0, -1])
        .at[2, 0]
        .set(delta_b[1, -1])
        .at[0, 0]
        .set(delta_b[2, -1])
    )
    delta_t = jnp.asarray(rng.normal(size=cross_np.shape) * 0.05, dtype=jnp.float64)
    step = 1.0e-6
    fd = (
        evaluate_cap(curves + step * delta_b, cross + step * delta_t)
        - evaluate_cap(curves - step * delta_b, cross - step * delta_t)
    ) / (2.0 * step)
    ad = jnp.einsum("...ijk,ijk->...", j_fwd_b, delta_b) + jnp.einsum(
        "...ijk,ijk->...", j_fwd_t, delta_t
    )
    assert float(jnp.max(jnp.abs(fd - ad))) < 1.0e-7


def test_extraordinary_corner_cap_validation_contracts() -> None:
    curves, cross = _unequal_radius_box_corner()

    with pytest.raises(ValueError, match="at least 3"):
        ExtraordinaryCornerBoundary(curves[:2], cross[:2])

    broken = curves.copy()
    broken[0, 0, 0] += 0.25
    with pytest.raises(ValueError, match="closed loop"):
        ExtraordinaryCornerBoundary(broken, cross)

    with pytest.raises(ValueError, match="outward"):
        synthesize_extraordinary_corner_cap(curves, -cross)

    with pytest.raises(ValueError, match="continuity"):
        synthesize_extraordinary_corner_cap(
            curves,
            cross,
            continuity="G3",  # ty: ignore[invalid-argument-type]
        )

    with pytest.raises(ValueError, match="nonzero"):
        synthesize_extraordinary_corner_cap(
            curves, cross, central_normal=jnp.zeros((3,), dtype=jnp.float64)
        )

    with pytest.raises(ValueError, match="concrete"):
        jax.jacfwd(
            lambda c: (
                synthesize_extraordinary_corner_cap(
                    c, jnp.asarray(cross, dtype=jnp.float64), exact_rational=True
                ).coefficients
            )
        )(jnp.asarray(curves, dtype=jnp.float64))
