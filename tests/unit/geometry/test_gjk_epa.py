#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for fixed-budget differentiable GJK, EPA, proximity, and sweeps."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._admissibility import (
    AdmissibilityHeader,
    AdmissibilityReason,
    collect_switches,
)
from phydrax.geometry._convex_core import (
    convex_core_support,
    ConvexCoreKind,
    ConvexCoreParameters,
)
from phydrax.geometry._gjk_epa import (
    convex_core_proximity,
    ConvexProximityResult,
    epa_penetration,
    EPAPolicy,
    EPAStatus,
    gjk_distance,
    gjk_raycast_sweep,
    GJKPolicy,
    GJKResult,
    GJKStatus,
    GJKSweepStatus,
    PROXIMITY_CORE_REGIME_SWITCH,
    PROXIMITY_ZERO_MARGIN_SWITCH,
)


def _rot_z(angle: float) -> jax.Array:
    c = math.cos(angle)
    s = math.sin(angle)
    return jnp.asarray(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)), dtype=jnp.float64)


def _rot_y(angle: float) -> jax.Array:
    c = math.cos(angle)
    s = math.sin(angle)
    return jnp.asarray(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)), dtype=jnp.float64)


def _rot_x(angle: float) -> jax.Array:
    c = math.cos(angle)
    s = math.sin(angle)
    return jnp.asarray(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)), dtype=jnp.float64)


def _octahedron_mesh(scale: float = 0.45) -> tuple[np.ndarray, np.ndarray]:
    verts = scale * np.asarray(
        (
            (1.0, 0.0, 0.0),
            (-1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, -1.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.0, 0.0, -1.0),
        ),
        dtype=np.float64,
    )
    faces = np.asarray(
        (
            (0, 2, 4),
            (2, 1, 4),
            (1, 3, 4),
            (3, 0, 4),
            (2, 0, 5),
            (1, 2, 5),
            (3, 1, 5),
            (0, 3, 5),
        ),
        dtype=np.int32,
    )
    return verts, faces


def _all_seven_cores(margin: float) -> dict[ConvexCoreKind, ConvexCoreParameters]:
    ov, of = _octahedron_mesh(0.45)
    return {
        "point": ConvexCoreParameters.point(margin=margin),
        "segment": ConvexCoreParameters.segment(half_length=0.4, margin=margin),
        "box": ConvexCoreParameters.box((0.4, 0.35, 0.45), margin=margin),
        "ellipsoid": ConvexCoreParameters.ellipsoid((0.45, 0.35, 0.4), margin=margin),
        "cylinder": ConvexCoreParameters.cylinder(
            radius=0.35, half_height=0.45, margin=margin
        ),
        "cone": ConvexCoreParameters.cone(radius=0.4, half_height=0.45, margin=margin),
        "polytope": ConvexCoreParameters.polytope(
            ov, of, margin=margin, cook_gauss_map=True
        ),
    }


@pytest.mark.strict_jax
def test_full_7x7_matrix_separated_grazing_margin_overlap_and_deep_epa() -> None:
    """Test all 49 primitive pairs across separated, grazing, margin-overlap, and deep EPA."""
    margin = 0.08
    cores = _all_seven_cores(margin=margin)
    kinds: tuple[ConvexCoreKind, ...] = (
        "point",
        "segment",
        "box",
        "ellipsoid",
        "cylinder",
        "cone",
        "polytope",
    )
    rot_a = jnp.eye(3, dtype=jnp.float64)
    rot_b = jnp.eye(3, dtype=jnp.float64)
    pos_a = jnp.zeros((3,), dtype=jnp.float64)
    gjk_pol = GJKPolicy(max_iterations=64, tolerance=1e-12, relative_tolerance=1e-11)
    epa_pol = EPAPolicy(max_iterations=96, max_vertices=96, max_faces=192, tolerance=1e-6)

    for ka in kinds:
        core_a = cores[ka]
        sup_a_pos = convex_core_support(
            core_a, jnp.asarray((1.0, 0.0, 0.0), dtype=jnp.float64), include_margin=False
        )
        for kb in kinds:
            core_b = cores[kb]
            sup_b_neg = convex_core_support(
                core_b,
                jnp.asarray((-1.0, 0.0, 0.0), dtype=jnp.float64),
                include_margin=False,
            )
            # Align extreme core support points along +x so exact core gap = delta_x
            # by the separating hyperplane theorem (handles asymmetric cores like cone!).
            touch_core_offset = sup_a_pos - sup_b_neg
            touch_surf_offset = touch_core_offset + jnp.asarray(
                (2.0 * margin, 0.0, 0.0), dtype=jnp.float64
            )
            prox_fn = jax.jit(
                lambda pb, ca=core_a, cb=core_b: convex_core_proximity(
                    ca,
                    pos_a,
                    rot_a,
                    cb,
                    pb,
                    rot_b,
                    gjk_policy=gjk_pol,
                    epa_policy=epa_pol,
                )
            )

            # 1. Separated (gap = +0.25)
            pos_sep = touch_surf_offset + jnp.asarray((0.25, 0.0, 0.0), dtype=jnp.float64)
            res_sep = prox_fn(pos_sep)
            assert bool(res_sep.admissibility.eligible), (
                f"Separated ineligible for {ka}-{kb}"
            )
            assert not bool(res_sep.used_epa), f"Separated used EPA for {ka}-{kb}"
            assert int(res_sep.gjk_status) == int(GJKStatus.SEPARATED)
            np.testing.assert_allclose(
                float(res_sep.signed_distance),
                0.25,
                atol=1e-6,
                err_msg=f"Separated gap mismatch for {ka}-{kb}",
            )
            np.testing.assert_allclose(
                float(jnp.dot(res_sep.witness_b - res_sep.witness_a, res_sep.normal)),
                float(res_sep.signed_distance),
                atol=1e-9,
            )
            assert float(res_sep.regularity_margin) > 0.2

            # 2. Grazing (gap = 0.0, core_distance = 2 * margin > 0)
            res_graz = prox_fn(touch_surf_offset)
            assert bool(res_graz.admissibility.eligible), (
                f"Grazing ineligible for {ka}-{kb}"
            )
            assert not bool(res_graz.used_epa), f"Grazing used EPA for {ka}-{kb}"
            np.testing.assert_allclose(
                float(res_graz.signed_distance),
                0.0,
                atol=1e-6,
                err_msg=f"Grazing gap mismatch for {ka}-{kb}",
            )
            np.testing.assert_allclose(
                float(res_graz.regularity_margin), 2.0 * margin, atol=1e-6
            )

            # 3. Margin-overlapping (gap = -0.06, core_distance = 2*margin - 0.06 = 0.10 > 0)
            pos_mov = touch_surf_offset - jnp.asarray((0.06, 0.0, 0.0), dtype=jnp.float64)
            res_mov = prox_fn(pos_mov)
            assert bool(res_mov.admissibility.eligible), (
                f"Margin-overlap ineligible for {ka}-{kb}"
            )
            assert not bool(res_mov.used_epa), f"Margin-overlap used EPA for {ka}-{kb}"
            np.testing.assert_allclose(
                float(res_mov.signed_distance),
                -0.06,
                atol=1e-6,
                err_msg=f"Margin-overlap gap mismatch for {ka}-{kb}",
            )
            assert float(res_mov.regularity_margin) > 0.05

            # 4. Deep core EPA penetration for volumetric core pairs (and point/segment inside solid cores).
            if ka in ("point", "segment") and kb in ("point", "segment"):
                continue
            # Place B so its center penetrates strictly inside the Minkowski core overlap!
            pos_deep = jnp.asarray((0.08, 0.02, -0.01), dtype=jnp.float64)
            res_deep = prox_fn(pos_deep)
            assert bool(res_deep.used_epa), f"Deep core did not trigger EPA for {ka}-{kb}"
            assert int(res_deep.epa_status) == int(EPAStatus.CONVERGED), (
                f"EPA failed for {ka}-{kb}: status={int(res_deep.epa_status)}"
            )
            assert bool(res_deep.admissibility.eligible), f"EPA ineligible for {ka}-{kb}"
            assert float(res_deep.signed_distance) < -2.0 * margin
            np.testing.assert_allclose(
                float(jnp.linalg.norm(res_deep.normal)), 1.0, atol=1e-9
            )

            # Independent geometric separation oracle: shifting B by (-signed_distance) * normal
            # must place A and B at exact grazing contact (signed_distance ≈ 0)!
            pos_shifted = pos_deep + (-res_deep.signed_distance) * res_deep.normal
            res_check = prox_fn(pos_shifted)
            np.testing.assert_allclose(
                float(res_check.signed_distance),
                0.0,
                atol=1e-4,
                err_msg=f"EPA separation oracle failed for {ka}-{kb}",
            )


@pytest.mark.strict_jax
def test_danskin_jvp_and_vjp_match_finite_differences_for_positive_margin() -> None:
    """Verify forward JVP and reverse VJP/grad against central finite differences."""
    ov, of = _octahedron_mesh(0.5)
    pairs = (
        (
            "sphere-box-separated",
            ConvexCoreParameters.point(margin=0.25),
            jnp.asarray((0.1, 0.15, 1.35), dtype=jnp.float64),
            _rot_y(0.2),
            ConvexCoreParameters.box((0.6, 0.5, 0.4), margin=0.1),
            jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float64),
            _rot_x(0.35) @ _rot_z(0.4),
        ),
        (
            "capsule-cylinder-margin-overlap",
            ConvexCoreParameters.segment(half_length=0.5, margin=0.2),
            jnp.asarray((0.65, 0.1, 0.15), dtype=jnp.float64),
            _rot_x(0.55) @ _rot_y(0.3),
            ConvexCoreParameters.cylinder(radius=0.4, half_height=0.5, margin=0.15),
            jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float64),
            _rot_y(-0.25),
        ),
        (
            "ellipsoid-cone-grazing",
            ConvexCoreParameters.ellipsoid((0.4, 0.5, 0.35), margin=0.12),
            jnp.asarray((0.85, 0.12, 0.18), dtype=jnp.float64),
            _rot_z(0.5) @ _rot_y(0.2),
            ConvexCoreParameters.cone(radius=0.45, half_height=0.55, margin=0.12),
            jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float64),
            _rot_x(-0.3),
        ),
        (
            "box-polytope-separated",
            ConvexCoreParameters.box((0.4, 0.5, 0.3), margin=0.1),
            jnp.asarray((1.15, 0.2, -0.15), dtype=jnp.float64),
            _rot_x(0.4) @ _rot_y(0.3),
            ConvexCoreParameters.polytope(ov, of, margin=0.1),
            jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float64),
            _rot_z(0.25) @ _rot_x(-0.2),
        ),
    )

    eps = 1e-6
    for label, core_a, pos_a, rot_a, core_b, pos_b, rot_b in pairs:

        def dist_fn(
            pa: jax.Array,
            theta_a: jax.Array,
            pb: jax.Array,
            theta_b: jax.Array,
            ma: jax.Array,
            he_b: jax.Array,
        ) -> jax.Array:
            ca = ConvexCoreParameters(
                core_a.kind,
                core_a.half_extents,
                ma,
                vertices=core_a.vertices,
                faces=core_a.faces,
                gauss_map=core_a.gauss_map,
            )
            cb = ConvexCoreParameters(
                core_b.kind,
                he_b,
                core_b.margin,
                vertices=core_b.vertices,
                faces=core_b.faces,
                gauss_map=core_b.gauss_map,
            )
            # Rodrigues rotation perturbation around axis (0.3, -0.6, 0.7416).
            k_vec = jnp.asarray(
                (0.3, -0.6, math.sqrt(1.0 - 0.09 - 0.36)), dtype=jnp.float64
            )
            k_hat = jnp.asarray(
                (
                    (0.0, -k_vec[2], k_vec[1]),
                    (k_vec[2], 0.0, -k_vec[0]),
                    (-k_vec[1], k_vec[0], 0.0),
                ),
                dtype=jnp.float64,
            )
            ra = (
                jnp.eye(3, dtype=jnp.float64)
                + jnp.sin(theta_a) * k_hat
                + (1.0 - jnp.cos(theta_a)) * (k_hat @ k_hat)
            ) @ rot_a
            rb = (
                jnp.eye(3, dtype=jnp.float64)
                + jnp.sin(theta_b) * k_hat
                + (1.0 - jnp.cos(theta_b)) * (k_hat @ k_hat)
            ) @ rot_b
            return convex_core_proximity(ca, pa, ra, cb, pb, rb).signed_distance

        args = (
            pos_a,
            jnp.asarray(0.0, dtype=jnp.float64),
            pos_b,
            jnp.asarray(0.0, dtype=jnp.float64),
            core_a.margin,
            core_b.half_extents,
        )
        # Reverse-mode VJP / grad and forward-mode JVP checks (JIT-compiled + eager check).
        dist_jit = jax.jit(dist_fn)
        grads = jax.grad(dist_jit, argnums=(0, 1, 2, 3, 4, 5))(*args)
        # Forward-mode JVP check along a combined tangent direction.
        tangents = (
            jnp.asarray((0.4, -0.3, 0.5), dtype=jnp.float64),
            jnp.asarray(0.25, dtype=jnp.float64),
            jnp.asarray((-0.2, 0.6, -0.1), dtype=jnp.float64),
            jnp.asarray(-0.35, dtype=jnp.float64),
            jnp.asarray(0.5, dtype=jnp.float64),
            jnp.asarray((0.2, 0.1, -0.3), dtype=jnp.float64)
            if core_b.kind != "polytope"
            else jnp.zeros((3,), dtype=jnp.float64),
        )
        _, jvp_val = jax.jvp(dist_jit, args, tangents)
        vjp_dir = sum(jnp.sum(g * t) for g, t in zip(grads, tangents, strict=True))
        np.testing.assert_allclose(float(jvp_val), float(vjp_dir), rtol=1e-6, atol=1e-6)

        # Verify eager jax.grad also converges cleanly without NaN and agrees with JVP.
        eager_grads = jax.grad(dist_fn, argnums=(0, 1, 2, 3, 4, 5))(*args)
        eager_vjp = sum(
            jnp.sum(g * t) for g, t in zip(eager_grads, tangents, strict=True)
        )
        np.testing.assert_allclose(float(eager_vjp), float(jvp_val), rtol=1e-5, atol=1e-5)

        # Central finite difference along combined tangent!
        plus_args = tuple(a + eps * t for a, t in zip(args, tangents, strict=True))
        minus_args = tuple(a - eps * t for a, t in zip(args, tangents, strict=True))
        fd_val = (float(dist_jit(*plus_args)) - float(dist_jit(*minus_args))) / (
            2.0 * eps
        )
        np.testing.assert_allclose(
            float(jvp_val),
            fd_val,
            rtol=1e-5,
            atol=1e-5,
            err_msg=f"JVP vs FD mismatch for {label}",
        )

    # Also verify polytope vertex differentiation!
    ov_j = jnp.asarray(ov, dtype=jnp.float64)
    of_j = jnp.asarray(of, dtype=jnp.int32)
    sphere = ConvexCoreParameters.point(margin=0.2)
    pa_v = jnp.asarray((0.8, 0.25, 0.15), dtype=jnp.float64)
    pb_v = jnp.zeros((3,), dtype=jnp.float64)
    eye3 = jnp.eye(3, dtype=jnp.float64)

    def poly_vert_dist(verts_arr: jax.Array) -> jax.Array:
        poly = ConvexCoreParameters(
            "polytope", jnp.asarray((0.5, 0.5, 0.5)), 0.1, vertices=verts_arr, faces=of_j
        )
        return convex_core_proximity(sphere, pa_v, eye3, poly, pb_v, eye3).signed_distance

    g_verts = jax.grad(poly_vert_dist)(ov_j)
    tangent_v = jnp.asarray(
        np.random.default_rng(11).normal(size=ov.shape), dtype=jnp.float64
    )
    fd_v = (
        float(poly_vert_dist(ov_j + eps * tangent_v))
        - float(poly_vert_dist(ov_j - eps * tangent_v))
    ) / (2.0 * eps)
    np.testing.assert_allclose(
        float(jnp.sum(g_verts * tangent_v)), fd_v, rtol=1e-5, atol=1e-5
    )


@pytest.mark.strict_jax
def test_zero_margin_degeneracy_guards_derivatives_and_records_switches() -> None:
    """Zero-margin touching/penetrating keeps primal valid while poisoning gradients to NaN."""
    box_a = ConvexCoreParameters.box((0.5, 0.5, 0.5), margin=0.0)
    box_b = ConvexCoreParameters.box((0.5, 0.5, 0.5), margin=0.0)
    eye = jnp.eye(3, dtype=jnp.float64)
    pa = jnp.zeros((3,), dtype=jnp.float64)
    pb_touch = jnp.asarray((1.0, 0.0, 0.0), dtype=jnp.float64)

    with collect_switches() as switches:
        primal = convex_core_proximity(box_a, pa, eye, box_b, pb_touch, eye)
    owners = {rec.owner for rec in switches}
    assert PROXIMITY_CORE_REGIME_SWITCH.owner in owners
    assert PROXIMITY_ZERO_MARGIN_SWITCH.owner in owners
    assert bool(primal.admissibility.eligible)
    np.testing.assert_allclose(float(primal.signed_distance), 0.0, atol=1e-9)

    grad_touch = jax.grad(
        lambda pb: convex_core_proximity(box_a, pa, eye, box_b, pb, eye).signed_distance
    )(pb_touch)
    assert bool(jnp.all(jnp.isnan(grad_touch))), (
        f"Expected NaN guarded gradient, got {grad_touch}"
    )

    # Deep core penetration also keeps primal valid while guarding derivatives.
    pb_pen = jnp.asarray((0.7, 0.0, 0.0), dtype=jnp.float64)
    primal_pen = convex_core_proximity(box_a, pa, eye, box_b, pb_pen, eye)
    assert bool(primal_pen.admissibility.eligible)
    np.testing.assert_allclose(float(primal_pen.signed_distance), -0.3, atol=1e-7)
    grad_pen = jax.grad(
        lambda pb: convex_core_proximity(box_a, pa, eye, box_b, pb, eye).signed_distance
    )(pb_pen)
    assert bool(jnp.all(jnp.isnan(grad_pen)))


@pytest.mark.strict_jax
def test_fail_closed_iteration_limit_capacity_exceeded_and_degeneracies() -> None:
    ell_a = ConvexCoreParameters.ellipsoid((0.6, 0.4, 0.5), margin=0.0)
    ell_b = ConvexCoreParameters.ellipsoid((0.5, 0.7, 0.35), margin=0.0)
    rot_a = _rot_x(0.4) @ _rot_y(0.5)
    rot_b = _rot_z(0.6) @ _rot_x(-0.3)

    # 1. GJK ITERATION_LIMIT with max_iterations=1 on separated skewed ellipsoids.
    gjk_lim = gjk_distance(
        ell_a,
        (0.0, 0.0, 0.0),
        rot_a,
        ell_b,
        (1.4, 0.4, -0.3),
        rot_b,
        policy=GJKPolicy(max_iterations=1, tolerance=1e-12),
    )
    assert int(gjk_lim.status) == int(GJKStatus.ITERATION_LIMIT)
    assert not bool(gjk_lim.admissibility.eligible)

    # 2. EPA ITERATION_LIMIT with max_iterations=1 on deeply penetrating ellipsoids.
    gjk_pen = gjk_distance(
        ell_a,
        (0.0, 0.0, 0.0),
        rot_a,
        ell_b,
        (0.25, 0.1, -0.05),
        rot_b,
    )
    assert int(gjk_pen.status) == int(GJKStatus.INTERSECTING)
    epa_lim = epa_penetration(
        gjk_pen,
        ell_a,
        (0.0, 0.0, 0.0),
        rot_a,
        ell_b,
        (0.25, 0.1, -0.05),
        rot_b,
        policy=EPAPolicy(
            max_iterations=1, max_vertices=64, max_faces=128, tolerance=1e-10
        ),
    )
    assert int(epa_lim.status) == int(EPAStatus.ITERATION_LIMIT)
    assert not bool(epa_lim.admissibility.eligible)

    # 3. EPA CAPACITY_EXCEEDED with small vertex/face budget.
    epa_cap = epa_penetration(
        gjk_pen,
        ell_a,
        (0.0, 0.0, 0.0),
        rot_a,
        ell_b,
        (0.25, 0.1, -0.05),
        rot_b,
        policy=EPAPolicy(max_iterations=64, max_vertices=6, max_faces=8, tolerance=1e-10),
    )
    assert int(epa_cap.status) == int(EPAStatus.CAPACITY_EXCEEDED)
    assert not bool(epa_cap.admissibility.eligible)
    assert (
        int(epa_cap.admissibility.reason_bits)
        & int(AdmissibilityReason.CAPACITY_INSUFFICIENT)
    ) != 0

    # 4. Concentric identical boxes (origin exactly at center -> degenerate 1/2-simplex blow-up).
    box = ConvexCoreParameters.box((0.5, 0.7, 0.9), margin=0.0)
    eye = jnp.eye(3, dtype=jnp.float64)
    res_concentric = convex_core_proximity(
        box, (0.0, 0.0, 0.0), eye, box, (0.0, 0.0, 0.0), eye
    )
    assert bool(res_concentric.used_epa)
    assert int(res_concentric.epa_status) == int(EPAStatus.CONVERGED)
    np.testing.assert_allclose(float(res_concentric.signed_distance), -1.0, atol=1e-6)
    np.testing.assert_allclose(
        float(jnp.linalg.norm(res_concentric.normal)), 1.0, atol=1e-9
    )

    # 5. Non-finite position fails closed with DEGENERATE + NONFINITE reason bit.
    gjk_nan = gjk_distance(box, (jnp.nan, 0.0, 0.0), eye, box, (2.0, 0.0, 0.0), eye)
    assert int(gjk_nan.status) == int(GJKStatus.DEGENERATE)
    assert not bool(gjk_nan.admissibility.eligible)
    assert (
        int(gjk_nan.admissibility.reason_bits) & int(AdmissibilityReason.NONFINITE)
    ) != 0


@pytest.mark.strict_jax
def test_gjk_raycast_sweep_hit_miss_and_initial_overlap() -> None:
    eye = jnp.eye(3, dtype=jnp.float64)
    sphere = ConvexCoreParameters.point(margin=0.5)
    box = ConvexCoreParameters.box((1.0, 1.0, 1.0), margin=0.0)

    # 1. Direct sphere-to-box sweep: gap = 4.0 - (0.5 + 1.0) = 2.5; displacement = 5.0 -> exact TOI = 0.5!
    hit = gjk_raycast_sweep(
        sphere,
        (-4.0, 0.2, -0.3),
        eye,
        (5.0, 0.0, 0.0),
        box,
        (0.0, 0.0, 0.0),
        eye,
    )
    assert bool(hit.hit)
    assert not bool(hit.initial_overlap)
    assert int(hit.status) == int(GJKSweepStatus.HIT)
    assert bool(hit.admissibility.eligible)
    np.testing.assert_allclose(float(hit.toi), 0.5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(hit.normal), (1.0, 0.0, 0.0), atol=1e-6)
    np.testing.assert_allclose(np.asarray(hit.witness_a), (-1.0, 0.2, -0.3), atol=1e-5)

    # 2. Pure ray (zero-margin point) vs rotated ellipsoid oblique hit + gap check at TOI.
    ray_pt = ConvexCoreParameters.point(margin=0.0)
    ell = ConvexCoreParameters.ellipsoid((0.6, 0.9, 0.5), margin=0.0)
    rot_e = _rot_z(0.4) @ _rot_y(-0.3)
    ray_hit = gjk_raycast_sweep(
        ray_pt,
        (-3.0, 0.2, 0.1),
        eye,
        (6.0, -0.1, 0.0),
        ell,
        (0.0, 0.0, 0.0),
        rot_e,
    )
    assert bool(ray_hit.hit)
    assert 0.0 < float(ray_hit.toi) < 1.0
    p_at_toi = jnp.asarray(
        (-3.0, 0.2, 0.1), dtype=jnp.float64
    ) + ray_hit.toi * jnp.asarray((6.0, -0.1, 0.0), dtype=jnp.float64)
    p_local = rot_e.T @ p_at_toi
    ell_eq = float(jnp.sum((p_local / ell.half_extents) ** 2))
    np.testing.assert_allclose(ell_eq, 1.0, atol=1e-5)

    # 3. Two simultaneously moving bodies (capsule vs cylinder).
    cap = ConvexCoreParameters.segment(0.4, margin=0.2)
    cyl = ConvexCoreParameters.cylinder(0.3, 0.5, margin=0.1)
    dual_hit = gjk_raycast_sweep(
        cap,
        (-2.0, 0.0, 0.0),
        eye,
        (2.0, 0.0, 0.0),
        cyl,
        (2.0, 0.0, 0.0),
        eye,
        (-2.0, 0.0, 0.0),
    )
    # Initial gap = 4.0 - (0.2 + 0.3 + 0.1) = 3.4; closing speed = 4.0 -> TOI = 3.4 / 4.0 = 0.85!
    assert bool(dual_hit.hit)
    np.testing.assert_allclose(float(dual_hit.toi), 0.85, atol=1e-6)

    # 4. Guaranteed miss (passing wide & moving away).
    miss_wide = gjk_raycast_sweep(
        sphere,
        (-4.0, 3.0, 0.0),
        eye,
        (8.0, 0.0, 0.0),
        box,
        (0.0, 0.0, 0.0),
        eye,
    )
    assert not bool(miss_wide.hit)
    assert int(miss_wide.status) == int(GJKSweepStatus.MISS)
    np.testing.assert_allclose(float(miss_wide.toi), 1.0, atol=1e-12)

    # 5. Initial overlap detection.
    overlap = gjk_raycast_sweep(
        sphere,
        (0.8, 0.0, 0.0),
        eye,
        (2.0, 0.0, 0.0),
        box,
        (0.0, 0.0, 0.0),
        eye,
    )
    assert bool(overlap.hit)
    assert bool(overlap.initial_overlap)
    assert int(overlap.status) == int(GJKSweepStatus.INITIAL_OVERLAP)
    np.testing.assert_allclose(float(overlap.toi), 0.0, atol=1e-12)


def _rodrigues(axis: tuple[float, float, float], theta: jax.Array) -> jax.Array:
    k = jnp.asarray(axis, dtype=jnp.float64)
    k = k / jnp.linalg.norm(k)
    k_hat = jnp.asarray(
        (
            (0.0, -k[2], k[1]),
            (k[2], 0.0, -k[0]),
            (-k[1], k[0], 0.0),
        ),
        dtype=jnp.float64,
    )
    return (
        jnp.eye(3, dtype=jnp.float64)
        + jnp.sin(theta) * k_hat
        + (1.0 - jnp.cos(theta)) * (k_hat @ k_hat)
    )


@pytest.mark.strict_jax
def test_proximity_vector_jvp_and_vjp_match_finite_differences() -> None:
    """Verify exact implicit-KKT JVP and reverse-mode jacrev for normal and witnesses."""
    eye = jnp.eye(3, dtype=jnp.float64)
    box1 = ConvexCoreParameters.box((1.0, 1.0, 1.0), margin=0.0)
    pt0 = ConvexCoreParameters.point(margin=0.0)
    ell_a = ConvexCoreParameters.ellipsoid((1.5, 0.8, 0.6), margin=0.1)
    ell_b = ConvexCoreParameters.ellipsoid((0.9, 1.2, 0.5), margin=0.05)
    box_a = ConvexCoreParameters.box((0.5, 0.6, 0.4), margin=0.05)
    box_b = ConvexCoreParameters.box((0.4, 0.5, 0.7), margin=0.08)
    sph_a = ConvexCoreParameters.point(margin=0.4)
    sph_b = ConvexCoreParameters.point(margin=0.3)
    cap_a = ConvexCoreParameters.segment(0.6, margin=0.15)
    cap_b = ConvexCoreParameters.segment(0.5, margin=0.12)

    def pack_outputs(res: ConvexProximityResult) -> tuple[jax.Array, ...]:
        return (
            res.signed_distance,
            res.core_distance,
            res.normal,
            res.witness_a,
            res.witness_b,
            res.core_witness_a,
            res.core_witness_b,
        )

    ra_ell = _rodrigues((0.3, 0.7, -0.5), jnp.asarray(0.4, dtype=jnp.float64))
    rb_ell = _rodrigues((-0.6, 0.2, 0.8), jnp.asarray(0.5, dtype=jnp.float64))
    rb_vf = _rodrigues((1.0, 1.0, 1.0), jnp.asarray(0.7, dtype=jnp.float64))
    ra_ee = _rodrigues((1.0, 0.0, 0.0), jnp.asarray(0.25 * math.pi, dtype=jnp.float64))
    rb_ee = _rodrigues((0.0, 1.0, 0.0), jnp.asarray(0.25 * math.pi, dtype=jnp.float64))
    ra_cap = _rodrigues((0.0, 1.0, 0.0), jnp.asarray(0.7, dtype=jnp.float64))
    rb_cap = _rodrigues((1.0, 0.0, 0.0), jnp.asarray(0.8, dtype=jnp.float64))

    cases = (
        (
            "box-point-translate-x",
            lambda pb: pack_outputs(
                convex_core_proximity(box1, (0.0, 0.0, 0.0), eye, pt0, pb, eye)
            ),
            jnp.asarray((0.0, 0.0, 2.0), dtype=jnp.float64),
            jnp.asarray((1.0, 0.0, 0.0), dtype=jnp.float64),
        ),
        (
            "box-point-rotate-y",
            lambda th: pack_outputs(
                convex_core_proximity(
                    box1,
                    (0.0, 0.0, 0.0),
                    _rodrigues((0.0, 1.0, 0.0), th),
                    pt0,
                    (0.0, 0.0, 2.0),
                    eye,
                )
            ),
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(1.0, dtype=jnp.float64),
        ),
        (
            "ellipsoid-ellipsoid-rot-trans",
            lambda z: pack_outputs(
                convex_core_proximity(
                    ell_a,
                    z[:3],
                    _rodrigues((0.2, 0.8, -0.5), z[6]) @ ra_ell,
                    ell_b,
                    z[3:6],
                    _rodrigues((-0.4, 0.5, 0.7), z[7]) @ rb_ell,
                )
            ),
            jnp.asarray((0.0, 0.0, 0.0, 2.5, 0.6, -0.4, 0.0, 0.0), dtype=jnp.float64),
            jnp.asarray((0.2, -0.3, 0.1, -0.4, 0.5, 0.3, 0.7, -0.6), dtype=jnp.float64),
        ),
        (
            "box-box-vertex-face",
            lambda z: pack_outputs(
                convex_core_proximity(
                    box_a,
                    z[:3],
                    _rodrigues((0.0, 1.0, 0.0), z[6]),
                    box_b,
                    z[3:6],
                    _rodrigues((1.0, 0.0, 0.0), z[7]) @ rb_vf,
                )
            ),
            jnp.asarray((0.0, 0.0, 0.0, 0.1, 0.05, 1.8, 0.0, 0.0), dtype=jnp.float64),
            jnp.asarray((0.1, 0.2, -0.1, 0.3, -0.2, 0.4, 0.5, -0.4), dtype=jnp.float64),
        ),
        (
            "box-box-skew-edge-edge",
            lambda z: pack_outputs(
                convex_core_proximity(
                    box_a,
                    z[:3],
                    _rodrigues((0.3, 0.4, 0.8), z[6]) @ ra_ee,
                    box_b,
                    z[3:6],
                    _rodrigues((-0.5, 0.6, 0.2), z[7]) @ rb_ee,
                )
            ),
            jnp.asarray((0.0, 0.0, 0.0, 0.05, -0.04, 1.8, 0.0, 0.0), dtype=jnp.float64),
            jnp.asarray((0.2, -0.1, 0.3, -0.2, 0.4, -0.1, 0.3, -0.5), dtype=jnp.float64),
        ),
        (
            "sphere-sphere",
            lambda pb: pack_outputs(
                convex_core_proximity(sph_a, (0.0, 0.0, 0.0), eye, sph_b, pb, eye)
            ),
            jnp.asarray((1.1, 0.4, -0.3), dtype=jnp.float64),
            jnp.asarray((0.2, -0.5, 0.7), dtype=jnp.float64),
        ),
        (
            "capsule-capsule-skew",
            lambda z: pack_outputs(
                convex_core_proximity(
                    cap_a,
                    z[:3],
                    _rodrigues((1.0, 0.0, 0.0), z[6]) @ ra_cap,
                    cap_b,
                    z[3:6],
                    _rodrigues((0.0, 1.0, 0.0), z[7]) @ rb_cap,
                )
            ),
            jnp.asarray((0.0, 0.0, 0.0, 0.9, 0.1, -0.05, 0.0, 0.0), dtype=jnp.float64),
            jnp.asarray((0.1, -0.2, 0.3, -0.3, 0.4, -0.1, 0.5, -0.6), dtype=jnp.float64),
        ),
    )

    eps = 1.0e-6
    field_names = (
        "signed_distance",
        "core_distance",
        "normal",
        "witness_a",
        "witness_b",
        "core_witness_a",
        "core_witness_b",
    )
    for label, fn, x0, dx in cases:
        _, dy = jax.jvp(fn, (x0,), (dx,))
        yp = fn(x0 + eps * dx)
        ym = fn(x0 - eps * dx)
        jac = jax.jacrev(fn)(x0)
        for name, jvp_out, p_val, m_val, jac_out in zip(
            field_names, dy, yp, ym, jac, strict=True
        ):
            fd = (p_val - m_val) / (2.0 * eps)
            np.testing.assert_allclose(
                np.asarray(jvp_out),
                np.asarray(fd),
                rtol=1e-6,
                atol=1e-6,
                err_msg=f"JVP vs FD mismatch for {label}.{name}",
            )
            vjp_out = jnp.tensordot(jac_out, dx, axes=dx.ndim)
            np.testing.assert_allclose(
                np.asarray(jvp_out),
                np.asarray(vjp_out),
                rtol=1e-9,
                atol=1e-9,
                err_msg=f"JVP vs jacrev mismatch for {label}.{name}",
            )

    # Non-unique parallel face-face contact keeps exact scalar Danskin gradient
    # while explicitly guarding vector witness/normal derivatives to NaN.
    pb_par = jnp.asarray((0.0, 0.0, 2.5), dtype=jnp.float64)
    g_dist = jax.grad(
        lambda pb: (
            convex_core_proximity(
                box1, (0.0, 0.0, 0.0), eye, box1, pb, eye
            ).signed_distance
        )
    )(pb_par)
    np.testing.assert_allclose(np.asarray(g_dist), (0.0, 0.0, 1.0), atol=1e-12)
    j_wit = jax.jacfwd(
        lambda pb: (
            convex_core_proximity(box1, (0.0, 0.0, 0.0), eye, box1, pb, eye).witness_a
        )
    )(pb_par)
    assert bool(jnp.all(jnp.isnan(j_wit)))


@pytest.mark.strict_jax
def test_epa_small_scale_boxes_and_coplanar_4_simplex_recovery() -> None:
    eye = jnp.eye(3, dtype=jnp.float64)
    # 1. Tiny 1e-7-scale overlapping boxes separated by 5e-8 (exact depth = 1.5e-7).
    box_tiny = ConvexCoreParameters.box((1.0e-7, 1.0e-7, 1.0e-7), margin=0.0)
    prox = convex_core_proximity(
        box_tiny, (0.0, 0.0, 0.0), eye, box_tiny, (5.0e-8, 0.0, 0.0), eye
    )
    assert bool(prox.used_epa)
    assert int(prox.epa_status) == int(EPAStatus.CONVERGED)
    assert bool(prox.admissibility.eligible)
    np.testing.assert_allclose(
        float(prox.signed_distance), -1.5e-7, rtol=1e-6, atol=1e-13
    )
    np.testing.assert_allclose(np.asarray(prox.normal), (1.0, 0.0, 0.0), atol=1e-6)

    # 2. Coplanar 4-simplex where triangle (0, 1, 2) excludes the origin while (0, 1, 3) contains it.
    box_unit = ConvexCoreParameters.box((0.5, 0.5, 0.5), margin=0.0)
    pos_b = jnp.asarray((0.3, 0.0, 0.0), dtype=jnp.float64)
    # Minkowski difference C = [-1.3, 0.7] x [-1.0, 1.0] x [-1.0, 1.0].
    # Construct 4 coplanar vertices in z = 0 where (0, 1, 2) lies in x < 0,
    # while (0, 1, 3) encloses (0, 0, 0).
    sc_coplanar = jnp.asarray(
        (
            (-1.3, -1.0, 0.0),
            (-1.3, 1.0, 0.0),
            (-0.6, 0.0, 0.0),
            (0.7, 0.0, 0.0),
        ),
        dtype=jnp.float64,
    )
    sa_coplanar = jnp.asarray(
        (
            (-0.5, -0.5, 0.0),
            (-0.5, 0.5, 0.0),
            (-0.1, 0.0, 0.0),
            (0.5, 0.0, 0.0),
        ),
        dtype=jnp.float64,
    )
    sb_coplanar = sa_coplanar - sc_coplanar
    synthetic_gjk = GJKResult(
        core_distance=jnp.asarray(0.0, dtype=jnp.float64),
        normal=jnp.zeros((3,), dtype=jnp.float64),
        witness_a=jnp.zeros((3,), dtype=jnp.float64),
        witness_b=jnp.zeros((3,), dtype=jnp.float64),
        simplex_c=sc_coplanar,
        simplex_a=sa_coplanar,
        simplex_b=sb_coplanar,
        simplex_weights=jnp.asarray((0.25, 0.25, 0.0, 0.5), dtype=jnp.float64),
        simplex_size=jnp.asarray(4, dtype=jnp.int32),
        simplex_idx_a=jnp.full((4,), -1, dtype=jnp.int32),
        simplex_idx_b=jnp.full((4,), -1, dtype=jnp.int32),
        iterations=jnp.asarray(1, dtype=jnp.int32),
        status=jnp.asarray(int(GJKStatus.INTERSECTING), dtype=jnp.int32),
        admissibility=AdmissibilityHeader(
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(0, dtype=jnp.uint32),
            "test.synthetic_gjk",
            "synthetic",
        ),
        regularity_margin=jnp.asarray(0.0, dtype=jnp.float64),
    )
    epa = epa_penetration(
        synthetic_gjk, box_unit, (0.0, 0.0, 0.0), eye, box_unit, pos_b, eye
    )
    assert int(epa.status) == int(EPAStatus.CONVERGED)
    assert bool(epa.admissibility.eligible)
    np.testing.assert_allclose(float(epa.penetration_depth), 0.7, atol=1e-6)
    np.testing.assert_allclose(np.asarray(epa.normal), (1.0, 0.0, 0.0), atol=1e-6)


@pytest.mark.strict_jax
def test_gjk_raycast_sweep_separating_within_tol_and_nonfinite_vertex_refusal() -> None:
    eye = jnp.eye(3, dtype=jnp.float64)
    sphere = ConvexCoreParameters.point(margin=0.5)

    # 1. Two spheres separated by 1e-9 (< contact_tolerance=1e-7) moving apart must MISS.
    miss_apart = gjk_raycast_sweep(
        sphere,
        (0.0, 0.0, 0.0),
        eye,
        (-1.0, 0.0, 0.0),
        sphere,
        (1.0 + 1.0e-9, 0.0, 0.0),
        eye,
    )
    assert not bool(miss_apart.hit)
    assert not bool(miss_apart.initial_overlap)
    assert int(miss_apart.status) == int(GJKSweepStatus.MISS)
    assert bool(miss_apart.admissibility.eligible)
    np.testing.assert_allclose(float(miss_apart.toi), 1.0, atol=1e-12)

    # 2. Propagate gjk0 / epa0 failure cleanly instead of reporting INITIAL_OVERLAP ok=True.
    ell_a = ConvexCoreParameters.ellipsoid((0.6, 0.4, 0.5), margin=0.0)
    ell_b = ConvexCoreParameters.ellipsoid((0.5, 0.7, 0.35), margin=0.0)
    rot_a = _rot_x(0.4) @ _rot_y(0.5)
    rot_b = _rot_z(0.6) @ _rot_x(-0.3)
    failed_gjk0 = gjk_raycast_sweep(
        ell_a,
        (0.0, 0.0, 0.0),
        rot_a,
        (0.2, 0.0, 0.0),
        ell_b,
        (1.4, 0.4, -0.3),
        rot_b,
        gjk_policy=GJKPolicy(max_iterations=1, tolerance=1e-12),
    )
    assert not bool(failed_gjk0.hit)
    assert not bool(failed_gjk0.initial_overlap)
    assert int(failed_gjk0.status) == int(GJKSweepStatus.ITERATION_LIMIT)
    assert not bool(failed_gjk0.admissibility.eligible)

    failed_epa0 = gjk_raycast_sweep(
        ell_a,
        (0.0, 0.0, 0.0),
        rot_a,
        (0.2, 0.0, 0.0),
        ell_b,
        (0.25, 0.1, -0.05),
        rot_b,
        epa_policy=EPAPolicy(
            max_iterations=1, max_vertices=64, max_faces=128, tolerance=1e-10
        ),
    )
    assert not bool(failed_epa0.hit)
    assert not bool(failed_epa0.initial_overlap)
    assert int(failed_epa0.status) == int(GJKSweepStatus.ITERATION_LIMIT)
    assert not bool(failed_epa0.admissibility.eligible)

    # 3. Non-finite polytope vertices fail closed in both epa_penetration and gjk_raycast_sweep.
    ov, of = _octahedron_mesh(0.5)
    poly_ok = ConvexCoreParameters.polytope(ov, of, margin=0.0)
    gjk_ok = gjk_distance(poly_ok, (0.0, 0.0, 0.0), eye, poly_ok, (0.1, 0.0, 0.0), eye)
    assert int(gjk_ok.status) == int(GJKStatus.INTERSECTING)

    ov_nan = jnp.asarray(ov, dtype=jnp.float64).at[0, 0].set(jnp.nan)
    of_j = jnp.asarray(of, dtype=jnp.int32)

    # Build traced/dynamic polytope with NaN vertex inside jit so constructor accepts it.
    def eval_nan_epa_and_sweep(
        verts_bad: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        poly_bad = ConvexCoreParameters(
            "polytope",
            jnp.asarray((0.5, 0.5, 0.5), dtype=jnp.float64),
            0.0,
            vertices=verts_bad,
            faces=of_j,
        )
        epa_bad = epa_penetration(
            gjk_ok, poly_bad, (0.0, 0.0, 0.0), eye, poly_ok, (0.1, 0.0, 0.0), eye
        )
        sw_bad = gjk_raycast_sweep(
            poly_bad, (0.0, 0.0, 0.0), eye, (1.0, 0.0, 0.0), poly_ok, (2.0, 0.0, 0.0), eye
        )
        return (
            epa_bad.status,
            epa_bad.admissibility.reason_bits,
            sw_bad.status,
            sw_bad.admissibility.reason_bits,
        )

    epa_st, epa_bits, sw_st, sw_bits = jax.jit(eval_nan_epa_and_sweep)(ov_nan)
    assert int(epa_st) == int(EPAStatus.DEGENERATE)
    assert (int(epa_bits) & int(AdmissibilityReason.NONFINITE)) != 0
    assert int(sw_st) == int(GJKSweepStatus.DEGENERATE)
    assert (int(sw_bits) & int(AdmissibilityReason.NONFINITE)) != 0
