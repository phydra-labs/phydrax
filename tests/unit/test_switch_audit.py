#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax import (
    branch_policy_contract,
    BranchDifferentiationPolicy,
    collect_switches,
    DerivativeRoute,
    DerivativeSurface,
    domain_guard,
    force_switch_branch,
    OwnerDerivativeCapability,
    poison_domain_guards,
    safe_norm,
    static_select,
    switch_abs,
    switch_clip,
    switch_maximum,
    switch_minimum,
    switch_where,
    SwitchDeclaration,
    SwitchSiteRecord,
    validate_branch_switches,
    without_slope,
)
from phydrax.units import METER, TESLA


def test_switch_declaration_validation_and_identity() -> None:
    decl_a = SwitchDeclaration(
        "contact.normal_gap",
        "Normal surface gap g_n = z - z_wall",
        unit=METER,
        smoothness="kink",
        route_note="Active set switches at contact touch-down.",
    )
    decl_b = SwitchDeclaration(
        owner="contact.normal_gap",
        indicator_description="Normal surface gap g_n = z - z_wall",
        unit=METER,
        smoothness="kink",
        route_note="Active set switches at contact touch-down.",
    )
    decl_c1 = SwitchDeclaration(
        "contact.normal_gap",
        "Normal surface gap g_n = z - z_wall",
        unit=METER,
        smoothness="c1",
    )
    assert decl_a == decl_b
    assert decl_a.declaration_id == decl_b.declaration_id
    assert decl_a.declaration_id != decl_c1.declaration_id

    multi_segment = SwitchDeclaration(
        "_hydro.lubrication.cutoff_1", "Gap ratio h / a", smoothness="smooth"
    )
    assert multi_segment.owner == "_hydro.lubrication.cutoff_1"
    assert multi_segment.unit is None
    assert multi_segment.route_note == ""

    for bad_owner in (
        "",
        "single",
        "Upper.case",
        "contact.bad-dash",
        "1lead.digit",
        "contact..double",
        "contact.gap\n",
    ):
        with pytest.raises(ValueError, match="dotted lowercase"):
            SwitchDeclaration(bad_owner, "valid description")

    with pytest.raises(TypeError, match="string"):
        # ty: ignore[invalid-argument-type]
        SwitchDeclaration(123, "valid description")
    with pytest.raises(ValueError, match="non-empty"):
        SwitchDeclaration("contact.gap", "   ")
    with pytest.raises(ValueError):
        # ty: ignore[invalid-argument-type]
        SwitchDeclaration("contact.gap", "valid", smoothness="c2")
    with pytest.raises(TypeError):
        # ty: ignore[invalid-argument-type]
        SwitchDeclaration("contact.gap", "valid", unit="m")


def test_zero_overhead_jaxpr_equivalence_and_lazy_callbacks() -> None:
    cond = jnp.asarray((True, False, True))
    a = jnp.asarray((1.0, -2.0, 3.0), dtype=jnp.float64)
    b = jnp.asarray((0.5, 2.5, -1.0), dtype=jnp.float64)
    lo = jnp.asarray(-1.0, dtype=jnp.float64)
    hi = jnp.asarray(2.0, dtype=jnp.float64)

    def _forbidden() -> Array:
        raise AssertionError("Lazy audit callback must not run outside collect_switches")

    assert str(
        jax.make_jaxpr(
            lambda c, x, y: switch_where(
                "audit.where", c, x, y, indicator=_forbidden, resolution=_forbidden
            )
        )(cond, a, b)
    ) == str(jax.make_jaxpr(jnp.where)(cond, a, b))

    assert str(
        jax.make_jaxpr(
            lambda x, y: switch_maximum("audit.max", x, y, resolution=_forbidden)
        )(a, b)
    ) == str(jax.make_jaxpr(jnp.maximum)(a, b))

    assert str(
        jax.make_jaxpr(
            lambda x, y: switch_minimum("audit.min", x, y, resolution=_forbidden)
        )(a, b)
    ) == str(jax.make_jaxpr(jnp.minimum)(a, b))

    assert str(
        jax.make_jaxpr(
            lambda x, l, u: switch_clip("audit.clip", x, l, u, resolution=_forbidden)
        )(a, lo, hi)
    ) == str(jax.make_jaxpr(jnp.clip)(a, lo, hi))

    assert str(
        jax.make_jaxpr(lambda x: switch_abs("audit.abs", x, resolution=_forbidden))(a)
    ) == str(jax.make_jaxpr(jnp.abs)(a))

    assert str(jax.make_jaxpr(domain_guard)(cond, a, b)) == str(
        jax.make_jaxpr(jnp.where)(cond, a, b)
    )
    assert str(jax.make_jaxpr(static_select)(cond, a, b)) == str(
        jax.make_jaxpr(jnp.where)(cond, a, b)
    )

    with pytest.raises(ValueError, match="dotted lowercase"):
        switch_where("invalid_owner", cond, a, b)


def test_switch_primitives_match_jax_primals_and_derivatives() -> None:
    x = jnp.asarray((-2.0, 0.5, 3.0), dtype=jnp.float64)
    y = jnp.asarray((1.0, -1.0, 2.0), dtype=jnp.float64)
    tx = jnp.asarray((0.3, -0.7, 1.1), dtype=jnp.float64)
    ty = jnp.asarray((-0.2, 0.4, 0.5), dtype=jnp.float64)

    pairs = (
        (
            lambda u, v: switch_where("op.where", u > v, u * v, u + v),
            lambda u, v: jnp.where(u > v, u * v, u + v),
        ),
        (
            lambda u, v: switch_maximum("op.max", u, v),
            lambda u, v: jnp.maximum(u, v),
        ),
        (
            lambda u, v: switch_minimum("op.min", u, v),
            lambda u, v: jnp.minimum(u, v),
        ),
        (
            lambda u, v: switch_clip("op.clip", u, -1.0, 2.0) + 0.0 * v,
            lambda u, v: jnp.clip(u, -1.0, 2.0) + 0.0 * v,
        ),
        (
            lambda u, v: switch_abs("op.abs", u) + 0.0 * v,
            lambda u, v: jnp.abs(u) + 0.0 * v,
        ),
        (
            lambda u, v: domain_guard(u > -10.0, u**2, v),
            lambda u, v: jnp.where(u > -10.0, u**2, v),
        ),
        (
            lambda u, v: static_select(jnp.asarray((True, False, True)), u, v),
            lambda u, v: jnp.where(jnp.asarray((True, False, True)), u, v),
        ),
    )

    with phx.config.context(phx.config.NumericsConfig(dtype_promotion="strict")):
        for audited_fn, bare_fn in pairs:
            p_aud, t_aud = jax.jvp(audited_fn, (x, y), (tx, ty))
            p_ref, t_ref = jax.jvp(bare_fn, (x, y), (tx, ty))
            np.testing.assert_array_equal(p_aud, p_ref)
            np.testing.assert_array_equal(t_aud, t_ref)

            g_aud = jax.grad(lambda u, v: jnp.sum(audited_fn(u, v)), (0, 1))(x, y)
            g_ref = jax.grad(lambda u, v: jnp.sum(bare_fn(u, v)), (0, 1))(x, y)
            np.testing.assert_array_equal(g_aud[0], g_ref[0])
            np.testing.assert_array_equal(g_aud[1], g_ref[1])


def test_safe_norm_is_exact_and_nan_free_at_zero_in_forward_and_reverse_ad() -> None:
    vec = jnp.asarray((3.0, 4.0), dtype=jnp.float64)
    zero = jnp.zeros((3,), dtype=jnp.float64)
    batch = jnp.asarray(((0.0, 0.0), (3.0, 4.0)), dtype=jnp.float64)

    np.testing.assert_allclose(safe_norm(vec), 5.0, rtol=1e-15)
    np.testing.assert_allclose(
        jax.grad(safe_norm)(vec), jnp.asarray((0.6, 0.8), dtype=jnp.float64), rtol=1e-15
    )

    primal_zero, tangent_zero = jax.jvp(
        safe_norm, (zero,), (jnp.asarray((1.0, -2.0, 0.5), dtype=jnp.float64),)
    )
    grad_zero = jax.grad(safe_norm)(zero)
    hess_zero = jax.hessian(safe_norm)(zero)

    np.testing.assert_array_equal(primal_zero, 0.0)
    np.testing.assert_array_equal(tangent_zero, 0.0)
    np.testing.assert_array_equal(grad_zero, jnp.zeros((3,), dtype=jnp.float64))
    np.testing.assert_array_equal(hess_zero, jnp.zeros((3, 3), dtype=jnp.float64))

    batch_norms = safe_norm(batch, axis=-1, keepdims=True)
    np.testing.assert_allclose(batch_norms, ((0.0,), (5.0,)), rtol=1e-15)
    batch_grad = jax.grad(lambda z: jnp.sum(safe_norm(z, axis=-1)))(batch)
    np.testing.assert_allclose(batch_grad, ((0.0, 0.0), (0.6, 0.8)), rtol=1e-15)

    with phx.config.context(phx.config.NumericsConfig(dtype_promotion="strict")):
        f32_zero = jnp.zeros((2,), dtype=jnp.float32)
        f32_grad = jax.jit(jax.grad(safe_norm))(f32_zero)
        assert f32_grad.dtype == jnp.float32
        np.testing.assert_array_equal(f32_grad, (0.0, 0.0))

    complex_vec = jnp.asarray((3.0 + 0.0j, 0.0 + 4.0j), dtype=jnp.complex128)
    np.testing.assert_allclose(safe_norm(complex_vec), 5.0, rtol=1e-15)

    with pytest.raises(TypeError, match="axis"):
        safe_norm(vec, axis=True)
    with pytest.raises(TypeError, match="keepdims"):
        # ty: ignore[invalid-argument-type]
        safe_norm(vec, keepdims=1)

    # Scaling guards prevent float32 underflow/overflow in both primals and AD.
    tiny_f32 = jnp.asarray((1.0e-25, 0.0, 0.0), dtype=jnp.float32)
    huge_f32 = jnp.asarray((1.0e20, 0.0, 0.0), dtype=jnp.float32)
    with phx.config.context(phx.config.NumericsConfig(dtype_promotion="strict")):
        for probe in (tiny_f32, huge_f32):
            val = jax.jit(safe_norm)(probe)
            assert val.dtype == jnp.float32
            np.testing.assert_allclose(val, probe[0], rtol=1e-6)
            g_rev = jax.jit(jax.grad(safe_norm))(probe)
            g_fwd = jax.jit(jax.jacfwd(safe_norm))(probe)
            assert g_rev.dtype == jnp.float32
            assert g_fwd.dtype == jnp.float32
            np.testing.assert_allclose(g_rev, (1.0, 0.0, 0.0), atol=1e-6)
            np.testing.assert_allclose(g_fwd, (1.0, 0.0, 0.0), atol=1e-6)

    # Integer inputs promote through inexact_result_type without Python float literals.
    int_norm = safe_norm(jnp.asarray((3, 4), dtype=jnp.int32))
    np.testing.assert_allclose(int_norm, 5.0, rtol=1e-6)

    # Forcing the nonzero branch at x = 0 must preserve zero primal and zero gradient.
    with (
        collect_switches() as forced_records,
        force_switch_branch({"branch.norm_zero": True}),
    ):
        forced_val = safe_norm(zero, owner="branch.norm_zero")
        forced_grad = jax.grad(lambda z: safe_norm(z, owner="branch.norm_zero"))(zero)
        _, forced_jvp = jax.jvp(
            lambda z: safe_norm(z, owner="branch.norm_zero"),
            (zero,),
            (jnp.asarray((1.0, -2.0, 0.5), dtype=jnp.float64),),
        )
    np.testing.assert_array_equal(forced_val, 0.0)
    np.testing.assert_array_equal(forced_grad, jnp.zeros((3,), dtype=jnp.float64))
    np.testing.assert_array_equal(forced_jvp, 0.0)
    assert forced_records[0].owner == "branch.norm_zero"
    assert forced_records[0].operation == "safe_norm"
    assert forced_records[0].selected_true_fraction == pytest.approx(1.0)
    assert forced_records[0].indicator_min_abs == pytest.approx(0.0)


def test_without_slope_preserves_primals_and_poisons_jvp_and_vjp_on_mask() -> None:
    x = jnp.asarray((0.0, 2.0, -3.0), dtype=jnp.float64)

    def singular_abs(z: Array) -> Array:
        return without_slope(jnp.abs(z), z == 0.0)

    primal, tangent = jax.jvp(singular_abs, (x,), (jnp.ones_like(x),))
    np.testing.assert_allclose(primal, (0.0, 2.0, 3.0))
    assert bool(jnp.isnan(tangent[0]))
    np.testing.assert_allclose(tangent[1:], (1.0, -1.0))

    primal_vjp, pullback = jax.vjp(singular_abs, x)
    np.testing.assert_allclose(primal_vjp, (0.0, 2.0, 3.0))
    (cotangent,) = pullback(jnp.ones_like(x))
    assert bool(jnp.isnan(cotangent[0]))
    np.testing.assert_allclose(cotangent[1:], (1.0, -1.0))

    grad_vals = jax.jit(jax.grad(lambda z: jnp.sum(singular_abs(z))))(x)
    assert bool(jnp.isnan(grad_vals[0]))
    np.testing.assert_allclose(grad_vals[1:], (1.0, -1.0))

    second_at_singular = jax.grad(jax.grad(lambda z: without_slope(z**2, z == 0.0)))(
        jnp.asarray(0.0, dtype=jnp.float64)
    )
    second_away = jax.grad(jax.grad(lambda z: without_slope(z**2, z == 0.0)))(
        jnp.asarray(2.0, dtype=jnp.float64)
    )
    assert bool(jnp.isnan(second_at_singular))
    np.testing.assert_allclose(second_away, 2.0)

    with pytest.raises(ValueError, match="cannot broadcast"):
        without_slope(jnp.asarray(1.0), jnp.asarray((True, False)))


def test_collect_switches_records_eager_stats_and_traced_sites_without_host_sync() -> (
    None
):
    lazy_calls = 0

    def _indicator() -> Array:
        nonlocal lazy_calls
        lazy_calls += 1
        return jnp.asarray((-0.5, 0.02, 1.5), dtype=jnp.float64)

    with collect_switches() as records:
        _ = switch_where(
            "contact.gap_active",
            jnp.asarray((False, True, True)),
            jnp.asarray((1.0, 2.0, 3.0)),
            jnp.asarray((0.0, 0.0, 0.0)),
            indicator=_indicator,
            resolution=lambda: 0.05,
        )
        _ = switch_maximum(
            "contact.penetration",
            jnp.asarray((-0.2, 0.4)),
            0.0,
            resolution=0.05,
        )
        _ = switch_minimum(
            "magnetics.limit", jnp.asarray((1.0, 1.01)), 1.0, resolution=0.05
        )
        _ = switch_clip(
            "actuator.duty", jnp.asarray((0.5, 0.99)), 0.0, 1.0, resolution=0.05
        )
        _ = switch_abs("friction.slip", jnp.asarray((-0.0, 2.0)))
        _ = safe_norm(jnp.asarray((0.0, 0.0)), owner="friction.tangent_norm")
        # Excluded operations must not emit switch audit records.
        _ = static_select(jnp.asarray(True), 1.0, 2.0)
        _ = domain_guard(jnp.asarray(True), 1.0, 0.0)

    assert lazy_calls == 1
    assert len(records) == 6
    assert all(isinstance(rec, SwitchSiteRecord) for rec in records)

    rec_where, rec_max, rec_min, rec_clip, rec_abs, rec_norm = records
    assert rec_where.owner == "contact.gap_active"
    assert rec_where.operation == "where"
    assert not rec_where.traced
    assert rec_where.indicator_min_abs == pytest.approx(0.02)
    assert rec_where.resolution == pytest.approx(0.05)
    assert rec_where.crossed_threshold is True
    assert rec_where.selected_true_fraction == pytest.approx(2.0 / 3.0)

    assert rec_max.operation == "maximum"
    assert rec_max.indicator_min_abs == pytest.approx(0.2)
    assert rec_max.crossed_threshold is False
    assert rec_max.selected_true_fraction == pytest.approx(0.5)

    assert rec_min.operation == "minimum"
    assert rec_min.indicator_min_abs == pytest.approx(0.0)
    assert rec_min.crossed_threshold is True

    assert rec_clip.operation == "clip"
    assert rec_clip.indicator_min_abs == pytest.approx(0.01)
    assert rec_clip.crossed_threshold is True
    assert rec_clip.selected_true_fraction == pytest.approx(1.0)

    assert rec_abs.operation == "abs"
    assert rec_abs.indicator_min_abs == pytest.approx(0.0)
    assert rec_abs.resolution is None
    assert rec_abs.crossed_threshold is True

    assert rec_norm.operation == "safe_norm"
    assert rec_norm.indicator_min_abs == pytest.approx(0.0)
    assert rec_norm.crossed_threshold is True
    assert rec_norm.selected_true_fraction == pytest.approx(0.0)

    @jax.jit
    def traced_program(z: Array) -> Array:
        y = switch_where(
            "jit.site_where",
            z > 0.0,
            z**2,
            -z,
            indicator=lambda: z,
            resolution=lambda: 1e-3,
        )
        return switch_abs("jit.site_abs", y, resolution=1e-3)

    with collect_switches() as jit_records:
        out = traced_program(jnp.asarray((-2.0, 3.0), dtype=jnp.float64))
    np.testing.assert_allclose(out, (2.0, 9.0))
    assert len(jit_records) == 2
    for rec in jit_records:
        assert rec.traced is True
        assert rec.indicator_min_abs is None
        assert rec.resolution is None
        assert rec.crossed_threshold is None
        assert rec.selected_true_fraction is None

    with collect_switches() as grad_records:
        grad_out = jax.grad(lambda z: switch_abs("grad.site_abs", z))(
            jnp.asarray(-2.0, dtype=jnp.float64)
        )
    np.testing.assert_allclose(grad_out, -1.0)
    assert len(grad_records) == 1
    assert grad_records[0].traced is True


def test_force_switch_branch_overrides_primals_gradients_and_nests_cleanly() -> None:
    x = jnp.asarray((-2.0, 3.0), dtype=jnp.float64)

    with force_switch_branch({"branch.abs": True}):
        out_true = switch_abs("branch.abs", x)
        grad_true = jax.grad(lambda z: jnp.sum(switch_abs("branch.abs", z)))(x)
    np.testing.assert_allclose(out_true, x)
    np.testing.assert_allclose(grad_true, (1.0, 1.0))

    with force_switch_branch({"branch.abs": False}):
        out_false = jax.jit(lambda z: switch_abs("branch.abs", z))(x)
        grad_false = jax.grad(lambda z: jnp.sum(switch_abs("branch.abs", z)))(x)
    np.testing.assert_allclose(out_false, -x)
    np.testing.assert_allclose(grad_false, (-1.0, -1.0))

    with (
        collect_switches() as records,
        force_switch_branch(
            {
                "branch.where": False,
                "branch.max": True,
                "branch.min": False,
                "branch.clip": True,
                "branch.norm": False,
            }
        ),
    ):
        np.testing.assert_allclose(
            switch_where("branch.where", jnp.asarray((True, True)), 10.0, -5.0),
            (-5.0, -5.0),
        )
        np.testing.assert_allclose(
            switch_maximum("branch.max", jnp.asarray(1.0), jnp.asarray(5.0)), 1.0
        )
        np.testing.assert_allclose(
            switch_minimum("branch.min", jnp.asarray(1.0), jnp.asarray(5.0)), 5.0
        )
        np.testing.assert_allclose(
            switch_clip("branch.clip", jnp.asarray(5.0), 0.0, 1.0), 5.0
        )
        np.testing.assert_allclose(
            safe_norm(jnp.asarray((3.0, 4.0)), owner="branch.norm"), 0.0
        )
        # Unlisted owner retains natural behavior.
        np.testing.assert_allclose(switch_abs("branch.other", jnp.asarray(-4.0)), 4.0)

    assert records[0].selected_true_fraction == pytest.approx(0.0)
    assert records[4].selected_true_fraction == pytest.approx(0.0)

    with force_switch_branch({"branch.clip": False}):
        clamped = switch_clip(
            "branch.clip", jnp.asarray((0.2, 0.8), dtype=jnp.float64), 0.0, 1.0
        )
        clamped_grad = jax.grad(
            lambda z: jnp.sum(switch_clip("branch.clip", z, 0.0, 1.0))
        )(jnp.asarray((0.2, 0.8), dtype=jnp.float64))
    np.testing.assert_allclose(clamped, (0.0, 1.0))
    np.testing.assert_allclose(clamped_grad, (0.0, 0.0))

    with force_switch_branch({"branch.a": True}):
        with force_switch_branch({"branch.b": False}):
            np.testing.assert_allclose(switch_abs("branch.a", jnp.asarray(-3.0)), -3.0)
            np.testing.assert_allclose(switch_abs("branch.b", jnp.asarray(3.0)), -3.0)
        np.testing.assert_allclose(switch_abs("branch.a", jnp.asarray(-3.0)), -3.0)
        np.testing.assert_allclose(switch_abs("branch.b", jnp.asarray(3.0)), 3.0)

    with pytest.raises(TypeError, match="mapping"):
        with force_switch_branch([("branch.a", True)]):  # ty: ignore[invalid-argument-type]
            pass
    with pytest.raises(TypeError, match="bool"):
        with force_switch_branch({"branch.a": 1}):  # ty: ignore[invalid-argument-type]
            pass


def test_poison_domain_guards_detects_fallback_usage_without_breaking_valid_runs() -> (
    None
):
    def guarded_sqrt(z: Array) -> Array:
        safe = z > 0.0
        safe_z = jnp.where(safe, z, 1.0)
        return domain_guard(safe, jnp.sqrt(safe_z), 0.0)

    valid_x = jnp.asarray((1.0, 4.0, 9.0), dtype=jnp.float64)
    mixed_x = jnp.asarray((4.0, -1.0, 9.0), dtype=jnp.float64)

    with poison_domain_guards():
        valid_out = jax.jit(guarded_sqrt)(valid_x)
        valid_grad = jax.jit(jax.grad(lambda z: jnp.sum(guarded_sqrt(z))))(valid_x)
        mixed_out = jax.jit(guarded_sqrt)(mixed_x)

    np.testing.assert_allclose(valid_out, (1.0, 2.0, 3.0), rtol=1e-15)
    np.testing.assert_allclose(valid_grad, (0.5, 0.25, 1.0 / 6.0), rtol=1e-15)
    np.testing.assert_allclose(mixed_out[0], 2.0)
    assert bool(jnp.isnan(mixed_out[1]))
    np.testing.assert_allclose(mixed_out[2], 3.0)

    # Exiting the context restores the normal fallback.
    np.testing.assert_allclose(guarded_sqrt(mixed_x), (2.0, 0.0, 3.0))


def test_validate_branch_switches_and_owner_capability_metadata() -> None:
    jump = SwitchDeclaration(
        "contact.stick_slip", "Tangential traction", smoothness="jump"
    )
    kink = SwitchDeclaration(
        "contact.normal_gap", "Normal gap", unit=METER, smoothness="kink"
    )
    c1 = SwitchDeclaration(
        "magnetics.bh_knee", "Magnetic field |B|", unit=TESLA, smoothness="c1"
    )
    smooth = SwitchDeclaration(
        "hydro.regularization", "Kernel scale", smoothness="smooth"
    )

    ordered = validate_branch_switches(BranchDifferentiationPolicy.SMOOTH, (smooth, c1))
    assert tuple(item.owner for item in ordered) == (
        "hydro.regularization",
        "magnetics.bh_knee",
    )

    with pytest.raises(ValueError, match="cannot declare 'jump' or 'kink'"):
        validate_branch_switches(BranchDifferentiationPolicy.SMOOTH, (c1, jump))
    with pytest.raises(ValueError, match="cannot declare 'jump' or 'kink'"):
        validate_branch_switches(BranchDifferentiationPolicy.SMOOTH, (kink,))
    with pytest.raises(ValueError, match="cannot declare 'jump' or 'kink'"):
        branch_policy_contract(
            BranchDifferentiationPolicy.SMOOTH,
            surfaces=(DerivativeSurface.INPUT,),
            switches=(kink,),
        )

    for permissive_policy in (
        BranchDifferentiationPolicy.BRANCHWISE,
        BranchDifferentiationPolicy.FROZEN_DECISION,
        BranchDifferentiationPolicy.SMOOTH_SURROGATE,
        BranchDifferentiationPolicy.EVENT_AWARE,
        BranchDifferentiationPolicy.UNSUPPORTED,
    ):
        validated = validate_branch_switches(permissive_policy, (jump, kink, c1, smooth))
        assert tuple(item.owner for item in validated) == (
            "contact.normal_gap",
            "contact.stick_slip",
            "hydro.regularization",
            "magnetics.bh_knee",
        )

    dup = SwitchDeclaration("contact.normal_gap", "Duplicate owner", smoothness="smooth")
    with pytest.raises(ValueError, match="unique"):
        validate_branch_switches(BranchDifferentiationPolicy.BRANCHWISE, (kink, dup))
    with pytest.raises(TypeError, match="BranchDifferentiationPolicy"):
        # ty: ignore[invalid-argument-type]
        validate_branch_switches("smooth", (smooth,))
    with pytest.raises(TypeError, match="SwitchDeclaration"):
        # ty: ignore[invalid-argument-type]
        validate_branch_switches(BranchDifferentiationPolicy.BRANCHWISE, ("contact.gap",))

    base_cap = OwnerDerivativeCapability(
        "swimmer",
        admitted={"state": DerivativeSurface.PRIMAL_STATE},
        refused={"mesh": "fixed geometry"},
        route=DerivativeRoute.DIRECT,
    )
    assert base_cap.switches == ()
    explicit_empty_cap = OwnerDerivativeCapability(
        "swimmer",
        admitted={"state": DerivativeSurface.PRIMAL_STATE},
        refused={"mesh": "fixed geometry"},
        route=DerivativeRoute.DIRECT,
        switches=(),
    )
    assert base_cap.capability_id == explicit_empty_cap.capability_id

    cap_a = OwnerDerivativeCapability(
        "swimmer",
        admitted={"state": DerivativeSurface.PRIMAL_STATE},
        refused={"mesh": "fixed geometry"},
        route=DerivativeRoute.DIRECT,
        switches=(kink, c1),
    )
    cap_b = OwnerDerivativeCapability(
        "swimmer",
        admitted={"state": DerivativeSurface.PRIMAL_STATE},
        refused={"mesh": "fixed geometry"},
        route=DerivativeRoute.DIRECT,
        switches=(c1, kink),
    )
    assert cap_a.switches == (kink, c1)
    assert cap_a.capability_id == cap_b.capability_id
    assert cap_a.capability_id != base_cap.capability_id


def test_public_root_lazy_exports_match_owners() -> None:
    expected = (
        "RegimeWatchEvaluation",
        "RegimeWatchSpec",
        "SwitchDeclaration",
        "SwitchSiteRecord",
        "SwitchSmoothness",
        "ValidityReport",
        "WatchComparison",
        "collect_switches",
        "combine_validity_reports",
        "domain_guard",
        "evaluate_regime_watch",
        "force_switch_branch",
        "poison_domain_guards",
        "safe_norm",
        "static_select",
        "switch_abs",
        "switch_clip",
        "switch_maximum",
        "switch_minimum",
        "switch_where",
        "validate_branch_switches",
        "without_slope",
    )
    for name in expected:
        assert name in phx.__all__
        assert hasattr(phx, name)
