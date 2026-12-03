#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Tests for native dyadic VirtualBrownianTree, Lévy areas, and WienerRealization."""

from __future__ import annotations

import subprocess
import sys
import typing

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array
from jax.typing import DTypeLike

from phydrax._identity import execution_metadata_payload
from phydrax._trainable import ArrayRole, resolve_array_roles
from phydrax.stochastic import (
    AbstractBrownianIncrement,
    BrownianDType,
    BrownianIncrement,
    LevyAreaKind,
    SpaceTimeLevyArea,
    SpaceTimeTimeLevyArea,
    VirtualBrownianTree,
    WienerRealization,
)


def _chen_compose_physical(
    first: AbstractBrownianIncrement,
    second: AbstractBrownianIncrement,
) -> tuple[Array, Array, Array | None, Array | None]:
    dt = first.dt + second.dt
    w = first.W + second.W
    if isinstance(first, BrownianIncrement):
        return dt, w, None, None
    assert isinstance(first, (SpaceTimeLevyArea, SpaceTimeTimeLevyArea))
    assert isinstance(second, (SpaceTimeLevyArea, SpaceTimeTimeLevyArea))
    dtype = first.W.dtype
    p = first.dt / dt
    q = second.dt / dt
    half = jnp.asarray(0.5, dtype=dtype)
    cross = q * first.W - p * second.W
    h = p * first.H + q * second.H + half * cross
    if isinstance(first, SpaceTimeLevyArea):
        return dt, w, h, None
    assert isinstance(second, SpaceTimeTimeLevyArea)
    inv12 = jnp.asarray(1.0 / 12.0, dtype=dtype)
    k = (
        (p * p) * first.K
        + (q * q) * second.K
        + (half * p * q) * (first.H - second.H)
        + ((q - p) * inv12) * cross
    )
    return dt, w, h, k


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32], ids=["f64", "f32"])
@pytest.mark.parametrize(
    "levy_area",
    ["brownian", "space_time", "space_time_time"],
)
def test_exact_chen_additivity_and_reversal_across_arbitrary_splits(
    dtype: DTypeLike,
    levy_area: LevyAreaKind,
) -> None:
    tree = VirtualBrownianTree(
        t0=-1.5,
        t1=3.5,
        tol=2.5e-3,
        shape=(3,),
        key=jr.key(17),
        dtype=dtype,
        levy_area=levy_area,
    )
    atol = 5e-14 if jnp.dtype(dtype) == jnp.dtype(jnp.float64) else 5e-6

    triples = [
        (-1.5, 0.37, 3.5),
        (-1.123456, 0.456789, 2.789012),
        (1.0 - 1e-3, 1.0, 1.0 + 1e-3),  # straddles exact midpoint 1.0
        (-0.25, 1.0, 2.25),  # exact dyadic points
        (0.1001, 0.1004, 0.1009),  # inside one leaf
        (0.1001, 0.1004, 2.6),  # first pair in one leaf, third far away
        (2.4, -0.3, 3.1),  # reverse + forward non-monotone split
    ]
    for a, b, c in triples:
        inc_ab = tree.evaluate(a, b)
        inc_bc = tree.evaluate(b, c)
        inc_ac = tree.evaluate(a, c)
        dt_c, w_c, h_c, k_c = _chen_compose_physical(inc_ab, inc_bc)
        np.testing.assert_allclose(
            np.asarray(dt_c), np.asarray(inc_ac.dt), atol=atol, rtol=atol
        )
        np.testing.assert_allclose(
            np.asarray(w_c), np.asarray(inc_ac.W), atol=atol, rtol=atol
        )
        if isinstance(inc_ac, (SpaceTimeLevyArea, SpaceTimeTimeLevyArea)):
            assert h_c is not None
            np.testing.assert_allclose(
                np.asarray(h_c), np.asarray(inc_ac.H), atol=atol, rtol=atol
            )
        if isinstance(inc_ac, SpaceTimeTimeLevyArea):
            assert k_c is not None
            np.testing.assert_allclose(
                np.asarray(k_c), np.asarray(inc_ac.K), atol=atol, rtol=atol
            )

    # Reverse symmetry: W and K negate, H is invariant
    fwd = tree.evaluate(0.17, 2.63)
    rev = tree.evaluate(2.63, 0.17)
    np.testing.assert_allclose(np.asarray(rev.dt), -np.asarray(fwd.dt), atol=atol)
    np.testing.assert_allclose(np.asarray(rev.W), -np.asarray(fwd.W), atol=atol)
    if isinstance(fwd, (SpaceTimeLevyArea, SpaceTimeTimeLevyArea)):
        assert isinstance(rev, (SpaceTimeLevyArea, SpaceTimeTimeLevyArea))
        np.testing.assert_allclose(np.asarray(rev.H), np.asarray(fwd.H), atol=atol)
    if isinstance(fwd, SpaceTimeTimeLevyArea):
        assert isinstance(rev, SpaceTimeTimeLevyArea)
        np.testing.assert_allclose(np.asarray(rev.K), -np.asarray(fwd.K), atol=atol)

    # Single-argument evaluate(t) matches evaluate(tree.t0, t) and zero-width is zero
    single = tree.evaluate(1.23)
    from_start = tree.evaluate(tree.t0, 1.23)
    np.testing.assert_array_equal(np.asarray(single.W), np.asarray(from_start.W))
    np.testing.assert_array_equal(
        np.asarray(tree.evaluate_increment(0.17, 2.63)), np.asarray(fwd.W)
    )
    zero_inc = tree.evaluate(0.73, 0.73)
    np.testing.assert_array_equal(np.asarray(zero_inc.dt), np.asarray(0.0, dtype=dtype))
    np.testing.assert_array_equal(np.asarray(zero_inc.W), np.zeros((3,), dtype=dtype))


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32], ids=["f64", "f32"])
def test_statistical_moments_and_disjoint_independence(dtype: DTypeLike) -> None:
    n_samples = 65_536
    keys = jr.split(jr.key(2026), n_samples)
    t0_tree, t1_tree = 1.5, 5.5
    a, b, c = 2.42, 3.5, 4.18
    dt_ab = b - a
    dt_bc = c - b

    def sample_stt(key: Array) -> tuple[Array, Array, Array, Array, Array, Array]:
        tree = VirtualBrownianTree(
            t0=t0_tree,
            t1=t1_tree,
            tol=1e-3,
            shape=(),
            key=key,
            dtype=dtype,
            levy_area="space_time_time",
        )
        inc_ab = tree.evaluate(a, b)
        inc_bc = tree.evaluate(b, c)
        assert isinstance(inc_ab, SpaceTimeTimeLevyArea)
        assert isinstance(inc_bc, SpaceTimeTimeLevyArea)
        return inc_ab.W, inc_ab.H, inc_ab.K, inc_bc.W, inc_bc.H, inc_bc.K

    w1, h1, k1, w2, h2, k2 = jax.jit(jax.vmap(sample_stt))(keys)
    w1_np = np.asarray(w1, dtype=np.float64)
    h1_np = np.asarray(h1, dtype=np.float64)
    k1_np = np.asarray(k1, dtype=np.float64)
    w2_np = np.asarray(w2, dtype=np.float64)
    h2_np = np.asarray(h2, dtype=np.float64)
    k2_np = np.asarray(k2, dtype=np.float64)

    # Means are zero within 4.5 standard errors
    assert abs(np.mean(w1_np)) < 4.5 * np.sqrt(dt_ab / n_samples)
    assert abs(np.mean(h1_np)) < 4.5 * np.sqrt((dt_ab / 12.0) / n_samples)
    assert abs(np.mean(k1_np)) < 4.5 * np.sqrt((dt_ab / 720.0) / n_samples)

    # Exact variances: Var(W)=dt, Var(H)=dt/12, Var(K)=dt/720
    assert np.var(w1_np) == pytest.approx(dt_ab, rel=0.025)
    assert np.var(h1_np) == pytest.approx(dt_ab / 12.0, rel=0.025)
    assert np.var(k1_np) == pytest.approx(dt_ab / 720.0, rel=0.025)
    assert np.var(w2_np) == pytest.approx(dt_bc, rel=0.025)

    # Mutual orthogonality of (W, H, K) on [a, b]
    assert abs(np.corrcoef(w1_np, h1_np)[0, 1]) < 0.02
    assert abs(np.corrcoef(w1_np, k1_np)[0, 1]) < 0.02
    assert abs(np.corrcoef(h1_np, k1_np)[0, 1]) < 0.02

    # Disjoint-interval independence between [a, b] and [b, c]
    assert abs(np.corrcoef(w1_np, w2_np)[0, 1]) < 0.02
    assert abs(np.corrcoef(h1_np, h2_np)[0, 1]) < 0.02
    assert abs(np.corrcoef(k1_np, k2_np)[0, 1]) < 0.02
    assert abs(np.corrcoef(w1_np, h2_np)[0, 1]) < 0.02


@pytest.mark.strict_jax
def test_space_time_and_small_straddling_subinterval_moments_in_float32() -> None:
    n_samples = 32_768
    keys = jr.split(jr.key(99), n_samples)
    a, b = 0.499, 0.501
    dt_true = b - a

    def sample_st(key: Array) -> tuple[Array, Array]:
        tree = VirtualBrownianTree(
            t0=0.0,
            t1=1.0,
            tol=1e-4,
            shape=(),
            key=key,
            dtype=jnp.float32,
            levy_area="space_time",
        )
        inc = tree.evaluate(a, b)
        assert isinstance(inc, SpaceTimeLevyArea)
        return inc.W, inc.H

    w, h = jax.jit(jax.vmap(sample_st))(keys)
    w_np = np.asarray(w, dtype=np.float64)
    h_np = np.asarray(h, dtype=np.float64)
    assert np.var(w_np) == pytest.approx(dt_true, rel=0.03)
    assert np.var(h_np) == pytest.approx(dt_true / 12.0, rel=0.03)
    assert abs(np.corrcoef(w_np, h_np)[0, 1]) < 0.025


def test_boundary_roundoff_clamping_and_fail_closed_out_of_bounds() -> None:
    tree = VirtualBrownianTree(
        t0=0.0,
        t1=1.0,
        tol=1e-3,
        shape=(2,),
        key=jr.key(7),
        levy_area="space_time_time",
    )
    exact_full = tree.evaluate(0.0, 1.0)
    clamped_full = tree.evaluate(-1e-16, 1.0 + 1e-16)
    assert isinstance(exact_full, SpaceTimeTimeLevyArea)
    assert isinstance(clamped_full, SpaceTimeTimeLevyArea)
    np.testing.assert_array_equal(np.asarray(clamped_full.dt), np.asarray(exact_full.dt))
    np.testing.assert_array_equal(np.asarray(clamped_full.W), np.asarray(exact_full.W))
    np.testing.assert_array_equal(np.asarray(clamped_full.H), np.asarray(exact_full.H))
    np.testing.assert_array_equal(np.asarray(clamped_full.K), np.asarray(exact_full.K))

    with pytest.raises(eqx.EquinoxRuntimeError, match="outside"):
        tree.evaluate(-1e-8, 0.5)
    with pytest.raises(eqx.EquinoxRuntimeError, match="outside"):
        tree.evaluate(0.5, 1.0 + 1e-8)
    with pytest.raises(eqx.EquinoxRuntimeError, match="outside"):
        tree.evaluate(jnp.nan)
    with pytest.raises(eqx.EquinoxRuntimeError, match="outside"):
        tree.evaluate(jnp.inf)


@pytest.mark.strict_jax
@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32], ids=["f64", "f32"])
@pytest.mark.parametrize(
    "levy_area",
    ["brownian", "space_time", "space_time_time"],
)
def test_strict_jax_jit_vmap_and_determinism(
    dtype: DTypeLike,
    levy_area: LevyAreaKind,
) -> None:
    expected_dtype = jnp.dtype(dtype)
    tree = VirtualBrownianTree(
        t0=0.0,
        t1=2.0,
        tol=1e-3,
        shape=(2, 3),
        key=jr.key(31),
        dtype=dtype,
        levy_area=levy_area,
    )
    starts = jnp.asarray([0.0, 0.35, 1.1], dtype=jnp.float64)
    ends = jnp.asarray([0.35, 1.1, 2.0], dtype=jnp.float64)

    @jax.jit
    def eval_batch(t_start: Array, t_end: Array) -> AbstractBrownianIncrement:
        return jax.vmap(tree.evaluate)(t_start, t_end)

    batch_1 = eval_batch(starts, ends)
    batch_2 = eval_batch(starts, ends)
    assert batch_1.dt.dtype == expected_dtype
    assert batch_1.W.dtype == expected_dtype
    assert batch_1.dt.shape == (3,)
    assert batch_1.W.shape == (3, 2, 3)
    np.testing.assert_array_equal(np.asarray(batch_1.W), np.asarray(batch_2.W))

    # Strict JAX check for WienerRealization.increments as well
    if levy_area == "brownian":
        realization = WienerRealization.antithetic(
            jr.key(5), (2,), support=(0.0, 2.0), num_pairs=2, tolerance=1e-3
        )
        incs = jax.jit(lambda s, e: realization.increments(s, e, dtype=dtype))(
            starts, ends
        )
        assert incs.dtype == expected_dtype
        assert incs.shape == (4, 3, 2)
        np.testing.assert_array_equal(np.asarray(incs[0]), -np.asarray(incs[1]))


def test_rbg_path_batch_matches_scalar_key_evaluation() -> None:
    keys = jr.split(jr.key(7, impl="rbg"), 2)

    def evaluate(key: Array, start: Array, end: Array) -> Array:
        tree = VirtualBrownianTree(0.0, 1.0, 0.5, (), key)
        return tree.evaluate_increment(start, end)

    starts = jnp.array([0.0, 0.502], dtype=jnp.float64)
    ends = jnp.array([1.0, 0.706], dtype=jnp.float64)
    batched = jax.jit(jax.vmap(evaluate))(keys, starts, ends)
    expected = jnp.stack(
        (evaluate(keys[0], starts[0], ends[0]), evaluate(keys[1], starts[1], ends[1]))
    )
    np.testing.assert_allclose(np.asarray(batched), np.asarray(expected), rtol=1e-13)


@pytest.mark.parametrize("half_width", [2.0**-32, 2.0**-10], ids=["tiny", "wide"])
def test_float32_tree_preserves_levy_areas_within_one_subcell(half_width: float) -> None:
    tree = VirtualBrownianTree(
        0.0, 1.0, 1.0, (), jr.key(7), dtype=jnp.float32, levy_area="space_time_time"
    )
    # Use a symmetric subinterval of one terminal cell. The cubic interpolation
    # preserves scaled H and K under a restriction centered at its midpoint.
    left, right = 1.0 / 128.0, 2.0 / 128.0
    midpoint = (left + right) * 0.5
    full = tree.evaluate(left, right)
    inner = tree.evaluate(midpoint - half_width, midpoint + half_width)
    assert isinstance(full, SpaceTimeTimeLevyArea)
    assert isinstance(inner, SpaceTimeTimeLevyArea)
    ratio = 2.0 * half_width / (right - left)
    w, h, k = (float(full.W), float(full.H), float(full.K))
    np.testing.assert_allclose(
        np.array([inner.W, inner.H, inner.K], dtype=np.float64),
        [ratio * (w + 30.0 * (ratio * ratio - 1.0) * k), ratio**2 * h, ratio**3 * k],
        rtol=2e-6,
        atol=0.0,
    )


def test_virtual_brownian_tree_rejects_unsafe_rbg_key() -> None:
    with pytest.raises(ValueError, match="unsafe_rbg fold_in collisions"):
        VirtualBrownianTree(0.0, 1.0, 1e-3, (), jr.key(0, impl="unsafe_rbg"))


def test_wiener_realization_rejects_unsafe_rbg_key() -> None:
    with pytest.raises(ValueError, match="unsafe_rbg fold_in collisions"):
        WienerRealization(jr.key(0, impl="unsafe_rbg"), (1,), support=(0.0, 1.0))


def test_constructor_contracts_key_refusal_max_depth_and_roles() -> None:
    # Legacy uint32[2] PRNGKey is refused
    with pytest.raises(TypeError, match="typed PRNG key"):
        VirtualBrownianTree(0.0, 1.0, 1e-3, (2,), jr.PRNGKey(0))
    with pytest.raises(TypeError, match="typed PRNG key"):
        WienerRealization(jr.PRNGKey(0), (2,), support=(0.0, 1.0))

    # Non-scalar key is refused
    with pytest.raises(ValueError, match="scalar key"):
        VirtualBrownianTree(0.0, 1.0, 1e-3, (2,), jr.split(jr.key(0), 2))

    # Invalid bounds, tol, dtype, shape, levy_area, abstract instantiation
    with pytest.raises(ValueError, match="t1 > t0"):
        VirtualBrownianTree(1.0, 1.0, 1e-3, (2,), jr.key(0))
    with pytest.raises(ValueError, match="positive"):
        VirtualBrownianTree(0.0, 1.0, 0.0, (2,), jr.key(0))
    with pytest.raises(ValueError, match="float32 or float64"):
        VirtualBrownianTree(0.0, 1.0, 1e-3, (2,), jr.key(0), dtype=jnp.float16)
    with pytest.raises(ValueError, match="positive"):
        VirtualBrownianTree(0.0, 1.0, 1e-3, (0,), jr.key(0))
    with pytest.raises(ValueError, match="levy_area"):
        VirtualBrownianTree(
            0.0,
            1.0,
            1e-3,
            (2,),
            jr.key(0),
            levy_area="invalid",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(TypeError, match="abstract"):
        AbstractBrownianIncrement()  # ty: ignore[missing-argument]

    # max_depth clamping & physical vs normalized tolerance
    tree_f64 = VirtualBrownianTree(2.0, 12.0, 0.05, (2,), jr.key(1))
    assert float(tree_f64.tolerance) == pytest.approx(0.05)
    assert float(tree_f64.tol) == pytest.approx(0.005)
    assert tree_f64.max_depth == 8  # ceil(-log2(0.005))

    tree_deep_f64 = VirtualBrownianTree(0.0, 1.0, 1e-20, (2,), jr.key(1))
    assert tree_deep_f64.max_depth == 53

    tree_deep_f32 = VirtualBrownianTree(
        0.0, 1.0, 1e-12, (2,), jr.key(1), dtype=jnp.float32
    )
    assert tree_deep_f32.max_depth == 23

    tree_capped = VirtualBrownianTree(0.0, 1.0, 1e-6, (2,), jr.key(1), max_depth=5)
    assert tree_capped.max_depth == 5

    # NonTrainableState marks every array leaf FIXED with zero violations
    tree_roles = resolve_array_roles(tree_f64)
    assert not tree_roles.violations
    assert all(role is ArrayRole.FIXED for role in tree_roles.roles)
    inc_roles = resolve_array_roles(tree_f64.evaluate(2.0, 5.0))
    assert not inc_roles.violations
    assert all(role is ArrayRole.FIXED for role in inc_roles.roles)


@pytest.mark.strict_jax
def test_wiener_realization_brownian_tree_helper_matches_increments() -> None:
    single = WienerRealization.independent(
        jr.key(11), (2,), support=(1.0, 3.0), tolerance=1e-3
    )
    tree = single.brownian_tree()
    assert tree.levy_area == "brownian"
    assert tree.dtype == "float64"
    assert float(tree.tolerance) == pytest.approx(1e-3)
    np.testing.assert_array_equal(
        np.asarray(tree.evaluate_increment(1.2, 2.7)),
        np.asarray(single.increments(jnp.asarray(1.2), jnp.asarray(2.7))),
    )

    batched = WienerRealization.independent(
        jr.key(12),
        (2,),
        support=(0.0, 1.0),
        sample_shape=(3,),
        tolerance=1e-3,
        levy_area="space_time_time",
    )
    with pytest.raises(ValueError, match="path_key"):
        batched.brownian_tree()
    path_tree = batched.brownian_tree(batched.path_keys[1], dtype=jnp.float32)
    assert path_tree.levy_area == "space_time_time"
    assert path_tree.dtype == "float32"
    inc = path_tree.evaluate(0.1, 0.8)
    assert isinstance(inc, SpaceTimeTimeLevyArea)
    assert inc.K.shape == (2,)
    assert inc.K.dtype == jnp.dtype(jnp.float32)


def test_wiener_and_brownian_tree_never_import_diffrax_lineax_optimistix() -> None:
    script = (
        "import sys\n"
        "import jax.numpy as jnp\n"
        "import jax.random as jr\n"
        "from phydrax.stochastic._brownian_tree import VirtualBrownianTree\n"
        "from phydrax.stochastic._wiener import WienerRealization\n"
        "r = WienerRealization.independent(jr.key(0), (2,), support=(0.0, 1.0), sample_shape=(2,))\n"
        "inc = r.increments(jnp.asarray([0.0, 0.25]), jnp.asarray([0.25, 1.0]))\n"
        "assert inc.shape == (2, 2, 2)\n"
        "t = VirtualBrownianTree(0.0, 1.0, 1e-3, (2,), jr.key(1), levy_area='space_time_time')\n"
        "out = t.evaluate(0.1, 0.9)\n"
        "assert out.W.shape == (2,)\n"
        "forbidden = {'diffrax', 'lineax', 'optimistix'} & set(sys.modules)\n"
        "assert not forbidden, f'Forbidden imports loaded: {sorted(forbidden)}'\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


@pytest.mark.parametrize(
    ("a", "mid", "b", "tol"),
    [
        pytest.param(0.25, 0.43, 0.75, 1.0, id="root-leaf-tol-1"),
        pytest.param(0.002, 0.0037, 0.006, 1e-2, id="subleaf-tol-1e-2"),
    ],
)
def test_same_node_subleaf_moments_and_chen_additivity(
    a: float,
    mid: float,
    b: float,
    tol: float,
) -> None:
    n_samples = 20_000
    keys = jr.split(jr.key(2027), n_samples)
    dt = b - a

    def sample_subleaf(key: Array) -> tuple[Array, Array, Array]:
        tree = VirtualBrownianTree(
            t0=0.0,
            t1=1.0,
            tol=tol,
            shape=(),
            key=key,
            dtype=jnp.float64,
            levy_area="space_time_time",
        )
        inc = tree.evaluate(a, b)
        assert isinstance(inc, SpaceTimeTimeLevyArea)
        return inc.W, inc.H, inc.K

    w, h, k = jax.jit(jax.vmap(sample_subleaf))(keys)
    w_np = np.asarray(w, dtype=np.float64)
    h_np = np.asarray(h, dtype=np.float64)
    k_np = np.asarray(k, dtype=np.float64)

    assert np.var(w_np) == pytest.approx(dt, rel=0.03)
    assert np.var(h_np) == pytest.approx(dt / 12.0, rel=0.03)
    assert np.var(k_np) == pytest.approx(dt / 720.0, rel=0.03)
    assert abs(np.corrcoef(w_np, h_np)[0, 1]) < 0.03
    assert abs(np.corrcoef(w_np, k_np)[0, 1]) < 0.03
    assert abs(np.corrcoef(h_np, k_np)[0, 1]) < 0.03

    tree_check = VirtualBrownianTree(
        t0=0.0,
        t1=1.0,
        tol=tol,
        shape=(2,),
        key=jr.key(42),
        dtype=jnp.float64,
        levy_area="space_time_time",
    )
    inc_am = tree_check.evaluate(a, mid)
    inc_mb = tree_check.evaluate(mid, b)
    inc_ab = tree_check.evaluate(a, b)
    assert isinstance(inc_ab, SpaceTimeTimeLevyArea)
    dt_c, w_c, h_c, k_c = _chen_compose_physical(inc_am, inc_mb)
    assert h_c is not None and k_c is not None
    np.testing.assert_allclose(np.asarray(dt_c), np.asarray(inc_ab.dt), atol=5e-14)
    np.testing.assert_allclose(np.asarray(w_c), np.asarray(inc_ab.W), atol=5e-14)
    np.testing.assert_allclose(np.asarray(h_c), np.asarray(inc_ab.H), atol=5e-14)
    np.testing.assert_allclose(np.asarray(k_c), np.asarray(inc_ab.K), atol=5e-14)


def test_virtual_brownian_tree_sign_and_wiener_realization_path_signs() -> None:
    key = jr.key(123)
    pos_tree = VirtualBrownianTree(
        0.0, 1.0, 1e-3, (2,), key, levy_area="space_time_time", sign=1.0
    )
    neg_tree = VirtualBrownianTree(
        0.0, 1.0, 1e-3, (2,), key, levy_area="space_time_time", sign=-1.0
    )
    inc_pos = pos_tree.evaluate(0.15, 0.82)
    inc_neg = neg_tree.evaluate(0.15, 0.82)
    assert isinstance(inc_pos, SpaceTimeTimeLevyArea)
    assert isinstance(inc_neg, SpaceTimeTimeLevyArea)
    np.testing.assert_array_equal(np.asarray(inc_neg.W), -np.asarray(inc_pos.W))
    np.testing.assert_array_equal(np.asarray(inc_neg.H), -np.asarray(inc_pos.H))
    np.testing.assert_array_equal(np.asarray(inc_neg.K), -np.asarray(inc_pos.K))

    with pytest.raises(eqx.EquinoxRuntimeError, match="sign must be"):
        VirtualBrownianTree(0.0, 1.0, 1e-3, (2,), key, sign=2.0)

    neg_single = WienerRealization(
        jr.key(19),
        (2,),
        support=(1.0, 3.0),
        tolerance=1e-3,
        _path_signs=jnp.float64(-1.0),
    )
    neg_helper_tree = neg_single.brownian_tree()
    np.testing.assert_array_equal(
        np.asarray(neg_helper_tree.evaluate_increment(1.2, 2.7)),
        np.asarray(neg_single.increments(jnp.asarray(1.2), jnp.asarray(2.7))),
    )


def test_brownian_tree_compiler_identity_admission_and_public_dtype_export() -> None:
    assert set(typing.get_args(BrownianDType)) == {"float32", "float64"}

    tree_a = VirtualBrownianTree(
        0.0, 1.0, 1e-2, (2,), jr.key(7), levy_area="space_time_time"
    )
    tree_b = VirtualBrownianTree(
        0.0, 1.0, 1e-2, (2,), jr.key(8), levy_area="space_time_time"
    )
    t0 = jnp.float64(0.1)
    t1 = jnp.float64(0.7)
    payload_a = execution_metadata_payload(
        jax.make_jaxpr(lambda s, e: tree_a.evaluate(s, e))(t0, t1)
    )
    payload_a_repeat = execution_metadata_payload(
        jax.make_jaxpr(lambda s, e: tree_a.evaluate(s, e))(t0, t1)
    )
    payload_b = execution_metadata_payload(
        jax.make_jaxpr(lambda s, e: tree_b.evaluate(s, e))(t0, t1)
    )
    assert payload_a == payload_a_repeat
    assert payload_a != payload_b
