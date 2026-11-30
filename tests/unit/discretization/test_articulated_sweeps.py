#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Coarse articulated tree sweeps against independent float64 NumPy oracles.

Factor, substitution and force-reduction values are compared with a host
recurrence, a dense ``JᵀGJ`` forward-dynamics model and the Jacobian
transpose; derivatives and direct transposes against the owning JAX
references; batched worlds against their unbatched members; mixed precision
against a host emulation of the per-carry rounding; and every visible device
against the same oracles.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array
from jax.typing import DTypeLike

from phydrax import config as pxconfig
from phydrax.discretization.particle._articulated_sweeps import (
    _factor_world,
    _reduce_world,
    _solve_world,
    factor_articulated_inertia,
    factor_articulated_inertia_blocks,
    reduce_articulated_forces,
    reduce_articulated_forces_blocks,
    solve_articulated_factor,
    solve_articulated_factor_blocks,
)
from phydrax.execution import default_device


pytestmark = pytest.mark.strict_jax


_DTYPES = pytest.mark.parametrize(
    "dtype", (jnp.float32, jnp.float64), ids=("float32", "float64")
)
# (edges, unused body capacity)
_TREES = pytest.mark.parametrize(
    "edges,unused", ((1, 0), (5, 2), (17, 3)), ids=("single", "branch", "deep")
)

type Tree = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _skew(value: np.ndarray) -> np.ndarray:
    x, y, z = value
    return np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _tree(seed: int, edges: int, unused: int) -> Tree:
    """Branched topological tree with fixed edges and unused body capacity.

    Edge ``e`` attaches body ``e + 1`` below an earlier body, so storage order
    is topological. Returns float64 spatial inertias, twist transforms,
    subspaces (zero on fixed edges), the moving mask and int32 topology.
    """

    rng = np.random.default_rng(seed)
    bodies = edges + 1 + unused
    parents = np.asarray(
        [rng.integers(0, edge + 1) for edge in range(edges)], dtype=np.int32
    )
    children = np.arange(1, edges + 1, dtype=np.int32)
    spatial = np.zeros((bodies, 6, 6))
    for body in range(bodies):
        mass = rng.uniform(0.5, 2.0)
        factor = rng.normal(size=(3, 3))
        spatial[body, :3, :3] = mass * np.eye(3)
        spatial[body, 3:, 3:] = factor @ factor.T + 0.5 * np.eye(3)
    transforms = np.broadcast_to(np.eye(6), (edges, 6, 6)).copy()
    for edge in range(edges):
        transforms[edge, :3, 3:] = -_skew(rng.normal(size=3))
    moving = rng.random(edges) > 0.3
    if edges > 1:
        moving[1] = False
        moving[0] = True
    subspaces = rng.normal(size=(edges, 6))
    subspaces[~moving] = 0.0
    return spatial, transforms, subspaces, moving, parents, children


type Operands = tuple[Array, Array, Array, Array, Array, Array]


def _cast(tree: Tree, dtype: DTypeLike) -> Operands:
    spatial, transforms, subspaces, moving, parents, children = tree
    return (
        jnp.asarray(spatial, dtype=dtype),
        jnp.asarray(transforms, dtype=dtype),
        jnp.asarray(subspaces, dtype=dtype),
        jnp.asarray(moving),
        jnp.asarray(parents),
        jnp.asarray(children),
    )


def _host_factor(tree: Tree) -> tuple[np.ndarray, ...]:
    """Independent float64 loop of the reverse articulated recurrence."""

    spatial, transforms, subspaces, moving, parents, children = tree
    inertia = np.array(spatial, dtype=np.float64)
    edges = parents.shape[0]
    projected = np.zeros((edges, 6))
    pivots = np.zeros(edges)
    scales = np.zeros(edges)
    reciprocal = np.zeros(edges)
    for edge in reversed(range(edges)):
        child = inertia[children[edge]].copy()
        subspace = subspaces[edge]
        column = child @ subspace
        pivot = subspace @ column
        inverse = (
            1.0 / pivot if moving[edge] and np.isfinite(pivot) and pivot != 0 else 0.0
        )
        reduced = child - inverse * np.outer(column, column)
        inertia[parents[edge]] += transforms[edge].T @ reduced @ transforms[edge]
        projected[edge] = column
        pivots[edge] = pivot
        scales[edge] = np.abs(subspace) @ np.abs(child) @ np.abs(subspace)
        reciprocal[edge] = inverse
    return inertia, projected, pivots, scales, reciprocal


def _jacobian(tree: Tree) -> np.ndarray:
    """Body twists per unit edge rate, ``(6C, E)``, by forward propagation."""

    spatial, transforms, subspaces, _, parents, children = tree
    bodies = spatial.shape[0]
    edges = parents.shape[0]
    jacobian = np.zeros((bodies * 6, edges))
    for column in range(edges):
        twist = np.zeros((bodies, 6))
        for edge in range(edges):
            twist[children[edge]] = transforms[edge] @ twist[parents[edge]] + subspaces[
                edge
            ] * float(edge == column)
        jacobian[:, column] = twist.reshape(-1)
    return jacobian


def _block_inertia(spatial: np.ndarray) -> np.ndarray:
    bodies = spatial.shape[0]
    dense = np.zeros((bodies * 6, bodies * 6))
    for body in range(bodies):
        dense[6 * body : 6 * body + 6, 6 * body : 6 * body + 6] = spatial[body]
    return dense


def _host_dynamics(
    tree: Tree,
    effort: np.ndarray,
    bias: np.ndarray | None,
    convective: np.ndarray | None,
) -> np.ndarray:
    """Dense model ``a = M⁻¹(τ - Jᵀ(G A_c + p))`` on moving edges, zero elsewhere."""

    spatial, transforms, _, moving, parents, children = tree
    bodies = spatial.shape[0]
    columns = effort.shape[1]
    jacobian = _jacobian(tree)
    inertia = _block_inertia(spatial)
    mass = jacobian.T @ inertia @ jacobian
    rhs = np.array(effort, dtype=np.float64)
    for column in range(columns):
        drift = np.zeros((bodies, 6))
        if convective is not None:
            for edge in range(parents.shape[0]):
                drift[children[edge]] = (
                    transforms[edge] @ drift[parents[edge]] + convective[edge, :, column]
                )
        force = inertia @ drift.reshape(-1)
        if bias is not None:
            force = force + bias[:, :, column].reshape(-1)
        rhs[:, column] -= jacobian.T @ force
    result = np.zeros_like(rhs)
    result[moving] = np.linalg.solve(mass[np.ix_(moving, moving)], rhs[moving])
    return result


def _assert_close(
    actual: Array, expected: np.ndarray, dtype: DTypeLike, name: str
) -> None:
    host = np.asarray(actual, dtype=np.float64)
    assert host.shape == expected.shape, name
    assert np.asarray(actual).dtype == np.dtype(dtype), name
    scale = max(1.0, float(np.max(np.abs(expected), initial=0.0)))
    tolerance = 2e-3 if np.dtype(dtype) == np.dtype(np.float32) else 1e-9
    error = float(np.max(np.abs(host - expected), initial=0.0))
    assert error <= tolerance * scale, (name, error, scale)


def _factor(tree: Tree, dtype: DTypeLike) -> tuple[Array, ...]:
    return factor_articulated_inertia(*_cast(tree, dtype))


@_DTYPES
@_TREES
def test_factor_matches_host_recurrence_and_dense_determinant(
    edges: int, unused: int, dtype: DTypeLike
) -> None:
    tree = _tree(edges + unused, edges, unused)
    actual = jax.jit(factor_articulated_inertia)(*_cast(tree, dtype))
    expected = _host_factor(tree)
    for value, reference, name in zip(
        actual,
        expected,
        ("articulated", "projected", "pivots", "scales", "reciprocal"),
        strict=True,
    ):
        _assert_close(value, reference, dtype, name)
    moving = tree[3]
    reciprocal = np.asarray(actual[4])
    assert np.all(reciprocal[~moving] == 0.0)
    assert np.all(np.asarray(actual[2])[moving] > 0.0)
    if np.dtype(dtype) == np.dtype(np.float64):
        jacobian = _jacobian(tree)
        mass = jacobian.T @ _block_inertia(tree[0]) @ jacobian
        determinant = np.linalg.det(mass[np.ix_(moving, moving)])
        product = float(np.prod(np.asarray(actual[2])[moving]))
        assert abs(product - determinant) <= 1e-9 * abs(determinant)


@_DTYPES
@_TREES
@pytest.mark.parametrize("columns", (1, 3))
@pytest.mark.parametrize(
    "terms", ((False, False), (True, False), (True, True)), ids=("pure", "bias", "full")
)
def test_solve_matches_dense_forward_dynamics(
    edges: int, unused: int, columns: int, terms: tuple[bool, bool], dtype: DTypeLike
) -> None:
    tree = _tree(31 + edges, edges, unused)
    rng = np.random.default_rng(columns + 7 * edges)
    bodies = tree[0].shape[0]
    effort = rng.normal(size=(edges, columns))
    bias = rng.normal(size=(bodies, 6, columns)) if terms[0] else None
    convective = rng.normal(size=(edges, 6, columns)) if terms[1] else None
    articulated, projected, _, _, reciprocal = _factor(tree, dtype)
    _, transforms, subspaces, _, parents, children = _cast(tree, dtype)

    def solve(effort_: Array, bias_: Array | None, convective_: Array | None) -> Array:
        return solve_articulated_factor(
            articulated,
            transforms,
            subspaces,
            projected,
            reciprocal,
            parents,
            children,
            effort_,
            bias_,
            convective_,
        )

    actual = jax.jit(solve)(
        jnp.asarray(effort, dtype=dtype),
        None if bias is None else jnp.asarray(bias, dtype=dtype),
        None if convective is None else jnp.asarray(convective, dtype=dtype),
    )
    expected = _host_dynamics(tree, effort, bias, convective)
    _assert_close(actual, expected, dtype, "acceleration")
    assert np.all(np.asarray(actual)[~tree[3]] == 0.0)


@_DTYPES
@_TREES
@pytest.mark.parametrize("columns", (1, 4))
def test_force_reduction_is_the_jacobian_transpose(
    edges: int, unused: int, columns: int, dtype: DTypeLike
) -> None:
    tree = _tree(57 + edges, edges, unused)
    bodies = tree[0].shape[0]
    force = np.random.default_rng(columns).normal(size=(bodies, 6, columns))
    _, transforms, subspaces, _, parents, children = _cast(tree, dtype)
    actual = jax.jit(reduce_articulated_forces)(
        transforms, subspaces, parents, children, jnp.asarray(force, dtype=dtype)
    )
    expected = _jacobian(tree).T @ force.reshape(bodies * 6, columns)
    _assert_close(actual, expected, dtype, "effort")


@_DTYPES
def test_zero_edges_and_zero_columns_are_exact(dtype: DTypeLike) -> None:
    spatial = jnp.broadcast_to(jnp.eye(6, dtype=dtype), (2, 6, 6))
    empty = jnp.zeros((0,), dtype=jnp.int32)
    articulated, projected, pivots, scales, reciprocal = factor_articulated_inertia(
        spatial,
        jnp.zeros((0, 6, 6), dtype=dtype),
        jnp.zeros((0, 6), dtype=dtype),
        jnp.zeros((0,), dtype=jnp.bool_),
        empty,
        empty,
    )
    np.testing.assert_array_equal(articulated, spatial)
    assert projected.shape == (0, 6)
    assert pivots.shape == scales.shape == reciprocal.shape == (0,)
    force = jnp.ones((2, 6, 4), dtype=dtype)
    effort = reduce_articulated_forces(
        jnp.zeros((0, 6, 6), dtype=dtype),
        jnp.zeros((0, 6), dtype=dtype),
        empty,
        empty,
        force,
    )
    assert effort.shape == (0, 4) and effort.dtype == np.dtype(dtype)

    tree = _tree(3, 5, 1)
    factor = _factor(tree, dtype)
    _, transforms, subspaces, _, parents, children = _cast(tree, dtype)
    acceleration = solve_articulated_factor(
        factor[0],
        transforms,
        subspaces,
        factor[1],
        factor[4],
        parents,
        children,
        jnp.zeros((5, 0), dtype=dtype),
        None,
        None,
    )
    assert acceleration.shape == (5, 0)


@_DTYPES
def test_nonfinite_columns_never_mix_and_zero_products_propagate(
    dtype: DTypeLike,
) -> None:
    tree = _tree(5, 6, 1)
    articulated, projected, _, _, reciprocal = _factor(tree, dtype)
    _, transforms, subspaces, _, parents, children = _cast(tree, dtype)
    bodies = tree[0].shape[0]
    clean = np.random.default_rng(9).normal(size=(6, 3))
    poisoned = clean.copy()
    poisoned[2, 1] = np.nan
    solve = jax.jit(
        lambda effort: solve_articulated_factor(
            articulated,
            transforms,
            subspaces,
            projected,
            reciprocal,
            parents,
            children,
            effort,
            None,
            None,
        )
    )
    reference = np.asarray(solve(jnp.asarray(clean, dtype=dtype)))
    mixed = np.asarray(solve(jnp.asarray(poisoned, dtype=dtype)))
    np.testing.assert_array_equal(mixed[:, (0, 2)], reference[:, (0, 2)])
    assert np.any(np.isnan(mixed[:, 1]))

    force = np.random.default_rng(4).normal(size=(bodies, 6, 3))
    force[-2, 3, 2] = np.inf
    reduce = jax.jit(reduce_articulated_forces)
    effort = np.asarray(
        reduce(transforms, subspaces, parents, children, jnp.asarray(force, dtype=dtype))
    )
    finite = force.copy()
    finite[-2, 3, 2] = 0.0
    baseline = np.asarray(
        reduce(transforms, subspaces, parents, children, jnp.asarray(finite, dtype=dtype))
    )
    np.testing.assert_array_equal(effort[:, :2], baseline[:, :2])

    # A NaN child inertia below a fixed edge reaches its parent through the
    # zero reciprocal pivot: 0 * NaN is never skipped.
    spatial = np.array(tree[0])
    fixed_edge = 1
    spatial[tree[5][fixed_edge]] = np.nan
    nan_tree = (spatial,) + tree[1:]
    factored = jax.jit(factor_articulated_inertia)(*_cast(nan_tree, dtype))
    expected = jax.jit(_factor_world)(*_cast(nan_tree, dtype))
    for value, reference_value in zip(factored, expected, strict=True):
        np.testing.assert_array_equal(np.isnan(value), np.isnan(reference_value))
    assert np.all(np.isnan(np.asarray(factored[0])[tree[4][fixed_edge]]))


@_DTYPES
def test_zero_and_negative_pivots_follow_the_numerical_factor(dtype: DTypeLike) -> None:
    tree = _tree(13, 4, 0)
    spatial, transforms, subspaces, moving, parents, children = tree
    subspaces = np.array(subspaces)
    moving = np.array(moving)
    # A moving edge with a zero subspace has a zero pivot and no inverse.
    moving[2] = True
    subspaces[2] = 0.0
    # Body 4 is a leaf below edge 3: an indefinite inertia there yields a
    # negative pivot that the numerical factor still inverts.
    moving[3] = True
    subspaces[3] = np.asarray([1.0, -0.5, 0.25, 0.5, 0.0, 2.0])
    spatial = np.array(spatial)
    spatial[children[3]] = -np.eye(6)
    tree = (spatial, transforms, subspaces, moving, parents, children)
    _, _, pivots, _, reciprocal = jax.jit(factor_articulated_inertia)(*_cast(tree, dtype))
    _, _, host_pivots, _, host_reciprocal = _host_factor(tree)
    assert float(pivots[2]) == 0.0 and float(reciprocal[2]) == 0.0
    assert float(pivots[3]) < 0.0 and float(reciprocal[3]) < 0.0
    _assert_close(pivots, host_pivots, dtype, "pivots")
    _assert_close(reciprocal, host_reciprocal, dtype, "reciprocal")


def _devices() -> tuple[jax.Device, ...]:
    return (jax.devices("cpu")[0],) + tuple(
        device for device in jax.devices() if device.platform == "gpu"
    )


@_DTYPES
def test_safe_index_semantics_match_reference_on_every_device(dtype: DTypeLike) -> None:
    tree = _tree(21, 6, 1)
    bodies = tree[0].shape[0]
    # Negative indices wrap once; remaining out-of-range gathers clamp and
    # out-of-range scatters are dropped, exactly as jnp scalar indexing.
    parents = np.asarray([0, -bodies, 1, bodies + 3, -1, -bodies - 2], dtype=np.int32)
    children = np.asarray([1, 2, -3, 4, bodies + 5, -bodies - 4], dtype=np.int32)
    host = tree[:4] + (parents, children)
    force = np.random.default_rng(1).normal(size=(bodies, 6, 2))
    for device in _devices():
        with default_device(device):
            operands = jax.device_put(_cast(host, dtype), device)
            factor = jax.jit(factor_articulated_inertia)(*operands)
            expected = jax.jit(_factor_world)(*operands)
            for value, reference in zip(factor, expected, strict=True):
                assert value.devices() == {device}
                _assert_close(value, np.asarray(reference, np.float64), dtype, "factor")
            effort = jax.jit(reduce_articulated_forces)(
                operands[1],
                operands[2],
                operands[4],
                operands[5],
                jnp.asarray(force, dtype),
            )
            (reference_effort,) = jax.jit(_reduce_world)(
                operands[1],
                operands[2],
                operands[4],
                operands[5],
                jnp.asarray(force, dtype),
            )
            _assert_close(
                effort, np.asarray(reference_effort, np.float64), dtype, "forces"
            )
            rhs = jnp.asarray(np.random.default_rng(2).normal(size=(6, 2)), dtype)
            convective = jnp.ones((6, 6, 2), dtype)
            acceleration = jax.jit(solve_articulated_factor)(
                factor[0],
                operands[1],
                operands[2],
                factor[1],
                factor[4],
                operands[4],
                operands[5],
                rhs,
                jnp.asarray(force, dtype),
                convective,
            )
            (reference_acceleration,) = jax.jit(
                lambda *values: _solve_world(
                    *values, bodies=bodies, has_bias=True, has_convective=True
                )
            )(
                factor[0],
                operands[1],
                operands[2],
                factor[1],
                factor[4],
                operands[4],
                operands[5],
                rhs,
                jnp.asarray(force, dtype),
                convective,
            )
            _assert_close(
                acceleration,
                np.asarray(reference_acceleration, np.float64),
                dtype,
                "solve",
            )


type SolveOperands = tuple[Array, Array, Array, Array, Array, Array, Array]


def _solve_operands(tree: Tree, dtype: DTypeLike) -> SolveOperands:
    articulated, projected, _, _, reciprocal = _factor(tree, dtype)
    _, transforms, subspaces, _, parents, children = _cast(tree, dtype)
    return articulated, transforms, subspaces, projected, reciprocal, parents, children


def test_derivatives_follow_the_owning_references() -> None:
    dtype = jnp.float64
    tree = _tree(77, 7, 2)
    spatial, transforms, subspaces, moving, parents, children = _cast(tree, dtype)
    rng = np.random.default_rng(78)
    bodies = tree[0].shape[0]
    effort = jnp.asarray(rng.normal(size=(7, 2)))
    bias = jnp.asarray(rng.normal(size=(bodies, 6, 2)))
    convective = jnp.asarray(rng.normal(size=(7, 6, 2)))
    probe = jnp.asarray(rng.normal(size=(7, 2)))

    def native(spatial_: Array, transforms_: Array, subspaces_: Array) -> Array:
        articulated, projected, _, scales, reciprocal = factor_articulated_inertia(
            spatial_, transforms_, subspaces_, moving, parents, children
        )
        acceleration = solve_articulated_factor(
            articulated,
            transforms_,
            subspaces_,
            projected,
            reciprocal,
            parents,
            children,
            effort,
            bias,
            convective,
        )
        forces = reduce_articulated_forces(
            transforms_, subspaces_, parents, children, bias
        )
        return jnp.sum(probe * (acceleration + forces)) + jnp.sum(scales)

    def reference(spatial_: Array, transforms_: Array, subspaces_: Array) -> Array:
        articulated, projected, _, scales, reciprocal = _factor_world(
            spatial_, transforms_, subspaces_, moving, parents, children
        )
        (acceleration,) = _solve_world(
            articulated,
            transforms_,
            subspaces_,
            projected,
            reciprocal,
            parents,
            children,
            effort,
            bias,
            convective,
            bodies=bodies,
            has_bias=True,
            has_convective=True,
        )
        (forces,) = _reduce_world(transforms_, subspaces_, parents, children, bias)
        return jnp.sum(probe * (acceleration + forces)) + jnp.sum(scales)

    primals = (spatial, transforms, subspaces)
    directions = tuple(jnp.asarray(rng.normal(size=value.shape)) for value in primals)
    native_value, native_tangent = jax.jvp(native, primals, directions)
    reference_value, reference_tangent = jax.jvp(reference, primals, directions)
    np.testing.assert_allclose(native_value, reference_value, rtol=1e-10)
    np.testing.assert_allclose(native_tangent, reference_tangent, rtol=1e-9)
    native_gradient = jax.jit(jax.grad(native, argnums=(0, 1, 2)))(*primals)
    reference_gradient = jax.grad(reference, argnums=(0, 1, 2))(*primals)
    for left, right in zip(native_gradient, reference_gradient, strict=True):
        np.testing.assert_allclose(left, right, rtol=1e-9, atol=1e-11)
    native_hvp = jax.jvp(jax.grad(native), primals, directions)[1]
    reference_hvp = jax.jvp(jax.grad(reference), primals, directions)[1]
    np.testing.assert_allclose(native_hvp, reference_hvp, rtol=1e-8, atol=1e-10)


@_DTYPES
def test_direct_linear_transposes_preserve_virtual_work(dtype: DTypeLike) -> None:
    tree = _tree(91, 6, 2)
    bodies = tree[0].shape[0]
    operands = _solve_operands(tree, dtype)
    rng = np.random.default_rng(92)
    effort = jnp.asarray(rng.normal(size=(6, 3)), dtype)
    bias = jnp.asarray(rng.normal(size=(bodies, 6, 3)), dtype)
    convective = jnp.asarray(rng.normal(size=(6, 6, 3)), dtype)
    cotangent = jnp.asarray(rng.normal(size=(6, 3)), dtype)

    def solve(effort_: Array, bias_: Array, convective_: Array) -> Array:
        return solve_articulated_factor(*operands, effort_, bias_, convective_)

    transpose = jax.linear_transpose(solve, effort, bias, convective)
    effort_bar, bias_bar, convective_bar = jax.jit(transpose)(cotangent)
    work = float(jnp.vdot(cotangent, solve(effort, bias, convective)))
    dual = float(
        jnp.vdot(effort_bar, effort)
        + jnp.vdot(bias_bar, bias)
        + jnp.vdot(convective_bar, convective)
    )
    tolerance = 2e-3 if np.dtype(dtype) == np.dtype(np.float32) else 1e-10
    assert abs(work - dual) <= tolerance * max(1.0, abs(work))

    # M⁻¹ is symmetric: the effort transpose is the substitution itself.
    pure = jax.linear_transpose(
        lambda value: solve_articulated_factor(*operands, value, None, None), effort
    )
    (pure_bar,) = pure(cotangent)
    _assert_close(
        pure_bar,
        np.asarray(
            solve_articulated_factor(*operands, cotangent, None, None), np.float64
        ),
        dtype,
        "symmetric transpose",
    )

    _, transforms, subspaces, _, parents, children = _cast(tree, dtype)
    force = jnp.asarray(rng.normal(size=(bodies, 6, 3)), dtype)

    def reduce(force_: Array) -> Array:
        return reduce_articulated_forces(transforms, subspaces, parents, children, force_)

    (force_bar,) = jax.linear_transpose(reduce, force)(cotangent)
    expected = (_jacobian(tree) @ np.asarray(cotangent, np.float64)).reshape(bodies, 6, 3)
    _assert_close(force_bar, expected, dtype, "force transpose")


type Numerics = tuple[Array, Array, Array, Array]


def _numerics(values: Callable[[int], Array], /) -> Numerics:
    """Spatial inertia, transforms, subspaces and moving mask by position."""
    return values(0), values(1), values(2), values(3)


@_DTYPES
def test_shared_and_mapped_topology_batches_match_members(
    dtype: DTypeLike,
) -> None:
    trees = tuple(_tree(100 + seed, 5, 1) for seed in range(3))
    casts = tuple(_cast(tree, dtype) for tree in trees)
    stacked = _numerics(lambda position: jnp.stack([cast[position] for cast in casts]))
    parents, children = casts[0][4], casts[0][5]

    def pipeline(
        numerics: Numerics, parent: Array, child: Array, effort: Array
    ) -> tuple[Array, Array]:
        spatial, transforms, subspaces, moving = numerics
        articulated, projected, _, _, reciprocal = factor_articulated_inertia(
            spatial, transforms, subspaces, moving, parent, child
        )
        acceleration = solve_articulated_factor(
            articulated,
            transforms,
            subspaces,
            projected,
            reciprocal,
            parent,
            child,
            effort,
            None,
            None,
        )
        forces = reduce_articulated_forces(
            transforms, subspaces, parent, child, articulated[..., :1]
        )
        return acceleration, forces

    def member_of(member: int) -> Numerics:
        return _numerics(lambda position: stacked[position][member])

    efforts = jnp.asarray(np.random.default_rng(5).normal(size=(3, 5, 2)), dtype)
    shared_axes = (0, None, None, 0)
    batched = jax.jit(jax.vmap(pipeline, in_axes=shared_axes))(
        stacked, parents, children, efforts
    )
    for member in range(3):
        single = pipeline(member_of(member), parents, children, efforts[member])
        for left, right in zip(batched, single, strict=True):
            _assert_close(left[member], np.asarray(right, np.float64), dtype, "shared")

    # Mapped topology: every world follows its own tree.
    mapped_parents = jnp.stack([cast[4] for cast in casts])
    mapped_children = jnp.stack([cast[5] for cast in casts])
    mapped = jax.jit(jax.vmap(pipeline))(
        stacked, mapped_parents, mapped_children, efforts
    )
    for member in range(3):
        single = pipeline(
            member_of(member),
            mapped_parents[member],
            mapped_children[member],
            efforts[member],
        )
        for left, right in zip(mapped, single, strict=True):
            _assert_close(left[member], np.asarray(right, np.float64), dtype, "mapped")

    # Nested maps fold both axes into one world axis.
    nested = jax.jit(
        jax.vmap(jax.vmap(pipeline, in_axes=shared_axes), in_axes=shared_axes)
    )(
        _numerics(lambda position: jnp.stack((stacked[position], stacked[position]))),
        parents,
        children,
        jnp.stack((efforts, efforts)),
    )
    for left, right in zip(nested, batched, strict=True):
        np.testing.assert_array_equal(left[0], left[1])
        _assert_close(left[1], np.asarray(right, np.float64), dtype, "nested")


@_DTYPES
def test_shared_factor_batches_over_right_hand_sides_and_partial_nesting(
    dtype: DTypeLike,
) -> None:
    tree = _tree(81, 6, 1)
    bodies = tree[0].shape[0]
    operands = _solve_operands(tree, dtype)
    rng = np.random.default_rng(82)
    efforts = jnp.asarray(rng.normal(size=(4, 6, 2)), dtype)
    biases = jnp.asarray(rng.normal(size=(4, bodies, 6, 2)), dtype)
    forces = jnp.asarray(rng.normal(size=(4, bodies, 6, 2)), dtype)
    _, transforms, subspaces, _, parents, children = _cast(tree, dtype)

    def solve(effort: Array, bias: Array) -> Array:
        return solve_articulated_factor(*operands, effort, bias, None)

    def reduce(force: Array) -> Array:
        return reduce_articulated_forces(transforms, subspaces, parents, children, force)

    batched = jax.jit(jax.vmap(solve))(efforts, biases)
    reduced = jax.jit(jax.vmap(reduce))(forces)
    jacobian = _jacobian(tree)
    for member in range(4):
        _assert_close(
            batched[member],
            np.asarray(solve(efforts[member], biases[member]), np.float64),
            dtype,
            "shared factor",
        )
        _assert_close(
            reduced[member],
            jacobian.T @ np.asarray(forces[member], np.float64).reshape(bodies * 6, 2),
            dtype,
            "shared reduction",
        )

    # Inner map over right-hand sides, outer map over a shared bias with the
    # effort fixed: the factor stays shared, the bias spans the outer axis.
    nested = jax.jit(jax.vmap(jax.vmap(solve, in_axes=(0, None)), in_axes=(None, 0)))(
        efforts, biases
    )
    for outer in range(4):
        for inner in range(4):
            _assert_close(
                nested[outer, inner],
                np.asarray(solve(efforts[inner], biases[outer]), np.float64),
                dtype,
                "partial nesting",
            )


@_DTYPES
def test_cpu_and_cuda_sweeps_agree(dtype: DTypeLike) -> None:
    tree = _tree(66, 17, 2)
    bodies = tree[0].shape[0]
    rng = np.random.default_rng(67)
    effort = rng.normal(size=(17, 4))
    bias = rng.normal(size=(bodies, 6, 4))
    convective = rng.normal(size=(17, 6, 4))
    expected = _host_dynamics(tree, effort, bias, convective)
    for device in _devices():
        with default_device(device):
            operands = jax.device_put(_cast(tree, dtype), device)
            articulated, projected, _, _, reciprocal = jax.jit(
                factor_articulated_inertia
            )(*operands)
            acceleration = jax.jit(solve_articulated_factor)(
                articulated,
                operands[1],
                operands[2],
                projected,
                reciprocal,
                operands[4],
                operands[5],
                jnp.asarray(effort, dtype),
                jnp.asarray(bias, dtype),
                jnp.asarray(convective, dtype),
            )
        assert acceleration.devices() == {device}
        _assert_close(acceleration, expected, dtype, str(device))


def _host_mixed_factor(tree: Tree) -> tuple[np.ndarray, ...]:
    """Float32 inertia carry, float64 edge carries, float64 step arithmetic."""

    spatial, transforms, subspaces, moving, parents, children = tree
    inertia = np.asarray(spatial, np.float32).astype(np.float64)
    edges = parents.shape[0]
    projected = np.zeros((edges, 6))
    pivots = np.zeros(edges)
    scales = np.zeros(edges)
    reciprocal = np.zeros(edges)
    for edge in reversed(range(edges)):
        child = inertia[children[edge]].copy()
        subspace = subspaces[edge]
        column = child @ subspace
        pivot = subspace @ column
        inverse = 1.0 / pivot if moving[edge] and pivot != 0 else 0.0
        reduced = child - inverse * np.outer(column, column)
        inertia[parents[edge]] = (
            inertia[parents[edge]] + transforms[edge].T @ reduced @ transforms[edge]
        ).astype(np.float32)
        projected[edge] = column
        pivots[edge] = pivot
        scales[edge] = np.abs(subspace) @ np.abs(child) @ np.abs(subspace)
        reciprocal[edge] = inverse
    return inertia, projected, pivots, scales, reciprocal


def test_mixed_precision_keeps_reference_carry_dtypes_and_rounding() -> None:
    tree = _tree(44, 6, 1)
    spatial, transforms, subspaces, moving, parents, children = tree
    bodies = spatial.shape[0]
    force = np.random.default_rng(45).normal(size=(bodies, 6, 2))
    expected = _host_mixed_factor(tree)
    expected_effort = np.zeros((6, 2))
    carried = np.asarray(force, np.float32).astype(np.float64)
    for edge in reversed(range(6)):
        child_force = carried[children[edge]].copy()
        expected_effort[edge] = subspaces[edge] @ child_force
        carried[parents[edge]] = (
            carried[parents[edge]] + transforms[edge].T @ child_force
        ).astype(np.float32)
    eps = float(jnp.finfo(jnp.float32).eps)
    for device in _devices():
        with (
            default_device(device),
            pxconfig.context(pxconfig.NumericsConfig(dtype_promotion="standard")),
        ):
            operands = jax.device_put(
                (
                    jnp.asarray(spatial, jnp.float32),
                    jnp.asarray(transforms, jnp.float64),
                    jnp.asarray(subspaces, jnp.float64),
                    jnp.asarray(moving),
                    jnp.asarray(parents),
                    jnp.asarray(children),
                ),
                device,
            )
            factor = jax.jit(factor_articulated_inertia)(*operands)
            effort = jax.jit(reduce_articulated_forces)(
                operands[1],
                operands[2],
                operands[4],
                operands[5],
                jnp.asarray(force, jnp.float32),
            )
        assert factor[0].dtype == np.dtype(np.float32)
        assert all(value.dtype == np.dtype(np.float64) for value in factor[1:])
        assert effort.dtype == np.dtype(np.float64)
        for value, reference in zip(factor, expected, strict=True):
            scale = max(1.0, float(np.max(np.abs(reference))))
            error = float(np.max(np.abs(np.asarray(value, np.float64) - reference)))
            assert error <= 64 * eps * scale, (str(device), error)
        scale = max(1.0, float(np.max(np.abs(expected_effort))))
        error = float(np.max(np.abs(np.asarray(effort) - expected_effort)))
        assert error <= 64 * eps * scale, (str(device), error)


@_DTYPES
def test_columns_beyond_the_native_bound_keep_reference_values(dtype: DTypeLike) -> None:
    tree = _tree(71, 4, 1)
    bodies = tree[0].shape[0]
    columns = 257
    force = np.random.default_rng(72).normal(size=(bodies, 6, columns))
    _, transforms, subspaces, _, parents, children = _cast(tree, dtype)
    for device in _devices():
        with default_device(device):
            effort = jax.jit(reduce_articulated_forces)(
                *jax.device_put(
                    (transforms, subspaces, parents, children, jnp.asarray(force, dtype)),
                    device,
                )
            )
        expected = _jacobian(tree).T @ force.reshape(bodies * 6, columns)
        _assert_close(effort, expected, dtype, str(device))


def test_interfaces_refuse_invalid_layouts() -> None:
    tree = _tree(1, 3, 0)
    spatial, transforms, subspaces, moving, parents, children = _cast(tree, jnp.float64)
    with pytest.raises(TypeError):
        factor_articulated_inertia(
            spatial, transforms, subspaces.astype(jnp.int32), moving, parents, children
        )
    with pytest.raises(TypeError):
        factor_articulated_inertia(
            spatial, transforms, subspaces, moving.astype(jnp.int32), parents, children
        )
    with pytest.raises(TypeError):
        reduce_articulated_forces(
            transforms, subspaces, parents.astype(jnp.float64), children, spatial[..., :1]
        )
    with pytest.raises(ValueError):
        reduce_articulated_forces(
            transforms, subspaces, parents, children, spatial[..., 0]
        )
    with pytest.raises(ValueError):
        reduce_articulated_forces(
            transforms, subspaces, parents[:2], children, spatial[..., :1]
        )


@_DTYPES
def test_scalar_factor_diagonal_augmentation_matches_dense_mass(
    dtype: DTypeLike,
) -> None:
    tree = _tree(111, 7, 1)
    spatial, transforms, subspaces, moving, parents, children = tree
    rng = np.random.default_rng(112)
    diag_aug = rng.uniform(0.1, 1.5, size=(7,))
    effort = rng.normal(size=(7, 3))
    bias = rng.normal(size=(spatial.shape[0], 6, 3))
    convective = rng.normal(size=(7, 6, 3))

    # Independent dense oracle: (M + diag(aug)) a = tau - J^T (G A_c + p) on moving edges.
    jacobian = _jacobian(tree)
    inertia = _block_inertia(spatial)
    mass_aug = jacobian.T @ inertia @ jacobian + np.diag(np.where(moving, diag_aug, 0.0))
    rhs = np.array(effort, dtype=np.float64)
    for col in range(3):
        drift = np.zeros((spatial.shape[0], 6), dtype=np.float64)
        for edge in range(7):
            drift[children[edge]] = (
                transforms[edge] @ drift[parents[edge]] + convective[edge, :, col]
            )
        force = inertia @ drift.reshape(-1) + bias[:, :, col].reshape(-1)
        rhs[:, col] -= jacobian.T @ force
    expected = np.zeros_like(rhs)
    expected[moving] = np.linalg.solve(mass_aug[np.ix_(moving, moving)], rhs[moving])

    operands = _cast(tree, dtype)
    aug_arr = jnp.asarray(diag_aug, dtype=dtype)
    articulated, projected, pivots, _, reciprocal = jax.jit(
        lambda s, t, sub, m, p, c, d: factor_articulated_inertia(
            s, t, sub, m, p, c, diagonal_augmentation=d
        )
    )(*operands, aug_arr)
    actual = jax.jit(solve_articulated_factor)(
        articulated,
        operands[1],
        operands[2],
        projected,
        reciprocal,
        operands[4],
        operands[5],
        jnp.asarray(effort, dtype=dtype),
        jnp.asarray(bias, dtype=dtype),
        jnp.asarray(convective, dtype=dtype),
    )
    _assert_close(actual, expected, dtype, "diagonal-augmented solve")
    if np.dtype(dtype) == np.dtype(np.float64):
        det_expected = np.linalg.det(mass_aug[np.ix_(moving, moving)])
        det_actual = float(np.prod(np.asarray(pivots)[moving]))
        assert abs(det_actual - det_expected) <= 1.0e-10 * abs(det_expected)

    # Check vmap and grad w.r.t. diagonal_augmentation.
    aug_batch = jnp.stack((aug_arr, 2.0 * aug_arr))
    batched_pivots = jax.jit(
        jax.vmap(
            lambda d: factor_articulated_inertia(*operands, diagonal_augmentation=d)[2]
        )
    )(aug_batch)
    _assert_close(
        batched_pivots[0], np.asarray(pivots, dtype=np.float64), dtype, "vmap diag"
    )

    if np.dtype(dtype) == np.dtype(np.float64):

        def loss(d: Array) -> Array:
            art, proj, _, _, rec = factor_articulated_inertia(
                *operands, diagonal_augmentation=d
            )
            acc = solve_articulated_factor(
                art,
                operands[1],
                operands[2],
                proj,
                rec,
                operands[4],
                operands[5],
                jnp.asarray(effort, dtype=dtype),
                None,
                None,
            )
            return jnp.sum(acc * jnp.asarray(effort, dtype=dtype))

        grad_d = jax.grad(loss)(aug_arr)
        eps = 1.0e-6
        fd = np.zeros_like(diag_aug)
        for i in range(7):
            e_i = np.zeros_like(diag_aug)
            e_i[i] = eps
            fd[i] = (
                float(loss(jnp.asarray(diag_aug + e_i)))
                - float(loss(jnp.asarray(diag_aug - e_i)))
            ) / (2.0 * eps)
        np.testing.assert_allclose(grad_d, fd, rtol=1.0e-6, atol=1.0e-8)


def _block_forest_fixture(
    seed: int,
    *,
    edge_widths: tuple[int, ...],
    parents: tuple[int, ...],
    children: tuple[int, ...],
    bodies: int,
    free_roots: tuple[int, ...],
    max_d: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    rng = np.random.default_rng(seed)
    edges = len(edge_widths)
    spatial = np.zeros((bodies, 6, 6), dtype=np.float64)
    for b in range(bodies):
        mass = rng.uniform(0.6, 2.2)
        factor = rng.normal(size=(3, 3))
        spatial[b, :3, :3] = mass * np.eye(3, dtype=np.float64)
        spatial[b, 3:, 3:] = factor @ factor.T + 0.4 * np.eye(3, dtype=np.float64)
    transforms = np.broadcast_to(np.eye(6, dtype=np.float64), (edges, 6, 6)).copy()
    for e in range(edges):
        transforms[e, :3, 3:] = -_skew(rng.normal(size=3))
    subspaces = np.zeros((edges, 6, max_d), dtype=np.float64)
    for e, w in enumerate(edge_widths):
        if w > 0:
            # Ensure linearly independent subspace columns so M(q) is strictly SPD.
            q, _ = np.linalg.qr(rng.normal(size=(6, w)))
            subspaces[e, :, :w] = q
    widths = np.asarray(edge_widths, dtype=np.int32)
    parent_arr = np.asarray(parents, dtype=np.int32)
    child_arr = np.asarray(children, dtype=np.int32)
    edge_diag = np.zeros((edges, max_d), dtype=np.float64)
    for e, w in enumerate(edge_widths):
        if w > 0:
            edge_diag[e, :w] = rng.uniform(0.05, 0.8, size=(w,))
    root_diag = rng.uniform(0.05, 0.8, size=(len(free_roots), 6))
    return (
        spatial,
        transforms,
        subspaces,
        widths,
        parent_arr,
        child_arr,
        edge_diag,
        root_diag,
    )


def _dense_block_jacobian(
    bodies: int,
    transforms: np.ndarray,
    subspaces: np.ndarray,
    widths: np.ndarray,
    parents: np.ndarray,
    children: np.ndarray,
    free_roots: tuple[int, ...],
) -> tuple[np.ndarray, list[slice], list[slice]]:
    edges = parents.shape[0]
    root_slices: list[slice] = []
    cursor = 0
    for _ in free_roots:
        root_slices.append(slice(cursor, cursor + 6))
        cursor += 6
    edge_slices: list[slice] = []
    for e in range(edges):
        w = int(widths[e])
        edge_slices.append(slice(cursor, cursor + w))
        cursor += w
    nv = cursor
    jac = np.zeros((bodies * 6, nv), dtype=np.float64)
    for col in range(nv):
        unit = np.zeros((nv,), dtype=np.float64)
        unit[col] = 1.0
        twist = np.zeros((bodies, 6), dtype=np.float64)
        for r_idx, sl in zip(free_roots, root_slices, strict=True):
            twist[r_idx] = unit[sl]
        for e in range(edges):
            w = int(widths[e])
            val = transforms[e] @ twist[parents[e]]
            if w > 0:
                val = val + subspaces[e, :, :w] @ unit[edge_slices[e]]
            twist[children[e]] = val
        jac[:, col] = twist.reshape(-1)
    return jac, root_slices, edge_slices


@pytest.mark.parametrize(
    "case_name,bodies,parents,children,edge_widths,free_roots,max_d",
    (
        ("fixed-multidof", 6, (0, 1, 1, 2, 3), (1, 2, 3, 4, 5), (3, 0, 1, 6, 2), (), 6),
        ("single-free-body", 1, (), (), (), (0,), 1),
        ("floating-branched", 5, (0, 0, 1, 2), (1, 2, 3, 4), (3, 1, 0, 4), (0,), 4),
        (
            "multi-root-forest",
            7,
            (0, 1, 3, 4),
            (1, 2, 4, 5),
            (1, 3, 2, 6),
            (3, 6),
            6,
        ),
    ),
    ids=("fixed-multidof", "single-free-body", "floating-branched", "multi-root-forest"),
)
def test_block_sweeps_match_dense_mass_and_jacobian_transpose(
    case_name: str,
    bodies: int,
    parents: tuple[int, ...],
    children: tuple[int, ...],
    edge_widths: tuple[int, ...],
    free_roots: tuple[int, ...],
    max_d: int,
) -> None:
    (
        spatial,
        transforms,
        subspaces,
        widths,
        parent_arr,
        child_arr,
        edge_diag,
        root_diag,
    ) = _block_forest_fixture(
        200 + bodies,
        edge_widths=edge_widths,
        parents=parents,
        children=children,
        bodies=bodies,
        free_roots=free_roots,
        max_d=max_d,
    )
    edges = len(edge_widths)
    cols = 3
    rng = np.random.default_rng(300 + bodies)
    edge_effort = np.zeros((edges, max_d, cols), dtype=np.float64)
    for e, w in enumerate(edge_widths):
        if w > 0:
            edge_effort[e, :w] = rng.normal(size=(w, cols))
    root_effort = rng.normal(size=(len(free_roots), 6, cols))
    bias = rng.normal(size=(bodies, 6, cols))
    convective = rng.normal(size=(edges, 6, cols))

    # Build independent dense M + diag(aug) oracle.
    jac, root_slices, edge_slices = _dense_block_jacobian(
        bodies, transforms, subspaces, widths, parent_arr, child_arr, free_roots
    )
    inertia = _block_inertia(spatial)
    diag_vec = np.concatenate(
        [root_diag[r] for r in range(len(free_roots))]
        + [edge_diag[e, : int(widths[e])] for e in range(edges)]
    )
    mass_aug = jac.T @ inertia @ jac + np.diag(diag_vec)
    rhs_vec = np.concatenate(
        [root_effort[r] for r in range(len(free_roots))]
        + [edge_effort[e, : int(widths[e])] for e in range(edges)],
        axis=0,
    )
    for c in range(cols):
        drift = np.zeros((bodies, 6), dtype=np.float64)
        for e in range(edges):
            drift[children[e]] = transforms[e] @ drift[parents[e]] + convective[e, :, c]
        force = inertia @ drift.reshape(-1) + bias[:, :, c].reshape(-1)
        rhs_vec[:, c] -= jac.T @ force
    expected_qdd = np.linalg.solve(mass_aug, rhs_vec)

    # Execute block sweeps under JIT.
    (
        art,
        proj_u,
        piv_d,
        chol_l,
        scales,
        edge_pos,
        root_l,
        root_pos,
    ) = jax.jit(
        lambda sp, tr, su, wi, pa, ch, ed, rd: factor_articulated_inertia_blocks(
            sp,
            tr,
            su,
            wi,
            pa,
            ch,
            diagonal_augmentation=ed,
            free_root_indices=free_roots,
            free_root_diagonal=rd,
        )
    )(
        jnp.asarray(spatial),
        jnp.asarray(transforms),
        jnp.asarray(subspaces),
        jnp.asarray(widths),
        jnp.asarray(parent_arr),
        jnp.asarray(child_arr),
        jnp.asarray(edge_diag),
        jnp.asarray(root_diag),
    )
    assert bool(jnp.all(edge_pos))
    assert bool(jnp.all(root_pos))
    assert piv_d.shape == (edges, max_d, max_d)
    assert scales.shape == (edges, max_d)

    edge_acc, root_acc = jax.jit(
        lambda a, tr, su, wi, pu, cl, pa, ch, ee, bi, co, rl, re: (
            solve_articulated_factor_blocks(
                a,
                tr,
                su,
                wi,
                pu,
                cl,
                pa,
                ch,
                ee,
                body_bias=bi,
                edge_convective=co,
                free_root_indices=free_roots,
                root_cholesky_L=rl,
                free_root_effort=re,
            )
        )
    )(
        art,
        jnp.asarray(transforms),
        jnp.asarray(subspaces),
        jnp.asarray(widths),
        proj_u,
        chol_l,
        jnp.asarray(parent_arr),
        jnp.asarray(child_arr),
        jnp.asarray(edge_effort),
        jnp.asarray(bias),
        jnp.asarray(convective),
        root_l,
        jnp.asarray(root_effort),
    )
    for r, sl in enumerate(root_slices):
        np.testing.assert_allclose(
            root_acc[r], expected_qdd[sl], rtol=1.0e-12, atol=1.0e-12, err_msg=case_name
        )
    for e, sl in enumerate(edge_slices):
        w = int(widths[e])
        if w > 0:
            np.testing.assert_allclose(
                edge_acc[e, :w],
                expected_qdd[sl],
                rtol=1.0e-12,
                atol=1.0e-12,
                err_msg=case_name,
            )
        if w < max_d:
            np.testing.assert_array_equal(edge_acc[e, w:], np.zeros((max_d - w, cols)))

    # Verify reduce_articulated_forces_blocks matches J^T f.
    body_force = rng.normal(size=(bodies, 6, cols))
    edge_eff, root_wrenches = jax.jit(
        lambda tr, su, wi, pa, ch, bf: reduce_articulated_forces_blocks(
            tr, su, wi, pa, ch, bf, free_root_indices=free_roots
        )
    )(
        jnp.asarray(transforms),
        jnp.asarray(subspaces),
        jnp.asarray(widths),
        jnp.asarray(parent_arr),
        jnp.asarray(child_arr),
        jnp.asarray(body_force),
    )
    expected_jt_f = jac.T @ body_force.reshape(bodies * 6, cols)
    for r, sl in enumerate(root_slices):
        np.testing.assert_allclose(
            root_wrenches[r], expected_jt_f[sl], rtol=1.0e-12, atol=1.0e-12
        )
    for e, sl in enumerate(edge_slices):
        w = int(widths[e])
        if w > 0:
            np.testing.assert_allclose(
                edge_eff[e, :w], expected_jt_f[sl], rtol=1.0e-12, atol=1.0e-12
            )
        if w < max_d:
            np.testing.assert_array_equal(edge_eff[e, w:], np.zeros((max_d - w, cols)))


def test_block_sweeps_vmap_grad_and_non_spd_fail_closed() -> None:
    (
        spatial,
        transforms,
        subspaces,
        widths,
        parent_arr,
        child_arr,
        edge_diag,
        root_diag,
    ) = _block_forest_fixture(
        401,
        edge_widths=(3, 2),
        parents=(0, 1),
        children=(1, 2),
        bodies=3,
        free_roots=(0,),
        max_d=3,
    )
    rng = np.random.default_rng(402)
    edge_effort = jnp.asarray(rng.normal(size=(2, 3, 2)), dtype=jnp.float64)
    root_effort = jnp.asarray(rng.normal(size=(1, 6, 2)), dtype=jnp.float64)

    def pipeline(sp: Array, ed: Array, rd: Array) -> tuple[Array, Array]:
        art, proj_u, _, chol_l, _, _, root_l, _ = factor_articulated_inertia_blocks(
            sp,
            jnp.asarray(transforms),
            jnp.asarray(subspaces),
            jnp.asarray(widths),
            jnp.asarray(parent_arr),
            jnp.asarray(child_arr),
            diagonal_augmentation=ed,
            free_root_indices=(0,),
            free_root_diagonal=rd,
        )
        return solve_articulated_factor_blocks(
            art,
            jnp.asarray(transforms),
            jnp.asarray(subspaces),
            jnp.asarray(widths),
            proj_u,
            chol_l,
            jnp.asarray(parent_arr),
            jnp.asarray(child_arr),
            edge_effort,
            free_root_indices=(0,),
            root_cholesky_L=root_l,
            free_root_effort=root_effort,
        )

    # World batching via vmap.
    sp_batch = jnp.stack((jnp.asarray(spatial), 1.5 * jnp.asarray(spatial)))
    ed_batch = jnp.stack((jnp.asarray(edge_diag), 2.0 * jnp.asarray(edge_diag)))
    rd_batch = jnp.stack((jnp.asarray(root_diag), 0.5 * jnp.asarray(root_diag)))
    batched_e, batched_r = jax.jit(jax.vmap(pipeline))(sp_batch, ed_batch, rd_batch)
    for w in range(2):
        single_e, single_r = pipeline(sp_batch[w], ed_batch[w], rd_batch[w])
        np.testing.assert_allclose(batched_e[w], single_e, atol=1.0e-12)
        np.testing.assert_allclose(batched_r[w], single_r, atol=1.0e-12)

    # Differentiability via jax.grad vs finite differences.
    def objective(ed: Array, rd: Array) -> Array:
        e_acc, r_acc = pipeline(jnp.asarray(spatial), ed, rd)
        return jnp.sum(e_acc * edge_effort) + jnp.sum(r_acc * root_effort)

    grad_ed, grad_rd = jax.jit(jax.grad(objective, argnums=(0, 1)))(
        jnp.asarray(edge_diag), jnp.asarray(root_diag)
    )
    eps = 1.0e-6
    for i in range(6):
        delta = np.zeros_like(root_diag)
        delta[0, i] = eps
        fd = (
            float(objective(jnp.asarray(edge_diag), jnp.asarray(root_diag + delta)))
            - float(objective(jnp.asarray(edge_diag), jnp.asarray(root_diag - delta)))
        ) / (2.0 * eps)
        assert abs(float(grad_rd[0, i]) - fd) < 1.0e-7
    assert bool(jnp.all(jnp.isfinite(grad_ed)))

    # Fail-closed non-SPD detection on an edge block and on a free root, with finite grad.
    bad_edge_diag = jnp.asarray(edge_diag).at[1, 0].set(-1.0e3)
    _, _, _, _, _, edge_pos, _, root_pos = factor_articulated_inertia_blocks(
        jnp.asarray(spatial),
        jnp.asarray(transforms),
        jnp.asarray(subspaces),
        jnp.asarray(widths),
        jnp.asarray(parent_arr),
        jnp.asarray(child_arr),
        diagonal_augmentation=bad_edge_diag,
        free_root_indices=(0,),
        free_root_diagonal=jnp.asarray(root_diag),
    )
    assert not bool(edge_pos[1])
    assert bool(edge_pos[0])
    assert bool(root_pos[0])

    bad_root_diag = jnp.asarray(root_diag).at[0, 2].set(-1.0e3)
    _, _, _, _, _, edge_pos_2, _, root_pos_2 = factor_articulated_inertia_blocks(
        jnp.asarray(spatial),
        jnp.asarray(transforms),
        jnp.asarray(subspaces),
        jnp.asarray(widths),
        jnp.asarray(parent_arr),
        jnp.asarray(child_arr),
        diagonal_augmentation=jnp.asarray(edge_diag),
        free_root_indices=(0,),
        free_root_diagonal=bad_root_diag,
    )
    assert bool(jnp.all(edge_pos_2))
    assert not bool(root_pos_2[0])

    # Gradients remain finite even on non-SPD blocks (no NaN from sqrt of negative).
    g_bad_ed, g_bad_rd = jax.grad(objective, argnums=(0, 1))(bad_edge_diag, bad_root_diag)
    assert bool(jnp.all(jnp.isfinite(g_bad_ed)))
    assert bool(jnp.all(jnp.isfinite(g_bad_rd)))
