"""Fresh-process CPU consumer contracts; not accelerator qualification evidence."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


_SOURCE = Path(__file__).resolve().parents[2] / "phydrax" / "_jax_indexing_frontend.py"
_LOAD = """
import importlib.util
import sys

spec = importlib.util.spec_from_file_location("_frontend_under_test", sys.argv[1])
frontend = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frontend)
"""
_INSTALL = """
frontend.install_frontend_index_patch()
import jax
import jax.numpy as jnp
import numpy as np
"""
_CONFIGURATION = """
from pathlib import Path

configuration_spec = importlib.util.spec_from_file_location(
    "_configuration_under_test", Path(sys.argv[1]).with_name("_jax_config.py")
)
configuration = importlib.util.module_from_spec(configuration_spec)
configuration_spec.loader.exec_module(configuration)
"""


def _run_contract(
    source: str, *, x64: bool = True, strict_promotion: bool = False
) -> None:
    environment = {
        key: value
        for key, value in os.environ.items()
        if key
        not in (
            "JAX_PLATFORMS",
            "JAX_ENABLE_X64",
            "JAX_NUMPY_DTYPE_PROMOTION",
            "XLA_FLAGS",
            "PYTHONPATH",
        )
    }
    environment.update(JAX_PLATFORMS="cpu", JAX_ENABLE_X64=str(int(x64)))
    if strict_promotion:
        environment["JAX_NUMPY_DTYPE_PROMOTION"] = "strict"
    result = subprocess.run(
        [sys.executable, "-I", "-c", _LOAD + source, str(_SOURCE)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_installation_is_host_only_locked_idempotent_and_honestly_identified() -> None:
    _run_contract(
        """
assert "jax" not in sys.modules
assert frontend.frontend_index_patch_identity() is None
assert "jax" not in sys.modules
import hashlib
import inspect
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import jax
import jax.lax
import jax.numpy
import jax.random
from jax._src import xla_bridge
from jax._src.numpy import indexing
from jax._src.lax import slicing, utils as lax_utils
"""
        + _CONFIGURATION
        + """
owners = (jax, jax.lax, jax.numpy, jax.random)
def surface():
    return {(owner.__name__, name): id(value)
            for owner in owners for name, value in vars(owner).items()
            if not name.startswith("_") and callable(value)}

before = surface()
options = configuration.configuration_values()
original = indexing._index_to_gather
original_dynamic = indexing.NDIndexer.to_dynamic_slice
original_lax_slice = slicing._dynamic_slice_indices
original_take = indexing._take
assert not xla_bridge.backends_are_initialized()
with ThreadPoolExecutor(max_workers=8) as executor:
    list(executor.map(lambda _: frontend.install_frontend_index_patch(), range(16)))
patched = indexing._index_to_gather
assert patched is not original
assert not hasattr(patched, "__wrapped__")
assert patched.__name__ != original.__name__
assert indexing.NDIndexer.to_dynamic_slice is not original_dynamic
assert inspect.signature(indexing.NDIndexer.to_dynamic_slice).parameters.keys() == (
    inspect.signature(original_dynamic).parameters.keys()
)
assert slicing._dynamic_slice_indices is not original_lax_slice
assert indexing._take is not original_take
assert surface() == before
assert configuration.configuration_values() == options
assert not xla_bridge.backends_are_initialized()
identity = frontend.frontend_index_patch_identity()
assert identity["jax_version"] == jax.__version__
assert identity["upstream_source_sha256"] == hashlib.sha256(
    Path(indexing.__file__).read_bytes()).hexdigest()
assert identity["patch_source_sha256"] == hashlib.sha256(
    Path(sys.argv[1]).read_bytes()).hexdigest()
assert identity["upstream_dynamic_slice_sha256"] == hashlib.sha256(
    inspect.getsource(original_dynamic).encode()).hexdigest()
assert identity["algorithm"] == "signed-index-normalization-and-point-bounds-before-narrowing"
for key, owner in (
    ("upstream_slicing_source_sha256", slicing),
    ("upstream_lax_utils_source_sha256", lax_utils),
):
    assert identity[key] == hashlib.sha256(Path(owner.__file__).read_bytes()).hexdigest()
for key, function in (
    ("upstream_lax_slice_indices_sha256", original_lax_slice),
    ("upstream_take_sha256", original_take.__wrapped__),
    ("upstream_take_along_axis_sha256", indexing.take_along_axis.__wrapped__),
):
    assert identity[key] == hashlib.sha256(inspect.getsource(function).encode()).hexdigest()
identity["algorithm"] = "tampered snapshot"
assert frontend.frontend_index_patch_identity()["algorithm"] != identity["algorithm"]
jax.devices()
frontend.install_frontend_index_patch()
assert indexing._index_to_gather is patched
for owner, name, original_callable in (
    (indexing, "_index_to_gather", original),
    (indexing.NDIndexer, "to_dynamic_slice", original_dynamic),
    (slicing, "_dynamic_slice_indices", original_lax_slice),
    (indexing, "_take", original_take),
    (jax.numpy, "take", original_take),
    (indexing, "util", None),
):
    installed_callable = getattr(owner, name)
    setattr(owner, name, original_callable)
    for observe in (frontend.install_frontend_index_patch, frontend.frontend_index_patch_identity):
        try:
            observe()
        except RuntimeError as error:
            assert "replaced" in str(error)
        else:
            raise AssertionError("foreign post-install replacement was accepted")
    setattr(owner, name, installed_callable)
"""
    )


def test_installation_guards_sources_and_callables_not_release_labels() -> None:
    _run_contract("""
import functools
from pathlib import Path
from unittest.mock import patch
import jax
from types import FunctionType
from jax import lax, numpy as jnp
from jax._src.lax import slicing, utils as lax_utils
from jax._src.numpy import indexing

original = indexing._index_to_gather

def rejected():
    try:
        frontend.install_frontend_index_patch()
    except RuntimeError:
        pass
    else:
        raise AssertionError("unreviewed compiler identity was accepted")
    assert frontend.frontend_index_patch_identity() is None

read_bytes = Path.read_bytes
for owner in (indexing, slicing, lax_utils):
    def foreign_source(path):
        data = read_bytes(path)
        return data + b"\\n# foreign edit\\n" if str(path) == owner.__file__ else data
    with patch.object(Path, "read_bytes", foreign_source):
        rejected()

@functools.wraps(original)
def wrapped(*args, **kwargs):
    return original(*args, **kwargs)
with patch.object(indexing, "_index_to_gather", wrapped):
    rejected()

def foreign(indexer, *, x_sharding, normalize_indices=True):
    raise AssertionError("foreign code should never execute")
original_code = original.__code__
original.__code__ = foreign.__code__
try:
    rejected()
finally:
    original.__code__ = original_code
with patch.object(indexing.NDIndexer, "normalize_indices", foreign):
    rejected()
with patch.object(indexing.NDIndexer, "to_dynamic_slice", foreign):
    rejected()
slice_helper = slicing._dynamic_slice_indices
wrong_globals = FunctionType(slice_helper.__code__, {})
for owner, name, replacement in (
    (slicing, "_dynamic_slice_indices", wrong_globals),
    (slicing, "_dtype", foreign),
    (lax, "dynamic_slice", foreign),
    (jnp, "take", foreign),
    (indexing, "_take", functools.wraps(indexing._take)(foreign)),
    (indexing, "take_along_axis", foreign),
    (indexing, "lax_utils", None),
    (lax_utils, "index_dtype_for_axis_size", foreign),
):
    with patch.object(owner, name, replacement):
        rejected()

# An actual JAX jit with forged Python attributes still holds a different
# callback in the cached native callable.
cached = indexing._take
foreign_jit = jax.jit(lambda *args: None)
foreign_jit.__dict__.update(cached.__dict__)
with patch.object(indexing, "_take", foreign_jit):
    rejected()
wrong_jit_options = jax.jit(cached.__wrapped__, static_argnames=cached._jit_info.static_argnames,
                            donate_argnums=(0,))
with patch.object(indexing, "_take", wrong_jit_options):
    rejected()
assert slicing._dynamic_slice_indices is slice_helper
assert indexing._take is cached
assert indexing._index_to_gather is original
with patch.object(jax, "__version__", "0.12.1"):
    frontend.install_frontend_index_patch()
    assert frontend.frontend_index_patch_identity()["jax_version"] == "0.12.1"
""")


def test_first_installation_after_backend_initialization_is_rejected() -> None:
    _run_contract("""
import jax
from jax._src.numpy import indexing
original = indexing._index_to_gather
jax.devices()
try:
    frontend.install_frontend_index_patch()
except RuntimeError as error:
    assert "fresh process" in str(error)
else:
    raise AssertionError("late compiler patch installation was accepted")
assert indexing._index_to_gather is original
assert frontend.frontend_index_patch_identity() is None
""")


@pytest.mark.parametrize("x64", [False, True])
def test_signed_narrow_arrays_across_public_indexing_routes(x64: bool) -> None:
    _run_contract(
        """
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

# Public aliases cached before installation must reach the repaired helpers.
from jax.lax import dynamic_slice as cached_slice
from jax.numpy import take as cached_take
frontend.install_frontend_index_patch()

values = np.arange(200, dtype=np.float32)
matrix = np.arange(400, dtype=np.float32).reshape(200, 2)
indices = np.asarray([-1, -128, 127], np.int8)
expect = [199, 72, 127]

@jax.jit
def reads(a, i):
    return (
        a[i[0]],
        a[i],
        a.at[i].get(mode="fill", fill_value=-99),
        a.at[i].get(mode="fill", fill_value=-99, wrap_negative_indices=False),
        cached_take(a, i),
        cached_take(a, i, mode="wrap"),
        cached_take(a, i, mode="clip"),
        jnp.take_along_axis(a, i),
        jnp.take_along_axis(a, i, mode="clip", wrap_negative_indices=False),
    )

for got, want in zip(reads(values, indices), (
    199, expect, expect, [-99, -99, 127], expect, expect, [0, 0, 127],
    expect, [0, 0, 127],
), strict=True):
    np.testing.assert_array_equal(got, want)

@jax.jit
def scalar_routes(a, i):
    return (
        a[i, :],
        cached_take(a, i, axis=-2, mode="fill"),
        cached_slice(a, (i, jnp.int8(0)), (1, 2), allow_negative_indices=(True, False)),
        cached_slice(a, jnp.stack((i, jnp.int8(0))), (1, 2)),
        cached_slice(a, (i, np.int8(0)), (1, 2), allow_negative_indices=False),
        lax.dynamic_index_in_dim(a, i, axis=0, keepdims=False),
    )

for got, row in zip(scalar_routes(matrix, indices[0]), (199, 199, 199, 199, 0, 199), strict=True):
    np.testing.assert_array_equal(np.asarray(got).reshape(2), matrix[row])
np.testing.assert_array_equal(
    jax.jit(jax.vmap(lambda a, i: cached_slice(a, (i,), (1,))))(
        np.stack((values, values + 200)), indices[:2]
    ),
    [[199], [272]],
)
np.testing.assert_array_equal(
    cached_slice(jnp.asarray(matrix), np.asarray([-1, 0], np.int8), (1, 2)), matrix[-1:]
)
try:
    cached_slice(jnp.asarray(matrix), np.asarray([-1, -1], np.int8), (1, 2),
                 allow_negative_indices=(True, False))
except ValueError as error:
    assert "allow_negative_indices=False" in str(error)
else:
    raise AssertionError("negative host scalar on a nonwrapping axis was admitted")
try:
    cached_slice(jnp.asarray(matrix), (jnp.int8(-1), jnp.uint8(0)), (1, 2))
except TypeError as error:
    assert "same type" in str(error)
else:
    raise AssertionError("mixed signed/unsigned starts were admitted")

expected_add = values.copy()
expected_add[expect] += 10
updated = jax.jit(lambda a, i: a.at[i].add(np.float32(10), mode="drop"))(values, indices)
np.testing.assert_array_equal(updated, expected_add)
expected_set = values.copy()
expected_set[127] = 10
updated = jax.jit(lambda a, i: a.at[i].set(
    np.float32(10), mode="drop", wrap_negative_indices=False
))(values, indices)
np.testing.assert_array_equal(updated, expected_set)
updated = jax.jit(lambda a, i: lax.dynamic_update_slice(
    a, jnp.zeros(1, np.float32), (i,)
))(values, indices[0])
np.testing.assert_array_equal(updated, np.where(values == 199, 0, values))

short = jnp.arange(100, dtype=np.float32)
i = jnp.int8(-1)
slice_one = lambda a, i: cached_slice(a, (i,), (1,))
np.testing.assert_array_equal(jax.jit(slice_one)(short, i), [99])
jaxpr = jax.make_jaxpr(slice_one)(short, i).jaxpr
assert next(eqn for eqn in jaxpr.eqns
            if eqn.primitive.name == "dynamic_slice").invars[1].aval.dtype == np.dtype("int8")
unsigned = jnp.uint8(255)
np.testing.assert_array_equal(cached_slice(short, (unsigned,), (1,)), [99])
np.testing.assert_array_equal(short.at[unsigned].get(mode="fill", fill_value=-99), -99)
empty = jnp.zeros(0, np.float32)
assert cached_take(empty, jnp.zeros(0, np.int8)).shape == (0,)
assert cached_slice(empty, (i,), (0,)).shape == (0,)
np.testing.assert_array_equal(jnp.take_along_axis(empty, jnp.asarray([-1], np.int8)), [0])
""",
        x64=x64,
        strict_promotion=True,
    )


@pytest.mark.parametrize("x64", [False, True])
def test_narrow_index_jvp_transpose_and_symbolic_export(x64: bool) -> None:
    _run_contract(
        _INSTALL
        + """
from jax import export, lax
import os
values = np.arange(200, dtype=np.float32)
indices = jnp.asarray([-1, -128, 127], np.int8)
locations = [199, 72, 127]
seeds = jnp.asarray([1, 2, 4], np.float32)

def reads(a, i):
    return (
        a.at[i].get(mode="fill"),
        jnp.take(a, i, mode="fill"),
        jnp.take_along_axis(a, i),
        jax.vmap(lambda k: lax.dynamic_slice(a, (k,), (1,))[0])(i),
    )

for route in range(4):
    def read(a):
        return reads(a, indices)[route]

    primal, tangent = jax.jit(lambda a, d: jax.jvp(read, (a,), (d,)))(
        values, values + 1
    )
    np.testing.assert_array_equal(primal, values[locations])
    np.testing.assert_array_equal(tangent, values[locations] + 1)
    _, transpose = jax.vjp(read, jnp.asarray(values))
    expected = np.zeros(200, np.float32)
    expected[locations] = [1, 2, 4]
    np.testing.assert_array_equal(transpose(seeds)[0], expected)

def scatter(a, u):
    return a.at[indices].set(u, mode="drop")

updates = jnp.asarray([10, 20, 30], np.float32)
_, transpose = jax.vjp(scatter, jnp.asarray(values), updates)
da, du = transpose(jnp.asarray(values))
expected = values.copy()
expected[locations] = 0
np.testing.assert_array_equal(da, expected)
np.testing.assert_array_equal(du, values[locations])

n, = export.symbolic_shape("n")
compiled = export.export(jax.jit(reads))(
    jax.ShapeDtypeStruct((n,), np.float32),
    jax.ShapeDtypeStruct((3,), np.int8),
)
for got in compiled.call(values, indices):
    np.testing.assert_array_equal(got, values[locations])

if os.environ.get("JAX_ENABLE_X64") != "1":
    def wide_host(a):
        return a.at[-(2**32)].get(mode="fill")
    try:
        export.export(jax.jit(wide_host))(jax.ShapeDtypeStruct((n,), np.float32))
    except NotImplementedError as error:
        assert "wide negative host index" in str(error)
    else:
        raise AssertionError("out-of-width negative host scalar was admitted")
""",
        x64=x64,
        strict_promotion=True,
    )


@pytest.mark.parametrize("kind", ["int64", "uint64", "uint32"])
def test_array_and_scalar_consumers_keep_full_width_bounds_and_all_modes(
    kind: str,
) -> None:
    _run_contract(
        _INSTALL
        + f"kind = {kind!r}\n"
        + """
limits = np.iinfo(kind)
raw = [0, 1, 4, 5, limits.max]
if limits.max > 2**32:
    raw += [2**32, 2**32 + 1]
if limits.min < 0:
    raw += [-1, -5, -6, -(2**32) + 1, limits.min]
indices = np.asarray(raw, kind)
values = np.arange(10, 15, dtype=np.float64)

for wrap in (True, False):
    normalized = [int(i) + len(values) if wrap and int(i) < 0 else int(i) for i in indices]
    for mode in ("fill", "drop", "clip"):
        def get(a, i):
            return a.at[i].get(mode=mode, fill_value=-99, wrap_negative_indices=wrap)
        expected = [values[min(max(i, 0), 4)] if mode == "clip" else
                    values[i] if 0 <= i < 5 else -99 for i in normalized]
        for execute in (get, jax.jit(get)):
            np.testing.assert_array_equal(execute(jnp.asarray(values), indices), expected)
        # Host integers, NumPy scalar integers, and rank-zero device arrays all
        # reach the real consumer with its default strategy.
        for raw_index, expected_value in zip(indices, expected):
            for scalar in (int(raw_index), raw_index, jnp.asarray(raw_index)):
                np.testing.assert_array_equal(get(jnp.asarray(values), scalar), expected_value)
        def add(a, i, u):
            return a.at[i].add(u, mode=mode, wrap_negative_indices=wrap)
        updates = np.arange(1, len(indices) + 1, dtype=np.float64)
        expected_add = values.copy()
        for index, update in zip(normalized, updates):
            if mode == "clip":
                expected_add[min(max(index, 0), 4)] += update
            elif 0 <= index < 5:
                expected_add[index] += update
        np.testing.assert_array_equal(jax.jit(add)(values, indices, updates), expected_add)
        for raw_index, index in zip(indices, normalized):
            expected_set = values.copy()
            if mode == "clip":
                expected_set[min(max(index, 0), 4)] = 71
            elif 0 <= index < 5:
                expected_set[index] = 71
            for scalar in (int(raw_index), raw_index, jnp.asarray(raw_index)):
                actual = jnp.asarray(values).at[scalar].set(71, mode=mode,
                                                           wrap_negative_indices=wrap)
                np.testing.assert_array_equal(actual, expected_set)
    matrix = np.arange(15, dtype=np.float64).reshape(5, 3)
    for raw_index, index in zip(indices, normalized):
        @jax.jit
        def scalar_clip(a, i):
            return a.at[i, :].get(mode="clip", wrap_negative_indices=wrap)
        np.testing.assert_array_equal(
            scalar_clip(matrix, np.asarray(raw_index)), matrix[min(max(index, 0), 4)]
        )

valid = np.asarray([0, 2, 4], kind)
for mode in (None, "promise_in_bounds"):
    np.testing.assert_array_equal(jnp.asarray(values).at[valid].get(mode=mode), values[valid])
    np.testing.assert_array_equal(jnp.asarray(values).at[valid].set(0, mode=mode), [0, 11, 0, 13, 0])
# Default public gather/scatter modes retain valid negative semantics too.
if limits.min < 0:
    np.testing.assert_array_equal(jnp.asarray(values)[jnp.asarray([-1, -5], kind)], [14, 10])
"""
    )


def test_multi_axis_broadcast_slices_newaxes_booleans_and_empty_indices() -> None:
    _run_contract(
        _INSTALL
        + """
values = np.arange(60, dtype=np.float64).reshape(3, 4, 5)
rows = np.asarray([[0], [2**32 + 1]], np.int64)
cols = np.asarray([[0, -1, -(2**32) + 1]], np.int64)

@jax.jit
def gather(a, r, c):
    return a.at[r, :, c, None].get(mode="fill", fill_value=-99)
expected = np.full((2, 3, 4, 1), -99., np.float64)
expected[0, 0, :, 0] = values[0, :, 0]
expected[0, 1, :, 0] = values[0, :, 4]
np.testing.assert_array_equal(gather(values, rows, cols), expected)

@jax.jit
def scatter(a, r, c):
    return a.at[r, :, c, None].add(np.ones((2, 3, 4, 1)), mode="drop")
expected_scatter = values.copy()
expected_scatter[0, :, 0] += 1
expected_scatter[0, :, 4] += 1
np.testing.assert_array_equal(scatter(values, rows, cols), expected_scatter)

array = jnp.asarray(values)
for indices in (
    (None, np.asarray([0, 2], np.int64), Ellipsis, slice(None, None, -2)),
    (np.asarray([True, False, True]), slice(None, None, -1), None, slice(1, 5, 2)),
    (True, np.asarray([0, 2], np.int64), Ellipsis),
    (False, Ellipsis),
    (np.asarray([], np.int64), Ellipsis),
    (np.asarray(1, np.int64), Ellipsis),
    ([0, 2], slice(None), slice(None)),
):
    np.testing.assert_array_equal(array[indices], values[indices])
# Scalar boolean axis insertion must not move the bounds to a different axis.
np.testing.assert_array_equal(
    array.at[True, np.asarray([2**32 + 1], np.int64), ...].get(mode="fill", fill_value=-99),
    np.full((1, 4, 5), -99., np.float64),
)
"""
    )


def test_jit_batching_jvp_and_vjp_use_the_correct_address_mask() -> None:
    _run_contract(
        _INSTALL
        + """
indices = np.asarray([-1, 0, 2**32 + 1, np.iinfo(np.int64).min, 1], np.int64)
values = np.asarray([2, 3, 5, 7], np.float64)
updates = np.asarray([11, 13, 17, 19, 23], np.float64)

def gather(a):
    return a.at[indices].get(mode="fill", fill_value=-99)

def scatter(a, u):
    return a.at[indices].set(u, mode="drop")

primal, tangent = jax.jit(lambda a, t: jax.jvp(gather, (a,), (t,)))(values, np.ones(4))
np.testing.assert_array_equal(primal, [7, 2, -99, -99, 3])
np.testing.assert_array_equal(tangent, [1, 1, 0, 0, 1])
_, pullback = jax.vjp(gather, jnp.asarray(values))
np.testing.assert_array_equal(pullback(jnp.ones(5))[0], [1, 1, 0, 1])
_, tangent = jax.jvp(scatter, (jnp.asarray(values), jnp.asarray(updates)),
                     (jnp.ones(4), jnp.full(5, 2.)))
np.testing.assert_array_equal(tangent, [2, 2, 1, 2])
_, pullback = jax.vjp(scatter, jnp.asarray(values), jnp.asarray(updates))
da, du = pullback(jnp.ones(4))
np.testing.assert_array_equal(da, [0, 0, 1, 0])
np.testing.assert_array_equal(du, [1, 1, 0, 0, 1])
np.testing.assert_array_equal(jax.jit(jax.vmap(gather))(np.stack([values, values + 10])),
                              [[7, 2, -99, -99, 3], [17, 12, -99, -99, 13]])
np.testing.assert_array_equal(
    jax.jit(jax.vmap(scatter))(np.stack([values, values + 10]), np.stack([updates, updates + 1])),
    [[13, 23, 5, 11], [14, 24, 15, 12]],
)
"""
    )


def test_symbolic_shapes_preserve_signed_and_unsigned_point_indexing() -> None:
    _run_contract(
        _INSTALL
        + """
from jax import export
n, = export.symbolic_shape("n")
values = np.asarray([2, 3, 5, 7], np.float64)
for kind in (np.int64, np.uint64):
    indices = np.asarray([0, 1, 2**32 + 1, np.iinfo(kind).max], kind)
    def gather(a, i):
        return a.at[i].get(mode="fill", fill_value=-99)
    exported = export.export(jax.jit(gather))(
        jax.ShapeDtypeStruct((n,), np.float64), jax.ShapeDtypeStruct((4,), kind))
    np.testing.assert_array_equal(exported.call(values, indices), [2, 3, -99, -99])
    def scatter(a, i):
        return a.at[i].add(jnp.ones(4, np.float64), mode="drop")
    exported = export.export(jax.jit(scatter))(
        jax.ShapeDtypeStruct((n,), np.float64), jax.ShapeDtypeStruct((4,), kind))
    np.testing.assert_array_equal(exported.call(values, indices), [3, 4, 5, 7])
"""
    )


def test_device_indices_do_not_require_host_synchronization() -> None:
    _run_contract(
        _INSTALL
        + _CONFIGURATION
        + """
values = jax.device_put(np.arange(12, dtype=np.float64).reshape(4, 3))
indices = jax.device_put(np.asarray([0, 2**32 + 1, -1], np.int64))
scalar = jax.device_put(np.asarray(2**32 + 1, np.uint64))

@jax.jit
def indexed(a, i, s):
    return (
        a.at[i, :].get(mode="fill", fill_value=-99),
        a.at[i, :].set(71, mode="drop"),
        a.at[s, :].get(mode="clip"),
    )

with configuration.numerics(
    enable_x64=None,
    matmul_precision=None,
    dtype_promotion=None,
    rank_promotion=None,
    transfer_guard_device_to_host="disallow",
    disable_jit=None,
):
    gathered, scattered, clipped = indexed(values, indices, scalar)
    jax.block_until_ready((gathered, scattered, clipped))
np.testing.assert_array_equal(gathered, [[0, 1, 2], [-99, -99, -99], [9, 10, 11]])
np.testing.assert_array_equal(scattered, [[71, 71, 71], [3, 4, 5], [6, 7, 8], [71, 71, 71]])
np.testing.assert_array_equal(clipped, [9, 10, 11])
"""
    )
