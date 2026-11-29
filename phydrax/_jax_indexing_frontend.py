#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Source-bound repair of JAX index normalization and address narrowing.

Widen signed array indices when the operand dimension cannot fit their dtype.
Keep the existing full-width bounds repair for the gather/scatter and
multi-axis dynamic-slice compilers. JAX still owns layout, slicing,
broadcasting, sharding, and operation modes. Public callables are not replaced.

Install before initializing a backend or tracing functions. Previously traced
functions and references to the replaced private JAX helpers are unsupported.
Symbolic dimensions use JAX's dimension-value width. No device values are
read on the host.
"""

from __future__ import annotations

import hashlib
import inspect
import operator
import string
import sys
import threading
from collections.abc import Sequence
from gc import get_referents
from pathlib import Path
from types import CodeType, FunctionType
from typing import Any


_UPSTREAM_SOURCE_SHA256 = (
    "85ed8552ad648cdae8d0e70b280381adad87a7ee5424e0f6287e076091caa6bc"
)
_UPSTREAM_FUNCTION_SHA256 = (
    "3c3135e9a98d915edace7506c4c8fe536518c1f54f75f1e5cee2f0c45edf51d2"
)
_UPSTREAM_DYNAMIC_SLICE_SHA256 = (
    "7c04da9f492fc428b55462343482b64bbe2293a8e8fdd64ee973e8a9f6225030"
)
_UPSTREAM_SLICING_SOURCE_SHA256 = (
    "8fbcfdf64ce47867e4e8b5138be094337a7496bc9baa0ada620e442a885c1582"
)
_UPSTREAM_LAX_UTILS_SOURCE_SHA256 = (
    "8dc38ad2619097f8bc326fd5b6b5ea4cf22a46d82a74991a959640cffa86994d"
)
_UPSTREAM_LAX_SLICE_INDICES_SHA256 = (
    "2ae0b01ce2e78e357da0705916b6564c8cb4d29b574965a2d2e3d11743b02ef4"
)
_UPSTREAM_TAKE_SHA256 = "a7b6ebe62544755ecd804225c77b3d3925a30f2cddb7d82bf526263b825e6a29"
_UPSTREAM_TAKE_ALONG_AXIS_SHA256 = (
    "4da7cb8b1e5f3cb031db61ac9e29ec01ce9fd9adbd7c1ec54b95bde502713808"
)
_TAKE_STATIC_ARGS = ("axis", "mode", "unique_indices", "indices_are_sorted", "fill_value")
_ALGORITHM = "signed-index-normalization-and-point-bounds-before-narrowing"
_LOCK = threading.RLock()
type _Binding = tuple[Any, str, Any]
_BINDINGS: tuple[_Binding, ...] = ()
_IDENTITY: dict[str, str] | None = None


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _module_codes(module: Any, digest: str) -> dict[str, CodeType]:
    path = Path(module.__file__)
    source = path.read_bytes()
    if _digest(source) != digest:
        raise RuntimeError(
            f"Unrecognized JAX indexing source {module.__name__}; "
            "refusing frontend index patch."
        )
    # Compile verified source to compare code objects; do not execute it.
    compiled = compile(
        source, str(path), "exec", dont_inherit=True, optimize=sys.flags.optimize
    )
    return {
        code.co_name: code for code in compiled.co_consts if isinstance(code, CodeType)
    }


def _require_bindings(bindings: Sequence[_Binding], *, installed: bool) -> None:
    for owner, name, expected in bindings:
        if getattr(owner, name, None) is not expected:
            if installed:
                raise RuntimeError(
                    f"The installed frontend index patch was replaced: {name}."
                )
            raise RuntimeError(
                f"Foreign JAX indexing binding {name}; refusing frontend index patch."
            )


def _validate_upstream(
    indexing: Any, slicing: Any
) -> tuple[FunctionType, list[_Binding]]:
    """Authenticate the patched helpers and the public routes that reach them."""
    import numpy as np
    from jax import Array, lax, numpy as jnp
    from jax._src import api, core, dtypes, pjit, util
    from jax._src.lax import lax as lax_impl, utils as lax_utils
    from jax._src.lib import _jax
    from jax._src.numpy import einsum, ufuncs, util as numpy_util

    codes = _module_codes(indexing, _UPSTREAM_SOURCE_SHA256)
    slice_codes = _module_codes(slicing, _UPSTREAM_SLICING_SOURCE_SHA256)
    utils_codes = _module_codes(lax_utils, _UPSTREAM_LAX_UTILS_SOURCE_SHA256)
    methods = {
        code.co_name: code
        for code in codes["NDIndexer"].co_consts
        if isinstance(code, CodeType)
    }
    bindings: list[_Binding] = []

    def bind(owner: Any, **values: Any) -> None:
        bindings.extend((owner, name, value) for name, value in values.items())

    def require_function(
        function: Any,
        owner: Any,
        expected: CodeType,
        digest: str | None = None,
        *,
        defaults: tuple[Any, ...] | None = None,
        kwdefaults: dict[str, Any] | None = None,
    ) -> None:
        if (
            type(function) is not FunctionType
            or hasattr(function, "__wrapped__")
            or function.__globals__ is not vars(owner)
            or function.__closure__ is not None
            or function.__code__ != expected
            or function.__defaults__ != defaults
            or function.__kwdefaults__ != kwdefaults
            or (
                digest is not None
                and _digest(inspect.getsource(function).encode()) != digest
            )
        ):
            raise RuntimeError(
                f"Foreign JAX indexing callable {expected.co_qualname}; "
                "refusing frontend index patch."
            )
        bind(
            function,
            __code__=function.__code__,
            __defaults__=function.__defaults__,
            __kwdefaults__=function.__kwdefaults__,
        )

    def require_cached(
        name: str,
        digest: str,
        static_names: tuple[str, ...],
        *,
        defaults: tuple[Any, ...],
        kwdefaults: dict[str, Any] | None = None,
    ) -> FunctionType:
        cached = getattr(indexing, name)
        # A Python wrapper with the right __wrapped__ is insufficient. Confirm
        # the Python body is the callback held by the exact JAXlib jit type.
        if (
            type(cached) is not _jax.PjitFunction
            or (body := getattr(cached, "__wrapped__", None)) is None
            or getattr(cached, "_fun", None) is not body
            or not any(referent is body for referent in get_referents(cached))
            or type(info := getattr(cached, "_jit_info", None)) is not pjit.PjitInfo
        ):
            raise RuntimeError(
                f"Foreign JAX cached indexing callable {name}; refusing frontend index patch."
            )
        require_function(
            body, indexing, codes[name], digest, defaults=defaults, kwdefaults=kwdefaults
        )
        # Verify every decorator option, not just the advertised static names.
        expected_info = getattr(
            api.jit(body, static_argnames=static_names), "_jit_info", None
        )
        if type(expected_info) is not pjit.PjitInfo or info != expected_info:
            raise RuntimeError(
                f"Foreign JAX cached indexing options for {name}; refusing frontend index patch."
            )
        if name != "_take":
            bind(cached, __wrapped__=body, _fun=body, _jit_info=info)
        return body

    require_function(
        indexing._index_to_gather,
        indexing,
        codes["_index_to_gather"],
        _UPSTREAM_FUNCTION_SHA256,
        kwdefaults={"normalize_indices": True},
    )
    for name in (
        "validate_slices",
        "convert_sequences_to_arrays",
        "expand_ellipses",
        "expand_scalar_bool_indices",
        "normalize_indices",
        "is_advanced_int_indexer",
        "has_partial_slices",
    ):
        method = getattr(indexing.NDIndexer, name)
        require_function(
            method,
            indexing,
            methods[name],
            defaults=(None,) if name == "expand_scalar_bool_indices" else None,
        )
        bind(indexing.NDIndexer, **{name: method})
    require_function(
        indexing.NDIndexer.to_dynamic_slice,
        indexing,
        methods["to_dynamic_slice"],
        _UPSTREAM_DYNAMIC_SLICE_SHA256,
        kwdefaults={"arr_is_sharded": False, "normalize_indices": True},
    )
    take_defaults = (None, None, None, False, False, None)
    require_function(indexing.take, indexing, codes["take"], defaults=take_defaults)
    take_body = require_cached(
        "_take", _UPSTREAM_TAKE_SHA256, _TAKE_STATIC_ARGS, defaults=take_defaults
    )
    # take_along_axis already widens before normalization in JAX 0.12.0.
    require_cached(
        "take_along_axis",
        _UPSTREAM_TAKE_ALONG_AXIS_SHA256,
        ("axis", "mode", "fill_value", "wrap_negative_indices"),
        defaults=(-1, None, None),
        kwdefaults={"wrap_negative_indices": True},
    )
    require_function(indexing._normalize_index, indexing, codes["_normalize_index"])
    for name in ("index_dtype_for_axis_size", "int_dtype_for_dim", "int_dtype_for_shape"):
        function = getattr(lax_utils, name)
        require_function(function, lax_utils, utils_codes[name])
        bind(lax_utils, **{name: function})
    require_function(
        slicing._dynamic_slice_indices,
        slicing,
        slice_codes["_dynamic_slice_indices"],
        _UPSTREAM_LAX_SLICE_INDICES_SHA256,
    )
    for name in ("dynamic_slice", "dynamic_update_slice"):
        function = getattr(slicing, name)
        require_function(
            function,
            slicing,
            slice_codes[name],
            kwdefaults={"allow_negative_indices": True},
        )
        bind(slicing, **{name: function})
        bind(lax, **{name: function})

    bind(
        indexing,
        Array=Array,
        core=core,
        dtypes=dtypes,
        lax=lax_impl,
        lax_utils=lax_utils,
        slicing=slicing,
        canonicalize_axis=util.canonicalize_axis,
        einsum=einsum,
        np=np,
        operator=operator,
        string=string,
        ufuncs=ufuncs,
        util=numpy_util,
        NDIndexer=indexing.NDIndexer,
        _normalize_index=indexing._normalize_index,
        take=indexing.take,
        take_along_axis=indexing.take_along_axis,
    )
    bind(jnp, take=indexing.take, take_along_axis=indexing.take_along_axis)
    bind(
        slicing,
        core=core,
        dtypes=dtypes,
        lax=lax_impl,
        np=np,
        _dtype=dtypes.dtype,
        Sequence=Sequence,
        zip=util.safe_zip,
        dynamic_slice_p=lax.dynamic_slice_p,
        dynamic_update_slice_p=lax.dynamic_update_slice_p,
    )
    bind(lax_utils, core=core, dtypes=dtypes, np=np)
    if lax_utils._int32_max != np.iinfo(np.int32).max:
        raise RuntimeError("Foreign JAX indexing bound; refusing frontend index patch.")
    bind(lax_utils, _int32_max=lax_utils._int32_max)
    _require_bindings(bindings, installed=False)
    return take_body, bindings


def _normalization_dtype(dtype: Any, size: Any) -> Any:
    """Choose a signed width for size + negative index, or leave the dtype alone."""
    import numpy as np
    from jax._src import core, dtypes

    if not isinstance(dtype, np.dtype) or dtype.kind != "i":
        return None
    if not core.is_constant_dim(size):
        target = dtypes.default_int_dtype()
        return target if target.itemsize > dtype.itemsize else None
    if size <= np.iinfo(dtype).max:
        return None
    target = dtypes.canonicalize_dtype(
        np.dtype(np.int32 if size <= np.iinfo(np.int32).max else np.int64)
    )
    if size > np.iinfo(target).max:
        raise NotImplementedError(
            "Signed index normalization requires JAX x64 mode for this axis length."
        )
    return target


def _make_patch(original: FunctionType, indexing: Any) -> FunctionType:
    import numpy as np
    from jax import lax
    from jax._src import core

    point_types = (indexing.IndexType.INTEGER, indexing.IndexType.ARRAY)

    def bounded_index_to_gather(
        indexer: Any, *, x_sharding: Any, normalize_indices: bool = True
    ) -> Any:
        if not any(index.typ in point_types for index in indexer.indices):
            return original(
                indexer, x_sharding=x_sharding, normalize_indices=normalize_indices
            )
        indexer.validate_slices()
        indexer = indexer.convert_sequences_to_arrays()
        if normalize_indices:
            widened = None
            for position, index in enumerate(indexer.indices):
                if index.typ == indexing.IndexType.ARRAY:
                    (axis,) = index.consumed_axes
                    dtype = _normalization_dtype(index.index.dtype, indexer.shape[axis])
                    if dtype is not None:
                        if widened is None:
                            widened = list(indexer.indices)
                        widened[position] = indexing.ParsedIndex(
                            index=lax.convert_element_type(index.index, dtype),
                            typ=index.typ,
                            consumed_axes=index.consumed_axes,
                        )
            if widened is not None:
                indexer = indexing.NDIndexer(shape=indexer.shape, indices=widened)
        target = np.iinfo(
            indexing.lax_utils.int_dtype_for_shape(indexer.shape, signed=True)
        )
        target_bits = target.bits

        def needs_bounds(index: Any) -> bool:
            if index.typ == indexing.IndexType.INTEGER:
                return not target.min <= int(index.index) <= target.max
            if index.typ != indexing.IndexType.ARRAY:
                return False
            dtype = np.dtype(index.index.dtype)
            return dtype.itemsize * 8 > target_bits or (
                dtype.kind == "u" and dtype.itemsize * 8 == target_bits
            )

        risky = tuple(needs_bounds(index) for index in indexer.indices)
        if not any(risky):
            return original(
                indexer, x_sharding=x_sharding, normalize_indices=normalize_indices
            )
        # Original normalization uses consumed_axes, so it does not require
        # ellipsis/scalar-bool expansion first. Keep those for the delegate:
        # expanding here would change advanced-axis contiguity bookkeeping.
        # A symbolic dimension with a narrow default integer dtype cannot
        # represent a wider negative host scalar during normalization.
        for index, risk in zip(indexer.indices, risky, strict=True):
            if (
                risk
                and index.typ == indexing.IndexType.INTEGER
                and int(index.index) < 0
                and not core.is_constant_dim(indexer.shape[index.consumed_axes[0]])
            ):
                raise NotImplementedError(
                    "A wide negative host index with a symbolic dimension requires "
                    "JAX x64 mode or an explicitly typed array index."
                )
        if normalize_indices:
            indexer = indexer.normalize_indices()
        indices = []
        for index, risk in zip(indexer.indices, risky, strict=True):
            if not risk:
                indices.append(index)
                continue
            (axis,) = index.consumed_axes
            size = indexer.shape[axis]
            if index.typ == indexing.IndexType.INTEGER and core.is_constant_dim(size):
                bounded = min(max(int(index.index), -1), int(size))
            else:
                value = indexing.lax_numpy.asarray(index.index)
                # Both comparisons happen in the original signed/unsigned
                # dtype. -1 and size remain out of bounds after narrowing:
                # clip chooses the correct edge, while fill/drop reject them.
                upper = (
                    np.asarray(size, dtype=value.dtype)
                    if core.is_constant_dim(size)
                    else lax.convert_element_type(
                        core.dimension_as_value(size), value.dtype
                    )
                )
                bounded = lax.min(value, lax.full_like(value, upper))
                if np.dtype(value.dtype).kind == "i":
                    bounded = lax.max(bounded, lax.full_like(value, -1))
            indices.append(
                indexing.ParsedIndex(
                    index=bounded, typ=index.typ, consumed_axes=index.consumed_axes
                )
            )
        bounded_indexer = indexing.NDIndexer(shape=indexer.shape, indices=indices)
        return original(bounded_indexer, x_sharding=x_sharding, normalize_indices=False)

    return bounded_index_to_gather


def _make_dynamic_patch(original: FunctionType, indexing: Any) -> FunctionType:
    import numpy as np
    from jax import lax
    from jax._src import core

    def bounded_to_dynamic_slice(
        self: Any,
        *,
        arr_is_sharded: bool = False,
        normalize_indices: bool = True,
        mode: Any,
    ) -> Any:
        # One-axis dynamic slices do not narrow indices. Fill/drop and
        # nonscalar arrays keep the original rejection route so AUTO indexing
        # falls back to the gather compiler.
        parsed_mode = (
            None if mode is None else indexing.slicing.GatherScatterMode.from_any(mode)
        )
        if (
            len(self.shape) <= 1
            or parsed_mode
            not in (
                None,
                indexing.slicing.GatherScatterMode.CLIP,
                indexing.slicing.GatherScatterMode.PROMISE_IN_BOUNDS,
            )
            or any(
                index.typ == indexing.IndexType.ARRAY and np.ndim(index.index) != 0
                for index in self.indices
            )
        ):
            return original(
                self,
                arr_is_sharded=arr_is_sharded,
                normalize_indices=normalize_indices,
                mode=mode,
            )
        target = np.iinfo(indexing.lax_utils.int_dtype_for_shape(self.shape, signed=True))
        indices = []
        changed = False
        for index in self.indices:
            if index.typ == indexing.IndexType.INTEGER:
                risky = not target.min <= int(index.index) <= target.max
            elif index.typ == indexing.IndexType.ARRAY:
                dtype = np.dtype(index.index.dtype)
                risky = dtype.itemsize * 8 > target.bits or (
                    dtype.kind == "u" and dtype.itemsize * 8 == target.bits
                )
            else:
                risky = False
            if not risky:
                indices.append(index)
                continue
            changed = True
            (axis,) = index.consumed_axes
            size = self.shape[axis]
            # Dynamic slice normalizes later, after its dtype conversion.
            # Encode below-bounds as -size-1 (or -1 with wrapping disabled),
            # so normalization occurs exactly once and still clips to zero.
            if index.typ == indexing.IndexType.INTEGER and core.is_constant_dim(size):
                lower = -int(size) - 1 if normalize_indices else -1
                bounded = min(max(int(index.index), lower), int(size))
            else:
                value = indexing.lax_numpy.asarray(index.index)
                upper = (
                    np.asarray(size, dtype=value.dtype)
                    if core.is_constant_dim(size)
                    else lax.convert_element_type(
                        core.dimension_as_value(size), value.dtype
                    )
                )
                bounded = lax.min(value, lax.full_like(value, upper))
                if np.dtype(value.dtype).kind == "i":
                    lower = -upper - 1 if normalize_indices else -1
                    bounded = lax.max(bounded, lax.full_like(value, lower))
            indices.append(
                indexing.ParsedIndex(
                    index=bounded, typ=index.typ, consumed_axes=index.consumed_axes
                )
            )
        indexer = (
            indexing.NDIndexer(shape=self.shape, indices=indices) if changed else self
        )
        return original(
            indexer,
            arr_is_sharded=arr_is_sharded,
            normalize_indices=normalize_indices,
            mode=mode,
        )

    return bounded_to_dynamic_slice


def _make_lax_slice_patch(original: FunctionType) -> FunctionType:
    import numpy as np
    from jax import Array, lax
    from jax._src import dtypes

    arrays = (Array, np.ndarray)

    def widened_slice_indices(
        operand: Any, start_indices: Any, allow_negative_indices: Any
    ) -> Any:
        if (
            len(start_indices) != operand.ndim
            or allow_negative_indices is False
            or (
                isinstance(allow_negative_indices, Sequence)
                and len(allow_negative_indices) != operand.ndim
            )
        ):
            return original(operand, start_indices, allow_negative_indices)
        allow = (
            (True,) * operand.ndim
            if allow_negative_indices is True
            else allow_negative_indices
        )
        if isinstance(start_indices, arrays) and start_indices.ndim == 1:
            target = None
            for size, wrap in zip(operand.shape, allow, strict=True):
                dtype = _normalization_dtype(start_indices.dtype, size) if wrap else None
                if dtype is not None and (
                    target is None or dtype.itemsize > target.itemsize
                ):
                    target = dtype
            if target is not None:
                if isinstance(start_indices, np.ndarray):
                    # Keep NumPy entries on upstream's host-scalar path,
                    # including refusal of negative starts when wrapping is off.
                    start_indices = start_indices.astype(target, copy=False)
                else:
                    start_indices = lax.convert_element_type(start_indices, target)
        elif isinstance(start_indices, Sequence):
            changes = {}
            for position, (start, size, wrap) in enumerate(
                zip(start_indices, operand.shape, allow, strict=True)
            ):
                if wrap and isinstance(start, arrays) and start.ndim == 0:
                    dtype = _normalization_dtype(start.dtype, size)
                    if dtype is not None:
                        changes[position] = dtype
            if changes:
                initial_dtype = start_indices[next(iter(changes))].dtype
                # Do not turn a previously invalid heterogeneous tuple into
                # an admitted call by widening just one of its starts.
                if all(dtypes.dtype(start) == initial_dtype for start in start_indices):
                    widened = list(start_indices)
                    for position, dtype in changes.items():
                        widened[position] = lax.convert_element_type(
                            widened[position], dtype
                        )
                    normalized = original(operand, widened, allow_negative_indices)
                    # Convert companions only after upstream host-scalar
                    # handling and per-axis negative-index rules have run.
                    common = max(changes.values(), key=lambda dtype: dtype.itemsize)
                    return [
                        lax.convert_element_type(start, common) for start in normalized
                    ]
        return original(operand, start_indices, allow_negative_indices)

    return widened_slice_indices


def _make_take_patch(original: FunctionType, indexing: Any) -> Any:
    from jax import lax
    from jax._src import api

    def widened_take(
        a: Any,
        indices: Any,
        axis: int | None = None,
        out: None = None,
        mode: str | None = None,
        unique_indices: bool = False,
        indices_are_sorted: bool = False,
        fill_value: Any = None,
    ) -> Any:
        # 'clip' deliberately does not wrap negative indices. The conversion
        # is staged inside the same jit as the original gather, including in
        # eager use of the public jnp.take wrapper.
        if out is None and mode in (None, "fill", "wrap") and hasattr(a, "shape"):
            size = (
                a.size
                if axis is None
                else a.shape[indexing.canonicalize_axis(axis, a.ndim)]
            )
            dtype = _normalization_dtype(getattr(indices, "dtype", None), size)
            if dtype is not None:
                indices = lax.convert_element_type(indices, dtype)
        return original(
            a, indices, axis, out, mode, unique_indices, indices_are_sorted, fill_value
        )

    return api.jit(widened_take, static_argnames=_TAKE_STATIC_ARGS)


def install_frontend_index_patch() -> None:
    """Install once before backend initialization; reject all foreign identities."""
    global _BINDINGS, _IDENTITY
    with _LOCK:
        import jax
        from jax._src import xla_bridge
        from jax._src.lax import slicing
        from jax._src.numpy import indexing

        if _IDENTITY is not None:
            _require_bindings(_BINDINGS, installed=True)
            return
        take_body, bindings = _validate_upstream(indexing, slicing)
        original = indexing._index_to_gather
        original_dynamic = indexing.NDIndexer.to_dynamic_slice
        if xla_bridge.backends_are_initialized():
            raise RuntimeError(
                "Frontend index patch installation requires a fresh process: "
                "import Phydrax before initializing a JAX backend or tracing functions."
            )
        patch = _make_patch(original, indexing)
        dynamic_patch = _make_dynamic_patch(original_dynamic, indexing)
        lax_slice_patch = _make_lax_slice_patch(slicing._dynamic_slice_indices)
        take_patch = _make_take_patch(take_body, indexing)
        identity = {
            "algorithm": _ALGORITHM,
            "jax_version": jax.__version__,
            "upstream_source_sha256": _UPSTREAM_SOURCE_SHA256,
            "upstream_function_sha256": _UPSTREAM_FUNCTION_SHA256,
            "upstream_dynamic_slice_sha256": _UPSTREAM_DYNAMIC_SLICE_SHA256,
            "upstream_slicing_source_sha256": _UPSTREAM_SLICING_SOURCE_SHA256,
            "upstream_lax_utils_source_sha256": _UPSTREAM_LAX_UTILS_SOURCE_SHA256,
            "upstream_lax_slice_indices_sha256": _UPSTREAM_LAX_SLICE_INDICES_SHA256,
            "upstream_take_sha256": _UPSTREAM_TAKE_SHA256,
            "upstream_take_along_axis_sha256": _UPSTREAM_TAKE_ALONG_AXIS_SHA256,
            "patch_source_sha256": _digest(Path(__file__).read_bytes()),
        }
        indexer = indexing.NDIndexer
        hooks: tuple[_Binding, ...] = (
            (indexing, "_index_to_gather", patch),
            (indexer, "to_dynamic_slice", dynamic_patch),
            (slicing, "_dynamic_slice_indices", lax_slice_patch),
            (indexing, "_take", take_patch),
        )
        for owner, name, function in hooks:
            setattr(owner, name, function)
        _BINDINGS = (*bindings, *hooks)
        _IDENTITY = identity


def frontend_index_patch_identity() -> dict[str, str] | None:
    """Return a host-only identity snapshot, without importing JAX or discovering devices."""
    with _LOCK:
        if _IDENTITY is None:
            return None
        _require_bindings(_BINDINGS, installed=True)
        return dict(_IDENTITY)


__all__ = ["frontend_index_patch_identity", "install_frontend_index_patch"]
