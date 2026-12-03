#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from math import isfinite, prod
from typing import Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array, core as jax_core
from jax.typing import ArrayLike, DTypeLike

from .._strict import StrictModule
from ..typing import parse, PRNGKey
from ._brownian_tree import LevyAreaKind, VirtualBrownianTree


WienerAlgorithm: TypeAlias = Literal["virtual_tree"]


def _validated_key(key: PRNGKey, /) -> Array:
    return parse(key, PRNGKey, "root_key")


def _digest_array(digest: hashlib._Hash, value: Array, /) -> None:
    array = np.asarray(jax.device_get(value))
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())


def _fingerprint(
    root_key: Array,
    *,
    support: tuple[float, float],
    noise_shape: tuple[int, ...],
    sample_shape: tuple[int, ...],
    path_indices: Array,
    path_signs: Array,
    tolerance: float,
    levy_area: LevyAreaKind,
    algorithm: WienerAlgorithm,
    noise_id: str | None,
) -> str:
    digest = hashlib.sha256()
    _digest_array(digest, jr.key_data(root_key))
    for value in (
        support,
        noise_shape,
        sample_shape,
        tolerance,
        levy_area,
        algorithm,
        noise_id,
    ):
        digest.update(repr(value).encode("utf-8"))
        digest.update(b"\0")
    _digest_array(digest, path_indices)
    _digest_array(digest, path_signs)
    return digest.hexdigest()


def _coupling_fingerprint(
    root_key: Array,
    *,
    support: tuple[float, float],
    noise_shape: tuple[int, ...],
    tolerance: float,
    levy_area: LevyAreaKind,
    algorithm: WienerAlgorithm,
    noise_id: str | None,
) -> str:
    digest = hashlib.sha256()
    digest.update(b"phydrax-wiener-coupling\0")
    _digest_array(digest, jr.key_data(root_key))
    for value in (support, noise_shape, tolerance, levy_area, algorithm, noise_id):
        digest.update(repr(value).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _law_fingerprint(
    *,
    support: tuple[float, float],
    noise_shape: tuple[int, ...],
    sample_shape: tuple[int, ...],
    tolerance: float,
    levy_area: LevyAreaKind,
    algorithm: WienerAlgorithm,
    noise_id: str | None,
) -> str:
    digest = hashlib.sha256()
    digest.update(b"phydrax-wiener-law\0")
    for value in (
        support,
        noise_shape,
        sample_shape,
        tolerance,
        levy_area,
        algorithm,
        noise_id,
    ):
        digest.update(repr(value).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


class WienerRealization(StrictModule):
    """A global, reproducible Wiener path or coupled batch of Wiener paths.

    The Brownian construction is defined on ``support``. Solves over subintervals query
    this same global path instead of constructing unrelated local Brownian trees.
    ``path_indices`` and ``path_signs`` encode independent, mapped or antithetic
    coupling while preserving prefix-stable path keys derived with
    :func:`jax.random.fold_in`.

    Identity is split between the static ``law_id`` (support, noise and sample shapes,
    tolerance, Lévy area, algorithm and noise basis) and the dynamic path data
    ``root_key``, ``path_indices`` and ``path_signs``. Construction performs no host
    transfer, so a realization may be built from a traced key and passed into compiled
    code without retracing. `realization_id` and `coupling_id` materialize the complete
    identity on the host from concrete data and refuse traced leaves; traced code
    carries the realization itself.
    """

    root_key: Array
    path_indices: Array
    path_signs: Array
    support: tuple[float, float] = eqx.field(static=True)
    noise_shape: tuple[int, ...] = eqx.field(static=True)
    sample_shape: tuple[int, ...] = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    levy_area: LevyAreaKind = eqx.field(static=True)
    algorithm: WienerAlgorithm = eqx.field(static=True)
    noise_id: str | None = eqx.field(static=True)
    label: str | None = eqx.field(static=True)
    declared_coupling_id: str | None = eqx.field(static=True)
    law_id: str = eqx.field(static=True)

    def __init__(
        self,
        root_key: PRNGKey,
        noise_shape: Sequence[int],
        /,
        *,
        support: tuple[float, float],
        sample_shape: Sequence[int] = (),
        tolerance: float = 1e-3,
        levy_area: LevyAreaKind = "brownian",
        algorithm: WienerAlgorithm = "virtual_tree",
        noise_id: str | None = None,
        label: str | None = None,
        coupling_id: str | None = None,
        _path_indices: Array | None = None,
        _path_signs: Array | None = None,
    ) -> None:
        key = _validated_key(root_key)
        if len(support) != 2:
            raise ValueError("WienerRealization support must contain exactly two bounds.")
        start, end = (float(value) for value in support)
        if not isfinite(start) or not isfinite(end):
            raise ValueError("WienerRealization support bounds must be finite.")
        if not end > start:
            raise ValueError("WienerRealization support requires end > start.")

        noise = tuple(noise_shape)
        if not noise or any(size <= 0 for size in noise):
            raise ValueError(
                "WienerRealization noise_shape must contain positive dimensions."
            )
        samples = tuple(sample_shape)
        if any(size <= 0 for size in samples):
            raise ValueError("WienerRealization sample dimensions must be positive.")

        tolerance_value = float(tolerance)
        if not isfinite(tolerance_value) or tolerance_value <= 0.0:
            raise ValueError("WienerRealization tolerance must be finite and positive.")
        levy_area = parse(levy_area, LevyAreaKind, "levy_area")
        if algorithm != "virtual_tree":
            raise ValueError("The only supported Wiener algorithm is 'virtual_tree'.")
        if noise_id is not None and (not isinstance(noise_id, str) or not noise_id):
            raise ValueError("WienerRealization noise_id must be non-empty or None.")
        if label is not None and (not isinstance(label, str) or not label):
            raise ValueError("WienerRealization label must be non-empty or None.")
        if coupling_id is not None and (
            not isinstance(coupling_id, str) or not coupling_id
        ):
            raise ValueError("WienerRealization coupling_id must be non-empty or None.")

        count = prod(samples) if samples else 1
        expected_shape = samples
        if _path_indices is None:
            indices = jnp.arange(count, dtype=jnp.uint32).reshape(expected_shape)
        else:
            indices = jnp.asarray(_path_indices, dtype=jnp.uint32)
            if tuple(indices.shape) != expected_shape:
                raise ValueError(
                    f"WienerRealization path indices must match sample_shape; got {indices.shape} and {expected_shape}."
                )
        if _path_signs is None:
            signs = jnp.ones(expected_shape, dtype=jnp.float64)
        else:
            signs = jnp.asarray(_path_signs, dtype=jnp.float64)
            if tuple(signs.shape) != expected_shape:
                raise ValueError(
                    f"WienerRealization path signs must match sample_shape; got {signs.shape} and {expected_shape}."
                )
            signs = eqx.error_if(
                signs,
                ~jnp.all((signs == jnp.float64(1.0)) | (signs == jnp.float64(-1.0))),
                "WienerRealization path signs must be +1 or -1.",
            )

        support_value = (start, end)
        self.root_key = key
        self.path_indices = indices
        self.path_signs = signs
        self.support = support_value
        self.noise_shape = noise
        self.sample_shape = samples
        self.tolerance = tolerance_value
        self.levy_area = levy_area
        self.algorithm = algorithm
        self.noise_id = noise_id
        self.label = label
        self.declared_coupling_id = coupling_id
        self.law_id = _law_fingerprint(
            support=support_value,
            noise_shape=noise,
            sample_shape=samples,
            tolerance=tolerance_value,
            levy_area=levy_area,
            algorithm=algorithm,
            noise_id=noise_id,
        )

    def _require_concrete(self, name: str, /) -> None:
        leaves = (self.root_key, self.path_indices, self.path_signs)
        if any(isinstance(leaf, jax_core.Tracer) for leaf in leaves):
            raise ValueError(
                f"WienerRealization.{name} is materialized on the host from concrete "
                "key and path data; traced code must carry the realization itself "
                "(its static law_id with root_key, path_indices and path_signs)."
            )

    @property
    def realization_id(self) -> str:
        """Host fingerprint of every path-defining input, including key and layout."""
        self._require_concrete("realization_id")
        return _fingerprint(
            self.root_key,
            support=self.support,
            noise_shape=self.noise_shape,
            sample_shape=self.sample_shape,
            path_indices=self.path_indices,
            path_signs=self.path_signs,
            tolerance=self.tolerance,
            levy_area=self.levy_area,
            algorithm=self.algorithm,
            noise_id=self.noise_id,
        )

    @property
    def coupling_id(self) -> str:
        """Declared common-random-number label, else the host root-key/law fingerprint."""
        if self.declared_coupling_id is not None:
            return self.declared_coupling_id
        self._require_concrete("coupling_id")
        return _coupling_fingerprint(
            self.root_key,
            support=self.support,
            noise_shape=self.noise_shape,
            tolerance=self.tolerance,
            levy_area=self.levy_area,
            algorithm=self.algorithm,
            noise_id=self.noise_id,
        )

    @classmethod
    def independent(
        cls,
        root_key: PRNGKey,
        noise_shape: Sequence[int],
        /,
        *,
        support: tuple[float, float],
        sample_shape: Sequence[int] = (),
        tolerance: float = 1e-3,
        levy_area: LevyAreaKind = "brownian",
        noise_id: str | None = None,
        label: str | None = None,
        coupling_id: str | None = None,
    ) -> WienerRealization:
        """Construct independent, prefix-stable paths."""
        return cls(
            root_key,
            noise_shape,
            support=support,
            sample_shape=sample_shape,
            tolerance=tolerance,
            levy_area=levy_area,
            noise_id=noise_id,
            label=label,
            coupling_id=coupling_id,
        )

    @classmethod
    def antithetic(
        cls,
        root_key: PRNGKey,
        noise_shape: Sequence[int],
        /,
        *,
        support: tuple[float, float],
        num_pairs: int,
        tolerance: float = 1e-3,
        levy_area: LevyAreaKind = "brownian",
        noise_id: str | None = None,
        label: str | None = None,
        coupling_id: str | None = None,
    ) -> WienerRealization:
        """Construct ``(+W, -W)`` pairs from prefix-stable Brownian keys."""
        pairs = int(num_pairs)
        if pairs <= 0:
            raise ValueError("num_pairs must be positive.")
        indices = jnp.repeat(jnp.arange(pairs, dtype=jnp.uint32), 2)
        signs = jnp.tile(jnp.asarray([1.0, -1.0], dtype=jnp.float64), pairs)
        return cls(
            root_key,
            noise_shape,
            support=support,
            sample_shape=(2 * pairs,),
            tolerance=tolerance,
            levy_area=levy_area,
            noise_id=noise_id,
            label=label,
            coupling_id=coupling_id,
            _path_indices=indices,
            _path_signs=signs,
        )

    @property
    def num_paths(self) -> int:
        """Number of paths represented by this realization."""
        return prod(self.sample_shape) if self.sample_shape else 1

    @property
    def path_keys(self) -> Array:
        """PRNG keys for each path, aligned with ``sample_shape``."""
        if not self.sample_shape:
            return jr.fold_in(self.root_key, self.path_indices)
        flat_indices = self.path_indices.reshape((-1,))
        keys = jax.vmap(lambda index: jr.fold_in(self.root_key, index))(flat_indices)
        return keys.reshape(self.sample_shape + tuple(self.root_key.shape))

    def brownian_tree(
        self,
        path_key: PRNGKey | None = None,
        *,
        dtype: DTypeLike = jnp.float64,
        levy_area: LevyAreaKind | None = None,
    ) -> VirtualBrownianTree:
        """Construct a native :class:`VirtualBrownianTree` on this realization's support.

        When ``path_key`` is omitted, ``sample_shape`` must be empty and the single
        canonical path key is used. Pass one scalar key from :attr:`path_keys` when
        constructing a tree for a specific path inside a batched realization.
        """
        if path_key is None:
            if self.sample_shape:
                raise ValueError(
                    "WienerRealization.brownian_tree requires an explicit scalar "
                    "path_key when sample_shape is non-empty."
                )
            resolved_key = self.path_keys
            resolved_sign: ArrayLike = self.path_signs
        else:
            resolved_key = parse(path_key, PRNGKey, "path_key")
            resolved_sign = 1.0
        resolved_levy = (
            self.levy_area
            if levy_area is None
            else parse(levy_area, LevyAreaKind, "levy_area")
        )
        support_start, support_end = self.support
        return VirtualBrownianTree(
            t0=support_start,
            t1=support_end,
            tol=self.tolerance,
            shape=self.noise_shape,
            key=resolved_key,
            dtype=dtype,
            levy_area=resolved_levy,
            sign=resolved_sign,
        )

    def increments(
        self,
        starts: ArrayLike,
        ends: ArrayLike,
        /,
        *,
        dtype: DTypeLike = jnp.float64,
    ) -> Array:
        """Evaluate reproducible Brownian increments on matching interval arrays.

        The result has shape ``sample_shape + interval_shape + noise_shape``.
        Repeated or overlapping intervals query the same global paths. This method
        intentionally supports Brownian increments only; higher-order Lévy-area
        objects are solver data, not additive driver increments.
        """
        if self.levy_area != "brownian":
            raise ValueError(
                "WienerRealization.increments requires levy_area='brownian'."
            )
        start = jnp.asarray(starts, dtype=jnp.float64)
        end = jnp.asarray(ends, dtype=jnp.float64)
        if start.shape != end.shape:
            raise ValueError("Wiener increment bounds must have matching shapes.")
        support_start, support_end = self.support
        span = jnp.float64(support_end - support_start)
        margin = jnp.float64(64.0) * jnp.finfo(jnp.float64).eps * span
        invalid_interval = (
            jnp.any(~jnp.isfinite(start))
            | jnp.any(~jnp.isfinite(end))
            | jnp.any(start < jnp.float64(support_start) - margin)
            | jnp.any(end > jnp.float64(support_end) + margin)
            | jnp.any(end < start)
        )
        start = eqx.error_if(
            start,
            invalid_interval,
            "Wiener increment intervals must lie in support with end >= start.",
        )
        resolved_dtype = jnp.dtype(dtype)
        flat_starts = start.reshape((-1,))
        flat_ends = end.reshape((-1,))
        keys = self.path_keys.reshape((-1,) + tuple(self.root_key.shape))
        signs = self.path_signs.reshape((-1,))

        def evaluate_path(path_key: Array, sign: Array) -> Array:
            path = self.brownian_tree(path_key, dtype=resolved_dtype)
            values = jax.vmap(path.evaluate_increment)(flat_starts, flat_ends)
            return jnp.asarray(sign, dtype=resolved_dtype) * values

        values = jax.vmap(evaluate_path)(keys, signs)
        return values.reshape(self.sample_shape + start.shape + self.noise_shape)


__all__ = ["LevyAreaKind", "WienerAlgorithm", "WienerRealization"]
