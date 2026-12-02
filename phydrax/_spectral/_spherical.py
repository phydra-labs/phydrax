#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from math import prod
from typing import Literal, NamedTuple, TypeAlias

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._model import register_artifact_value
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..typing import parse
from ._spherical_kernels import (
    f_shape,
    flm_shape,
    generate_spherical_precomputes,
    MAX_RECURSIVE_SPIN,
    ntheta,
    phis_equiang,
    precomputed_spherical_forward,
    precomputed_spherical_inverse,
    quad_weights,
    recursive_precompute_bytes,
    recursive_spherical_forward,
    recursive_spherical_inverse,
    SphericalSampling,
    spin_spherical_kernel,
    thetas,
)


SphericalExecution: TypeAlias = Literal["recursive", "precomputed"]
_DEFAULT_PRECOMPUTE_BYTES = 512 * 1024**2
_SPHERICAL_MODE_NORMALIZATION = "s2fft-orthonormal-condon-shortley"


def _spherical_mode_layout_id(
    bandlimit: int,
    spin: int,
    reality: bool,
    /,
) -> str:
    degree = np.arange(bandlimit, dtype=np.int32)[:, None]
    order = np.arange(-(bandlimit - 1), bandlimit, dtype=np.int32)[None, :]
    shape = (bandlimit, 2 * bandlimit - 1)
    degrees = np.broadcast_to(degree, shape)
    orders = np.broadcast_to(order, shape)
    valid = (np.abs(orders) <= degrees) & (degrees >= abs(spin))
    independent = valid & (orders >= 0) if reality else valid
    return canonical_fingerprint(
        {
            "kind": "spherical-mode-layout",
            "bandlimit": bandlimit,
            "spin": spin,
            "reality": reality,
            "valid": array_tree_fingerprint(valid),
            "independent": array_tree_fingerprint(independent),
            "normalization": _SPHERICAL_MODE_NORMALIZATION,
        }
    )


def _array_bytes(tree: object, /) -> int:
    return sum(
        leaf.size * leaf.dtype.itemsize
        for leaf in jax.tree_util.tree_leaves(tree)
        if isinstance(leaf, (np.ndarray, jax.Array))
    )


def _validate_precompute_limit(
    limit: int,
    /,
    *,
    estimate: int,
    execution: SphericalExecution,
) -> int:
    value = int(limit)
    if value <= 0:
        raise ValueError("max_precompute_bytes must be positive.")
    if estimate > value:
        raise ValueError(
            f"Spherical {execution} preparation exceeds max_precompute_bytes; estimated {estimate} bytes."
        )
    return value


class _PriceMcEwenInteriorTables(NamedTuple):
    log_seeds: Array
    signs: Array
    ladder: Array
    previous_ladder: Array


class _RecursiveSphericalExecution(StrictModule, NonTrainableState):
    forward_tables: _PriceMcEwenInteriorTables
    inverse_tables: _PriceMcEwenInteriorTables

    def __init__(
        self,
        *,
        bandlimit: int,
        spin: int,
        sampling: SphericalSampling,
        max_precompute_bytes: int,
    ) -> None:
        estimate = recursive_precompute_bytes(bandlimit, sampling)
        limit = _validate_precompute_limit(
            max_precompute_bytes,
            estimate=estimate,
            execution="recursive",
        )
        forward = generate_spherical_precomputes(
            bandlimit,
            spin,
            sampling,
            forward=True,
        )
        inverse = generate_spherical_precomputes(
            bandlimit,
            spin,
            sampling,
            forward=False,
        )
        actual = _array_bytes((forward, inverse))
        if actual > limit:
            raise ValueError(
                f"Spherical recursive preparation exceeds max_precompute_bytes; actual size is {actual} bytes."
            )
        self.forward_tables = _PriceMcEwenInteriorTables(*forward)
        self.inverse_tables = _PriceMcEwenInteriorTables(*inverse)

    def forward(
        self,
        values: Array,
        /,
        *,
        bandlimit: int,
        spin: int,
        sampling: SphericalSampling,
        reality: bool,
    ) -> Array:
        return recursive_spherical_forward(
            values, bandlimit, spin, sampling, reality, self.forward_tables
        )

    def inverse(
        self,
        coefficients: Array,
        /,
        *,
        bandlimit: int,
        spin: int,
        sampling: SphericalSampling,
        reality: bool,
    ) -> Array:
        return recursive_spherical_inverse(
            coefficients, bandlimit, spin, sampling, reality, self.inverse_tables
        )


class _PrecomputedSphericalExecution(StrictModule, NonTrainableState):
    forward_kernel: Array
    inverse_kernel: Array

    def __init__(
        self,
        *,
        bandlimit: int,
        spin: int,
        sampling: SphericalSampling,
        reality: bool,
        max_precompute_bytes: int,
    ) -> None:
        order_count = bandlimit if reality else 2 * bandlimit - 1
        forward_theta = (
            ntheta(2 * bandlimit, "mwss")
            if sampling in ("mw", "mwss")
            else ntheta(bandlimit, sampling)
        )
        inverse_theta = ntheta(bandlimit, sampling)
        estimate = (
            (forward_theta + inverse_theta)
            * bandlimit
            * order_count
            * np.dtype(np.float64).itemsize
        )
        limit = _validate_precompute_limit(
            max_precompute_bytes,
            estimate=estimate,
            execution="precomputed",
        )
        forward = jnp.asarray(
            spin_spherical_kernel(
                bandlimit,
                spin=spin,
                reality=reality,
                sampling=sampling,
                forward=True,
            )
        )
        inverse = jnp.asarray(
            spin_spherical_kernel(
                bandlimit,
                spin=spin,
                reality=reality,
                sampling=sampling,
                forward=False,
            )
        )
        actual = _array_bytes((forward, inverse))
        if actual > limit:
            raise ValueError(
                f"Spherical precomputed preparation exceeds max_precompute_bytes; actual size is {actual} bytes."
            )
        self.forward_kernel = forward
        self.inverse_kernel = inverse

    def forward(
        self,
        values: Array,
        /,
        *,
        bandlimit: int,
        spin: int,
        sampling: SphericalSampling,
        reality: bool,
    ) -> Array:
        return precomputed_spherical_forward(
            values,
            self.forward_kernel,
            bandlimit,
            sampling,
            reality,
            spin,
        )

    def inverse(
        self,
        coefficients: Array,
        /,
        *,
        bandlimit: int,
        spin: int,
        sampling: SphericalSampling,
        reality: bool,
    ) -> Array:
        return precomputed_spherical_inverse(
            coefficients,
            self.inverse_kernel,
            bandlimit,
            sampling,
            reality,
            spin,
        )


class SphericalHarmonicPlan(StrictModule, NonTrainableState):
    """Prepared differentiable spherical harmonic analysis/synthesis on an exact sampling theorem."""

    theta: Array
    phi: Array
    theta_quadrature_weights: Array
    phi_quadrature_weights: Array
    transform: _RecursiveSphericalExecution | _PrecomputedSphericalExecution
    bandlimit: int
    sampling: SphericalSampling
    spin: int
    reality: bool
    execution: SphericalExecution
    sample_shape: tuple[int, int]
    coefficient_shape: tuple[int, int]
    fingerprint: str
    layout_id: str

    def __init__(
        self,
        bandlimit: int,
        /,
        *,
        sampling: SphericalSampling = "mw",
        spin: int = 0,
        reality: bool = True,
        execution: SphericalExecution = "recursive",
        max_precompute_bytes: int = _DEFAULT_PRECOMPUTE_BYTES,
    ) -> None:
        selected_bandlimit = int(bandlimit)
        selected_sampling = str(sampling).lower()
        selected_spin = int(spin)
        selected_reality = bool(reality)
        selected_execution = str(execution).lower()
        if selected_bandlimit <= abs(selected_spin):
            raise ValueError("bandlimit must exceed the absolute spin.")
        sampling_value = parse(selected_sampling, SphericalSampling, "sampling")
        if selected_reality and selected_spin != 0:
            raise ValueError("reality acceleration is valid only for spin-zero fields.")
        execution_value = parse(selected_execution, SphericalExecution, "execution")
        if execution_value == "recursive" and abs(selected_spin) > MAX_RECURSIVE_SPIN:
            raise ValueError(
                f"recursive spherical execution requires abs(spin) <= {MAX_RECURSIVE_SPIN}; "
                "use precomputed execution."
            )
        if execution_value == "recursive":
            transform: _RecursiveSphericalExecution | _PrecomputedSphericalExecution
            transform = _RecursiveSphericalExecution(
                bandlimit=selected_bandlimit,
                spin=selected_spin,
                sampling=sampling_value,
                max_precompute_bytes=max_precompute_bytes,
            )
        else:
            transform = _PrecomputedSphericalExecution(
                bandlimit=selected_bandlimit,
                spin=selected_spin,
                sampling=sampling_value,
                reality=selected_reality,
                max_precompute_bytes=max_precompute_bytes,
            )
        theta = thetas(selected_bandlimit, sampling_value)
        phi = phis_equiang(selected_bandlimit, sampling_value)
        pixel_weights = quad_weights(selected_bandlimit, sampling_value)
        phi_weight = 2.0 * np.pi / phi.size
        theta_weights = pixel_weights / phi_weight
        self.theta = jnp.asarray(theta)
        self.phi = jnp.asarray(phi)
        self.theta_quadrature_weights = jnp.asarray(theta_weights)
        self.phi_quadrature_weights = jnp.full(
            phi.shape,
            phi_weight,
            dtype=self.theta.dtype,
        )
        self.transform = transform
        self.bandlimit = selected_bandlimit
        self.sampling = sampling_value
        self.spin = selected_spin
        self.reality = selected_reality
        self.execution = execution_value
        self.sample_shape = f_shape(selected_bandlimit, sampling_value)
        self.coefficient_shape = flm_shape(selected_bandlimit)
        self.layout_id = _spherical_mode_layout_id(
            selected_bandlimit,
            selected_spin,
            selected_reality,
        )
        self.fingerprint = canonical_fingerprint(
            {
                "kind": "spherical-harmonic-plan",
                "backend": "native",
                "bandlimit": selected_bandlimit,
                "sampling": sampling_value,
                "spin": selected_spin,
                "reality": selected_reality,
            }
        )

    @property
    def transform_id(self) -> str:
        """Sampling-theorem identity shared by equivalent execution strategies."""
        return self.fingerprint

    @property
    def precompute_bytes(self) -> int:
        """Materialized recursive tables or precomputed transform kernels."""
        return _array_bytes(self.transform)

    @property
    def execution_id(self) -> str:
        """Identity of one concrete transform execution realization."""
        return canonical_fingerprint(
            {
                "kind": "spherical-harmonic-execution",
                "transform": self.transform_id,
                "execution": self.execution,
                "precompute_bytes": self.precompute_bytes,
            }
        )

    def _forward_field(self, values: Array, /) -> Array:
        return self.transform.forward(
            values,
            bandlimit=self.bandlimit,
            spin=self.spin,
            sampling=self.sampling,
            reality=self.reality,
        )

    def _inverse_field(self, coefficients: Array, /) -> Array:
        degrees = jnp.arange(self.bandlimit)[:, None]
        orders = jnp.arange(1 - self.bandlimit, self.bandlimit)
        valid = (jnp.abs(orders) <= degrees) & (degrees >= abs(self.spin))
        return self.transform.inverse(
            jnp.where(valid, coefficients, 0),
            bandlimit=self.bandlimit,
            spin=self.spin,
            sampling=self.sampling,
            reality=self.reality,
        )

    def analysis(self, values: ArrayLike, /) -> Array:
        """Transform scalar or channel-last sampled fields to ``(ell, m)`` arrays."""
        array = jnp.asarray(values)
        scalar = tuple(array.shape[-2:]) == self.sample_shape
        if scalar:
            leading_shape = tuple(array.shape[:-2])
            fields = array.reshape((prod(leading_shape), *self.sample_shape))
        elif array.ndim >= 3 and tuple(array.shape[-3:-1]) == self.sample_shape:
            leading_shape = tuple(array.shape[:-3])
            channels = array.shape[-1]
            fields = jnp.moveaxis(array, -1, -3).reshape(
                (prod(leading_shape) * channels, *self.sample_shape)
            )
        else:
            raise ValueError(
                "Spherical analysis expects (..., n_theta, n_phi) or (..., n_theta, n_phi, channels)."
            )
        if self.reality and jnp.issubdtype(array.dtype, jnp.complexfloating):
            raise TypeError("A reality-accelerated spherical plan requires real values.")
        coefficients = jax.vmap(self._forward_field)(fields)
        if scalar:
            return coefficients.reshape(leading_shape + self.coefficient_shape)
        result = coefficients.reshape(leading_shape + (channels, *self.coefficient_shape))
        return jnp.moveaxis(result, -3, -1)

    def synthesis(self, coefficients: ArrayLike, /) -> Array:
        """Transform modes to sampled fields; padded coefficients are ignored."""
        array = jnp.asarray(coefficients)
        scalar = tuple(array.shape[-2:]) == self.coefficient_shape
        if scalar:
            leading_shape = tuple(array.shape[:-2])
            fields = array.reshape((prod(leading_shape), *self.coefficient_shape))
        elif array.ndim >= 3 and tuple(array.shape[-3:-1]) == self.coefficient_shape:
            leading_shape = tuple(array.shape[:-3])
            channels = array.shape[-1]
            fields = jnp.moveaxis(array, -1, -3).reshape(
                (prod(leading_shape) * channels, *self.coefficient_shape)
            )
        else:
            raise ValueError(
                "Spherical synthesis expects (..., bandlimit, 2*bandlimit-1) or "
                "(..., bandlimit, 2*bandlimit-1, channels)."
            )
        values = jax.vmap(self._inverse_field)(fields)
        if scalar:
            return values.reshape(leading_shape + self.sample_shape)
        result = values.reshape(leading_shape + (channels, *self.sample_shape))
        return jnp.moveaxis(result, -3, -1)


register_artifact_value(
    "phydrax.spectral.internal:PriceMcEwenInteriorTables",
    _PriceMcEwenInteriorTables,
)
# S2FFT artifacts carry a different set of recurrence tables.
register_artifact_value(
    "phydrax.spectral.internal:PriceMcEwenSphericalExecution",
    _RecursiveSphericalExecution,
)
register_artifact_value(
    "phydrax.spectral.internal:PrecomputedSphericalExecution",
    _PrecomputedSphericalExecution,
)


register_artifact_value(
    "phydrax.spectral:SphericalHarmonicPlan",
    SphericalHarmonicPlan,
)


__all__ = [
    "SphericalExecution",
    "SphericalHarmonicPlan",
    "SphericalSampling",
]
