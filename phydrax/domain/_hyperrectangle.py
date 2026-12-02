#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from collections.abc import Callable, Sequence
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from .._doc import DOC_KEY0
from .._dtype_names import real_precision_dtype_name
from .._sampling import host_design_factory, seed_from_key
from ..discretization._axis import broadcasted_grid
from ..geometry._sampling import RejectionSamplingPlan, require_complete, SamplingResult
from ..typing import AnyShape, Bool, Float, PRNGKey, Scalar
from ._base import (
    _PointDim,
    _SpatialDim,
    AbstractGeometry,
    EnforcementGateMethod,
    GeometryTransitionKind,
)
from ._design_sampling import DesignSupport, sample_design
from ._structure import _validate_label


def _coordinate_dtype(dtype: DTypeLike, /) -> str:
    """Resolve one explicit real coordinate dtype admitted by geometry precision."""
    # Deferred: the geometry precision owner imports native predicate support.
    from .._geometry_precision import _SUPPORTED_GEOMETRY_DTYPES

    name = real_precision_dtype_name(dtype)
    if name not in _SUPPORTED_GEOMETRY_DTYPES:
        raise ValueError(
            f"HyperRectangle coordinates support float32 or float64, got {name!r}."
        )
    return name


class HyperRectangle(AbstractGeometry):
    r"""Axis-aligned hyperrectangle in R^d.

    Represents the set

    ```text
    Omega = {x in R^d : lower_i <= x_i <= upper_i for every i}
    ```

    This is the natural geometry for vector-valued feature spaces, parameter boxes,
    and tabular supervised learning problems where each row is one point in R^d.

    `dtype` selects the real coordinate dtype (`float32` or `float64`, under the
    active JAX canonicalization) of the bounds and of every coordinate the box
    returns: points, normals, gates and measures. Host sampling designs are
    prepared in float64 and rounded once to that dtype. `None` keeps float64.
    """

    lower: Array
    upper: Array
    _label: str

    def __init__(
        self,
        lower: ArrayLike,
        upper: ArrayLike,
        *,
        label: str = "x",
        dtype: DTypeLike | None = None,
    ) -> None:
        coordinate = jnp.float64 if dtype is None else _coordinate_dtype(dtype)
        lower_arr = jnp.asarray(lower, dtype=coordinate)
        upper_arr = jnp.asarray(upper, dtype=coordinate)
        if lower_arr.ndim != 1 or upper_arr.ndim != 1:
            raise ValueError("HyperRectangle lower/upper must be one-dimensional.")
        if lower_arr.shape != upper_arr.shape:
            raise ValueError(
                "HyperRectangle lower and upper must have matching shapes; "
                f"got {lower_arr.shape} and {upper_arr.shape}."
            )
        if lower_arr.shape[0] <= 0:
            raise ValueError("HyperRectangle dimension must be positive.")
        if bool(jnp.any(~jnp.isfinite(lower_arr) | ~jnp.isfinite(upper_arr))):
            raise ValueError("HyperRectangle bounds must be finite.")
        if bool(jnp.any(upper_arr <= lower_arr)):
            raise ValueError("HyperRectangle requires upper > lower in every dimension.")

        _validate_label(label)

        self.lower = lower_arr
        self.upper = upper_arr
        self._label = str(label)

    @property
    def label(self) -> str:
        return self._label

    @property
    def adf(self) -> Callable[[Array], Array]:  # ty: ignore[incompatible-property-override]
        return self._adf

    @property
    def _enforcement_gate_builder(
        self,
    ) -> Callable[..., Callable[[Array], Array]]:
        return self._make_enforcement_gate

    def _make_enforcement_gate(
        self,
        *,
        method: EnforcementGateMethod = "auto",
        saturation_fraction: float = 0.5,
        linear_fraction: float = 0.5,
    ) -> Callable[[Array], Array]:
        """Build the analytic dimensionless product gate for a box."""
        widths = self.upper - self.lower

        def gate(points: Array) -> Array:
            pts, single = self._points_2d(points)
            axis_gates = 4.0 * (pts - self.lower) * (self.upper - pts) / (widths * widths)
            values = jnp.prod(axis_gates, axis=-1)
            return values[0] if single else values

        return jax.jit(gate)

    @property
    def spatial_dim(self) -> int:
        return self.lower.shape[0]

    @property
    def interior_transition_kind(self) -> GeometryTransitionKind:
        return "box_reflection"

    @property
    def bounds(self) -> Float[Literal[2], _SpatialDim]:
        return jnp.stack((self.lower, self.upper), axis=0)

    def coordinate_face_bounds(self) -> tuple[Array, Array]:
        return self.lower, self.upper

    @property
    def volume(self) -> Array:
        return jnp.prod(self.upper - self.lower)

    @property
    def boundary_measure_value(self) -> Array:
        widths = self.upper - self.lower
        if widths.shape[0] == 1:
            return jnp.asarray(2.0, dtype=self.lower.dtype)
        face_measures = self.volume / widths
        return 2.0 * jnp.sum(face_measures)

    def _same_factor_support(self, other: object, /) -> bool:
        if not isinstance(other, HyperRectangle):
            return False
        if self.spatial_dim != other.spatial_dim:
            return False
        self._require_concrete_support(
            other, self.lower, self.upper, other.lower, other.upper
        )
        return np.array_equal(self.lower, other.lower) and np.array_equal(
            self.upper, other.upper
        )

    def _points_2d(self, points: ArrayLike, /) -> tuple[Array, bool]:
        pts = jnp.asarray(points, dtype=self.lower.dtype)
        dim = int(self.spatial_dim)

        if pts.ndim == 0:
            if dim != 1:
                raise ValueError(f"Expected points with trailing dimension {dim}.")
            return pts.reshape((1, 1)), True

        if pts.ndim == 1:
            if dim == 1:
                return pts.reshape((-1, 1)), pts.shape[0] == 1
            if pts.shape[0] != dim:
                raise ValueError(f"Expected point with shape ({dim},), got {pts.shape}.")
            return pts.reshape((1, dim)), True

        if pts.ndim == 2 and pts.shape[1] == dim:
            return pts, False

        raise ValueError(
            f"Expected points with shape ({dim},) or (N, {dim}), got {pts.shape}."
        )

    def sample_interior_result(
        self,
        num_points: int,
        *,
        sampler: str = "latin_hypercube",
        where: Callable[[Array], ArrayLike] | None = None,
        key: PRNGKey = DOC_KEY0,
        plan: RejectionSamplingPlan | None = None,
    ) -> SamplingResult:
        return sample_design(
            self.lower,
            self.upper,
            num_points,
            DesignSupport.INTERIOR,
            sampler=sampler,
            where=where,
            key=key,
            plan=plan,
        )

    def sample_interior(
        self,
        num_points: int,
        *,
        sampler: str = "latin_hypercube",
        where: Callable[[Array], ArrayLike] | None = None,
        key: PRNGKey = DOC_KEY0,
        plan: RejectionSamplingPlan | None = None,
    ) -> Array:
        result = self.sample_interior_result(
            num_points, sampler=sampler, where=where, key=key, plan=plan
        )
        return require_complete(result, context="sample_interior")

    def sample_boundary_result(
        self,
        num_points: int,
        *,
        sampler: str = "latin_hypercube",
        where: Callable[[Array], ArrayLike] | None = None,
        key: PRNGKey = DOC_KEY0,
        plan: RejectionSamplingPlan | None = None,
    ) -> SamplingResult:
        return sample_design(
            self.lower,
            self.upper,
            num_points,
            DesignSupport.FACES,
            sampler=sampler,
            where=where,
            key=key,
            plan=plan,
        )

    def sample_boundary(
        self,
        num_points: int,
        *,
        sampler: str = "latin_hypercube",
        where: Callable[[Array], ArrayLike] | None = None,
        key: PRNGKey = DOC_KEY0,
        plan: RejectionSamplingPlan | None = None,
    ) -> Array:
        result = self.sample_boundary_result(
            num_points, sampler=sampler, where=where, key=key, plan=plan
        )
        return require_complete(result, context="sample_boundary")

    def _sample_interior_separable(
        self,
        num_points: int | Sequence[int],
        *,
        sampler: str = "latin_hypercube",
        where: Callable | None = None,
        key: PRNGKey = DOC_KEY0,
    ) -> tuple[tuple[Array, ...], Bool[AnyShape]]:
        dim = int(self.spatial_dim)
        if isinstance(num_points, int):
            counts = (int(num_points),) * dim
        else:
            counts = tuple(num_points)
            if len(counts) != dim:
                raise ValueError(
                    f"HyperRectangle separable sampling expects {dim} counts, got {len(counts)}."
                )

        lower = np.asarray(self.lower, dtype=np.float64)
        upper = np.asarray(self.upper, dtype=np.float64)
        coordinate = np.dtype(self.lower.dtype)

        def _sample_axes_host(
            counts: tuple[int, ...], sampler: str, key: ArrayLike
        ) -> tuple[np.ndarray, ...]:
            rng = np.random.default_rng(seed_from_key(key))
            axes = []
            for i, n in enumerate(counts):
                sampler_fn = host_design_factory(sampler, dimension=1, seed=rng)
                unit = sampler_fn(int(n)).reshape((int(n),))
                axes.append(lower[i] + unit * (upper[i] - lower[i]))
            return tuple(np.asarray(axis, dtype=coordinate) for axis in axes)

        result_shape = tuple(jax.ShapeDtypeStruct((int(n),), coordinate) for n in counts)
        coords = eqx.filter_pure_callback(
            _sample_axes_host,
            counts,
            sampler,
            key,
            result_shape_dtypes=result_shape,
        )
        coords = tuple(jnp.asarray(c, dtype=coordinate) for c in coords)

        if where is None:
            mask = jnp.ones(tuple(counts), dtype=jnp.bool_)
        else:
            grid = broadcasted_grid(coords)
            pts = grid.reshape((-1, dim))
            mask = jax.vmap(where)(pts).reshape(tuple(counts))
            mask = jnp.asarray(mask, dtype=jnp.bool_)

        return coords, mask

    def _contains(self, points: Array) -> Bool[_PointDim]:
        pts, _ = self._points_2d(points)
        return jnp.all((pts >= self.lower) & (pts <= self.upper), axis=-1)

    def _on_boundary(self, points: Array) -> Bool[_PointDim]:
        pts, _ = self._points_2d(points)
        inside = self._contains(pts)
        lower_face = jnp.isclose(pts, self.lower)
        upper_face = jnp.isclose(pts, self.upper)
        return inside & jnp.any(lower_face | upper_face, axis=-1)

    def _boundary_normals(self, points: Array) -> Float[_PointDim, _SpatialDim]:
        pts, _ = self._points_2d(points)
        lower_face = jnp.isclose(pts, self.lower)
        upper_face = jnp.isclose(pts, self.upper)
        coordinate = self.lower.dtype
        raw = upper_face.astype(coordinate) - lower_face.astype(coordinate)
        raw_norm = jnp.linalg.norm(raw, axis=-1, keepdims=True)

        dist_lower = jnp.abs(pts - self.lower)
        dist_upper = jnp.abs(pts - self.upper)
        face_dist = jnp.concatenate((dist_lower, dist_upper), axis=-1)
        nearest = jnp.argmin(face_dist, axis=-1)
        dim = int(self.spatial_dim)
        nearest_axis = nearest % dim
        nearest_sign = jnp.where(
            nearest < dim, jnp.asarray(-1.0, coordinate), jnp.asarray(1.0, coordinate)
        )
        fallback = (
            jax.nn.one_hot(nearest_axis, dim, dtype=coordinate) * nearest_sign[:, None]
        )

        eps = jnp.finfo(coordinate).eps
        safe_raw = raw / jnp.maximum(raw_norm, eps)
        normals = jnp.where(raw_norm > 0.0, safe_raw, fallback)
        norm = jnp.linalg.norm(normals, axis=-1, keepdims=True)
        return normals / jnp.maximum(norm, eps)

    def _adf(self, points: Array) -> Array:
        pts, single = self._points_2d(points)
        center = 0.5 * (self.lower + self.upper)
        half_width = 0.5 * (self.upper - self.lower)
        q = jnp.abs(pts - center) - half_width
        outside = jnp.linalg.norm(jnp.maximum(q, 0.0), axis=-1)
        inside = jnp.minimum(jnp.max(q, axis=-1), 0.0)
        sdf = outside + inside
        return sdf[0] if single else sdf

    def estimate_boundary_subset_measure(
        self,
        where: Callable[[Array], Bool[Scalar]],
        *,
        num_samples: int = 4096,
        key: PRNGKey = DOC_KEY0,
    ) -> Array:
        pts = self.sample_boundary(int(num_samples), key=key)
        mask = jax.vmap(where)(pts)
        return (
            jnp.mean(jnp.asarray(mask, dtype=self.lower.dtype))
            * self.boundary_measure_value
        )


__all__ = ["HyperRectangle"]
