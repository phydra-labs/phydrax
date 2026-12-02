#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from collections.abc import Callable, Sequence
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._doc import DOC_KEY0
from ...geometry._sampling import RejectionSamplingPlan, require_complete, SamplingResult
from ...typing import AnyShape, Bool, Float, PRNGKey, Scalar
from .._base import _PointDim, EnforcementGateMethod
from .._design_sampling import DesignSupport, sample_design
from ._base import _AbstractGeometry1D


class Interval1d(_AbstractGeometry1D):
    r"""A 1D closed interval geometry.

    Represents the domain

    $$
    \Omega = [a,b]\subset\mathbb{R},
    $$

    with boundary $\partial\Omega = \{a,b\}$ and outward normal $n(a)=-1$, $n(b)=+1$.

    Sampling supports both:
    - `sample_interior`: draws points in $[a,b]$ (optionally filtered by a predicate);
    - `sample_boundary`: draws from the discrete boundary set $\{a,b\}$.
    """

    start: Array
    end: Array
    _label: str

    def __init__(
        self,
        start: ArrayLike,
        end: ArrayLike,
        *,
        label: str = "x",
    ) -> None:
        start_arr = jnp.asarray(start, dtype=jnp.float64).reshape(())
        end_arr = jnp.asarray(end, dtype=jnp.float64).reshape(())
        if not bool(jnp.isfinite(start_arr) & jnp.isfinite(end_arr)):
            raise ValueError("Interval1d bounds must be finite.")
        if bool(start_arr >= end_arr):
            raise ValueError("`start` must be less than `end`.")
        if not isinstance(label, str) or not label:
            raise ValueError("Interval1d label must be a non-empty string.")

        self.start = start_arr
        self.end = end_arr
        self._label = label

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
        """Build the interval's fixed analytic dimensionless gate.

        The interval has an exact smooth gate, so mesh-specific method and profile
        controls do not alter it.
        """
        del method, saturation_fraction, linear_fraction

        def gate(points: Array) -> Array:
            return -4.0 * self.adf(points) / self.length

        return jax.jit(gate)

    @property
    def length(self) -> Array:
        r"""Return the interval length $b-a$."""
        return self.end - self.start

    @property
    def bounds(self) -> Float[Literal[2], Literal[1]]:
        return jnp.array([[self.start], [self.end]], dtype=jnp.float64)

    def coordinate_face_bounds(self) -> tuple[Array, Array]:
        return self.start.reshape((1,)), self.end.reshape((1,))

    def _same_factor_support(self, other: object, /) -> bool:
        if not isinstance(other, Interval1d):
            return False
        self._require_concrete_support(
            other, self.start, self.end, other.start, other.end
        )
        return np.array_equal(self.start, other.start) and np.array_equal(
            self.end, other.end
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
            self.start[None],
            self.end[None],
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

    def _sample_interior_separable(
        self,
        num_points: int | Sequence[int],
        *,
        sampler: str = "latin_hypercube",
        where: Callable | None = None,
        key: PRNGKey = DOC_KEY0,
    ) -> tuple[tuple[Array, ...], Bool[AnyShape]]:
        if isinstance(num_points, int):
            num_points_ = num_points
        else:
            num_points_seq = tuple(num_points)
            if len(num_points_seq) != 1:
                raise ValueError(
                    "1D separable sampling expects a single num_points entry."
                )
            num_points_ = int(num_points_seq[0])

        sampled_points = self.sample_interior(
            num_points_,
            sampler=sampler,
            where=where,
            key=key,
        )

        mask = jnp.ones(sampled_points.shape[0], dtype=jnp.bool_)

        return (sampled_points,), mask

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
            self.start[None],
            self.end[None],
            num_points,
            DesignSupport.ENDPOINTS,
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

    def _contains(self, points: Array) -> Bool[_PointDim]:
        pts = jnp.asarray(points, dtype=jnp.float64)
        a = self.start
        b = self.end
        pts_ = pts[:, 0] if (pts.ndim == 2 and pts.shape[1] == 1) else jnp.squeeze(pts)
        inside = (pts_ >= a) & (pts_ <= b)
        on_boundary = jnp.isclose(pts_, a) | jnp.isclose(pts_, b)
        return inside | on_boundary

    def _on_boundary(self, points: Array) -> Bool[_PointDim]:
        pts = jnp.asarray(points, dtype=jnp.float64)
        a = self.start
        b = self.end
        pts_ = pts[:, 0] if (pts.ndim == 2 and pts.shape[1] == 1) else jnp.squeeze(pts)
        return jnp.isclose(pts_, a) | jnp.isclose(pts_, b)

    def _boundary_normals(self, points: Array) -> Float[_PointDim, Literal[1]]:
        pts = jnp.asarray(points, dtype=jnp.float64)
        a = self.start
        b = self.end
        midpoint = 0.5 * (a + b)
        if pts.ndim == 1:
            pts = jnp.expand_dims(pts, axis=-1)
        return jnp.where(pts < midpoint, -jnp.ones_like(pts), jnp.ones_like(pts))

    def _adf(self, points: Array) -> Array:
        """Smooth signed boundary-defining field for ``[start, end]``.

        The field is negative inside, zero at both endpoints, and positive outside,
        with outward unit derivative at the endpoints. It is not the exact distance:
        its parabolic interior deliberately remains differentiable at the midpoint.
        """
        x = jnp.asarray(points, dtype=jnp.float64)
        a = self.start
        b = self.end

        # Coerce to 1D for computation
        if x.ndim == 2 and x.shape[1] == 1:
            x1 = x[:, 0]
        else:
            x1 = jnp.squeeze(x)

        # Inside: parabolic surrogate with unit slope at endpoints
        # s(x) = ((x-a)*(x-b)) / (b-a)
        #  - negative for x in (a,b)
        #  - s(a) = s(b) = 0
        #  - s'(a) = -1, s'(b) = 1
        L = b - a

        return ((x1 - a) * (x1 - b)) / L

    def estimate_boundary_subset_measure(
        self,
        where: Callable[[Array], Bool[Scalar]],
        *,
        num_samples: int = 4096,
        key: PRNGKey = DOC_KEY0,
    ) -> Array:
        """Estimate subset measure of the 1D boundary endpoints.

        For a 1D interval, the boundary measure is counting measure on {start, end}.
        This method returns 0, 1, or 2 depending on which endpoints satisfy `where`.
        """
        del num_samples, key
        pts = jnp.stack([jnp.atleast_1d(self.start), jnp.atleast_1d(self.end)], axis=0)
        mask = jax.vmap(where)(pts)
        return jnp.sum(mask.astype("float64"))
