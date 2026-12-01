# Intrinsic endpoint geometry

`AbstractGeodesicManifold` is an optional strengthening of the optimization
manifold contract. It distinguishes exact exponential, logarithm, and squared
geodesic distance from a generic retraction.

Ordered endpoint divergences and dual-affine translations are separate from exact
Riemannian endpoint operations. See
[Hessian and Legendre information geometry](information_geometry.md).

::: phydrax.metrix.AbstractGeodesicManifold

Exact endpoint operations are supplied for Euclidean, sphere, Poincaré-ball,
hyperboloid, signed-curvature stereographic, Fisher–Rao simplex, affine-invariant
SPD, complex-projective, unitary, special-unitary, and affine-invariant HPD
geometry. Logarithms remain local at cut loci and matrix logarithm branch
boundaries.

::: phydrax.metrix.GeometryPrecisionPolicy

`GeometryPrecisionPolicy` separates stored coordinates, local geometric compute,
reductions, certification decisions, and returned values. Flow-matching event
metrics, segmented cochain metrics, fixed RK4 coordinate geodesics, Fréchet
statistics, metric validation, and exponential-family information geometry accept
this policy. Reductions cast operands before summation; casting a completed
low-precision scalar is never reported as widened accumulation. Result-bearing
services retain effective precision evidence. `predicate_mode`
(`phydrax.geometry.PredicateMode`, default `EXACT`) selects how geometric sign
decisions such as orientation and side-of-plane tests are certified; it is part
of `policy_id`.

## Fit signed curvature in fixed chart coordinates

`StereographicSpaceForm(dimension, curvature=K)` uses the metric
$g_K(x)=I/(1+K\|x\|^2/4)^2$. The metric at the origin is the identity for
every curvature, so the coordinate scale does not change in a fit. Keep the
chart coordinates fixed and pass `K` as a scalar JAX array to differentiate or
compile across negative, zero, and positive curvature:

```python
import jax
import jax.numpy as jnp
import phydrax as phx

origin = jnp.asarray([[0.0, 0.0]])
points = jnp.asarray([[0.4, 0.0], [1.0, 0.0]])
root_curvature = jnp.sqrt(0.75)
radii = jnp.linalg.norm(points, axis=-1)
observed_squared_distances = (
    2 * jnp.arctan(root_curvature * radii / 2) / root_curvature
) ** 2

def loss(curvature):
    geometry = phx.metrix.StereographicSpaceForm(2, curvature=curvature)
    cost = phx.transport.IntrinsicSquaredDistanceCost(geometry)
    residual = cost.matrix(origin, points)[0] - observed_squared_distances
    return jnp.sum(residual**2)

value_and_gradient = jax.jit(jax.value_and_grad(loss))
```

See `examples/intrinsic_curvature_fit.py` for a bounded nonlinear solve using
an independent radial observation. Curvature recovery here assumes known chart
coordinates and a fixed scale; it does not establish identifiability with a
freely rescaled embedding. For a unit radial displacement, the distance and its
first two curvature derivatives at flatness are $1$, $-1/12$, and $1/40$.

For $K<0$, points must lie inside the open ball of radius $2/\sqrt{-K}$.
For $K>0$, the chart omits one spherical pole. The exponential rejects a path
that encounters that pole, even if its endpoint would be finite. Distance
means distance in the space form, including a finite spherical antipodal
distance; it is not differentiable at the antipode. Logarithm and parallel
transport reject nonunique antipodal arcs and arcs that exit the chart.
With one coordinate the model is a meridian of the same space form, so
positive-curvature distance is still measured on the complete circle, not
as path length confined to that meridian's punctured chart.
Operations also reject inputs whose domain membership or path cannot be
resolved in the working dtype. Squared distance, unlike distance, is smooth
at coincident points.

## Coordinate metric integration

::: phydrax.metrix.MetricGeodesicResult

::: phydrax.metrix.integrate_metric_geodesic

The numerical service performs fixed-step RK4 integration of the existing
coordinate geodesic equations. It is a forward endpoint service, not a claim of
a globally minimizing logarithm.

## Intrinsic statistics

::: phydrax.metrix.frechet_objective

::: phydrax.metrix.frechet_mean

::: phydrax.metrix.FrechetMeanResult

The fixed Karcher iteration assumes all samples remain inside one convex normal
region.

## Consumers

`IntrinsicSquaredDistanceCost` plugs exact manifold distance into finite
transport. Its structural cost ID does not change when curvature changes.
Prepared Sinkhorn references also bind the cached target self-solve to the
geometry's numerical leaves; prepare a new reference after changing them.
`RiemannianFlowMatchingMetric` evaluates velocity error with a pointwise
coordinate metric. A generic radial geodesic kernel is deliberately not
provided because positive definiteness is manifold- and profile-specific.
