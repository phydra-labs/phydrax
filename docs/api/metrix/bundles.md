# Vector-bundle and gauge connections

`VectorBundleConnection` represents local connection coefficients on a
fixed-rank trivialized real or complex vector bundle. Fiber and base dimensions
are static; topology and global transition cocycles remain atlas-level concerns.

::: phydrax.metrix.VectorBundleConnection

::: phydrax.metrix.bundle_covariant_derivative

::: phydrax.metrix.bundle_curvature

::: phydrax.metrix.gauge_transform_connection

::: phydrax.metrix.gauge_curvature_residual

The gauge convention is `A' = G⁻¹ A G + G⁻¹ dG`, corresponding to sections
transforming by `G⁻¹`. The curvature residual checks `F' = G⁻¹ F G` without
repairing either connection.

## Connection Laplacian, metric compatibility, and parallel transport

`bundle_connection_laplacian` uses the positive-semidefinite geometric
convention `Δ_∇ s = ∇*∇ s = −g^{ij} (∇_i ∇_j s − Γ^k_{ij} ∇_k s)`. On a trivial
rank-1 bundle with zero connection it agrees with `phydrax.metrix.hodge_laplacian`
on 0-forms and has the opposite sign to negative-semidefinite
`phydrax.metrix.laplace_beltrami`, matching the bundle heat semigroup
`exp(-t Δ_∇)`.

`bundle_metric_compatibility_residual` evaluates pointwise `max |∇_i h_{ab}|`
against a fiber metric `h`. `bundle_parallel_transport_rhs` and
`integrate_bundle_parallel_transport` evaluate and integrate parallel transport
`ds/dt = -A(x(t)) v(t) s(t)` along a curve using `"midpoint_magnus"` (default)
or `"rk4"` selected by `BundleParallelTransportMethod`, returning a
`BundleParallelTransportResult`.

::: phydrax.metrix.BundleParallelTransportMethod

::: phydrax.metrix.BundleParallelTransportResult

::: phydrax.metrix.bundle_connection_laplacian

::: phydrax.metrix.bundle_metric_compatibility_residual

::: phydrax.metrix.bundle_parallel_transport_rhs

::: phydrax.metrix.integrate_bundle_parallel_transport

## Metric cochain assembly

`phydrax.exterior.metric_dual_hodges(bridge, metric, /, *, dual)` pairs
explicit primal/dual cell parameterizations and integrates their Riemannian
measures. Dual[k] has dimension n−k and count equal to primal degree k.
A dual-cell policy is never inferred from mesh shape; the result is a tuple of
metric-only diagonal Hodges, not another metric-assembly carrier.

::: phydrax.exterior.metric_dual_hodges
