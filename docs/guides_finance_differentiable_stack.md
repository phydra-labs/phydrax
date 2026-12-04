# Differentiable quantitative modeling and sparse portfolio stack

Phydrax composes pure-JAX representation adapters, sparse conic/QP portfolio solvers, implicit KKT differentiation, and differentiable combinatorial layers without introducing opaque wrappers or breaking `PhysicalLaw` / `PricingLaw` separation.

## Pure-JAX differentiable representation adapters (`phydrax.finance.econometrics`)

- `StreamingSignatureEncoder`: online causal path-signature features via `SignatureRecurrentCell` and `run_recurrent` with exact chunked carry semantics.
- `CrossSectionalRankTransform`: differentiable cross-sectional rank and top-$k$ operators via `phydrax.transport` PAV and Sinkhorn ordering primitives.
- `DifferentiableTreeAdapter` / `fit_differentiable_tree`: end-to-end differentiable soft gradient-boosted trees (`SoftGradientBoostedTrees`) with explicit `harden()` conversion.
- `IrregularSSMForecastAdapter`: continuous-time irregular-timestamp state-space forecasting via `SelectiveStateSpaceMixer` with mathematically identical serial (`"recurrent"`) and parallel (`"associative"`) evaluation.

## Sparse conic portfolio optimization and decision-focused differentiation (`phydrax.finance.portfolio`)

- **Sparse lowering & non-smooth impact**: `compile_portfolio_problem(..., lowering="sparse")` lowers multi-factor covariance, box/sector constraints, `PowerImpactTerm` (exact `PowerCone` for concave 3/2 square-root market impact), and `WassersteinDROObjective` directly onto sparse `ConicProgram` operators (`ClarabelInteriorPoint`, `NativeHomogeneousConic`, or optional GPU `MPAX`).
- **Implicit KKT portfolio layers**: `DifferentiablePortfolioLayer` composes `prepare_qp_sensitivity` and `prepare_conic_sensitivity` (including matrix-free sparse KKT sensitivity and `ConicActiveSetEvidence`) so end-to-end decision-focused losses propagate gradients through active portfolio constraints directly into upstream forecasts and risk parameters.
- **Combinatorial selection & flows**: `solve_cardinality_selection`, `solve_capacitated_allocation`, `solve_rebalance_flow`, and their differentiable counterparts (`BlackboxInterpolation` / Perturbed-Optimizer / I-MLE) compose `phydrax.combinatorial` directly.
