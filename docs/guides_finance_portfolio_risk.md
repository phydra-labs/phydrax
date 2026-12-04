# Finance portfolio and risk

## Portfolio definition and compilation

`PortfolioLedger` and `portfolio_ledger_snapshot` own holdings, cash, lots, and trade history. A `PortfolioProblem` combines a `ForecastLaw`, `PortfolioScaling`, one public objective, and `PortfolioConstraints`. Objectives include `MeanVarianceObjective`, `CVaRObjective`, `EVaRObjective`, `SpectralRiskObjective`, `TrackingErrorObjective`, `DrawdownRiskObjective`, `FiniteScenarioKellyObjective`, `BlackLittermanObjective`, and `KLDivergenceRobustObjective`. Robust second-order and scenario-tree structure is explicit through `RobustSOCConstraint` and `ScenarioTree`.

`compile_portfolio_problem` lowers that definition to a native canonical program and returns `PortfolioCompiled` plus a deterministic `PortfolioPlan`. A native optimizer solves that program; `decode_portfolio_decision` independently checks finite shape and feasibility before producing `PortfolioDecision`. `portfolio_result_from_native` binds the decision and `PortfolioOptimizerCertificate` into `PortfolioResult`. `refresh_portfolio_compilation` accepts numerical refreshes only when structure is unchanged.

Lot, cardinality, and fixed-fee programs select an explicit mixed-integer
method. `NativeMixedIntegerBranchAndBound` is the independently audited
baseline. Linear-objective conic portfolios with finite bounds may instead use
`ConicOuterApproximation`; every dual-cone cut and returned portfolio primal is
audited in original canonical coordinates. Optional SCIP MILP results retain
provider-reported globality separately from the portfolio's independent primal
replay.

`PowerImpactTerm` (exact `PowerCone` concave impact) and `WassersteinDROObjective` compose directly with `compile_portfolio_problem(..., lowering="sparse")` and `solve_portfolio_problem`. End-to-end decision-focused gradients are available through `DifferentiablePortfolioLayer`, while discrete top-$k$ cardinality, capacitated lot assignment, and rebalancing flows compose `phydrax.combinatorial`.

Realized performance is not an optimizer echo. `replay_self_financing` is pure-JAX (`jax.jit`/`jax.grad`) and uses `PortfolioReplayMarket` and `ReplayCostInputs` to return a separate `RealizedPortfolioResult`.

## Risk measures, conformal coverage, counterfactual stress, and rare events

Historical and Gaussian VaR/ES are explicit functions (`historical_var_es`, `gaussian_var_es`, `value_at_risk`, `expected_shortfall`). `cvar_atoms`, `entropic_value_at_risk`, `spectral_risk`, `drawdown_risk`, and `kelly_risk` are pure-JAX differentiable and retain their distinct definitions and assumptions.

Scenario work starts from a `FinancialScenarioSet` that owns the complete `FinancialLaw`, not detached law and factor-layout identifiers. `evaluate_scenarios`, `reweight_scenarios`, `entropy_tilt_scenarios`, `reduce_scenarios`, `reduce_scenarios_wasserstein`, `tilt_scenarios_maxent`, and `sample_conditional_scenarios` return new evidence-bearing records while preserving that exact law. A stress law is not silently treated as P or Q. `evaluate_counterfactual_stress` requires a `StressLaw` and refuses non-identifiable graphs with an explicit `HedgeWitness`. `calibrate_financial_conformal` and `update_adaptive_conformal` provide distribution-free and online adaptive coverage, while `sample_financial_rare_events` adapts `phydrax.stochastic.path_sampling` (`TPS`, `TIS`, `RETIS`) and committor analysis for candidate rare-event risk studies. `market_factor_risk`, `explain_factor_pnl`, `explain_pnl`, `brinson_attribution`, and `stress_test` separate exposure, realized P&L explanation, attribution, and stress results.

Chronological walk-forward splits, Combinatorial Purged Cross-Validation (CPCV), PBO, DSR, Hansen SPA, White Reality Check, Model Confidence Sets, and nested backtests live canonically in `phydrax.finance.econometrics` (`walk_forward_splits`, `evaluate_index_walk_forward`, `evaluate_walk_forward`, `evaluate_nested_backtest`, `prepare_cpcv`, `evaluate_cpcv`). Backtests do not establish future performance, data rights, or a compliant production process. Qualification covers only the exact `portfolio_support` tuple and measured scale.
