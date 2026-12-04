# Causal finance, sequential testing, and anti-overfitting validation

Phydrax separates statistical estimation (`PhysicalLaw`), risk-neutral pricing (`PricingLaw`), and imposed stress scenarios (`StressLaw`) across causal inference, anytime-valid monitoring, adaptive conformal risk, and differentially private reusable holdouts.

## Causal market-impact deconfounding and counterfactual stress

- **Impact deconfounding (`phydrax.finance.execution`)**: `estimate_impact_aipw`, `estimate_impact_tmle`, `estimate_impact_msm`, `estimate_impact_iv`, and `evaluate_off_policy_execution` compose `phydrax.causal` to separate endogenous drift confounding from genuine child-slice execution impact, paired with overlap and `e_value` sensitivity certificates under `PhysicalLaw`.
- **Temporal causal discovery & transportability (`phydrax.finance.econometrics`)**: `discover_financial_causal_graph` wraps conservative FCI, PC-stable, and GES with nonlinear `KernelConditionalIndependenceTest` and strict temporal-precedence background knowledge forbidding future-to-past orientations. `falsify_causal_factor_graph`, `evaluate_regime_transportability`, and `estimate_competing_risks_survival` (Aalen–Johansen) complete the structural toolkit.
- **Identifiability-gated counterfactual stress (`phydrax.finance.risk`)**: `evaluate_counterfactual_stress` requires a `StressLaw`. A finite observational model can evaluate a supported, identified atomic effect (including front-door adjustment) without treating its factorization as causal. Pathwise stress requires matching structural mechanisms and no bidirected confounding. Non-identifiable queries produce no PnL numbers and return a `HedgeWitness` when available.

## Anytime-valid sequential monitoring and conformal coverage

- **Test martingales & e-processes (`phydrax.finance.econometrics`)**: `evaluate_e_process_path`, `update_e_process`, `anytime_confidence_sequence`, `kelly_dual_betting_fraction`, and `audit_financial_martingale` provide Ville-inequality Type-I error control under arbitrary optional stopping, exposing the exact duality between optimal e-process betting fractions and finite-sample Kelly log-wealth growth.
- **Adaptive conformal risk (`phydrax.finance.risk`)**: `calibrate_financial_conformal` and `update_adaptive_conformal` (online Gibbs–Candès ACI) equip pricing surrogates, volatility surfaces, and VaR/ES envelopes with distribution-free coverage diagnostics.

## Anti-overfitting validation and reusable holdout accounting

- **Unified walk-forward & CPCV (`phydrax.finance.econometrics`)**: Timestamp-purged and index-based walk-forward, nested backtests, Combinatorial Purged Cross-Validation (`prepare_cpcv`, `evaluate_cpcv`), `probability_of_backtest_overfitting` (PBO), `deflated_sharpe_ratio` (DSR), `white_reality_check`, `hansen_spa_test`, `model_confidence_set`, and `audit_causal_clock_trace` all live canonically in `phydrax.finance.econometrics`.
- **Research-only reusable holdout (`phydrax.finance.qualification`)**: `create_reusable_holdout` and `query_reusable_holdout` use PLD or RDP accounting for a noisy comparison and a potential noisy mean on every admitted query. For add/remove adjacency, set `minimum_holdout_size` to a public lower bound, not a private row count. Each row must represent one privacy unit.

  The trusted owner supplies a pure JAX evaluator that maps one row and public parameters to one scalar. Sealed scores are always clipped; non-finite values become the lower bound. This does not sandbox arbitrary callbacks or account for exceptions, side effects, or any other access to private data. External scores and the training score must be public or derived from earlier accounted outputs; this API does not privatize their source.

  Keep the ledger, raw data, and keys private and do not encode private values in scope metadata. Use fresh keys and persist a single current ledger head; replaying, forking, or resealing does not preserve the budget cap. The mechanism and certificates are for synthetic research only, not public release.
