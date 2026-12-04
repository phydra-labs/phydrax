# Financial econometrics

Econometric routes estimate historical P-law behavior. They require an explicit `PhysicalLaw`; they do not infer a `PricingLaw` from historical fit.

## Point-in-time data first

`PointInTimePanelDefinition` and `MarketEventStreamDefinition` define host-side data semantics. `resolve_point_in_time_panel`, `prepare_point_in_time_panel`, and `prepare_market_event_stream` preserve availability clocks, masks, and lineage. `replay_market_data` checks the selected vintages. `ReturnDefinition`, `compute_returns`, `apply_corporate_actions`, and `compute_realized_measures` keep return convention, corporate-action treatment, and realized-measure definition explicit.

Feature/label construction uses `FeatureDefinition`, `LabelDefinition`, `FeatureLabelContract`, and `prepare_feature_labels`. `DecisionClock` and aggregation records prevent future information from entering a feature. `replay_feature_labels` is independent evidence against accidental look-ahead.

## Estimator families

- `fit_arima`, `fit_var`, `test_cointegration`, and `fit_vecm` cover linear time-series definitions and return typed fits; forecasting uses `forecast_arima` or `forecast_var`.
- `fit_garch`, `fit_gjr_garch`, `fit_egarch`, `fit_har`, `fit_stochastic_volatility`, `fit_sing_stochastic_dynamics`, `fit_nonlinear_stochastic_volatility`, `fit_baum_welch_regime_model`, `run_imm_regime_filter`, `fit_amortized_financial_filter`, and `fit_state_space_gp_curve` cover explicitly named volatility, continuous-time SDE, and switching latent-state models.
- `fit_koopman_slow_modes` (VAMP/EDMD/kinetic models), `fit_weak_sindy_financial_dynamics`, `estimate_hayashi_yoshida_covariance`, `estimate_realized_kernel`, and `estimate_nonuniform_cross_spectrum` address nonlinear slow manifolds and asynchronous sampling.
- `prepare_covariance`, `fit_covariance`, `fit_factor_model`, `clean_covariance_rmt`, `clean_covariance_rie` (Ledoit–Wolf nonlinear RIE shrinkage), `fit_precision_graph` (`GraphicalLasso`), `RiemannianCovarianceTracker` (`BuresWassersteinSPDManifold` / `GrassmannManifold`), `evaluate_correlation_vineyard`, `evaluate_zigzag_regimes`, `DiscreteContagionGraph`, and `fit_market_process_tensor` (candidate MPO non-Markovian memory) provide geometric, topological, and graphical estimation.
- `discover_financial_causal_graph`, `falsify_causal_factor_graph`, `evaluate_regime_transportability`, and `estimate_competing_risks_survival` expose causal discovery and transportability under `PhysicalLaw`.
  Competing-risk survival preserves integer event times, so nanosecond timestamps are not merged into ties by floating-point rounding.
- `StreamingSignatureEncoder`, `CrossSectionalRankTransform`, `DifferentiableTreeAdapter`, and `IrregularSSMForecastAdapter` provide pure-JAX differentiable representation adapters.
- `prepare_point_process`, `fit_hawkes`, and `score_market_point_process` retain point-process support and stability diagnostics.

## Experiments, sequential testing, and validation

`WalkForwardDefinition`, `prepare_walk_forward`, `evaluate_walk_forward` (supporting built-in and pluggable `StrictModule` estimators), `IndexWalkForwardPlan` / `evaluate_index_walk_forward`, `NestedBacktestPlan` / `evaluate_nested_backtest`, `CPCVPlan` / `prepare_cpcv` / `evaluate_cpcv`, `probability_of_backtest_overfitting`, `deflated_sharpe_ratio`, `white_reality_check`, `hansen_spa_test`, `model_confidence_set`, `audit_causal_clock_trace`, and anytime-valid e-processes (`evaluate_e_process_path`, `anytime_confidence_sequence`, `kelly_dual_betting_fraction`) consolidate chronological evaluation and multiple-testing control in `phydrax.finance.econometrics`. `compare_forecasts` and `evaluate_multiple_testing` require explicit comparison and hypothesis-family definitions. Data evidence, model evidence, numerical evidence, and intended-use evidence remain separate throughout.

No econometric result establishes stationarity outside its checks, causal identification, future performance, pricing-law validity, data permission, or live-trading fitness.
