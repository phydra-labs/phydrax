# Finance valuation

Valuation always combines a resolved contract, prepared market inputs, a measure-neutral model structure, and an explicit `PricingLaw`. The pricing law owns measure, numeraire, collateral convention, factor layout, and filtration. A `PhysicalLaw` is not accepted as a pricing-law substitute, and a `StressLaw` remains a stress descriptor rather than a probability law.

## Results and evidence

All routes return `ValuationResult` with a typed `ValuationStatus` and `ValuationEvidence`. `ValuationReplayEvidence` is separate from the first solve. Validity, numerical status, law identity, and route identity are observable outputs; a scalar number alone is not a valuation record.

## Analytic route

The public analytic functions are `evaluate_black_scholes_european`, `evaluate_black_scholes_digital`, `evaluate_black76_european`, `evaluate_black76_digital`, `evaluate_bachelier_european`, and `evaluate_bachelier_digital`. Their matching implied-volatility functions return `ImpliedVolatilityResult`, including failure status for inadmissible prices or unsuccessful inversion. These functions cover only their stated payoff/model assumptions.

## Requested and sparse book sensitivities

`evaluate_aad_greeks` computes first derivatives for every parameter and only
the second-order diagonal entries named by `GreekRequest.second_order_names`.
An empty second-order request performs no curvature evaluation. Otherwise,
one linearization shares the value and gradient calculation with requested
basis-vector Hessian actions; no full Hessian is constructed. Unrequested
diagonal entries remain NaN, and non-finite requested derivatives are refused.
The diagonal workspace grows linearly with the parameter count rather than
quadratically, including when every diagonal entry is requested.

For multi-position books, `prepare_sparse_book_greeks` and `evaluate_sparse_book_greeks`
compose `phydrax.sparse.compile_sparse_jacobian` and `compile_sparse_hessian` to discover
exact JAXPR dependency sparsity and compute position-by-factor Jacobians and off-diagonal
Cross-Greek Hessians (Gamma, Vanna, Volga, Cross-Gamma) in $O(\chi)$ AD passes.
For discontinuous payoffs, `evaluate_hybrid_mc_greeks` combines pathwise AAD with
likelihood-ratio weighting and analytic Brownian-bridge exit probabilities.

## Batched Fourier, PDE, cubature, and candidate compressed routes

Batched Fourier/COS pricers support all seven characteristic-function models with vectorized
implied-volatility inversion, log-spot Rannacher/penalty American PDEs, and 2D ADI Heston/LSV
PDEs. Candidate high-dimensional routes include QTT/AMEn PDE valuation (`solve_tensor_pde_valuation`),
sparse volatility-cube completion (`complete_volatility_cube_tt`), Tchakaloff-recombined
Lyons–Victoir Wiener cubature (`evaluate_recombined_wiener_cubature`), and multi-asset
primal–dual Bermudan bounds (`evaluate_primal_dual_bermudan`).

## Joint rough/signature-volatility calibration, incremental factor graphs, and IFT quote Greeks

`calibrate_joint_index_vol_surface` jointly calibrates `RoughBergomiModel` (Markovian SOE lift),
`SignatureVolatilityModel` (fixed-CRN Monte Carlo or deterministic 1D Romano–Touzi cubature),
or `PathDependentVolatilityModel` against index implied volatilities plus volatility-index futures
and options under a strict `PricingLaw`, reporting arbitrage checks and short-dated ATM skew
power-law exponents. For live quote refreshes, `prepare_incremental_surface_calibration` and
`update_incremental_quote` compose `phydrax.optim.ResidualGraphProblem` with sparse per-expiry
SVI blocks so single-quote updates and quote additions re-optimize only affected slices while
preserving cold-solve parity. `evaluate_calibrated_quote_greeks` differentiates downstream book
valuations directly through calibrated parameters via implicit stationarity or implicit
least-squares (`CalibratedGreekRoute`), returning exact quote-space sensitivities and Jacobian
conditioning evidence without bump-and-recalibrate loops.

`assess_deep_bsde_candidate`, `evaluate_operator_valuation_candidate`, and `assess_tensor_valuation_candidate` retain explicit applicability, causality, resource, approximation, and support evidence. `deep_bsde_independent_validation`, `operator_independent_validation`, and `tensor_independent_validation` require independently supplied validation rather than training echoes. Tensor routes additionally expose `tensor_rank_evidence`.

Deep BSDE, operator, and tensor results remain candidates. Training loss, replay agreement, low tensor rank, or benchmark speed cannot promote them to universal pricing, continuum accuracy, executable hedging, or live use. Qualification is attached to an exact `valuation_support` or `advanced_finance_support` tuple and requires independent data, model, numerical, and use evidence.
