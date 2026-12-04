# Advanced finance candidates

Advanced finance routes deliberately have a candidate ceiling.

- **Martingale transport, Moment–SOS bounds, and Hodge flows** report finite-grid marginal/martingale defects, Lasserre dual/flatness certificates, and discrete Hodge/min-cost-flow arbitrage witnesses.
- **Rough and signature volatility** identify the SOE kernel representation, signature depth, law, discretization, and replay assumptions.
- **Deep, operator, and BSDE methods** separate learned-model evidence from numerical-solver evidence and never treat training loss as pricing qualification.
- **Tensor, cubature, rare-event, and process-tensor methods** identify QTT/MPO bond-dimension truncation, Tchakaloff recombination residuals, RETIS interface/committor statistics, and causal-comb residuals.
- **Multi-agent crowding and market-making games** report equilibrium KKT/Nash residuals, Price of Anarchy, and CRB internalization diagnostics without live-venue claims.

Use `advanced_finance_support` to name one exact route (`martingale-transport`, `sos-bounds`, `hodge-flow`, `rough`, `deep`, `operator`, `tensor`, `cubature`, `rare-events`, `process-tensor`, `crowding-games`, `bayesian-market-making`, `differentiable-portfolio`, `causal-counterfactual`, `sequential-validation`, or `reusable-holdout`). The builder records `live_trading=False` and rejects any maturity above `candidate`.

Candidate results establish only the finite synthetic or admitted problem that was run. They do not establish continuum convergence, all-market completeness, vendor parity, executable hedging, capacity at an unmeasured scale, live deployment, or regulatory fitness. Graduation requires a new exact support tuple and independent data, model, numerical, and use evidence; it cannot be inferred from benchmark timing.
