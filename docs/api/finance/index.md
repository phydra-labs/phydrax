# Financial mathematics API

`phydrax.finance` is divided by semantic ownership rather than by a universal pricing interface. Contracts define obligations, market snapshots own observed data, model objects describe dynamics without silently choosing a measure, and each computational route owns its definition → resolution → plan → preparation → result → replay lifecycle.

| Domain | Ownership |
| --- | --- |
| `core` | identifiers, currency, exact money, dates, calendars, laws, scenarios, evidence binding |
| `market` | lineage, reference data, quotes, fixings, risk-factor layouts, causal snapshots |
| `contracts` | contract resolution, cashflows, exercise, settlement, trades, positions |
| `curves` | typed curves, interpolation, bootstrapping, calibration residuals |
| `models` | measure-neutral rates and credit model structures |
| `calibration` | objectives, constraints, prepared calibration, evidence |
| `valuation` | analytic, Fourier, PDE, simulation, exercise, and BSDE routes |
| `econometrics` | historical datasets, estimators, latent dynamics, Koopman/geometry, sequential testing, walk-forward/CPCV validation, representation adapters |
| `portfolio` | holdings, objectives, constraints, sparse conic/DRO compilation, differentiable KKT & combinatorial layers, pure-JAX replay |
| `risk` | sensitivities, generative/Wasserstein scenarios, conformal coverage, counterfactual stress, RETIS rare events, risk measures |
| `exposure` | netting, collateral, exposure profiles, CVA/DVA/FVA/MVA/KVA, nonlinear jump/mean-field XVA BSDEs |
| `execution` | order flow, impact, optimal transient & partial-info control, Bayesian/Greek-tensor market making, CRB crowding games, causal impact, signature policies |
| `arbitrage` | static-arbitrage diagnostics, multi-marginal MOT/MSB, Lasserre Moment–SOS bounds, Hodge-flow graph arbitrage |
| `deployment` | static-ABI StableHLO/IREE/TensorRT parity-certified export and latency-budgeted multi-stage pipelines |
| `qualification` | exact support tuples, evidence matrices, campaigns, research holdout accounting, archives |
| `interchange` | deterministic records/tables and the explicit FpML subset |

The package does not provide a universal `price()` function. Select a route whose input and output contracts match the mathematical claim being made.
