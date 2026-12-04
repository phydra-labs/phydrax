# Finance execution

Execution is modeled under an explicit `PhysicalLaw`. The package provides finite mathematical reference routes; it does not connect to venues or claim achievable fills.

## Event and accounting semantics

`ExecutionOrder`, `ExecutionFill`, `ExecutionAction`, and `ExecutionEvent` define the event surface. `ExecutionConstraints`, `ExecutionInventory`, `ExecutionAccounting`, and `ExecutionState` preserve limits, inventory, cash, fees, and status. `apply_execution_event` is the state transition; `ExecutionLedger` records it, `replay_execution_ledger` checks it, and `execution_cash_inventory_pnl` reports the explicit cash/inventory decomposition. Late, duplicate, invalid, or capacity-exceeding events remain status-bearing failures.

## Impact and order flow

`AlmgrenChrissModel` with `solve_almgren_chriss_schedule` provides the stated linear-permanent/quadratic-temporary reference. `TransientPropagatorModel`, `transient_impact_path`, and `diagnose_transient_manipulation` retain causal kernel state and finite-grid manipulation evidence. `ObizhaevaWangModel` and `obizhaeva_wang_path` expose the block-book displacement assumptions. `MultiAssetTransientPropagator`, `solve_transient_execution_control` (supporting quadratic and concave `PowerCone` impact under box/participation limits), and `solve_partial_info_execution_control` (`CentralizedLQGProblem`) provide multi-asset optimal execution and partial-information tracking.

Causal market-impact deconfounding (`estimate_impact_aipw`, `estimate_impact_tmle`, `estimate_impact_msm`, `estimate_impact_iv`, `evaluate_off_policy_execution`) separates drift confounding from execution impact under `PhysicalLaw`.
Execution timestamps must fit in signed 64-bit nanoseconds. In `estimate_impact_msm`, an `uncensored` mask restricts the estimate to complete episodes; treatment weighting does not correct informative censoring.

`HawkesOrderFlowModel` composes `phydrax.stochastic.ExponentialHawkesProcess` and `SumOfExponentialsHawkesProcess`; `hawkes_intensity_path` and `diagnose_hawkes_stability` run in pure JAX. `QueueReactiveModel`, `queue_reactive_jump_process`, and `diagnose_queue_intensities` are finite queue references, not exchange simulators.

## Control, market making, crowding games, and evaluation

`JumpExecutionDefinition` → `JumpExecutionPlan` → `prepare_jump_execution` → `evaluate_jump_execution` is the controlled-jump route. `HJBExecutionDefinition`/`HJBExecutionPlan` with `solve_hjb_execution_reference` and `ImpulseExecutionDefinition` with `solve_impulse_execution_reference` keep residual and refinement evidence distinct.

Market-making references use `AvellanedaStoikovPlan`, `GLFTPlan`, `solve_avellaneda_stoikov_reference`, `solve_glft_reference`, `compare_glft_to_finite_grid`, `BayesianMarketMakingProblem` / `solve_bayesian_market_making`, and `GreekTensorMarketMakingProblem` / `solve_greek_tensor_market_making`. Robust execution uses `RobustExecutionDefinition`/`RobustExecutionPlan` and `solve_robust_execution_reference`. Multi-desk crowding vs. Central Risk Book (CRB) internalization (`MultiDeskCrowdingProblem`, `solve_crb_vs_crowding_equilibrium`) and mean-field execution remain candidate-only.

Learned signature policies follow `CausalSignaturePolicySpec` → `prepare_causal_signature_policy` → `train_causal_signature_policy` → `evaluate_causal_signature_policy`; `evaluate_signature_causality` checks information flow. `ExecutionPolicyEvaluationPlan`, `evaluate_execution_policy_holdout`, and `evaluate_closed_loop_signature_policy` keep holdout results separate from training. Qualification uses an exact `execution_support` tuple. Replay, synthetic profitability, or latency measurements do not establish live readiness, market access, best execution, or compliance.
