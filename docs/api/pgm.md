# Probabilistic graphical models

`phydrax.pgm` provides immutable finite-discrete factor graphs, sparse and open factor
kernels, bounded exact inference, scheduled/accelerated belief propagation, advanced
Gibbs-family samplers, MAP bounds, checkpointing, and composable training objectives.
When `phydrax[compute]` (`phydrax-compute`) is installed, host variable-elimination
ordering, junction-tree clique construction, hypergraph coloring for chromatic Gibbs
and LLR parity belief propagation, and Ising Wolff cluster updates (under
`threefry2x32` keys) are accelerated natively with deterministic fallbacks when absent.

## Variables, factors, and graph structure

::: phydrax.pgm.DiscreteVariableGroup

---

::: phydrax.pgm.VariableSelection

---

::: phydrax.pgm.DiscreteFactorGraph

---

::: phydrax.pgm.DenseTableFactorGroup

---

::: phydrax.pgm.EnumeratedFactorGroup

---

::: phydrax.pgm.IsingFactorGroup

---

::: phydrax.pgm.PottsFactorGroup

---

::: phydrax.pgm.LogicalFactorGroup

---

::: phydrax.pgm.BinaryCardinalityFactorGroup

---

::: phydrax.pgm.KernelFactorGroup

---

::: phydrax.pgm.AbstractDiscreteFactorKernel

---

::: phydrax.pgm.CallableFactorKernel

---

::: phydrax.pgm.FactorKernelCapabilities

---

::: phydrax.pgm.FactorGraphPrecisionPolicy

---

::: phydrax.pgm.FactorGraphResourcePolicy

---

::: phydrax.pgm.FactorExecutionEvidence

::: phydrax.pgm.factor_graph_log_score

---

::: phydrax.pgm.pack_assignments

---

::: phydrax.pgm.pack_evidence

## Exact finite-state inference

::: phydrax.pgm.enumerate_factor_graph

---

::: phydrax.pgm.ExactFactorGraphResult

---

::: phydrax.pgm.ExactFactorGraphStatus

---

::: phydrax.pgm.VariableEliminationMethod

---

::: phydrax.pgm.plan_variable_elimination

---

::: phydrax.pgm.variable_elimination

---

::: phydrax.pgm.VariableEliminationResult

---

::: phydrax.pgm.plan_junction_tree

---

::: phydrax.pgm.junction_tree_calibrate

---

::: phydrax.pgm.NormalizedFactorGraphLaw

---

::: phydrax.pgm.SmoothDualLP

---

::: phydrax.pgm.solve_smooth_dual_lp

---

::: phydrax.pgm.perturb_and_map_log_normalizer

## Belief propagation

::: phydrax.pgm.SumProductBeliefPropagation

---

::: phydrax.pgm.MaxProductBeliefPropagation

---

::: phydrax.pgm.PreparedBeliefPropagation

---

::: phydrax.pgm.BeliefPropagationState

---

::: phydrax.pgm.prepare_belief_propagation

---

::: phydrax.pgm.refresh_belief_propagation

---

::: phydrax.pgm.initialize_belief_propagation

---

::: phydrax.pgm.run_belief_propagation

---

::: phydrax.pgm.SumProductBeliefPropagationResult

---

::: phydrax.pgm.MaxProductBeliefPropagationResult

---

::: phydrax.pgm.BeliefPropagationStatus

---

::: phydrax.pgm.BeliefPropagationSchedulePolicy

---

::: phydrax.pgm.run_accelerated_belief_propagation

---

::: phydrax.pgm.run_implicit_belief_propagation

## Factor-graph batching

::: phydrax.pgm.BatchedBeliefPropagationState

---

::: phydrax.pgm.batch_belief_propagation

---

::: phydrax.pgm.PackedFactorGraphBatch

---

::: phydrax.pgm.pack_factor_graphs

---

::: phydrax.pgm.FactorGraphShardingPolicy

## Chromatic Gibbs sampling

::: phydrax.pgm.ChromaticGibbs

---

::: phydrax.pgm.GibbsSchedule

---

::: phydrax.pgm.PreparedChromaticGibbs

---

::: phydrax.pgm.GibbsState

---

::: phydrax.pgm.prepare_chromatic_gibbs

---

::: phydrax.pgm.refresh_chromatic_gibbs

---

::: phydrax.pgm.initialize_gibbs

---

::: phydrax.pgm.gibbs_sweep

---

::: phydrax.pgm.sample_gibbs

---

::: phydrax.pgm.GibbsSampleResult

---

::: phydrax.pgm.GibbsDiagnostics

---

::: phydrax.pgm.GibbsScanPolicy

---

::: phydrax.pgm.gibbs_sweep_with_policy

---

::: phydrax.pgm.JointDiscreteBlock

---

::: phydrax.pgm.joint_block_sweep

---

::: phydrax.pgm.ParallelTempering

---

::: phydrax.pgm.parallel_tempering_step

---

::: phydrax.pgm.wolff_cluster_step

---

::: phydrax.pgm.reduce_gibbs_chain

## Structured constructors and training

::: phydrax.pgm.ising_factor_graph

---

::: phydrax.pgm.potts_factor_graph

---

::: phydrax.pgm.exact_factor_graph_negative_log_likelihood

---

::: phydrax.pgm.contrastive_divergence_loss

---

::: phydrax.pgm.factor_graph_moments

---

::: phydrax.pgm.FactorGraphTrainingDiagnostics

---

::: phydrax.pgm.pseudolikelihood_loss

---

::: phydrax.pgm.bethe_negative_log_likelihood

---

`PersistentFactorGraphTrainingState` holds the committed graph, the shared
training-kernel state (`training`: parameters, optimizer state, and cursors;
`step_index` is its attempt cursor), and the persistent negative chains. Each
persistent-CD/SML step is one kernel attempt with `MODEL` root authority. A
nonfinite update rolls back and raises `FloatingPointError`, so the
caller keeps the previous state and the chains do not advance.

::: phydrax.pgm.initialize_persistent_training

---

::: phydrax.pgm.persistent_contrastive_divergence_step

---

::: phydrax.pgm.stochastic_maximum_likelihood_step

---

::: phydrax.pgm.expectation_maximization_step

---

::: phydrax.pgm.write_factor_graph_checkpoint

---

::: phydrax.pgm.read_factor_graph_checkpoint

## Even-parity factors and LLR parity belief propagation

See the [Factor-Graph Coding & Allocation Guide](../guides_factor_graph_coding_allocation.md)
for QC-LDPC lifting, Neural BP, implicit fixed-point BP, Polar, Trellis, Turbo, and
Expectation Propagation workflows.

::: phydrax.pgm.EvenParityFactorGroup

---

::: phydrax.pgm.ParityCheckDim

---

::: phydrax.pgm.ParityVariableDim

---

::: phydrax.pgm.ParityEdgeDim

---

::: phydrax.pgm.BaseRowDim

---

::: phydrax.pgm.BaseColumnDim

---

::: phydrax.pgm.LLRIterationDim

---

::: phydrax.pgm.LLRCheckUpdateRule

---

::: phydrax.pgm.LLRScheduleKind

---

::: phydrax.pgm.LLRBeliefPropagationStatus

---

::: phydrax.pgm.QuasiCyclicLiftingSpec

---

::: phydrax.pgm.ParityCheckGraph

---

::: phydrax.pgm.parity_graph_from_matrix

---

::: phydrax.pgm.build_quasi_cyclic_parity_graph

---

::: phydrax.pgm.parity_graph_from_alist

---

::: phydrax.pgm.LLRBeliefPropagationPlan

---

::: phydrax.pgm.PreparedLLRBeliefPropagation

---

::: phydrax.pgm.LLRBeliefPropagationResult

---

::: phydrax.pgm.ImplicitLLRBeliefPropagationResult

---

::: phydrax.pgm.prepare_llr_belief_propagation

---

::: phydrax.pgm.run_llr_belief_propagation

---

::: phydrax.pgm.WeightedLLRBeliefPropagation

---

::: phydrax.pgm.run_implicit_llr_belief_propagation

## Polar coding

::: phydrax.pgm.PolarBlockDim

---

::: phydrax.pgm.PolarInfoDim

---

::: phydrax.pgm.PolarOpDim

---

::: phydrax.pgm.PolarBPBoxplusRule

---

::: phydrax.pgm.PolarOpKind

---

::: phydrax.pgm.PolarCodeSpec

---

::: phydrax.pgm.polar_code_from_bhattacharyya

---

::: phydrax.pgm.polar_code_from_reed_muller

---

::: phydrax.pgm.polar_code_from_reliability

---

::: phydrax.pgm.polar_transform

---

::: phydrax.pgm.polar_encode

---

::: phydrax.pgm.PolarDecodeResult

---

::: phydrax.pgm.PolarBeliefPropagationPlan

---

::: phydrax.pgm.CompiledPolarOpList

---

::: phydrax.pgm.FastSSCPolarPlan

---

::: phydrax.pgm.CRCSCLPolarPlan

## Binary trellises, BCJR, Viterbi, and Turbo decoding

::: phydrax.pgm.TrellisStateDim

---

::: phydrax.pgm.TrellisOutputDim

---

::: phydrax.pgm.TurboFrameDim

---

::: phydrax.pgm.TrellisMetricMode

---

::: phydrax.pgm.BinaryTrellisSpec

---

::: phydrax.pgm.convolutional_trellis

---

::: phydrax.pgm.trellis_encode

---

::: phydrax.pgm.TrellisBCJRResult

---

::: phydrax.pgm.TrellisBCJRPlan

---

::: phydrax.pgm.TrellisViterbiResult

---

::: phydrax.pgm.TrellisViterbiPlan

---

::: phydrax.pgm.IterativeTurboResult

---

::: phydrax.pgm.IterativeTurboPlan

## Hybrid Expectation Propagation and MMSE-PIC

::: phydrax.pgm.EPPriorKind

---

::: phydrax.pgm.ExpectationPropagationStatus

---

::: phydrax.pgm.ExpectationPropagationResult

---

::: phydrax.pgm.ExpectationPropagationPlan

---

::: phydrax.pgm.MMSEPICResult

---

::: phydrax.pgm.MMSEPICPlan
