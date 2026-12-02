# Factor-graph coding, hybrid EP detection, and combinatorial allocation

Phydrax unifies modern channel coding, hybrid Gaussian–discrete signal detection,
combinatorial resource partitioning, semi-orthogonal user grouping, and utility-fair
beamforming under one differentiable mathematical architecture. Discrete graphical models,
implicit fixed-point differentiation, smooth entropic relaxations, and KKT dual solvers
compose cleanly with `phydrax.optim` and `phydrax.signal`.

## Even-parity factor groups and LLR parity belief propagation

### Exact GF(2) parity constraints in discrete factor graphs

`EvenParityFactorGroup` embeds exact binary even-parity constraints (`XOR == 0`) directly
inside `DiscreteFactorGraph`, participating cleanly in exact enumeration, variable
elimination, junction-tree calibration, and general factor-graph message passing without
constructing dense `2^d` factor tables.

### 1-scalar-per-edge LLR BP and QC-LDPC lifting

For high-rate and quasi-cyclic LDPC codes, `phydrax.pgm` provides a specialized
1-scalar-per-edge log-likelihood ratio (LLR) belief-propagation engine backed by native
sparse incidence (`RowRelation`):

- **Graph construction**: Construct `ParityCheckGraph` from a binary matrix
  (`parity_graph_from_matrix`), a MacKay alist description (`parity_graph_from_alist`),
  or a lifted quasi-cyclic protograph (`QuasiCyclicLiftingSpec` +
  `build_quasi_cyclic_parity_graph`) with explicit punctured/shortened variable indices
  and row-layer partitions. `ParityCheckGraph.to_discrete_factor_graph()` converts small
  graphs into `DiscreteFactorGraph` with `EvenParityFactorGroup` for exact verification.
- **Decoding schedules and update rules**: `LLRBeliefPropagationPlan` selects
  `rule="boxplus-tanh" | "boxplus-phi" | "min-sum" | "normalized-min-sum" |
  "offset-min-sum"` and `schedule="flooding" | "layered"` with syndrome early-exit
  evidence (`LLRBeliefPropagationStatus`). `prepare_llr_belief_propagation` compiles the
  static incidence and schedule once; `run_llr_belief_propagation` executes batched
  decoding with zero host synchronization.
- **Differentiable Neural BP and implicit fixed-point BP**:
  - `WeightedLLRBeliefPropagation` attaches learnable per-edge and per-iteration weights
    and offsets across unrolled iterations using `checkpointed_scan` for bounded reverse
    memory.
  - `run_implicit_llr_belief_propagation` solves for the damped LLR BP fixed point and
    differentiates implicitly through `phydrax.nonlinear`, avoiding reverse-mode memory
    growth with iteration depth and returning `ImplicitLLRBeliefPropagationResult`.

```python
import jax.numpy as jnp
from phydrax.pgm import (
    LLRBeliefPropagationPlan,
    parity_graph_from_matrix,
    prepare_llr_belief_propagation,
    run_llr_belief_propagation,
)

# (7, 4) Hamming parity-check matrix.
h_matrix = jnp.asarray(
    [
        [1, 0, 1, 0, 1, 0, 1],
        [0, 1, 1, 0, 0, 1, 1],
        [0, 0, 0, 1, 1, 1, 1],
    ],
    dtype=jnp.int32,
)
graph = parity_graph_from_matrix(h_matrix)
prepared = prepare_llr_belief_propagation(
    graph, LLRBeliefPropagationPlan(rule="boxplus-tanh", schedule="layered", max_iterations=10)
)
# Channel LLRs for the all-zero codeword with one flipped bit at index 2.
channel_llrs = jnp.asarray([4.0, 4.0, -1.5, 4.0, 4.0, 4.0, 4.0], dtype=jnp.float64)
result = run_llr_belief_propagation(prepared, channel_llrs)
```

## Polar coding, trellis inference, and iterative Turbo decoding

### Polar codes

- **Specification and encoding**: `PolarCodeSpec` defines frozen bit masks and optional
  CRC generator polynomials, built via `polar_code_from_bhattacharyya`,
  `polar_code_from_reed_muller`, or `polar_code_from_reliability`. `polar_transform` and
  `polar_encode` apply the natural-order Arıkan kernel.
- **Three complementary decoders**:
  - `PolarBeliefPropagationPlan`: Fully differentiable tensor-only butterfly factor-graph
    BP (`rule="exact" | "min-sum"`).
  - `FastSSCPolarPlan`: Host-compiled Fast Simplified Successive Cancellation fusing
    Rate-0, Rate-1, REP, and SPC subtrees (`CompiledPolarOpList`, `PolarOpKind`).
  - `CRCSCLPolarPlan`: Host-compiled Fast-SSCL list decoder with optional CRC-aided
    surviving-path selection.

### Trellis BCJR, Viterbi MLSE, and Turbo decoding

- `BinaryTrellisSpec` and `convolutional_trellis` represent feedforward and recursive
  systematic convolutional (RSC) binary trellises, with encoding via `trellis_encode`.
- `TrellisBCJRPlan` implements exact differentiable forward-backward SISO decoding in
  `"log-map"` or `"max-log"` mode (`TrellisMetricMode`).
- `TrellisViterbiPlan` computes exact maximum-likelihood sequence estimation (MLSE).
- `IterativeTurboPlan` couples two `TrellisBCJRPlan` constituent decoders across an
  explicit interleaver with configurable extrinsic scaling and residual monitoring.

## Hybrid Gaussian–discrete Expectation Propagation and MMSE-PIC

For linear observation models `y = H x + n` with finite constellation or sparse priors:

- `ExpectationPropagationPlan(prior_kind="discrete" | "bernoulli-gaussian", ...)` runs
  damped cavity/moment-matching Expectation Propagation with variance/precision floor
  guards and explicit convergence/guard evidence (`ExpectationPropagationStatus`).
- `MMSEPICPlan` implements unbiased Parallel Interference Cancelling linear MMSE
  detection using native `phydrax.linalg` Cholesky solves, returning post-equalization
  noise variances and soft symbol posteriors for iterative turbo receiver loops.

## Contiguous partitioning, orthogonality pairing, and smooth relaxations

`phydrax.combinatorial` extends its exact linear combinatorial substrate with scheduling,
grouping, and differentiable surrogate primitives:

- **Contiguous interval partitioning**: `ContiguousPartitionSpace` models non-overlapping
  contiguous block assignments `[start, end)` among competing agents inside
  `LinearCombinatorialProblem`.
  - `ExactContiguousPartition` solves small-to-moderate agent counts exactly via subset
    dynamic programming.
  - `HybridRidingPeaks` scales to larger allocations via vectorized anchor-peak selection
    and parallel per-gap boundary marching.
- **Incremental Gram maintenance and semi-orthogonal pairing**:
  `initialize_incremental_gram` maintains a packed lower-triangular normalized
  inner-product Gram state (`IncrementalGramState`). When only a subset of channel or
  feature vectors changes, `update_dirty_rows` updates only the affected rows and columns.
  `OrthogonalityPairingPlan` builds semi-orthogonal weighted cliques respecting
  correlation thresholds, group size, and layer caps under `"linear-weight"` or
  `"sinr-sum-rate"` scoring (`OrthogonalityScoringMode`).
- **Differentiable combinatorial relaxations**:
  - `SinkhornAssignmentPlan` and `solve_sinkhorn_assignment` compute log-domain
    stabilized entropic optimal transport assignments with either `"unrolled"` or exact
    `"implicit"` differentiation (`SinkhornDifferentiationMode`).
  - `perturbed_combinatorial_solution` wraps any `AbstractLinearCombinatorialMethod`
    (such as `ExactContiguousPartition` or `HungarianAssignment`) with
    `PerturbedCombinatorialPolicy` supporting `"gaussian"` or `"gumbel"` perturbations
    and `"perturbed-optimizer"` or `"i-mle"` custom-VJP gradient estimators.

## Alpha-fair resource allocation and WMMSE beamforming

`phydrax.optim` provides two closed-structure wireless and network allocation solvers:

- **Alpha-fair allocation**: `AlphaFairAllocationPlan` and `solve_alpha_fair_allocation`
  maximize batched weighted alpha-fair utility subject to sum-budget and box constraints
  via log-dual bisection, returning KKT optimality residuals (`AlphaFairAllocationResult`)
  and exact implicit dual derivatives with respect to weights, budgets, and bounds.
- **WMMSE MIMO beamforming**: `WMMSEBeamformingPlan` and `solve_wmmse_beamforming`
  maximize multi-user / multi-cell MIMO weighted sum-rate via alternating MMSE receiver,
  weight, and power-constrained transmit-beamformer updates, recording monotonic objective
  histories and per-cell power evidence (`WMMSEBeamformingResult`).

## Capability boundaries and non-claims

- **Exact vs heuristic optimality**: `ExactContiguousPartition`, `TrellisBCJRPlan`,
  `TrellisViterbiPlan`, and `solve_alpha_fair_allocation` compute exact optima within
  their declared numerical tolerances. Loopy `LLRBeliefPropagationPlan`,
  `ExpectationPropagationPlan`, `HybridRidingPeaks`, `OrthogonalityPairingPlan`, and
  `WMMSEBeamformingPlan` solve non-convex or cyclic problems to stationary points or
  bounded-iteration heuristics and surface explicit convergence/residual evidence.
- **Implicit BP fixed-point requirement**: `run_implicit_llr_belief_propagation`
  differentiates accurately only when damped message passing reaches a contractive fixed
  point; oscillating or non-converged instances report non-converged status in
  `ImplicitLLRBeliefPropagationResult`.
- **Host compilation of polar trees**: `FastSSCPolarPlan` and `CRCSCLPolarPlan` compile
  the static frozen-mask pruning schedule (`CompiledPolarOpList`) on the host once per
  code specification; the frozen mask itself is static metadata, not a differentiated
  leaf.
- **Smooth relaxation bias**: `SinkhornAssignmentPlan` (entropy `epsilon > 0`) and
  `perturbed_combinatorial_solution` (noise scale `sigma > 0`) trade discrete tightness
  for gradient smoothness; verify discrete feasibility with the underlying hard oracle at
  evaluation boundaries.

See the [PGM API](api/pgm.md), [Combinatorial API](api/combinatorial.md), and
[Optimization API](api/optim.md).
