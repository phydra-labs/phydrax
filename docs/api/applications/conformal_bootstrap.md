# Conformal bootstrap

::: phydrax.applications.conformal_bootstrap

The package separates four scientific layers:

1. `ConformalDataPlan` declares four external scalar primaries, exchanged
   representation/spin sectors, crossing channels, coordinate and block
   normalization, and an optional finite `RepresentationCategory`.
2. `CrossingSectorPlan` binds caller-supplied crossing matrices to one explicit
   tensor-structure basis gauge. Preparation verifies nonsingularity and every
   declared involution. Fusion rules can reject impossible exchanged sectors,
   but PhydraX never infers missing recoupling coefficients from fusion
   multiplicities alone.
3. `GlobalScalarBlockPlan` evaluates finite scalar global blocks and derivatives
   at real Euclidean `(z, zbar)` points. Two and four dimensions use factorized
   hypergeometric series. Other dimensions use finite meromorphic radial
   recursion; higher even dimensions use a declared symmetric dimension-limit
   offset. Evidence retains truncation proxies, Casimir residuals, precision,
   method, spins, derivative orders, and evaluation points.
4. `ConformalPolynomialMatrixProgram` preserves objective, normalization,
   damped-rational prefactors, and every polynomial coefficient as exact decimal
   strings. `audit_pmp_samples` is explicitly a finite sampled PSD audit, never
   continuum positivity.

## Degenerate Virasoro references

`BPZVirasoroBlockPlan` compiles a caller-derived second-order BPZ block of the
form `z^p (1-z)^q 2F1(a,b;c;z)` on one named branch. The central charge,
external/internal weights, hypergeometric parameters, derivation source,
series order, final term, tail proxy, and elliptic nome remain explicit.
PhydraX does not infer BPZ parameters from weights.

`IsingSigmaVirasoroPlan` supplies an independent exact `c=1/2` four-spin
reference for the identity and energy channels. `ising_sigma_crossing_evidence`
retains both holomorphic blocks and verifies the exact channel-summed
`z <-> 1-z` crossing relation on the principal real branch. This qualifies a
degenerate minimal-model reference; it is not a generic Virasoro recursion,
Liouville correlator, mixed-correlator bootstrap, or continuum exclusion.

## External semidefinite optimization

`SDPBProvider` requires separately pinned `pmp2sdp` and `sdpb` executables from
the same release and license. `execute_sdpb` runs both through the bounded
host-only process runtime, preserves exact input/output artifact hashes, parses
the documented decimal solver summary, reconstructs the normalized functional,
and evaluates it independently at PMP sample points. Conversion failure, solver
failure, malformed output, numerical inconclusiveness, unavailable audit, and
failed audit remain distinct statuses. External solver success alone never
creates a conformal exclusion.

The existing `ScalarBlockPlan` and `CrossingConePlan` remain bounded 1D
SL(2,R), finite-grid references. They are not aliases for the global-block/PMP
path and cannot establish continuum bootstrap bounds.

## Approximation and claim axes

Results retain:

- spacetime dimension and external-dimension differences;
- representation/tensor basis gauge;
- spin roster and operator gaps;
- evaluation points and derivative multi-indices;
- radial/hypergeometric truncation;
- meromorphic pole and integer-dimension-limit policy;
- frontend precision;
- exact PMP identity;
- external executable hashes, solver precision, errors, and termination;
- independent sampled positivity evidence.

`tools/conformal_bootstrap_qualification.py` emits finite global, crossing,
exact-decimal PMP, sampled PSD, and exact Ising Virasoro controls with raw values
and residuals. `benchmarks/conformal_bootstrap.py` separates planning, block
preparation, JAX lowering/compilation, steady derivative evaluation, evidence,
PMP audit, and Virasoro crossing. Neither is a continuum CFT or released-bound
claim.

## Mixed systems, generic blocks, and certified half-line positivity

`CorrelatorSystemPlan` closes caller-declared crossing generators over mixed
scalar or spinning tensor structures in one explicit basis gauge.
`VirasoroEllipticBlockPlan` constructs generic finite-level Verma-module
coefficients and reports the corresponding elliptic normalization, Gram
conditioning, and truncation proxy. Bounded Liouville four-point plans combine
the convention-pinned DOZZ constant, principal-series Virasoro blocks, and
finite momentum quadrature.

`GlobalBlockPMPPlan` fits prepared derivative components on declared compact gap
intervals. `certify_pmp_continuum_positivity(program, functional, witnesses,
resources=...)` proves the **polynomial parts** of those blocks are positive
semidefinite on `x >= 0` if the supplied `HalfLineSOSWitness` matrices satisfy
two conditions: both Grams are exact PSD, and
`P(x) = V^T Q0 V + x W^T Q1 W` holds coefficient by coefficient in rational
arithmetic. Each monomial basis is power-major, with consecutive matrix
components for every power. Missing trailing coefficients count as zero.
`ExactProofResources` bounds host exact work instead of admitting a tolerance.

The receipt records the ordered blocks, the declared functional text, each SOS
witness and its Gram proofs or negative directions, and the first exact
coefficient disagreement per block when available. Block statuses are `proved`,
`coefficient-disagreement`, `gram-refuted`, and `resource-refused`. A negative
Gram direction refutes only that supplied representation; a coefficient
disagreement also does not establish that the polynomial is negative. A
resource refusal is not a mathematical conclusion. A program too large to
allocate even receipt metadata raises `ExactProofResourceError`.

`verify_pmp_continuum_positivity(program, functional, certificate, resources=...)`
replays the receipt against the original program and declared functional,
without running the Gram producer. A true replay result means the receipt's
mathematical claim was checked, including a genuine refutation. Consumers must
also check `certificate.continuum_positive` to use it as a positivity proof.
Malformed or mismatched receipts and recorded refusals do not verify; a replay
that itself exceeds the resource policy raises `ExactProofResourceError`.
Tolerance-based receipts do not establish this claim.

`certify_bootstrap_bound(program, functional, certificate, bound, ...)` takes an
exact decimal `bound` and checks the source receipt, exact feasibility
normalization `normalization · functional = 1`, and positive finite prefactors
on the closed half-line. In particular, any pole at or above zero blocks
promotion without invalidating SDPB interchange or the polynomial receipt.
The bound must equal `objective · functional` exactly unless a separate
`study_evidence_id` is provided. The latter identifies independent evidence for
an external study quantity; replay cannot establish that quantity's value.

Promotion also requires the declared primal/dual-gap, block-approximation, and
spin-tail gates. `certified` means the exact finite-PMP objective passed these
gates; `conditional` means the same feasibility and independent gates passed
for an explicitly identified external study claim, not that its value was
verified. `numerical-candidate` records a valid polynomial proof with a failed
promotion gate; `inconclusive` means polynomial positivity was not established
by replay. Neither a finite-PMP proof nor a conditional study is a proof about
the underlying continuum CFT. Navigator studies independently retain all
truncation-level intervals and report convergence or inconclusiveness.
