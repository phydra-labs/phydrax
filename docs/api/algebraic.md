# Algebraic systems

`phydrax.algebraic` represents sparse polynomial systems once and keeps structural
analysis, numerical candidates, exact symbolic claims, and physical acceptance
separate.

## Core contracts

::: phydrax.algebraic
    options:
      members_order: source
      show_root_heading: true
      show_source: false

## Claim boundaries

- A small residual is numerical root evidence, not a completeness certificate.
- `all_expected_paths_accounted` describes the selected provider start system; it
  does not certify that every reported endpoint is distinct or real.
- Near-real coordinates are candidates. Certified realness needs a proof-producing
  provider.
- Witness points represent a sliced component and do not by themselves prove
  irreducibility.
- Exact symbolic results remain provider-attributed unless Phydrax independently
  verifies the exact identity.

Smale proofs admit the exact derivative expansion against `resources` (dimension,
integer bits and logical slots) and `maximum_operations`. A refused budget
raises `ExactProofResourceError`; it is not a negative root certificate.

## Krawczyk workspace admission

These binary64 proof receipts require x64-enabled execution. A narrower output
dtype cannot preserve outward-rounded bounds.

`krawczyk_certificate` requires a dense center-Jacobian preconditioner for its
interval enclosure. Its keyword-only `maximum_dense_workspace_bytes` defaults to
64 MiB. Before evaluating the Jacobian, it admits the conservative float64 estimate
`8 * (10*n*n + 12*n)` bytes, where `n` is the variable count, and refuses an
over-budget request. The estimate covers dense factors, solve scratch, and interval
matrices, not provider-private or polynomial-evaluation storage.

`KrawczykCertificate.dense_workspace_bytes` and
`KrawczykCertificate.maximum_dense_workspace_bytes` report the estimate and ceiling.
Changing the admitted ceiling does not change the scientific `certificate_id`.

## Selected-branch certificates

`track_polynomial_branch` returns a `PolynomialBranchResult` with a separately
proved start and accepted `PolynomialBranchSegment` receipts in traversal order.
For backward tracking, `segment.start > segment.end`; all state and derivative
intervals are still lower/upper pairs in the declared `unknowns` order.
`segment.sensitivity` encloses the solution of
$F_x\,dx/dt=-F_t$ throughout the segment, using the same exact interval-family
solve theorem as the linear solve enclosure.

`maximum_attempts` counts nonzero trial steps, including rejected trials.
Zero attempts still certify the start. `maximum_step` is a positive bound on
the parameter increment in either direction. `ExactProofResources` bounds
dimension, rational scratch and retained receipt entries, and intermediate bit
length. Inadmissible inputs raise before tracking; exhausted proof resources
during tracking preserve the prior proved prefix. `proved_until` is `None` if
even the start was not proved.
`last_native_failure`, when present, is the latest failed native linear-solve
status among the trials or the start. It is advisory, not an exact claim that
the polynomial system is singular.

`verify_polynomial_branch` checks the source polynomial and ordered coordinate
binding, replays all exact proof inequalities, and checks contiguous coverage
and endpoint linkage. It can validate a partial prefix without claiming that
the target is reachable. `verify_polynomial_branch_membership` additionally
checks one exactly specified root at a covered parameter; it does not classify
approximate points or enumerate other roots.

## Native certification filters, wide-integer SNF, and optional FLINT

- **Filtered directed-interval certification (`phydrax[meshcore]`):** When
  `phydrax-meshcore` is installed, `smale_alpha_certificate`,
  `krawczyk_certificate`, and `track_polynomial_branch` continuation-tube checks
  run a fast directed-rounding IEEE-754 interval filter first. Whenever an
  interval test proves inclusion or refutation, the certificate is returned
  directly; whenever the floating-point filter is inconclusive, Phydrax falls
  back transparently to exact arbitrary-precision rational arithmetic without
  weakening proof soundness.
- **Checked `wide_integer` Smith normal form (`phydrax[meshcore]`):** Exact
  integer matrix Smith normal form reductions attempt native multi-limb
  (`wide_integer`) elimination in `phydrax-meshcore` while metering every
  `phydrax.linalg.ExactProofResources` bit-length, workspace-entry, and
  operation bound; overflow or budget exhaustion falls back or raises
  `phydrax.linalg.ExactProofResourceError` under the same exact contract.
- **Optional runtime-only FLINT (`phydrax[flint]`):** Installing
  `python-flint` (LGPL-3.0, runtime-only, never bundled in Phydrax wheels)
  accelerates exact integer rank/determinant/Smith invariant factors, exact
  rational linear solves, univariate GCD/square-free/resultant/discriminant, and
  real-root isolation, and exposes `FLINTBackend` (`prepare_flint_symbolic` /
  `execute_flint_symbolic`) for `ExactSymbolicPlan`. When absent, native
  pure-Python exact arithmetic remains canonical.
