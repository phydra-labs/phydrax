# Bayesian inference, ensembles, and experimental design

## Posterior problems

::: phydrax.uq.ParameterSpace
    options:
        members:
            - __init__
            - constrain
            - unconstrain
            - log_abs_det_jacobian
            - log_prior
            - unconstrained_log_prior
            - sample_prior

---

::: phydrax.nn.parameters.ParameterSubspace
    options:
        members:
            - __init__
            - reconstruct
            - array_leaf_paths
            - from_leaf_paths
            - from_subtree_paths
            - last_layer

---

::: phydrax.uq.PosteriorProblem
    options:
        members:
            - __init__
            - log_likelihood
            - log_density
            - negative_log_density
            - predict
            - conditional_observation_variance
            - sample_observation
            - gauss_newton_residual
            - validate

Prediction, observation-variance, observation-sampling, and Gauss–Newton residual
callbacks may be callable PyTrees or bound methods with numerical state. Their
arrays remain dynamic PyTree leaves, just like those of the likelihood callback.
Plain Python functions remain non-array leaves and are treated as static by
Equinox filtering. Do not mark an array-bearing callback `static=True` or hide it
inside a closure to suppress the static-array warning. Compiled evaluation must
receive updated callback arrays as data.

This correction changes the `PosteriorProblem` PyTree partition, compilation
structure, and whole-problem numeric fingerprint. It is not an identity-preserving
serialization migration, even when optional callbacks are `None`. Callback
objects and the coordinates declared by `ParameterSpace` are unchanged; making
callback arrays visible does not add them to those optimization coordinates.
Generic whole-tree training still requires the owning explicit array roles.
Reconstruct live posterior problems under the current representation rather than
reusing an old whole-problem fingerprint or tree template.


### Stochastic likelihood contracts

`MinibatchPosteriorProblem` requires one normalized likelihood contribution per
statistical factor. `MinibatchSource` epochs must cover every factor exactly once;
padded entries are excluded by `LikelihoodBatch.factor_mask`. The stochastic
estimate scales the active-factor mean by the declared population size and adds the
prior and bijector Jacobian exactly once.

For operator data, a factor is one complete physical case. Query points, channels,
geometry, masks, and quadrature remain inside that factor and are never interpreted
as independent observations.

::: phydrax.uq.LikelihoodBatch
    options:
        members:
            - __init__
            - capacity
            - factor_count

---

::: phydrax.uq.MinibatchSource

---

::: phydrax.uq.ArrayMinibatchSource
    options:
        members:
            - __init__
            - num_factors
            - batch_capacity
            - batches_per_epoch
            - fingerprint
            - configuration
            - epoch

---

::: phydrax.uq.MinibatchPosteriorProblem
    options:
        members:
            - __init__
            - log_likelihood_factors
            - log_likelihood_estimate
            - log_density_estimate
            - full_log_likelihood
            - full_log_density
            - predict
            - conditional_observation_variance
            - sample_observation
            - validate

---

::: phydrax.uq.diagnose_minibatch_posterior

---

::: phydrax.uq.MinibatchPosteriorCapabilities
    options:
        members:
            - as_dict

---

::: phydrax.uq.MinibatchPosteriorDiagnostics
    options:
        members:
            - passed
            - as_dict


### Posterior inspection

::: phydrax.uq.diagnose_posterior

---

::: phydrax.uq.PosteriorCapabilities
    options:
        members:
            - as_dict

---

::: phydrax.uq.PosteriorDiagnostics
    options:
        members:
            - passed
            - as_dict


### Normalized posterior terms

::: phydrax.uq.FixedObservationLikelihood
    options:
        members:
            - __init__
            - per_case_log_prob
            - log_prob

---

::: phydrax.uq.FixedResidualLikelihood
    options:
        members:
            - __init__
            - per_case_log_prob
            - log_prob

---

::: phydrax.uq.GaussianProcessMarginalLikelihood
    options:
        members:
            - __init__
            - per_case_log_prob
            - log_prob

---

::: phydrax.uq.FixedSupervisedLikelihood
    options:
        members:
            - __init__
            - per_case_log_prob
            - log_prob

---

::: phydrax.uq.CompositePosteriorLikelihood
    options:
        members:
            - __init__
            - log_prob


### Linearized errors in variables

`LinearizedGaussianMeasurementLikelihood` is a normalized joint Gaussian
likelihood for uncertain predictors and uncertain observations. For case \(i\),
it evaluates the physical prediction \(f(\theta, x_i)\), pushes the declared
input covariance through the local input derivative \(J_i\), and uses

\[
\Sigma_i(\theta)
= \Sigma_{y,i}(\theta)
+ J_i(\theta)\Sigma_{x,i}(\theta)J_i(\theta)^\mathsf{T}.
\]

The log determinant of \(\Sigma_i(\theta)\) is part of every factor. Omitting it
changes the posterior whenever the effective covariance depends on parameters.
Input and observation covariance may be fixed arrays or parameter-dependent
callbacks. Both shared and explicit per-case batching are supported. Output
events are intentionally bounded by `max_output_dimension`, because normalized
dense Gaussian factors require a Cholesky factorization.

`log_prob_cases(...)` evaluates the same term on an external deterministic
minibatch. Put measured inputs, targets, and original case indices in an
`ArrayMinibatchSource`; use `log_prob_cases` as the
`MinibatchPosteriorProblem` factor callable. This reuses the full-data
likelihood exactly rather than defining a second stochastic objective.

::: phydrax.uq.LinearizedGaussianMeasurementLikelihood
    options:
        members:
            - __init__
            - per_case_log_prob
            - log_prob_cases
            - log_prob

---


## State-space completion and estimation

### Exact finite-state completion

`exact_state_space_log_likelihood(..., method="finite-state")` returns an
`ExactStateSpaceLikelihood` whose `backend` is the `FiniteStateFilterResult` consumed
below. Exact completion requires a `CategoricalStatePrior` aligned with a closed
`FiniteStateTransitionKernel`; it never substitutes another backend or repairs a
failed transition.

`finite_state_backward_smoother` returns fixed-interval state marginals and
`transition_probabilities[..., step, i, j]`, the posterior mass from state `i` at the
physical interval's start to state `j` at its endpoint. Step zero starts at
`problem.initial_time`. A padded interval has exactly zero transition mass and
contributes zero to counts and sufficient statistics. An observation channel masked
by `observation_mask` contributes no emission likelihood, while `step_valid` excludes
the entire padded schedule entry. Physical case axes and IDs are never pooled.

`finite_state_viterbi` returns the maximum joint path, including the state before the
first observation. A zero prior or transition probability is exact negative infinity,
not an epsilon floor; deterministic ties choose the lowest state index.
`finite_state_expected_transition_counts` sums adjacent-pair posterior mass per case
and over cases. `finite_state_expected_sufficient_statistics` evaluates
`statistic(previous_state, state, t0, t1, context)` for each state pair, with the
canonical context in the final positional slot, and preserves an arbitrary
shape-stable PyTree at per-step, per-case, and total reductions.

Every result retains `step_valid`, algorithm `valid` and `status`, and its source
result. The finite-state records also retain `input_id`; model, problem, sequence,
process, approximation, execution, case-ID, and case-shape provenance remains
reachable through the nested filter result. Inspect validity before reducing:
padding is inactive capacity, not a successful inferred transition.

::: phydrax.uq.exact_state_space_log_likelihood

---

::: phydrax.uq.ExactStateSpaceLikelihood

---

::: phydrax.uq.FiniteStateFilterResult

---

::: phydrax.uq.finite_state_backward_smoother

---

::: phydrax.uq.FiniteStateSmootherResult

---

::: phydrax.uq.finite_state_viterbi

---

::: phydrax.uq.FiniteStateViterbiResult

---

::: phydrax.uq.finite_state_expected_transition_counts

---

::: phydrax.uq.FiniteStateTransitionCountResult

---

::: phydrax.uq.finite_state_expected_sufficient_statistics

---

::: phydrax.uq.FiniteStateSufficientStatisticsResult

### Full particle smoothing and transition information

`full_particle_smoother` traces the complete realized resampling genealogy from each
case's last active step. It needs no transition density, but its empirical full-interval
marginals can exhibit genealogical collapse. `fixed_lag_particle_smoother` instead
conditions through at most the declared number of future steps; it is a bounded-lag
genealogical approximation, not a full smoother.

`particle_backward_smoother` is the density-based full FFBSm alternative. It requires
the transition kernel to expose a normalized `log_prob`; a sampler-only transition is
rejected rather than approximated by a hidden density. It stores normalized backward
kernels and adjacent-particle pair weights. `particle_backward_simulation` uses those
kernels to draw coherent FFBSi paths and retains the sampled particle indices.
Semantic keys include the physical case ID, step, and sample member, so changes to an
unrelated case do not renumber a path.

All three full-result families preserve physical case axes and IDs, schedule masks and
padding, per-step validity/status, model/problem/sequence/input IDs, and method
provenance. Density-based results additionally retain transition `process_id` and
`approximation_id`; genealogical results retain resampling method and policy. Padded
path slots remain invalid rather than becoming observations. Discrete genealogy and
sampled particle indices are nondifferentiable and explicitly use
`ancestry_gradient="stop"`; Phydrax does not provide a hidden differentiable ancestry
surrogate.

`particle_fisher_score` differentiates the stored normalized transition log density
under stop-gradient FFBSm pair weights. It estimates the transition contribution only,
not prior or observation scores, and returns both the transition-parameter PyTree and
flat physical-case scores. Only the kernel's PARAMETER leaves are scored, listed in
`parameter_paths`; FIXED and MODEL_STATE leaves (for example a `fixed_field` noise
scale) are constants and appear as `None` in the score PyTree.
`particle_fisher_information` averages the outer products
of valid physical-case score vectors. Both retain the source smoother and its
process, approximation, model, problem, sequence, and input provenance. These are
particle approximations, not exact observed information.

::: phydrax.uq.full_particle_smoother

---

::: phydrax.uq.ParticleSmootherResult

---

::: phydrax.uq.fixed_lag_particle_smoother

---

::: phydrax.uq.FixedLagParticleSmootherResult

---

::: phydrax.uq.particle_backward_smoother

---

::: phydrax.uq.ParticleBackwardSmootherResult

---

::: phydrax.uq.particle_backward_simulation

---

::: phydrax.uq.ParticleBackwardSimulationResult

---

::: phydrax.uq.particle_fisher_score

---

::: phydrax.uq.ParticleFisherScoreResult

---

::: phydrax.uq.particle_fisher_information

---

::: phydrax.uq.ParticleFisherInformationResult

### Multi-experiment state-space estimation

`StateSpaceExperiment` binds one parameterized problem builder to a named experiment
and an explicit physical case contract. Every evaluation must reproduce the declared
`case_axes`, `case_shape`, and unique `case_ids`. Its exact path selects Kalman or
finite-state likelihood explicitly. Bellman pseudo-likelihood enters through
`StateSpaceLaplaceLikelihood`; conditionally linear particle likelihood enters through
`RaoBlackwellizedFilterLikelihood`. Both are explicit approximate backends and retain
their native filter result and diagnostics. The Rao--Blackwellized backend requires a
`RaoBlackwellizedStateSpaceProblem`; the built-in exact path rejects that problem type
rather than inventing an exact likelihood.

Any Bellman, Rao--Blackwellized, particle, guided-particle, or ensemble backend must
carry a non-exact `likelihood_id`. Approximate likelihoods default to
`transform_safe=False`, so local MAP, global-then-local MAP, and Laplace reject them
before tracing. Set `transform_safe=True` only when the callback and retained backend
are JAX-transform-safe; this is an explicit caller assertion, not an inferred fallback.
Derivative-free global MAP and direct likelihood evaluation remain available otherwise.
There is no silent backend fallback.

`MultiExperimentStateSpaceLikelihood` evaluates each experiment independently, sums
all physical-case log likelihoods, and returns both the flattened per-case vector and
each untouched `ExperimentStateSpaceLikelihood`. Native schedule padding, observation
masks, validity, status, case layout, backend diagnostics, and `input_id` therefore
remain attached to the experiment that produced them. Each record also names the
likelihood and resolved temporal method, approximation, model/problem/sequence IDs,
model and observation discretizations, and any covariance regularization. Experiment
IDs qualify case IDs, so differently shaped experiments compose without treating a
padded slot as data or colliding identities.

`StateSpaceEstimation` places that likelihood into one `PosteriorProblem`; the
parameter prior and bijector Jacobian are added once, while each experiment likelihood
is added once. Its local/global MAP, Laplace, and sampler methods reuse the existing
algorithm results and attach likelihood diagnostics at the selected reference point.
Global initialization remains bounded stochastic search and is not a guarantee of a
global optimum. Failures and approximation provenance are returned, not repaired.

::: phydrax.uq.StateSpaceLaplaceLikelihood

---

::: phydrax.uq.RaoBlackwellizedFilterLikelihood

---

::: phydrax.uq.StateSpaceExperiment

---

::: phydrax.uq.ExperimentStateSpaceLikelihood

---

::: phydrax.uq.MultiExperimentStateSpaceLikelihood

---

::: phydrax.uq.MultiExperimentStateSpaceLikelihoodResult

---

::: phydrax.uq.StateSpaceEstimation

---

::: phydrax.uq.StateSpaceMAPWorkflowResult

---

::: phydrax.uq.StateSpaceLaplaceWorkflowResult

---

The exported composition typing contracts are
`ApproximateStateSpaceLikelihoodResult`, `StateSpaceLikelihoodBackend`,
`StateSpaceLikelihoodFunction`, and `StateSpaceSampler`.

::: phydrax.uq.ApproximateStateSpaceLikelihoodResult

---


::: phydrax.uq.StateSpaceSamplingWorkflowResult

## MAP estimation

`search_map_candidates` performs deterministic screening over an explicitly declared
finite set of unconstrained posterior positions. Candidate points must exactly match
`PosteriorProblem.initial_position` in PyTree structure, trailing leaf shapes, and leaf
dtypes. One `FiniteAxis` may hold complete correlated positions; multiple axes form a
Cartesian product of independently chosen position blocks.

!!! example
    ```python
    import jax.numpy as jnp
    import phydrax as phx


    parameter_space = phx.uq.ParameterSpace(
        jnp.zeros((2,)),
        log_prior=lambda _: jnp.zeros(()),
    )
    problem = phx.uq.PosteriorProblem(
        parameter_space,
        lambda value: -jnp.sum((value - jnp.asarray([1.2, 2.2])) ** 2),
    )
    candidates = phx.optim.FiniteProductSpace(
        phx.optim.FiniteAxis(
            jnp.asarray(
                [
                    [-2.0, -2.0],
                    [1.0, 2.0],
                    [3.0, 3.0],
                ]
            )
        )
    )

    screened = phx.uq.search_map_candidates(
        problem,
        candidates,
        search=phx.optim.FiniteExhaustiveSearch(batch_size=2),
    )
    if not screened.valid:
        raise RuntimeError(screened.termination_reason)

    # Optional continuous local refinement; a separate numerical claim.
    local = phx.uq.find_map(problem, screened.position)
    ```

Each candidate is evaluated once with the complete
`PosteriorProblem.negative_log_density`, including likelihood, prior, bijector
Jacobian, and any parameter-space transformation. The selected constrained
`parameters` are reconstructed only after the finite reduction. A valid result reports
the exact finite minimum, flat and per-axis indices, deterministic axis paths,
candidate signature, and exact attempted/valid/invalid counts. If every candidate is
invalid or nonfinite, `valid=False`, `position=None`, `parameters=None`, indices are
`-1`, and objective and log density are `NaN`; no arbitrary candidate is returned.

Selection is nondifferentiable and the winning position is detached. Use the finite
result as a deterministic coarse initializer only when a subsequent call to `find_map`
is required. The finite guarantee does not extend to positions outside the catalog.
`export_result` stores both valid and all-invalid candidate-search evidence as
`map_candidate_search`, excluding the live `PosteriorProblem` and search object while
retaining method, layout, signature, and count provenance.

`search_map` provides two bounded initializers in unconstrained posterior-position
coordinates. `DifferentialEvolutionSearch` preserves final-population and generation
evidence. `GaussianProcessBayesianOptimization` is the canonical q=1 continuous
consumer for `search_map`; its `BayesianOptimizationMAPResult` embeds every
evaluation, proposal kind, acquisition estimate/error, kernel-fit result, and root
key. Neither archive is a posterior sample, convergence certificate, or stationarity
claim. Local stationarity remains a separate `find_map` responsibility.

The MAP adapter constructs the continuous BO domain from the declared position
bounds and rejects q-batches larger than one. Surrogate noise remains explicit in
the shared `GaussianProcessLikelihoodState`; no MAP-only surrogate configuration,
fallback registry, or compatibility alias remains.

::: phydrax.uq.search_map_candidates

---

::: phydrax.uq.MAPCandidateSearchResult

---


::: phydrax.uq.search_map

---

::: phydrax.uq.MAPSearchResult

::: phydrax.uq.GaussianProcessBayesianOptimization

---

::: phydrax.uq.BayesianOptimizationMAPResult

---

---

`find_map` records only accepted iterates in `objective_history`. If its
strong-Wolfe search cannot accept a step, it stops at the last accepted point:
`line_search_failed` means at least one candidate was finite;
`non_finite_evaluation` means none was. Trial evaluations are still included in
`objective_evaluations`.

::: phydrax.uq.find_map

---

::: phydrax.uq.MAPResult
    options:
        members:
            - compilation_seconds
            - execution_seconds
            - mean_step_seconds

---

::: phydrax.uq.MAPConvergenceError

### Parameter bijectors

::: phydrax.uq.IdentityBijector

---

::: phydrax.uq.ExpBijector

---

::: phydrax.uq.SigmoidIntervalBijector
    options:
        members:
            - __init__

## MCMC

::: phydrax.uq.sample_nuts

---

::: phydrax.uq.sample_hmc

---

### Fixed-step stochastic-gradient MCMC

`sample_sgld` and `sample_sgnht` consume deterministic `MinibatchSource` epochs
through a shared fixed-step runtime. They return approximate, unadjusted production
draws: burn-in is discarded, but no Metropolis correction or automatic step-size
adaptation is implied. Report step-size sensitivity and compare with NUTS or Laplace
on a tractable reference before interpreting these draws quantitatively.

::: phydrax.uq.sample_sgld

---

::: phydrax.uq.sample_sgnht

---

::: phydrax.uq.build_sgmcmc_control_variate

---

::: phydrax.uq.SGMCMCControlVariate

---

::: phydrax.uq.SGMCMCResult
    options:
        members:
            - num_chains
            - num_draws
            - batch_fraction
            - source_configuration
            - predict
            - predict_observations
            - mixing_report

---

::: phydrax.uq.SGMCMCDiagnostics

---

::: phydrax.uq.SGMCMCMixingThresholds
    options:
        members:
            - __init__

---

::: phydrax.uq.SGMCMCMixingReport
    options:
        members:
            - raise_for_failure
            - as_dict

---

::: phydrax.uq.SGMCMCMixingError



### Flow-assisted NUTS

::: phydrax.uq.sample_flow_nuts

---

::: phydrax.uq.FlowNUTSConfig
    options:
        members:
            - __init__
            - as_dict

---

::: phydrax.uq.FlowNUTSResult
    options:
        members:
            - predict
            - predict_observations
            - convergence_report

---

::: phydrax.uq.MCMCResult
    options:
        members:
            - predict
            - predict_observations
            - convergence_report


### Posterior compression

::: phydrax.uq.thin_posterior

---

::: phydrax.uq.SteinThinning

---

::: phydrax.uq.PosteriorCoreset
    options:
        members:
            - predict
            - predict_observations
---

::: phydrax.uq.MCMCChainWarmup

---

::: phydrax.uq.MCMCDiagnostics

::: phydrax.uq.MCMCConvergenceThresholds

---

::: phydrax.uq.MCMCConvergenceReport
    options:
        members:
            - raise_on_failure
            - as_dict

---

::: phydrax.uq.MCMCConvergenceError

## Laplace approximation

Structured `diagonal` curvature retains only the Hessian diagonal and posterior
diagonal precision, using O(d) storage. `lanczos` and `lobpcg` retain curvature
eigenpairs and a scalar baseline precision, using O(d r + r) storage; covariance
and scale actions include the prior contribution in the orthogonal complement.
Only `full` retains dense curvature and precision matrices. Gaussian whitening
applies covariance as `S Pz⁻¹ S*` and sampling scale as `S Pz⁻¹/²`.

Structured result archives use the current route-specific array leaves: absent
matrices, diagonals, and spectral arrays are `None`, not dense aliases or empty
placeholder arrays. Posterior state adds `diagonal_precision` and
`baseline_precision` and removes `eigenvectors`; the curvature state owns the
spectral basis. Archive leaf layouts and fingerprints intentionally change;
historical templates are not compatible with this representation.

::: phydrax.uq.fit_laplace

---

::: phydrax.uq.LaplaceResult
    options:
        members:
            - sample_unconstrained
            - sample
            - predict
            - linearized_predict
            - physical_covariance
            - physical_correlation
            - predict_observations

---

::: phydrax.uq.StructuredLaplaceResult
    options:
        members:
            - covariance_vector_product
            - physical_covariance_vector_product
            - sample_unconstrained
            - sample
            - predict
            - linearized_predict
            - predict_observations

---

::: phydrax.uq.LaplaceCurvatureError

::: phydrax.uq.GaussianPriorWhitening
    options:
        members:
            - from_parameter_space
            - whiten
            - unwhiten
            - whiten_vector
            - unwhiten_vector

## Pathfinder

`optimization_steps` counts accepted L-BFGS steps, not the initial position or
padded trajectory entries. An initial position already at the gradient tolerance
can yield a valid approximation with zero optimization steps.

::: phydrax.uq.fit_pathfinder

---

::: phydrax.uq.PathfinderResult
    options:
        members:
            - sample_approximation
            - predict
            - predict_observations

## Nested sampling

`sample_nested` executes one fixed-capacity `NestedSamplingPlan` over the normalized
prior and deterministic physical likelihood of a `PosteriorProblem`. Its variable-live
quadrature records the live count at every death. The composed constrained-prior
transition includes directional or coordinate slice updates, exact union-density
ellipsoid independence MH, a frozen affine-flow independence MH update, asymmetric
gradient MALA, finite-support Gibbs, and wrapped periodic slice updates. Every proposed
or recycled state is revalidated against the hard current contour.

`NestedSamplingCapacity` fixes all live, dead, likelihood-evaluation, dynamic-batch,
ellipsoid-cluster, and phantom storage. `NestedPriorPlan` must classify every
`jax.tree_util.keystr` leaf exactly; periodic and finite coordinates must be declared
explicitly. `rejection_fallback=True` is the only route that enables exact
constrained-prior rejection after a prepared kernel fails or does not move.

Checkpoint archives persist the structural plan identity, root key, live and dead
arrays, birth contours, phantom ring, frozen proposal geometry, adaptation counters,
and quadrature cursor. Resuming with a changed problem, plan, topology, capacity,
tolerance, or key fails compatibility validation. Returned quadrature samples are
weighted and dependent; use `posterior_measure()` to preserve those semantics or
`resample_posterior(...)` for equal-weight draws. `diagnostic_report()` includes
per-branch attempt/acceptance evidence. Capacity evidence does not certify mode
discovery, ellipsoid enclosure, flow overlap, or total evidence error.

::: phydrax.uq.sample_nested

---

::: phydrax.uq.NestedSamplingPlan

---

::: phydrax.uq.NestedSamplingCapacity

---

::: phydrax.uq.NestedPriorPlan

---

::: phydrax.uq.NestedProposalPlan

---

::: phydrax.uq.DynamicNestedPolicy

---

::: phydrax.uq.PeriodicNestedCoordinate

---

::: phydrax.uq.PreparedNestedState

---

::: phydrax.uq.PreparedNestedProposalState

---

::: phydrax.uq.PreparedNestedAdaptationState

---

::: phydrax.uq.PhantomNestedState

---

::: phydrax.uq.NestedSamplingResult
    options:
        members:
            - converged
            - num_samples
            - resample_posterior
            - posterior_measure
            - predict
            - predict_observations
            - diagnostic_report

---

::: phydrax.uq.NestedSamplingDiagnostics
    options:
        members:
            - passed
            - as_dict

---

::: phydrax.uq.nested_sampling_status_name

## Tempered SMC

Tempered SMC chooses each temperature increment on the same resampled, moved
ensemble it reweights. A `-inf` likelihood has zero weight at positive
temperature. If no positive temperature increment satisfies `target_ess`, or
the stage has no finite likelihood mass, sampling raises without committing
the failed stage to a checkpoint.

::: phydrax.uq.sample_tempered_smc

---

::: phydrax.uq.TemperedSMCResult
    options:
        members:
            - predict
            - predict_observations

## Conditional SMC and particle MCMC

`conditional_particle_filter` preserves one reference trajectory while running the
ordinary state-space transition and observation contracts. Ancestor sampling is
explicit. `particle_gibbs` alternates conditional filtering and coherent path draws.
`particle_marginal_metropolis_hastings` uses an unbiased particle likelihood estimate
inside a parameter proposal and reports every filter evaluation, acceptance decision,
and failure. Both algorithms retain the seed lineage required to replay their
auxiliary randomness.

::: phydrax.uq.conditional_particle_filter

---

::: phydrax.uq.particle_gibbs

---

::: phydrax.uq.ParticleGibbsResult

---

::: phydrax.uq.particle_marginal_metropolis_hastings

---

::: phydrax.uq.ParticleMarginalMetropolisHastingsResult

## Ensemble Kalman inversion

::: phydrax.uq.fit_eki

---

::: phydrax.uq.EnsembleKalmanResult
    options:
        members:
            - ensemble_size
            - mean
            - unconstrained_mean
            - predict
            - predict_observations

---

::: phydrax.uq.EnsembleKalmanDiagnostics

---

::: phydrax.uq.EnsembleKalmanConvergenceError

---

::: phydrax.uq.posterior_problem_from_solver_objective

## Checkpoints and result interchange

::: phydrax.uq.export_result

---

::: phydrax.uq.read_result_archive

---

::: phydrax.uq.UQResultArchive
    options:
        members:
            - array
            - tree

---

::: phydrax.uq.to_arviz

---

::: phydrax.uq.CheckpointError

---

::: phydrax.uq.CheckpointCompatibilityError

---

::: phydrax.uq.CheckpointCorruptionError

## Gaussian-process discrepancy

Scalar GP models separate observations from the covariance/noise state. A
`GaussianProcessLikelihoodState` contains one shared `phydrax.kernels` expression,
observation-noise scale, and numerical factorization jitter. Pass a state explicitly
to likelihood, factorization, and conditioning calls. Fixed states can be factored
once; a state callback on `GaussianProcessMarginalLikelihood` keeps kernel and noise
parameters differentiable posterior leaves.

Exact scalar execution uses `ExactGaussianProcessExecutionPolicy` through
`GaussianProcessLikelihoodState.execution`. Its defaults bound explicit
kernel/score tiles to 64 MiB and retained native factor/evidence payloads to
512 MiB. Dense covariance and factor preparation remain quadratic; opaque
backend/compiler scratch and arbitrary kernel internals are not covered by the
tile budget. Insufficient capacity refuses rather than selecting an approximation.
The normalized model likelihood and kernel fitting use exact, checkpointed score
contractions over bounded inverse-column solves. Residual-only differentiation
does not compute covariance-score contractions. This is not a stochastic trace
estimate or an action-projected ELBO.

`ExactGaussianProcessFactor.factorization` is a native `PreparedFactorization`;
`evidence` retains native solve status and diagnostics. The former raw `cholesky`
field is removed. The factor retains the original covariance as well as its
factor and evidence; `factor_storage_elements` and `factor_storage_bytes` account
for those distinct numerical payloads, excluding the observation design and
likelihood-state parameters. This changes exact-factor and likelihood-state
PyTree/fingerprint representations: reprepare artifacts, not old tree templates.

For a fixed residual and changing queries, prepare only the mean:

```python
factor = discrepancy.factor(state=state)
predict_mean = phx.uq.prepare_gaussian_process_mean(
    factor,
    discrepancy.residual(physical_mean),
    max_workspace_bytes=1024 * 1024,
)
latent_mean = predict_mean(query_points)
```

The result has no covariance or variance API. Exact prediction retains kernel,
training points, coefficients, and solve status; finite-feature prediction retains
feature coefficients; FITC prediction retains inducing points and coefficients.
`retained_storage_bytes` includes kernel leaves and status. Query blocks are
checkpointed, with workspace accounting for explicit kernel/features, query rows,
and block means, not caller inputs, final outputs, or kernel-internal scratch.
For JIT use `jax.jit(lambda predictor, points: predictor(points))` with the artifact
as a dynamic argument, or Equinox filtered transformations. JAX JVPs and gradients
differentiate preparation and query coordinates; build a new predictor whenever
the residual or covariance changes. For fixed queries and changing residuals,
continue to reuse `GaussianProcessConditioner`.

`GaussianProcessLikelihoodState(conditioning=phx.linalg.ConditionTargetPolicy(
1e6))` explicitly transforms the complete observation covariance, including
noise and jitter. `factor.regularization` records the applied diagonal,
normalization scales, ideal spectral bound, and tolerance-aware condition
evidence. The target concerns diagonal-normalized coordinates, not the raw
covariance. The numerical evidence may exceed the ideal target near singularity;
inspect it rather than asserting a certified target from finite outputs.
Native PSD verification performs an additional dense eigendecomposition.
Scaling and nugget sensitivities are differentiated; Gershgorin ties and absolute
values retain their piecewise derivative conventions. This is a model change,
never an implicit repair. Conditioned finite-feature models use the dense exact
route. Explicit finite-feature factors, FITC, action-projected, classification,
and Bayesian-optimization routes refuse this unsupported policy.

::: phydrax.uq.ExactGaussianProcessExecutionPolicy

::: phydrax.uq.GaussianProcessMeanPredictor

::: phydrax.uq.prepare_gaussian_process_mean

The phase-separated reference comparison is
`JAX_ENABLE_COMPILATION_CACHE=false python -m benchmarks.exact_gp_execution`.
It includes the old conditioner with only its mean returned, permitting compiler
dead-output elimination, and separately measures preparation, likelihood,
hyperparameter gradients, changing-query means, and query gradients.

The execution design follows the storage-lifetime and contracted-derivative ideas
in [Marchildon, GpFlash (2026)](https://arxiv.org/abs/2610.16861).
Phydrax uses its own kernels, differentiation, linear algebra, and evidence
contracts; no external GP runtime or cache format is required.

Computation-aware GP actions use exact covariance products for Lanczos, conjugate
gradient, and Gauss–Seidel. `GaussianProcessComputationPolicy.max_workspace_bytes`
defaults to 64 MiB. Kernel tiles contain
`min(n_left, floor(budget / ((n_right + m) * itemsize)))` rows for m action columns;
a budget that cannot hold one row and its action output refuses before evaluation.
When the full block fits, the kernel is evaluated once as a block and multiplied
directly, without a row-loop wrapper. Iterative actions retain that kernel once
per resolve when `n * (n + 1) * itemsize` fits the budget, instead of rebuilding it
at each Krylov iteration. With float64 observations at n=128, 256, and 512, the
default therefore uses a full tile (including for the variational K·S product).
Above the budget, exact bounded kernel-row products remain matrix-free.
Gauss–Seidel uses the kernel diagonal plus observation variance for each pivot.
When the covariance is retained, Gauss–Seidel gathers its pivot diagonal and
column directly instead of recomputing them or multiplying by a unit vector.
Actions and projected features retain O(n m) storage; any retained n-by-n kernel
is admitted under the same workspace budget. The action-whitened variational ELBO
accepts the same `computation` policy. Direct action-policy `resolve()` calls accept
`max_workspace_bytes` (64 MiB) and `checkpoint_kernel_blocks` (default `True`).
Computation-aware factors forward both settings; checkpointing recomputes tiled
kernel intermediates during differentiation. A budget-admitted retained kernel
is shared by all iterations rather than checkpointed per iteration.

If the kernel exposes the `AbstractFiniteFeatureKernel` capability and its rank is
strictly smaller than the observation count, `ExactGaussianProcessDiscrepancy.factor`
selects `FiniteFeatureGaussianProcessFactor` automatically. Supported amplitudes,
finite sums, and input transforms preserve that capability. Products and general
scales remain on the conservative dense path unless they declare an exact feature
factorization. Equal or larger feature rank also uses the dense path. Both paths
implement the same declared covariance and expose comparable log-probability,
conditioning, and storage diagnostics.

Scalar value-observation GPs accept any design rank declared by
`state.kernel.input_ndim`. A signature-kernel observation design is
`(observation, knot, channel)`; inducing and query paths may use different knot
counts when the kernel supports rectangular cross-evaluation. Exact and FITC
factorizations preserve these axes and return one scalar latent value per
leading design row.

```python
import jax.numpy as jnp
import phydrax as phx

time = jnp.linspace(0.0, 1.0, 6)
path = jnp.stack((time, time**2), axis=-1)
paths = jnp.stack((path, -path, 0.5 * path, 1.5 * path))
observations = paths[:, -1, 0]
physical_mean = jnp.zeros_like(observations)
query_time = jnp.linspace(0.0, 1.0, 4)
query_path = jnp.stack((query_time, query_time**2), axis=-1)
query_paths = jnp.stack((query_path, -query_path))
path_kernel = phx.kernels.SignaturePDEKernel(
    phx.kernels.LinearKernel(),
    polynomial_order=5,
)
model = phx.uq.ExactGaussianProcessDiscrepancy(paths, observations)
state = phx.uq.GaussianProcessLikelihoodState(
    kernel=path_kernel,
    noise_scale=0.05,
)
conditioned = model.condition(
    physical_mean,
    query_paths,
    state=state,
    output_dim="trajectory",
)
```

Coordinate-functional path observations use the same `FunctionalDesign` route.
They differentiate only the finite coordinates of a fixed-capacity array path.
Knot count, padding validity, path topology, and time augmentation remain explicit
epoch/preprocessing decisions; this is not a Fréchet derivative on continuous paths.

::: phydrax.uq.GaussianProcessLikelihoodState

---

::: phydrax.uq.ExactGaussianProcessDiscrepancy
    options:
        members:
            - __init__
            - residual
            - factor
            - log_marginal_likelihood
            - condition

---

::: phydrax.uq.ExactGaussianProcessFactor
    options:
        members:
            - __init__
            - factor_storage_elements
            - log_probability
            - conditioner
            - condition

---

::: phydrax.uq.FiniteFeatureGaussianProcessFactor
    options:
        members:
            - factor_storage_elements
            - log_probability
            - conditioner
            - condition

---

::: phydrax.uq.SparseGaussianProcessDiscrepancy
    options:
        members:
            - __init__
            - from_evenly_spaced_subset
            - residual
            - factor
            - log_marginal_likelihood
            - condition

---

::: phydrax.uq.SparseGaussianProcessFactor
    options:
        members:
            - __init__
            - factor_storage_elements
            - log_probability
            - conditioner
            - condition

---

::: phydrax.uq.GaussianProcessConditioner
    options:
        members:
            - condition

---

::: phydrax.uq.GaussianProcessCondition
    options:
        members:
            - sample
            - predictive_field

### Computation-aware Gaussian processes

Computation-aware factors condition on a native fixed-capacity linear action
operator and retain unresolved prior directions. Fixed, block-sparse, and
pseudo-input policies remain available. Lanczos, conjugate-gradient, and
Gauss-Seidel policies execute fixed scans and report active, convergence, residual,
breakdown, and selected-coordinate evidence. CG and Gauss-Seidel depend on the
physical residual, so reusable `factor()` rejects them; `condition()` and `elbo()`
resolve them for the supplied residual.

Functional and multi-output discrepancies expose `computation_factor` and
`computation_condition` without changing their native result layouts.
`ComputationAwareSparseVariationalGaussianProcessELBO` subclasses the UQI sparse
variational ELBO, consumes `SparseVariationalGaussianState` and weighted
`LikelihoodBatch.estimator_weights`, and counts the global KL once. It is distinct
from Gaussian computation-aware conditioning and FITC.

::: phydrax.uq.AbstractGaussianProcessActionPolicy

---

::: phydrax.uq.FixedGaussianProcessActionPolicy
    options:
        members:
            - __init__

---

::: phydrax.uq.BlockSparseGaussianProcessActionPolicy
    options:
        members:
            - __init__
            - from_random

---

::: phydrax.uq.PseudoInputGaussianProcessActionPolicy
    options:
        members:
            - __init__


---

::: phydrax.uq.LanczosGaussianProcessActionPolicy

---

::: phydrax.uq.ConjugateGradientGaussianProcessActionPolicy

---

::: phydrax.uq.GaussSeidelGaussianProcessActionPolicy

---

::: phydrax.uq.ComputationAwareSparseVariationalGaussianProcessELBO
---

::: phydrax.uq.GaussianProcessComputationPolicy
    options:
        members:
            - __init__

---

::: phydrax.uq.ComputationAwareGaussianProcessDiscrepancy
    options:
        members:
            - __init__
            - residual
            - factor
            - elbo
            - condition

---

::: phydrax.uq.ComputationAwareGaussianProcessFactor
    options:
        members:
            - __init__
            - factor_storage_elements
            - elbo
            - latent_moments
            - conditioner
            - condition

---

::: phydrax.uq.ComputationAwareGaussianProcessConditioner
    options:
        members:
            - storage_elements
            - condition

---

::: phydrax.uq.ComputationAwareGaussianProcessDiagnostics

---

::: phydrax.uq.ComputationAwareGaussianProcessELBO
    options:
        members:
            - __init__
            - per_case_log_prob
            - log_prob

### Mixed constrained q-batch Bayesian optimization

`BayesianOptimizationDomain` combines an explicitly bounded continuous PyTree
with optional `FiniteProductSpace` categorical axes; integer-valued floats are
never reinterpreted as categories. The scalar
`GaussianProcessBayesianOptimization` scores a fixed pool of candidate tuples
with common-random-number Monte Carlo q-expected improvement. Declared pending
points receive sampled fantasy observations; each fantasy conditions the
candidate joint Gaussian before qEI is sampled. Constraint GPs use the same
pending-fantasy conditioning and gate sampled improvement; before a feasible
observation exists the proposal is explicitly feasibility-first.

Acquisition standard errors, fantasy keys, invalid evaluations, exact objective
counts, and kernel-fit evidence are retained. Candidate selection, category
choice, and epoch refits are discrete, and budget exhaustion is not a
global-optimality certificate.

::: phydrax.uq.BayesianOptimizationDomain

---

::: phydrax.uq.BayesianOptimizationProblem

---

::: phydrax.uq.GaussianProcessBayesianOptimization

---

::: phydrax.uq.GaussianProcessKernelFitPolicy

---

::: phydrax.uq.bayesian_optimize

#### Correlated constrained noisy qHVI

`MultiObjectiveBayesianOptimizationProblem(objective, domain, *,
objective_names, directions, scales, reference, constraints=(),
validity=None, pending=())` is the vector-valued counterpart. It supports
exactly two or three objectives. The keyed objective returns one real vector in
`objective_names` order; each keyed constraint returns one scalar
inequality \(g(x)\leq0\). `directions` may mix `"min"` and `"max"`, while
strictly positive physical `scales` and the physical-unit `reference` define a
fixed dimensionless minimization geometry. They do not rescale the observation
model. A `validity(point)` guard can prevent an invalid physical call; a
nonfinite attempted observation remains in the archive but is excluded from GP
training.

`GaussianProcessMultiObjectiveBayesianOptimization(max_evaluations, *,
objective_surrogate, constraint_surrogates=(), ...)` requires one
`MultiOutputGaussianProcessLikelihoodState` whose output names/order match the
problem and whose output-layout noise scales describe the original physical
observations. Its multi-output kernel preserves objective correlation. Each
constraint instead has its own scalar `GaussianProcessLikelihoodState`;
constraint GPs are independent of one another and of the objective GP.

The acquisition is seeded Monte Carlo q-hypervolume improvement over a finite
pool of candidate tuples. At each epoch it jointly samples latent objective
values for the valid observed training locations and every declared pending
location. This sampled union is the attained baseline: pending points are not
merely conditioning locations, are not physically evaluated by the run, and
suppress duplicate proposals. Candidate draws are conditioned on the same
baseline draws, preserving their correlation. Observation noise participates
in the data likelihood but is not added to latent baseline or candidate
fantasies.

Constraint fantasies define feasibility separately for every baseline and
candidate member. An infeasible historical point does not remove other
baseline boxes, and an infeasible member of a q-tuple does not discard the
improvement contributed by its feasible siblings. qHVI is averaged over the
shared fantasies and returned with its Monte Carlo standard error.

All plan capacities are refusal limits, not truncation policies. Training,
pending, baseline, hypervolume-point, owned-byte, and hypervolume-work limits
are checked before candidate generation or any physical objective call.
`estimated_peak_bytes` bounds numeric arrays owned by the algorithm, excluding
the JAX allocator and executable cache; `hypervolume_work_bound` reflects the
exact 2-D or 3-D attained-set calculations. Latent PSD sampling uses the
declared relative `psd_tolerance` as a rank threshold and adds no hidden jitter;
only the likelihood states' declared jitter regularizes observed-data
factorizations.

`multiobjective_bayesian_optimize(problem, plan, key)` returns every attempted
observation, feasibility flag, key, acquisition estimate/error, resource
count, pending identity, and work identity. Its `observed_pareto_*` fields retain
the raw physical values and points selected from finite, feasible, noisy
observations in the canonical geometry; `observed_hypervolume` is measured in
that signed, scaled dimensionless frame. Neither is a posterior latent front,
noise-free physical front, or global-optimum certificate;
`globally_optimal` is always false. Use
independent physical re-evaluation when a noise-free reported front is
required.

::: phydrax.uq.MultiObjectiveBayesianOptimizationProblem

---

::: phydrax.uq.GaussianProcessMultiObjectiveBayesianOptimization

---

::: phydrax.uq.MultiObjectiveBayesianOptimizationObservation

---

::: phydrax.uq.MultiObjectiveBayesianOptimizationResult

---

::: phydrax.uq.multiobjective_bayesian_optimize

### Correlated outputs

`MultiOutputDesign` stores one flat row per observed point/channel pair. Construct it
from dense values with an explicit mask for heterotopic data. Output covariance is
represented only through PSD-preserving `Coregionalization` factors. ICM uses one
spatial kernel; LMC combines multiple spatial kernels and coregionalizations.

::: phydrax.uq.MultiOutputDesign
    options:
        members:
            - from_dense
            - flatten
            - dense

---

::: phydrax.uq.Coregionalization

---

::: phydrax.uq.AbstractMultiOutputKernel

---

::: phydrax.uq.IntrinsicCoregionalizationKernel

---

::: phydrax.uq.LinearModelCoregionalizationKernel

---

::: phydrax.uq.MultiOutputGaussianProcessLikelihoodState

---

::: phydrax.uq.MultiOutputGaussianProcessDiscrepancy
    options:
        members:
            - __init__
            - from_dense
            - residual
            - log_marginal_likelihood
            - condition

---

::: phydrax.uq.MultiOutputGaussianProcessCondition
    options:
        members:
            - dense_mean
            - dense_variance
            - sample
            - predictive_field

### Linear-functional observations

Functional GP designs mix value, partial-derivative, directional-derivative, and
Laplacian blocks in one covariance system. Operator coefficients may be dynamic JAX
values. The shared spatial kernel's derivative certificate is checked against every
block. Supplying `inducing_design` on the likelihood state selects interdomain FITC;
omitting it selects exact inference.

::: phydrax.uq.LinearDifferentialFunctional

---

::: phydrax.uq.FunctionalObservationBlock

---

::: phydrax.uq.FunctionalDesign
    options:
        members:
            - from_inputs
            - flatten
            - split

---

::: phydrax.uq.value_functional

---

::: phydrax.uq.partial_derivative_functional

---

::: phydrax.uq.directional_derivative_functional

---

::: phydrax.uq.laplacian_functional

---

::: phydrax.uq.path_value_functional

---

::: phydrax.uq.path_partial_derivative_functional

---

::: phydrax.uq.path_directional_derivative_functional

---

::: phydrax.uq.functional_kernel_matrix

---

::: phydrax.uq.functional_kernel_diagonal

---

::: phydrax.uq.FunctionalGaussianProcessLikelihoodState

---

::: phydrax.uq.FunctionalGaussianProcessDiscrepancy
    options:
        members:
            - residual
            - log_marginal_likelihood
            - condition
            - computation_factor
            - computation_condition

---

::: phydrax.uq.FunctionalGaussianProcessCondition
    options:
        members:
            - split_mean
            - split_variance
            - sample

### Inducing-point selection

::: phydrax.uq.select_inducing_points

---

::: phydrax.uq.InducingPointSelection
### Identifiability gates

::: phydrax.uq.discrepancy_identifiability_report

---

::: phydrax.uq.DiscrepancyIdentifiabilityThresholds

---

::: phydrax.uq.DiscrepancyIdentifiabilityReport
    options:
        members:
            - raise_on_failure
            - as_dict

## Stochastic neural inference

## Dropout

::: phydrax.nn.layers.Dropout
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.layers.inference_mode

## Ensembles

::: phydrax.uq.HomogeneousFunctionEnsemble
    options:
        members:
            - __init__
            - from_factory
            - from_members
            - predict
            - predict_many
            - predict_operator

---

::: phydrax.uq.HeterogeneousFunctionEnsemble
    options:
        members:
            - __init__
            - predict
            - predict_many
            - predict_operator

---

::: phydrax.uq.fit_ensemble

---

::: phydrax.uq.EnsembleMemberDiagnostics

---

::: phydrax.uq.EnsembleFitResult

---

::: phydrax.uq.EnsembleFitError

## Randomized priors

::: phydrax.uq.FrozenModel
    options:
        members: []

---

::: phydrax.uq.RandomizedPriorModel
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.uq.randomized_prior_ensemble

## Variational posterior inference

`fit_variational` minimizes reverse KL in the unconstrained coordinates of a
`PosteriorProblem`. The target therefore includes the physical prior and each
bijector Jacobian exactly once. `MeanFieldGaussianFamily` is the default normalized
family. It is scalable but cannot represent posterior correlation or disconnected
modes and commonly underestimates uncertainty.

`fit_flow_variational` first obtains a mean-field approximation, initializes a
native affine-coupling distribution from its draws, and then optimizes the flow
against the target density. This reverse-KL objective is distinct from the
sample maximum-likelihood objective used by flow-assisted NUTS.
`ContinuousFlowLaw` is a different, solver-backed probability-law adapter. It is
restricted to small full-dimensional real Euclidean events and computes exact
state-Jacobian divergence. `estimate_continuous_flow_log_prob` uses keyed
Hutchinson probes and reports their Monte Carlo error, but that estimate is not
an exact normalized density and must not be used as an ordinary Metropolis
acceptance target. Native finite-dimensional coupling flows own variational and
proposal density semantics.


Both results retain unconstrained and physical draws, target and family log
densities, ELBO and gradient histories, deterministic root-key lineage, portable
checkpoint state, prediction methods, memory, duration, and approximation identity.

Each optimization step is one attempt of the shared accepted-update training
kernel with `MODEL` root authority and one data-fit objective. Reparameterization
draws are addressed by the attempt cursor, so a resumed run continues the exact
stream of the uninterrupted run. A nonfinite step is rolled back, never committed,
and raises `FloatingPointError`. `fit_variational` checkpoints are shared training
kernel checkpoints (a directory with a manifest and a content-addressed state
file) that bind the kernel identity, Adam state, cursors, root key, recorded
histories, and the problem compatibility contract; checkpoints written by earlier
layouts fail closed.

::: phydrax.uq.MeanFieldGaussianFamily

---

::: phydrax.uq.VariationalConfig

---

::: phydrax.uq.VariationalResult

---

::: phydrax.uq.fit_variational

---

::: phydrax.uq.FlowVariationalConfig

---

::: phydrax.uq.FlowVariationalFamily

---

::: phydrax.uq.fit_flow_variational

## Full-path and amortized state-space inference

`state_space_path_log_density` evaluates a normalized latent path containing the
initial state followed by one state per observation step. It returns initial,
transition, and observation terms separately. Inactive padded steps contribute zero
and must preserve their predecessor exactly.

`GaussianMarkovVariationalFamily` is a normalized directed Gaussian Markov path
with dense affine transitions and diagonal innovations.
`fit_state_space_variational` is the fixed-model full-path reference.
`AmortizedGaussianMarkovFamily` replaces case-specific free parameters with one
shared bidirectional context encoder and can be rebound to a compatible observation
sequence without retraining.

`fit_buffered_state_space_variational` samples fixed-length target intervals.
`StateSpaceWindowPlan` records exact edge inclusion probabilities; target terms use
inverse-inclusion weights. Left and right buffers control only encoder context.
This remains an explicitly identified approximation because its boundary states are
provided by the amortized family rather than an exact full-data smoother.
Each step is one training-kernel attempt: the target window is addressed by the
accepted-update cursor and the path draws by the attempt cursor. A nonfinite step
rolls back and raises `FloatingPointError`.

::: phydrax.uq.StateSpacePathLogDensity

---

::: phydrax.uq.GaussianMarkovVariationalFamily

---

::: phydrax.uq.fit_state_space_variational

---

::: phydrax.uq.AmortizedGaussianMarkovFamily

---

::: phydrax.uq.fit_amortized_state_space_variational

---

::: phydrax.uq.StateSpaceWindowPlan

---

::: phydrax.uq.BufferedStateSpaceVariationalResult

---

::: phydrax.uq.fit_buffered_state_space_variational

## Causal fixed-trajectory HMC

`sample_hmc(..., trajectory_method="causal")` keeps native Phydrax warmup, momentum
generation, energy evaluation, momentum flip, and Metropolis decision unchanged.
Only the fixed-length velocity-Verlet trajectory is solved through the causal
nonlinear recurrence. Production supports adapted diagonal inverse mass matrices
and capped dense positive-definite inverse masses with `dense-exact`
linearization. Pair-Hutchinson remains diagonal-only and incompatible combinations
fail before production. Static leapfrog counts, explicit trajectory blocking, and
direct residual gates remain mandatory.

Every causal block or dynamic-tree step must pass the direct recurrence residual
gate before ordinary Metropolis or NUTS multinomial selection. `failure_policy="raise"`
is the default; an explicit HMC sequential fallback remains recorded in
`CausalHMCDiagnostics`. `sample_nuts(..., trajectory="causal")` uses
`CausalNUTSConfig` with a fixed `2**max_num_doublings` trajectory capacity and
ordinary generalized U-turn selection over only certified states.

A passed residual gate controls trajectory-solve error; by itself it is not a
proof that a tolerance-stopped causal proposal preserves volume or satisfies
detailed balance exactly. Use sequential trajectory execution when exact
leapfrog transitions rather than residual-controlled approximations are required.

`CausalHMCConfig(adjoint=phx.nonlinear.CausalAdjointPolicy("action-scan"))`
forwards the exact low-memory implicit derivative route to every trajectory block;
`"checkpointed-action-scan"` is also selectable. The default remains byte-admitted
`"dense-associative"` and names these alternatives when it refuses. This derivative
selector does not alter the velocity-Verlet primal, RNG addresses, or Metropolis
decision. Kernel receipts expose `info.causal_adjoint`, and sampled results retain
the policy as `result.causal_config.adjoint` (or the recurrence field for NUTS).
The serialized causal configuration includes route and policy identity, so
checkpoint/configuration identity intentionally distinguishes these choices.

::: phydrax.uq.CausalHMCConfig

---

::: phydrax.uq.CausalNUTSConfig

---

::: phydrax.uq.CausalHMCDiagnostics

## Particle genealogical scores and stochastic gradients

`particle_genealogical_score` propagates normalized prior, transition, and
observation score increments through realized stopped-gradient ancestry. Its stored
state scales as `O(TN)`, unlike the existing density-based pair smoother's
`O(TN²)` score. The lower cost trades for greater resampling and genealogy variance;
the existing Fisher score remains available. As for the Fisher score, only PARAMETER
leaves of the prior, transition, and observation are scored (`parameter_paths`); for
example `GaussianObservationModel`'s FIXED covariance and `GaussianStatePrior`'s
derived sampling factor are excluded.

`ParameterizedStateSpaceProblem` binds unconstrained global coordinates into the
existing `StateSpaceStepContext.args` contract without defining a second model
hierarchy. `ParticleGenealogicalGradientEstimator` uses its complete-sequence
particle score plus the exact parameter prior and can drive `sample_sgld` or
`sample_sgnht` through the common `AbstractStochasticGradientEstimator` interface.
The existing autodiff minibatch estimator remains the default and replay-compatible.

Buffered particle SG-MCMC requires a prepared
`ExactStateSpaceBoundaryCorrection` or evidenced `ParticleBoundaryCorrection`.
Only additive score terms in the sampled target interval receive inverse-inclusion
weights; context terms are conditioning state and are never counted twice.
Finite-particle/finite-buffer corrections remain approximate and fail ESS and
paired-buffer gates unless the plan explicitly accepts that approximation label.

::: phydrax.uq.ParticleGenealogicalScoreResult

---

::: phydrax.uq.particle_genealogical_score

---

::: phydrax.uq.ParameterizedStateSpaceProblem

---

::: phydrax.uq.AbstractStochasticGradientEstimator

---

::: phydrax.uq.ParticleGenealogicalGradientEstimator

## Calibrated MC dropout

`sample_mc_dropout_predictive` assigns one semantic key to each coherent
whole-function draw. The result is an uncalibrated diagnostic, not a posterior
sample. `MCDropoutCalibration.fit` consumes only a caller-declared held-out split
and supports Gaussian scale calibration, normalized split conformal intervals, and
whole-field max-score conformal bands. Active zero or nonfinite scales, empty
splits, and geometry mismatches fail closed. Evidence records the split identity,
draw and calibration counts, empirical held-out coverage, width, and the bounded
`mc_dropout_heldout_calibrated` approximation label.

::: phydrax.uq.sample_mc_dropout_predictive

---

::: phydrax.uq.MCDropoutCalibration

## Explicit residual noise and complex observations

`ResidualPenaltyNoiseModel.from_penalty` interprets only a frozen positive
quadratic `ResidualPenalty` realization. For coefficient `a` and fixed multiplier
`lambda`, the real variance is `1 / (2 lambda a)` and the proper-complex variance
is `1 / (lambda a)`. Scheduled, signed, zero-active, stochastic, or arbitrary
power-likelihood weights are not silently reinterpreted as physical noise.

`CircularComplexGaussianLikelihood` and `ComplexGaussianLikelihood` are normalized
against real/imaginary product Lebesgue measure. The dense likelihood accepts a
Hermitian covariance and optional symmetric pseudo-covariance, prepares the
equivalent real block covariance, and rejects singular or undeclared repaired
factors. Existing real laws reject complex observations instead of discarding
imaginary components.

::: phydrax.uq.ResidualPenaltyNoiseModel

---

::: phydrax.uq.CircularComplexGaussianLikelihood

---

::: phydrax.uq.ComplexGaussianLikelihood

## SWAG and sparse variational Gaussian processes

`fit_swag` collects committed `FunctionalSolver` evaluation parameters through a
private accepted-update hook with `keep_best=False`. `SWAGState` uses Welford
diagonal moments and a fixed raw-snapshot ring; draws require at least two
snapshots and cost linear memory in parameter count times retained rank.

The sparse variational GP surface is scalar-latent and whitened.
`SparseVariationalGaussianProcessELBO` consumes the normalized observation-factor
and explicit estimator-weight contracts. The KL is evaluated exactly once per
update, while non-Gaussian expected log likelihoods use fixed-count keyed
reparameterized samples. `SparseGaussianProcessDiscrepancy` remains the distinct
FITC approximation. `fit_sparse_variational_gaussian_process` runs every step as
one training-kernel attempt on the absolute-step batch; its result carries the
committed kernel state (`training_state`), and a continuation resumes that state,
including its root key and cursors, so a split run equals the uninterrupted one.
A nonfinite step rolls back and raises `FloatingPointError`.

::: phydrax.uq.SWAGCollectionPlan

---

::: phydrax.uq.fit_swag

---

::: phydrax.uq.SparseVariationalGaussianProcessELBO

---

::: phydrax.uq.fit_sparse_variational_gaussian_process

## Flow evidence, structured kinetics, and stochastic-gradient MCMC

Flow-NUTS evidence is never attached unconditionally to the sampler result.
`estimate_flow_nuts_evidence` uses retained production draws and fresh frozen-flow
draws, reports fixed-point residual, both overlap ESS values, blocked-jackknife
error, and returns invalid status for low overlap or nonconvergence. Optional mode
initialization is owned by tempered SMC and records its weighted-farthest selected
particles without certifying missing modes.

`MCMCMassAdaptationPlan` and `PreparedMCMCKinetic` provide complete real-PyTree
diagonal, disjoint-block, and diagonal-plus-low-rank actions with explicit memory
caps. They do not make full posterior gradients sublinear or guarantee mixing.

`SGMCMCStepSchedule`, `sample_sghmc`, and `sample_psgld` use absolute update
indices for source, schedule, and semantic random addresses. Online noise
covariance, SGHMC diffusion PSD, and RMSProp geometry states are explicit.
Decreasing schedules remain stochastic approximations; history-based pSGLD uses
the stated frozen/stopped correction and is not relabeled as exact diffusion.

::: phydrax.uq.estimate_flow_nuts_evidence

---

::: phydrax.uq.MCMCMassAdaptationPlan

---

::: phydrax.uq.SGMCMCStepSchedule

---

::: phydrax.uq.sample_sghmc

---

::: phydrax.uq.sample_psgld

## Audited factor minibatches and buffered particle boundaries

Every `LikelihoodBatch` carries fixed-capacity factor IDs, active masks, sampling
probabilities, and estimator weights. Posterior estimates are exactly
`sum(estimator_weights * log_factors)` and accept only
`normalized_likelihood` observation factors. Uniform audit epochs enumerate every
factor once with unit weight. IID nonuniform sources use `1 / (B p_i)` and allow
duplicates; likelihood-dependent probabilities are frozen at an anchor for a
declared epoch span and never depend on the differentiated runtime position.

::: phydrax.uq.AbstractObservationFactor

---

::: phydrax.uq.LikelihoodBatch

---

::: phydrax.uq.prepare_importance_minibatch_source

---

::: phydrax.uq.BufferedParticleBoundaryPlan

---

::: phydrax.uq.BufferedParticleGradientEstimator

## Finite-support ensemble reweighting and thermodynamic closure

The reweighting core minimizes a Gaussian observation term plus
\(\theta D_\mathrm{KL}(q\|p)\) on one finite support. Empirical and
proposal-only supports remain conditional summaries. Physical-equilibrium
validity additionally requires typed source/reference/convergence provenance
and an explicit absolute-plus-fractional support policy. Calibration,
model-selection, and held-out plans carry immutable disjoint ancestry.

::: phydrax.uq
    options:
      show_root_heading: true
      members:
        - PhysicalEquilibriumSupportProvenance
        - EnsembleSupportPolicy
        - EnsembleSupport
        - EnsembleObservablePlan
        - EnsembleOptimizationEvidence
        - ConvexSupportDiagnostics
        - EnsembleReweightingResult
        - reweight_ensemble
        - EnsembleRegularizationSelectionResult
        - select_ensemble_regularization
        - EnsembleObservablePrediction
        - predict_held_out_observables
        - TwoStateEquilibriumStateAssignment
        - TwoStateEquilibriumRecord
        - TwoStateKineticRecord
        - TwoStateThermodynamicClosurePlan
        - ThermodynamicClosureEvidence
        - evaluate_two_state_thermodynamic_closure


## Finite-hypothesis design and prospective plans

Expected-utility results explicitly identify `parameter`, `predictive`, or
`model_discrimination` targets and retain estimator standard error, bias bound,
approximation, and bound direction. Batch selection is exact only for the
documented modest candidate limit and uses deterministic stable-ID tie breaking.
`RetrospectiveDesignResult.evaluation_kind` is
`retrospective_cost_normalized_replay`; it reports actual costs, batch sizes,
and cost-normalized realized utility. Only a content-addressed plan frozen
before new acquisition can enter a prospective campaign.

::: phydrax.uq
    options:
      show_root_heading: true
      members:
        - ExperimentalDesignCandidate
        - ExpectedUtilityResult
        - exact_finite_expected_utility
        - nested_monte_carlo_expected_utility
        - posterior_parameter_expected_utility
        - posterior_predictive_expected_utility
        - posterior_model_discrimination_expected_utility
        - ExperimentalBatchConstraints
        - ExperimentalBatchPlan
        - select_experimental_batch
        - RetrospectiveDesignResult
        - evaluate_retrospective_design

## Time-series and selection diagnostics

Linear time-series fits retain masked effective sample count, rank, condition,
likelihood, stability, and residual evidence. Conditional-volatility models
preserve their recursion and admissibility rather than silently projecting
unstable parameters. Multiple-testing and forecast-comparison routines operate
on explicitly supplied hypothesis or loss families; financial point-in-time
semantics remain in `phydrax.finance.econometrics`.

::: phydrax.uq.fit_arima

---

::: phydrax.uq.fit_var

---

::: phydrax.uq.fit_vecm

---

::: phydrax.uq.test_cointegration

---

::: phydrax.uq.fit_garch

---

::: phydrax.uq.fit_har

---

::: phydrax.uq.adjust_p_values

---

::: phydrax.uq.compare_forecasts

## Scalable geophysical covariance and spatial inference

The observation actions below share one labeled `CoordinateLayout`. A method is
exposed only when its representation supports it; for example, whitening is not
invented for a generic precision operator. `restrict_observation_covariance`
returns the exact Gaussian marginal on active coordinates where a
structure-preserving marginal exists, and refuses it otherwise.

::: phydrax.observation.DiagonalCovarianceAction

::: phydrax.observation.LowRankDiagonalCovarianceAction

::: phydrax.observation.PrecisionOperatorCovarianceAction

::: phydrax.observation.KroneckerCholeskyCovarianceAction

::: phydrax.observation.CirculantCovarianceAction

::: phydrax.observation.restrict_observation_covariance

::: phydrax.observation.LinearNuisancePlan

::: phydrax.uq.ContaminatedGaussianLikelihood

::: phydrax.uq.CensoredGaussianLikelihood

::: phydrax.uq.HuberObjective

::: phydrax.uq.GraphMetricPrior

::: phydrax.uq.TotalVariationPrior

::: phydrax.uq.TemporalDifferencePrior

::: phydrax.uq.CrossGradientPrior

::: phydrax.uq.SPDEPrecisionPrior

`StochasticExperimentDesignPlan.objective` is a maximization score. It returns
negative inverse trace for A-optimality, stochastic log-determinant for
D-optimality, and the minimum stochastic Ritz value for E-optimality. The stochastic
trace/log/Ritz estimators require a Euclidean `ArraySpace`; non-Euclidean metric
coordinates must be transformed explicitly first. Fixed probes, factory identity,
and the A-optimal solve-policy identity are part of the plan.

::: phydrax.uq.StochasticExperimentDesignPlan

## Physical priors and posterior transport

The scalar laws below are normalized probability laws. Angular laws declare
their physical support; truncated laws retain their finite normalizer.

::: phydrax.uq
    options:
      members:
        - PowerLaw
        - TruncatedNormal
        - HalfNormal
        - Cauchy
        - StudentT
        - SineAngle
        - CosineAngle
        - PosteriorReweightingPolicy
        - PosteriorReweightingPlan
        - PosteriorReweightingResult
        - reweight_posterior

## Event recycling, selection, and simulation calibration

::: phydrax.uq
    options:
      members:
        - EventPosterior
        - PopulationSampleBatch
        - prepare_population_sample_batch
        - SelectionInjectionSet
        - SelectionEfficiencyEstimate
        - estimate_selection_efficiency
        - PopulationLikelihoodDiagnostics
        - PopulationPosteriorTerm
        - PoissonPopulationPosteriorTerm
        - SimulationCalibrationCase
        - SimulationCalibrationPlan
        - SimulationCalibrationResult
        - simulation_calibration
        - UQResultContext

## Correlated-observable diagnostics

::: phydrax.uq.CorrelatedObservablePolicy

::: phydrax.uq.CorrelatedObservableDiagnostics

::: phydrax.uq.correlated_observable_diagnostics

These diagnostics operate on real samples with leading chain and draw axes.
They use zero-padded FFT autocovariances and Geyer's initial-monotone sequence.
The reported convention is `tau_int = 1 + 2 sum rho_lag`, so raw-scale
effective sample size is `total_draws / tau_int`. Rank-normalized R-hat and
bulk/tail ESS remain separate convergence evidence.

## Extensible MCMC transition kernels and BlackJAX interoperability

`AbstractMCMCTransitionKernel` and `MCMCTransitionEvidence` define Phydrax's
extensible transition-kernel contract for `sample_kernel`, enabling custom
pure-JAX MCMC transitions to reuse multi-chain execution, native Vehtari
split-$\hat{R}$/ESS diagnostics. `BlackJAXKernel` adapts BlackJAX transition
factories with compatible initialization and step signatures when the optional
`phydrax[uq]` extra (`arviz`, `blackjax`) is installed, keeping array-valued
hyperparameters as dynamic JAX PyTree leaves.

::: phydrax.uq.AbstractMCMCTransitionKernel

---

::: phydrax.uq.MCMCTransitionEvidence

---

::: phydrax.uq.BlackJAXKernel

---

::: phydrax.uq.sample_kernel
