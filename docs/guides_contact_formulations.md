# Contact formulations and closure

Phydrax separates contact geometry, local interface kinematics, constitutive
closure, mathematical enforcement, and nonlinear solution. These layers are not
interchangeable contact modes.

## Participants and kinematics

`AbstractContactParticipant` maps one mechanics state to world-space collision
vertices and maps contact forces back to generalized forces. Linear finite
element, rod, shell, static, rigid, articulated, and meshfree participants can
share one `ContactParticipantScene` while retaining independent state spaces.

These are **geometry** participants, not mechanics residual owners.
`LinearContactParticipant(PreparedCollisionSurface)` only supplies positions,
tangents, and transpose effort. `AbstractImplicitContactParticipant` separately
supplies physical residual/JVP, trial history, optional consistent potential,
and a domain step limit. A `MonolithicContactPlan` binds scene surfaces to
mechanics-block indices or explicit fixed wall states. Several surfaces may
share one block. Its single residual retains contact cross blocks and nonlinear
geometry-curvature terms; it does not exchange forces between private solves.
See [Monolithic implicit contact](guides_monolithic_contact.md) for the potential
gate, nonsymmetric GMRES route, frozen envelope, and atomic transaction.

`ContactKinematicsEpoch` lowers candidate stencils to law-independent local
quantities: gap, relative normal velocity, tangential velocity/slip, normal and
tangent frame, quadrature weight, material pair, stable route key, and branch
margins.

## Contact material pairs

`ContactMaterialPairTable` stores explicit pair parameters. No hidden material
mixing rule or fallback is applied. Each pair declares normal stiffness,
static/dynamic friction, restitution, adhesion energy, thermal/electrical
conductance, wear coefficient, hardness, roughness, and availability masks.

## Closure components

`ContactClosurePlan` composes:

- one `AbstractNormalContactLaw`;
- one `AbstractTangentialContactLaw`;
- one `AbstractInterfaceEvolutionLaw`;
- one `AbstractContactTransportLaw`.

The closure returns local tractions, potential density, dissipation, consistent
normal tangent, candidate history, and transport fluxes. A formulation checks
closure capabilities before use.

Available normal laws include physical clamped barriers, prefiltered geometric
inverse-power barriers, compliant Hunt-Crossley-style response, and cohesive
adhesive barriers. Tangential laws include frictionless, regularized
static/dynamic Coulomb, anisotropic elliptic Coulomb, and rate-state friction.
`FrictionWearEvolutionLaw` advances slip, adhesion damage, wear, state-variable,
and film-thickness histories transactionally.

## Smooth primal formulation

`assemble_smooth_contact` converts a potential-capable closure to balanced
surface forces. The stencil coefficients are the exact local Jacobian transpose,
so participant pullbacks preserve force and moment. Smooth formulations are
appropriate for incremental-potential equilibrium and dynamics.

## Cone contact and impact

`ContactConeProgram` represents normal and tangential impulses in local contact
coordinates over a native response operator `W`, an `AbstractLinearOperator`
from the contact impulse dual to the contact velocity space. Dense and local
block responses are explicit operators (`dense_contact_response`,
`local_block_contact_response`); articulated and composite rod responses are the
matrix-free composition `G M⁻¹ G*`. No dense Delassus matrix is formed on the
ordinary path.

A fixed-width `ContactBlockLayout` mixes `COULOMB`, `NORMAL_ONLY`, `BILATERAL`, `BOX`, `COULOMB_TORSIONAL` (`CONDIM4`), and `COULOMB_SPATIAL` (`CONDIM6`) blocks (for example contacts, joint stops, bilateral loops, effort-limited drives, dry joint friction, and joint velocity limits) in one solve. Padded components carry the explicit equation `p = 0`, and block keys keep typed ownership (`ContactBlockIdentity`). Optional tensile `adhesion` shifts the unilateral Signorini cone to `p_n + a_max >= 0` with friction radius proportional to `p_n + a_max`. `kelvin_voigt_contact_compliance` constructs gap-gated implicit Kelvin--Voigt compliance (`c_eff = 0` across open gaps, preventing phantom dashpot suction). The free velocity is the physical contact velocity; restitution targets and position-level gap rates enter only the separate normal law bias, so the result reports the physical post-impulse velocity `W p + v` separately from the law velocity `W p + C p + v + b e_n`.

`ContactCertificatePolicy` declares unit families with a timestep-independent reference velocity, optional `characteristic_length` (resolving translational/rotational unit heterogeneity in `CONDIM4`/`CONDIM6` so all scaled components carry uniform Joule energy units via `component_scales`), impulse, law-velocity and slip-speed tolerances, plus complementarity-work and tangential-work energy tolerances. Every certificate is evaluated in physical units: impulse sign and Coulomb/elliptic cone in impulse units, Signorini feasibility in law-velocity units, `|p'_n w_n|` and `p_t · v_t` in energy units, and the sticking/sliding law with per-component velocity tolerances. Solver tolerances are iteration controls only; their single-precision floor is sixteen units in the last place of the scaled law-velocity magnitude, and the selected-friction stage continues iterating within its budget until the physical certificate holds.

`solve_contact_cone` dispatches across `AnyContactConeSolverPlan`:

- `ContactConeSolverPlan`: projected gradients with bounded backtracking descent;
- `SAPContactSolverPlan`: accelerated Nesterov solver with optional `"gradient-adaptive"` or `"cosine-damped"` momentum restart;
- `SemismoothContactSolverPlan` and `PrimalDualContactSolverPlan`: second-order semismooth Newton and interior-point solvers;
- `MatrixFreePGSContactSolverPlan` (`solve_contact_pgs`): matrix-free block Projected Gauss-Seidel supporting exact 2×2 eigenbasis anisotropic disk (`solve_coulomb_2d_disk_subproblem`), 3×3 coupled Coulomb-Newton (`solve_coulomb_3d_block_subproblem`), 4D/6D elliptic (`solve_elliptic_cone_block_subproblem`), bilateral, and box local subproblem solvers across `"gauss-seidel"`, `"symmetric-gauss-seidel"`, and body-disjoint `"colored"` (`ContactColoringPlan`) sweeps over `AbstractFactoredContactResponse` operators (including `O(depth)` mass-whitened articulated responses and single-kernel Mosaic GPU lowering via `pgs_whitened_sweep`).

Every solver passes through the exact same physical certification gate and `ContactConeNumericRevision` (which binds response leaves, owner bindings, law parameters including `adhesion`, `box_lower`/`box_upper`, `torsional_friction`, `rolling_friction`, layout, certificate tolerances, and solver controls).

`assemble_contact_impulses` maps translational local impulses to participant surface impulses (explicitly refusing width-4/width-6 impulses that carry spin/roll torques). `RollingSpinningResistancePlan` adds explicit post-hoc rolling and spinning impulses with a dissipation certificate.

## Contact manifold transport and coplanar friction patches

`ContactManifoldPolicy` tracks persistent contact routes across steps with explicit `ContactFrameTransport`:

- `NORMAL_PARALLEL`: minimal rotation carrying the previous normal onto the new normal (an exactly reversed normal resets that route);
- `MATERIAL_FRAME`: carrier rotation `F_new F_oldᵀ` when both frames share a body-fixed material basis;
- `SE3_ANCHORED`: body-local material anchors transported rigidly through each body's SE(3) pose with warm-start transport through the symmetric SO(3) geodesic midpoint carrier frame.

`se3_midpoint_relative_displacement` computes exact branch-safe spatial SE(3)-logarithm relative screw displacement at the contact point via the closed-form SO(3) logarithm and inverse left Jacobian `V(ω)⁻¹`, with zero drift under pure rigid motion and co-rotating grasps and smooth behavior through zero and near-π rotations. When `anchor_stiffness` (N/m) is declared on `ContactManifoldPolicy`, `ContactManifoldTransition.anchor_elastic_energy` reports the stored elastic anchor energy for mechanical energy-ledger accounting.

`ContactFrictionPatchPolicy` and `build_coplanar_friction_patches` cluster coplanar contacts per canonical body pair and aligned unit normal on device into fixed-capacity friction patches without host synchronization. Internal 2-D tangent covariance and analytic eigendecomposition run in `float64` for narrow-patch stability:

- elongated patches emit two tangential friction anchors at the principal axial extremes with lever-rule normal weights and support-edge averaging, preserving total normal load and the 3-D center of pressure while resisting patch torsion through the lever arm;
- isotropic or point patches emit one centroid anchor together with an optional `torsional_radius` budget (`enable_torsional_budget=True`);
- every individual normal contact row remains unaltered, `patch_margin` reports the minimum clustering/span margin for fixed-branch sensitivity admission, and capacity overflow fails closed (`overflow=True`, `successful=False`).

## Capacity watermarks

`ContactCapacityWatermarks` accompanies every host, compiled, and LBVH contact search epoch (`requested_per_kind`, `overflow_per_kind`, `utilization_per_kind`, `peak_traversal_visits`, `any_overflow`, `traversal_exhausted`, plus `maximum_utilization` and `traversal_utilization`). Capacity overflow remains strictly fail-closed (`valid = False` across the epoch); watermarks expose headroom telemetry for sizing static budgets without relaxing overflow refusal.

## Certified position-level vs. opt-in velocity-level articulated stepping

Phydrax exposes two distinct articulated contact step formulations so callers never conflate certified position-level guarantees with fixed-iteration velocity-level throughput:

| Property | Certified position-level (`PreparedArticulatedContactStep`) | Opt-in velocity-level (`PreparedVelocityArticulatedStep`) |
| --- | --- | --- |
| Policy | `ArticulatedContactStepPolicy` | `VelocityLevelArticulatedStepPolicy` |
| Contact law | Inelastic position-level hard contact (`g(q_1)/h >= 0`), zero restitution and compliance | Velocity-level PGS with optional `speculative_margin`, velocity-threshold-gated `restitution`, `contact_compliance`, and `ContactFrictionPatchPolicy` |
| Penetration handling | Full coupled nonlinear endpoint root + `certify_admissible_path` CCD + dyadic time subdivision | Single-pass fixed-iteration velocity solve + separate split-impulse position pushout (`position_iterations`, `baumgarte_beta`) |
| Energy & bounce | Certified `ArticulatedContactEnergyLedger` and physical cone certificates | Split-impulse pushout advances `q_1` without injecting artificial bounce energy into `v_1`; `VelocityStepEvidence` reports penetration, complementarity work, momentum residual energy, energy defect, and `peak_watermarks` |
| Mass & PGS kernels | ABA or fill-free sparse Cholesky (`use_sparse_mass`), optional bilateral Schur pre-elimination | Fill-free sparse Cholesky `L, L⁻¹` (`use_sparse_mass=True`) + optional bilateral Schur + world-batched Mosaic GPU whitened-PGS primitive `pgs_whitened_sweep` (`use_mosaic_pgs=True`) |
| Failure semantics | Atomic full-interval commit or rollback to source | Atomic single-step commit or rollback to source (`VelocityLevelArticulatedStepStatus`) |

`PreparedVelocityArticulatedStep` never claims full-path non-penetration certificates or dyadic subdivision; its fixed-iteration single-pass schedule and `pgs_whitened_sweep` primitive are explicitly opt-in for high-throughput, differentiable multi-world rollouts, while `PreparedArticulatedContactStep` remains the certified position-level authority.

## Convex cores, TGS stepping, speculative CCD, and whitened Schur PGS

Two companion guides detail the rounded convex/SDF geometry substrate and the
Temporal Gauss–Seidel (TGS) and multi-DOF articulated constraint extensions:

- **Minkowski convex cores, GJK/EPA, 3-D face clipping, and subgrid SDFs**
  ([Convex cores, quantized subgrid SDFs, and scene queries](guides_convex_and_sdf_contact.md)):
  covers `ConvexCoreParameters` / `ConvexCoreGeometry` / `ConvexCorePack`,
  fixed-budget differentiable GJK/EPA proximity and linear sweeps
  (`gjk_distance`, `epa_penetration`, `convex_core_proximity`,
  `gjk_raycast_sweep`), 3-D polygon and segment face clipping with 4-point
  manifold reduction (`convex_core_contact_manifold`,
  `reduce_contact_manifold_4pt`), triangle active-edge Voronoi filtering
  (`validate_triangle_adjacency_contact`), SE(3)-anchored geometric persistent
  contact manifolds (`GeometricPCMReductionPolicy`,
  `update_geometric_pcm_manifold`), and analytic-simplex narrowphase against
  two-level quantized narrow-band SDFs (`SubgridSDFContactGeometry`).
- **Temporal Gauss–Seidel stepping, speculative CCD, `CONDIM4` torsional
  friction, and Woodbury Schur whitened PGS**
  ([Temporal Gauss–Seidel stepping, whitened Schur PGS, multi-DOF joint laws, and tendons](guides_tgs_and_tendons.md)):
  covers `TemporalGaussSeidelPolicy` and `PreparedTGSArticulatedStep` (frozen
  $t_0$ sparse Cholesky mass factorization, micro-stepped accumulated impulses
  with nonlinearly rotated body-local anchors, bounce lookahead, unbiased
  post-substep velocity iterations without spring double-integration, atomic
  rollback, and `checkpoint_substeps=True` reverse-mode AD), per-body linear
  plus angular speculative CCD sweep inflation with unscaled separated
  $\text{sep}/\Delta t$ bias and open-gap damper gating, Hertzian `CONDIM4`
  torsional friction (`ContactPairParameters.torsional_friction`,
  `min_torsional_patch_radius`), `ConstrainedMassWhitenedContactResponse` for
  exact $O(\text{depth} + r_B)$ Woodbury bilateral Schur loop elimination,
  `TongeActiveSlabPolicy` (`compute_active_slab_scales`) dynamic mass splitting,
  `PGSStageSchedule` (`PGSStageSchedule.articulation_contact_last`), and
  generalized multi-law `pgs_whitened_sweep`, alongside multi-DOF joint laws,
  motor performance envelopes, compliant mimics, and fixed/spatial tendons.

## Mortar and Nitsche

`ContactInterfacePlan` is a fixed quadrature map between nonmatching plus/minus
nodal traces. Its affine trace maps and transpose traction assembly conserve
interface action exactly.

- `MortarContactPlan` updates normal and tangential multipliers through an
  augmented-Lagrangian projection.
- `OneSidedNitscheContactPlan` uses one consistency stress trace.
- `UnbiasedNitscheContactPlan` averages both traces and is invariant to the
  declared participant order when the traces are exchanged.
- `MeshTiePlan` enforces vector continuity and can release routes beyond a
  declared tension limit.

## Guarantee semantics

Every collision backend declares one ordered guarantee:

```text
UNAVAILABLE
HEURISTIC
PRACTICAL_CONSERVATIVE
ENCLOSURE_CONSERVATIVE
ANALYTIC_CONSERVATIVE
ROUNDING_CERTIFIED
```

The ordinary inclusion backend provides an enclosure-conservative guarantee.
`CertifiedAABBCCDPlan` uses outward-rounded swept primitive boxes and reports
unresolved intervals at their lower endpoint, yielding a deliberately
conservative certified backend. A requested guarantee stronger than a backend
can provide rejects during preparation.

## Declared trajectories and path admissibility

A contact trajectory owns its path over normalized time `s ∈ [0, 1]` and
declares its own guarantee; callers cannot upgrade it. `enclosure(lo, hi)`
returns a `ContactPathEnclosure` (per-vertex boxes, interval, guarantee,
dynamic `revision`, static `trajectory_id`) and `midpoint_bound(lo, hi)`
returns midpoint positions with per-vertex Hausdorff displacement bounds.
Search consumes the enclosure as its path coverage, so the epoch records the
trajectory identity, revision and interval it covers.

- `LinearContactTrajectory` and `CubicHermiteContactTrajectory` are analytic;
  cubic subinterval bounds use the exact Bernstein control polygon restricted to
  the subinterval, so they contract with the interval without sampling.
- `RigidSweepContactTrajectory` takes an explicit rotation increment: the path
  is `exp(s[w]) R0`. Endpoint rotations alone do not define full turns.
- `ArticulatedContactTrajectory` binds body-attached spheres and capsules to
  native forward kinematics of the lifted path `q(s) = q0 + s h v`. Its bounds
  intersect an interval forward-kinematics box (sine/cosine enclosures of every
  ancestor hinge, including interior extrema and full turns) with a midpoint
  ball bounded by the Jacobian-column speed. Its guarantee is
  `ENCLOSURE_CONSERVATIVE`: the floating-point allowance is modeled, not
  directed-rounding certified.

`collision_free_step_limit` keeps the strict-separation contract of barrier
consumers and refuses initially touching states. Its enclosure predicate uses
the larger of box separation and box-center distance minus box half-diagonals,
which certifies oblique separated features whose boxes overlap.

Hard contact uses `certify_admissible_path(AdmissiblePathPlan(gap_floor), scene,
epoch, trajectory)`. It proves `g(s) >= -gap_floor` for every candidate pair
over the whole interval, including legal initial resting or sliding contact,
from a directed separating-axis lower bound of the midpoint core distance minus
both features' displacement bounds (or the directed box/plane support bound)
minus physical radii. The separating-axis bound is valid for any trial axis, so
an ill-conditioned closest-point solve (for example determinant cancellation of
nearly parallel crossing segments) can only weaken it; violations are proved
with actual witness points. Intervals are processed in time order with bounded
work. The result distinguishes `ADMISSIBLE`, `INITIALLY_INADMISSIBLE`,
`CERTIFIED_PREFIX` (a later violation was found; `certified_prefix` marks the
certified start), `UNRESOLVED_INTERVAL`, `INVALID_GEOMETRY` (including a
non-unit or nonfinite plane normal anywhere in the scene), `WORK_LIMIT`,
`SEARCH_INCOMPLETE` and `COVERAGE_MISMATCH` (the epoch was searched for a
different trajectory, revision, interval, contact extents or planes, or does not
cover the trajectory's full-path enclosure). An epoch from a foreign catalogue,
topology or routing policy is rejected outright. A certified prefix is never a
successful full step. `collision_free_step_limit` applies the same scene binding
and plane validation, reporting `INVALID_GEOMETRY` and `SEARCH_INCOMPLETE`.

Analytic primitive witnesses: capsule-plane pairs emit both endpoint gaps as
separate witness slots; parallel capsule axes with overlapping axial projection
emit the two extremal closest-point pairs along the left capsule's
first-to-second axis (`segment_segment_support_distance`); all other pairs use
the unique closest feature. Support rows report zero feature margin, so their
derivatives are not admitted while the primal support remains valid.
`offset_surface_witnesses` converts core witnesses into the physical gap and the
surface points where tangential friction acts. Coincident capsule axes and
touching sphere/capsule cores have no defined normal and refuse rather than
acquire one. Plane gaps are affine with a fixed normal, so penetrating trial
configurations keep their signed gap and Jacobian; refusing an initial overlap
is the job of the path certificate, not the distance kernel.

## State ownership

`ContactRouteState` is keyed by physical routes and stores stick/slip mode,
accumulated slip, adhesion damage, wear, rate-state variable, and film thickness.
Route remapping, proxy refinement, repartition, and remeshing produce candidate
state with explicit transition evidence. Only an accepted physical solve commits
candidate interface state.
