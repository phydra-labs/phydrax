# Temporal Gauss–Seidel stepping, whitened Schur PGS, multi-DOF joint laws, and tendons

Phydrax pairs a Temporal Gauss–Seidel (TGS) articulated contact stepper with
mass-whitened Projected Gauss–Seidel (PGS) sweeps, exact Woodbury bilateral
Schur elimination, multi-DOF joint limits and drives, inertia-invariant
compliant mimic couplings, and fixed/spatial articulated tendons under one
pure-JAX, fixed-capacity, atomically guarded contract.

## Architecture map

| Concern | Public owner | Principal contracts |
| --- | --- | --- |
| Temporal Gauss–Seidel articulated step | `phydrax.applications.contact` | `TemporalGaussSeidelPolicy`, `PreparedTGSArticulatedStep`, `TGSArticulatedStepResult`, `TGSArticulatedStepStatus`, `TGSStepEvidence`, `ArticulatedPassOrder` |
| Mass-whitened & Woodbury Schur PGS | `phydrax.applications.contact`, `phydrax.discretization.particle` | `MassWhitenedContactResponse`, `ConstrainedMassWhitenedContactResponse`, `ConstrainedMassWhitenedRows`, `whiten_bilateral_schur_rows`, `whitened_schur_update`, `TongeActiveSlabPolicy`, `compute_active_slab_scales`, `PGSStageSchedule`, `pgs_whitened_sweep` |
| Geometric PCM manifold tracking | `phydrax.applications.contact` | `GeometricPCMReductionPolicy`, `GeometricPCMUpdateResult`, `update_geometric_pcm_manifold` |
| Hertzian `CONDIM4` torsional friction | `phydrax.applications.contact` | `ContactMaterialPairTable`, `ContactPairParameters`, `ContactBlockLaw.COULOMB_TORSIONAL` |
| Multi-DOF joint laws & motor envelope | `phydrax.discretization.particle` | `SwingConeLimitPlan`, `SwingPyramidLimitPlan`, `D6JointLimitPlan`, `MultiDOFJointDrivePlan`, `JointDrivePerformanceEnvelope`, `MultiDOFJointDampingPlan`, `MultiDOFJointFrictionPlan`, `MultiDOFVelocityLimitPlan`, `swing_twist_decomposition`, `ellipse_clamp` |
| Inertia-invariant compliant mimics | `phydrax.discretization.particle` | `MimicJointCouplingPlan`, `prepare_mimic_coupling_rows`, `MimicCouplingBoxRows` |
| Fixed & spatial articulated tendons | `phydrax.discretization.particle`, `phydrax.applications.robotics` | `FixedTendonPlan`, `PreparedFixedTendon`, `SpatialTendonPlan`, `PreparedSpatialTendon`, `TendonWrapPlan`, `TendonConstraintRows`, `FixedBodyRoutePlan` |

## Temporal Gauss–Seidel articulated stepping

`PreparedTGSArticulatedStep(articulation, coordinates, policy, ...)` implements
an explicitly opt-in Temporal Gauss–Seidel solver configured by
`TemporalGaussSeidelPolicy`. Unlike certified position-level stepping
(`PreparedArticulatedContactStep`) or single-pass velocity stepping
(`PreparedVelocityArticulatedStep`), TGS amortizes one geometry epoch and one
sparse inertia factorization across multiple micro-steps (`substeps`,
$\Delta t_{\text{sub}} = \Delta t / N_{\text{sub}}$) followed by unbiased
velocity-relaxation iterations (`velocity_iterations`).

### Frozen $t_0$ sparse mass factor and micro-step loop

At the start of each macro-step of duration $\Delta t$:

1. **Frozen sparse mass factorization**: Phydrax prepares the augmented joint
   inertia matrix $\tilde{M}_0 = M(q_0) + \operatorname{diag}(d)$ once via
   `prepare_sparse_articulated_mass` (exact zero-fill-in reverse-DFS Cholesky
   factors $L, L^{-1}$ of $P \tilde{M}_0 P^\top$) and, when closed loops or
   mimic couplings are present, pre-eliminates bilateral rows once via
   `prepare_bilateral_constraints` into a `ConstrainedMassWhitenedRows`
   response.
2. **One speculative broad/narrow-phase epoch**: Candidate contact pairs are
   gathered once at $t_0$ using per-body swept bounds (described below).
3. **Substep loop with zero-initialized accumulated impulse**: Across
   $s = 0, \dots, N_{\text{sub}} - 1$, the solver maintains a single
   accumulated contact impulse $p_{\text{accum}}$ initialized to zero at $t_0$
   rather than resetting or overwriting prior impulses between substeps.
   Per-substep external forces (`per_substep_external_forces=True`), implicit
   springs, drives, tendons, joint friction, and triggered restitution bounces
   are folded into the free velocity increment at each substep while
   $p_{\text{accum}}$ carries contact normal and friction history forward.
4. **Nonlinearly rotated body-local anchors**: Rather than linearizing contact
   gaps around $q_0$, each substep transports the contact's body-local anchors
   $r_{\ell,0}, r_{r,0}$ through the current body poses $(p_s, R_s)$:
   $$
   x_{\ell,s} = p_{\ell,s} + R_{\ell,s} r_{\ell,0}, \qquad
   x_{r,s} = p_{r,s} + R_{r,s} r_{r,0},
   $$
   and evaluates live separation directly from the rotated anchors:
   $$
   \text{sep}_s = \text{sep}_0 + n_0 \cdot \bigl((x_{\ell,s} - x_{\ell,0}) - (x_{r,s} - x_{r,0})\bigr).
   $$
   This preserves rotational contact accuracy across large angular excursions
   within one macro-step without re-running narrowphase collision detection.
5. **Bounce lookahead**: When `enable_bounce_lookahead=True`, a contact whose
   live separation satisfies either active penetration ($\text{sep}_s \le 0$) or
   imminent micro-step closure ($\text{sep}_s + \Delta t_{\text{sub}} v_{n,\text{live}} \le 0$)
   with closing speed above `restitution_velocity_threshold` triggers the
   restitution target velocity proactively during the substep rather than
   waiting one full frame after penetration.
6. **Unbiased post-substep velocity iterations**: After the substep loop
   completes, the solver runs `velocity_iterations` unbiased PGS passes
   targeting $\max(\text{sep}, 0)/\Delta t_{\text{sub}}$ with zero penetration
   bias (`min_pen = 0.0`) and with all spring, drive, and tendon rows frozen.
   Freezing spring rows during post-substep relaxation prevents stiff springs,
   PD drives, and tendons from double-integrating energy while polishing
   contact velocities and complementarity residuals.

### Atomic rollback, evidence, and checkpointed AD

`PreparedTGSArticulatedStep.step(...)` returns a `TGSArticulatedStepResult`
containing `source`, `candidate`, `accepted`, `evidence: TGSStepEvidence`,
`contact_impulses`, `stop_impulses`, `bilateral_impulses`, `successful`, and
`status: TGSArticulatedStepStatus`. Acceptance is strictly atomic:
`accepted` equals `candidate` when `successful` is true and rolls back
completely to `source` otherwise. `TGSStepEvidence` records
`maximum_penetration`, `maximum_complementarity_work`,
`positive_contact_work`, `momentum_residual_energy`, `energy_defect`,
`bilateral_constraint_residual`, `certificate` (`ContactConeCertificate`),
`validity` (`ValidityReport` with regime watches on penetration, momentum
residual energy, and complementarity work), and `peak_watermarks`.

Setting `checkpoint_substeps=True` on `TemporalGaussSeidelPolicy` routes the
substep loop through `checkpointed_scan(..., mode="step")` instead of a plain
`fori_loop`, bounding reverse-mode autodiff activation memory to $O(1)$ per
substep while keeping primal outputs identical.

## Speculative CCD and Hertzian `CONDIM4` torsional friction

### Speculative continuous collision detection

When `enable_speculative_ccd=True`, `PreparedTGSArticulatedStep` prevents
high-speed tunneling without discrete time-of-impact restarts by inflating each
body's broadphase sweep radius by both its translational and angular motion
over the macro-step:
$$
r_{\text{sweep},b} = \text{contact\_offset} + \|v_{\text{lin},b}\| \Delta t
  + k_{\text{ang}} \|\omega_b\| \Delta t\, R_{\text{bounds},b},
$$
where $k_{\text{ang}} = \text{speculative\_angular\_factor}$ and
$R_{\text{bounds},b}$ is the body's bounding radius around its center of mass.

Separated speculative contacts ($\text{sep}_s > 0$) enforce two invariants:

- **Unscaled separated velocity bias**: Their normal law bias is the exact
  unscaled closure rate $\text{sep}_s / \Delta t_{\text{sub}}$, never scaled by
  a Baumgarte factor or compliant relaxation, so fast incoming bodies stop
  cleanly on the surface without premature repulsion or overshooting.
- **Compliant damper gating**: Whenever a contact is predicted to remain open
  over the micro-step ($\text{sep}_s + \Delta t_{\text{sub}} v_{n,\text{live}} \ge 0$),
  its compliant normal damper is gated strictly to zero so separated bodies
  never experience phantom air-damping or tensile dashpot suction.

### Hertzian `CONDIM4` torsional friction

Point contacts with standard 3-DOF Coulomb cones cannot resist pure spin about
the contact normal. Setting `enable_torsional_friction=True` on
`TemporalGaussSeidelPolicy` (together with `torsional_patch_radius`,
`min_torsional_patch_radius`, and optional per-material-pair
`ContactPairParameters.torsional_friction` in `ContactMaterialPairTable`)
promotes contact blocks to 4-component `ContactBlockLaw.COULOMB_TORSIONAL`
(`CONDIM4`) constraints:
$$
r_{\text{tors}} = \max\!\left(r_{\min},\; \sqrt{\max(-g, 0)\, R_{\text{patch}}}\right),
\qquad
\mu_{\text{tors}} =
\begin{cases}
\mu_{\text{table}} & \text{if } \mu_{\text{table}} > 0, \\
\mu_d\, r_{\text{tors}} & \text{otherwise},
\end{cases}
$$
where $\mu_{\text{table}}$ (`ContactPairParameters.torsional_friction`, in meters)
specifies an explicit torsional friction length scale when positive, and falls back
to the Hertzian contact-patch estimate $\mu_d\, r_{\text{tors}}$ (also in meters)
when zero. The 4th component carries spin impulse about the contact normal bounded
by the coupled elliptic Coulomb cone, stopping unconstrained spinning of spheres,
capsules, and rounded convex bodies in contact.

## Generalized whitened PGS, Woodbury Schur loops, active slabs, and PCM

### Mass-whitened response and Woodbury bilateral Schur elimination

For tree articulations, `whiten_constraint_rows(sparse_mass, ...)` computes
ancestor-sparse mass-whitened rows $Z_i = J_i P^\top L^{-\top}$ in
$O(m \cdot \text{depth})$ operations (`MassWhitenedRows`), wrapped by
`MassWhitenedContactResponse`. Because the Delassus matrix factors directly as
$W = Z Z^\top$, each PGS block update maintains a single $n_v$-vector
$u = Z^\top p$ in $O(\text{depth})$ work per block.

When bilateral constraints $J_B \dot{q} = b_B$ (closed kinematic loops or rigid
mimic constraints) are pre-eliminated by `prepare_bilateral_constraints`,
`whiten_bilateral_schur_rows(rows, prepared_bilateral)` produces
`ConstrainedMassWhitenedRows` (wrapped by
`ConstrainedMassWhitenedContactResponse`), representing the exact constrained
Delassus operator via the Woodbury low-rank update:
$$
W_c = Z Z^\top - C V^\top, \qquad
C = Z Z_B^\top \in \mathbb{R}^{m \times r_B}, \qquad
V = C S_{\text{reg}}^{-1} \in \mathbb{R}^{m \times r_B}.
$$
During PGS sweeps, `whitened_schur_update` maintains both the tree-space state
$u = Z^\top p \in \mathbb{R}^{n_v}$ and the $r_B$-dimensional bilateral state
$y = V^\top p \in \mathbb{R}^{r_B}$, so every contact velocity query
$(W_c p)_i = Z_i u - C_i y$ and state update remains $O(\text{depth} + r_B)$
with zero dense matrix assembly.

### Active-slab inertia splitting, stage scheduling, and generalized sweeps

- **Tonge active-slab scaling**: Under severe mass ratios (such as a heavy
  payload stacked on a light lower body), ordinary Gauss–Seidel sweeps converge
  slowly. `TongeActiveSlabPolicy(enable_dynamic_mass_splitting=True,
  max_slabs=8)` and `compute_active_slab_scales` compute per-contact slab
  factors from active body-pair incidence degrees, splitting effective
  delassus inertia cleanly across concurrent contacts.
- **Stage scheduling and pass order**: `PGSStageSchedule` (including
  `PGSStageSchedule.from_stages` and
  `PGSStageSchedule.articulation_contact_last(contact_count, total_blocks)`)
  controls the exact block visit order per sweep. Setting
  `pass_order="articulation-contact-last"` on `TemporalGaussSeidelPolicy`
  resolves joint stops, drives, mimics, and tendons before projecting external
  contact cones so joint-space corrections are always reflected in the final
  contact impulse.
- **Generalized `pgs_whitened_sweep`**: Directly executes compiled
  mass-whitened PGS sweeps supporting mixed constraint laws (`COULOMB`,
  `NORMAL_ONLY`, `BILATERAL`, `BOX`, `COULOMB_TORSIONAL`, `COULOMB_SPATIAL`),
  component masks, box bounds, static/dynamic friction, torsional/rolling
  friction, custom `block_order`, `slab_scale`, and Woodbury
  `schur_coupling` / `schur_solved` terms.
- **Geometric PCM manifolds**: `GeometricPCMReductionPolicy` and
  `update_geometric_pcm_manifold` pair with TGS and clipped convex contact
  manifolds (`convex_core_contact_manifold`), tracking persistent body-local
  anchors across frames, evicting drifted or separated points, matching warm
  impulses spatially, clustering by normal cone (`normal_cluster_cos`), and
  reducing each cluster to at most four maximal-area contact points.

## Multi-DOF joint laws, motor envelopes, compliant mimics, and tendons

### Multi-DOF angular and linear limits

For `BALL` and `D6` joints whose rotational state is represented by unit
quaternions ($n_q \neq n_v$), Phydrax provides analytical limit plans in
`phydrax.discretization.particle`:

- **`SwingConeLimitPlan` / `PreparedSwingConeLimits`**: Decomposes the joint
  quaternion into twist and swing via `swing_twist_decomposition`, maps swing
  onto tan-quarter-angle coordinates
  $(t_y, t_z) = (4\operatorname{atan2}(s_y, 1 + s_w),\; 4\operatorname{atan2}(s_z, 1 + s_w))$,
  projects violating poses onto the admissible ellipse
  $(t_y / \theta_y)^2 + (t_z / \theta_z)^2 \le 1$ with exact closest-point
  clamping (`ellipse_clamp`, `swing_cone_limit_geometry`), and differentiates
  analytically via `swing_twist_velocity_jacobian` into `MultiDOFJointLimitRows`.
- **`SwingPyramidLimitPlan` / `PreparedSwingPyramidLimits`**: Enforces
  independent asymmetric bounds
  $t_y \in [y_{\text{lo}}, y_{\text{hi}}]$, $t_z \in [z_{\text{lo}}, z_{\text{hi}}]$
  in the same singularity-free tan-quarter-angle coordinates.
- **`D6JointLimitPlan` / `PreparedD6JointLimits`**: Unifies per-axis linear
  bounds, twist bounds, and selectable `AngularLimitKind` (`"swing-cone"` or
  `"swing-pyramid"`).

### Multi-DOF drives and closed-form motor performance envelopes

- **`MultiDOFJointDrivePlan` / `PreparedMultiDOFJointDrives`**: Supports three
  rotational drive parameterizations (`MultiDOFDriveKind`):
  - `"slerp"`: Geodesic quaternion error with exact coupled $3 \times 3$
    symmetric eigendecomposition decoupling (`solve_coupled_slerp_impulse`),
    remaining frame-invariant and overshoot-free across anisotropic inertia
    tensors.
  - `"swing-twist"`: Independent twist and swing PD targets.
  - `"axis-independent"`: Per-axis Euler/angular PD targets.
  Both `"implicit-diagonal"` (`implicit_terms`) and effort-bounded
  `"box-constrained"` (`box_constraint_rows` -> `MultiDOFDriveBoxRows`)
  modes are supported.
- **`JointDrivePerformanceEnvelope` / `clamp_drive_impulse_envelope`**: Models
  a velocity-limited, back-EMF-damped actuator envelope with peak effort
  `max_effort`, no-load speed `max_actuator_velocity`, viscous
  `velocity_dependent_resistance`, and linear torque–speed droop
  `speed_effort_gradient`. Given current velocity $v_0$, accumulated impulse
  $i_0$, trial impulse $i_{\text{cand}}$, and effective scalar mobility $r$,
  `clamp_impulse` solves the coupled post-impulse velocity–effort inequalities
  in closed form without extra solver iterations.
- **Damping, friction, and velocity limits**: `MultiDOFJointDampingPlan`,
  `MultiDOFJointFrictionPlan` (dry plus reaction-load-proportional friction),
  and `MultiDOFVelocityLimitPlan` (per-axis linear/angular limits plus
  isotropic spherical speed ceiling `max_angular_speed`) plug directly into
  `PreparedTGSArticulatedStep`.

### Inertia-invariant compliant mimic couplings

`MimicJointCouplingPlan` couples follower and leader scalar joints via
$q_{\text{follower}} = \alpha\, q_{\text{leader}} + \beta$. Passing
`natural_frequency` ($\omega_n$), `damping_ratio` ($\zeta$), and optional
`effort_bounds` switches the coupling from a hard bilateral constraint to an
inertia-invariant compliant box constraint prepared by
`prepare_mimic_coupling_rows(articulation, mass, mimics, q, dt)`
(`MimicCouplingBoxRows`). Phydrax evaluates the exact bilateral diagonal
response $r_i = (J_B \tilde{M}^{-1} J_B^\top)_{ii}$ and automatically scales:
$$
k_{p,i} = \frac{\omega_{n,i}^2}{r_i}, \qquad
k_{d,i} = \frac{2 \omega_{n,i} \zeta_i}{r_i}, \qquad
\text{cfm}_i = \frac{1}{h (h k_{p,i} + k_{d,i})},
$$
so the closed-loop mimic frequency and damping ratio remain invariant even when
link masses or reflected motor armatures change by orders of magnitude.

### Fixed and spatial articulated tendons

- **`FixedTendonPlan` / `PreparedFixedTendon`**: Defines scalar-joint affine
  tendon lengths $L_t(q) = \sum_{k} c_{t,k} q_{j_{t,k}} + \text{offset}_t$ in
  CSR format (`joint_offsets`, `joint_ids`, `coefficients`).
  `PreparedFixedTendon.whiten(sparse_mass)` constructs exact ancestor-sparse
  `MassWhitenedRows` so tendon effective inverse masses
  $r_t = J_t \tilde{M}^{-1} J_t^\top$ and constraint rows
  (`constraint_rows(...)` -> `TendonConstraintRows`) enter whitened PGS and
  TGS directly with spring/damper and unilateral `[lower_limit, upper_limit]`
  enforcement.
- **`SpatialTendonPlan` / `PreparedSpatialTendon` and `TendonWrapPlan`**:
  Wraps a `FixedBodyRoutePlan` (from `phydrax.applications.robotics`) whose
  via-points are rigidly attached to arbitrary articulation bodies, optionally
  augmented with analytical `"sphere"` or `"cylinder"` obstacle wraps
  (`TendonWrapPlan`). `PreparedSpatialTendon` computes the exact manifold
  length Jacobian $J_L(q) \in \mathbb{R}^{T \times n_v}$ (valid for
  floating-base, `BALL`, and `D6` articulations where $n_q \neq n_v$) and
  exact body spatial wrenches $-\frac{\partial L}{\partial \text{pose}} T$
  (`body_wrenches`) applied consistently to route endpoints, intermediate
  pulley links, and wrap obstacle bodies.

## Warp-transposed GPU articulation sweeps and precision-clean offsets

When simulating hundreds or thousands of parallel articulated worlds under
`jax.vmap` on GPU:

- **AoSoA 32-wide warp-transposed sweeps**: Internal articulated factorization
  and solve kernels tile world-batched arrays of shape `(W, *tail)` into
  warp-transposed `(W_tiles, *tail, 32)` AoSoA buffers so every 32-lane GPU
  warp performs unit-stride, fully coalesced memory loads across fixed-base,
  floating-base, `BALL`, `D6`, and multi-root forest topologies without
  requiring any change to caller-facing array shapes.
- **Precision-clean joint offset arithmetic**: World-frame joint lever arms are
  evaluated directly from body orientations and local joint anchors as
  $$
  r_w = R_p\, p_{\text{joint},p} + R_c\, (\text{slide} - p_{\text{joint},c})
  $$
  rather than by subtracting large world positions $p_c - p_p$. This avoids
  catastrophic `float32` cancellation when articulated mechanisms operate at
  large global coordinates ($\|p\| \sim 10^5\text{ m}$).

## Executable example 1: TGS contact stepping and Woodbury Schur whitened PGS

```python
import jax.numpy as jnp
import numpy as np

from phydrax.applications.contact import (
    ArticulatedActuationMode,
    compute_active_slab_scales,
    ConstrainedMassWhitenedContactResponse,
    pgs_whitened_sweep,
    PGSStageSchedule,
    PreparedTGSArticulatedStep,
    TemporalGaussSeidelPolicy,
    TongeActiveSlabPolicy,
)
from phydrax.discretization.contact import (
    ArticulatedCollisionGeometry,
    ArticulatedPrimitiveKind,
)
from phydrax.discretization.particle import (
    HingeJointSetPlan,
    MimicJointCouplingPlan,
    ParticleSetPlan,
    prepare_bilateral_constraints,
    prepare_sparse_articulated_mass,
    PreparedLiftedJointCoordinates,
    ReducedArticulationPlan,
    RigidBodyKinematics,
    RigidBodySetPlan,
    RigidJointGraphPlan,
    whiten_bilateral_schur_rows,
    whiten_constraint_rows,
)

# 1. Build a 3-body (2-hinge) fixed-base chain with a rigid mimic coupling.
particles = ParticleSetPlan(
    jnp.asarray([0, 1, 2], dtype=jnp.int64),
    jnp.asarray([1.0, 2.0, 2.0], dtype=jnp.float64),
    ambient_dimension=3,
).prepare()
inertia = np.diag(np.asarray([0.05, 0.05, 0.05], dtype=np.float64))
bodies = RigidBodySetPlan(
    jnp.asarray([1, 2, 3], dtype=jnp.int32),
    jnp.asarray([inertia, inertia, inertia], dtype=jnp.float64),
    fixed_mask=jnp.asarray([True, False, False], dtype=jnp.bool_),
).prepare(particles)
reference = RigidBodyKinematics(
    position=jnp.asarray(
        [[0.0, 0.0, 0.2], [0.25, 0.0, 0.2], [0.75, 0.0, 0.2]], dtype=jnp.float64
    ),
    velocity=jnp.zeros((3, 3), dtype=jnp.float64),
    orientation=jnp.asarray(
        [[1.0, 0.0, 0.0, 0.0]] * 3, dtype=jnp.float64
    ),
    angular_velocity=jnp.zeros((3, 3), dtype=jnp.float64),
)
graph = RigidJointGraphPlan(
    hinge=HingeJointSetPlan(
        jnp.asarray([10, 11], dtype=jnp.int64),
        jnp.asarray([0, 1], dtype=jnp.int64),
        jnp.asarray([1, 2], dtype=jnp.int64),
        jnp.asarray([[0.0, 0.0, 0.2], [0.5, 0.0, 0.2]], dtype=jnp.float64),
        jnp.asarray([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=jnp.float64),
    )
).prepare(bodies, reference)
art = ReducedArticulationPlan(
    0,
    jnp.asarray([10, 11], dtype=jnp.int64),
    jnp.asarray([0, 1], dtype=jnp.int64),
    jnp.asarray([1, 2], dtype=jnp.int64),
    root_motion="fixed",
).prepare(graph, reference)
mimics = MimicJointCouplingPlan(
    follower_joint_ids=jnp.asarray([11], dtype=jnp.int64),
    leader_joint_ids=jnp.asarray([10], dtype=jnp.int64),
    multiplier=jnp.asarray([1.0], dtype=jnp.float64),
)

# 2. Run a TGS step with speculative CCD, CONDIM4 torsional friction, and active slabs.
coords = PreparedLiftedJointCoordinates(art)
geom = ArticulatedCollisionGeometry(
    art,
    primitive_ids=np.asarray([0, 1], dtype=np.int64),
    primitive_body_ids=np.asarray([1, 2], dtype=np.int64),
    primitive_kinds=(
        ArticulatedPrimitiveKind.SPHERE,
        ArticulatedPrimitiveKind.SPHERE,
    ),
    local_first=np.asarray([[0.0, 0.0, -0.12], [0.0, 0.0, -0.12]], dtype=np.float64),
    local_second=np.asarray([[0.0, 0.0, -0.12], [0.0, 0.0, -0.12]], dtype=np.float64),
    radii=np.asarray([0.08, 0.08], dtype=np.float64),
    plane_ids=np.asarray([100], dtype=np.int64),
    plane_normals=np.asarray([[0.0, 0.0, 1.0]], dtype=np.float64),
    plane_offsets=np.asarray([0.0], dtype=np.float64),
    primitive_material_ids=np.asarray([1, 1], dtype=np.int64),
    plane_material_ids=np.asarray([2], dtype=np.int64),
)
policy = TemporalGaussSeidelPolicy(
    substeps=6,
    velocity_iterations=2,
    enable_speculative_ccd=True,
    enable_bounce_lookahead=True,
    enable_torsional_friction=True,
    min_torsional_patch_radius=0.02,
    torsional_patch_radius=0.08,
    pass_order="articulation-contact-last",
    active_slab_policy=TongeActiveSlabPolicy(
        enable_dynamic_mass_splitting=True, max_slabs=8
    ),
)
tgs = PreparedTGSArticulatedStep(
    art,
    coords,
    policy,
    actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
    geometry=geom,
    material_pairs=np.asarray([[1, 2]], dtype=np.int32),
    static_friction=np.asarray([0.6], dtype=np.float64),
    dynamic_friction=np.asarray([0.5], dtype=np.float64),
    torsional_friction=0.3,
    mimics=mimics,
    route_capacities=(0, 0, 0, 0, 4, 0),
    activation_distance=0.05,
)
source = tgs.initial_source(
    jnp.zeros((art.nq,), dtype=jnp.float64),
    jnp.zeros((art.nq,), dtype=jnp.int32),
    jnp.zeros((art.nv,), dtype=jnp.float64),
)
result = tgs.step(
    source,
    jnp.zeros((art.nv,), dtype=jnp.float64),
    jnp.asarray([0.0, 0.0, -9.81], dtype=jnp.float64),
    jnp.asarray(1.0 / 60.0, dtype=jnp.float64),
)
assert bool(result.successful)

# 3. Direct Woodbury bilateral-Schur whitened PGS sweep.
q0 = jnp.zeros((art.nq,), dtype=jnp.float64)
v0 = jnp.zeros((art.nv,), dtype=jnp.float64)
dt = jnp.asarray(1.0 / 60.0, dtype=jnp.float64)
sparse_mass = prepare_sparse_articulated_mass(art, q0)
bilateral = prepare_bilateral_constraints(art, sparse_mass, q0, v0, dt, mimics=mimics)
local_j = jnp.asarray(
    [
        [[0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]],
        [[0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]],
    ],
    dtype=jnp.float64,
)
left_bodies = jnp.asarray([1, 2], dtype=jnp.int32)
right_bodies = jnp.asarray([-1, -1], dtype=jnp.int32)
valid = jnp.asarray([True, True], dtype=jnp.bool_)
rows = whiten_constraint_rows(sparse_mass, left_bodies, right_bodies, local_j, valid=valid)
constrained = whiten_bilateral_schur_rows(rows, bilateral)
response = ConstrainedMassWhitenedContactResponse(constrained)
schedule = PGSStageSchedule.articulation_contact_last(2, 2)
slabs = compute_active_slab_scales(left_bodies, right_bodies, valid, body_count=3)
impulses, velocities = pgs_whitened_sweep(
    constrained.rows.z_values,
    constrained.rows.z_dofs,
    constrained.rows.z_mask,
    response.diagonal_blocks(),
    jnp.asarray([[-0.5, 0.1, 0.0], [-0.4, -0.1, 0.0]], dtype=jnp.float64),
    jnp.full((2, 3), 1.0e-5, dtype=jnp.float64),
    jnp.asarray([0.5, 0.5], dtype=jnp.float64),
    jnp.zeros((2,), dtype=jnp.float64),
    valid,
    jnp.zeros((2, 3), dtype=jnp.float64),
    dof_count=art.nv,
    iterations=16,
    block_order=schedule.block_order,
    slab_scale=slabs,
    schur_coupling=constrained.schur_coupling,
    schur_solved=constrained.schur_solved,
)
assert bool(jnp.all(jnp.isfinite(impulses))) and bool(jnp.all(impulses[:, 0] >= 0.0))
print("TGS successful:", bool(result.successful), "normal impulses:", np.asarray(impulses[:, 0]))
```

## Executable example 2: Multi-DOF limits, enveloped drives, and fixed/spatial tendons

```python
import jax.numpy as jnp
import numpy as np

from phydrax.applications.robotics import FixedBodyRoutePlan
from phydrax.discretization.particle import (
    BallJointSetPlan,
    D6JointLimitPlan,
    D6JointSetPlan,
    FixedTendonPlan,
    HingeJointSetPlan,
    JointDrivePerformanceEnvelope,
    MultiDOFJointDrivePlan,
    ParticleSetPlan,
    prepare_sparse_articulated_mass,
    ReducedArticulationPlan,
    RigidBodyKinematics,
    RigidBodySetPlan,
    RigidJointGraphPlan,
    SpatialTendonPlan,
    TendonWrapPlan,
)

# 1. Floating-base FREE -> BALL -> D6 -> HINGE articulation (nq=17, nv=14).
particles = ParticleSetPlan(
    jnp.arange(4, dtype=jnp.int64),
    jnp.asarray([3.0, 1.5, 1.2, 0.8], dtype=jnp.float64),
    ambient_dimension=3,
).prepare()
bodies = RigidBodySetPlan(
    jnp.asarray([1, 2, 3, 4], dtype=jnp.int32),
    jnp.asarray(
        [np.diag(np.asarray([0.1, 0.1, 0.1], dtype=np.float64))] * 4,
        dtype=jnp.float64,
    ),
    fixed_mask=jnp.zeros((4,), dtype=jnp.bool_),
).prepare(particles)
reference = RigidBodyKinematics(
    position=jnp.asarray(
        [[0.0, 0.0, 1.0], [0.4, 0.0, 1.0], [0.8, 0.0, 1.0], [1.2, 0.0, 1.0]],
        dtype=jnp.float64,
    ),
    velocity=jnp.zeros((4, 3), dtype=jnp.float64),
    orientation=jnp.asarray([[1.0, 0.0, 0.0, 0.0]] * 4, dtype=jnp.float64),
    angular_velocity=jnp.zeros((4, 3), dtype=jnp.float64),
)
graph = RigidJointGraphPlan(
    ball=BallJointSetPlan(
        jnp.asarray([10], dtype=jnp.int64),
        jnp.asarray([0], dtype=jnp.int64),
        jnp.asarray([1], dtype=jnp.int64),
        jnp.asarray([[0.2, 0.0, 1.0]], dtype=jnp.float64),
    ),
    d6=D6JointSetPlan(
        jnp.asarray([20], dtype=jnp.int64),
        jnp.asarray([1], dtype=jnp.int64),
        jnp.asarray([2], dtype=jnp.int64),
        jnp.asarray([[0.6, 0.0, 1.0]], dtype=jnp.float64),
        translation_mask=(True, False, False),
        rotation_mode="spherical",
    ),
    hinge=HingeJointSetPlan(
        jnp.asarray([30], dtype=jnp.int64),
        jnp.asarray([2], dtype=jnp.int64),
        jnp.asarray([3], dtype=jnp.int64),
        jnp.asarray([[1.0, 0.0, 1.0]], dtype=jnp.float64),
        jnp.asarray([[0.0, 1.0, 0.0]], dtype=jnp.float64),
    ),
).prepare(bodies, reference)
art = ReducedArticulationPlan(
    0,
    jnp.asarray([10, 20, 30], dtype=jnp.int64),
    jnp.asarray([0, 1, 2], dtype=jnp.int64),
    jnp.asarray([1, 2, 3], dtype=jnp.int64),
    root_motion="free",
).prepare(graph, reference)

# Reference configuration with a small pitch rotation on the BALL joint.
q = jnp.asarray(
    [
        0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0,          # free root
        np.cos(0.45), 0.0, np.sin(0.45), 0.0,       # ball joint (~0.9 rad swing)
        0.05, 1.0, 0.0, 0.0, 0.0,                   # D6 (x-slide + spherical)
        0.2,                                        # hinge angle
    ],
    dtype=jnp.float64,
)
v = jnp.zeros((art.nv,), dtype=jnp.float64)
dt = jnp.asarray(1.0 / 120.0, dtype=jnp.float64)
sparse_mass = prepare_sparse_articulated_mass(art, q)

# 2. D6 swing-cone + linear limit and SLERP drive with closed-form motor envelope.
d6_limits = D6JointLimitPlan(
    jnp.asarray([20], dtype=jnp.int64),
    linear_lower=jnp.asarray([[-0.10, 0.0, 0.0]], dtype=jnp.float64),
    linear_upper=jnp.asarray([[0.10, 0.0, 0.0]], dtype=jnp.float64),
    angular_limit_kind="swing-cone",
    swing_y_limit=jnp.asarray([0.6], dtype=jnp.float64),
    swing_z_limit=jnp.asarray([0.5], dtype=jnp.float64),
).prepare(art)
limit_rows = d6_limits.evaluate(q)

envelope = JointDrivePerformanceEnvelope(
    max_effort=20.0,
    max_actuator_velocity=6.0,
    velocity_dependent_resistance=0.15,
    speed_effort_gradient=1.2,
)
ball_drives = MultiDOFJointDrivePlan(
    jnp.asarray([10], dtype=jnp.int64),
    angular_stiffness=80.0,
    angular_damping=4.0,
    drive_kind="slerp",
    mode="box-constrained",
    performance_envelope=envelope,
).prepare(art)
drive_rows = ball_drives.box_constraint_rows(q, v, dt)

# 3. Fixed tendon on scalar hinge + spatial tendon with intermediate pulley & sphere wrap.
fixed_tendon = FixedTendonPlan(
    [0, 1],
    jnp.asarray([30], dtype=jnp.int64),
    jnp.asarray([0.05], dtype=jnp.float64),
    rest_length=0.0,
    stiffness=100.0,
    damping=2.0,
).prepare(art)
fixed_rows = fixed_tendon.constraint_rows(q, v, dt, sparse_mass)

route = FixedBodyRoutePlan(
    ["extensor"],
    [0, 3],
    [0, 1, 3],
)
wraps = TendonWrapPlan(
    [1],
    [2],
    ["sphere"],
    jnp.asarray([[0.0, 0.0, 0.08]], dtype=jnp.float64),
    jnp.asarray([0.05], dtype=jnp.float64),
)
spatial_tendon = SpatialTendonPlan(
    route,
    wraps=wraps,
    rest_length=1.0,
    stiffness=150.0,
    damping=3.0,
    tensile_only=True,
).prepare(
    art,
    jnp.asarray(
        [[0.0, 0.0, 0.06], [0.0, 0.0, 0.08], [0.0, 0.0, 0.06]],
        dtype=jnp.float64,
    ),
)
spatial_rows = spatial_tendon.constraint_rows(q, v, dt, sparse_mass)
wrenches = spatial_tendon.body_wrenches(q, jnp.asarray([15.0], dtype=jnp.float64))

assert bool(jnp.all(jnp.isfinite(limit_rows.jacobian)))
assert bool(jnp.all(jnp.isfinite(drive_rows.impulse_lower)))
assert bool(jnp.all(jnp.isfinite(fixed_rows.effective_inverse_mass)))
assert bool(jnp.all(jnp.isfinite(spatial_rows.spring_jacobian)))
assert wrenches.shape == (4, 6) and bool(jnp.all(jnp.isfinite(wrenches)))
print(
    "spatial length (m):",
    float(spatial_tendon.lengths(q)[0]),
    "fixed r_t:",
    float(fixed_rows.effective_inverse_mass[0]),
)
```

## Related references

- [Contact formulations and closure](guides_contact_formulations.md)
- [Convex cores, quantized subgrid SDFs, and scene queries](guides_convex_and_sdf_contact.md)
- [Contact applications API](api/applications/contact.md)
- [Particle discretization API](api/discretization/particle.md)
