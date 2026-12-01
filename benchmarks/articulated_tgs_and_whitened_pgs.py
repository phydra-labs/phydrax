#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Phase-separated benchmark for TGS articulated stepping, whitened PGS, and batched multi-DOF dynamics.

Measures host preparation, JAX lowering, XLA compilation, warmed steady-state
execution, logical I/O bytes, and compiler cost/memory analysis across:

1. Constraint-block sweeps (`B` blocks) covering:
   - Unconstrained `MassWhitenedContactResponse` + `pgs_whitened_sweep` with
     Tonge active-slab scaling and `PGSStageSchedule.articulation_contact_last`;
   - Woodbury bilateral-Schur `ConstrainedMassWhitenedContactResponse` +
     `pgs_whitened_sweep` (eliminating mimic/loop bilateral rows in O(depth + r_B));
   - End-to-end `PreparedTGSArticulatedStep.step` under `TemporalGaussSeidelPolicy`
     with speculative CCD, bounce lookahead, and active-slab splitting.
2. Parallel-world `jax.vmap` multi-DOF / floating-base articulated dynamics
   (`prepare_articulated_mass` and `reduced_forward_dynamics` on a floating-base
   `FREE -> BALL -> D6 -> HINGE` articulation with `nq != nv`) across world
   counts `W`.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from benchmarks._io import write_json_atomic
from benchmarks._runtime import (
    capture_environment,
    compiler_evidence,
    CompilerMemoryAnalysis,
    logical_array_bytes,
    measure_host,
    measure_lower_and_compile,
    measure_repeated,
)
from phydrax.applications.contact import (
    ArticulatedActuationMode,
    ArticulatedContactSource,
    compute_active_slab_scales,
    ConstrainedMassWhitenedContactResponse,
    MassWhitenedContactResponse,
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
    BallJointSetPlan,
    ConstrainedMassWhitenedRows,
    D6JointSetPlan,
    HingeJointSetPlan,
    MassWhitenedRows,
    MimicJointCouplingPlan,
    ParticleSetPlan,
    prepare_articulated_mass,
    prepare_bilateral_constraints,
    prepare_sparse_articulated_mass,
    PreparedLiftedJointCoordinates,
    PreparedReducedArticulation,
    reduced_forward_dynamics,
    ReducedArticulationPlan,
    RigidBodyKinematics,
    RigidBodySetPlan,
    RigidJointGraphPlan,
    whiten_bilateral_schur_rows,
    whiten_constraint_rows,
)


_T = TypeVar("_T")


class _CompiledExecutable(Protocol):
    def cost_analysis(self) -> Mapping[str, float] | None: ...

    def memory_analysis(self) -> CompilerMemoryAnalysis | None: ...


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Validated CLI configuration for the TGS and whitened-PGS benchmark."""

    constraint_counts: tuple[int, ...]
    world_counts: tuple[int, ...]
    pgs_iterations: int
    tgs_substeps: int
    smoke: bool
    warmup: int
    repeats: int
    output_json: Path | None


def _compiler_record(compiled: _CompiledExecutable) -> dict[str, Any]:
    evidence = compiler_evidence(
        compiled.cost_analysis(),
        compiled.memory_analysis(),
        source="jax-compiled-executable",
    )
    return {
        "flops": evidence.flops,
        "bytes_accessed": evidence.bytes_accessed,
        "argument_bytes": evidence.argument_bytes,
        "output_bytes": evidence.output_bytes,
        "temporary_bytes": evidence.temporary_bytes,
        "generated_code_bytes": evidence.generated_code_bytes,
        "unavailable_reason": evidence.unavailable_reason,
    }


def _measure_compiled_phase(
    name: str,
    fn: Callable[[Any], _T],
    payload: Any,
    *,
    warmup: int,
    repeats: int,
    work_items: int,
) -> tuple[_T, dict[str, Any]]:
    dynamic, static = eqx.partition(payload, eqx.is_array)

    def _entry(leaves: Any) -> _T:
        return fn(eqx.combine(leaves, static))

    jitted = jax.jit(_entry)
    compiled, compilation = measure_lower_and_compile(
        lambda: jitted.lower(dynamic),
        lambda lowered: lowered.compile(),
    )
    result, execution = measure_repeated(
        lambda: compiled(dynamic),
        warmup=warmup,
        repeats=repeats,
    )
    median_s = execution.median_seconds
    throughput = None if median_s is None or median_s <= 0.0 else work_items / median_s
    record: dict[str, Any] = {
        "phase": name,
        "work_items": work_items,
        "lowering_seconds": compilation.lowering_seconds,
        "compilation_seconds": compilation.compilation_seconds,
        "execution": execution.to_milliseconds_dict(),
        "items_per_second": throughput,
        "input_logical_bytes": logical_array_bytes(dynamic),
        "output_logical_bytes": logical_array_bytes(result),
        "compiler": _compiler_record(compiled),
    }
    return result, record


def _build_hinge_chain(
    link_count: int,
    *,
    link_length: float = 0.5,
    link_mass: float = 1.5,
) -> tuple[PreparedReducedArticulation, MimicJointCouplingPlan]:
    """Prepare a fixed-base planar hinge chain with a two-row mimic coupling."""
    body_count = link_count + 1
    masses = np.full((body_count,), link_mass, dtype=np.float64)
    inertia_diag = (1.0 / 12.0) * link_mass * link_length * link_length
    inertias = np.broadcast_to(
        np.diag(np.asarray([inertia_diag, inertia_diag, inertia_diag], dtype=np.float64)),
        (body_count, 3, 3),
    ).copy()
    fixed_mask = np.zeros((body_count,), dtype=np.bool_)
    fixed_mask[0] = True

    particles = ParticleSetPlan(
        jnp.arange(body_count, dtype=jnp.int64),
        jnp.asarray(masses, dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    bodies = RigidBodySetPlan(
        jnp.arange(1, body_count + 1, dtype=jnp.int32),
        jnp.asarray(inertias, dtype=jnp.float64),
        fixed_mask=jnp.asarray(fixed_mask, dtype=jnp.bool_),
    ).prepare(particles)

    positions = np.zeros((body_count, 3), dtype=np.float64)
    for idx in range(1, body_count):
        positions[idx, 0] = (idx - 0.5) * link_length
        positions[idx, 2] = 0.25
    orientations = np.zeros((body_count, 4), dtype=np.float64)
    orientations[:, 0] = 1.0
    reference = RigidBodyKinematics(
        position=jnp.asarray(positions, dtype=jnp.float64),
        velocity=jnp.zeros((body_count, 3), dtype=jnp.float64),
        orientation=jnp.asarray(orientations, dtype=jnp.float64),
        angular_velocity=jnp.zeros((body_count, 3), dtype=jnp.float64),
    )

    joint_ids = np.arange(10, 10 + link_count, dtype=np.int64)
    parents = np.arange(link_count, dtype=np.int64)
    children = np.arange(1, body_count, dtype=np.int64)
    anchors = np.zeros((link_count, 3), dtype=np.float64)
    for idx in range(link_count):
        anchors[idx, 0] = idx * link_length
        anchors[idx, 2] = 0.25
    axes = np.broadcast_to(
        np.asarray([0.0, 1.0, 0.0], dtype=np.float64), (link_count, 3)
    ).copy()
    graph = RigidJointGraphPlan(
        hinge=HingeJointSetPlan(joint_ids, parents, children, anchors, axes)
    ).prepare(bodies, reference)
    art = ReducedArticulationPlan(
        0,
        jnp.asarray(joint_ids, dtype=jnp.int64),
        jnp.asarray(parents, dtype=jnp.int64),
        jnp.asarray(children, dtype=jnp.int64),
        root_motion="fixed",
    ).prepare(graph, reference)
    mimics = MimicJointCouplingPlan(
        follower_joint_ids=jnp.asarray([joint_ids[1], joint_ids[3]], dtype=jnp.int64),
        leader_joint_ids=jnp.asarray([joint_ids[0], joint_ids[2]], dtype=jnp.int64),
        multiplier=jnp.asarray([1.0, -0.5], dtype=jnp.float64),
        offset=jnp.asarray([0.0, 0.0], dtype=jnp.float64),
    )
    return art, mimics


def _build_synthetic_contact_rows(
    art: PreparedReducedArticulation,
    mimics: MimicJointCouplingPlan,
    block_count: int,
    *,
    seed: int,
) -> tuple[
    MassWhitenedContactResponse,
    ConstrainedMassWhitenedContactResponse,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    PGSStageSchedule,
]:
    """Prepare unconstrained and Woodbury-Schur whitened contact rows on a chain."""
    rng = np.random.default_rng(seed)
    q0 = jnp.asarray(
        0.15 * np.sin(np.arange(art.nq, dtype=np.float64)), dtype=jnp.float64
    )
    v0 = jnp.zeros((art.nv,), dtype=jnp.float64)
    dt = jnp.asarray(1.0 / 120.0, dtype=jnp.float64)
    sparse_mass = prepare_sparse_articulated_mass(art, q0)
    bilateral = prepare_bilateral_constraints(art, sparse_mass, q0, v0, dt, mimics=mimics)

    body_count = art.body_ids.shape[0]
    moving_bodies = body_count - 1
    left_np = 1 + (np.arange(block_count, dtype=np.int32) % moving_bodies)
    right_np = np.full((block_count,), -1, dtype=np.int32)
    local_j = np.zeros((block_count, 3, 6), dtype=np.float64)
    normals = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    t1 = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
    t2 = np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
    offsets = rng.uniform(-0.2, 0.2, size=(block_count, 3)).astype(np.float64)
    for idx in range(block_count):
        r = offsets[idx]
        local_j[idx, 0, :3] = normals
        local_j[idx, 0, 3:] = np.cross(r, normals)
        local_j[idx, 1, :3] = t1
        local_j[idx, 1, 3:] = np.cross(r, t1)
        local_j[idx, 2, :3] = t2
        local_j[idx, 2, 3:] = np.cross(r, t2)

    valid = jnp.ones((block_count,), dtype=jnp.bool_)
    left_bodies = jnp.asarray(left_np, dtype=jnp.int32)
    right_bodies = jnp.asarray(right_np, dtype=jnp.int32)
    rows: MassWhitenedRows = whiten_constraint_rows(
        sparse_mass,
        left_bodies,
        right_bodies,
        jnp.asarray(local_j, dtype=jnp.float64),
        valid=valid,
    )
    constrained_rows: ConstrainedMassWhitenedRows = whiten_bilateral_schur_rows(
        rows, bilateral
    )
    response = MassWhitenedContactResponse(rows)
    constrained_response = ConstrainedMassWhitenedContactResponse(constrained_rows)

    free_vel_np = np.zeros((block_count, 3), dtype=np.float64)
    free_vel_np[:, 0] = rng.uniform(-1.2, -0.1, size=(block_count,))
    free_vel_np[:, 1] = rng.uniform(-0.5, 0.5, size=(block_count,))
    free_vel_np[:, 2] = rng.uniform(-0.5, 0.5, size=(block_count,))
    free_velocity = jnp.asarray(free_vel_np, dtype=jnp.float64)
    compliance = jnp.full((block_count, 3), 1.0e-5, dtype=jnp.float64)
    friction = jnp.full((block_count,), 0.6, dtype=jnp.float64)
    adhesion = jnp.zeros((block_count,), dtype=jnp.float64)
    slab_scales = compute_active_slab_scales(
        left_bodies,
        right_bodies,
        valid,
        max_slabs=8,
        body_count=body_count,
        dtype=jnp.float64,
    )
    schedule = PGSStageSchedule.articulation_contact_last(block_count, block_count)
    return (
        response,
        constrained_response,
        free_velocity,
        compliance,
        friction,
        adhesion,
        valid,
        slab_scales,
        schedule,
    )


def _build_tgs_chain_step(
    art: PreparedReducedArticulation,
    block_count: int,
    *,
    tgs_substeps: int,
) -> tuple[PreparedTGSArticulatedStep, ArticulatedContactSource]:
    """Prepare a multi-link articulated TGS contact step with `block_count` sphere-plane routes."""
    coords = PreparedLiftedJointCoordinates(art)
    moving_bodies = art.body_ids.shape[0] - 1
    prim_body_ids = 1 + (np.arange(block_count, dtype=np.int64) % moving_bodies)
    slots_per_body = max(1, math.ceil(block_count / moving_bodies))
    local_offsets = np.zeros((block_count, 3), dtype=np.float64)
    for idx in range(block_count):
        slot = idx // moving_bodies
        frac = (slot + 0.5) / slots_per_body - 0.5
        local_offsets[idx, 0] = 0.30 * frac
        local_offsets[idx, 1] = 0.04 * ((slot % 3) - 1)
        local_offsets[idx, 2] = -0.17

    geom = ArticulatedCollisionGeometry(
        art,
        primitive_ids=np.arange(block_count, dtype=np.int64),
        primitive_body_ids=prim_body_ids,
        primitive_kinds=(ArticulatedPrimitiveKind.SPHERE,) * block_count,
        local_first=local_offsets,
        local_second=local_offsets,
        radii=np.full((block_count,), 0.08, dtype=np.float64),
        plane_ids=np.asarray([1000], dtype=np.int64),
        plane_normals=np.asarray([[0.0, 0.0, 1.0]], dtype=np.float64),
        plane_offsets=np.asarray([0.0], dtype=np.float64),
        primitive_material_ids=np.full((block_count,), 1, dtype=np.int64),
        plane_material_ids=np.asarray([2], dtype=np.int64),
    )
    policy = TemporalGaussSeidelPolicy(
        substeps=tgs_substeps,
        velocity_iterations=2,
        substep_pgs_iterations=1,
        enable_speculative_ccd=True,
        enable_bounce_lookahead=True,
        speculative_margin=0.04,
        contact_compliance=1.0e-5,
        pass_order="articulation-contact-last",
        active_slab_policy=TongeActiveSlabPolicy(
            enable_dynamic_mass_splitting=True, max_slabs=8
        ),
    )
    step = PreparedTGSArticulatedStep(
        art,
        coords,
        policy,
        actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
        geometry=geom,
        material_pairs=np.asarray([[1, 2]], dtype=np.int32),
        static_friction=np.asarray([0.6], dtype=np.float64),
        dynamic_friction=np.asarray([0.5], dtype=np.float64),
        route_capacities=(0, 0, 0, 0, block_count, 0),
        activation_distance=0.06,
    )
    q0 = jnp.zeros((art.nq,), dtype=jnp.float64)
    w0 = jnp.zeros((art.nq,), dtype=jnp.int32)
    v0 = jnp.zeros((art.nv,), dtype=jnp.float64)
    return step, step.initial_source(q0, w0, v0)


def _benchmark_constraint_case(
    block_count: int,
    *,
    pgs_iterations: int,
    tgs_substeps: int,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    (art, mimics), chain_prep_seconds = measure_host(lambda: _build_hinge_chain(6))
    (
        (
            response,
            constrained_response,
            free_velocity,
            compliance,
            friction,
            adhesion,
            valid,
            slab_scales,
            schedule,
        ),
        whiten_prep_seconds,
    ) = measure_host(
        lambda: _build_synthetic_contact_rows(
            art, mimics, block_count, seed=1000 + block_count
        )
    )
    initial_impulse = jnp.zeros((block_count, 3), dtype=jnp.float64)
    dof_count = response.rows.dof_count

    def _run_whitened_pgs(
        args: tuple[
            MassWhitenedContactResponse,
            Array,
            Array,
            Array,
            Array,
            Array,
            Array,
            Array,
            Array,
        ],
    ) -> tuple[Array, Array]:
        resp, v_free, comp, mu, adh, mask, p0, slabs, order = args
        diag = resp.diagonal_blocks()
        return pgs_whitened_sweep(
            resp.rows.z_values,
            resp.rows.z_dofs,
            resp.rows.z_mask,
            diag,
            v_free,
            comp,
            mu,
            adh,
            mask,
            p0,
            dof_count=dof_count,
            iterations=pgs_iterations,
            block_order=order,
            slab_scale=slabs,
        )

    (pgs_p, _pgs_w), pgs_record = _measure_compiled_phase(
        "mass_whitened_pgs_sweep",
        _run_whitened_pgs,
        (
            response,
            free_velocity,
            compliance,
            friction,
            adhesion,
            valid,
            initial_impulse,
            slab_scales,
            schedule.block_order,
        ),
        warmup=warmup,
        repeats=repeats,
        work_items=block_count * pgs_iterations,
    )

    def _run_constrained_pgs(
        args: tuple[
            ConstrainedMassWhitenedContactResponse,
            Array,
            Array,
            Array,
            Array,
            Array,
            Array,
            Array,
            Array,
        ],
    ) -> tuple[Array, Array]:
        resp, v_free, comp, mu, adh, mask, p0, slabs, order = args
        constrained = resp.constrained
        diag = resp.diagonal_blocks()
        return pgs_whitened_sweep(
            constrained.rows.z_values,
            constrained.rows.z_dofs,
            constrained.rows.z_mask,
            diag,
            v_free,
            comp,
            mu,
            adh,
            mask,
            p0,
            dof_count=dof_count,
            iterations=pgs_iterations,
            block_order=order,
            slab_scale=slabs,
            schur_coupling=constrained.schur_coupling,
            schur_solved=constrained.schur_solved,
        )

    (cpgs_p, _cpgs_w), cpgs_record = _measure_compiled_phase(
        "constrained_whitened_pgs_sweep",
        _run_constrained_pgs,
        (
            constrained_response,
            free_velocity,
            compliance,
            friction,
            adhesion,
            valid,
            initial_impulse,
            slab_scales,
            schedule.block_order,
        ),
        warmup=warmup,
        repeats=repeats,
        work_items=block_count * pgs_iterations,
    )

    (tgs_step, tgs_source), tgs_prep_seconds = measure_host(
        lambda: _build_tgs_chain_step(art, block_count, tgs_substeps=tgs_substeps)
    )
    actuation = jnp.zeros((art.nv,), dtype=jnp.float64)
    gravity = jnp.asarray([0.0, 0.0, -9.81], dtype=jnp.float64)
    dt = jnp.asarray(1.0 / 60.0, dtype=jnp.float64)

    def _run_tgs(
        args: tuple[
            PreparedTGSArticulatedStep,
            ArticulatedContactSource,
            Array,
            Array,
            Array,
        ],
    ) -> tuple[Array, Array, Array, Array]:
        step_owner, src, act, grav, h = args
        res = step_owner.step(src, act, grav, h)
        return (
            res.successful,
            res.accepted.velocity,
            res.contact_impulses,
            res.evidence.maximum_penetration,
        )

    (tgs_ok, _tgs_v, tgs_imp, tgs_pen), tgs_record = _measure_compiled_phase(
        "tgs_articulated_step",
        _run_tgs,
        (tgs_step, tgs_source, actuation, gravity, dt),
        warmup=warmup,
        repeats=repeats,
        work_items=block_count * tgs_substeps,
    )

    return {
        "constraint_blocks": block_count,
        "dof_count": dof_count,
        "pgs_iterations": pgs_iterations,
        "tgs_substeps": tgs_substeps,
        "host_preparation_seconds": {
            "hinge_chain": chain_prep_seconds,
            "whitened_rows": whiten_prep_seconds,
            "tgs_step": tgs_prep_seconds,
        },
        "phases": {
            "mass_whitened_pgs_sweep": pgs_record,
            "constrained_whitened_pgs_sweep": cpgs_record,
            "tgs_articulated_step": tgs_record,
        },
        "diagnostics": {
            "whitened_pgs_normal_impulse_sum": float(
                np.sum(np.asarray(pgs_p[:, 0], dtype=np.float64))
            ),
            "constrained_pgs_normal_impulse_sum": float(
                np.sum(np.asarray(cpgs_p[:, 0], dtype=np.float64))
            ),
            "tgs_successful": bool(np.asarray(tgs_ok)),
            "tgs_max_penetration": float(np.asarray(tgs_pen, dtype=np.float64)),
            "tgs_impulse_l2_norm": float(
                np.linalg.norm(np.asarray(tgs_imp, dtype=np.float64))
            ),
        },
    }


def _build_floating_multidof_articulation() -> PreparedReducedArticulation:
    """Prepare a 4-body floating-base articulation: FREE -> BALL -> D6 -> HINGE."""
    masses = np.asarray([4.0, 2.0, 1.5, 1.0], dtype=np.float64)
    inertias = np.asarray(
        [
            np.diag([0.25, 0.30, 0.20]),
            np.diag([0.08, 0.08, 0.06]),
            np.diag([0.06, 0.05, 0.05]),
            np.diag([0.03, 0.04, 0.03]),
        ],
        dtype=np.float64,
    )
    particles = ParticleSetPlan(
        jnp.arange(4, dtype=jnp.int64),
        jnp.asarray(masses, dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    bodies = RigidBodySetPlan(
        jnp.arange(1, 5, dtype=jnp.int32),
        jnp.asarray(inertias, dtype=jnp.float64),
        fixed_mask=jnp.zeros((4,), dtype=jnp.bool_),
    ).prepare(particles)

    positions = np.asarray(
        [
            [0.0, 0.0, 1.2],
            [0.45, 0.0, 1.2],
            [0.95, 0.0, 1.2],
            [1.40, 0.0, 1.2],
        ],
        dtype=np.float64,
    )
    orientations = np.broadcast_to(
        np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (4, 4)
    ).copy()
    reference = RigidBodyKinematics(
        position=jnp.asarray(positions, dtype=jnp.float64),
        velocity=jnp.zeros((4, 3), dtype=jnp.float64),
        orientation=jnp.asarray(orientations, dtype=jnp.float64),
        angular_velocity=jnp.zeros((4, 3), dtype=jnp.float64),
    )

    ball = BallJointSetPlan(
        jnp.asarray([10], dtype=jnp.int64),
        jnp.asarray([0], dtype=jnp.int64),
        jnp.asarray([1], dtype=jnp.int64),
        jnp.asarray([[0.25, 0.0, 1.2]], dtype=jnp.float64),
    )
    d6 = D6JointSetPlan(
        jnp.asarray([20], dtype=jnp.int64),
        jnp.asarray([1], dtype=jnp.int64),
        jnp.asarray([2], dtype=jnp.int64),
        jnp.asarray([[0.70, 0.0, 1.2]], dtype=jnp.float64),
        translation_mask=(True, False, False),
        rotation_mode="spherical",
    )
    hinge = HingeJointSetPlan(
        jnp.asarray([30], dtype=jnp.int64),
        jnp.asarray([2], dtype=jnp.int64),
        jnp.asarray([3], dtype=jnp.int64),
        jnp.asarray([[1.15, 0.0, 1.2]], dtype=jnp.float64),
        jnp.asarray([[0.0, 1.0, 0.0]], dtype=jnp.float64),
    )
    graph = RigidJointGraphPlan(ball=ball, d6=d6, hinge=hinge).prepare(bodies, reference)
    return ReducedArticulationPlan(
        0,
        jnp.asarray([10, 20, 30], dtype=jnp.int64),
        jnp.asarray([0, 1, 2], dtype=jnp.int64),
        jnp.asarray([1, 2, 3], dtype=jnp.int64),
        root_motion="free",
    ).prepare(graph, reference)


def _sample_unit_quaternions(rng: np.random.Generator, count: int) -> np.ndarray:
    raw = rng.normal(size=(count, 4)).astype(np.float64)
    raw[:, 0] = np.abs(raw[:, 0]) + 1.0
    norms = np.linalg.norm(raw, axis=-1, keepdims=True)
    return raw / np.maximum(norms, 1.0e-12)


def _generate_multidof_world_batch(
    art: PreparedReducedArticulation,
    world_count: int,
    *,
    seed: int,
) -> tuple[Array, Array, Array, Array]:
    """Generate valid batched states for FREE(7) + BALL(4) + D6(1+4) + HINGE(1)."""
    rng = np.random.default_rng(seed)
    q = np.zeros((world_count, art.nq), dtype=np.float64)
    # Free root: translation (0:3) + unit quaternion (3:7)
    q[:, 0:3] = rng.uniform(-1.0, 1.0, size=(world_count, 3))
    q[:, 2] += 1.5
    q[:, 3:7] = _sample_unit_quaternions(rng, world_count)
    # Ball joint: unit quaternion (7:11)
    q[:, 7:11] = _sample_unit_quaternions(rng, world_count)
    # D6 joint: 1 translation (11) + unit quaternion (12:16)
    q[:, 11] = rng.uniform(-0.15, 0.15, size=(world_count,))
    q[:, 12:16] = _sample_unit_quaternions(rng, world_count)
    # Hinge joint: scalar angle (16)
    q[:, 16] = rng.uniform(-0.8, 0.8, size=(world_count,))

    v = rng.uniform(-1.5, 1.5, size=(world_count, art.nv)).astype(np.float64)
    tau = rng.uniform(-3.0, 3.0, size=(world_count, art.nv)).astype(np.float64)
    gravity = jnp.asarray([0.0, 0.0, -9.81], dtype=jnp.float64)
    return (
        jnp.asarray(q, dtype=jnp.float64),
        jnp.asarray(v, dtype=jnp.float64),
        jnp.asarray(tau, dtype=jnp.float64),
        gravity,
    )


def _benchmark_world_case(
    world_count: int,
    *,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    art, art_prep_seconds = measure_host(_build_floating_multidof_articulation)
    q_batch, v_batch, tau_batch, gravity = _generate_multidof_world_batch(
        art, world_count, seed=5000 + world_count
    )

    def _batched_mass(
        args: tuple[PreparedReducedArticulation, Array],
    ) -> tuple[Array, Array]:
        articulation, qs = args

        def _one(q: Array) -> tuple[Array, Array]:
            mass = prepare_articulated_mass(articulation, q)
            return mass.evidence.successful, mass.evidence.minimum_pivot

        return jax.vmap(_one)(qs)

    (mass_ok, mass_min_pivot), mass_record = _measure_compiled_phase(
        "vmap_prepare_articulated_mass",
        _batched_mass,
        (art, q_batch),
        warmup=warmup,
        repeats=repeats,
        work_items=world_count,
    )

    def _batched_rfd(
        args: tuple[PreparedReducedArticulation, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array]:
        articulation, qs, vs, taus, grav = args

        def _one(q: Array, v: Array, tau: Array) -> tuple[Array, Array, Array]:
            res = reduced_forward_dynamics(articulation, q, v, tau, grav)
            return res.acceleration, res.successful, res.inverse_forward_residual

        return jax.vmap(_one)(qs, vs, taus)

    (rfd_acc, rfd_ok, rfd_res), rfd_record = _measure_compiled_phase(
        "vmap_reduced_forward_dynamics",
        _batched_rfd,
        (art, q_batch, v_batch, tau_batch, gravity),
        warmup=warmup,
        repeats=repeats,
        work_items=world_count,
    )

    return {
        "world_count": world_count,
        "nq": art.nq,
        "nv": art.nv,
        "host_preparation_seconds": art_prep_seconds,
        "phases": {
            "vmap_prepare_articulated_mass": mass_record,
            "vmap_reduced_forward_dynamics": rfd_record,
        },
        "diagnostics": {
            "mass_all_successful": bool(np.all(np.asarray(mass_ok))),
            "mass_min_pivot": float(np.min(np.asarray(mass_min_pivot, dtype=np.float64))),
            "rfd_all_successful": bool(np.all(np.asarray(rfd_ok))),
            "rfd_max_residual": float(np.max(np.asarray(rfd_res, dtype=np.float64))),
            "rfd_mean_accel_norm": float(
                np.mean(np.linalg.norm(np.asarray(rfd_acc, dtype=np.float64), axis=-1))
            ),
        },
    }


def _parse_args(argv: list[str] | None = None) -> BenchmarkConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a compact smoke sweep (B=8, W=1,4) for fast verification.",
    )
    parser.add_argument(
        "--constraint-counts",
        type=int,
        nargs="+",
        default=None,
        help="Constraint block counts B (default: 8 for --smoke, else 16 64 256).",
    )
    parser.add_argument(
        "--world-counts",
        type=int,
        nargs="+",
        default=None,
        help="Parallel world counts W (default: 1 4 for --smoke, else 1 64 512).",
    )
    parser.add_argument("--pgs-iterations", type=int, default=None)
    parser.add_argument("--tgs-substeps", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    constraint_counts = (
        ((8,) if args.smoke else (16, 64, 256))
        if args.constraint_counts is None
        else tuple(args.constraint_counts)
    )
    world_counts = (
        ((1, 4) if args.smoke else (1, 64, 512))
        if args.world_counts is None
        else tuple(args.world_counts)
    )
    if not constraint_counts or any(c < 1 for c in constraint_counts):
        raise ValueError("constraint_counts must contain positive integers.")
    if not world_counts or any(w < 1 for w in world_counts):
        raise ValueError("world_counts must contain positive integers.")

    pgs_iterations = (
        (12 if args.smoke else 24) if args.pgs_iterations is None else args.pgs_iterations
    )
    tgs_substeps = (
        (4 if args.smoke else 8) if args.tgs_substeps is None else args.tgs_substeps
    )
    repeats = (2 if args.smoke else 5) if args.repeats is None else args.repeats
    if pgs_iterations < 1 or tgs_substeps < 1 or args.warmup < 0 or repeats < 1:
        raise ValueError(
            "pgs_iterations, tgs_substeps, and repeats must be >= 1 and warmup >= 0."
        )
    return BenchmarkConfig(
        constraint_counts=constraint_counts,
        world_counts=world_counts,
        pgs_iterations=pgs_iterations,
        tgs_substeps=tgs_substeps,
        smoke=bool(args.smoke),
        warmup=args.warmup,
        repeats=repeats,
        output_json=args.output_json,
    )


def run_benchmark(config: BenchmarkConfig) -> dict[str, Any]:
    constraint_records = [
        _benchmark_constraint_case(
            block_count,
            pgs_iterations=config.pgs_iterations,
            tgs_substeps=config.tgs_substeps,
            warmup=config.warmup,
            repeats=config.repeats,
        )
        for block_count in config.constraint_counts
    ]
    world_records = [
        _benchmark_world_case(
            world_count,
            warmup=config.warmup,
            repeats=config.repeats,
        )
        for world_count in config.world_counts
    ]
    return {
        "benchmark": "articulated_tgs_and_whitened_pgs",
        "smoke": config.smoke,
        "environment": capture_environment().to_dict(),
        "constraint_sweeps": constraint_records,
        "batched_multidof_worlds": world_records,
    }


def main(argv: list[str] | None = None) -> None:
    config = _parse_args(argv)
    payload = run_benchmark(config)
    if config.output_json is not None:
        write_json_atomic(config.output_json, payload)
    else:
        print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
