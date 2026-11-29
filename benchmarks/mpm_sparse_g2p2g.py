#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Phase-separated MPM sparse storage, fused G2P2G, μ(I) rheology, and TLMPM benchmarks.

Run directly on CPU with compact defaults (< 30s):
    .venv/bin/python benchmarks/mpm_sparse_g2p2g.py
    .venv/bin/python benchmarks/mpm_sparse_g2p2g.py --quick
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Generic, TypeVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array

import phydrax as phx
from benchmarks._io import write_json_atomic
from benchmarks._runtime import (
    benchmark_driver_fingerprint,
    capture_environment,
    compiler_evidence,
    logical_array_bytes,
    measure_lower_and_compile,
    measure_repeated,
    measure_synchronized,
)
from phydrax.discretization import (
    BoundaryModifiedBSplineBasis,
    FusedG2P2GMPMSchedule,
    TotalLagrangianMPMPlan,
    TotalLagrangianMPMState,
)
from phydrax.discretization.mpm._phases import update_deformation
from phydrax.discretization.mpm._transfer import build_apic_route_payload
from phydrax.discretization.mpm._velocity_transfer import apply_velocity_transfer


_T = TypeVar("_T")
_R = TypeVar("_R")


def _invoke(operation: Callable[[_T], _R], argument: _T) -> _R:
    return operation(argument)


_COMPILED_INVOKE = eqx.filter_jit(_invoke)


@dataclass(frozen=True, slots=True)
class _PhaseMeasurement(Generic[_T, _R]):
    result: _R
    compiled: Callable[[_T], _R]
    lowering_seconds: float
    compilation_seconds: float
    median_seconds: float
    logical_output_bytes: int
    record: dict[str, object]

    @property
    def cold_seconds(self) -> float:
        return self.lowering_seconds + self.compilation_seconds


def _measure_phase(
    operation: Callable[[_T], _R],
    argument: _T,
    *,
    warmup: int,
    repeats: int,
) -> _PhaseMeasurement[_T, _R]:
    # Equinox erases the documented lowering interface from its annotation.
    lowering = _COMPILED_INVOKE.lower  # ty: ignore[unresolved-attribute]
    executable, compilation = measure_lower_and_compile(
        lambda: lowering(operation, argument), lambda lowered: lowered.compile()
    )
    first_result, first_seconds = measure_synchronized(
        lambda: executable(operation, argument)
    )
    _, distribution = measure_repeated(
        lambda: executable(operation, argument),
        warmup=max(warmup - 1, 0),
        repeats=repeats,
    )
    result = first_result
    evidence = compiler_evidence(
        executable.compiled.cost_analysis(),
        executable.compiled.memory_analysis(),
        source="jax-compiled-executable",
        unavailable_reason="Backend does not expose all compiler estimates.",
    )
    median_seconds = distribution.median_seconds
    if median_seconds is None:
        raise ValueError("Duration distribution must contain at least one sample.")
    out_bytes = logical_array_bytes(result)
    record: dict[str, object] = {
        "lowering_seconds": compilation.lowering_seconds,
        "compilation_seconds": compilation.compilation_seconds,
        "first_execution_seconds": first_seconds,
        "cold_total_seconds": (
            compilation.lowering_seconds + compilation.compilation_seconds + first_seconds
        ),
        "steady_seconds": distribution.to_dict(unit="seconds"),
        "compiler": asdict(evidence),
        "logical_output_bytes": out_bytes,
    }
    return _PhaseMeasurement(
        result=result,
        compiled=lambda arg: executable(operation, arg),
        lowering_seconds=compilation.lowering_seconds,
        compilation_seconds=compilation.compilation_seconds,
        median_seconds=median_seconds,
        logical_output_bytes=out_bytes,
        record=record,
    )


def benchmark_block_sparse_storage(
    count: int, *, warmup: int, repeats: int
) -> dict[str, object]:
    """Scenario (a): Base-block {0,1}^d build_state + cached mapped_stencil scatter."""
    cells = 64
    block_shape = (4, 4)
    block_capacity = 64
    channels = 6
    bounds = jnp.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=jnp.float64)
    grid_plan = phx.discretization.TensorGridPlan(
        tuple(
            phx.discretization.UniformAxisSpec(cells, periodic=True, endpoint=False)
            for _ in range(2)
        ),
        axis_names=("x", "y"),
    )
    index_space = grid_plan.prepare_index_space(bounds)

    rng = np.random.default_rng(8100 + count)
    # Localized patch spanning ~36 base blocks (~49 after {0,1}^2 closure) out of 256 total.
    position = jnp.asarray(rng.uniform(0.25, 0.5625, size=(count, 2)), dtype=jnp.float64)
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int32),
        jnp.full((count,), 1.0 / count, dtype=jnp.float64),
        ambient_dimension=2,
    ).prepare()
    splat = phx.discretization.ParticleGridSplatPlan(
        index_space,
        assignment=phx.discretization.TensorBSplineSplatAssignment(2),
    ).prepare(particles)
    routes = _COMPILED_INVOKE(splat.build, position)
    storage = phx.discretization.BlockSparseMPMNodalStoragePlan(
        phx.discretization.SparseBlockTopologyPlan(
            index_space,
            block_shape,
            block_capacity,
            layout=index_space.vertices(),
        )
    )
    payload = jnp.asarray(
        rng.normal(size=routes.stencil.indices.shape + (channels,)),
        dtype=jnp.float64,
    )

    build_phase = _measure_phase(
        storage.build_state, routes, warmup=warmup, repeats=repeats
    )
    built = build_phase.result
    cached_phase = _measure_phase(
        lambda args: storage.scatter_route_payload(splat, args[0], args[1], args[2]),
        (routes, built, payload),
        warmup=warmup,
        repeats=repeats,
    )
    uncached_phase = _measure_phase(
        lambda args: storage.scatter_route_payload(splat, args[0], args[1], args[2]),
        (routes, built.topology, payload),
        warmup=warmup,
        repeats=repeats,
    )

    scat_cached = cached_phase.result
    scat_uncached = uncached_phase.result
    scatter_defect = float(jnp.max(jnp.abs(scat_cached.values - scat_uncached.values)))
    active_blocks = int(built.topology.evidence.required_blocks)
    total_blocks = (cells // block_shape[0]) * (cells // block_shape[1])
    virtual_workspace_bytes = int(
        dict(splat.preparation.resource_counts)["scalar_workspace_bytes"]
    )
    sparse_nodal_bytes = logical_array_bytes(scat_cached.values)
    equivalent_dense_nodal_bytes = cells * cells * channels * 8

    successful = bool(
        built.topology.evidence.successful
        & scat_cached.successful
        & scat_uncached.successful
        & (scatter_defect == 0.0)
        & (virtual_workspace_bytes == 0)
        & (active_blocks <= block_capacity)
    )
    return {
        "scenario": "block_sparse_storage",
        "particle_count": count,
        "grid_shape": [cells, cells],
        "block_shape": list(block_shape),
        "total_grid_blocks": total_blocks,
        "block_capacity": block_capacity,
        "active_blocks": active_blocks,
        "build_us_per_particle": 1.0e6 * build_phase.median_seconds / count,
        "cached_scatter_us_per_particle": 1.0e6 * cached_phase.median_seconds / count,
        "uncached_scatter_us_per_particle": (
            1.0e6 * uncached_phase.median_seconds / count
        ),
        "cached_vs_uncached_scatter_speedup": (
            uncached_phase.median_seconds / cached_phase.median_seconds
        ),
        "bit_exact_scatter_defect": scatter_defect,
        "virtual_grid_workspace_bytes": virtual_workspace_bytes,
        "logical_storage_state_bytes": logical_array_bytes(built),
        "sparse_nodal_payload_bytes": sparse_nodal_bytes,
        "equivalent_dense_nodal_payload_bytes": equivalent_dense_nodal_bytes,
        "nodal_memory_reduction_ratio": (
            equivalent_dense_nodal_bytes / max(sparse_nodal_bytes, 1)
        ),
        "phases": {
            "build_state_base_block": build_phase.record,
            "scatter_cached_mapped_stencil": cached_phase.record,
            "scatter_uncached_lookup": uncached_phase.record,
        },
        "successful": successful,
    }


def benchmark_fused_g2p2g(count: int, *, warmup: int, repeats: int) -> dict[str, object]:
    """Scenario (b): FusedG2P2GMPMSchedule vs unfused G2P + constitutive + P2G."""
    dimension = 2
    cells = 32
    bounds = jnp.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=jnp.float64)
    grid = phx.discretization.TensorGridPlan(
        tuple(
            phx.discretization.UniformAxisSpec(cells, periodic=True, endpoint=False)
            for _ in range(dimension)
        ),
        axis_names=("x", "y"),
    ).prepare(bounds)
    rng = np.random.default_rng(8200 + count)
    position = jnp.asarray(
        rng.uniform(0.15, 0.85, size=(count, dimension)), dtype=jnp.float64
    )
    active = jnp.ones((count,), dtype=jnp.bool_)
    ref_vol = jnp.full((count,), 0.49 / count, dtype=jnp.float64)
    mass = 1000.0 * ref_vol
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int32),
        mass,
        active_mask=active,
        ambient_dimension=dimension,
    ).prepare()
    splat = phx.discretization.ParticleGridSplatPlan(
        grid,
        assignment=phx.discretization.TensorBSplineSplatAssignment(2),
    ).prepare(particles)

    material = phx.applications.solid_mechanics.NeoHookeanMPMConstitutivePlan(dimension)
    params = phx.applications.solid_mechanics.NeoHookeanParameters.from_shear_bulk(
        3.0e3, 9.0e3
    )
    vel_before = jnp.asarray(
        rng.normal(scale=0.1, size=splat.target_shape + (dimension,)),
        dtype=jnp.float64,
    )
    vel_after = vel_before + jnp.asarray(
        rng.normal(scale=0.04, size=splat.target_shape + (dimension,)),
        dtype=jnp.float64,
    )
    p_vel = jnp.asarray(rng.normal(scale=0.1, size=(count, dimension)), dtype=jnp.float64)
    eye = jnp.broadcast_to(
        jnp.eye(dimension, dtype=jnp.float64), (count, dimension, dimension)
    )
    # Undeformed F = I has exact zero stress/energy; wave speed c = sqrt((K + 4G/3) / rho).
    init_wave_speed = math.sqrt((9.0e3 + 4.0 * 3.0e3 / 3.0) / 1000.0)
    p_state = phx.discretization.MPMParticleState(
        position=position,
        velocity=p_vel,
        deformation_gradient=eye,
        affine_velocity=jnp.zeros_like(eye),
        reference_volume=ref_vol,
        first_piola=jnp.zeros_like(eye),
        reference_energy_density=jnp.zeros((count,), dtype=jnp.float64),
        maximum_wave_speed=jnp.full((count,), init_wave_speed, dtype=jnp.float64),
        material_state=material.initialize_state((count,), jnp.float64),
    )
    dt = jnp.asarray(1.0e-3, dtype=jnp.float64)
    transfer = phx.discretization.APICTransferPlan()
    advection = phx.discretization.TransferredVelocityAdvectionPlan()
    ext_accel = jnp.broadcast_to(
        jnp.asarray([0.0, -9.81], dtype=jnp.float64), (count, dimension)
    )
    schedule = FusedG2P2GMPMSchedule(4, halo_width=2)

    def run_unfused(
        args: tuple[phx.discretization.MPMParticleState, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
        state_in, vb_in, va_in = args
        routes_n = splat.build(state_in.position, active_mask=active)
        g2p = apply_velocity_transfer(
            transfer, advection, routes_n, vb_in, va_in, state_in.velocity, active
        )
        next_pos = state_in.position + dt * g2p.advection_velocity
        next_f = update_deformation(
            state_in.deformation_gradient, g2p.velocity_gradient, dt
        )
        resp = material.evaluate(
            next_f,
            state_in.material_state,
            mass / ref_vol,
            params,
            dt,
            dt,
        )
        routes_next = splat.build(next_pos, active_mask=active)
        grid_mass = splat.deposit_content(routes_next, mass).content
        payload = build_apic_route_payload(
            routes_next,
            mass,
            g2p.velocity,
            g2p.affine_velocity,
            ref_vol,
            resp.first_piola,
            next_f,
            ext_accel,
            active,
        )
        scatter = splat.scatter_route_payload(routes_next, payload).values
        return (
            next_pos,
            g2p.velocity,
            next_f,
            resp.first_piola,
            grid_mass,
            scatter[..., :dimension],
            scatter[..., dimension : 2 * dimension],
            scatter[..., 2 * dimension :],
        )

    fused_phase = _measure_phase(
        lambda args: schedule.fused_step(
            splat,
            material,
            transfer,
            advection,
            args[0],
            args[1],
            args[2],
            mass,
            dt,
            params,
            external_acceleration=ext_accel,
        ),
        (p_state, vel_before, vel_after),
        warmup=warmup,
        repeats=repeats,
    )
    unfused_phase = _measure_phase(
        run_unfused,
        (p_state, vel_before, vel_after),
        warmup=warmup,
        repeats=repeats,
    )

    fused = fused_phase.result
    (
        ref_pos,
        ref_vel,
        ref_f,
        ref_piola,
        ref_mass,
        ref_mom,
        ref_fint,
        ref_fext,
    ) = unfused_phase.result

    defects = {
        "position": float(jnp.max(jnp.abs(fused.particles.position - ref_pos))),
        "velocity": float(jnp.max(jnp.abs(fused.particles.velocity - ref_vel))),
        "deformation_gradient": float(
            jnp.max(jnp.abs(fused.particles.deformation_gradient - ref_f))
        ),
        "first_piola": float(jnp.max(jnp.abs(fused.particles.first_piola - ref_piola))),
        "grid_mass": float(jnp.max(jnp.abs(fused.grid_mass - ref_mass))),
        "grid_momentum": float(jnp.max(jnp.abs(fused.grid_momentum - ref_mom))),
        "grid_internal_force": float(
            jnp.max(jnp.abs(fused.grid_internal_force - ref_fint))
        ),
        "grid_external_force": float(
            jnp.max(jnp.abs(fused.grid_external_force - ref_fext))
        ),
    }
    max_defect = max(defects.values())
    successful = bool(fused.successful & (max_defect < 1.0e-10))
    return {
        "scenario": "fused_g2p2g_schedule",
        "particle_count": count,
        "grid_shape": [cells, cells],
        "fused_us_per_particle": 1.0e6 * fused_phase.median_seconds / count,
        "unfused_us_per_particle": 1.0e6 * unfused_phase.median_seconds / count,
        "fused_particles_per_second": count / fused_phase.median_seconds,
        "unfused_particles_per_second": count / unfused_phase.median_seconds,
        "fused_vs_unfused_speedup": (
            unfused_phase.median_seconds / fused_phase.median_seconds
        ),
        "parity_defects": defects,
        "max_parity_defect": max_defect,
        "logical_input_bytes": logical_array_bytes((p_state, vel_before, vel_after)),
        "phases": {
            "fused_g2p2g": fused_phase.record,
            "unfused_g2p_constitutive_p2g": unfused_phase.record,
        },
        "successful": successful,
    }


def _random_rotated_3d_deformations(count: int, seed: int) -> Array:
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(count, 3, 3))
    rotations = np.empty((count, 3, 3), dtype=np.float64)
    for idx in range(count):
        q_mat, r_mat = np.linalg.qr(raw[idx])
        signs = np.where(np.diag(r_mat) >= 0.0, 1.0, -1.0)
        q_mat = q_mat * signs[None, :]
        if np.linalg.det(q_mat) < 0.0:
            q_mat[:, 0] = -q_mat[:, 0]
        rotations[idx] = q_mat
    vol = rng.uniform(-0.04, -0.02, size=(count,))
    # Span active plastic shear from near the static friction knee up to fast flow.
    shear = rng.uniform(0.025, 0.14, size=(count,))
    diag = np.exp(np.stack((vol / 3.0 + shear, vol / 3.0 - shear, vol / 3.0), axis=-1))
    scaled = rotations * diag[:, None, :]
    deformations = np.matmul(scaled, np.swapaxes(rotations, -1, -2))
    return jnp.asarray(deformations, dtype=jnp.float64)


def benchmark_mu_i_constitutive(
    count: int, *, warmup: int, repeats: int
) -> dict[str, object]:
    """Scenario (c): Citardauq closed-form MuI vs Barker-Gray-2017 LocalRootPlan."""
    mat_citardauq = phx.applications.solid_mechanics.MuIMPMConstitutivePlan(
        1000.0, 3000.0, regularization="jop"
    )
    mat_barker = phx.applications.solid_mechanics.MuIMPMConstitutivePlan(
        1000.0, 3000.0, regularization="barker-gray-2017"
    )
    params = phx.rheology.MuIParameters(
        0.383,
        0.643,
        0.279,
        0.001,
        2500.0,
        barker_alpha=1.9,
        barker_mu_infinity=0.05,
    )
    deformations = _random_rotated_3d_deformations(count, seed=8300 + count)
    history = mat_citardauq.initialize_state((count,), jnp.float64)
    density = jnp.full((count,), 1500.0, dtype=jnp.float64)
    zero_time = jnp.asarray(0.0, dtype=jnp.float64)
    dt = jnp.asarray(0.01, dtype=jnp.float64)

    citardauq_phase = _measure_phase(
        lambda args: mat_citardauq.evaluate(
            args[0], args[1], args[2], params, zero_time, dt
        ),
        (deformations, history, density),
        warmup=warmup,
        repeats=repeats,
    )
    barker_phase = _measure_phase(
        lambda args: mat_barker.evaluate(
            args[0], args[1], args[2], params, zero_time, dt
        ),
        (deformations, history, density),
        warmup=warmup,
        repeats=repeats,
    )

    res_cit = citardauq_phase.result
    res_bg = barker_phase.result
    cit_yield_res = float(jnp.max(jnp.abs(res_cit.diagnostics["yield_residual"])))
    bg_yield_res = float(jnp.max(jnp.abs(res_bg.diagnostics["yield_residual"])))
    cit_plastic_frac = float(jnp.mean(res_cit.branch_code == 1))
    bg_plastic_frac = float(jnp.mean(res_bg.branch_code == 1))
    bg_min_hadamard = float(jnp.min(res_bg.diagnostics["hadamard_margin"]))

    successful = bool(
        jnp.all(res_cit.successful)
        & jnp.all(res_bg.successful)
        & (cit_plastic_frac == 1.0)
        & (bg_plastic_frac == 1.0)
        & (cit_yield_res < 1.0e-11)
        & (bg_yield_res < 1.0e-10)
    )
    return {
        "scenario": "mu_i_constitutive_throughput",
        "particle_count": count,
        "citardauq_us_per_particle": 1.0e6 * citardauq_phase.median_seconds / count,
        "barker_gray_us_per_particle": 1.0e6 * barker_phase.median_seconds / count,
        "citardauq_particles_per_second": count / citardauq_phase.median_seconds,
        "barker_gray_particles_per_second": count / barker_phase.median_seconds,
        "citardauq_speedup_over_barker_gray_root": (
            barker_phase.median_seconds / citardauq_phase.median_seconds
        ),
        "citardauq_max_yield_residual": cit_yield_res,
        "barker_gray_max_yield_residual": bg_yield_res,
        "citardauq_plastic_branch_fraction": cit_plastic_frac,
        "barker_gray_plastic_branch_fraction": bg_plastic_frac,
        "barker_gray_min_hadamard_margin": bg_min_hadamard,
        "logical_input_bytes": logical_array_bytes((deformations, history, density)),
        "phases": {
            "citardauq_closed_form": citardauq_phase.record,
            "barker_gray_2017_local_root": barker_phase.record,
        },
        "successful": successful,
    }


def benchmark_tlmpm(count: int, *, warmup: int, repeats: int) -> dict[str, object]:
    """Scenario (d): TotalLagrangianMPMPlan frozen-route step & singular-value CFL."""
    dimension = 2
    grid_points = 17
    grid = phx.discretization.TensorGridPlan(
        tuple(
            phx.discretization.UniformAxisSpec(grid_points, periodic=False, endpoint=True)
            for _ in range(dimension)
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=jnp.float64))

    side = math.ceil(math.sqrt(count))
    axis = np.linspace(0.2, 0.8, side, dtype=np.float64)
    gx, gy = np.meshgrid(axis, axis, indexing="ij")
    pts = np.stack((gx.reshape(-1), gy.reshape(-1)), axis=-1)[:count]
    ref_pos = jnp.asarray(pts, dtype=jnp.float64)
    volume = jnp.full((count,), 0.36 / count, dtype=jnp.float64)
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int32),
        1000.0 * volume,
        ambient_dimension=dimension,
    ).prepare()
    splat = phx.discretization.ParticleGridSplatPlan(
        grid,
        assignment=BoundaryModifiedBSplineBasis(2),
        boundary="reject",
    ).prepare(particles)
    material = phx.applications.solid_mechanics.NeoHookeanMPMConstitutivePlan(dimension)
    params = phx.applications.solid_mechanics.NeoHookeanParameters.from_shear_bulk(
        4.0e3, 1.0e4
    )
    plan = TotalLagrangianMPMPlan(
        phx.discretization.APICTransferPlan(),
        schedule=phx.discretization.USLMPMSchedule(),
    )
    prepared, prepare_seconds = measure_synchronized(
        lambda: plan.prepare(splat, material, ref_pos, volume)
    )
    center = jnp.mean(ref_pos, axis=0, keepdims=True)
    v0 = 0.05 * (ref_pos - center)
    eye = jnp.broadcast_to(
        jnp.eye(dimension, dtype=jnp.float64), (count, dimension, dimension)
    )

    def _init_state(args: tuple[Array, Array, Array]) -> TotalLagrangianMPMState:
        pos, vel, f_mat = args
        return prepared.initialize_state(
            params, position=pos, velocity=vel, deformation_gradient=f_mat
        )

    state = _COMPILED_INVOKE(_init_state, (ref_pos, v0, eye))

    cfl_phase = _measure_phase(
        lambda args: prepared.singular_value_cfl(args[0], args[1]),
        (state.deformation_gradient, state.maximum_wave_speed),
        warmup=warmup,
        repeats=repeats,
    )
    dt_cfl, min_sigma = cfl_phase.result
    dt = jnp.asarray(0.25 * float(dt_cfl), dtype=jnp.float64)

    step_phase = _measure_phase(
        lambda s: prepared.step(s, dt, params),
        state,
        warmup=warmup,
        repeats=repeats,
    )
    step_res = step_phase.result

    # Rigid 90-degree rotation objectivity sanity check (reuses compiled init & CFL!).
    rot90 = jnp.asarray([[0.0, -1.0], [1.0, 0.0]], dtype=jnp.float64)
    f_rot = jnp.broadcast_to(rot90, (count, 2, 2))
    pos_rot = center + (ref_pos - center) @ rot90.T
    rot_state = _COMPILED_INVOKE(_init_state, (pos_rot, jnp.zeros_like(v0), f_rot))
    _, rot_sigma = cfl_phase.compiled(
        (rot_state.deformation_gradient, rot_state.maximum_wave_speed)
    )
    rot_stress_defect = float(jnp.max(jnp.abs(rot_state.first_piola)))
    rot_sigma_error = abs(float(rot_sigma) - 1.0)

    lin_defect = float(step_res.ledger.linear_momentum_defect)
    ang_defect = float(step_res.ledger.angular_momentum_defect)
    energy_defect = float(step_res.ledger.energy_balance_defect)
    successful = bool(
        step_res.successful
        & jnp.isfinite(dt_cfl)
        & (float(dt_cfl) > 0.0)
        & (lin_defect < 1.0e-11)
        & (ang_defect < 1.0e-11)
        & (rot_stress_defect < 1.0e-12)
        & (rot_sigma_error < 1.0e-12)
    )
    return {
        "scenario": "total_lagrangian_mpm",
        "particle_count": count,
        "grid_shape": [grid_points, grid_points],
        "prepare_seconds": prepare_seconds,
        "step_us_per_particle": 1.0e6 * step_phase.median_seconds / count,
        "step_particles_per_second": count / step_phase.median_seconds,
        "cfl_us_per_particle": 1.0e6 * cfl_phase.median_seconds / count,
        "cfl_particles_per_second": count / cfl_phase.median_seconds,
        "cfl_step_limit_seconds": float(dt_cfl),
        "minimum_singular_value": float(min_sigma),
        "minimum_jacobian": float(step_res.minimum_jacobian),
        "linear_momentum_defect": lin_defect,
        "angular_momentum_defect": ang_defect,
        "energy_balance_defect": energy_defect,
        "rigid_rotation_90deg_stress_defect": rot_stress_defect,
        "rigid_rotation_90deg_sigma_error": rot_sigma_error,
        "logical_frozen_route_bytes": logical_array_bytes(prepared.routes_ref),
        "logical_state_bytes": logical_array_bytes(state),
        "phases": {
            "singular_value_cfl": cfl_phase.record,
            "frozen_route_explicit_step": step_phase.record,
        },
        "successful": successful,
    }


def _build_summary(
    sparse_cases: list[dict[str, object]],
    fused_cases: list[dict[str, object]],
    mui_cases: list[dict[str, object]],
    tlmpm_cases: list[dict[str, object]],
) -> dict[str, object]:
    return {
        "block_sparse_storage": [
            {
                "particles": case["particle_count"],
                "active_blocks": case["active_blocks"],
                "cached_scatter_speedup": case["cached_vs_uncached_scatter_speedup"],
                "nodal_memory_reduction_ratio": case["nodal_memory_reduction_ratio"],
                "successful": case["successful"],
            }
            for case in sparse_cases
        ],
        "fused_g2p2g_schedule": [
            {
                "particles": case["particle_count"],
                "fused_us_per_particle": case["fused_us_per_particle"],
                "unfused_us_per_particle": case["unfused_us_per_particle"],
                "fused_vs_unfused_speedup": case["fused_vs_unfused_speedup"],
                "max_parity_defect": case["max_parity_defect"],
                "successful": case["successful"],
            }
            for case in fused_cases
        ],
        "mu_i_constitutive_throughput": [
            {
                "particles": case["particle_count"],
                "citardauq_us_per_particle": case["citardauq_us_per_particle"],
                "barker_gray_us_per_particle": case["barker_gray_us_per_particle"],
                "citardauq_speedup_over_local_root": case[
                    "citardauq_speedup_over_barker_gray_root"
                ],
                "successful": case["successful"],
            }
            for case in mui_cases
        ],
        "total_lagrangian_mpm": [
            {
                "particles": case["particle_count"],
                "step_us_per_particle": case["step_us_per_particle"],
                "cfl_us_per_particle": case["cfl_us_per_particle"],
                "linear_momentum_defect": case["linear_momentum_defect"],
                "successful": case["successful"],
            }
            for case in tlmpm_cases
        ],
    }


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a compact fast verification sweep on CPU.",
    )
    parser.add_argument("--particles", type=int, nargs="+", default=None)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--output", type=str)
    parser.add_argument(
        "--contended",
        action="store_true",
        help="Record concurrent scientific workloads honestly.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_arguments()
    repeats = (3 if args.quick else 5) if args.repeats is None else args.repeats
    warmup = (2 if args.quick else 3) if args.warmup is None else args.warmup
    if repeats < 1 or warmup < 0:
        raise ValueError("repeats must be positive and warmup must be nonnegative.")

    particles = (
        ((64, 256) if args.quick else (64, 256, 1024))
        if args.particles is None
        else tuple(args.particles)
    )
    if not particles or any(count < 1 for count in particles):
        raise ValueError("particles must contain positive integers.")

    sparse_cases = [
        benchmark_block_sparse_storage(count, warmup=warmup, repeats=repeats)
        for count in particles
    ]
    fused_cases = [
        benchmark_fused_g2p2g(count, warmup=warmup, repeats=repeats)
        for count in particles
    ]
    mui_cases = [
        benchmark_mu_i_constitutive(count, warmup=warmup, repeats=repeats)
        for count in particles
    ]
    tlmpm_cases = [
        benchmark_tlmpm(count, warmup=warmup, repeats=repeats) for count in particles
    ]

    driver_path = Path(__file__).resolve()
    project_root = driver_path.parents[1]
    environment = capture_environment()
    evidence_fields = (
        "benchmark",
        "environment",
        "contended",
        "quick",
        "summary",
        "scenarios",
        "passed",
    )
    all_cases = sparse_cases + fused_cases + mui_cases + tlmpm_cases
    payload = {
        "benchmark": "mpm_sparse_g2p2g",
        "identity": {
            "benchmark_driver_fingerprint": benchmark_driver_fingerprint(
                project_root, driver_path
            ),
            "package_fingerprint": environment.package_fingerprint,
            "evidence_fields": sorted(evidence_fields),
        },
        "environment": environment.to_dict(),
        "contended": bool(args.contended),
        "quick": bool(args.quick),
        "summary": _build_summary(sparse_cases, fused_cases, mui_cases, tlmpm_cases),
        "scenarios": {
            "block_sparse_storage": sparse_cases,
            "fused_g2p2g_schedule": fused_cases,
            "mu_i_constitutive_throughput": mui_cases,
            "total_lagrangian_mpm": tlmpm_cases,
        },
        "passed": all(bool(case["successful"]) for case in all_cases),
    }
    if args.output:
        write_json_atomic(args.output, payload)
    else:
        print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    if not payload["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
