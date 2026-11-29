#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Phase-separated SPH viscoplastic rheometry, hydrostatic, dual-criteria, and SDF tube-map benchmarks.

Run directly on CPU with compact defaults (< 30s):
    .venv/bin/python benchmarks/sph_viscoplastic_rheometry.py
    .venv/bin/python benchmarks/sph_viscoplastic_rheometry.py --quick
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
import jax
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
    AbstractSPHSmoothingKernel,
    DeviatoricStressDivergencePlan,
    DualCriteriaWCSPHPlan,
    FourtakasDensityDiffusionPlan,
    HarmonicApparentViscosityPlan,
    ImplicitWeilerViscosityPlan,
    pade11_density_step,
    TubeMapBoundaryPlan,
    WallBoundaryState,
)
from phydrax.equations import LinearBarotropicMaterial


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


def _regular_cloud(
    dimension: int,
    grid_n: int,
    *,
    length: float = 1.0,
    jitter: float = 0.0,
    seed: int = 17,
    smoothing_factor: float = 1.5,
    reference_density: float = 1000.0,
    periodic: bool = True,
) -> tuple[
    phx.discretization.ParticleDiscretization,
    Array,
    phx.discretization.ParticleBox,
    phx.discretization.PreparedDenseParticleNeighborhood,
    phx.discretization.ParticlePairRelation,
    phx.discretization.ParticlePairGeometry,
    Array,
    phx.discretization.WendlandC2SPHKernel,
    float,
    phx.discretization.ParticleExecutionPolicy,
    phx.discretization.ParticlePrecisionPolicy,
]:
    spacing = length / grid_n
    coords_1d = (np.arange(grid_n, dtype=np.float64) + 0.5) * spacing
    grids = np.meshgrid(*([coords_1d] * dimension), indexing="ij")
    pts = np.stack([grid.reshape(-1) for grid in grids], axis=-1)
    if jitter > 0.0:
        rng = np.random.default_rng(seed)
        pts = pts + rng.uniform(-jitter * spacing, jitter * spacing, size=pts.shape)
        if periodic:
            pts = np.mod(pts, length)
    count = pts.shape[0]
    masses = np.full((count,), reference_density * (spacing**dimension), dtype=np.float64)
    particles = phx.discretization.ParticleSetPlan(
        np.arange(count, dtype=np.int32),
        masses,
        ambient_dimension=dimension,
    ).prepare()
    box = phx.discretization.ParticleBox(
        np.zeros((dimension,), dtype=np.float64),
        np.full((dimension,), length, dtype=np.float64),
        periodic_axes=(periodic,) * dimension,
    )
    position = jnp.asarray(pts, dtype=jnp.float64)
    prepared_nb = phx.discretization.DenseParticleNeighborhoodPlan(
        max(count * (count - 1) // 2, 1), box=box
    ).prepare(particles)
    kernel = phx.discretization.WendlandC2SPHKernel(dimension)
    h = smoothing_factor * spacing

    def _build_pairs(
        pos: Array,
    ) -> tuple[
        phx.discretization.ParticlePairRelation,
        phx.discretization.ParticlePairGeometry,
        Array,
    ]:
        nb_state = prepared_nb.build(pos)
        geom = phx.discretization.particle_pair_geometry(
            pos, nb_state.pair_relation, box=box
        )
        phys = geom.valid & (geom.distance < kernel.support_radius(h))
        return nb_state.pair_relation, geom, phys

    pair_relation, geometry, physical = _COMPILED_INVOKE(_build_pairs, position)
    execution = phx.discretization.ParticleExecutionPolicy(accumulation="deterministic")
    precision = phx.discretization.ParticlePrecisionPolicy()
    return (
        particles,
        position,
        box,
        prepared_nb,
        pair_relation,
        geometry,
        physical,
        kernel,
        h,
        execution,
        precision,
    )


def _make_wall_particles(
    positions: Array, normals: Array, volumes: Array, spacing: float
) -> phx.discretization.PreparedWallParticles:
    count, dimension = positions.shape
    wall_particles = phx.discretization.ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int32),
        volumes,
        ambient_dimension=dimension,
        name="rheometer-plate-wall",
    ).prepare()
    quality = phx.discretization.WallParticleQualityReport(
        count,
        jnp.min(volumes),
        jnp.max(volumes),
        jnp.asarray(spacing, dtype=positions.dtype),
        jnp.asarray(0.0, dtype=positions.dtype),
        "rheometer-plate-quality",
    )
    return phx.discretization.PreparedWallParticles(
        positions,
        normals,
        volumes,
        wall_particles,
        quality,
        "rheometer-plate-prepared",
    )


def _parallel_plate_torque_case(
    grid_n: int,
    bingham: phx.rheology.GeneralizedNewtonianLaw,
    *,
    warmup: int,
    repeats: int,
) -> dict[str, object]:
    gap = 0.05
    plate_half = 0.05
    dx = (2.0 * plate_half) / grid_n
    dz = gap / grid_n
    h = 1.6 * max(dx, dz)
    rho0 = 1000.0
    omega = 6.0

    xy_1d = -plate_half + (np.arange(grid_n, dtype=np.float64) + 0.5) * dx
    z_1d = (np.arange(grid_n, dtype=np.float64) + 0.5) * dz
    fx, fy, fz = np.meshgrid(xy_1d, xy_1d, z_1d, indexing="ij")
    fluid_pts = np.stack((fx.reshape(-1), fy.reshape(-1), fz.reshape(-1)), axis=-1)
    fluid_pos = jnp.asarray(fluid_pts, dtype=jnp.float64)
    fluid_count = fluid_pos.shape[0]
    fluid_vel = (omega * fluid_pos[:, 2:3] / gap) * jnp.stack(
        (-fluid_pos[:, 1], fluid_pos[:, 0], jnp.zeros_like(fluid_pos[:, 0])), axis=-1
    )
    fluid_rho = jnp.full((fluid_count,), rho0, dtype=jnp.float64)
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(fluid_count, dtype=jnp.int32),
        jnp.full((fluid_count,), rho0 * dx * dx * dz, dtype=jnp.float64),
        ambient_dimension=3,
        name="rheometer-fluid",
    ).prepare()
    neighborhood = phx.discretization.DenseParticleNeighborhoodPlan(
        max(fluid_count * (fluid_count - 1) // 2, 1)
    ).prepare(particles)

    wx, wy = np.meshgrid(xy_1d, xy_1d, indexing="ij")
    wall_pts = np.stack(
        (wx.reshape(-1), wy.reshape(-1), np.zeros((grid_n * grid_n,), dtype=np.float64)),
        axis=-1,
    )
    wall_pos = jnp.asarray(wall_pts, dtype=jnp.float64)
    wall_norm = jnp.broadcast_to(
        jnp.asarray([[0.0, 0.0, 1.0]], dtype=jnp.float64), wall_pos.shape
    )
    wall_vol = jnp.full((wall_pos.shape[0],), dx * dx * dz, dtype=jnp.float64)
    wall = _make_wall_particles(wall_pos, wall_norm, wall_vol, dx)

    material = LinearBarotropicMaterial(rho0, 40.0)
    kernel = phx.discretization.WendlandC2SPHKernel(3)
    origin = jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64)
    wall_plan = phx.discretization.AdamiWallBoundaryPlan(
        material,
        slip="no-slip",
        kinematic_viscosity=0.0,
    )
    wall_state = WallBoundaryState(
        wall,
        wall_plan,
        torque_reference=origin,
        non_newtonian_wall_shear=True,
    )

    harmonic_dyn = phx.discretization.PreparedWeaklyCompressibleSPHDynamics(
        particles,
        neighborhood,
        phx.discretization.WeaklyCompressibleSPHMethodPlan(
            kernel,
            h,
            density=phx.discretization.ContinuityDensityPlan(),
            physical_viscosity=HarmonicApparentViscosityPlan(bingham),
        ),
        material,
        wall_boundary=wall_state,
    )
    state = harmonic_dyn.initialize_state(fluid_pos, fluid_vel, fluid_rho)

    harm_phase = _measure_phase(
        lambda s: harmonic_dyn.diagnostics(0.0, s),
        state,
        warmup=warmup,
        repeats=repeats,
    )
    harm_wall = harm_phase.result.wall_interaction
    if harm_wall is None:
        raise ValueError("Parallel-plate rheometer diagnostics omitted wall_interaction.")

    harm_torque = harm_wall.torque(origin)
    harm_defect = float(jnp.linalg.norm(harm_wall.ledger.action_reaction_defect))
    successful = bool(
        harm_wall.successful & (harm_torque[2] > 0.0) & (harm_defect < 1e-11)
    )
    return {
        "fluid_particles": fluid_count,
        "wall_particles": wall_pos.shape[0],
        "torque_vector_n_m": [float(v) for v in np.asarray(harm_torque)],
        "axial_torque_z_n_m": float(harm_torque[2]),
        "action_reaction_defect": harm_defect,
        "phases": {
            "wall_diagnostics": harm_phase.record,
        },
        "successful": successful,
    }


def benchmark_bingham_couette_3d(
    grid_n: int, *, warmup: int, repeats: int
) -> dict[str, object]:
    """Scenario (a): 3D Bingham Couette viscosity plans & parallel-plate wall torque."""
    length = 0.05
    (
        particles,
        position,
        _box,
        _prepared_nb,
        pairs,
        geometry,
        physical,
        kernel,
        h,
        execution,
        precision,
    ) = _regular_cloud(
        3,
        grid_n,
        length=length,
        jitter=0.04,
        seed=7100 + grid_n,
        smoothing_factor=1.5,
        reference_density=1000.0,
        periodic=True,
    )
    density = jnp.full((particles.capacity,), 1000.0, dtype=jnp.float64)
    phase_z = 2.0 * math.pi * position[:, 2] / length
    velocity = jnp.stack(
        (0.6 * jnp.sin(phase_z), 0.25 * jnp.cos(phase_z), jnp.zeros_like(phase_z)),
        axis=-1,
    )
    bingham = phx.rheology.GeneralizedNewtonianLaw(
        "bingham",
        1.0,
        consistency_pa_s_n=2.0,
        yield_stress_pa=12.0,
        regularization_s=25.0,
        yield_regularization="papanastasiou",
    )
    harmonic_plan = HarmonicApparentViscosityPlan(bingham)
    deviatoric_plan = DeviatoricStressDivergencePlan(bingham)
    implicit_plan = ImplicitWeilerViscosityPlan(
        law=bingham,
        solver="cg",
        use_block_jacobi=True,
        relative_tolerance=1e-10,
        absolute_tolerance=1e-12,
        maximum_iterations=400,
    )

    dt_explicit = float(harmonic_plan.explicit_viscous_step_limit(h, jnp.min(density)))
    timestep_gain = 100.0
    dt_implicit = jnp.asarray(timestep_gain * dt_explicit, dtype=jnp.float64)

    harm_phase = _measure_phase(
        lambda v: harmonic_plan.evaluate(
            particles,
            pairs,
            geometry,
            v,
            density,
            kernel=kernel,
            smoothing_length=h,
            physical_pairs=physical,
            execution=execution,
            precision=precision,
        ),
        velocity,
        warmup=warmup,
        repeats=repeats,
    )
    dev_phase = _measure_phase(
        lambda v: deviatoric_plan.evaluate(
            particles,
            pairs,
            geometry,
            v,
            density,
            kernel=kernel,
            smoothing_length=h,
            physical_pairs=physical,
            execution=execution,
            precision=precision,
        ),
        velocity,
        warmup=warmup,
        repeats=repeats,
    )
    imp_phase = _measure_phase(
        lambda v: implicit_plan.solve(
            particles,
            pairs,
            geometry,
            v,
            density,
            dt_implicit,
            kernel=kernel,
            smoothing_length=h,
            physical_pairs=physical,
            execution=execution,
            precision=precision,
        ),
        velocity,
        warmup=warmup,
        repeats=repeats,
    )

    harm_mom_defect = float(jnp.linalg.norm(jnp.sum(harm_phase.result.force, axis=0)))
    dev_mom_defect = float(jnp.linalg.norm(jnp.sum(dev_phase.result.force, axis=0)))
    imp_mom_defect = float(jnp.linalg.norm(jnp.sum(imp_phase.result.force, axis=0)))
    masses = particles.safe_masses[:, None]
    mom_before = jnp.sum(masses * velocity, axis=0)
    mom_after = jnp.sum(masses * imp_phase.result.velocity, axis=0)
    imp_impulse_defect = float(jnp.linalg.norm(mom_after - mom_before))
    ke_before = 0.5 * float(jnp.sum(masses * velocity * velocity))
    ke_after = 0.5 * float(
        jnp.sum(masses * imp_phase.result.velocity * imp_phase.result.velocity)
    )
    wall_torque_obs = _parallel_plate_torque_case(
        grid_n, bingham, warmup=warmup, repeats=repeats
    )

    successful = bool(
        imp_phase.result.converged
        & imp_phase.result.successful
        & (harm_mom_defect < 1e-11)
        & (dev_mom_defect < 1e-11)
        & (imp_mom_defect < 1e-9)
        & (imp_impulse_defect < 1e-9)
        & (0.0 < ke_after < ke_before)
        & (float(harm_phase.result.dissipation_rate) > 0.0)
        & (float(dev_phase.result.dissipation_rate) > 0.0)
        & (float(imp_phase.result.dissipation_rate) > 0.0)
        & bool(wall_torque_obs["successful"])
    )
    return {
        "scenario": "bingham_couette_3d",
        "grid_n": grid_n,
        "particle_count": particles.capacity,
        "dt_explicit_seconds": dt_explicit,
        "dt_implicit_seconds": float(dt_implicit),
        "stable_timestep_gain": timestep_gain,
        "amortized_per_unit_time_speedup_estimate_vs_harmonic": (
            timestep_gain * harm_phase.median_seconds / imp_phase.median_seconds
        ),
        "pcg_iterations": int(imp_phase.result.iterations),
        "pcg_converged": bool(imp_phase.result.converged),
        "kinetic_energy_ratio": ke_after / ke_before,
        "momentum_conservation_defects": {
            "harmonic_force_sum": harm_mom_defect,
            "deviatoric_force_sum": dev_mom_defect,
            "implicit_force_sum": imp_mom_defect,
            "implicit_momentum_drift": imp_impulse_defect,
        },
        "dissipation_rates": {
            "harmonic": float(harm_phase.result.dissipation_rate),
            "deviatoric": float(dev_phase.result.dissipation_rate),
            "implicit": float(imp_phase.result.dissipation_rate),
        },
        "phases": {
            "harmonic_apparent_viscosity": harm_phase.record,
            "deviatoric_stress_divergence": dev_phase.record,
            "implicit_weiler_block_jacobi_pcg": imp_phase.record,
        },
        "parallel_plate_wall_torque": wall_torque_obs,
        "logical_input_bytes": logical_array_bytes((position, velocity, density)),
        "successful": successful,
    }


def benchmark_fourtakas_hydrostatic_column(
    grid_n: int, *, warmup: int, repeats: int
) -> dict[str, object]:
    """Scenario (b): Fourtakas arbitrary-g hydrostatic column + Padé(1,1) density step."""
    (
        particles,
        position,
        _box,
        _prepared_nb,
        pairs,
        geometry,
        physical,
        kernel,
        h,
        execution,
        precision,
    ) = _regular_cloud(
        2,
        grid_n,
        length=1.0,
        jitter=0.10,
        seed=7200 + grid_n,
        smoothing_factor=1.6,
        reference_density=1000.0,
        periodic=False,
    )
    material = LinearBarotropicMaterial(1000.0, 40.0)
    gravity = jnp.asarray([3.1, -9.3], dtype=jnp.float64)
    x_ref = jnp.asarray([0.5, 0.5], dtype=jnp.float64)
    p_ref = material.pressure(jnp.asarray(material.reference_density, dtype=jnp.float64))
    p_hydro = p_ref + material.reference_density * jnp.sum(
        gravity[None, :] * (position - x_ref[None, :]), axis=-1
    )
    rho_hydro = material.density_from_pressure(p_hydro)
    dt = jnp.asarray(0.25 * h / 40.0, dtype=jnp.float64)

    fourtakas_plan = FourtakasDensityDiffusionPlan(gravity, delta=0.1)
    mc_plan = phx.discretization.MolteniColagrossiDensityDiffusionPlan(0.1)

    def fourtakas_step(rho: Array) -> tuple[Array, Array]:
        diff = fourtakas_plan.evaluate(
            particles,
            rho,
            material,
            pairs,
            geometry,
            physical,
            kernel,
            h,
            execution,
            precision=precision,
        )
        rho_next = pade11_density_step(rho, diff.rate, dt)
        return rho_next, diff.rate

    def mc_step(rho: Array) -> tuple[Array, Array]:
        diff = phx.discretization.sph_density_diffusion_rate(
            mc_plan,
            particles,
            rho,
            material.sound_speed(rho),
            pairs,
            geometry,
            physical,
            kernel,
            h,
            execution,
        )
        rho_next = pade11_density_step(rho, diff.rate, dt)
        return rho_next, diff.rate

    fourtakas_phase = _measure_phase(
        fourtakas_step, rho_hydro, warmup=warmup, repeats=repeats
    )
    mc_phase = _measure_phase(mc_step, rho_hydro, warmup=warmup, repeats=repeats)

    rho_next_f, rate_f = fourtakas_phase.result
    rho_next_mc, _ = mc_phase.result
    p_next_f = material.pressure(rho_next_f)
    p_next_mc = material.pressure(rho_next_mc)
    p_scale = float(jnp.maximum(jnp.max(jnp.abs(p_hydro)), 1.0))
    fourtakas_p_err = float(jnp.max(jnp.abs(p_next_f - p_hydro)))
    mc_p_err = float(jnp.max(jnp.abs(p_next_mc - p_hydro)))

    # Reuse the already-compiled Fourtakas executable on a dynamic density bump.
    bump = 0.5 * jnp.exp(-jnp.sum((position - x_ref[None, :]) ** 2, axis=-1) / 0.08)
    rho_pert = rho_hydro + bump
    _, pert_rate = fourtakas_phase.compiled(rho_pert)
    pert_conservation_defect = float(
        jnp.abs(jnp.sum((particles.safe_masses / rho_pert) * pert_rate))
    )
    max_hydro_rate = float(jnp.max(jnp.abs(rate_f)))
    strictly_positive = bool(jnp.all(rho_next_f > 0.0))

    successful = bool(
        strictly_positive
        and (fourtakas_p_err < 1e-8)
        and (max_hydro_rate < 1e-10)
        and (mc_p_err > 1e-2)
        and (pert_conservation_defect < 1e-12)
    )
    return {
        "scenario": "fourtakas_hydrostatic_column",
        "grid_n": grid_n,
        "particle_count": particles.capacity,
        "gravity_m_s2": [float(v) for v in np.asarray(gravity)],
        "step_size_seconds": float(dt),
        "fourtakas_max_hydrostatic_density_rate": max_hydro_rate,
        "fourtakas_hydrostatic_pressure_error_pa": fourtakas_p_err,
        "fourtakas_relative_pressure_error": fourtakas_p_err / p_scale,
        "uncorrected_mc_hydrostatic_pressure_error_pa": mc_p_err,
        "hydrostatic_error_reduction_factor": (mc_p_err / max(fourtakas_p_err, 1e-30)),
        "perturbed_volume_conservation_defect": pert_conservation_defect,
        "pade11_strictly_positive": strictly_positive,
        "phases": {
            "fourtakas_pade11_step": fourtakas_phase.record,
            "uncorrected_mc_pade11_step": mc_phase.record,
        },
        "logical_input_bytes": logical_array_bytes((position, rho_hydro)),
        "successful": successful,
    }


def benchmark_dual_criteria_wcsph(
    grid_n: int, acoustic_substeps: int, *, warmup: int, repeats: int
) -> dict[str, object]:
    """Scenario (c): Dual-Criteria frozen-neighbor WCSPH vs standard WCSPH."""
    (
        particles,
        position,
        _box,
        prepared_nb,
        _pairs,
        _geometry,
        _physical,
        kernel,
        h,
        execution,
        precision,
    ) = _regular_cloud(
        2,
        grid_n,
        length=1.0,
        jitter=0.0,
        smoothing_factor=1.5,
        reference_density=1000.0,
        periodic=True,
    )
    material = phx.equations.TaitBarotropicMaterial(1000.0, 20.0)
    visc = phx.discretization.MorrisViscosityPlan(0.02)
    two_pi = 2.0 * math.pi
    u0 = 0.25
    vel0 = jnp.stack(
        (
            -u0 * jnp.cos(two_pi * position[:, 0]) * jnp.sin(two_pi * position[:, 1]),
            u0 * jnp.sin(two_pi * position[:, 0]) * jnp.cos(two_pi * position[:, 1]),
        ),
        axis=-1,
    )
    rho0 = jnp.full((particles.capacity,), 1000.0, dtype=jnp.float64)
    dt_adv = jnp.asarray(2.0e-3, dtype=jnp.float64)
    dt_sub = dt_adv / jnp.asarray(float(acoustic_substeps), dtype=jnp.float64)

    dual_plan = DualCriteriaWCSPHPlan(
        kernel,
        h,
        physical_viscosity=visc,
        acoustic_substeps=acoustic_substeps,
        use_pade11_density=True,
    )
    std_method = phx.discretization.WeaklyCompressibleSPHMethodPlan(
        kernel,
        h,
        density=phx.discretization.ContinuityDensityPlan(),
        physical_viscosity=visc,
    )
    std_dyn = phx.discretization.PreparedWeaklyCompressibleSPHDynamics(
        particles,
        prepared_nb,
        std_method,
        material,
        execution=execution,
        precision=precision,
    )
    std_state0 = std_dyn.initialize_state(position, vel0, rho0)

    def run_standard(state_in: Array) -> Array:
        def body(_idx: Array, cur: Array) -> Array:
            k1 = std_dyn(0.0, cur)
            k2 = std_dyn(0.0, cur + 0.5 * dt_sub * k1)
            return cur + dt_sub * k2

        return jax.lax.fori_loop(0, acoustic_substeps, body, state_in)

    dual_phase = _measure_phase(
        lambda inputs: dual_plan.step(
            particles,
            prepared_nb,
            material,
            inputs[0],
            inputs[1],
            inputs[2],
            advection_step_size=dt_adv,
            execution=execution,
            precision=precision,
        ),
        (position, vel0, rho0),
        warmup=warmup,
        repeats=repeats,
    )
    std_phase = _measure_phase(run_standard, std_state0, warmup=warmup, repeats=repeats)

    dual_res = dual_phase.result
    std_pos, std_vel, std_rho = std_dyn.state_layout.unpack(std_phase.result)
    if std_rho is None:
        raise ValueError("Standard continuity WCSPH state must carry density.")

    masses = particles.safe_masses[:, None]
    mom0 = jnp.sum(masses * vel0, axis=0)
    std_mom_drift = float(jnp.linalg.norm(jnp.sum(masses * std_vel, axis=0) - mom0))
    dual_mom_drift = float(jnp.linalg.norm(dual_res.momentum_drift))
    vel_parity = float(
        jnp.linalg.norm(dual_res.velocity - std_vel)
        / jnp.maximum(jnp.linalg.norm(std_vel), 1e-12)
    )
    rho_parity = float(
        jnp.linalg.norm(dual_res.density - std_rho)
        / jnp.maximum(jnp.linalg.norm(std_rho), 1e-12)
    )
    speedup = std_phase.median_seconds / dual_phase.median_seconds
    successful = bool(
        dual_res.successful
        & (int(dual_res.neighborhood_rebuilds) == 1)
        & (int(dual_res.acoustic_substeps) == acoustic_substeps)
        & (dual_mom_drift < 1e-11)
        & (std_mom_drift < 1e-11)
        & (vel_parity < 5e-2)
        & (rho_parity < 5e-3)
        & (float(dual_res.final_kinetic_energy) < float(dual_res.initial_kinetic_energy))
    )
    return {
        "scenario": "dual_criteria_wcsph",
        "grid_n": grid_n,
        "particle_count": particles.capacity,
        "acoustic_substeps": acoustic_substeps,
        "outer_step_throughput_speedup": speedup,
        "dual_neighborhood_rebuilds": int(dual_res.neighborhood_rebuilds),
        "standard_rk2_neighborhood_rebuilds": 2 * acoustic_substeps,
        "dual_momentum_conservation_defect": dual_mom_drift,
        "standard_momentum_conservation_defect": std_mom_drift,
        "velocity_relative_parity": vel_parity,
        "density_relative_parity": rho_parity,
        "position_max_parity": float(jnp.max(jnp.abs(dual_res.position - std_pos))),
        "phases": {
            "dual_criteria_outer_step": dual_phase.record,
            "standard_wcsph_rk2_outer_step": std_phase.record,
        },
        "logical_input_bytes": logical_array_bytes((position, vel0, rho0)),
        "successful": successful,
    }


def _exact_radial_solid_integral(
    dimension: int,
    radius: float,
    phi: float,
    kernel: AbstractSPHSmoothingKernel,
    h: float,
) -> tuple[float, float]:
    """Independent vectorized 48x48 Gauss-Legendre integral outside a circle/sphere."""
    r_supp = float(kernel.support_radius(h))
    gl_t, gl_w = np.polynomial.legendre.leggauss(48)
    rx = radius + phi
    ry_lo, ry_hi = rx - r_supp, radius
    ry_nodes = 0.5 * (ry_hi - ry_lo) * gl_t + 0.5 * (ry_hi + ry_lo)
    ry_weights = 0.5 * (ry_hi - ry_lo) * gl_w

    cos_max = (rx * rx + ry_nodes * ry_nodes - r_supp * r_supp) / (2.0 * rx * ry_nodes)
    th_max = np.arccos(np.clip(cos_max, -1.0, 1.0))
    th_nodes = 0.5 * th_max[:, None] * (gl_t[None, :] + 1.0)
    th_weights = 0.5 * th_max[:, None] * gl_w[None, :]
    ry_grid = ry_nodes[:, None]
    dist = np.sqrt(
        np.maximum(
            rx * rx + ry_grid * ry_grid - 2.0 * rx * ry_grid * np.cos(th_nodes),
            1e-30,
        )
    )
    dist_j = jnp.asarray(dist, dtype=jnp.float64)
    w_vals = np.asarray(kernel.value(dist_j, h), dtype=np.float64)
    dw_vals = np.asarray(kernel.radial_derivative(dist_j, h), dtype=np.float64)
    dir_n = (rx - ry_grid * np.cos(th_nodes)) / dist
    if dimension == 2:
        measure = (ry_weights * ry_nodes)[:, None] * 2.0 * th_weights
    else:
        measure = (
            (ry_weights * ry_nodes * ry_nodes)[:, None]
            * 2.0
            * np.pi
            * th_weights
            * np.sin(th_nodes)
        )
    vb = float(np.sum(measure * w_vals))
    gn = float(np.sum(measure * dw_vals * dir_n))
    return vb, gn


def _shell_positions(dimension: int, count: int, radius: float, h: float) -> Array:
    rng = np.random.default_rng(7400 + 100 * dimension + count)
    directions = rng.normal(size=(count, dimension))
    norms = np.linalg.norm(directions, axis=-1, keepdims=True)
    unit = directions / np.maximum(norms, 1e-12)
    phis = rng.uniform(0.05 * h, 1.85 * h, size=(count, 1))
    pts = (radius + phis) * unit
    # Pin sample 0 on the +x axis at phi = 0.22 for exact radial quadrature verification.
    probe = np.zeros((dimension,), dtype=np.float64)
    probe[0] = radius + 0.22
    pts[0] = probe
    return jnp.asarray(pts, dtype=jnp.float64)


def benchmark_tube_map_sdf(
    dimension: int,
    count: int,
    *,
    warmup: int,
    repeats: int,
    exact_reference: tuple[float, float] | None = None,
    ad_grad_fn: Callable[[Array], Array] | None = None,
) -> dict[str, object]:
    """Scenario (d): Analytic SDF Tube Map Boundary O(1)/particle & curvature accuracy."""
    kernel = phx.discretization.WendlandC2SPHKernel(dimension)
    h = 0.3
    radius = 2.0
    tube_plan = TubeMapBoundaryPlan(kernel, h, quadrature_order=24, mode="tube-map")
    vol_plan = TubeMapBoundaryPlan(kernel, h, quadrature_order=24, mode="volume-map")

    def radial_sdf(point: Array) -> Array:
        return jnp.sqrt(jnp.sum(point * point)) - jnp.asarray(radius, dtype=point.dtype)

    positions = _shell_positions(dimension, count, radius, h)
    tube_phase = _measure_phase(
        lambda pts: tube_plan.evaluate(pts, sdf=radial_sdf),
        positions,
        warmup=warmup,
        repeats=repeats,
    )
    vol_phase = _measure_phase(
        lambda pts: vol_plan.evaluate(pts, sdf=radial_sdf),
        positions,
        warmup=warmup,
        repeats=repeats,
    )

    vb_exact, gn_exact = (
        _exact_radial_solid_integral(dimension, radius, 0.22, kernel, h)
        if exact_reference is None
        else exact_reference
    )
    tube_vb_err = abs(float(tube_phase.result.kernel_integral[0]) - vb_exact)
    vol_vb_err = abs(float(vol_phase.result.kernel_integral[0]) - vb_exact)
    expected_grad = np.zeros((dimension,), dtype=np.float64)
    expected_grad[0] = gn_exact
    tube_grad_err = float(
        np.linalg.norm(np.asarray(tube_phase.result.kernel_gradient[0]) - expected_grad)
    )

    # Exact AD consistency: analytical kernel_gradient == jax.grad(sum V_b) on probe slice.
    probe_slice = positions[: min(count, 4)]
    if ad_grad_fn is None:
        grad_ad = _COMPILED_INVOKE(
            jax.grad(
                lambda pts: jnp.sum(
                    tube_plan.evaluate(pts, sdf=radial_sdf).kernel_integral
                )
            ),
            probe_slice,
        )
    else:
        grad_ad = ad_grad_fn(probe_slice)
    ad_grad_defect = float(
        jnp.max(
            jnp.abs(tube_phase.result.kernel_gradient[: probe_slice.shape[0]] - grad_ad)
        )
    )

    us_per_particle = 1.0e6 * tube_phase.median_seconds / count
    successful = bool(
        tube_phase.result.successful
        & vol_phase.result.successful
        & (tube_vb_err / max(abs(vb_exact), 1e-12) < 1e-10)
        & (tube_grad_err / max(abs(gn_exact), 1e-12) < 1e-9)
        & (ad_grad_defect < 1e-7)
        & (tube_vb_err < 1e-8 * vol_vb_err)
    )
    geometry_name = "cylinder_2d" if dimension == 2 else "sphere_3d"
    return {
        "scenario": "tube_map_analytic_sdf",
        "geometry": geometry_name,
        "dimension": dimension,
        "particle_count": count,
        "tube_map_us_per_particle": us_per_particle,
        "tube_map_particles_per_second": count / tube_phase.median_seconds,
        "volume_map_us_per_particle": 1.0e6 * vol_phase.median_seconds / count,
        "tube_map_integral_rel_error": tube_vb_err / max(abs(vb_exact), 1e-12),
        "tube_map_gradient_rel_error": tube_grad_err / max(abs(gn_exact), 1e-12),
        "tube_map_ad_gradient_defect": ad_grad_defect,
        "volume_map_integral_rel_error": vol_vb_err / max(abs(vb_exact), 1e-12),
        "curvature_accuracy_gain_over_volume_map": vol_vb_err / max(tube_vb_err, 1e-30),
        "phases": {
            "tube_map_evaluate": tube_phase.record,
            "volume_map_evaluate": vol_phase.record,
        },
        "logical_input_bytes": logical_array_bytes(positions),
        "successful": successful,
    }


def _tube_map_ad_gradient(
    plan: TubeMapBoundaryPlan, radius: float, positions: Array
) -> Array:
    def _loss(pts: Array) -> Array:
        return jnp.sum(
            plan.evaluate(
                pts,
                sdf=lambda pt: (
                    jnp.sqrt(jnp.sum(pt * pt)) - jnp.asarray(radius, dtype=pt.dtype)
                ),
            ).kernel_integral
        )

    return jax.grad(_loss)(positions)


def _make_tube_ad_grad_fn(
    plan: TubeMapBoundaryPlan, radius: float
) -> Callable[[Array], Array]:
    def _eval(pts: Array) -> Array:
        return _tube_map_ad_gradient(plan, radius, pts)

    return lambda pts: _COMPILED_INVOKE(_eval, pts)


def _build_summary(
    bingham_cases: list[dict[str, object]],
    fourtakas_cases: list[dict[str, object]],
    dual_cases: list[dict[str, object]],
    tube_cases: list[dict[str, object]],
) -> dict[str, object]:
    return {
        "bingham_couette_3d": [
            {
                "particles": case["particle_count"],
                "stable_timestep_gain": case["stable_timestep_gain"],
                "amortized_per_unit_time_speedup_estimate_vs_harmonic": case[
                    "amortized_per_unit_time_speedup_estimate_vs_harmonic"
                ],
                "pcg_iterations": case["pcg_iterations"],
                "successful": case["successful"],
            }
            for case in bingham_cases
        ],
        "fourtakas_hydrostatic_column": [
            {
                "particles": case["particle_count"],
                "fourtakas_pressure_error_pa": case[
                    "fourtakas_hydrostatic_pressure_error_pa"
                ],
                "uncorrected_mc_pressure_error_pa": case[
                    "uncorrected_mc_hydrostatic_pressure_error_pa"
                ],
                "error_reduction_factor": case["hydrostatic_error_reduction_factor"],
                "successful": case["successful"],
            }
            for case in fourtakas_cases
        ],
        "dual_criteria_wcsph": [
            {
                "particles": case["particle_count"],
                "acoustic_substeps": case["acoustic_substeps"],
                "outer_step_speedup": case["outer_step_throughput_speedup"],
                "dual_momentum_defect": case["dual_momentum_conservation_defect"],
                "successful": case["successful"],
            }
            for case in dual_cases
        ],
        "tube_map_analytic_sdf": [
            {
                "geometry": case["geometry"],
                "particles": case["particle_count"],
                "us_per_particle": case["tube_map_us_per_particle"],
                "gradient_rel_error": case["tube_map_gradient_rel_error"],
                "curvature_accuracy_gain": case[
                    "curvature_accuracy_gain_over_volume_map"
                ],
                "successful": case["successful"],
            }
            for case in tube_cases
        ],
    }


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a compact fast verification sweep on CPU.",
    )
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--rheometer-grids", type=int, nargs="+", default=None)
    parser.add_argument("--hydrostatic-grids", type=int, nargs="+", default=None)
    parser.add_argument("--dual-grids", type=int, nargs="+", default=None)
    parser.add_argument("--tube-counts", type=int, nargs="+", default=None)
    parser.add_argument("--output", type=str)
    parser.add_argument(
        "--contended",
        action="store_true",
        help="Record concurrent scientific workloads honestly.",
    )
    return parser.parse_args()


def _validate_positive_sequence(values: tuple[int, ...], name: str) -> None:
    if not values or any(value < 1 for value in values):
        raise ValueError(f"{name} must contain positive integers.")


def main() -> None:
    args = _parse_arguments()
    repeats = (3 if args.quick else 5) if args.repeats is None else args.repeats
    warmup = (1 if args.quick else 2) if args.warmup is None else args.warmup
    if repeats < 1 or warmup < 0:
        raise ValueError("repeats must be positive and warmup must be nonnegative.")

    rheometer_grids = (
        ((3,) if args.quick else (3, 4))
        if args.rheometer_grids is None
        else tuple(args.rheometer_grids)
    )
    hydrostatic_grids = (
        ((6,) if args.quick else (6, 10))
        if args.hydrostatic_grids is None
        else tuple(args.hydrostatic_grids)
    )
    dual_grids = (
        ((8,) if args.quick else (8, 12))
        if args.dual_grids is None
        else tuple(args.dual_grids)
    )
    tube_counts = (
        ((64, 256) if args.quick else (64, 256, 1024))
        if args.tube_counts is None
        else tuple(args.tube_counts)
    )
    _validate_positive_sequence(rheometer_grids, "rheometer_grids")
    _validate_positive_sequence(hydrostatic_grids, "hydrostatic_grids")
    _validate_positive_sequence(dual_grids, "dual_grids")
    _validate_positive_sequence(tube_counts, "tube_counts")

    bingham_cases = [
        benchmark_bingham_couette_3d(grid_n, warmup=warmup, repeats=repeats)
        for grid_n in rheometer_grids
    ]
    fourtakas_cases = [
        benchmark_fourtakas_hydrostatic_column(grid_n, warmup=warmup, repeats=repeats)
        for grid_n in hydrostatic_grids
    ]
    dual_cases = [
        benchmark_dual_criteria_wcsph(grid_n, substeps, warmup=warmup, repeats=repeats)
        for grid_n in dual_grids
        for substeps in (4, 8)
    ]
    tube_cases: list[dict[str, object]] = []
    for dimension in (2, 3):
        kernel_dim = phx.discretization.WendlandC2SPHKernel(dimension)
        ref = _exact_radial_solid_integral(dimension, 2.0, 0.22, kernel_dim, 0.3)
        plan_dim = TubeMapBoundaryPlan(
            kernel_dim, 0.3, quadrature_order=24, mode="tube-map"
        )
        grad_dim = _make_tube_ad_grad_fn(plan_dim, 2.0)
        for count in tube_counts:
            tube_cases.append(
                benchmark_tube_map_sdf(
                    dimension,
                    count,
                    warmup=warmup,
                    repeats=repeats,
                    exact_reference=ref,
                    ad_grad_fn=grad_dim,
                )
            )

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
    all_cases = bingham_cases + fourtakas_cases + dual_cases + tube_cases
    payload = {
        "benchmark": "sph_viscoplastic_rheometry",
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
        "summary": _build_summary(bingham_cases, fourtakas_cases, dual_cases, tube_cases),
        "scenarios": {
            "bingham_couette_3d": bingham_cases,
            "fourtakas_hydrostatic_column": fourtakas_cases,
            "dual_criteria_wcsph": dual_cases,
            "tube_map_analytic_sdf": tube_cases,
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
