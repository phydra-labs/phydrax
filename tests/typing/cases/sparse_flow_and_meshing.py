# Copyright © 2026 PHYDRA, Inc. All rights reserved.

"""Public typing contracts for halo sparse flow, surface meshing, and NanoVDB export."""

from __future__ import annotations

from typing import assert_type

from jax import Array

from phydrax.discretization.finite_volume import (
    PhenomenologicalPlumeCombustionPlan,
    PlumeCombustionState,
    PlumeCombustionStepResult,
    PreparedSparseMACAdvection,
    PreparedSparseMultigridPoisson,
    SparseMACAdvectionPlan,
    SparseMACAdvectionResult,
    SparseMultigridPoissonPlan,
    SparsePoissonResult,
    SparseVorticityConfinementPlan,
    VorticityConfinementResult,
)
from phydrax.discretization.particle import (
    DiffuseFluidParticlePlan,
    DiffuseFluidParticleState,
    ExtractedSurfaceMesh,
    PreparedSparseIsosurfaceExtraction,
    SparseIsosurfaceExtractionPlan,
    YuTurkAnisotropyPlan,
    YuTurkAnisotropyState,
)
from phydrax.discretization.spatial import (
    HaloSparseBlockTopologyPlan,
    HaloSparseBlockTopologyState,
    SparseBlockTopologyPlan,
    sync_block_halos,
)
from phydrax.interchange import (
    decode_nanovdb_header,
    encode_nanovdb_bytes,
    NanoVDBExportPolicy,
    NanoVDBGridSpec,
    NanoVDBHeaderInfo,
)
from phydrax.typing import PRNGKey


def sparse_flow_and_meshing_contracts(
    base_topology: SparseBlockTopologyPlan,
    block_coords: Array,
    scalar_field: Array,
    velocity: Array,
    particles: Array,
    particle_velocities: Array,
    spawn_rates: Array,
    diffuse_sdf: Array,
    voxel_coords: Array,
    voxel_values: Array,
    key: PRNGKey,
) -> None:
    halo_plan = HaloSparseBlockTopologyPlan(
        base_topology, halo_width=1, default_boundary_mode="ambient"
    )
    assert_type(halo_plan, HaloSparseBlockTopologyPlan)
    halo_state = halo_plan.build_from_block_coordinates(block_coords)
    assert_type(halo_state, HaloSparseBlockTopologyState)
    assert_type(
        sync_block_halos(halo_state, scalar_field, boundary_mode="zero-gradient"),
        Array,
    )

    advection_plan = SparseMACAdvectionPlan(halo_plan, scheme="maccormack")
    assert_type(advection_plan, SparseMACAdvectionPlan)
    advection = advection_plan.prepare()
    assert_type(advection, PreparedSparseMACAdvection)
    assert_type(
        advection.advect_scalar(halo_state, scalar_field, velocity, 0.02),
        SparseMACAdvectionResult,
    )

    vorticity_plan = SparseVorticityConfinementPlan(halo_plan, confinement_strength=0.2)
    assert_type(vorticity_plan, SparseVorticityConfinementPlan)
    assert_type(
        vorticity_plan.evaluate(halo_state, velocity),
        VorticityConfinementResult,
    )

    poisson_plan = SparseMultigridPoissonPlan(
        halo_plan, smoother="red-black-gauss-seidel", outer_solver="stationary-cycle"
    )
    assert_type(poisson_plan, SparseMultigridPoissonPlan)
    poisson = poisson_plan.prepare(halo_state)
    assert_type(poisson, PreparedSparseMultigridPoisson)
    assert_type(poisson.project_velocity(velocity, dt=0.02), SparsePoissonResult)

    plume_plan = PhenomenologicalPlumeCombustionPlan(halo_plan)
    assert_type(plume_plan, PhenomenologicalPlumeCombustionPlan)
    plume_state = plume_plan.initial_state()
    assert_type(plume_state, PlumeCombustionState)
    assert_type(
        plume_plan.advance_coupled_step(
            halo_state,
            plume_state,
            velocity,
            advection,
            poisson,
            0.02,
            vorticity_plan=vorticity_plan,
        ),
        tuple[PlumeCombustionStepResult, SparsePoissonResult],
    )

    anisotropy_plan = YuTurkAnisotropyPlan(0.1)
    assert_type(anisotropy_plan, YuTurkAnisotropyPlan)
    anisotropy = anisotropy_plan.evaluate(particles)
    assert_type(anisotropy, YuTurkAnisotropyState)

    iso_plan = SparseIsosurfaceExtractionPlan(
        halo_plan, algorithm="marching-cubes", filter_ops=("gaussian-smooth",)
    )
    assert_type(iso_plan, SparseIsosurfaceExtractionPlan)
    prepared_iso = iso_plan.prepare()
    assert_type(prepared_iso, PreparedSparseIsosurfaceExtraction)
    extracted, sdf_field = prepared_iso.extract_from_particles(
        halo_state, particles, anisotropy=anisotropy
    )
    assert_type(extracted, ExtractedSurfaceMesh)
    assert_type(sdf_field, Array)

    diffuse_plan = DiffuseFluidParticlePlan(128)
    assert_type(diffuse_plan, DiffuseFluidParticlePlan)
    diffuse_state = diffuse_plan.initial_state()
    assert_type(diffuse_state, DiffuseFluidParticleState)
    spawned = diffuse_plan.spawn(
        diffuse_state, particles, particle_velocities, spawn_rates, 0.02, key
    )
    assert_type(spawned, DiffuseFluidParticleState)
    assert_type(
        diffuse_plan.step(spawned, particle_velocities, diffuse_sdf, 0.02),
        DiffuseFluidParticleState,
    )

    nvdb_policy = NanoVDBExportPolicy(
        grid_type="float32", grid_class="fog-volume", checksum_mode="full"
    )
    assert_type(nvdb_policy, NanoVDBExportPolicy)
    grid_spec = NanoVDBGridSpec(
        "smoke", voxel_coords, voxel_values, grid_type="float32", grid_class="fog-volume"
    )
    assert_type(grid_spec, NanoVDBGridSpec)
    payload = encode_nanovdb_bytes(grid_spec, policy=nvdb_policy)
    assert_type(payload, bytes)
    assert_type(decode_nanovdb_header(payload), NanoVDBHeaderInfo)

    # Deliberate static contract rejections.
    HaloSparseBlockTopologyPlan(base_topology, default_boundary_mode="dirichlet")  # ty: ignore[invalid-argument-type]
    SparseMACAdvectionPlan(halo_plan, scheme="weno5")  # ty: ignore[invalid-argument-type]
    SparseIsosurfaceExtractionPlan(halo_plan, algorithm="marching-tetrahedra")  # ty: ignore[invalid-argument-type]
    NanoVDBExportPolicy(grid_type="int32")  # ty: ignore[invalid-argument-type]
    sync_block_halos(halo_plan, scalar_field)  # ty: ignore[invalid-argument-type]
    poisson_plan.prepare(halo_plan)  # ty: ignore[invalid-argument-type]
