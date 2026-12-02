#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Phase-separated benchmark for 2D stretched transonic SA-RANS steady + adjoint."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

import phydrax as phx
from benchmarks._runtime import (
    capture_environment,
    compiler_evidence,
    logical_array_bytes,
    measure_lower_and_compile,
    measure_repeated,
    measure_synchronized,
)
from phydrax.applications.compressible_flow import (
    AirfoilOGridPlan,
    AirfoilSectionPlan,
    CompressibleAerodynamicReference,
    CompressibleSurfaceObservationPlan,
    CompressibleSurfacePatchPlan,
    CompressibleUpdateRelaxationPlan,
    EquationScalingPlan,
    kulfan_cst_coordinates,
    PreparedAirfoilOGrid,
    SpalartAllmarasFreestreamPlan,
    SpalartAllmarasWallBoundary,
    SteadyCompressibleFVPlan,
    SteadyCompressibleFVResult,
)
from phydrax.discretization.finite_volume import (
    FarFieldBoundary,
    FiniteVolumeBoundaryPair,
    FiniteVolumeBoundarySet,
    FiniteVolumeMethodPlan,
    HLLCFluxPlan,
    MUSCLReconstruction,
    NoSlipAdiabaticWallBoundary,
    PreparedFiniteVolumeDynamics,
    SmoothVanAlbadaLimiter,
    ViscousFluxPlan,
)
from phydrax.equations import (
    ChemicalPhaseKind,
    ChemicalSpeciesSchema,
    ConstantTransport,
    HomogeneousHelmholtzPlan,
    HomogeneousMixtureCompressibleNavierStokesSystem,
    IdealGasReferenceHelmholtzTerm,
    PolynomialSpeciesThermodynamicsPlan,
    SpalartAllmarasArguments,
    SpalartAllmarasCompressibleSystem,
    SpalartAllmarasNegativePlan,
    UNIVERSAL_GAS_CONSTANT,
    ZeroResidualHelmholtzTerm,
)
from phydrax.meshing import GeometricStretchingPlan
from phydrax.nonlinear import NonlinearTermination


@dataclass(frozen=True, slots=True)
class _CaseContext:
    system: SpalartAllmarasCompressibleSystem
    prepared_grid: PreparedAirfoilOGrid
    dynamics: PreparedFiniteVolumeDynamics
    steady_plan: SteadyCompressibleFVPlan
    surface_plan: CompressibleSurfaceObservationPlan
    args0: SpalartAllmarasArguments
    state0: Array
    alpha: Array
    upper_w: Array
    lower_w: Array
    circumferential_cells: int


def _make_system(dynamic_viscosity: float) -> SpalartAllmarasCompressibleSystem:
    schema = ChemicalSpeciesSchema.from_unique_species(
        ("air",),
        (ChemicalPhaseKind.GAS,),
        jnp.asarray((0.02897,), dtype=jnp.float64),
        ("air",),
        jnp.asarray(((1,),), dtype=jnp.int32),
        jnp.asarray((0,), dtype=jnp.int32),
        gas_standard_pressure=1.0e5,
    )
    calorics = PolynomialSpeciesThermodynamicsPlan(
        schema,
        jnp.asarray((2.5 * UNIVERSAL_GAS_CONSTANT,), dtype=jnp.float64),
        jnp.asarray((2.5 * UNIVERSAL_GAS_CONSTANT * 300.0,), dtype=jnp.float64),
        reference_temperature=300.0,
        minimum_temperature=50.0,
        maximum_temperature=3000.0,
    )
    thermodynamics = HomogeneousHelmholtzPlan(
        IdealGasReferenceHelmholtzTerm(schema, calorics),
        ZeroResidualHelmholtzTerm(schema),
    )
    r_specific = UNIVERSAL_GAS_CONSTANT / 0.02897
    cp = 1.4 * r_specific / 0.4
    base = HomogeneousMixtureCompressibleNavierStokesSystem(
        thermodynamics,
        ConstantTransport(dynamic_viscosity, dynamic_viscosity * cp / 0.72),
        2,
    )
    return SpalartAllmarasCompressibleSystem(
        base, SpalartAllmarasNegativePlan(variant="sa-negative-noft2")
    )


def _aero_basis(angle: Array) -> Array:
    c = jnp.cos(angle)
    s = jnp.sin(angle)
    return jnp.stack((jnp.stack((c, s)), jnp.stack((-s, c))), axis=0)


def _validate_case_inputs(
    *,
    circumferential_cells: int,
    radial_cells: int,
    mach: float,
    reynolds: float,
    angle_deg: float,
    max_steps: int,
    warmup: int,
    repeats: int,
) -> None:
    if circumferential_cells < 8 or circumferential_cells % 2:
        raise ValueError("circumferential_cells must be an even integer >= 8.")
    if radial_cells < 4:
        raise ValueError("radial_cells must be >= 4.")
    if not math.isfinite(mach) or mach <= 0.0:
        raise ValueError("mach must be finite and positive.")
    if not math.isfinite(reynolds) or reynolds <= 0.0:
        raise ValueError("reynolds must be finite and positive.")
    if not math.isfinite(angle_deg):
        raise ValueError("angle_deg must be finite.")
    if max_steps < 1 or warmup < 0 or repeats < 1:
        raise ValueError("max_steps >= 1, warmup >= 0, and repeats >= 1 are required.")


def _prepare_case_context(
    *,
    circumferential_cells: int,
    radial_cells: int,
    mach: float,
    reynolds: float,
    angle_deg: float,
) -> tuple[_CaseContext, float]:
    r_specific = UNIVERSAL_GAS_CONSTANT / 0.02897
    temperature = 300.0
    density = 1.0
    sound_speed = float(np.sqrt(1.4 * r_specific * temperature))
    speed = mach * sound_speed
    system = _make_system(density * speed / reynolds)
    upper_w = jnp.asarray((0.18, 0.22, 0.16), dtype=jnp.float64)
    lower_w = jnp.asarray((-0.18, -0.22, -0.16), dtype=jnp.float64)
    alpha = jnp.asarray(np.deg2rad(angle_deg), dtype=jnp.float64)

    def _build_grid() -> PreparedAirfoilOGrid:
        coords = kulfan_cst_coordinates(upper_w, lower_w, count=circumferential_cells)
        section = AirfoilSectionPlan(coords)
        stretching = GeometricStretchingPlan(radial_cells, 1.5e-2, length=1.0)
        return AirfoilOGridPlan(
            section,
            circumferential_cells,
            radial_cells,
            10.0,
            radial_distribution=stretching,
            blending="orthogonal-blend",
        ).prepare(system.component_names)

    prepared_grid, grid_prep_seconds = measure_synchronized(_build_grid)

    def freestream_prim(ang: Array) -> Array:
        gas = jnp.stack(
            (
                jnp.asarray(density, dtype=jnp.float64),
                speed * jnp.cos(ang),
                speed * jnp.sin(ang),
                jnp.asarray(temperature, dtype=jnp.float64),
            )
        )
        return SpalartAllmarasFreestreamPlan(3.0).primitive(system, gas)

    def farfield_target(
        t: Array,
        interior: Array,
        coordinates: Array,
        normal: Array,
        args: Any,
    ) -> Array:
        del t, interior, coordinates, normal
        return freestream_prim(args.transport_args)

    boundaries = FiniteVolumeBoundarySet(
        ("surface", "normal"),
        (
            None,
            FiniteVolumeBoundaryPair(
                SpalartAllmarasWallBoundary(
                    NoSlipAdiabaticWallBoundary(jnp.zeros((2,), dtype=jnp.float64))
                ),
                FarFieldBoundary(farfield_target, boundary_id="bench-farfield"),
            ),
        ),
    )
    method = FiniteVolumeMethodPlan(
        MUSCLReconstruction(
            SmoothVanAlbadaLimiter(epsilon=1.0e-5),
            spacing_mode="index",
            variable_space="primitive",
        ),
        HLLCFluxPlan(),
        viscous=ViscousFluxPlan(gradient_scheme="diamond"),
        differentiability=phx.BranchDifferentiationPolicy.SMOOTH,
    )
    dynamics = PreparedFiniteVolumeDynamics(
        system, prepared_grid.discretization, method, boundaries
    )
    u_inf = system.primitive_to_conserved(freestream_prim(alpha))
    scaling = EquationScalingPlan.for_compressible_reference(system, u_inf)
    steady_plan = SteadyCompressibleFVPlan(
        dynamics,
        line_axis=1,
        scaling=scaling,
        relaxation=CompressibleUpdateRelaxationPlan(
            max_density_fraction=0.2,
            max_pressure_fraction=0.2,
            max_turbulence_fraction=0.5,
            per_cell_turbulence=True,
        ),
        initial_cfl=2.0,
        maximum_cfl=1.0e8,
        growth_limit=2.5,
        gmres_restart=40,
        gmres_max_steps=40,
        gmres_relative_tolerance=1.0e-2,
        probing_stencil="star-1",
        adjoint_probing_stencil="diamond-2",
        line_method="cyclic-reduction",
    )
    p_inf = float(np.asarray(system.pressure(u_inf), dtype=np.float64))
    reference = CompressibleAerodynamicReference(
        p_inf,
        density,
        speed,
        1.0,
        1.0,
        jnp.asarray((0.25, 0.0), dtype=jnp.float64),
        _aero_basis(alpha),
    )
    surface_plan = CompressibleSurfaceObservationPlan(
        dynamics,
        (CompressibleSurfacePatchPlan(1, "lower", name="airfoil"),),
        reference,
    )
    context = _CaseContext(
        system=system,
        prepared_grid=prepared_grid,
        dynamics=dynamics,
        steady_plan=steady_plan,
        surface_plan=surface_plan,
        args0=SpalartAllmarasArguments(prepared_grid.wall_distance, alpha),
        state0=jnp.broadcast_to(u_inf, prepared_grid.discretization.state_shape),
        alpha=alpha,
        upper_w=upper_w,
        lower_w=lower_w,
        circumferential_cells=circumferential_cells,
    )
    return context, grid_prep_seconds


def _measure_compiled_pullback(
    name: str,
    pullback: Any,
    cotangent: Array,
    *,
    warmup: int,
    repeats: int,
) -> tuple[tuple[Array, Array], dict[str, Any]]:
    jitted = jax.jit(pullback)
    compiled, compilation = measure_lower_and_compile(
        lambda: jitted.lower(cotangent),
        lambda lowered: lowered.compile(),
    )
    (grad,), execution = measure_repeated(
        lambda: compiled(cotangent),
        warmup=warmup,
        repeats=repeats,
    )
    evidence = compiler_evidence(
        compiled.cost_analysis(),
        compiled.memory_analysis(),
        source="jax-compiled-executable",
    )
    record = {
        "name": name,
        "lowering_seconds": compilation.lowering_seconds,
        "compilation_seconds": compilation.compilation_seconds,
        "execution": execution.to_seconds_dict(),
        "logical_output_bytes": logical_array_bytes(grad),
        "compiler": {
            "flops": evidence.flops,
            "bytes_accessed": evidence.bytes_accessed,
            "argument_bytes": evidence.argument_bytes,
            "output_bytes": evidence.output_bytes,
            "temporary_bytes": evidence.temporary_bytes,
            "generated_code_bytes": evidence.generated_code_bytes,
            "unavailable_reason": evidence.unavailable_reason,
        },
    }
    return grad, record


def _measure_adjoint_phases(
    ctx: _CaseContext,
    solved: SteadyCompressibleFVResult,
    force_coefficients: Array,
    *,
    warmup: int,
    repeats: int,
) -> tuple[
    tuple[Array, Array], tuple[Array, Array], float, dict[str, Any], dict[str, Any]
]:
    def residual_and_loads(
        physical_state: Array, params: tuple[Array, Array]
    ) -> tuple[Array, Array]:
        ang, w_u = params
        coords = kulfan_cst_coordinates(w_u, ctx.lower_w, count=ctx.circumferential_cells)
        disc, dist = ctx.prepared_grid.with_coordinates(coords)
        dyn = ctx.dynamics.with_discretization(disc)
        r_args = SpalartAllmarasArguments(dist, ang)
        rate = dyn(jnp.asarray(0.0, dtype=physical_state.dtype), physical_state, r_args)
        ref = eqx.tree_at(
            lambda r: r.aerodynamic_basis, ctx.surface_plan.reference, _aero_basis(ang)
        )
        obs_plan = eqx.tree_at(
            lambda p: (p.dynamics, p.reference), ctx.surface_plan, (dyn, ref)
        )
        return rate, obs_plan.evaluate(0.0, physical_state, r_args).force_coefficients

    def attached_loads(params: tuple[Array, Array]) -> Array:
        _, loads = ctx.steady_plan.attach_implicit_observables(
            solved,
            params,
            force_coefficients,
            residual_and_output=residual_and_loads,
            args=ctx.args0,
            adjoint_restart=80,
            adjoint_max_steps=400,
            adjoint_tolerance=1.0e-10,
        )
        return loads

    (_, pullback), adjoint_setup_seconds = measure_synchronized(
        lambda: jax.vjp(attached_loads, (ctx.alpha, ctx.upper_w))
    )
    grad_cd, cd_record = _measure_compiled_pullback(
        "adjoint-cd",
        pullback,
        jnp.asarray((1.0, 0.0), dtype=jnp.float64),
        warmup=warmup,
        repeats=repeats,
    )
    grad_cl, cl_record = _measure_compiled_pullback(
        "adjoint-cl",
        pullback,
        jnp.asarray((0.0, 1.0), dtype=jnp.float64),
        warmup=warmup,
        repeats=repeats,
    )
    return grad_cd, grad_cl, adjoint_setup_seconds, cd_record, cl_record


def run_benchmark(
    *,
    circumferential_cells: int,
    radial_cells: int,
    mach: float,
    reynolds: float,
    angle_deg: float,
    max_steps: int,
    warmup: int = 0,
    repeats: int = 1,
) -> dict[str, Any]:
    _validate_case_inputs(
        circumferential_cells=circumferential_cells,
        radial_cells=radial_cells,
        mach=mach,
        reynolds=reynolds,
        angle_deg=angle_deg,
        max_steps=max_steps,
        warmup=warmup,
        repeats=repeats,
    )
    ctx, grid_prep_seconds = _prepare_case_context(
        circumferential_cells=circumferential_cells,
        radial_cells=radial_cells,
        mach=mach,
        reynolds=reynolds,
        angle_deg=angle_deg,
    )
    termination = NonlinearTermination(
        absolute_residual=1.0e-12,
        relative_residual=1.0e-11,
        absolute_step=0.0,
        relative_step=0.0,
        maximum_steps=max_steps,
    )
    solved, primal_seconds = measure_synchronized(
        lambda: ctx.steady_plan.solve(ctx.state0, ctx.args0, termination=termination)
    )
    if not bool(solved.successful):
        raise RuntimeError(
            "Primal steady SA-RANS solve failed to converge "
            f"(iterations={int(solved.nonlinear.diagnostics.iterations)}, "
            f"residual={float(solved.nonlinear.diagnostics.final_residual_norm):.3e})."
        )
    obs = ctx.surface_plan.evaluate(0.0, solved.state, ctx.args0)
    grad_cd, grad_cl, adjoint_setup_seconds, cd_record, cl_record = (
        _measure_adjoint_phases(
            ctx, solved, obs.force_coefficients, warmup=warmup, repeats=repeats
        )
    )
    return {
        "benchmark": "transonic_airfoil_steady_adjoint",
        "environment": capture_environment().to_dict(),
        "case": {
            "circumferential_cells": circumferential_cells,
            "radial_cells": radial_cells,
            "mach": mach,
            "reynolds": reynolds,
            "angle_deg": angle_deg,
        },
        "phases": {
            "grid_preparation_seconds": grid_prep_seconds,
            "primal_steady_solve_seconds": primal_seconds,
            "adjoint_setup_seconds": adjoint_setup_seconds,
            "adjoint_cd": cd_record,
            "adjoint_cl": cl_record,
        },
        "results": {
            "successful": bool(solved.successful),
            "iterations": int(solved.nonlinear.diagnostics.iterations),
            "final_residual_norm": float(
                solved.nonlinear.diagnostics.final_residual_norm
            ),
            "cd": float(obs.force_coefficients[0]),
            "cl": float(obs.force_coefficients[1]),
            "d_cd_d_alpha": float(grad_cd[0]),
            "d_cl_d_alpha": float(grad_cl[0]),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--circumferential", type=int, default=24)
    parser.add_argument("--radial", type=int, default=10)
    parser.add_argument("--mach", type=float, default=0.72)
    parser.add_argument("--reynolds", type=float, default=2000.0)
    parser.add_argument("--angle-deg", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    payload = run_benchmark(
        circumferential_cells=args.circumferential,
        radial_cells=args.radial,
        mach=args.mach,
        reynolds=args.reynolds,
        angle_deg=args.angle_deg,
        max_steps=args.max_steps,
        warmup=args.warmup,
        repeats=args.repeats,
    )
    rendered = json.dumps(payload, indent=2)
    if args.output is not None:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
