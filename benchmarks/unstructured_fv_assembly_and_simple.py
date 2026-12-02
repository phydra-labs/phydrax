#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Phase-separated scaling benchmark for unstructured FVM CSR assembly and SIMPLE.

Varies the 2D unstructured quadrilateral mesh cell count (`nx * ny`) and measures
separately:
1. Pure-gather `PreparedFaceCSRAssemblyPlan` + `assemble_fv_system` vs scatter
   baseline assembly (lowering, compilation, warmed execution, compiler
   temporary/output/code bytes, and retained plan bytes).
2. `UnstructuredSIMPLEPlan.solve` primal execution vs
   `UnstructuredSIMPLEPlan.solve_differentiable` discrete implicit adjoint
   gradient via `phydrax.nonlinear.implicit_root_output`.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

import jax
import jax.numpy as jnp
import numpy as np

import phydrax as phx
from benchmarks._runtime import (
    capture_environment,
    compiler_evidence,
    CompilerMemoryAnalysis,
    logical_array_bytes,
    measure_lower_and_compile,
    measure_repeated,
)


fv = phx.discretization
sol = phx.solver


class _CompiledCallable[T](Protocol):
    """Compiled JAX executable supporting invocation and cost/memory inspection."""

    def __call__(self, *args: Any) -> T: ...

    def cost_analysis(self) -> Mapping[str, float] | None: ...

    def memory_analysis(self) -> CompilerMemoryAnalysis | None: ...


class _LoweredCallable[T](Protocol):
    """Lowered JAX executable supporting compilation."""

    def compile(self) -> _CompiledCallable[T]: ...


class _LowerableCallable[T](Protocol):
    """JIT-staged callable exposing `.lower(*args)`."""

    def lower(self, *args: Any) -> _LoweredCallable[T]: ...


def _build_channel_quad_mesh(
    nx: int,
    ny: int,
    *,
    length: float = 2.0,
    height: float = 1.0,
) -> tuple[
    fv.UnstructuredFiniteVolumeDiscretization,
    fv.PreparedUnstructuredCollocatedOperators,
    fv.PreparedFaceCSRAssemblyPlan,
]:
    xs = np.linspace(0.0, length, nx + 1, dtype=np.float64)
    ys = np.linspace(0.0, height, ny + 1, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    vertices = np.stack([gx.ravel(), gy.ravel()], axis=-1)
    idx = np.arange((nx + 1) * (ny + 1), dtype=np.int32).reshape(nx + 1, ny + 1)
    quads = np.stack(
        [
            idx[:-1, :-1].ravel(),
            idx[1:, :-1].ravel(),
            idx[1:, 1:].ravel(),
            idx[:-1, 1:].ravel(),
        ],
        axis=-1,
    )
    inlet_edges = np.stack([idx[0, :-1], idx[0, 1:]], axis=-1)
    outlet_edges = np.stack([idx[-1, :-1], idx[-1, 1:]], axis=-1)
    wall_edges = np.concatenate(
        [
            np.stack([idx[:-1, 0], idx[1:, 0]], axis=-1),
            np.stack([idx[:-1, -1], idx[1:, -1]], axis=-1),
        ],
        axis=0,
    )
    mesh_plan = fv.UnstructuredFiniteVolumePlan(
        vertices,
        quadrilaterals=quads,
        component_names=("u",),
        boundary_patches={
            "inlet": inlet_edges,
            "outlet": outlet_edges,
            "walls": wall_edges,
        },
    )
    disc = mesh_plan.prepare()
    grad_plan = fv.CellPolynomialReconstructionPlan(1).prepare(disc)
    operators = fv.PreparedUnstructuredCollocatedOperators(disc, grad_plan)
    assembly_plan = fv.PreparedFaceCSRAssemblyPlan.from_operators(operators)
    return disc, operators, assembly_plan


def _scatter_convection_diffusion_baseline(
    operators: fv.PreparedUnstructuredCollocatedOperators,
    plan: fv.PreparedFaceCSRAssemblyPlan,
    boundaries: fv.CollocatedFVBoundarySet,
    field: jax.Array,
    face_diffusivity: jax.Array,
    face_flux: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Assemble interior + boundary upwind convection, diffusion, and CSR via scatter."""
    disc = operators.discretization
    dtype = field.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    bdata = boundaries.evaluate(
        field, operators, context=fv.FVBoundaryContext(face_flux=face_flux)
    )
    int_faces = plan.interior_face_indices
    own = plan.interior_owners
    nei = plan.interior_neighbors
    f_int = face_flux[int_faces]
    w_int = jnp.where(f_int >= zero, one, zero)
    conv_upper = f_int * (one - w_int)
    conv_lower = -f_int * w_int
    g_int = (
        face_diffusivity[int_faces]
        * disc.face_measures.astype(dtype)[int_faces]
        * operators.orthogonal_delta_coeffs.astype(dtype)[int_faces]
    )
    upper = conv_upper - g_int
    lower = conv_lower - g_int
    diag = jnp.zeros((disc.cell_count,), dtype=dtype)
    diag = diag.at[own].add(-conv_lower + g_int)
    diag = diag.at[nei].add(-conv_upper + g_int)

    bnd_faces = plan.boundary_face_indices
    bnd_own = plan.boundary_owners
    active = ~bdata.empty_face
    f_d = bdata.value_fraction.astype(dtype)
    delta_b = operators.orthogonal_delta_coeffs.astype(dtype)[bnd_faces]
    pos_delta = delta_b > zero
    inv_delta = jnp.where(pos_delta, one / jnp.where(pos_delta, delta_b, one), zero)
    f_bnd = face_flux[bnd_faces]
    conv_b_diag = jnp.where(active, f_bnd * (one - f_d), zero)
    conv_b_rhs = jnp.where(
        active,
        -f_bnd
        * (
            f_d * bdata.ref_value.astype(dtype)
            + (one - f_d) * bdata.ref_grad.astype(dtype) * inv_delta
        ),
        zero,
    )
    ga_b = face_diffusivity[bnd_faces] * disc.face_measures.astype(dtype)[bnd_faces]
    diff_b_diag = jnp.where(active, ga_b * f_d * delta_b, zero)
    diff_b_rhs = jnp.where(
        active,
        ga_b
        * (
            f_d * delta_b * bdata.ref_value.astype(dtype)
            + (one - f_d) * bdata.ref_grad.astype(dtype)
        ),
        zero,
    )
    diag = diag.at[bnd_own].add(conv_b_diag + diff_b_diag)
    rhs = jnp.zeros((disc.cell_count,), dtype=dtype)
    rhs = rhs.at[bnd_own].add(conv_b_rhs + diff_b_rhs)
    coeffs = plan.build_sparse_operator(diag, upper, lower).coefficients
    return coeffs, rhs


def _timed[T](
    name: str,
    function: _LowerableCallable[T],
    arguments: tuple[Any, ...],
    *,
    warmup: int,
    repeats: int,
) -> tuple[T, dict[str, Any]]:
    compiled, compilation = measure_lower_and_compile(
        lambda: function.lower(*arguments),
        lambda lowered: lowered.compile(),
    )
    value, execution = measure_repeated(
        lambda: compiled(*arguments),
        warmup=warmup,
        repeats=repeats,
    )
    evidence = compiler_evidence(
        compiled.cost_analysis(),
        compiled.memory_analysis(),
        source="jax-compiled-executable",
    )
    record: dict[str, Any] = {
        "name": name,
        "lowering_seconds": compilation.lowering_seconds,
        "compilation_seconds": compilation.compilation_seconds,
        "execution": execution.to_milliseconds_dict(),
        "logical_output_bytes": logical_array_bytes(value),
        "compiler": {
            "flops": evidence.flops,
            "temporary_bytes": evidence.temporary_bytes,
            "generated_code_bytes": evidence.generated_code_bytes,
            "argument_bytes": evidence.argument_bytes,
            "output_bytes": evidence.output_bytes,
            "unavailable_reason": evidence.unavailable_reason,
        },
    }
    return value, record


def _prepare_case_plans(
    nx: int,
    ny: int,
) -> tuple[
    fv.UnstructuredFiniteVolumeDiscretization,
    fv.PreparedUnstructuredCollocatedOperators,
    fv.PreparedFaceCSRAssemblyPlan,
    fv.CollocatedFVBoundarySet,
    sol.UnstructuredSIMPLEPlan,
    float,
]:
    setup_start = time.perf_counter()
    disc, operators, assembly_plan = _build_channel_quad_mesh(nx, ny)
    u_bcs = fv.CollocatedFVBoundarySet(
        disc,
        {
            "inlet": fv.FixedValueFVBoundary(jnp.asarray([1.0, 0.0], dtype=jnp.float64)),
            "outlet": fv.ZeroGradientFVBoundary(),
            "walls": fv.FixedValueFVBoundary(jnp.asarray([0.0, 0.0], dtype=jnp.float64)),
        },
    )
    p_bcs = fv.CollocatedFVBoundarySet(
        disc,
        {
            "inlet": fv.FixedFluxPressureFVBoundary(),
            "outlet": fv.FixedValueFVBoundary(jnp.asarray(0.0, dtype=jnp.float64)),
            "walls": fv.FixedFluxPressureFVBoundary(),
        },
    )
    scalar_bcs = fv.CollocatedFVBoundarySet(
        disc,
        {
            "inlet": fv.FixedValueFVBoundary(jnp.asarray(1.0, dtype=jnp.float64)),
            "outlet": fv.ZeroGradientFVBoundary(),
            "walls": fv.FixedValueFVBoundary(jnp.asarray(0.0, dtype=jnp.float64)),
        },
    )
    simple_plan = sol.UnstructuredSIMPLEPlan(
        operators,
        assembly_plan,
        u_bcs,
        p_bcs,
        convection_scheme="upwind",
        gradient_limiter="venkatakrishnan",
        velocity_relaxation=0.7,
        pressure_relaxation=0.3,
        maximum_iterations=80,
        momentum_tolerance=1e-6,
        pressure_tolerance=1e-6,
        continuity_tolerance=1e-6,
        nonorthogonal_correctors=0,
    )
    jax.block_until_ready((simple_plan, scalar_bcs))
    setup_seconds = time.perf_counter() - setup_start
    return disc, operators, assembly_plan, scalar_bcs, simple_plan, setup_seconds


def _build_case_callables(
    disc: fv.UnstructuredFiniteVolumeDiscretization,
    operators: fv.PreparedUnstructuredCollocatedOperators,
    assembly_plan: fv.PreparedFaceCSRAssemblyPlan,
    scalar_bcs: fv.CollocatedFVBoundarySet,
    simple_plan: sol.UnstructuredSIMPLEPlan,
    u0: jax.Array,
    p0: jax.Array,
) -> tuple[
    _LowerableCallable[tuple[jax.Array, jax.Array]],
    _LowerableCallable[tuple[jax.Array, jax.Array]],
    _LowerableCallable[sol.UnstructuredSIMPLEResult],
    _LowerableCallable[tuple[jax.Array, tuple[jax.Array, jax.Array]]],
]:
    def _assemble_gather(
        phi: jax.Array, gamma: jax.Array, flx: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        system = fv.assemble_fv_system(
            assembly_plan,
            operators,
            phi,
            scalar_bcs,
            (
                fv.FVConvectionTerm(face_flux=flx, scheme="upwind"),
                fv.FVDiffusionTerm(face_diffusivity=gamma, sn_grad="uncorrected"),
            ),
            boundary_context=fv.FVBoundaryContext(face_flux=flx),
        )
        return fv.to_sparse_operator(system).coefficients, system.rhs

    def _assemble_scatter(
        phi: jax.Array, gamma: jax.Array, flx: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return _scatter_convection_diffusion_baseline(
            operators, assembly_plan, scalar_bcs, phi, gamma, flx
        )

    def _loss(v: jax.Array, d: jax.Array) -> jax.Array:
        _, out = simple_plan.solve_differentiable(
            u0,
            p0,
            v,
            darcy_drag=d,
            observable=lambda u, p, _phi: (
                0.5 * jnp.sum(disc.cell_volumes * jnp.sum(u * u, axis=-1))
                + 0.1 * jnp.sum(disc.cell_volumes * p * p)
            ),
        )
        return out

    pure_gather_fn: _LowerableCallable[tuple[jax.Array, jax.Array]] = jax.jit(
        _assemble_gather
    )
    scatter_fn: _LowerableCallable[tuple[jax.Array, jax.Array]] = jax.jit(
        _assemble_scatter
    )
    primal_fn: _LowerableCallable[sol.UnstructuredSIMPLEResult] = jax.jit(
        lambda v, d: simple_plan.solve(u0, p0, v, darcy_drag=d)
    )
    adjoint_fn: _LowerableCallable[tuple[jax.Array, tuple[jax.Array, jax.Array]]] = (
        jax.jit(jax.value_and_grad(_loss, argnums=(0, 1)))
    )
    return pure_gather_fn, scatter_fn, primal_fn, adjoint_fn


def _run_case(
    nx: int,
    ny: int,
    *,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    disc, operators, assembly_plan, scalar_bcs, simple_plan, setup_seconds = (
        _prepare_case_plans(nx, ny)
    )
    n_cells = disc.cell_count
    n_faces = disc.face_measures.shape[0]
    scalar_field = jnp.linspace(0.0, 1.0, n_cells, dtype=jnp.float64)
    face_diff = jnp.full((n_faces,), 0.1, dtype=jnp.float64)
    face_flux = jnp.full((n_faces,), 0.02, dtype=jnp.float64)
    u0 = jnp.zeros((n_cells, 2), dtype=jnp.float64)
    p0 = jnp.zeros((n_cells,), dtype=jnp.float64)
    nu = jnp.asarray(0.1, dtype=jnp.float64)
    drag = jnp.full((n_cells,), 0.05, dtype=jnp.float64)

    pure_gather_fn, scatter_fn, primal_fn, adjoint_fn = _build_case_callables(
        disc, operators, assembly_plan, scalar_bcs, simple_plan, u0, p0
    )
    (gather_coeffs, gather_rhs), gather_rec = _timed(
        "pure-gather-csr-assembly",
        pure_gather_fn,
        (scalar_field, face_diff, face_flux),
        warmup=warmup,
        repeats=repeats,
    )
    (scatter_coeffs, scatter_rhs), scatter_rec = _timed(
        "scatter-csr-assembly-baseline",
        scatter_fn,
        (scalar_field, face_diff, face_flux),
        warmup=warmup,
        repeats=repeats,
    )
    primal_out, primal_rec = _timed(
        "simple-primal",
        primal_fn,
        (nu, drag),
        warmup=warmup,
        repeats=repeats,
    )
    (_, (grad_nu, grad_drag)), adjoint_rec = _timed(
        "simple-implicit-adjoint",
        adjoint_fn,
        (nu, drag),
        warmup=warmup,
        repeats=repeats,
    )
    coeff_diff = float(jnp.max(jnp.abs(gather_coeffs - scatter_coeffs)))
    rhs_diff = float(jnp.max(jnp.abs(gather_rhs - scatter_rhs)))

    return {
        "grid": [nx, ny],
        "num_cells": n_cells,
        "num_faces": n_faces,
        "setup_seconds": setup_seconds,
        "retained_plan_bytes": (
            logical_array_bytes(operators)
            + logical_array_bytes(assembly_plan)
            + logical_array_bytes(simple_plan)
        ),
        "assembly_parity_max_diff": max(coeff_diff, rhs_diff),
        "simple_status": int(primal_out.status),
        "simple_iterations": int(primal_out.iterations),
        "continuity_residual": float(primal_out.continuity_residual),
        "adjoint_finite": bool(jnp.isfinite(grad_nu) & jnp.all(jnp.isfinite(grad_drag))),
        "assembly_pure_gather": gather_rec,
        "assembly_scatter_baseline": scatter_rec,
        "simple_primal": primal_rec,
        "simple_implicit_adjoint": adjoint_rec,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--grids",
        nargs="+",
        type=int,
        default=[6, 10, 14],
        help="List of nx values (with ny = max(4, nx // 2))",
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    if any(nx < 4 for nx in arguments.grids):
        raise ValueError("Grid sizes must be at least 4.")
    cases = [
        _run_case(
            nx,
            max(4, nx // 2),
            warmup=arguments.warmup,
            repeats=arguments.repeats,
        )
        for nx in arguments.grids
    ]
    passed = all(
        case["simple_status"] == int(sol.UnstructuredSegregatedStatus.SUCCESS)
        and case["adjoint_finite"]
        for case in cases
    )
    payload = {
        "environment": capture_environment().to_dict(),
        "cases": cases,
        "passed": passed,
    }
    encoded = json.dumps(payload, allow_nan=False, indent=2)
    if arguments.output is not None:
        arguments.output.write_text(encoded + "\n", encoding="utf-8")
    else:
        print(encoded)


if __name__ == "__main__":
    main()
