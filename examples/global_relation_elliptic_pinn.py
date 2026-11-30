#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Pure-Neumann nonlinear Poisson PINN on the unit disk via Global Relation completion.

Solves the 2D nonlinear elliptic boundary-value problem

    -Δu + 0.5 u + 0.25 u³ = F(x, y)   in Ω = {x² + y² < 1},
                    ∂_n u = h(θ)      on ∂Ω = {x² + y² = 1},

with zero soft boundary penalty terms. The Global Relation completes the unknown
Dirichlet trace u|_{∂Ω} directly from the prescribed Neumann trace h and the
interior nonlinear volume moments, and exact implicit differentiation (IFT)
propagates parameter gradients through the completed boundary coordinates z*(θ).

Training proceeds in two stages:
1. Coupled ELM warm-start: freeze hidden MLP layers via `ParameterSubspace` and
   optimize only the output layer with `GaussNewton` (truncated SVD solve).
2. Full-parameter polish: unfreeze all network parameters and refine with
   `SSBroyden`.

Run from the repository root::

    python examples/global_relation_elliptic_pinn.py
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array

import phydrax as phx
from phydrax.conditions import (
    CallableConditionOperator,
    Condition,
    ConditionQuantifier,
    Equality,
    FieldCodomain,
    FieldSpec,
    ProductFieldSpec,
)
from phydrax.domain import DomainFunction, GeometryDomain
from phydrax.enforcement import (
    BoundaryPatchQuadrature,
    ConditionEvaluationContext,
    EnforcementProgram,
    EnforcementSpec,
    GlobalRelationCompletion,
    GlobalRelationEvidence,
    GlobalRelationPlan,
    GlobalRelationSolverConfig,
    prepare_global_relation,
    VolumeQuadrature,
)
from phydrax.equations import BoundaryPartition, EllipticGreenIdentity, TraceComponent
from phydrax.equations.trefftz import ModifiedHelmholtzRadialBasis
from phydrax.geometry import Circle, HarmonicDiskLift
from phydrax.integration import fixed, from_samples, mean_over
from phydrax.linalg import DenseSVD, LinearSolvePolicy, RankPolicy
from phydrax.nn.parameters import ParameterSubspace
from phydrax.optim import GaussNewton, SSBroyden
from phydrax.solver import FunctionalSolver, FunctionalTrainingPlan


SHIFT = 0.5
CUBIC_COEFF = 0.25
OMEGA = 1.0
MAX_MODE = 2
Z_EXACT = jnp.asarray([0.60, 0.35, -0.25, 0.20, 0.15], dtype=jnp.float64)


def _gauss_legendre_interval(
    a: float, b: float, order: int
) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(order)
    half = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    return (mid + half * nodes).astype(np.float64), (half * weights).astype(np.float64)


def _disk_volume_quadrature(n_r: int, n_theta: int) -> VolumeQuadrature:
    r, wr = _gauss_legendre_interval(0.0, 1.0, n_r)
    theta = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float64)
    w_theta = np.full((n_theta,), 2.0 * math.pi / n_theta, dtype=np.float64)
    rr, tt = np.meshgrid(r, theta, indexing="ij")
    coords = np.stack((rr * np.cos(tt), rr * np.sin(tt)), axis=-1).reshape((-1, 2))
    weights = ((r * wr)[:, None] * w_theta[None, :]).reshape((-1,))
    return VolumeQuadrature(coords, weights)


def _disk_boundary_quadrature(n_theta: int) -> BoundaryPatchQuadrature:
    theta = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float64)
    coords = np.stack((np.cos(theta), np.sin(theta)), axis=-1)
    weights = np.full((n_theta,), 2.0 * math.pi / n_theta, dtype=np.float64)
    return BoundaryPatchQuadrature(coords, coords, weights)


def _disk_interior_grid(n_r: int, n_theta: int) -> Array:
    r, _ = _gauss_legendre_interval(0.08, 0.94, n_r)
    theta = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float64)
    rr, tt = np.meshgrid(r, theta, indexing="ij")
    coords = np.stack((rr * np.cos(tt), rr * np.sin(tt)), axis=-1).reshape((-1, 2))
    return jnp.asarray(coords, dtype=jnp.float64)


def _bubble_profile(x: Array, y: Array) -> tuple[Array, Array, Array]:
    """Return ``(g, g_x, g_y)`` for ``g(x, y) = 0.30 cos(ω x) + 0.25 sin(ω y)``."""
    w = jnp.asarray(OMEGA, dtype=jnp.float64)
    c0 = jnp.asarray(0.30, dtype=jnp.float64)
    c1 = jnp.asarray(0.25, dtype=jnp.float64)
    g = c0 * jnp.cos(w * x) + c1 * jnp.sin(w * y)
    gx = -c0 * w * jnp.sin(w * x)
    gy = c1 * w * jnp.cos(w * y)
    return g, gx, gy


def _u_exact_batch(coords: Array, lift: HarmonicDiskLift) -> Array:
    x = coords[..., 0]
    y = coords[..., 1]
    r2 = x * x + y * y
    g, _, _ = _bubble_profile(x, y)
    return lift.basis(coords) @ Z_EXACT + (jnp.asarray(1.0, dtype=jnp.float64) - r2) * g


def _forcing_exact(coords: Array, lift: HarmonicDiskLift) -> Array:
    """Closed-form forcing F = -Δu* + 0.5 u* + 0.25 (u*)³ (Δℓ = 0 for harmonic modes)."""
    x = coords[..., 0]
    y = coords[..., 1]
    r2 = x * x + y * y
    one_m_r2 = jnp.asarray(1.0, dtype=jnp.float64) - r2
    g, gx, gy = _bubble_profile(x, y)
    w2 = jnp.asarray(OMEGA * OMEGA, dtype=jnp.float64)
    lap_u = (
        jnp.asarray(-4.0, dtype=jnp.float64) * g
        - jnp.asarray(4.0, dtype=jnp.float64) * (x * gx + y * gy)
        - w2 * one_m_r2 * g
    )
    u_val = lift.basis(coords) @ Z_EXACT + one_m_r2 * g
    return (
        -lap_u
        + jnp.asarray(SHIFT, dtype=jnp.float64) * u_val
        + jnp.asarray(CUBIC_COEFF, dtype=jnp.float64) * (u_val * u_val * u_val)
    )


def _dn_exact_batch(coords: Array, normals: Array, lift: HarmonicDiskLift) -> Array:
    """Closed-form outward Neumann trace ∂_n u* on the unit circle r = 1."""
    dn_harm = lift.basis_traces(coords, normals, ("neumann",))["neumann"] @ Z_EXACT
    g, _, _ = _bubble_profile(coords[..., 0], coords[..., 1])
    return dn_harm - jnp.asarray(2.0, dtype=jnp.float64) * g


def _disk_field_condition(domain: GeometryDomain, condition_id: str) -> Condition:
    support = domain.component()
    codomain = FieldCodomain(support)
    spec = ProductFieldSpec((FieldSpec("u", codomain),))

    def _identity_op(
        values: Mapping[str, Any], *, key: Any | None = None, **kwargs: Any
    ) -> DomainFunction:
        del key, kwargs
        return values["u"]

    return Condition(
        condition_id,
        spec,
        CallableConditionOperator(_identity_op),
        codomain,
        Equality(),
        quantifier=ConditionQuantifier.deterministic,
    )


def _output_layer_paths(functions: Mapping[str, DomainFunction]) -> tuple[str, ...]:
    leaves_with_paths, _ = jax.tree_util.tree_flatten_with_path(functions)
    return tuple(
        jax.tree_util.keystr(path)
        for path, leaf in leaves_with_paths
        if eqx.is_inexact_array(leaf) and "layers[1]" in jax.tree_util.keystr(path)
    )


def main() -> None:
    """Prepare, audit, train, and verify the 2D pure-Neumann nonlinear Poisson PINN."""
    kappa = math.sqrt(SHIFT)
    lift = HarmonicDiskLift(
        center=(0.0, 0.0), radius=1.0, max_mode=MAX_MODE, gate_order=1
    )
    identity = EllipticGreenIdentity(2, shift=SHIFT)
    partition = BoundaryPartition(
        prescribed={"boundary": (TraceComponent("neumann", 1, "dn_u"),)},
        unknown_encoded={"boundary": (TraceComponent("dirichlet", 0, "u"),)},
        patch_order=("boundary",),
    )
    test_basis = ModifiedHelmholtzRadialBasis((0.0, 0.0), 1.0, kappa, max_order=MAX_MODE)
    vol_quad = _disk_volume_quadrature(n_r=7, n_theta=14)
    bnd_quad = {"boundary": _disk_boundary_quadrature(n_theta=20)}

    plan = GlobalRelationPlan(
        green_identity=identity,
        partition=partition,
        test_basis=test_basis,
        lift=lift,
        volume_quadrature=vol_quad,
        boundary_quadrature=bnd_quad,
        rule="root",
        is_linear=False,
    )
    prepared = prepare_global_relation(plan)

    def u_exact_batch(coords: Array) -> Array:
        return _u_exact_batch(coords, lift)

    def dn_exact_batch(coords: Array, normals: Array) -> Array:
        return _dn_exact_batch(coords, normals, lift)

    forcing_at_vol = _forcing_exact(prepared.volume_coords, lift)

    def q_nonlinear(u: Array, coords: Array) -> Array:
        del coords
        return jnp.asarray(CUBIC_COEFF, dtype=jnp.float64) * (u * u * u) - forcing_at_vol

    # 1. Offline exact-solution audit certifying quadrature, lift, and completion.
    audit = prepared.audit_exact_solution(
        u_exact_batch,
        q_nonlinear,
        {"dn_u": dn_exact_batch},
        z_exact=Z_EXACT,
        tolerance=1e-10,
    )
    print("=== Offline Global Relation Audit ===")
    print(
        f"m={prepared.num_unknowns}, p={prepared.num_tests}, "
        f"cond(K)={prepared.cond_K:.3e}, linear_kernel_dim={prepared.linear_kernel_dim}"
    )
    print(
        f"certified={bool(audit.certified)}, "
        f"residual_norm={float(audit.residual_norm):.3e}, "
        f"z_error={float(audit.z_error):.3e}"
    )

    # 2. Construct pure interior-PDE FunctionalSolver with hard Global Relation completion.
    disk_domain = GeometryDomain(
        Circle(center=(0.0, 0.0), radius=1.0).compile(), label="x"
    )
    model = phx.nn.models.MLP(
        in_size=2,
        out_size="scalar",
        hidden_sizes=(12,),
        activation=jnp.tanh,
        rwf=False,
        key=jr.key(42),
    )
    functions = {"u": disk_domain.Model("x")(model)}

    dn_values = dn_exact_batch(bnd_quad["boundary"].coords, bnd_quad["boundary"].normals)
    completion = GlobalRelationCompletion(
        prepared,
        source_field="u",
        nonlinear_term=q_nonlinear,
        boundary_data={"dn_u": dn_values},
        solver_config=GlobalRelationSolverConfig(
            max_iterations=25, residual_tolerance=1e-12
        ),
    )
    cond = _disk_field_condition(disk_domain, "disk-pure-neumann-gr")
    program = EnforcementProgram.build(
        functions=functions,
        specs=(EnforcementSpec(cond, realization=completion),),
    )

    f_field = disk_domain.Function("x")(lambda pt: _forcing_exact(pt, lift))

    def pde_residual(u: DomainFunction) -> DomainFunction:
        lap_u = phx.operators.differential.laplacian(u, var="x")
        return (
            -lap_u
            + jnp.asarray(SHIFT, dtype=jnp.float64) * u
            + jnp.asarray(CUBIC_COEFF, dtype=jnp.float64) * (u * u * u)
            - f_field
        )

    colloc_coords = _disk_interior_grid(n_r=5, n_theta=9)
    colloc_batch = disk_domain.component().points({"x": colloc_coords})
    source = fixed(from_samples(mean_over(disk_domain.component()), colloc_batch))
    pde_term = phx.terms.ResidualPenalty(
        phx.conditions.Residual("u", disk_domain.component(), pde_residual),
        source,
        label="nonlinear_poisson",
    )
    solver = FunctionalSolver(functions=functions, terms=(pde_term,), enforcement=program)

    eval_key = jr.key(0)
    loss_init = float(solver.loss(key=eval_key))

    # Stage 1: Coupled ELM (output layer only) via ParameterSubspace + GaussNewton.
    elm_subspace = ParameterSubspace.from_leaf_paths(
        solver.functions, _output_layer_paths(solver.functions)
    )
    gn_elm = GaussNewton(
        linear_policy=LinearSolvePolicy(
            DenseSVD(),
            rank=RankPolicy(relative_cutoff=1e-5, require_full_rank=False),
        )
    )
    stage1 = solver.solve(
        num_iter=4,
        optim=gn_elm,
        parameter_subspace=elm_subspace,
        training=FunctionalTrainingPlan(),
        seed=1,
        jit=True,
        keep_best=True,
        log_every=0,
    )
    loss_stage1 = float(stage1.loss(key=eval_key))

    # Stage 2: Full-parameter polish with SSBroyden.
    stage2 = stage1.solve(
        num_iter=20,
        optim=SSBroyden(),
        training=FunctionalTrainingPlan(),
        seed=2,
        jit=True,
        keep_best=True,
        log_every=0,
    )
    loss_stage2 = float(stage2.loss(key=eval_key))

    # 3. Realize completed solution and measure L^2 / L^inf errors and GR evidence.
    realized = completion.realize(
        stage2.functions,
        state=None,
        context=ConditionEvaluationContext(cond, accepted_step=0),
    )
    if not realized.successful or realized.fields is None:
        raise RuntimeError(f"Global Relation realization failed: {realized.message}")
    u_completed = realized.fields["u"]

    test_coords = _disk_interior_grid(n_r=14, n_theta=28)
    test_batch = disk_domain.component().points({"x": test_coords})
    u_pred = jnp.asarray(u_completed(test_batch).data, dtype=jnp.float64).reshape((-1,))
    u_ref = u_exact_batch(test_coords)
    err = u_pred - u_ref
    l2_err = float(jnp.sqrt(jnp.mean(err * err)))
    linf_err = float(jnp.max(jnp.abs(err)))

    bnd_coords = bnd_quad["boundary"].coords
    bnd_batch = disk_domain.component().points({"x": bnd_coords})
    u_bnd_pred = jnp.asarray(u_completed(bnd_batch).data, dtype=jnp.float64).reshape(
        (-1,)
    )
    u_bnd_ref = u_exact_batch(bnd_coords)
    bnd_linf_err = float(jnp.max(jnp.abs(u_bnd_pred - u_bnd_ref)))

    print("\n=== Training Summary ===")
    print(f"Initial PDE residual loss : {loss_init:.3e}")
    print(f"Stage 1 (ELM GN) loss     : {loss_stage1:.3e}")
    print(f"Stage 2 (SSBroyden) loss  : {loss_stage2:.3e}")
    print("\n=== Solution Accuracy ===")
    print(f"Interior L2 error         : {l2_err:.3e}")
    print(f"Interior L_inf error      : {linf_err:.3e}")
    print(f"Boundary Dirichlet L_inf  : {bnd_linf_err:.3e}")
    if isinstance(realized.evidence, GlobalRelationEvidence):
        print(
            f"GR residual_norm={float(realized.evidence.residual_norm):.3e}, "
            f"status={realized.evidence.status.name}, "
            f"iterations={int(realized.evidence.iterations)}"
        )


if __name__ == "__main__":
    main()
