#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Pure-Neumann nonlinear FONet on the unit disk via `BoundaryCompletedOperator`.

Wraps a `DeepONet` inside `BoundaryCompletedOperator` for the 2D nonlinear
modified-Helmholtz-cubic boundary-value problem

    -Δu + κ² u + 0.25 u³ = F(x, y)   in Ω = {x² + y² < 1},
                   ∂_n u = h(θ)      on ∂Ω = {x² + y² = 1},

with κ = 1.2. On every forward pass—during both supervised `fit_operator`
training and inference on unseen boundary data—the wrapper solves the nonlinear
Global Relation for the unknown Dirichlet boundary modes z*(θ, h, F) and
synthesizes the physically completed field

    u_θ(x; h, F) = ℓ(x)ᵀ z*(θ, h, F) + (1 - r²) v_θ(x; h).

Evaluates the trained operator on unseen boundary data and prints per-case
`GlobalRelationEvidence`, exact boundary-lift consistency, and independent
Global Relation integral residuals.

Run from the repository root::

    python examples/global_relation_fonet.py
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array

import phydrax as phx
from phydrax.enforcement import (
    BoundaryPatchQuadrature,
    GlobalRelationPlan,
    GlobalRelationSolverConfig,
    prepare_global_relation,
    PreparedGlobalRelation,
    VolumeQuadrature,
)
from phydrax.equations import BoundaryPartition, EllipticGreenIdentity, TraceComponent
from phydrax.equations.trefftz import ModifiedHelmholtzRadialBasis
from phydrax.geometry import HarmonicDiskLift
from phydrax.nn.operator import (
    BoundaryCompletedOperator,
    FunctionSamples,
    MappingBoundaryDataExtractor,
    OperatorBatch,
    OperatorFieldBatch,
    OperatorFieldSpec,
    OperatorOutputSpec,
    OperatorProblemSpec,
    OperatorQuerySpec,
    OperatorTargetBatch,
    OperatorTask,
    OperatorTrainingEvidence,
)
from phydrax.nn.operator.architectures import DeepONet
from phydrax.nn.operator.training import (
    fit_operator,
    OperatorDataset,
    OperatorDTypePolicy,
)


KAPPA = 1.2
CUBIC_COEFF = 0.25
MAX_MODE = 2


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


def _disk_query_points(n_pts: int, seed: int) -> Array:
    rng = np.random.default_rng(seed)
    radii = np.sqrt(rng.uniform(0.05, 0.90, size=(n_pts,)))
    angles = rng.uniform(0.0, 2.0 * math.pi, size=(n_pts,))
    coords = np.stack((radii * np.cos(angles), radii * np.sin(angles)), axis=-1)
    return jnp.asarray(coords, dtype=jnp.float64)


def _manufactured_cases(
    lift: HarmonicDiskLift,
    bnd_quad: BoundaryPatchQuadrature,
    vol_coords: Array,
    query_coords: Array,
    *,
    num_cases: int,
    seed: int,
) -> tuple[OperatorBatch, OperatorTargetBatch, Array]:
    """Generate exact analytical cases solving -Δu + κ² u + 0.25 u³ = F on the disk."""
    rng = np.random.default_rng(seed)
    z_cases = jnp.asarray(
        rng.normal(scale=0.35, size=(num_cases, lift.num_unknowns)), dtype=jnp.float64
    )
    # Deterministic smooth interior bubble amplitude tied to boundary coefficients.
    bubble_amp = jnp.asarray(0.25, dtype=jnp.float64) * z_cases[:, 0] + jnp.asarray(
        0.15, dtype=jnp.float64
    ) * (z_cases[:, 1] - z_cases[:, 2])

    def _eval_u(coords: Array) -> Array:
        basis_vals = lift.basis(coords)  # (N, m)
        gate_vals = lift.gate(coords)  # (N,) = 1 - r^2
        return z_cases @ basis_vals.T + bubble_amp[:, None] * gate_vals[None, :]

    # On unit circle r = 1: ∂_n(1 - r^2) = -2.
    dn_basis = lift.basis_traces(bnd_quad.coords, bnd_quad.normals, ("neumann",))[
        "neumann"
    ]
    dn_vals = (
        z_cases @ dn_basis.T - jnp.asarray(2.0, dtype=jnp.float64) * bubble_amp[:, None]
    )

    # Harmonic modes satisfy Δℓ = 0, and -Δ(1 - r^2) = 4 in 2D.
    u_vol = _eval_u(vol_coords)
    forcing_vol = (
        jnp.asarray(4.0, dtype=jnp.float64) * bubble_amp[:, None]
        + jnp.asarray(KAPPA * KAPPA, dtype=jnp.float64) * u_vol
        + jnp.asarray(CUBIC_COEFF, dtype=jnp.float64) * (u_vol * u_vol * u_vol)
    )
    u_query = _eval_u(query_coords)

    batch = OperatorBatch(
        inputs={
            "dn_u": FunctionSamples(values=dn_vals, coordinates=bnd_quad.coords),
            "forcing": FunctionSamples(values=forcing_vol, coordinates=vol_coords),
        },
        queries={"query": FunctionSamples(values=None, coordinates=query_coords)},
        case_axes=("case",),
        case_shape=(num_cases,),
    )
    targets = OperatorTargetBatch(
        {
            "u": OperatorFieldBatch(
                u_query,
                query_name="query",
                spec=OperatorOutputSpec("scalar"),
            )
        },
        case_axes=("case",),
        case_shape=(num_cases,),
    )
    return batch, targets, z_cases


def _independent_gr_residual(
    prepared: PreparedGlobalRelation,
    u_vol: Array,
    u_bnd: Array,
    dn_u: Array,
    forcing_vol: Array,
    bnd_quad: BoundaryPatchQuadrature,
) -> Array:
    """Evaluate the 2D pure-Neumann Global Relation integral directly per case."""
    basis = ModifiedHelmholtzRadialBasis((0.0, 0.0), 1.0, KAPPA, max_order=MAX_MODE)
    phi_bnd = basis.evaluate_traces(bnd_quad.coords, bnd_quad.normals, ("u", "dn_u"))
    phi_u = phi_bnd["u"].astype(jnp.float64)
    phi_dn = phi_bnd["dn_u"].astype(jnp.float64)
    w_bnd = bnd_quad.weights.astype(jnp.float64)

    def _one_case(u_v: Array, u_b: Array, h_b: Array, f_v: Array) -> Array:
        bnd_term = (w_bnd[:, None] * phi_dn).T @ u_b - (w_bnd[:, None] * phi_u).T @ h_b
        q_v = jnp.asarray(CUBIC_COEFF, dtype=jnp.float64) * (u_v * u_v * u_v) - f_v
        vol_term = prepared.reduced_volume_moments(q_v)
        return jnp.linalg.norm(bnd_term + vol_term)

    return jax.vmap(_one_case)(u_vol, u_bnd, dn_u, forcing_vol)


def _build_deeponet(sensor_count: int, seed: int) -> DeepONet:
    k_branch, k_trunk = jr.split(jr.key(seed), 2)
    latent = 6
    branch = phx.nn.models.MLP(
        in_size=sensor_count,
        out_size=latent,
        width_size=12,
        depth=2,
        activation=jnp.tanh,
        key=k_branch,
    )
    trunk = phx.nn.models.MLP(
        in_size=2,
        out_size=latent,
        width_size=12,
        depth=2,
        activation=jnp.tanh,
        key=k_trunk,
    )
    return DeepONet(
        branch=branch,
        trunk=trunk,
        coord_dim=2,
        latent_size=latent,
        out_size="scalar",
        source_key="dn_u",
        use_bias=True,
    )


def _nonlinear_term(u: Array, coords: Array, boundary_data: Mapping[str, Any]) -> Array:
    del coords
    forcing = jnp.asarray(boundary_data["forcing"], dtype=jnp.float64)
    return jnp.asarray(CUBIC_COEFF, dtype=jnp.float64) * (u * u * u) - forcing


def main() -> None:
    """Train a 2D pure-Neumann nonlinear FONet and certify unseen test cases."""
    lift = HarmonicDiskLift(
        center=(0.0, 0.0), radius=1.0, max_mode=MAX_MODE, gate_order=1
    )
    identity = EllipticGreenIdentity(2, shift=KAPPA * KAPPA)
    partition = BoundaryPartition(
        prescribed={"boundary": (TraceComponent("neumann", 1, "dn_u"),)},
        unknown_encoded={"boundary": (TraceComponent("dirichlet", 0, "u"),)},
        patch_order=("boundary",),
    )
    test_basis = ModifiedHelmholtzRadialBasis((0.0, 0.0), 1.0, KAPPA, max_order=MAX_MODE)
    vol_quad = _disk_volume_quadrature(n_r=8, n_theta=16)
    bnd_quad = _disk_boundary_quadrature(n_theta=20)

    prepared = prepare_global_relation(
        GlobalRelationPlan(
            green_identity=identity,
            partition=partition,
            test_basis=test_basis,
            lift=lift,
            volume_quadrature=vol_quad,
            boundary_quadrature={"boundary": bnd_quad},
            rule="root",
            is_linear=False,
        )
    )

    query_pts = _disk_query_points(n_pts=16, seed=10)
    train_batch, train_targets, _ = _manufactured_cases(
        lift,
        bnd_quad,
        prepared.volume_coords,
        query_pts,
        num_cases=10,
        seed=11,
    )
    test_batch, test_targets, z_test_true = _manufactured_cases(
        lift,
        bnd_quad,
        prepared.volume_coords,
        query_pts,
        num_cases=4,
        seed=99,
    )
    dataset = OperatorDataset(train_batch, train_targets)

    task = OperatorTask(
        "fonet-disk-nonlinear-neumann",
        dimension_basis=("length",),
        fields=(
            OperatorFieldSpec(
                "dn_u",
                role="source",
                source_name="dn_u",
                channels="scalar",
                dimension=phx.units.DIMENSIONLESS,
            ),
            OperatorFieldSpec(
                "forcing",
                role="source",
                source_name="forcing",
                channels="scalar",
                dimension=phx.units.DIMENSIONLESS,
            ),
            OperatorFieldSpec(
                "u",
                role="target",
                query_name="query",
                channels="scalar",
                dimension=phx.units.DIMENSIONLESS,
            ),
        ),
        queries=(
            OperatorQuerySpec(
                "query",
                geometry_kind="point_cloud",
                coordinate_components=("x", "y"),
                coordinate_dimensions=(phx.units.LENGTH, phx.units.LENGTH),
            ),
        ),
        problem=OperatorProblemSpec(
            source_query_relation="independent",
            query_is_fixed=False,
        ),
    )
    target_port = task.field_by_name["u"].value_port()

    extractor = MappingBoundaryDataExtractor({"dn_u": "dn_u", "forcing": "forcing"})
    base = _build_deeponet(sensor_count=bnd_quad.coords.shape[0], seed=21)
    model = BoundaryCompletedOperator(
        base,
        prepared,
        extractor,
        nonlinear_term=_nonlinear_term,
        case_conditioned_nonlinear=True,
        query_mode="point",
        solver_config=GlobalRelationSolverConfig(
            max_iterations=25, residual_tolerance=1e-12
        ),
    )

    fit_result = fit_operator(
        model,
        dataset,
        task=task,
        training_evidence=OperatorTrainingEvidence(regime="task_specific"),
        output_ports={"output": target_port},
        port_mapping=phx.PortMapping(
            outputs=((target_port.port_id, target_port.port_id),)
        ),
        learning_rate=3e-2,
        epochs=20,
        batch_size=10,
        shuffle=False,
        seed=7,
        dtype_policy=OperatorDTypePolicy(
            parameter_dtype="float64",
            compute_dtype="float64",
            reduction_dtype="float64",
        ),
    )
    trained = fit_result.trained_operator
    if trained is None or not isinstance(
        trained.execution_model, BoundaryCompletedOperator
    ):
        raise RuntimeError("fit_operator did not return a BoundaryCompletedOperator.")
    trained_op = trained.execution_model

    # Evaluate on unseen test cases using one prepared point context (solves GR once).
    u_test_pred = trained.predict(test_batch).field("u").values
    u_test_ref = test_targets.field("u").values
    test_l2 = float(jnp.sqrt(jnp.mean((u_test_pred - u_test_ref) ** 2)))

    sol_batch = trained_op.complete_batch(test_batch)
    ev = sol_batch.evidence
    point_ctx = trained_op.prepare_point_context(
        test_batch, query_name="query", field_name=None, key=None
    )
    u_bnd_pred = point_ctx(bnd_quad.coords)
    u_vol_pred = point_ctx(prepared.volume_coords)

    # Exact boundary lift consistency: u_pred|_{∂Ω} == ℓ|_{∂Ω} z*.
    l_bnd = lift.basis(bnd_quad.coords)
    u_bnd_from_z = sol_batch.z @ l_bnd.T
    bnd_lift_err = jnp.max(jnp.abs(u_bnd_pred - u_bnd_from_z), axis=-1)

    dn_test = jnp.asarray(test_batch.function_input("dn_u").values, dtype=jnp.float64)
    forcing_test = jnp.asarray(
        test_batch.function_input("forcing").values, dtype=jnp.float64
    )
    gr_res_independent = _independent_gr_residual(
        prepared, u_vol_pred, u_bnd_pred, dn_test, forcing_test, bnd_quad
    )
    z_err_vs_true = jnp.linalg.norm(sol_batch.z - z_test_true, axis=-1)

    print("=== FONet Training Summary ===")
    print(f"Initial training loss     : {fit_result.initial_loss:.3e}")
    print(f"Final training loss       : {fit_result.final_loss:.3e}")
    print(f"Unseen test interior L2   : {test_l2:.3e}")
    print(
        f"Batch all_certified       : {bool(sol_batch.all_certified)} "
        f"(status={ev.status.name}, sensitivity={ev.sensitivity_status.name})"
    )
    print("\n=== Unseen Test Cases: Per-Case GlobalRelationEvidence ===")
    for idx in range(test_batch.case_shape[0]):
        print(
            f"case {idx}: converged={bool(ev.converged[idx])}, "
            f"iters={int(ev.iterations[idx]):2d}, "
            f"res={float(ev.residual_norm[idx]):.2e}, "
            f"stat={float(ev.stationarity_norm[idx]):.2e}, "
            f"cond={float(ev.condition_number[idx]):.2e}, "
            f"bnd_lift_err={float(bnd_lift_err[idx]):.2e}, "
            f"indep_GR={float(gr_res_independent[idx]):.2e}, "
            f"||z*-z_true||={float(z_err_vs_true[idx]):.2e}"
        )


if __name__ == "__main__":
    main()
