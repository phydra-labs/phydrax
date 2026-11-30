#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for FONet Global Relation completion (`BoundaryCompletedOperator`)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, final, Literal

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array

import phydrax as phx
import phydrax.nn.operator as phop
import phydrax.typing as pxtyping
from phydrax._model import (
    AbstractArrayModel,
    operator_architecture_codec_for,
)
from phydrax._trainable import (
    ArrayRole,
    combine_parameters,
    partition_parameters,
    require_parameter_roles,
)
from phydrax.domain import ConcatenatedModelEvaluator
from phydrax.enforcement import (
    BoundaryPatchQuadrature,
    GlobalRelationPlan,
    GlobalRelationSolverConfig,
    prepare_global_relation,
    prepare_stage_global_relation,
    PreparedGlobalRelation,
    VolumeQuadrature,
)
from phydrax.equations import (
    BoundaryPartition,
    EllipticGreenIdentity,
    OrderR1DGreenIdentity,
    TraceComponent,
)
from phydrax.equations.trefftz import (
    DispersionExponentialTestBasis,
    ModifiedHelmholtzRadialBasis,
)
from phydrax.geometry import EndpointHermiteLift, HarmonicDiskLift
from phydrax.nn._keys import EvalKey
from phydrax.nn.operator import (
    AbstractBoundaryDataExtractor,
    AbstractOperatorModel,
    BoundaryCompletedOperator,
    CallableBoundaryDataExtractor,
    CompletedOperatorQueryMode,
    FunctionSamples,
    MappingBoundaryDataExtractor,
    OperatorAxis,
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
from phydrax.nn.operator.adapters import (
    OperatorContextModel,
    prepare_operator_context,
    SupportsPreparedOperatorContext,
)
from phydrax.nn.operator.architectures import (
    AbstractBranchEncoder,
    DeepONet,
    FixedBranchEncoder,
    FNO,
)
from phydrax.nn.operator.training import (
    autoregressive_operator_rollout,
    fit_operator,
    load_trained_operator,
    OperatorDataset,
    OperatorDTypePolicy,
    OperatorRolloutRoute,
    save_operator_artifact,
    TrainedOperator,
)
from phydrax.solver import FunctionalSolver


# ---------------------------------------------------------------------------
# Shared Quadrature, Problem & Counting Helpers
# ---------------------------------------------------------------------------


def _gl_interval(a: float, b: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    t, w = np.polynomial.legendre.leggauss(n)
    x = 0.5 * (b - a) * t + 0.5 * (a + b)
    weights = 0.5 * (b - a) * w
    return x.astype(np.float64), weights.astype(np.float64)


def _disk_volume_quadrature(n_r: int = 10, n_theta: int = 20) -> VolumeQuadrature:
    r, wr = _gl_interval(0.0, 1.0, n_r)
    theta = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float64)
    w_theta = np.full((n_theta,), 2.0 * math.pi / n_theta, dtype=np.float64)
    rr, tt = np.meshgrid(r, theta, indexing="ij")
    coords = np.stack([rr * np.cos(tt), rr * np.sin(tt)], axis=-1).reshape((-1, 2))
    weights = ((r * wr)[:, None] * w_theta[None, :]).reshape((-1,))
    return VolumeQuadrature(coords, weights)


def _disk_boundary_quadrature(
    n_theta: int = 24,
) -> tuple[BoundaryPatchQuadrature, np.ndarray]:
    theta = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float64)
    coords = np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    weights = np.full((n_theta,), 2.0 * math.pi / n_theta, dtype=np.float64)
    return BoundaryPatchQuadrature(coords, coords, weights), theta


def _build_disk_neumann_prepared(
    *,
    max_mode: int = 2,
    kappa: float = 1.5,
    is_linear: bool = False,
    n_r: int = 10,
    n_theta_vol: int = 20,
    n_theta_bnd: int = 24,
) -> tuple[PreparedGlobalRelation, BoundaryPatchQuadrature, np.ndarray]:
    identity = EllipticGreenIdentity(2, shift=kappa * kappa)
    partition = BoundaryPartition(
        prescribed={"boundary": (TraceComponent("neumann", 1, "dn_u"),)},
        unknown_encoded={"boundary": (TraceComponent("dirichlet", 0, "u"),)},
        patch_order=("boundary",),
    )
    basis = ModifiedHelmholtzRadialBasis((0.0, 0.0), 1.0, kappa, max_order=max_mode)
    lift = HarmonicDiskLift(
        center=(0.0, 0.0), radius=1.0, max_mode=max_mode, gate_order=1
    )
    vol_q = _disk_volume_quadrature(n_r=n_r, n_theta=n_theta_vol)
    bnd_q, theta_bnd = _disk_boundary_quadrature(n_theta=n_theta_bnd)
    plan = GlobalRelationPlan(
        green_identity=identity,
        partition=partition,
        test_basis=basis,
        lift=lift,
        volume_quadrature=vol_q,
        boundary_quadrature={"boundary": bnd_q},
        rule="root",
        is_linear=is_linear,
    )
    return prepare_global_relation(plan), bnd_q, theta_bnd


def _build_1d_mixed_prepared(
    *,
    shift: float = 1.0,
    is_linear: bool = False,
    vol_quad: VolumeQuadrature | None = None,
) -> PreparedGlobalRelation:
    """1D (-d_x^2 + shift) u + q[u] = 0 on [0, 1]; u(0) & u'(1) prescribed, u(1) unknown."""
    if vol_quad is None:
        vx, vw = _gl_interval(0.0, 1.0, 16)
        vol_q = VolumeQuadrature(vx[:, None], vw)
    else:
        vol_q = vol_quad
    lift = EndpointHermiteLift(
        0.0,
        1.0,
        order=2,
        left_order=1,
        right_order=1,
        unknown_jets=(("right", 0),),
    )
    identity = OrderR1DGreenIdentity((0.0, 0.0, -1.0), shift=shift)
    partition = BoundaryPartition(
        prescribed={
            "left": (TraceComponent("dirichlet", 0, "u"),),
            "right": (TraceComponent("derivative", 1, "d1_u"),),
        },
        unknown_encoded={"right": (TraceComponent("dirichlet", 0, "u"),)},
        unknown_auxiliary={"left": (TraceComponent("derivative", 1, "d1_u"),)},
        patch_order=("left", "right"),
    )
    bnd_q = {
        "left": BoundaryPatchQuadrature(
            np.asarray([[0.0]], dtype=np.float64),
            np.asarray([[-1.0]], dtype=np.float64),
            np.asarray([1.0], dtype=np.float64),
            aux_bases={"d1_u": np.ones((1, 1), dtype=np.float64)},
        ),
        "right": BoundaryPatchQuadrature(
            np.asarray([[1.0]], dtype=np.float64),
            np.asarray([[1.0]], dtype=np.float64),
            np.asarray([1.0], dtype=np.float64),
        ),
    }
    basis = DispersionExponentialTestBasis((0.0, 1.0), (0.0, 0.0, -1.0), shift=shift)
    plan = GlobalRelationPlan(
        green_identity=identity,
        partition=partition,
        test_basis=basis,
        lift=lift,
        volume_quadrature=vol_q,
        boundary_quadrature=bnd_q,
        rule="root",
        is_linear=is_linear,
    )
    return prepare_global_relation(plan)


def _linear_interp_matrix_1d(x_src: np.ndarray, x_dst: np.ndarray) -> np.ndarray:
    """Piecewise-linear interpolation matrix mapping uniform grid ``x_src`` to ``x_dst``."""
    n_src = x_src.shape[0]
    n_dst = x_dst.shape[0]
    weights = np.zeros((n_dst, n_src), dtype=np.float64)
    for row, x in enumerate(x_dst):
        idx = int(np.searchsorted(x_src, x, side="right")) - 1
        idx = max(0, min(idx, n_src - 2))
        t = (x - x_src[idx]) / (x_src[idx + 1] - x_src[idx])
        weights[row, idx] = 1.0 - t
        weights[row, idx + 1] = t
    return weights


def _disk_gr_residual_check(
    prepared: PreparedGlobalRelation,
    u_on_vol: Array,
    u_on_bnd: Array,
    dn_u_prescribed: Array,
    bnd_q: BoundaryPatchQuadrature,
    kappa: float,
    max_mode: int,
    nonlinear_term: Callable[[Array, Array], Array] | None,
) -> Array:
    """Independently evaluate the 2D disk pure Neumann Global Relation residual."""
    basis = ModifiedHelmholtzRadialBasis((0.0, 0.0), 1.0, kappa, max_order=max_mode)
    phi_bnd = basis.evaluate_traces(bnd_q.coords, bnd_q.normals, ("u", "dn_u"))
    phi_u = phi_bnd["u"].astype(jnp.float64)
    phi_dn = phi_bnd["dn_u"].astype(jnp.float64)
    w_bnd = bnd_q.weights.astype(jnp.float64)
    # Green identity for (-Delta + kappa^2) u + q(u) = 0:
    # int_{dB} (u * dn_phi - dn_u * phi) ds + int_B phi * q(u) dx = 0
    bnd_term = (w_bnd[:, None] * phi_dn).T @ u_on_bnd - (
        w_bnd[:, None] * phi_u
    ).T @ dn_u_prescribed
    if nonlinear_term is None:
        return bnd_term
    q_vol = nonlinear_term(u_on_vol, prepared.volume_coords)
    vol_term = prepared.reduced_volume_moments(q_vol)
    return bnd_term + vol_term


def _mlp(
    in_size: int,
    out_size: int,
    *,
    width: int = 8,
    depth: int = 2,
    key: Array,
) -> phx.nn.models.MLP:
    return phx.nn.models.MLP(
        in_size=in_size,
        out_size=out_size,
        width_size=width,
        depth=depth,
        activation=jnp.tanh,
        key=key,
    )


class _CallCounter:
    """Host-side counter compatible with JAX debug callbacks and Python calls."""

    def __init__(self) -> None:
        self.python_calls: int = 0
        self.element_calls: int = 0

    def reset(self) -> None:
        self.python_calls = 0
        self.element_calls = 0

    def record_python(self) -> None:
        self.python_calls += 1

    def record_element(self, _value: Any) -> None:
        self.element_calls += 1


@final
class _CountingBranchEncoder(AbstractBranchEncoder):
    """Branch encoder proxy counting Python invocations and per-case elements."""

    inner: AbstractBranchEncoder
    counter: _CallCounter = eqx.field(static=True)
    latent_size: int = eqx.field(static=True)

    def __init__(self, inner: AbstractBranchEncoder, counter: _CallCounter, /) -> None:
        self.inner = inner
        self.counter = counter
        self.latent_size = inner.latent_size

    def __call__(
        self,
        samples: FunctionSamples,
        /,
        *,
        case_ndim: int,
        key: EvalKey = None,
    ) -> Array:
        self.counter.record_python()
        encoded = self.inner(samples, case_ndim=case_ndim, key=key)
        flat = encoded.reshape((-1, self.latent_size))
        jax.vmap(lambda row: jax.debug.callback(self.counter.record_element, row))(flat)
        return encoded


def _make_deeponet(
    *,
    sensor_count: int,
    coord_dim: int = 2,
    latent_size: int = 4,
    out_size: int | Literal["scalar"] = "scalar",
    source_key: str = "dn_u",
    branch_counter: _CallCounter | None = None,
    use_bias: bool = True,
    seed: int = 0,
) -> DeepONet:
    k_branch, k_trunk = jr.split(jr.key(seed), 2)
    out_count = 1 if out_size == "scalar" else out_size
    branch_mlp = _mlp(sensor_count, latent_size, width=8, depth=2, key=k_branch)
    trunk_mlp: AbstractArrayModel = _mlp(
        coord_dim, latent_size * out_count, width=8, depth=2, key=k_trunk
    )
    branch_enc: AbstractArrayModel | AbstractBranchEncoder = (
        _CountingBranchEncoder(
            FixedBranchEncoder(branch_mlp, latent_size), branch_counter
        )
        if branch_counter is not None
        else branch_mlp
    )
    return DeepONet(
        branch=branch_enc,
        trunk=trunk_mlp,
        coord_dim=coord_dim,
        latent_size=latent_size,
        out_size=out_size,
        source_key=source_key,
        use_bias=use_bias,
    )


def _disk_interior_points(n_pts: int = 16, seed: int = 0) -> Array:
    rng = np.random.default_rng(seed)
    radii = np.sqrt(rng.uniform(0.05, 0.85, size=(n_pts,)))
    angles = rng.uniform(0.0, 2.0 * math.pi, size=(n_pts,))
    coords = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=-1)
    return jnp.asarray(coords, dtype=jnp.float64)


def _random_disk_neumann_data(
    theta_bnd: np.ndarray,
    case_shape: tuple[int, ...],
    *,
    seed: int = 0,
    scale: float = 0.4,
) -> Array:
    rng = np.random.default_rng(seed)
    coeffs = rng.normal(scale=scale, size=(*case_shape, 5))
    c0, c1, s1, c2, s2 = (coeffs[..., i : i + 1] for i in range(5))
    th = theta_bnd.reshape((1,) * len(case_shape) + (theta_bnd.shape[0],))
    vals = (
        c0
        + c1 * np.cos(th)
        + s1 * np.sin(th)
        + c2 * np.cos(2.0 * th)
        + s2 * np.sin(2.0 * th)
    )
    return jnp.asarray(vals, dtype=jnp.float64)


# ---------------------------------------------------------------------------
# 1. Public Exports, Contracts, Registration & Fail-Closed Validation
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_public_exports_contracts_fingerprints_and_fail_closed() -> None:
    expected = {
        "AbstractBoundaryDataExtractor",
        "BoundaryCompletedOperator",
        "CallableBoundaryDataExtractor",
        "CompletedOperatorQueryMode",
        "MappingBoundaryDataExtractor",
    }
    assert expected.issubset(set(phop.__all__))
    assert phop.BoundaryCompletedOperator is BoundaryCompletedOperator
    assert phop.CompletedOperatorQueryMode is CompletedOperatorQueryMode
    assert issubclass(MappingBoundaryDataExtractor, AbstractBoundaryDataExtractor)
    assert issubclass(CallableBoundaryDataExtractor, AbstractBoundaryDataExtractor)

    prep, _, theta_bnd = _build_disk_neumann_prepared(
        max_mode=1, kappa=1.5, is_linear=True
    )
    n_bnd = theta_bnd.shape[0]
    base = _make_deeponet(sensor_count=n_bnd, coord_dim=2, seed=1)
    ext_a = MappingBoundaryDataExtractor({"dn_u": "dn_u"})
    ext_b = MappingBoundaryDataExtractor({"dn_u": "dn_u"})
    ext_c = MappingBoundaryDataExtractor({"dn_u": "neumann_bc"})
    assert ext_a.extractor_id == ext_b.extractor_id
    assert ext_a.extractor_id != ext_c.extractor_id
    assert ext_a.required_inputs == ("dn_u",)

    call_ext = CallableBoundaryDataExtractor(
        lambda b: {"dn_u": b.function_input("dn_u").values},
        required_inputs=("dn_u",),
        identity="test.callable.dn_u",
    )
    pxtyping.validate(ext_a)
    pxtyping.validate(call_ext)

    op_a = BoundaryCompletedOperator(base, prep, ext_a)
    op_b = BoundaryCompletedOperator(base, prep, ext_b)
    op_c = BoundaryCompletedOperator(base, prep, ext_a, batch_execution="pooled")
    assert op_a.operator_id == op_b.operator_id
    assert op_a.operator_id != op_c.operator_id
    pxtyping.validate(op_a)

    # Non-portable by contract (PreparedGlobalRelation holds offline closures)
    with pytest.raises(TypeError, match="architecture codec"):
        operator_architecture_codec_for(op_a)

    # Regularity & execution contract preserved
    contract = op_a.model_execution_contract()
    assert contract.regularity is not None
    assert contract.regularity.continuity == "smooth"
    assert op_a.operator_output_specs["output"].channels == "scalar"

    # Fail-closed selector & constructor validation
    with pytest.raises(ValueError, match="query_mode"):
        BoundaryCompletedOperator(
            base,
            prep,
            ext_a,
            query_mode="mesh",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="batch_execution"):
        BoundaryCompletedOperator(
            base,
            prep,
            ext_a,
            batch_execution="serial",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="only valid when query_mode='grid'"):
        BoundaryCompletedOperator(
            base,
            prep,
            ext_a,
            query_mode="point",
            grid_quadrature_indices=np.arange(
                prep.volume_coords.shape[0], dtype=np.int32
            ),
        )
    with pytest.raises(ValueError, match="at most one"):
        BoundaryCompletedOperator(
            base,
            prep,
            ext_a,
            query_mode="grid",
            grid_quadrature_indices=np.arange(
                prep.volume_coords.shape[0], dtype=np.int32
            ),
            grid_to_volume_weights=np.ones(
                (prep.volume_coords.shape[0], 4), dtype=np.float64
            ),
        )
    with pytest.raises(ValueError, match="nonnegative"):
        BoundaryCompletedOperator(
            base,
            prep,
            ext_a,
            query_mode="grid",
            grid_quadrature_indices=np.full(
                (prep.volume_coords.shape[0],), -1, dtype=np.int32
            ),
        )
    with pytest.raises(TypeError, match="integer indices"):
        BoundaryCompletedOperator(
            base,
            prep,
            ext_a,
            query_mode="grid",
            grid_quadrature_indices=np.ones(
                (prep.volume_coords.shape[0],), dtype=np.float64
            ),
        )
    with pytest.raises(ValueError, match="finite entries"):
        BoundaryCompletedOperator(
            base,
            prep,
            ext_a,
            query_mode="grid",
            grid_to_volume_weights=np.full(
                (prep.volume_coords.shape[0], 4), np.nan, dtype=np.float64
            ),
        )
    with pytest.raises(ValueError, match="case_conditioned_nonlinear=True"):
        BoundaryCompletedOperator(
            base, prep, ext_a, nonlinear_term=None, case_conditioned_nonlinear=True
        )
    with pytest.raises(ValueError, match="positional arity"):
        BoundaryCompletedOperator(
            base,
            prep,
            ext_a,
            nonlinear_term=lambda u, x: u * u,
            case_conditioned_nonlinear=True,
        )
    vec_base = _make_deeponet(sensor_count=n_bnd, coord_dim=2, out_size=2, seed=2)
    with pytest.raises(ValueError, match="scalar or single-channel"):
        BoundaryCompletedOperator(vec_base, prep, ext_a)

    # Extractor fail-closed validation
    with pytest.raises(TypeError, match="key_map"):
        MappingBoundaryDataExtractor([("dn_u", "dn_u")])  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="identity"):
        CallableBoundaryDataExtractor(lambda b: {}, identity="  ")

    dummy_batch = OperatorBatch(
        inputs={"other": FunctionSamples(values=jnp.ones((2, 3), dtype=jnp.float64))},
        queries={
            "query": FunctionSamples(values=None, coordinates=_disk_interior_points(4))
        },
        case_axes=("case",),
        case_shape=(2,),
    )
    with pytest.raises(KeyError, match="missing required input"):
        ext_a.extract(dummy_batch)
    with pytest.raises(KeyError, match="missing required input"):
        call_ext.extract(dummy_batch)

    bad_return_ext = CallableBoundaryDataExtractor(
        lambda b: [1.0],  # ty: ignore[invalid-argument-type]
        identity="bad-return",
    )
    with pytest.raises(TypeError, match="must return a Mapping"):
        bad_return_ext.extract(dummy_batch)

    bad_val_ext = CallableBoundaryDataExtractor(
        lambda b: {"dn_u": b.input("other")},
        identity="bad-value",
    )
    with pytest.raises(TypeError, match="not FunctionSamples"):
        bad_val_ext.extract(dummy_batch)

    grid_op = BoundaryCompletedOperator(base, prep, ext_a, query_mode="grid")
    with pytest.raises(ValueError, match="query_mode='point'"):
        grid_op.prepare_point_context(
            dummy_batch, query_name="query", field_name="output", key=jr.key(0)
        )


# ---------------------------------------------------------------------------
# 2. 2D Disk Pure Neumann DeepONet: Linear, Cubic, Bratu, vmap vs pooled
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("kind", "is_linear", "nl_term"),
    [
        pytest.param("linear", True, None, id="disk-linear-modified-helmholtz"),
        pytest.param(
            "cubic", False, lambda u, x: 0.25 * u * u * u, id="disk-nonlinear-cubic"
        ),
        pytest.param(
            "bratu", False, lambda u, x: -0.2 * jnp.exp(u), id="disk-nonlinear-bratu"
        ),
    ],
)
def test_deeponet_disk_pure_neumann_point_mode_and_vmap_vs_pooled(
    kind: str,
    is_linear: bool,
    nl_term: Callable[[Array, Array], Array] | None,
) -> None:
    del kind
    max_mode = 2
    kappa = 1.5
    prep, bnd_q, theta_bnd = _build_disk_neumann_prepared(
        max_mode=max_mode, kappa=kappa, is_linear=is_linear
    )
    n_bnd = theta_bnd.shape[0]
    base = _make_deeponet(
        sensor_count=n_bnd, coord_dim=2, latent_size=5, use_bias=False, seed=10
    )
    extractor = MappingBoundaryDataExtractor({"dn_u": "dn_u"})
    cfg = GlobalRelationSolverConfig(residual_tolerance=1e-12, max_iterations=30)

    op_vmap = BoundaryCompletedOperator(
        base,
        prep,
        extractor,
        nonlinear_term=nl_term,
        query_mode="point",
        batch_execution="vmap",
        solver_config=cfg,
    )
    op_pooled = BoundaryCompletedOperator(
        base,
        prep,
        extractor,
        nonlinear_term=nl_term,
        query_mode="point",
        batch_execution="pooled",
        solver_config=cfg,
    )

    # Single unbatched case
    dn_single = _random_disk_neumann_data(theta_bnd, (), seed=11, scale=0.25)
    q_pts = _disk_interior_points(12, seed=12)
    single_batch = OperatorBatch(
        inputs={"dn_u": FunctionSamples(values=dn_single)},
        queries={"query": FunctionSamples(values=None, coordinates=q_pts)},
    )
    sol_single = op_vmap.complete_batch(single_batch)
    assert bool(sol_single.all_certified)
    assert float(sol_single.evidence.residual_norm) < 1e-11
    u_single = op_vmap(single_batch)
    assert u_single.shape == (12,)

    # Unseen multi-case batch (B = 4)
    dn_batch = _random_disk_neumann_data(theta_bnd, (4,), seed=13, scale=0.25)
    batch = OperatorBatch(
        inputs={"dn_u": FunctionSamples(values=dn_batch)},
        queries={"query": FunctionSamples(values=None, coordinates=q_pts)},
        case_axes=("case",),
        case_shape=(4,),
    )
    sol_vmap = op_vmap.complete_batch(batch)
    sol_pooled = op_pooled.complete_batch(batch)
    assert bool(sol_vmap.all_certified)
    assert bool(sol_pooled.all_certified)
    assert bool(jnp.all(sol_vmap.evidence.converged))
    assert bool(jnp.all(sol_vmap.evidence.pd_certified))
    assert float(jnp.max(sol_vmap.evidence.residual_norm)) < 1e-11
    assert bool(jnp.all(jnp.isfinite(sol_vmap.evidence.condition_number)))

    u_vmap = op_vmap(batch)
    u_pooled = op_pooled(batch)
    np.testing.assert_allclose(sol_vmap.z, sol_pooled.z, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(u_vmap, u_pooled, rtol=0.0, atol=1e-12)

    # Verify independent Global Relation residual < 1e-10 on all unseen test cases
    vol_batch = OperatorBatch(
        inputs=batch.inputs,
        queries={"query": FunctionSamples(values=None, coordinates=prep.volume_coords)},
        case_axes=batch.case_axes,
        case_shape=batch.case_shape,
    )
    bnd_batch = OperatorBatch(
        inputs=batch.inputs,
        queries={"query": FunctionSamples(values=None, coordinates=bnd_q.coords)},
        case_axes=batch.case_axes,
        case_shape=batch.case_shape,
    )
    u_vol = op_vmap(vol_batch)
    u_bnd = op_vmap(bnd_batch)
    for case_idx in range(4):
        gr_res = _disk_gr_residual_check(
            prep,
            u_vol[case_idx],
            u_bnd[case_idx],
            dn_batch[case_idx],
            bnd_q,
            kappa,
            max_mode,
            nl_term,
        )
        assert float(jnp.linalg.norm(gr_res)) < 1e-10

    # Verify IFT parameter gradients match between vmap and pooled
    def _loss(model: BoundaryCompletedOperator) -> Array:
        return jnp.mean(model(batch) ** 2)

    g_vmap = eqx.filter_grad(_loss)(op_vmap)
    g_pooled = eqx.filter_grad(_loss)(op_pooled)
    for lv, lp in zip(
        jax.tree_util.tree_leaves(eqx.filter(g_vmap.base_operator, eqx.is_array)),
        jax.tree_util.tree_leaves(eqx.filter(g_pooled.base_operator, eqx.is_array)),
        strict=True,
    ):
        np.testing.assert_allclose(lv, lp, rtol=1e-10, atol=1e-12)


def test_point_mode_per_case_coords_and_case_conditioned_nonlinear() -> None:
    prep, _, theta_bnd = _build_disk_neumann_prepared(
        max_mode=1, kappa=1.2, is_linear=False
    )
    n_bnd = theta_bnd.shape[0]
    n_vol = prep.volume_coords.shape[0]
    base = _make_deeponet(
        sensor_count=n_bnd, coord_dim=2, latent_size=4, use_bias=False, seed=21
    )
    extractor = MappingBoundaryDataExtractor({"dn_u": "dn_u", "forcing": "forcing"})

    def _case_nl(u: Array, coords: Array, case_data: Mapping[str, Any]) -> Array:
        del coords
        return 0.15 * u * u * u - case_data["forcing"]

    op = BoundaryCompletedOperator(
        base,
        prep,
        extractor,
        nonlinear_term=_case_nl,
        case_conditioned_nonlinear=True,
        query_mode="point",
    )
    assert op.case_conditioned_nonlinear is True

    dn_batch = _random_disk_neumann_data(theta_bnd, (3,), seed=22, scale=0.2)
    forcing_batch = jr.normal(jr.key(23), (3, n_vol), dtype=jnp.float64) * 0.1
    per_case_coords = jnp.stack(
        [_disk_interior_points(6, seed=30 + i) for i in range(3)], axis=0
    )
    batch = OperatorBatch(
        inputs={
            "dn_u": FunctionSamples(values=dn_batch),
            "forcing": FunctionSamples(values=forcing_batch),
        },
        queries={"query": FunctionSamples(values=None, coordinates=per_case_coords)},
        case_axes=("case",),
        case_shape=(3,),
    )
    pred = op.evaluate(batch)
    vals = pred.field("output").values
    assert vals.shape == (3, 6)

    for i in range(3):
        single = OperatorBatch(
            inputs={
                "dn_u": FunctionSamples(values=dn_batch[i]),
                "forcing": FunctionSamples(values=forcing_batch[i]),
            },
            queries={
                "query": FunctionSamples(values=None, coordinates=per_case_coords[i])
            },
        )
        expected = op(single)
        np.testing.assert_allclose(vals[i], expected, rtol=0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 3. Structured-Grid Operators (FNO) in "grid" Mode (Weights, Direct, Indices)
# ---------------------------------------------------------------------------


def test_fno_grid_mode_interpolated_weights_and_direct_view_1d() -> None:
    # 1D (-d_x^2 + 1) u + 0.25 u^3 = 0 on [0, 1], u(0)=g0, u'(1)=g1 prescribed, u(1) unknown
    prep_gl = _build_1d_mixed_prepared(shift=1.0, is_linear=False)
    n_grid = 21
    x_grid = np.linspace(0.0, 1.0, n_grid, dtype=np.float64)
    w_interp = _linear_interp_matrix_1d(x_grid, np.asarray(prep_gl.volume_coords[:, 0]))

    fno = FNO(
        in_channels="scalar",
        out_channels="scalar",
        n_modes=(4,),
        width=8,
        depth=2,
        source_key="forcing",
        key=jr.key(41),
    )
    extractor = MappingBoundaryDataExtractor({"left_0": "g0", "right:d1_u": "g1"})
    op_interp = BoundaryCompletedOperator(
        fno,
        prep_gl,
        extractor,
        nonlinear_term=lambda u, x: 0.25 * u * u * u,
        query_mode="grid",
        grid_to_volume_weights=w_interp,
        solver_config=GlobalRelationSolverConfig(residual_tolerance=1e-12),
    )

    axis = OperatorAxis("x", jnp.asarray(x_grid, dtype=jnp.float64))
    forcing = jr.normal(jr.key(42), (3, n_grid), dtype=jnp.float64) * 0.2
    g0 = jnp.asarray([0.3, -0.5, 0.8], dtype=jnp.float64)
    g1 = jnp.asarray([0.2, 0.4, -0.3], dtype=jnp.float64)
    batch = OperatorBatch(
        inputs={
            "forcing": FunctionSamples(values=forcing, axes=(axis,)),
            "g0": FunctionSamples(values=g0),
            "g1": FunctionSamples(values=g1),
        },
        queries={"query": FunctionSamples(values=None, axes=(axis,))},
        case_axes=("case",),
        case_shape=(3,),
    )

    sol = op_interp.complete_batch(batch)
    assert bool(sol.all_certified)
    assert float(jnp.max(sol.evidence.residual_norm)) < 1e-11
    u_grid = op_interp(batch)
    assert u_grid.shape == (3, n_grid)
    # Exact Dirichlet boundary condition at x=0 for every case!
    np.testing.assert_allclose(u_grid[:, 0], g0, rtol=0.0, atol=1e-12)
    # Exact unknown boundary value u(1) == z* for every case!
    np.testing.assert_allclose(u_grid[:, -1], sol.z[:, 0], rtol=0.0, atol=1e-12)

    # Differentiable w.r.t. FNO parameters (compare directional derivative vs central FD)
    params, state, fixed = partition_parameters(op_interp)

    def _scalar_obj(p: Any) -> Array:
        model = combine_parameters(p, state, fixed)
        return jnp.sum(model(batch) ** 2)

    grad_p = jax.grad(_scalar_obj)(params)
    leaves_p, treedef = jax.tree_util.tree_flatten(params)
    leaves_g = jax.tree_util.tree_leaves(grad_p)
    rng = np.random.default_rng(43)
    dir_leaves = [
        jnp.asarray(rng.normal(size=leaf.shape), dtype=jnp.float64) for leaf in leaves_p
    ]
    ad_directional = sum(
        float(jnp.sum(jnp.real(jnp.conj(g) * d)))
        for g, d in zip(leaves_g, dir_leaves, strict=True)
    )
    eps = 1e-6
    p_plus = jax.tree_util.tree_unflatten(
        treedef, [leaf + eps * d for leaf, d in zip(leaves_p, dir_leaves, strict=True)]
    )
    p_minus = jax.tree_util.tree_unflatten(
        treedef, [leaf - eps * d for leaf, d in zip(leaves_p, dir_leaves, strict=True)]
    )
    fd_directional = (float(_scalar_obj(p_plus)) - float(_scalar_obj(p_minus))) / (
        2.0 * eps
    )
    assert abs(ad_directional - fd_directional) < 1e-6 * max(1.0, abs(fd_directional))

    # Direct view mode (grid nodes == volume_coords with trapezoidal quadrature)
    trap_w = np.full((n_grid,), 1.0 / (n_grid - 1), dtype=np.float64)
    trap_w[0] *= 0.5
    trap_w[-1] *= 0.5
    prep_direct = _build_1d_mixed_prepared(
        shift=1.0,
        is_linear=True,
        vol_quad=VolumeQuadrature(x_grid[:, None], trap_w),
    )
    op_direct = BoundaryCompletedOperator(fno, prep_direct, extractor, query_mode="grid")
    sol_direct = op_direct.complete_batch(batch)
    assert bool(sol_direct.all_certified)
    u_direct = op_direct(batch)
    np.testing.assert_allclose(u_direct[:, 0], g0, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(u_direct[:, -1], sol_direct.z[:, 0], rtol=0.0, atol=1e-12)


def test_fno_2d_disk_grid_mode_with_quadrature_indices() -> None:
    """2D FNO on [-1, 1]^2 structured grid selecting interior disk nodes via indices."""
    nx = 9
    grid_1d = np.linspace(-1.0, 1.0, nx, dtype=np.float64)
    xx, yy = np.meshgrid(grid_1d, grid_1d, indexing="ij")
    flat_grid = np.stack([xx, yy], axis=-1).reshape((-1, 2))
    inside_mask = np.sum(flat_grid**2, axis=-1) < 0.92**2
    inside_indices = np.nonzero(inside_mask)[0].astype(np.int32)
    disk_coords = flat_grid[inside_indices]
    dx = grid_1d[1] - grid_1d[0]
    disk_weights = np.full((disk_coords.shape[0],), dx * dx, dtype=np.float64)

    kappa = 1.4
    max_mode = 1
    identity = EllipticGreenIdentity(2, shift=kappa * kappa)
    partition = BoundaryPartition(
        prescribed={"boundary": (TraceComponent("neumann", 1, "dn_u"),)},
        unknown_encoded={"boundary": (TraceComponent("dirichlet", 0, "u"),)},
        patch_order=("boundary",),
    )
    basis = ModifiedHelmholtzRadialBasis((0.0, 0.0), 1.0, kappa, max_order=max_mode)
    lift = HarmonicDiskLift(
        center=(0.0, 0.0), radius=1.0, max_mode=max_mode, gate_order=1
    )
    bnd_q, theta_bnd = _disk_boundary_quadrature(n_theta=20)
    prep = prepare_global_relation(
        GlobalRelationPlan(
            green_identity=identity,
            partition=partition,
            test_basis=basis,
            lift=lift,
            volume_quadrature=VolumeQuadrature(disk_coords, disk_weights),
            boundary_quadrature={"boundary": bnd_q},
            rule="root",
            is_linear=False,
        )
    )

    fno_2d = FNO(
        in_channels="scalar",
        out_channels="scalar",
        n_modes=(3, 3),
        width=6,
        depth=2,
        source_key="forcing",
        key=jr.key(45),
    )
    op = BoundaryCompletedOperator(
        fno_2d,
        prep,
        MappingBoundaryDataExtractor({"dn_u": "dn_u"}),
        nonlinear_term=lambda u, x: 0.2 * u * u * u,
        query_mode="grid",
        grid_quadrature_indices=inside_indices,
    )

    ax_x = OperatorAxis("x", jnp.asarray(grid_1d, dtype=jnp.float64))
    ax_y = OperatorAxis("y", jnp.asarray(grid_1d, dtype=jnp.float64))
    forcing = jr.normal(jr.key(46), (2, nx, nx), dtype=jnp.float64) * 0.2
    dn_u = _random_disk_neumann_data(theta_bnd, (2,), seed=47, scale=0.2)
    batch = OperatorBatch(
        inputs={
            "forcing": FunctionSamples(values=forcing, axes=(ax_x, ax_y)),
            "dn_u": FunctionSamples(values=dn_u),
        },
        queries={"query": FunctionSamples(values=None, axes=(ax_x, ax_y))},
        case_axes=("case",),
        case_shape=(2,),
    )
    sol = op.complete_batch(batch)
    assert bool(sol.all_certified)
    assert float(jnp.max(sol.evidence.residual_norm)) < 1e-11
    u_out = op(batch)
    assert u_out.shape == (2, nx, nx)

    # Out-of-bounds index check fails closed
    bad_idx = inside_indices.copy()
    bad_idx[0] = nx * nx + 5
    op_oob = BoundaryCompletedOperator(
        fno_2d,
        prep,
        MappingBoundaryDataExtractor({"dn_u": "dn_u"}),
        query_mode="grid",
        grid_quadrature_indices=bad_idx,
    )
    with pytest.raises(ValueError, match="out of bounds"):
        op_oob(batch)


# ---------------------------------------------------------------------------
# 4. SupportsPreparedOperatorContext Call-Count Audit + Spatial/Param AD vs FD
# ---------------------------------------------------------------------------


def test_prepared_context_runs_gr_once_per_batch_and_matches_fd_derivatives() -> None:
    max_mode = 1
    kappa = 1.3
    prep, _, theta_bnd = _build_disk_neumann_prepared(
        max_mode=max_mode,
        kappa=kappa,
        is_linear=False,
        n_r=8,
        n_theta_vol=16,
        n_theta_bnd=20,
    )
    n_bnd = theta_bnd.shape[0]
    branch_counter = _CallCounter()
    gr_extract_counter = _CallCounter()

    base = _make_deeponet(
        sensor_count=n_bnd,
        coord_dim=2,
        latent_size=4,
        branch_counter=branch_counter,
        seed=51,
    )

    def _counting_extract(b: OperatorBatch) -> Mapping[str, Any]:
        gr_extract_counter.record_python()
        vals = b.function_input("dn_u").values
        assert vals is not None
        return {"dn_u": jnp.asarray(vals, dtype=jnp.float64)}

    extractor = CallableBoundaryDataExtractor(
        _counting_extract,
        required_inputs=("dn_u",),
        identity="counting.dn_u",
    )
    op = BoundaryCompletedOperator(
        base,
        prep,
        extractor,
        nonlinear_term=lambda u, x: 0.2 * u * u * u,
        query_mode="point",
        solver_config=GlobalRelationSolverConfig(residual_tolerance=1e-12),
    )
    assert isinstance(op, SupportsPreparedOperatorContext)

    num_cases = 4
    num_collocation = 32
    dn_batch = _random_disk_neumann_data(theta_bnd, (num_cases,), seed=52, scale=0.2)
    q_pts = _disk_interior_points(num_collocation, seed=53)
    batch = OperatorBatch(
        inputs={"dn_u": FunctionSamples(values=dn_batch)},
        queries={"query": FunctionSamples(values=None, coordinates=q_pts)},
        case_axes=("case",),
        case_shape=(num_cases,),
    )
    disk_domain = phx.domain.HyperRectangle(
        jnp.asarray([-1.0, -1.0], dtype=jnp.float64),
        jnp.asarray([1.0, 1.0], dtype=jnp.float64),
        label="x",
    )

    term = phx.terms.DifferentialPhysicsInformedOperatorTerm(
        "u",
        batch,
        disk_domain,
        "x",
        lambda u: (
            -phx.operators.laplacian(u, var="x") + (kappa * kappa) * u + 0.2 * (u * u * u)
        ),
        loss="l2",
        squared=True,
        weight=1.0,
    )
    eval_key = jr.key(54)
    functions = {"u": disk_domain.Model("x")(op)}

    # Audit: inside DifferentialPhysicsInformedOperatorTerm with Q=32, B=4,
    # both branch encoding and Global Relation extraction run 1x per batch!
    branch_counter.reset()
    gr_extract_counter.reset()
    cached_loss = term.loss(functions, key=eval_key)
    jax.effects_barrier()
    assert gr_extract_counter.python_calls == 1
    assert branch_counter.python_calls == 1
    assert branch_counter.element_calls == num_cases

    # Compare prepared context vs uncached OperatorContextModel for values, grad, laplacian
    batch_key = jr.split(eval_key, 1)[0]
    branch_counter.reset()
    gr_extract_counter.reset()
    prepared_ctx = prepare_operator_context(op, batch, key=batch_key)
    test_pt = jnp.asarray([0.25, -0.35], dtype=jnp.float64)
    val_prep = prepared_ctx(test_pt)
    grad_prep = phx.operators.grad(
        prepared_ctx.domain_function(disk_domain, "x"), var="x"
    ).func(test_pt)
    lap_prep = phx.operators.laplacian(
        prepared_ctx.domain_function(disk_domain, "x"), var="x"
    ).func(test_pt)
    jax.effects_barrier()
    assert gr_extract_counter.python_calls == 1
    assert branch_counter.python_calls == 1

    uncached_ctx = OperatorContextModel(op, batch)
    val_unc = uncached_ctx(test_pt, key=batch_key)
    grad_unc = phx.operators.grad(
        uncached_ctx.domain_function(disk_domain, "x"), var="x"
    ).func(test_pt, key=batch_key)
    lap_unc = phx.operators.laplacian(
        uncached_ctx.domain_function(disk_domain, "x"), var="x"
    ).func(test_pt, key=batch_key)
    np.testing.assert_allclose(val_prep, val_unc, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(grad_prep, grad_unc, rtol=0.0, atol=1e-11)
    np.testing.assert_allclose(lap_prep, lap_unc, rtol=0.0, atol=1e-10)

    # Spatial grad & laplacian vs central finite differences
    h = 1e-5
    e0 = jnp.asarray([1.0, 0.0], dtype=jnp.float64)
    e1 = jnp.asarray([0.0, 1.0], dtype=jnp.float64)
    fd_dx = (prepared_ctx(test_pt + h * e0) - prepared_ctx(test_pt - h * e0)) / (2.0 * h)
    fd_dy = (prepared_ctx(test_pt + h * e1) - prepared_ctx(test_pt - h * e1)) / (2.0 * h)
    fd_grad = jnp.stack([fd_dx, fd_dy], axis=-1)
    h2 = 1e-4
    u0 = prepared_ctx(test_pt)
    fd_lap = (
        prepared_ctx(test_pt + h2 * e0)
        + prepared_ctx(test_pt - h2 * e0)
        + prepared_ctx(test_pt + h2 * e1)
        + prepared_ctx(test_pt - h2 * e1)
        - 4.0 * u0
    ) / (h2 * h2)
    np.testing.assert_allclose(grad_prep, fd_grad, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(lap_prep, fd_lap, rtol=1e-5, atol=1e-5)

    # Parameter gradients (eqx.filter_grad) flowing through BOTH z*(theta, d) IFT & v_theta
    params, state, fixed = partition_parameters(op)

    def _term_obj(p: Any) -> Array:
        cand = combine_parameters(p, state, fixed)
        return term.loss({"u": disk_domain.Model("x")(cand)}, key=eval_key)

    grad_p = jax.grad(_term_obj)(params)
    leaves_p, treedef = jax.tree_util.tree_flatten(params)
    leaves_g = jax.tree_util.tree_leaves(grad_p)
    rng = np.random.default_rng(55)
    dir_leaves = [
        jnp.asarray(rng.normal(size=leaf.shape), dtype=jnp.float64) for leaf in leaves_p
    ]
    ad_dir = sum(float(jnp.sum(g * d)) for g, d in zip(leaves_g, dir_leaves, strict=True))
    eps = 1e-6
    p_plus = jax.tree_util.tree_unflatten(
        treedef, [leaf + eps * d for leaf, d in zip(leaves_p, dir_leaves, strict=True)]
    )
    p_minus = jax.tree_util.tree_unflatten(
        treedef, [leaf - eps * d for leaf, d in zip(leaves_p, dir_leaves, strict=True)]
    )
    fd_dir = (float(_term_obj(p_plus)) - float(_term_obj(p_minus))) / (2.0 * eps)
    assert math.isfinite(float(cached_loss))
    assert abs(ad_dir - fd_dir) < 1e-6 * max(1.0, abs(fd_dir))


# ---------------------------------------------------------------------------
# 5. fixed_field() Parameter Isolation Audit
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_fixed_field_excludes_prepared_relation_and_grid_maps_from_parameters() -> None:
    prep, _, theta_bnd = _build_disk_neumann_prepared(
        max_mode=1, kappa=1.5, is_linear=True
    )
    n_bnd = theta_bnd.shape[0]
    base = _make_deeponet(sensor_count=n_bnd, coord_dim=2, latent_size=4, seed=61)
    op_point = BoundaryCompletedOperator(
        base, prep, MappingBoundaryDataExtractor({"dn_u": "dn_u"})
    )

    resolution = require_parameter_roles(op_point, context="boundary completed point op")
    non_base_roles = {
        role
        for path, role in zip(resolution.paths, resolution.roles, strict=True)
        if not path.startswith(".base_operator")
    }
    assert non_base_roles == {ArrayRole.FIXED}

    params, _, fixed = partition_parameters(op_point)
    base_params, _, _ = partition_parameters(base)
    assert len(jax.tree_util.tree_leaves(fixed.prepared_relation)) > 0
    assert len(jax.tree_util.tree_leaves(params)) == len(
        jax.tree_util.tree_leaves(base_params)
    )
    for op_leaf, base_leaf in zip(
        jax.tree_util.tree_leaves(params),
        jax.tree_util.tree_leaves(base_params),
        strict=True,
    ):
        np.testing.assert_array_equal(op_leaf, base_leaf)

    # Also verify grid_to_volume_weights and grid_quadrature_indices are FIXED
    fno = FNO(
        in_channels="scalar",
        out_channels="scalar",
        n_modes=(3,),
        width=6,
        depth=1,
        source_key="forcing",
        key=jr.key(62),
    )
    prep_1d = _build_1d_mixed_prepared(shift=1.0, is_linear=True)
    n_vol = prep_1d.volume_coords.shape[0]
    op_grid_w = BoundaryCompletedOperator(
        fno,
        prep_1d,
        MappingBoundaryDataExtractor({"left_0": "g0"}),
        query_mode="grid",
        grid_to_volume_weights=np.ones((n_vol, 12), dtype=np.float64) / 12.0,
    )
    res_grid = require_parameter_roles(op_grid_w, context="boundary completed grid op")
    non_base_grid_roles = {
        role
        for path, role in zip(res_grid.paths, res_grid.roles, strict=True)
        if not path.startswith(".base_operator")
    }
    assert non_base_grid_roles == {ArrayRole.FIXED}
    g_params, _, g_fixed = partition_parameters(op_grid_w)
    fno_params, _, _ = partition_parameters(fno)
    assert g_params.grid_to_volume_weights is None
    assert g_fixed.grid_to_volume_weights is not None
    assert len(jax.tree_util.tree_leaves(g_params)) == len(
        jax.tree_util.tree_leaves(fno_params)
    )


# ---------------------------------------------------------------------------
# 6. End-to-End Training Path 1: fit_operator + TrainedOperator Save/Load
# ---------------------------------------------------------------------------


def test_fit_operator_and_trained_operator_save_load_round_trip(tmp_path: Path) -> None:
    max_mode = 1
    kappa = 1.5
    prep, bnd_q, theta_bnd = _build_disk_neumann_prepared(
        max_mode=max_mode,
        kappa=kappa,
        is_linear=True,
        n_r=8,
        n_theta_vol=16,
        n_theta_bnd=20,
    )
    n_bnd = theta_bnd.shape[0]
    q_pts = _disk_interior_points(12, seed=71)

    # Manufactured analytical family on the unit disk:
    # u(x, y) = c0 + c1 x + c2 y + c3 (1 - r^2)^2
    rng = np.random.default_rng(72)
    n_cases = 6
    c = rng.normal(scale=0.4, size=(n_cases, 4))
    dn_vals = (
        c[:, 1:2] * np.cos(theta_bnd)[None, :] + c[:, 2:3] * np.sin(theta_bnd)[None, :]
    )
    qx = np.asarray(q_pts[:, 0])[None, :]
    qy = np.asarray(q_pts[:, 1])[None, :]
    r2 = qx * qx + qy * qy
    u_targets = c[:, 0:1] + c[:, 1:2] * qx + c[:, 2:3] * qy + c[:, 3:4] * (1.0 - r2) ** 2

    train_batch = OperatorBatch(
        inputs={
            "dn_u": FunctionSamples(
                values=jnp.asarray(dn_vals, dtype=jnp.float64),
                coordinates=bnd_q.coords,
            )
        },
        queries={"query": FunctionSamples(values=None, coordinates=q_pts)},
        case_axes=("case",),
        case_shape=(n_cases,),
    )
    target_batch = OperatorTargetBatch(
        {
            "u": OperatorFieldBatch(
                jnp.asarray(u_targets, dtype=jnp.float64),
                query_name="query",
                spec=OperatorOutputSpec("scalar"),
            )
        },
        case_axes=("case",),
        case_shape=(n_cases,),
    )
    dataset = OperatorDataset(train_batch, target_batch)

    task = OperatorTask(
        "fonet-disk-neumann",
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
    extractor = MappingBoundaryDataExtractor({"dn_u": "dn_u"})
    base = _make_deeponet(sensor_count=n_bnd, coord_dim=2, latent_size=4, seed=73)
    model = BoundaryCompletedOperator(base, prep, extractor, query_mode="point")

    result = fit_operator(
        model,
        dataset,
        task=task,
        training_evidence=OperatorTrainingEvidence(regime="task_specific"),
        output_ports={"output": target_port},
        port_mapping=phx.PortMapping(
            outputs=((target_port.port_id, target_port.port_id),)
        ),
        learning_rate=2e-2,
        epochs=6,
        batch_size=6,
        shuffle=False,
        seed=74,
        dtype_policy=OperatorDTypePolicy(
            parameter_dtype="float64",
            compute_dtype="float64",
            reduction_dtype="float64",
        ),
    )
    assert result.trained_operator is not None
    assert result.final_loss < result.initial_loss

    trained = result.trained_operator
    test_dn = _random_disk_neumann_data(theta_bnd, (3,), seed=75, scale=0.3)
    test_batch = OperatorBatch(
        inputs={"dn_u": FunctionSamples(values=test_dn, coordinates=bnd_q.coords)},
        queries={"query": FunctionSamples(values=None, coordinates=q_pts)},
        case_axes=("case",),
        case_shape=(3,),
    )
    orig_pred = trained.predict(test_batch).field("u").values

    # Portable saving fails closed cleanly; non-portable factory round-trip succeeds
    artifact_dir = tmp_path / "boundary_completed_trained"
    with pytest.raises(TypeError, match="architecture codec"):
        save_operator_artifact(tmp_path / "portable_attempt", trained, portable=True)
    save_operator_artifact(
        artifact_dir,
        trained,
        portable=False,
        execution_model_factory_id="test.boundary-completed-deeponet",
    )
    template = BoundaryCompletedOperator(
        _make_deeponet(sensor_count=n_bnd, coord_dim=2, latent_size=4, seed=999),
        prep,
        extractor,
        query_mode="point",
    )
    restored = load_trained_operator(artifact_dir, execution_model_like=template)
    restored_pred = restored.predict(test_batch).field("u").values
    np.testing.assert_allclose(restored_pred, orig_pred, rtol=0.0, atol=1e-13)

    # Verify restored execution model still certifies Global Relation on unseen cases
    assert isinstance(restored.execution_model, BoundaryCompletedOperator)
    sol_test = restored.execution_model.complete_batch(test_batch)
    assert bool(sol_test.all_certified)
    assert float(jnp.max(sol_test.evidence.residual_norm)) < 1e-11


# ---------------------------------------------------------------------------
# 7. End-to-End Training Path 2: FunctionalSolver + DiffPINO + GN / LM
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "optim_factory",
    [
        pytest.param(
            lambda: phx.optim.LevenbergMarquardt(initial_damping=1e-2),
            id="levenberg-marquardt",
        ),
        pytest.param(
            lambda: phx.optim.GaussNewton(
                line_search=phx.optim.ArmijoLineSearch(maximum_steps=4)
            ),
            id="gauss-newton",
        ),
    ],
)
def test_functional_solver_differential_pino_with_second_order_optim(
    optim_factory: Callable[[], Any],
) -> None:
    """End-to-end Wave 1A + 1B + 2D + 3 composition with FunctionalSolver + GN/LM."""
    # 1D (-d_x^2 + 1) u + 0.2 u^3 = 0 on [0, 1], u(0)=g0, u'(1)=g1 prescribed, u(1) completed
    prep = _build_1d_mixed_prepared(shift=1.0, is_linear=False)
    base = _make_deeponet(
        sensor_count=2,
        coord_dim=1,
        latent_size=4,
        source_key="bc",
        seed=81,
    )
    extractor = CallableBoundaryDataExtractor(
        lambda b: {
            "left_0": jnp.asarray(b.function_input("bc").values, dtype=jnp.float64)[
                ..., 0
            ],
            "right:d1_u": jnp.asarray(b.function_input("bc").values, dtype=jnp.float64)[
                ..., 1
            ],
        },
        required_inputs=("bc",),
        identity="1d.mixed.bc",
    )
    model = BoundaryCompletedOperator(
        base,
        prep,
        extractor,
        nonlinear_term=lambda u, x: 0.2 * u * u * u,
        query_mode="point",
        solver_config=GlobalRelationSolverConfig(residual_tolerance=1e-12),
    )

    colloc_x = jnp.linspace(0.05, 0.95, 10, dtype=jnp.float64)
    axis = OperatorAxis(
        "x", colloc_x, quadrature_weights=jnp.full((10,), 0.1, dtype=jnp.float64)
    )
    bc_train = jnp.asarray([[0.4, 0.2], [-0.3, 0.35], [0.25, -0.2]], dtype=jnp.float64)
    train_batch = OperatorBatch(
        inputs={"bc": FunctionSamples(values=bc_train)},
        queries={"query": FunctionSamples(values=None, axes=(axis,))},
        case_axes=("case",),
        case_shape=(3,),
    )
    domain = phx.domain.Interval1d(0.0, 1.0)
    term = phx.terms.DifferentialPhysicsInformedOperatorTerm(
        "u",
        train_batch,
        domain,
        "x",
        lambda u: -phx.operators.laplacian(u, var="x") + u + 0.2 * (u * u * u),
        loss="l2",
        squared=True,
        weight=1.0,
    )
    solver = FunctionalSolver(
        functions={"u": domain.Model("x")(model)},
        terms=(term,),
    )
    initial_loss = float(solver.loss(key=jr.key(82)))
    trained = solver.solve(
        num_iter=6,
        optim=optim_factory(),
        seed=83,
        jit=True,
        keep_best=True,
        log_every=0,
    )
    final_loss = float(trained.loss(key=jr.key(82)))
    assert math.isfinite(final_loss)
    assert final_loss < initial_loss

    trained_eval = trained.functions["u"].func
    assert isinstance(trained_eval, ConcatenatedModelEvaluator)
    trained_op = trained_eval.raw_model
    assert isinstance(trained_op, BoundaryCompletedOperator)
    # Check unseen test cases still satisfy exact BC u(0) == g0 and certified GR!
    bc_test = jnp.asarray([[0.5, -0.1], [-0.4, 0.25]], dtype=jnp.float64)
    eval_axis = OperatorAxis("x", jnp.linspace(0.0, 1.0, 11, dtype=jnp.float64))
    test_batch = OperatorBatch(
        inputs={"bc": FunctionSamples(values=bc_test)},
        queries={"query": FunctionSamples(values=None, axes=(eval_axis,))},
        case_axes=("case",),
        case_shape=(2,),
    )
    sol_test = trained_op.complete_batch(test_batch)
    assert bool(sol_test.all_certified)
    assert float(jnp.max(sol_test.evidence.residual_norm)) < 1e-11
    u_test = trained_op(test_batch)
    np.testing.assert_allclose(u_test[:, 0], bc_test[:, 0], rtol=0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 8. Sequential Implicit-Stage Rollout via OperatorRolloutRoute
# ---------------------------------------------------------------------------


def test_implicit_stage_operator_rollout_route_preserves_boundary_and_gr() -> None:
    """Backward-Euler heat-equation rollout via prepare_stage_global_relation + FNO."""
    dt = 0.25
    n_grid = 17
    x_grid = np.linspace(0.0, 1.0, n_grid, dtype=np.float64)
    trap_w = np.full((n_grid,), 1.0 / (n_grid - 1), dtype=np.float64)
    trap_w[0] *= 0.5
    trap_w[-1] *= 0.5
    vol_q = VolumeQuadrature(x_grid[:, None], trap_w)

    lift = EndpointHermiteLift(
        0.0,
        1.0,
        order=2,
        left_order=1,
        right_order=1,
        unknown_jets=(("right", 0),),
    )
    spatial_id = OrderR1DGreenIdentity((0.0, 0.0, -1.0), shift=0.0)
    partition = BoundaryPartition(
        prescribed={
            "left": (TraceComponent("dirichlet", 0, "u"),),
            "right": (TraceComponent("derivative", 1, "d1_u"),),
        },
        unknown_encoded={"right": (TraceComponent("dirichlet", 0, "u"),)},
        unknown_auxiliary={"left": (TraceComponent("derivative", 1, "d1_u"),)},
        patch_order=("left", "right"),
    )
    bnd_q = {
        "left": BoundaryPatchQuadrature(
            np.asarray([[0.0]], dtype=np.float64),
            np.asarray([[-1.0]], dtype=np.float64),
            np.asarray([1.0], dtype=np.float64),
            aux_bases={"d1_u": np.ones((1, 1), dtype=np.float64)},
        ),
        "right": BoundaryPatchQuadrature(
            np.asarray([[1.0]], dtype=np.float64),
            np.asarray([[1.0]], dtype=np.float64),
            np.asarray([1.0], dtype=np.float64),
        ),
    }
    prep_stage = prepare_stage_global_relation(
        spatial_id,
        partition,
        lambda total_shift: DispersionExponentialTestBasis(
            (0.0, 1.0), (0.0, 0.0, -1.0), shift=total_shift
        ),
        lift,
        vol_q,
        bnd_q,
        dt=dt,
        theta_shift=1.0,
        rule="root",
        is_linear=True,
    )

    g0_val = 0.75
    g1_val = -0.2

    def _stage_extract(b: OperatorBatch) -> Mapping[str, Any]:
        u_prev = jnp.asarray(b.function_input("u_prev").values, dtype=jnp.float64)
        lead = b.case_shape
        return {
            "u_prev": u_prev,
            "left_0": jnp.full(lead, g0_val, dtype=jnp.float64),
            "right:d1_u": jnp.full(lead, g1_val, dtype=jnp.float64),
        }

    extractor = CallableBoundaryDataExtractor(
        _stage_extract,
        required_inputs=("u_prev",),
        identity="heat.stage.rollout",
    )
    fno = FNO(
        in_channels="scalar",
        out_channels="scalar",
        n_modes=(4,),
        width=6,
        depth=1,
        source_key="u_prev",
        key=jr.key(91),
    )
    op = BoundaryCompletedOperator(
        fno,
        prep_stage,
        extractor,
        nonlinear_term=lambda u, coords, bd: -bd["u_prev"] / dt,
        case_conditioned_nonlinear=True,
        query_mode="grid",
    )

    task = OperatorTask(
        "heat-stage-rollout",
        dimension_basis=("length",),
        fields=(
            OperatorFieldSpec(
                "u",
                role="both",
                source_name="u_prev",
                query_name="query",
                channels="scalar",
                dimension=phx.units.DIMENSIONLESS,
            ),
        ),
        queries=(
            OperatorQuerySpec(
                "query",
                geometry_kind="tensor_grid",
                coordinate_components=("x",),
                coordinate_dimensions=(phx.units.LENGTH,),
            ),
        ),
        problem=OperatorProblemSpec(
            source_query_relation="coincident",
            query_is_fixed=False,
            rollout_steps=4,
        ),
    )
    u_port = task.field_by_name["u"].value_port()
    trained = TrainedOperator(
        op,
        task,
        training_evidence=OperatorTrainingEvidence(regime="task_specific"),
        output_ports={"output": u_port},
        port_mapping=phx.PortMapping(outputs=((u_port.port_id, u_port.port_id),)),
        dtype_policy=OperatorDTypePolicy(
            parameter_dtype="float64",
            compute_dtype="float64",
            reduction_dtype="float64",
        ),
    )

    axis = OperatorAxis("x", jnp.asarray(x_grid, dtype=jnp.float64))
    u0 = jnp.stack(
        [
            jnp.asarray(g0_val + 0.3 * np.sin(math.pi * x_grid), dtype=jnp.float64),
            jnp.asarray(g0_val - 0.2 * x_grid + 0.1 * x_grid**2, dtype=jnp.float64),
        ],
        axis=0,
    )
    initial_batch = OperatorBatch(
        inputs={"u_prev": FunctionSamples(values=u0, axes=(axis,))},
        queries={"query": FunctionSamples(values=None, axes=(axis,))},
        case_axes=("case",),
        case_shape=(2,),
    )
    route = OperatorRolloutRoute("u_prev", "output", "u")
    rollout = autoregressive_operator_rollout(trained, initial_batch, 3, route)

    assert len(rollout.predictions) == 3
    assert rollout.next_step == 3
    for pred in rollout.predictions:
        vals = pred.field("u").values
        assert vals.shape == (2, n_grid)
        assert bool(jnp.all(jnp.isfinite(vals)))
        # Exact Dirichlet BC u(0) == g0_val preserved at every rollout step!
        np.testing.assert_allclose(
            vals[:, 0], jnp.full((2,), g0_val, dtype=jnp.float64), rtol=0.0, atol=1e-12
        )
    # Final batch state matches last prediction and satisfies certified stage GR!
    final_sol = op.complete_batch(rollout.final_batch)
    assert bool(final_sol.all_certified)
    assert float(jnp.max(final_sol.evidence.residual_norm)) < 1e-11


@final
class _StrictLinearGridOperator(AbstractOperatorModel):
    """Strict-JAX rank-promotion-free structured-grid operator for grid-mode tests."""

    scale: Array
    in_size: Literal["scalar"] = eqx.field(static=True)
    out_size: Literal["scalar"] = eqx.field(static=True)

    def __init__(self, scale: float = 0.5) -> None:
        self.scale = jnp.asarray(scale, dtype=jnp.float64)
        self.in_size = "scalar"
        self.out_size = "scalar"

    def __call_operator_batch__(
        self,
        batch: OperatorBatch,
        /,
        *,
        key: EvalKey = None,
    ) -> Array:
        del key
        values = batch.function_input("forcing").values
        assert values is not None
        return self.scale * jnp.asarray(values, dtype=jnp.float64)

    def __call__(self, x: Any, /, *, key: EvalKey = None) -> Array:
        if not isinstance(x, OperatorBatch):
            raise TypeError("_StrictLinearGridOperator requires an OperatorBatch.")
        return self.__call_operator_batch__(x, key=key)


@pytest.mark.strict_jax
def test_strict_jax_grid_mode_all_mapping_paths_and_query_mask() -> None:
    """Verify grid-mode direct, indexed, weighted, and masked paths under strict_jax."""
    n_grid = 13
    x_grid = np.linspace(0.0, 1.0, n_grid, dtype=np.float64)
    trap_w = np.full((n_grid,), 1.0 / (n_grid - 1), dtype=np.float64)
    trap_w[0] *= 0.5
    trap_w[-1] *= 0.5
    prep_direct = _build_1d_mixed_prepared(
        shift=1.0,
        is_linear=True,
        vol_quad=VolumeQuadrature(x_grid[:, None], trap_w),
    )
    prep_gl = _build_1d_mixed_prepared(shift=1.0, is_linear=True)
    w_interp = _linear_interp_matrix_1d(x_grid, np.asarray(prep_gl.volume_coords[:, 0]))

    base_grid = _StrictLinearGridOperator(scale=0.35)
    extractor = MappingBoundaryDataExtractor({"left_0": "g0", "right:d1_u": "g1"})
    op_direct = BoundaryCompletedOperator(
        base_grid, prep_direct, extractor, query_mode="grid"
    )
    op_weights = BoundaryCompletedOperator(
        base_grid,
        prep_gl,
        extractor,
        query_mode="grid",
        grid_to_volume_weights=w_interp,
    )
    op_indices = BoundaryCompletedOperator(
        base_grid,
        prep_direct,
        extractor,
        query_mode="grid",
        grid_quadrature_indices=np.arange(n_grid, dtype=np.int32),
    )

    axis = OperatorAxis("x", jnp.asarray(x_grid, dtype=jnp.float64))
    mask = jnp.ones((n_grid,), dtype=jnp.bool_).at[5].set(False)
    forcing = jnp.broadcast_to(
        jnp.asarray(np.sin(math.pi * x_grid), dtype=jnp.float64)[None, :], (2, n_grid)
    )
    g0 = jnp.asarray([0.25, -0.4], dtype=jnp.float64)
    g1 = jnp.asarray([0.1, 0.3], dtype=jnp.float64)
    batch = OperatorBatch(
        inputs={
            "forcing": FunctionSamples(values=forcing, axes=(axis,)),
            "g0": FunctionSamples(values=g0),
            "g1": FunctionSamples(values=g1),
        },
        queries={"query": FunctionSamples(values=None, axes=(axis,), mask=mask)},
        case_axes=("case",),
        case_shape=(2,),
    )

    u_direct = op_direct(batch)
    u_indices = op_indices(batch)
    u_weights = op_weights(batch)
    np.testing.assert_allclose(u_direct, u_indices, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(u_direct[:, 0], g0, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(u_weights[:, 0], g0, rtol=0.0, atol=1e-12)
    # Masked site is zeroed cleanly under strict_jax
    np.testing.assert_array_equal(u_direct[:, 5], jnp.zeros((2,), dtype=jnp.float64))
    np.testing.assert_array_equal(u_weights[:, 5], jnp.zeros((2,), dtype=jnp.float64))


@pytest.mark.strict_jax
def test_uncertified_global_relation_fails_closed_eager_and_masks_nan_under_jit() -> None:
    prep, _, theta_bnd = _build_disk_neumann_prepared(
        max_mode=1,
        kappa=1.5,
        is_linear=False,
        n_r=8,
        n_theta_vol=16,
        n_theta_bnd=20,
    )
    n_bnd = theta_bnd.shape[0]
    base = _make_deeponet(
        sensor_count=n_bnd, coord_dim=2, latent_size=4, use_bias=False, seed=101
    )
    extractor = MappingBoundaryDataExtractor({"dn_u": "dn_u"})
    # Force an unconverged nonlinear solve (1 Newton step with 1e-15 tolerance)
    unconverged_cfg = GlobalRelationSolverConfig(
        max_iterations=1,
        residual_tolerance=1e-15,
        step_tolerance=0.0,
    )
    op = BoundaryCompletedOperator(
        base,
        prep,
        extractor,
        nonlinear_term=lambda u, x: 5.0 * u * u * u,
        query_mode="point",
        solver_config=unconverged_cfg,
    )

    dn_batch = _random_disk_neumann_data(theta_bnd, (3,), seed=102, scale=1.5)
    q_pts = _disk_interior_points(6, seed=103)
    batch = OperatorBatch(
        inputs={"dn_u": FunctionSamples(values=dn_batch)},
        queries={"query": FunctionSamples(values=None, coordinates=q_pts)},
        case_axes=("case",),
        case_shape=(3,),
    )

    # 1. complete_batch remains unmasked for full diagnostic inspection
    sol = op.complete_batch(batch)
    assert not bool(sol.all_certified)
    assert not bool(jnp.all(sol.evidence.converged))
    assert bool(jnp.all(jnp.isfinite(sol.z)))

    # 2. Eager forward evaluation and prepare_point_context raise RuntimeError
    with pytest.raises(RuntimeError, match="complete_batch"):
        op(batch)
    with pytest.raises(RuntimeError, match="complete_batch"):
        op.prepare_point_context(
            batch, query_name="query", field_name="output", key=jr.key(0)
        )

    # 3. JIT forward evaluation and prepared context mask uncertified cases to NaN
    @eqx.filter_jit
    def eval_jit(model: BoundaryCompletedOperator, b: OperatorBatch) -> Array:
        return model(b)

    @eqx.filter_jit
    def eval_prepared_jit(
        model: BoundaryCompletedOperator, b: OperatorBatch, pts: Array
    ) -> Array:
        ctx = prepare_operator_context(model, b, key=jr.key(0))
        return ctx(pts)

    u_jit = eval_jit(op, batch)
    u_prep_jit = eval_prepared_jit(op, batch, q_pts)
    uncert_cases = ~sol.evidence.converged
    assert bool(jnp.any(uncert_cases))
    for idx in range(3):
        if bool(uncert_cases[idx]):
            assert bool(jnp.all(jnp.isnan(u_jit[idx])))
            assert bool(jnp.all(jnp.isnan(u_prep_jit[idx])))

    # 4. Grid-mode uncertified completion also fails closed eager and masks NaN under JIT
    n_grid = 13
    x_grid = np.linspace(0.0, 1.0, n_grid, dtype=np.float64)
    trap_w = np.full((n_grid,), 1.0 / (n_grid - 1), dtype=np.float64)
    trap_w[0] *= 0.5
    trap_w[-1] *= 0.5
    prep_1d = _build_1d_mixed_prepared(
        shift=1.0,
        is_linear=False,
        vol_quad=VolumeQuadrature(x_grid[:, None], trap_w),
    )
    grid_op = BoundaryCompletedOperator(
        _StrictLinearGridOperator(scale=0.3),
        prep_1d,
        MappingBoundaryDataExtractor({"left_0": "g0", "right:d1_u": "g1"}),
        nonlinear_term=lambda u, x: 5.0 * u * u * u,
        query_mode="grid",
        solver_config=unconverged_cfg,
    )
    axis = OperatorAxis("x", jnp.asarray(x_grid, dtype=jnp.float64))
    grid_batch = OperatorBatch(
        inputs={
            "forcing": FunctionSamples(
                values=jnp.ones((2, n_grid), dtype=jnp.float64), axes=(axis,)
            ),
            "g0": FunctionSamples(values=jnp.asarray([1.5, -1.8], dtype=jnp.float64)),
            "g1": FunctionSamples(values=jnp.asarray([1.2, -1.4], dtype=jnp.float64)),
        },
        queries={"query": FunctionSamples(values=None, axes=(axis,))},
        case_axes=("case",),
        case_shape=(2,),
    )
    grid_sol = grid_op.complete_batch(grid_batch)
    assert not bool(grid_sol.all_certified)
    with pytest.raises(RuntimeError, match="complete_batch"):
        grid_op(grid_batch)
    u_grid_jit = eval_jit(grid_op, grid_batch)
    for idx in range(2):
        if not bool(grid_sol.evidence.converged[idx]):
            assert bool(jnp.all(jnp.isnan(u_grid_jit[idx])))


@pytest.mark.parametrize(
    "batch_execution",
    ["vmap", "pooled"],
    ids=["vmap", "pooled"],
)
def test_callable_extractor_shared_keys_prevents_shape_coincidence_slicing(
    batch_execution: Literal["vmap", "pooled"],
) -> None:
    prep, _, theta_bnd = _build_disk_neumann_prepared(
        max_mode=1,
        kappa=1.3,
        is_linear=False,
        n_r=8,
        n_theta_vol=16,
        n_theta_bnd=20,
    )
    n_bnd = theta_bnd.shape[0]
    base = _make_deeponet(
        sensor_count=n_bnd, coord_dim=2, latent_size=4, use_bias=False, seed=111
    )
    # Batch size is 4 AND shared_weights has shape (4,) — exact leading-dim coincidence!
    batch_size = 4
    shared_weights = jnp.asarray([0.1, 0.05, 0.02, 0.01], dtype=jnp.float64)

    def _extract_with_shared(b: OperatorBatch) -> Mapping[str, Any]:
        dn = b.function_input("dn_u").values
        assert dn is not None
        return {
            "dn_u": jnp.asarray(dn, dtype=jnp.float64),
            "shared_weights": shared_weights,
        }

    ext_shared = CallableBoundaryDataExtractor(
        _extract_with_shared,
        required_inputs=("dn_u",),
        shared_keys=("shared_weights",),
        identity="shared.weights.extractor",
    )
    ext_unshared = CallableBoundaryDataExtractor(
        _extract_with_shared,
        required_inputs=("dn_u",),
        identity="shared.weights.extractor",
    )
    assert ext_shared.shared_keys == ("shared_weights",)
    assert ext_shared.extractor_id != ext_unshared.extractor_id

    def _nl_with_shared(u: Array, coords: Array, case_data: Mapping[str, Any]) -> Array:
        w = case_data["shared_weights"]
        # Requires full 4-element vector w (would fail if sliced to scalar along batch_size=4!)
        r2 = coords[:, 0] ** 2 + coords[:, 1] ** 2
        coeff = w[0] + w[1] * r2 + w[2] * coords[:, 0] + w[3] * coords[:, 1]
        return coeff * (u * u * u)

    op = BoundaryCompletedOperator(
        base,
        prep,
        ext_shared,
        nonlinear_term=_nl_with_shared,
        case_conditioned_nonlinear=True,
        query_mode="point",
        batch_execution=batch_execution,
        solver_config=GlobalRelationSolverConfig(residual_tolerance=1e-12),
    )

    dn_batch = _random_disk_neumann_data(theta_bnd, (batch_size,), seed=112, scale=0.2)
    shared_pts = _disk_interior_points(6, seed=113)
    per_case_pts = jnp.stack(
        [_disk_interior_points(5, seed=120 + i) for i in range(batch_size)], axis=0
    )

    batch_shared_coords = OperatorBatch(
        inputs={"dn_u": FunctionSamples(values=dn_batch)},
        queries={"query": FunctionSamples(values=None, coordinates=shared_pts)},
        case_axes=("case",),
        case_shape=(batch_size,),
    )
    batch_per_case_coords = OperatorBatch(
        inputs={"dn_u": FunctionSamples(values=dn_batch)},
        queries={"query": FunctionSamples(values=None, coordinates=per_case_pts)},
        case_axes=("case",),
        case_shape=(batch_size,),
    )

    u_shared = op(batch_shared_coords)
    u_per_case = op(batch_per_case_coords)
    assert u_shared.shape == (batch_size, 6)
    assert u_per_case.shape == (batch_size, 5)

    for i in range(batch_size):
        single_shared = OperatorBatch(
            inputs={"dn_u": FunctionSamples(values=dn_batch[i])},
            queries={"query": FunctionSamples(values=None, coordinates=shared_pts)},
        )
        single_per_case = OperatorBatch(
            inputs={"dn_u": FunctionSamples(values=dn_batch[i])},
            queries={"query": FunctionSamples(values=None, coordinates=per_case_pts[i])},
        )
        np.testing.assert_allclose(u_shared[i], op(single_shared), rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(
            u_per_case[i], op(single_per_case), rtol=0.0, atol=1e-12
        )


def test_callable_extractor_missing_shared_key_fails_closed() -> None:
    batch = OperatorBatch(
        inputs={"dn_u": FunctionSamples(values=jnp.ones((2, 4), dtype=jnp.float64))},
        queries={
            "query": FunctionSamples(values=None, coordinates=_disk_interior_points(4))
        },
        case_axes=("case",),
        case_shape=(2,),
    )
    extractor = CallableBoundaryDataExtractor(
        lambda b: {
            "dn_u": jnp.asarray(b.function_input("dn_u").values, dtype=jnp.float64)
        },
        required_inputs=("dn_u",),
        shared_keys=("missing_key",),
        identity="missing.shared.key",
    )
    with pytest.raises(KeyError, match="missing_key"):
        extractor.extract(batch)


@pytest.mark.parametrize(
    "batch_execution",
    ["vmap", "pooled"],
    ids=["vmap", "pooled"],
)
def test_shared_keys_avoids_broadcasting_shared_leaves_and_handles_mixed_nested_fallback(
    batch_execution: Literal["vmap", "pooled"],
) -> None:
    prep, _, theta_bnd = _build_disk_neumann_prepared(
        max_mode=1,
        kappa=1.3,
        is_linear=False,
        n_r=8,
        n_theta_vol=16,
        n_theta_bnd=20,
    )
    n_bnd = theta_bnd.shape[0]
    base = _make_deeponet(
        sensor_count=n_bnd, coord_dim=2, latent_size=4, use_bias=False, seed=131
    )
    batch_size = 4
    # Leading dim matches batch_size=4, trailing dim=17 makes any (4, 4, 17) broadcast unmistakable.
    shared_table = jnp.linspace(0.01, 0.08, batch_size * 17, dtype=jnp.float64).reshape(
        (batch_size, 17)
    )
    dn_batch = _random_disk_neumann_data(theta_bnd, (batch_size,), seed=132, scale=0.2)
    q_pts = _disk_interior_points(5, seed=133)

    def _extract_zero_copy(b: OperatorBatch) -> Mapping[str, Any]:
        dn = b.function_input("dn_u").values
        assert dn is not None
        return {
            "dn_u": jnp.asarray(dn, dtype=jnp.float64),
            "shared_table": shared_table,
            "scalar_gain": 0.5,
        }

    ext_zero_copy = CallableBoundaryDataExtractor(
        _extract_zero_copy,
        required_inputs=("dn_u",),
        shared_keys=("shared_table",),
        identity="shared.table.zero.copy",
    )

    def _nl_table(u: Array, coords: Array, case_data: Mapping[str, Any]) -> Array:
        del coords
        tbl = case_data["shared_table"]
        assert tbl.shape == (batch_size, 17)
        coeff = case_data["scalar_gain"] * jnp.mean(tbl)
        return coeff * (u * u * u)

    op = BoundaryCompletedOperator(
        base,
        prep,
        ext_zero_copy,
        nonlinear_term=_nl_table,
        case_conditioned_nonlinear=True,
        query_mode="point",
        batch_execution=batch_execution,
        solver_config=GlobalRelationSolverConfig(residual_tolerance=1e-12),
    )
    batch = OperatorBatch(
        inputs={"dn_u": FunctionSamples(values=dn_batch)},
        queries={"query": FunctionSamples(values=None, coordinates=q_pts)},
        case_axes=("case",),
        case_shape=(batch_size,),
    )

    # Trace complete_batch with shared_table as a dynamic tracer and confirm it is
    # never broadcast/duplicated to shape (batch_size, batch_size, 17).
    def _trace_complete(tbl: Array) -> Any:
        ext_traced = CallableBoundaryDataExtractor(
            lambda b: {
                "dn_u": jnp.asarray(b.function_input("dn_u").values, dtype=jnp.float64),
                "shared_table": tbl,
                "scalar_gain": 0.5,
            },
            required_inputs=("dn_u",),
            shared_keys=("shared_table",),
            identity="shared.table.zero.copy.traced",
        )
        op_traced = BoundaryCompletedOperator(
            base,
            prep,
            ext_traced,
            nonlinear_term=_nl_table,
            case_conditioned_nonlinear=True,
            query_mode="point",
            batch_execution=batch_execution,
            solver_config=GlobalRelationSolverConfig(residual_tolerance=1e-12),
        )
        return op_traced.complete_batch(batch).z

    closed = jax.make_jaxpr(_trace_complete)(shared_table)
    emitted_shapes: set[tuple[int, ...]] = set()
    for eqn in closed.jaxpr.eqns:
        for var in eqn.outvars:
            if isinstance(var.aval, jax.core.ShapedArray):
                emitted_shapes.add(tuple(var.aval.shape))
    assert (batch_size, batch_size, 17) not in emitted_shapes

    u_batched = op(batch)
    assert u_batched.shape == (batch_size, 5)
    for i in range(batch_size):
        single = OperatorBatch(
            inputs={"dn_u": FunctionSamples(values=dn_batch[i])},
            queries={"query": FunctionSamples(values=None, coordinates=q_pts)},
        )
        np.testing.assert_allclose(u_batched[i], op(single), rtol=0.0, atol=1e-12)

    # Mixed nested non-shared key (both per-case and shared leaves) falls back cleanly
    case_scales = jnp.asarray([0.5, 0.75, 1.0, 1.25], dtype=jnp.float64)
    const_vec = jnp.asarray([0.2, 0.3, 0.5], dtype=jnp.float64)

    def _extract_mixed(b: OperatorBatch) -> Mapping[str, Any]:
        dn = b.function_input("dn_u").values
        assert dn is not None
        dn_arr = jnp.asarray(dn, dtype=jnp.float64)
        per_case_val = case_scales if b.case_shape else case_scales[0]
        return {
            "dn_u": dn_arr,
            "shared_table": shared_table,
            "mixed": {"per_case": per_case_val, "const": const_vec},
        }

    ext_mixed = CallableBoundaryDataExtractor(
        _extract_mixed,
        required_inputs=("dn_u",),
        shared_keys=("shared_table",),
        identity="shared.table.mixed.nested",
    )

    def _nl_mixed(u: Array, coords: Array, case_data: Mapping[str, Any]) -> Array:
        del coords
        tbl = case_data["shared_table"]
        assert tbl.shape == (batch_size, 17)
        mixed = case_data["mixed"]
        coeff = mixed["per_case"] * jnp.sum(mixed["const"]) * jnp.mean(tbl)
        return coeff * (u * u * u)

    op_mixed = BoundaryCompletedOperator(
        base,
        prep,
        ext_mixed,
        nonlinear_term=_nl_mixed,
        case_conditioned_nonlinear=True,
        query_mode="point",
        batch_execution=batch_execution,
        solver_config=GlobalRelationSolverConfig(residual_tolerance=1e-12),
    )
    sol_mixed = op_mixed.complete_batch(batch)
    assert bool(sol_mixed.all_certified)
    u_mixed = op_mixed(batch)
    assert u_mixed.shape == (batch_size, 5)
    single_0 = OperatorBatch(
        inputs={"dn_u": FunctionSamples(values=dn_batch[0])},
        queries={"query": FunctionSamples(values=None, coordinates=q_pts)},
    )
    np.testing.assert_allclose(u_mixed[0], op_mixed(single_0), rtol=0.0, atol=1e-12)
