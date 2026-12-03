#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import get_args

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array

from phydrax._dtype_names import canonical_dtype, join_precision_dtype
from phydrax._model import artifact_value, artifact_value_id
from phydrax._trainable import (
    ArrayRole,
    NonTrainableState,
    ParameterOwner,
    require_parameter_roles,
    resolve_array_roles,
)
from phydrax.graph import (
    AbstractEdgeTransport,
    CirculantOrthogonalTransport,
    ContinuousConnectionHead,
    ContinuousConnectionTransport,
    DelayEdgeTransport,
    DenseOrthogonalTransport,
    DiagonalEdgeTransport,
    EdgeTransportContext,
    EdgeTransportKind,
    FixedMatrixEdgeTransport,
    GeneralRestrictionTransport,
    IdentityEdgeTransport,
    LowRankCayleyTransport,
    project_to_circulant_orthogonal,
    TransportOrthogonalityEvidence,
)
from phydrax.nn.parameters import OrthogonalParameterization, OrthogonalTransform
from phydrax.typing import validate


def _hermitian_inner(left: Array, right: Array, /) -> Array:
    common = canonical_dtype(join_precision_dtype(left.dtype, right.dtype))
    return jnp.sum(jnp.conj(left.astype(common)) * right.astype(common))


def _assert_adjoint_duality(
    transport: AbstractEdgeTransport,
    x: Array,
    y: Array,
    /,
    *,
    context: EdgeTransportContext | None = None,
    atol: float = 1e-12,
) -> None:
    px = transport.apply(x, context=context)
    phy = transport.apply_adjoint(y, context=context)
    lhs = _hermitian_inner(px, y)
    rhs = _hermitian_inner(x, phy)
    assert jnp.allclose(lhs, rhs, atol=atol, rtol=atol)


def _sample_unitary_blocks(key: Array, num_edges: int, dim: int) -> Array:
    raw = jr.normal(key, (num_edges, dim, dim), dtype=jnp.float64)
    q, r = jnp.linalg.qr(raw)
    diag = jnp.diagonal(r, axis1=-2, axis2=-1)
    signs = jnp.where(
        diag < jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(-1.0, dtype=jnp.float64),
        jnp.asarray(1.0, dtype=jnp.float64),
    )
    return q * signs[:, None, :]


@pytest.mark.strict_jax
def test_identity_transport_preserves_payloads_and_modal_paths() -> None:
    transport = IdentityEdgeTransport()
    assert transport.num_edges is None
    assert transport.source_fiber_dim is None
    assert transport.target_fiber_dim is None
    assert transport.is_unitary is True
    assert transport.is_inductive is True
    assert transport.supports_modal_fast_path is True

    key = jr.key(0)
    k1, k2 = jr.split(key)
    x_2d = jr.normal(k1, (5, 6), dtype=jnp.float64)
    x_3d = jr.normal(k2, (5, 6, 3), dtype=jnp.float64)
    x_complex = jax.lax.complex(x_2d, -x_2d)

    for payload in (x_2d, x_3d, x_complex):
        assert jnp.array_equal(transport.apply(payload), payload)
        assert jnp.array_equal(transport.apply_adjoint(payload), payload)
        assert jnp.array_equal(transport.apply_source_restriction(payload), payload)
        assert jnp.array_equal(transport.apply_target_restriction(payload), payload)

    modal = jnp.fft.rfft(x_3d, axis=1)
    assert jnp.array_equal(transport.apply_modal(modal), modal)
    assert jnp.array_equal(transport.apply_modal_adjoint(modal), modal)

    dense = transport.as_dense_blocks(num_edges=4, fiber_dim=3)
    expected = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float64)[None, :, :], (4, 3, 3))
    assert jnp.allclose(dense, expected, atol=1e-15, rtol=0.0)

    evidence = transport.orthogonality_evidence(num_edges=4, fiber_dim=3)
    validate(evidence)
    assert bool(evidence.valid) is True
    assert float(evidence.max_orthogonality_defect) == 0.0
    assert float(evidence.min_determinant) == 1.0
    assert float(evidence.max_determinant) == 1.0


@pytest.mark.strict_jax
@pytest.mark.parametrize("fiber_dim", [3, 4, 11, 12, 32], ids=lambda d: f"d={d}")
def test_delay_transport_fft_matches_dense_and_preserves_orthogonality(
    fiber_dim: int,
) -> None:
    key = jr.key(100 + fiber_dim)
    k_lag, k_x, k_y, k_xi, k_yi = jr.split(key, 5)
    num_edges = 6
    lags = jr.uniform(k_lag, (num_edges,), minval=-1.5, maxval=1.5, dtype=jnp.float64)
    transport = DelayEdgeTransport(lags, period=2.5)
    assert transport.is_unitary is True
    assert transport.is_inductive is False
    assert transport.supports_modal_fast_path is True
    assert transport.source_fiber_dim is None

    x_2d = jr.normal(k_x, (num_edges, fiber_dim), dtype=jnp.float64)
    y_2d = jr.normal(k_y, (num_edges, fiber_dim), dtype=jnp.float64)
    x_3d = jr.normal(k_xi, (num_edges, fiber_dim, 4), dtype=jnp.float64)
    y_3d = jr.normal(k_yi, (num_edges, fiber_dim, 4), dtype=jnp.float64)
    x_c = jax.lax.complex(x_2d, y_2d)
    y_c = jax.lax.complex(y_2d, -x_2d)

    dense = transport.as_dense_blocks(fiber_dim=fiber_dim)
    assert dense.shape == (num_edges, fiber_dim, fiber_dim)

    # Matrix-free FFT vs dense matrix multiplication parity.
    out_2d = transport.apply(x_2d)
    dense_out_2d = jnp.matmul(dense, x_2d[..., None])[..., 0]
    assert jnp.allclose(out_2d, dense_out_2d, atol=1e-12, rtol=1e-12)

    out_3d = transport.apply(x_3d)
    dense_out_3d = jnp.matmul(dense, x_3d)
    assert jnp.allclose(out_3d, dense_out_3d, atol=1e-12, rtol=1e-12)

    out_c = transport.apply(x_c)
    dense_out_c = jax.lax.complex(
        jnp.matmul(dense, x_c.real[..., None])[..., 0],
        jnp.matmul(dense, x_c.imag[..., None])[..., 0],
    )
    assert jnp.allclose(out_c, dense_out_c, atol=1e-12, rtol=1e-12)

    # Modal fast-path parity and modal adjoint duality.
    modal_x = jnp.fft.rfft(x_3d, axis=1)
    modal_y = jnp.fft.rfft(y_3d, axis=1)
    modal_out = transport.apply_modal(modal_x, fiber_dim=fiber_dim)
    assert jnp.allclose(
        jnp.fft.irfft(modal_out, n=fiber_dim, axis=1),
        out_3d,
        atol=1e-12,
        rtol=1e-12,
    )
    assert jnp.allclose(
        _hermitian_inner(modal_out, modal_y),
        _hermitian_inner(
            modal_x, transport.apply_modal_adjoint(modal_y, fiber_dim=fiber_dim)
        ),
        atol=1e-12,
        rtol=1e-12,
    )

    # Physical adjoint duality and orthogonality evidence.
    _assert_adjoint_duality(transport, x_2d, y_2d)
    _assert_adjoint_duality(transport, x_3d, y_3d)
    _assert_adjoint_duality(transport, x_c, y_c)
    assert jnp.allclose(transport.apply_adjoint(out_3d), x_3d, atol=1e-12, rtol=1e-12)

    evidence = transport.orthogonality_evidence(fiber_dim=fiber_dim, tolerance=1e-12)
    validate(evidence)
    assert bool(evidence.valid) is True
    assert float(evidence.max_orthogonality_defect) < 1e-12
    assert np.isclose(float(evidence.min_determinant), 1.0, atol=1e-12)
    assert np.isclose(float(evidence.max_determinant), 1.0, atol=1e-12)


@pytest.mark.strict_jax
def test_delay_transport_integer_shift_matches_circular_roll_for_odd_fiber() -> None:
    fiber_dim = 7
    lags = jnp.asarray([1.0, -2.0, 0.0], dtype=jnp.float64)
    transport = DelayEdgeTransport(lags, fiber_dim=fiber_dim, period=float(fiber_dim))
    x = jr.normal(jr.key(17), (3, fiber_dim), dtype=jnp.float64)
    y = transport.apply(x)
    expected = jnp.stack(
        (
            jnp.roll(x[0], shift=1),
            jnp.roll(x[1], shift=-2),
            x[2],
        ),
        axis=0,
    )
    assert jnp.allclose(y, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.strict_jax
@pytest.mark.parametrize("fiber_dim", [3, 4, 11, 12, 32], ids=lambda d: f"d={d}")
@pytest.mark.parametrize("banded", [False, True], ids=["unbanded", "banded"])
def test_circulant_orthogonal_transport_fft_matches_dense_and_modal_paths(
    fiber_dim: int,
    banded: bool,
) -> None:
    num_free = (fiber_dim - 1) // 2
    num_bands = min(3, num_free) if banded else None
    num_params = num_bands if num_bands is not None else num_free

    key = jr.key(200 + 10 * fiber_dim + int(banded))
    k_p, k_x, k_y, k_x3, k_y3 = jr.split(key, 5)
    num_edges = 5
    phases = jr.uniform(
        k_p, (num_edges, num_params), minval=-np.pi, maxval=np.pi, dtype=jnp.float64
    )
    transport = CirculantOrthogonalTransport(
        phases, fiber_dim=fiber_dim, num_bands=num_bands
    )
    assert transport.is_unitary is True
    assert transport.supports_modal_fast_path is True
    assert transport.source_fiber_dim == fiber_dim
    assert transport.target_fiber_dim == fiber_dim

    x_2d = jr.normal(k_x, (num_edges, fiber_dim), dtype=jnp.float64)
    y_2d = jr.normal(k_y, (num_edges, fiber_dim), dtype=jnp.float64)
    x_3d = jr.normal(k_x3, (num_edges, fiber_dim, 3), dtype=jnp.float64)
    y_3d = jr.normal(k_y3, (num_edges, fiber_dim, 3), dtype=jnp.float64)
    x_c = jax.lax.complex(x_2d, y_2d)
    y_c = jax.lax.complex(y_2d, x_2d)

    dense = transport.as_dense_blocks()
    assert dense.shape == (num_edges, fiber_dim, fiber_dim)
    assert jnp.allclose(
        transport.apply(x_2d),
        jnp.matmul(dense, x_2d[..., None])[..., 0],
        atol=1e-12,
        rtol=1e-12,
    )
    assert jnp.allclose(
        transport.apply(x_3d),
        jnp.matmul(dense, x_3d),
        atol=1e-12,
        rtol=1e-12,
    )

    modal_x = jnp.fft.rfft(x_3d, axis=1)
    modal_y = jnp.fft.rfft(y_3d, axis=1)
    modal_out = transport.apply_modal(modal_x)
    assert jnp.allclose(
        jnp.fft.irfft(modal_out, n=fiber_dim, axis=1),
        transport.apply(x_3d),
        atol=1e-12,
        rtol=1e-12,
    )
    assert jnp.allclose(
        _hermitian_inner(modal_out, modal_y),
        _hermitian_inner(modal_x, transport.apply_modal_adjoint(modal_y)),
        atol=1e-12,
        rtol=1e-12,
    )

    _assert_adjoint_duality(transport, x_2d, y_2d)
    _assert_adjoint_duality(transport, x_3d, y_3d)
    _assert_adjoint_duality(transport, x_c, y_c)

    evidence = transport.orthogonality_evidence(tolerance=1e-12)
    validate(evidence)
    assert bool(evidence.valid) is True
    assert float(evidence.max_orthogonality_defect) < 1e-12
    assert np.isclose(float(evidence.min_determinant), 1.0, atol=1e-12)
    assert np.isclose(float(evidence.max_determinant), 1.0, atol=1e-12)


@pytest.mark.strict_jax
@pytest.mark.parametrize("fiber_dim", [3, 4, 11, 12], ids=lambda d: f"d={d}")
def test_project_to_circulant_orthogonal_is_idempotent_and_globally_optimal(
    fiber_dim: int,
) -> None:
    num_edges = 4
    num_free = (fiber_dim - 1) // 2
    key = jr.key(300 + fiber_dim)
    k_phase, k_rand, k_pert = jr.split(key, 3)

    # Idempotence on already circulant SO(d) targets.
    true_phases = jr.uniform(
        k_phase, (num_edges, num_free), minval=-np.pi, maxval=np.pi, dtype=jnp.float64
    )
    exact_transport = CirculantOrthogonalTransport(true_phases, fiber_dim=fiber_dim)
    exact_blocks = exact_transport.as_dense_blocks()

    proj_phases, proj_bands, residuals = project_to_circulant_orthogonal(exact_blocks)
    assert proj_bands is None
    assert proj_phases.shape == (num_edges, num_free)
    assert residuals.shape == (num_edges,)
    assert float(jnp.max(residuals)) < 1e-12
    rebuilt = CirculantOrthogonalTransport(
        proj_phases, fiber_dim=fiber_dim
    ).as_dense_blocks()
    assert jnp.allclose(rebuilt, exact_blocks, atol=1e-12, rtol=1e-12)

    # Global Frobenius optimality over arbitrary real matrices (unbanded and banded).
    targets = jr.normal(k_rand, (num_edges, fiber_dim, fiber_dim), dtype=jnp.float64)
    opt_phases, _, opt_residuals = project_to_circulant_orthogonal(targets)
    opt_blocks = CirculantOrthogonalTransport(
        opt_phases, fiber_dim=fiber_dim
    ).as_dense_blocks()
    independent_residuals = jnp.linalg.norm(
        opt_blocks - targets, ord="fro", axis=(-2, -1)
    )
    assert jnp.allclose(opt_residuals, independent_residuals, atol=1e-12, rtol=1e-12)

    perturbations = jr.normal(k_pert, (16, num_edges, num_free), dtype=jnp.float64)
    for trial in range(16):
        cand_phases = (
            opt_phases + jnp.asarray(0.25, dtype=jnp.float64) * perturbations[trial]
        )
        cand_blocks = CirculantOrthogonalTransport(
            cand_phases, fiber_dim=fiber_dim
        ).as_dense_blocks()
        cand_res = jnp.linalg.norm(cand_blocks - targets, ord="fro", axis=(-2, -1))
        assert bool(
            jnp.all(opt_residuals <= cand_res + jnp.asarray(1e-12, dtype=jnp.float64))
        )

    # Banded projection optimality and explicit band_assignment.
    if num_free >= 2:
        num_bands = min(3, num_free)
        b_phases, b_assign, b_residuals = project_to_circulant_orthogonal(
            targets, num_bands=num_bands
        )
        assert b_assign is not None
        assert b_assign.shape == (num_free,)
        b_blocks = CirculantOrthogonalTransport(
            b_phases, fiber_dim=fiber_dim, num_bands=num_bands, band_assignment=b_assign
        ).as_dense_blocks()
        assert jnp.allclose(
            b_residuals,
            jnp.linalg.norm(b_blocks - targets, ord="fro", axis=(-2, -1)),
            atol=1e-12,
            rtol=1e-12,
        )
        # Unbanded optimum must be <= banded optimum.
        assert bool(
            jnp.all(opt_residuals <= b_residuals + jnp.asarray(1e-12, dtype=jnp.float64))
        )
        # Re-projecting the banded circulant matrix with the same bands is idempotent.
        re_phases, _, re_res = project_to_circulant_orthogonal(
            b_blocks, num_bands=num_bands, band_assignment=b_assign
        )
        assert float(jnp.max(re_res)) < 1e-12
        re_blocks = CirculantOrthogonalTransport(
            re_phases, fiber_dim=fiber_dim, num_bands=num_bands, band_assignment=b_assign
        ).as_dense_blocks()
        assert jnp.allclose(re_blocks, b_blocks, atol=1e-12, rtol=1e-12)

    # Unbatched (d, d) and empty (0, d, d) targets.
    unbatched_p, _, unbatched_r = project_to_circulant_orthogonal(targets[0])
    assert unbatched_p.shape == (num_free,)
    assert unbatched_r.shape == ()
    assert jnp.allclose(unbatched_r, opt_residuals[0], atol=1e-12, rtol=1e-12)

    empty_p, _, empty_r = project_to_circulant_orthogonal(
        jnp.zeros((0, fiber_dim, fiber_dim), dtype=jnp.float64)
    )
    assert empty_p.shape == (0, num_free)
    assert empty_r.shape == (0,)


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "mode", ["real", "complex", "unitary"], ids=["real", "complex", "unitary"]
)
def test_diagonal_edge_transport_duality_and_unitarity(mode: str) -> None:
    key = jr.key(400)
    k_w, k_wi, k_x, k_y, k_xi, k_yi = jr.split(key, 6)
    num_edges, fiber_dim = 5, 6

    w_real = jr.normal(k_w, (num_edges, fiber_dim), dtype=jnp.float64)
    if mode == "real":
        transport = DiagonalEdgeTransport(w_real, unitary=False)
    elif mode == "complex":
        w_imag = jr.normal(k_wi, (num_edges, fiber_dim), dtype=jnp.float64)
        transport = DiagonalEdgeTransport(jax.lax.complex(w_real, w_imag), unitary=False)
    else:
        transport = DiagonalEdgeTransport(w_real, unitary=True)

    x_2d = jr.normal(k_x, (num_edges, fiber_dim), dtype=jnp.float64)
    y_2d = jr.normal(k_y, (num_edges, fiber_dim), dtype=jnp.float64)
    x_c = jax.lax.complex(
        jr.normal(k_xi, (num_edges, fiber_dim, 2), dtype=jnp.float64),
        jr.normal(k_yi, (num_edges, fiber_dim, 2), dtype=jnp.float64),
    )
    y_c = jax.lax.complex(
        jr.normal(k_yi, (num_edges, fiber_dim, 2), dtype=jnp.float64),
        -jr.normal(k_xi, (num_edges, fiber_dim, 2), dtype=jnp.float64),
    )

    _assert_adjoint_duality(transport, x_2d, y_2d)
    _assert_adjoint_duality(transport, x_c, y_c)

    evidence = transport.orthogonality_evidence(tolerance=1e-12)
    validate(evidence)
    if mode == "unitary":
        assert transport.is_unitary is True
        assert bool(evidence.valid) is True
        assert evidence.is_complex is True
        assert float(evidence.max_orthogonality_defect) < 1e-12
        assert np.isclose(float(evidence.min_determinant), 1.0, atol=1e-12)
        assert np.isclose(float(evidence.max_determinant), 1.0, atol=1e-12)
    else:
        assert transport.is_unitary is False
        assert bool(evidence.valid) is False


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("fiber_dim", "rank", "zero_init"),
    [
        (5, 1, False),
        (5, 3, False),
        (6, 2, True),
        (4, 4, False),
    ],
    ids=["r=1", "2r>=d", "zero-factors", "full-2r>d"],
)
def test_low_rank_cayley_transport_orthogonality_duality_and_dense_parity(
    fiber_dim: int,
    rank: int,
    zero_init: bool,
) -> None:
    num_edges = 5
    key = jr.key(500 + 10 * fiber_dim + rank)
    k_u, k_v, k_x, k_y, k_x3, k_y3 = jr.split(key, 6)
    if zero_init:
        left = jnp.zeros((num_edges, fiber_dim, rank), dtype=jnp.float64)
        right = jnp.zeros((num_edges, fiber_dim, rank), dtype=jnp.float64)
    else:
        left = jr.normal(k_u, (num_edges, fiber_dim, rank), dtype=jnp.float64)
        right = jr.normal(k_v, (num_edges, fiber_dim, rank), dtype=jnp.float64)

    transport = LowRankCayleyTransport(left, right)
    assert transport.is_unitary is True
    assert transport.rank == rank

    x_2d = jr.normal(k_x, (num_edges, fiber_dim), dtype=jnp.float64)
    y_2d = jr.normal(k_y, (num_edges, fiber_dim), dtype=jnp.float64)
    x_3d = jr.normal(k_x3, (num_edges, fiber_dim, 3), dtype=jnp.float64)
    y_3d = jr.normal(k_y3, (num_edges, fiber_dim, 3), dtype=jnp.float64)
    x_c = jax.lax.complex(x_2d, y_2d)
    y_c = jax.lax.complex(y_2d, -x_2d)

    # Independent direct dense Cayley reference (I + S)^{-1}(I - S).
    skew = jnp.matmul(left, jnp.swapaxes(right, -1, -2)) - jnp.matmul(
        right, jnp.swapaxes(left, -1, -2)
    )
    eye = jnp.broadcast_to(
        jnp.eye(fiber_dim, dtype=jnp.float64)[None, :, :],
        (num_edges, fiber_dim, fiber_dim),
    )
    reference = jnp.linalg.solve(eye + skew, eye - skew)
    dense = transport.as_dense_blocks()
    assert jnp.allclose(dense, reference, atol=1e-12, rtol=1e-12)
    if zero_init:
        assert jnp.allclose(dense, eye, atol=1e-15, rtol=0.0)

    assert jnp.allclose(
        transport.apply(x_3d), jnp.matmul(reference, x_3d), atol=1e-12, rtol=1e-12
    )
    _assert_adjoint_duality(transport, x_2d, y_2d)
    _assert_adjoint_duality(transport, x_3d, y_3d)
    _assert_adjoint_duality(transport, x_c, y_c)

    evidence = transport.orthogonality_evidence(tolerance=1e-12)
    validate(evidence)
    assert bool(evidence.valid) is True
    assert float(evidence.max_orthogonality_defect) < 1e-12
    assert np.isclose(float(evidence.min_determinant), 1.0, atol=1e-12)
    assert np.isclose(float(evidence.max_determinant), 1.0, atol=1e-12)


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("parameterization", "reflect_first_axis", "complex_unitary"),
    [
        ("cayley", False, False),
        ("exponential", False, False),
        ("cayley", True, False),
        ("exponential", False, True),
    ],
    ids=["so-cayley", "so-exp", "reflected-o", "complex-unitary"],
)
def test_dense_orthogonal_transport_so_o_and_unitary_groups(
    parameterization: OrthogonalParameterization,
    reflect_first_axis: bool,
    complex_unitary: bool,
) -> None:
    num_edges, fiber_dim = 4, 4
    key = jr.key(600)
    k_raw, k_x, k_y, k_x3, k_y3 = jr.split(key, 5)
    coord_dim = (
        fiber_dim * fiber_dim if complex_unitary else fiber_dim * (fiber_dim - 1) // 2
    )
    raw = jr.normal(k_raw, (num_edges, coord_dim), dtype=jnp.float64)

    transport = DenseOrthogonalTransport(
        raw,
        fiber_dim=fiber_dim,
        parameterization=parameterization,
        reflect_first_axis=reflect_first_axis,
        complex_unitary=complex_unitary,
    )
    x_2d = jr.normal(k_x, (num_edges, fiber_dim), dtype=jnp.float64)
    y_2d = jr.normal(k_y, (num_edges, fiber_dim), dtype=jnp.float64)
    x_3d = jr.normal(k_x3, (num_edges, fiber_dim, 2), dtype=jnp.float64)
    y_3d = jr.normal(k_y3, (num_edges, fiber_dim, 2), dtype=jnp.float64)
    x_c = jax.lax.complex(x_2d, y_2d)
    y_c = jax.lax.complex(y_2d, -x_2d)

    _assert_adjoint_duality(transport, x_2d, y_2d)
    _assert_adjoint_duality(transport, x_3d, y_3d)
    _assert_adjoint_duality(transport, x_c, y_c)

    out_c = transport.apply(x_c)
    assert jnp.allclose(transport.apply_adjoint(out_c), x_c, atol=1e-12, rtol=1e-12)

    evidence = transport.orthogonality_evidence(tolerance=1e-12)
    validate(evidence)
    assert bool(evidence.valid) is True
    assert evidence.is_complex is complex_unitary
    assert float(evidence.max_orthogonality_defect) < 1e-12
    expected_det = -1.0 if (reflect_first_axis and not complex_unitary) else 1.0
    assert np.isclose(float(evidence.min_determinant), expected_det, atol=1e-12)
    assert np.isclose(float(evidence.max_determinant), expected_det, atol=1e-12)


@pytest.mark.strict_jax
def test_fixed_matrix_transport_unitary_rectangular_and_validation() -> None:
    key = jr.key(700)
    k_u, k_rect, k_x, k_y = jr.split(key, 4)
    num_edges = 4

    unitary_blocks = _sample_unitary_blocks(k_u, num_edges, 3)
    unitary_transport = FixedMatrixEdgeTransport(unitary_blocks, is_unitary=True)
    assert unitary_transport.is_unitary is True
    x = jr.normal(k_x, (num_edges, 3, 2), dtype=jnp.float64)
    y = jr.normal(k_y, (num_edges, 3, 2), dtype=jnp.float64)
    _assert_adjoint_duality(unitary_transport, x, y)
    assert jnp.allclose(
        unitary_transport.as_dense_blocks(), unitary_blocks, atol=1e-14, rtol=0.0
    )

    # Rectangular non-unitary matrices (E, d_t=5, d_s=3).
    rect = jr.normal(k_rect, (num_edges, 5, 3), dtype=jnp.float64)
    rect_transport = FixedMatrixEdgeTransport(rect, is_unitary=False)
    y_rect = jr.normal(k_y, (num_edges, 5, 2), dtype=jnp.float64)
    _assert_adjoint_duality(rect_transport, x, y_rect)
    assert rect_transport.as_dense_blocks().shape == (num_edges, 5, 3)
    rect_ev = rect_transport.orthogonality_evidence()
    validate(rect_ev)
    assert bool(rect_ev.valid) is False
    assert np.isnan(float(rect_ev.min_determinant))

    # Non-unitary matrix refusal (both eager and inside jax.jit).
    non_unitary = unitary_blocks.at[0, 0, 0].add(jnp.asarray(0.5, dtype=jnp.float64))
    with pytest.raises(ValueError, match="violate unitarity"):
        FixedMatrixEdgeTransport(non_unitary, is_unitary=True)

    @eqx.filter_jit
    def build_unitary(mats: Array) -> FixedMatrixEdgeTransport:
        return FixedMatrixEdgeTransport(mats, is_unitary=True, verify_unitary=True)

    with pytest.raises(eqx.EquinoxRuntimeError, match="non-unitary"):
        jax.block_until_ready(build_unitary(non_unitary).matrices)

    # Disabling verification allows construction even when non-unitary.
    unchecked = FixedMatrixEdgeTransport(
        non_unitary, is_unitary=True, verify_unitary=False
    )
    assert unchecked.is_unitary is True

    # Rectangular matrices refused when is_unitary=True and verify_unitary=True.
    with pytest.raises(ValueError, match="square"):
        FixedMatrixEdgeTransport(rect, is_unitary=True)


@pytest.mark.strict_jax
def test_general_restriction_transport_rectangular_source_and_target_adjoints() -> None:
    key = jr.key(800)
    k_s, k_t, k_x, k_y, k_si, k_ti = jr.split(key, 6)
    num_edges, d_edge, d_vertex = 5, 3, 4

    src_maps = jr.normal(k_s, (num_edges, d_edge, d_vertex), dtype=jnp.float64)
    tgt_maps = jr.normal(k_t, (num_edges, d_edge, d_vertex), dtype=jnp.float64)
    transport = GeneralRestrictionTransport(src_maps, tgt_maps)
    assert transport.is_unitary is False
    assert transport.source_fiber_dim == d_vertex
    assert transport.target_fiber_dim == d_edge

    x_v = jr.normal(k_x, (num_edges, d_vertex, 2), dtype=jnp.float64)
    y_e = jr.normal(k_y, (num_edges, d_edge, 2), dtype=jnp.float64)

    lhs_src = _hermitian_inner(transport.apply_source_restriction(x_v), y_e)
    rhs_src = _hermitian_inner(x_v, transport.apply_source_restriction_adjoint(y_e))
    assert jnp.allclose(lhs_src, rhs_src, atol=1e-12, rtol=1e-12)

    lhs_tgt = _hermitian_inner(transport.apply_target_restriction(x_v), y_e)
    rhs_tgt = _hermitian_inner(x_v, transport.apply_target_restriction_adjoint(y_e))
    assert jnp.allclose(lhs_tgt, rhs_tgt, atol=1e-12, rtol=1e-12)

    # Complex restriction maps also preserve exact Hermitian adjoints.
    src_c = jax.lax.complex(
        src_maps, jr.normal(k_si, (num_edges, d_edge, d_vertex), dtype=jnp.float64)
    )
    tgt_c = jax.lax.complex(
        tgt_maps, jr.normal(k_ti, (num_edges, d_edge, d_vertex), dtype=jnp.float64)
    )
    c_transport = GeneralRestrictionTransport(src_c, tgt_c)
    x_vc = jax.lax.complex(x_v, -x_v)
    y_ec = jax.lax.complex(y_e, y_e)
    assert jnp.allclose(
        _hermitian_inner(c_transport.apply_source_restriction(x_vc), y_ec),
        _hermitian_inner(x_vc, c_transport.apply_source_restriction_adjoint(y_ec)),
        atol=1e-12,
        rtol=1e-12,
    )
    _assert_adjoint_duality(c_transport, x_vc, y_ec)


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "head",
    get_args(ContinuousConnectionHead),
    ids=["delay", "circulant", "low_rank_cayley", "orthogonal"],
)
def test_continuous_connection_antisymmetry_identity_and_zero_shot_transfer(
    head: ContinuousConnectionHead,
) -> None:
    key = jr.key(900)
    k_init, k_u, k_v, k_ef, k_x, k_y, k_u2, k_v2, k_ef2, k_x2 = jr.split(key, 10)
    coord_dim = 3
    edge_feature_dim = 2
    base_edges, base_dim = 10, 8

    fixed_dim = base_dim if head in ("low_rank_cayley", "orthogonal") else None
    transport = ContinuousConnectionTransport(
        coord_dim,
        head=head,
        fiber_dim=fixed_dim,
        rank=2,
        edge_feature_dim=edge_feature_dim,
        hidden_width=16,
        depth=2,
        key=k_init,
    )
    assert transport.is_inductive is True
    assert transport.is_unitary is True
    assert transport.num_edges is None
    assert transport.supports_modal_fast_path is (head in ("delay", "circulant"))

    src = jr.normal(k_u, (base_edges, coord_dim), dtype=jnp.float64)
    tgt = jr.normal(k_v, (base_edges, coord_dim), dtype=jnp.float64)
    ef = jr.normal(k_ef, (base_edges, edge_feature_dim), dtype=jnp.float64)
    ctx_fwd = EdgeTransportContext(
        source_coordinates=src, target_coordinates=tgt, edge_features=ef
    )
    ctx_rev = EdgeTransportContext(
        source_coordinates=tgt, target_coordinates=src, edge_features=ef
    )
    ctx_self = EdgeTransportContext(
        source_coordinates=src, target_coordinates=src, edge_features=ef
    )

    # 1. Exact P(x, x) == I.
    self_blocks = transport.as_dense_blocks(fiber_dim=base_dim, context=ctx_self)
    eye = jnp.broadcast_to(
        jnp.eye(base_dim, dtype=jnp.float64)[None, :, :],
        (base_edges, base_dim, base_dim),
    )
    assert jnp.allclose(self_blocks, eye, atol=1e-13, rtol=0.0)

    # 2. Exact antisymmetry P(x_v, x_u) == P(x_u, x_v)^H and unitarity.
    fwd_blocks = transport.as_dense_blocks(fiber_dim=base_dim, context=ctx_fwd)
    rev_blocks = transport.as_dense_blocks(fiber_dim=base_dim, context=ctx_rev)
    assert jnp.allclose(
        rev_blocks, jnp.swapaxes(fwd_blocks, -1, -2), atol=1e-12, rtol=1e-12
    )

    x = jr.normal(k_x, (base_edges, base_dim, 2), dtype=jnp.float64)
    y = jr.normal(k_y, (base_edges, base_dim, 2), dtype=jnp.float64)
    _assert_adjoint_duality(transport, x, y, context=ctx_fwd)
    assert jnp.allclose(
        transport.apply(x, context=ctx_rev),
        transport.apply_adjoint(x, context=ctx_fwd),
        atol=1e-12,
        rtol=1e-12,
    )

    evidence = transport.orthogonality_evidence(
        fiber_dim=base_dim, context=ctx_fwd, tolerance=1e-12
    )
    validate(evidence)
    assert bool(evidence.valid) is True
    assert float(evidence.max_orthogonality_defect) < 1e-12

    # 3. Modal fast path parity (for spectral heads) or refusal (for dense/low-rank).
    modal_x = jnp.fft.rfft(x, axis=1)
    if transport.supports_modal_fast_path:
        modal_out = transport.apply_modal(modal_x, context=ctx_fwd, fiber_dim=base_dim)
        assert jnp.allclose(
            jnp.fft.irfft(modal_out, n=base_dim, axis=1),
            transport.apply(x, context=ctx_fwd),
            atol=1e-12,
            rtol=1e-12,
        )
    else:
        with pytest.raises(NotImplementedError):
            transport.apply_modal(modal_x, context=ctx_fwd)
        with pytest.raises(NotImplementedError):
            transport.apply_modal_adjoint(modal_x, context=ctx_fwd)

    # 4. Zero-shot transfer to a larger graph (and new fiber dimensions for spectral heads).
    new_edges = 25
    src2 = jr.normal(k_u2, (new_edges, coord_dim), dtype=jnp.float64)
    tgt2 = jr.normal(k_v2, (new_edges, coord_dim), dtype=jnp.float64)
    ef2 = jr.normal(k_ef2, (new_edges, edge_feature_dim), dtype=jnp.float64)
    ctx2 = EdgeTransportContext(
        source_coordinates=src2, target_coordinates=tgt2, edge_features=ef2
    )
    target_dims = (16, 11) if head in ("delay", "circulant") else (base_dim,)
    for new_dim in target_dims:
        x2 = jr.normal(k_x2, (new_edges, new_dim), dtype=jnp.float64)
        y2 = transport.apply(x2, context=ctx2)
        assert y2.shape == (new_edges, new_dim)
        assert jnp.allclose(
            transport.apply_adjoint(y2, context=ctx2), x2, atol=1e-12, rtol=1e-12
        )
        ev2 = transport.orthogonality_evidence(
            fiber_dim=new_dim, context=ctx2, tolerance=1e-12
        )
        assert bool(ev2.valid) is True

    # 5. Custom fiber_frequencies for circulant head.
    if head == "circulant":
        custom_freqs = jnp.linspace(0.1, 2.0, (11 - 1) // 2, dtype=jnp.float64)
        ctx_freq = EdgeTransportContext(
            source_coordinates=src2,
            target_coordinates=tgt2,
            edge_features=ef2,
            fiber_frequencies=custom_freqs,
        )
        x_odd = jr.normal(k_x2, (new_edges, 11), dtype=jnp.float64)
        out_freq = transport.apply(x_odd, context=ctx_freq)
        modal_freq = transport.apply_modal(jnp.fft.rfft(x_odd, axis=1), context=ctx_freq)
        assert jnp.allclose(
            jnp.fft.irfft(modal_freq, n=11, axis=1), out_freq, atol=1e-12, rtol=1e-12
        )


@pytest.mark.strict_jax
def test_empty_edges_and_scalar_fiber_edge_cases() -> None:
    key = jr.key(1000)
    k_c1, k_c2, k_c3, k_c4 = jr.split(key, 4)
    empty_ctx = EdgeTransportContext(
        source_coordinates=jnp.zeros((0, 2), dtype=jnp.float64),
        target_coordinates=jnp.zeros((0, 2), dtype=jnp.float64),
    )

    empty_cases: list[tuple[AbstractEdgeTransport, int, EdgeTransportContext | None]] = [
        (IdentityEdgeTransport(), 4, None),
        (DelayEdgeTransport(jnp.zeros((0,), dtype=jnp.float64)), 4, None),
        (
            CirculantOrthogonalTransport(
                jnp.zeros((0, 2), dtype=jnp.float64), fiber_dim=5
            ),
            5,
            None,
        ),
        (
            DiagonalEdgeTransport(jnp.zeros((0, 4), dtype=jnp.float64), unitary=True),
            4,
            None,
        ),
        (
            LowRankCayleyTransport(
                jnp.zeros((0, 4, 2), dtype=jnp.float64),
                jnp.zeros((0, 4, 2), dtype=jnp.float64),
            ),
            4,
            None,
        ),
        (
            DenseOrthogonalTransport(jnp.zeros((0, 6), dtype=jnp.float64), fiber_dim=4),
            4,
            None,
        ),
        (
            DenseOrthogonalTransport(
                jnp.zeros((0, 16), dtype=jnp.float64),
                fiber_dim=4,
                complex_unitary=True,
            ),
            4,
            None,
        ),
        (
            FixedMatrixEdgeTransport(
                jnp.zeros((0, 4, 4), dtype=jnp.float64), is_unitary=True
            ),
            4,
            None,
        ),
        (
            GeneralRestrictionTransport(
                jnp.zeros((0, 3, 4), dtype=jnp.float64),
                jnp.zeros((0, 3, 4), dtype=jnp.float64),
            ),
            4,
            None,
        ),
        (ContinuousConnectionTransport(2, head="delay", key=k_c1), 4, empty_ctx),
        (ContinuousConnectionTransport(2, head="circulant", key=k_c2), 5, empty_ctx),
        (
            ContinuousConnectionTransport(
                2, head="low_rank_cayley", fiber_dim=4, rank=2, key=k_c3
            ),
            4,
            empty_ctx,
        ),
        (
            ContinuousConnectionTransport(2, head="orthogonal", fiber_dim=4, key=k_c4),
            4,
            empty_ctx,
        ),
    ]

    for transport, d_in, ctx in empty_cases:
        x_empty = jnp.zeros((0, d_in, 2), dtype=jnp.float64)
        out = transport.apply(x_empty, context=ctx)
        d_out = (
            transport.target_fiber_dim if transport.target_fiber_dim is not None else d_in
        )
        assert out.shape == (0, d_out, 2)
        adj = transport.apply_adjoint(out, context=ctx)
        assert adj.shape == (0, d_in, 2)
        blocks = transport.as_dense_blocks(num_edges=0, fiber_dim=d_in, context=ctx)
        assert blocks.shape == (0, d_out, d_in)
        ev = transport.orthogonality_evidence(num_edges=0, fiber_dim=d_in, context=ctx)
        validate(ev)
        assert bool(ev.valid) is True
        assert float(ev.max_orthogonality_defect) == 0.0

    # Scalar fiber d = 1 across transports that support d = 1.
    x_d1 = jnp.asarray([[2.0], [-3.0], [1.5]], dtype=jnp.float64)
    assert jnp.allclose(
        DelayEdgeTransport(jnp.asarray([0.3, -0.5, 1.2], dtype=jnp.float64)).apply(x_d1),
        x_d1,
        atol=1e-15,
    )
    assert jnp.allclose(
        LowRankCayleyTransport(
            jnp.ones((3, 1, 2), dtype=jnp.float64),
            jnp.full((3, 1, 2), 2.0, dtype=jnp.float64),
        ).apply(x_d1),
        x_d1,
        atol=1e-15,
    )
    dense_d1_real = DenseOrthogonalTransport(
        jnp.zeros((3, 0), dtype=jnp.float64), fiber_dim=1
    )
    assert jnp.allclose(dense_d1_real.apply(x_d1), x_d1, atol=1e-15)
    dense_d1_u1 = DenseOrthogonalTransport(
        jnp.asarray([[0.5], [-0.2], [1.1]], dtype=jnp.float64),
        fiber_dim=1,
        complex_unitary=True,
    )
    ev_u1 = dense_d1_u1.orthogonality_evidence(tolerance=1e-12)
    assert bool(ev_u1.valid) is True


def test_refusal_contracts_for_invalid_inputs_and_resource_bounds() -> None:
    assert len(get_args(EdgeTransportKind)) == 9
    assert get_args(ContinuousConnectionHead) == (
        "delay",
        "circulant",
        "low_rank_cayley",
        "orthogonal",
    )

    # Circulant requires d >= 3.
    with pytest.raises(ValueError, match="fiber_dim >= 3"):
        CirculantOrthogonalTransport(jnp.zeros((2, 1), dtype=jnp.float64), fiber_dim=2)
    with pytest.raises(ValueError, match="d >= 3"):
        project_to_circulant_orthogonal(jnp.eye(2, dtype=jnp.float64))

    # Dense materialization enforces max_bytes budget.
    delay = DelayEdgeTransport(jnp.zeros((10,), dtype=jnp.float64))
    with pytest.raises(ValueError, match="max_bytes"):
        delay.as_dense_blocks(fiber_dim=32, max_bytes=1024)
    with pytest.raises(ValueError, match="max_bytes"):
        delay.orthogonality_evidence(fiber_dim=32, max_bytes=1024)

    # ContinuousConnectionTransport refuses missing/wrong context and invalid heads.
    conn = ContinuousConnectionTransport(2, head="circulant", key=jr.key(11))
    x = jnp.ones((3, 5), dtype=jnp.float64)
    with pytest.raises(ValueError, match="EdgeTransportContext"):
        conn.apply(x)
    with pytest.raises(TypeError, match="EdgeTransportContext"):
        conn.apply(x, context="bad")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="fiber_dim >= 3"):
        conn.apply(
            jnp.ones((3, 2), dtype=jnp.float64),
            context=EdgeTransportContext(
                source_coordinates=jnp.zeros((3, 2), dtype=jnp.float64),
                target_coordinates=jnp.ones((3, 2), dtype=jnp.float64),
            ),
        )
    with pytest.raises(ValueError, match="head"):
        ContinuousConnectionTransport(
            2,
            head="invalid",  # ty: ignore[invalid-argument-type]
            key=jr.key(12),
        )
    with pytest.raises(ValueError, match="fiber_dim"):
        ContinuousConnectionTransport(2, head="low_rank_cayley", key=jr.key(13))
    with pytest.raises(ValueError, match="fiber_dim"):
        ContinuousConnectionTransport(2, head="orthogonal", key=jr.key(14))
    with pytest.raises(ValueError, match="fiber_dim >= 2"):
        ContinuousConnectionTransport(2, head="orthogonal", fiber_dim=1, key=jr.key(15))
    with pytest.raises(TypeError, match="key"):
        ContinuousConnectionTransport(
            2, head="delay", key=jnp.asarray([0, 1], dtype=jnp.uint32)
        )


@pytest.mark.strict_jax
def test_roles_artifact_registrations_jit_and_autodiff_contracts() -> None:
    assert not issubclass(AbstractEdgeTransport, NonTrainableState)

    registered_types: tuple[type, ...] = (
        EdgeTransportContext,
        TransportOrthogonalityEvidence,
        IdentityEdgeTransport,
        DelayEdgeTransport,
        CirculantOrthogonalTransport,
        DiagonalEdgeTransport,
        LowRankCayleyTransport,
        DenseOrthogonalTransport,
        FixedMatrixEdgeTransport,
        GeneralRestrictionTransport,
        ContinuousConnectionTransport,
    )
    for cls in registered_types:
        expected_id = f"phydrax.graph.transport:{cls.__name__}"
        assert artifact_value_id(cls) == expected_id
        assert artifact_value(expected_id) is cls

    # Verify array-role resolution (zero violations, zero unclassified, zero hidden arrays).
    key = jr.key(1200)
    k1, k2, k3 = jr.split(key, 3)
    ctx = EdgeTransportContext(
        source_coordinates=jr.normal(k1, (3, 2), dtype=jnp.float32),
        target_coordinates=jr.normal(k2, (3, 2), dtype=jnp.float32),
    )
    fixed_transports: tuple[AbstractEdgeTransport, ...] = (
        IdentityEdgeTransport(),
        FixedMatrixEdgeTransport(
            jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None, :, :], (3, 4, 4)),
            is_unitary=True,
        ),
    )
    for fixed in fixed_transports:
        assert isinstance(fixed, NonTrainableState)
        res = require_parameter_roles(fixed, context="fixed-transport")
        assert all(role is ArrayRole.FIXED for role in res.roles)

    trainable_transports: list[
        tuple[AbstractEdgeTransport, EdgeTransportContext | None]
    ] = [
        (DelayEdgeTransport(jnp.asarray([0.1, -0.2, 0.3], dtype=jnp.float32)), None),
        (
            CirculantOrthogonalTransport(
                jnp.asarray([[0.2], [-0.1], [0.4]], dtype=jnp.float32),
                fiber_dim=6,
                num_bands=1,
            ),
            None,
        ),
        (
            DiagonalEdgeTransport(jnp.ones((3, 4), dtype=jnp.float32), unitary=True),
            None,
        ),
        (
            LowRankCayleyTransport(
                jnp.full((3, 4, 2), 0.2, dtype=jnp.float32),
                jnp.full((3, 4, 2), -0.3, dtype=jnp.float32),
            ),
            None,
        ),
        (
            DenseOrthogonalTransport(
                jnp.full((3, 6), 0.1, dtype=jnp.float32), fiber_dim=4
            ),
            None,
        ),
        (
            DenseOrthogonalTransport(
                jnp.full((3, 16), 0.1, dtype=jnp.float32),
                fiber_dim=4,
                complex_unitary=True,
            ),
            None,
        ),
        (
            GeneralRestrictionTransport(
                jnp.ones((3, 4, 4), dtype=jnp.float32),
                jnp.ones((3, 4, 4), dtype=jnp.float32),
            ),
            None,
        ),
        (
            ContinuousConnectionTransport(
                2, head="circulant", hidden_width=8, depth=1, dtype=jnp.float32, key=k3
            ),
            ctx,
        ),
    ]

    for transport, t_ctx in trainable_transports:
        assert isinstance(transport, ParameterOwner)
        res = require_parameter_roles(transport, context="trainable-transport")
        assert any(role is ArrayRole.PARAMETER for role in res.roles)
        if isinstance(transport, CirculantOrthogonalTransport):
            assert res.role_of(".band_assignment") is ArrayRole.FIXED

        d_in = transport.source_fiber_dim if transport.source_fiber_dim is not None else 4
        x_f32 = jnp.ones((3, d_in), dtype=jnp.float32)

        @eqx.filter_jit
        def loss_fn(model: AbstractEdgeTransport) -> Array:
            out = model.apply(x_f32, context=t_ctx)
            return jnp.real(jnp.sum(jnp.conj(out) * out))

        value, grads = eqx.filter_value_and_grad(loss_fn)(transport)
        assert value.dtype == jnp.dtype(jnp.float32)
        assert bool(jnp.isfinite(value))
        grad_leaves = [
            leaf
            for leaf in jax.tree_util.tree_leaves(grads)
            if eqx.is_inexact_array(leaf)
        ]
        assert grad_leaves
        assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in grad_leaves)

    # Context and evidence role checks.
    assert all(role is ArrayRole.FIXED for role in resolve_array_roles(ctx).roles)
    ev = IdentityEdgeTransport().orthogonality_evidence(num_edges=2, fiber_dim=3)
    assert all(role is ArrayRole.FIXED for role in resolve_array_roles(ev).roles)


def test_low_rank_cayley_overflow_fails_closed() -> None:
    huge = jnp.full((2, 4, 2), 1e200, dtype=jnp.float64)
    transport = LowRankCayleyTransport(huge, huge)
    x = jnp.ones((2, 4), dtype=jnp.float64)

    with pytest.raises(eqx.EquinoxRuntimeError, match="Woodbury linear solve failed"):
        transport.apply(x)
    with pytest.raises(eqx.EquinoxRuntimeError, match="Woodbury linear solve failed"):
        transport.apply_adjoint(x)
    with pytest.raises(eqx.EquinoxRuntimeError, match="Woodbury linear solve failed"):
        jax.block_until_ready(eqx.filter_jit(transport.apply)(x))


@pytest.mark.strict_jax
def test_modal_implicit_fiber_dim_refuses_ambiguous_multi_mode() -> None:
    lags = jnp.asarray([0.2, -0.4], dtype=jnp.float64)
    delay = DelayEdgeTransport(lags)

    # d = 1 (num_modes == 1) is unambiguous and succeeds without explicit fiber_dim.
    modal_d1 = jnp.ones((2, 1), dtype=jnp.complex128)
    assert jnp.allclose(delay.apply_modal(modal_d1), modal_d1, atol=1e-15)
    assert jnp.allclose(delay.apply_modal_adjoint(modal_d1), modal_d1, atol=1e-15)

    # num_modes > 1 is ambiguous between even and odd fiber_dim and must refuse when unset.
    for num_modes in (2, 4):
        modal = jnp.ones((2, num_modes), dtype=jnp.complex128)
        with pytest.raises(ValueError, match="Explicit fiber_dim is required"):
            delay.apply_modal(modal)
        with pytest.raises(ValueError, match="Explicit fiber_dim is required"):
            delay.apply_modal_adjoint(modal)

    ctx = EdgeTransportContext(
        source_coordinates=jnp.asarray([[0.0, 0.0], [1.0, 0.0]], dtype=jnp.float64),
        target_coordinates=jnp.asarray([[0.5, 0.5], [0.0, 1.0]], dtype=jnp.float64),
    )
    conn_delay = ContinuousConnectionTransport(2, head="delay", key=jr.key(21))
    assert jnp.allclose(
        conn_delay.apply_modal(modal_d1, context=ctx), modal_d1, atol=1e-15
    )

    conn_circ = ContinuousConnectionTransport(2, head="circulant", key=jr.key(22))
    for conn in (conn_delay, conn_circ):
        for num_modes in (2, 4):
            modal = jnp.ones((2, num_modes), dtype=jnp.complex128)
            with pytest.raises(ValueError, match="Explicit fiber_dim is required"):
                conn.apply_modal(modal, context=ctx)
            with pytest.raises(ValueError, match="Explicit fiber_dim is required"):
                conn.apply_modal_adjoint(modal, context=ctx)


@pytest.mark.strict_jax
def test_dense_orthogonal_complex_unitary_parameterizations_reflection_and_transform() -> (
    None
):
    key = jr.key(1500)
    k_raw, k_x, k_y = jr.split(key, 3)
    num_edges, fiber_dim = 3, 4
    raw = jr.normal(k_raw, (num_edges, fiber_dim * fiber_dim), dtype=jnp.float64)
    x = jax.lax.complex(
        jr.normal(k_x, (num_edges, fiber_dim, 2), dtype=jnp.float64),
        jr.normal(k_y, (num_edges, fiber_dim, 2), dtype=jnp.float64),
    )
    y = jax.lax.complex(
        jr.normal(k_y, (num_edges, fiber_dim, 2), dtype=jnp.float64),
        -jr.normal(k_x, (num_edges, fiber_dim, 2), dtype=jnp.float64),
    )

    # Independent skew-Hermitian generator reference.
    sq = raw.reshape((num_edges, fiber_dim, fiber_dim))
    half = jnp.asarray(0.5, dtype=jnp.float64)
    skew_h = jax.lax.complex(
        -half * (sq - jnp.swapaxes(sq, -1, -2)),
        half * (sq + jnp.swapaxes(sq, -1, -2)),
    )
    half_c = jnp.asarray(0.5, dtype=jnp.complex128)
    eye = jnp.broadcast_to(
        jnp.eye(fiber_dim, dtype=jnp.complex128)[None, :, :], skew_h.shape
    )
    ref_cayley = jnp.linalg.solve(eye - half_c * skew_h, eye + half_c * skew_h)

    t_cayley = DenseOrthogonalTransport(
        raw, fiber_dim=fiber_dim, parameterization="cayley", complex_unitary=True
    )
    t_exp = DenseOrthogonalTransport(
        raw, fiber_dim=fiber_dim, parameterization="exponential", complex_unitary=True
    )
    blocks_cayley = t_cayley.as_dense_blocks()
    blocks_exp = t_exp.as_dense_blocks()

    assert jnp.allclose(blocks_cayley, ref_cayley, atol=1e-12, rtol=1e-12)
    # Cayley and exponential differ genuinely at O(A^3) for nonzero skew-Hermitian A.
    assert float(jnp.max(jnp.abs(blocks_cayley - blocks_exp))) > 1e-2

    for t in (t_cayley, t_exp):
        _assert_adjoint_duality(t, x, y)
        ev = t.orthogonality_evidence(tolerance=1e-12)
        assert bool(ev.valid) is True
        assert ev.is_complex is True
        assert float(ev.max_orthogonality_defect) < 1e-12

    # reflect_first_axis=True negates row 0 on both Cayley and exponential U(d) maps.
    for param in ("cayley", "exponential"):
        base = DenseOrthogonalTransport(
            raw,
            fiber_dim=fiber_dim,
            parameterization=param,
            reflect_first_axis=False,
            complex_unitary=True,
        )
        reflected = DenseOrthogonalTransport(
            raw,
            fiber_dim=fiber_dim,
            parameterization=param,
            reflect_first_axis=True,
            complex_unitary=True,
        )
        base_b = base.as_dense_blocks()
        refl_b = reflected.as_dense_blocks()
        expected_refl = base_b.at[:, 0, :].multiply(
            jnp.asarray(-1.0, dtype=jnp.complex128)
        )
        assert jnp.allclose(refl_b, expected_refl, atol=1e-14, rtol=0.0)
        assert bool(reflected.orthogonality_evidence(tolerance=1e-12).valid) is True

    # float32 strict_jax preservation for complex Cayley.
    t_f32 = DenseOrthogonalTransport(
        raw.astype(jnp.float32),
        fiber_dim=fiber_dim,
        parameterization="cayley",
        reflect_first_axis=True,
        complex_unitary=True,
    )
    out_f32 = t_f32.apply(x.real.astype(jnp.float32))
    assert out_f32.dtype == jnp.dtype(jnp.complex64)

    # Supplying explicit transform works when parameterization/reflect_first_axis are default,
    # and refuses conflicting non-default parameterization or reflect_first_axis.
    custom = OrthogonalTransform(parameterization="exponential", reflect_first_axis=True)
    via_transform = DenseOrthogonalTransport(
        raw, fiber_dim=fiber_dim, complex_unitary=True, transform=custom
    )
    direct = DenseOrthogonalTransport(
        raw,
        fiber_dim=fiber_dim,
        parameterization="exponential",
        reflect_first_axis=True,
        complex_unitary=True,
    )
    assert jnp.allclose(
        via_transform.as_dense_blocks(), direct.as_dense_blocks(), atol=1e-14, rtol=0.0
    )

    with pytest.raises(ValueError, match="Cannot specify both"):
        DenseOrthogonalTransport(
            raw,
            fiber_dim=fiber_dim,
            parameterization="exponential",
            complex_unitary=True,
            transform=custom,
        )
    with pytest.raises(ValueError, match="Cannot specify both"):
        DenseOrthogonalTransport(
            raw,
            fiber_dim=fiber_dim,
            reflect_first_axis=True,
            complex_unitary=True,
            transform=custom,
        )


def test_fixed_unitary_square_source_restriction_and_general_orthogonality_evidence() -> (
    None
):
    # FixedMatrixEdgeTransport(is_unitary=True, verify_unitary=False) refuses rectangular blocks.
    rect = jnp.ones((3, 5, 3), dtype=jnp.float64)
    with pytest.raises(ValueError, match="square"):
        FixedMatrixEdgeTransport(rect, is_unitary=True, verify_unitary=False)

    # Default apply_source_restriction / adjoint enforce self.source_fiber_dim.
    fixed_dim_transport = CirculantOrthogonalTransport(
        jnp.zeros((3, 1), dtype=jnp.float64), fiber_dim=4
    )
    wrong_fiber = jnp.ones((3, 5), dtype=jnp.float64)
    with pytest.raises(ValueError, match="fiber dimension"):
        fixed_dim_transport.apply_source_restriction(wrong_fiber)
    with pytest.raises(ValueError, match="fiber dimension"):
        fixed_dim_transport.apply_source_restriction_adjoint(wrong_fiber)

    # GeneralRestrictionTransport.orthogonality_evidence inspects BOTH source_maps and target_maps.
    so_raw = jr.normal(jr.key(1600), (3, 6), dtype=jnp.float64)
    orth = DenseOrthogonalTransport(so_raw, fiber_dim=4).as_dense_blocks()
    zeros = jnp.zeros((3, 4, 4), dtype=jnp.float64)

    bad_src = GeneralRestrictionTransport(zeros, orth)
    ev_bad_src = bad_src.orthogonality_evidence(tolerance=1e-12)
    validate(ev_bad_src)
    assert bool(ev_bad_src.valid) is False
    assert np.isclose(float(ev_bad_src.max_orthogonality_defect), 1.0, atol=1e-12)
    assert np.isclose(float(ev_bad_src.min_determinant), 0.0, atol=1e-12)
    assert np.isclose(float(ev_bad_src.max_determinant), 1.0, atol=1e-12)

    bad_tgt = GeneralRestrictionTransport(orth, zeros)
    ev_bad_tgt = bad_tgt.orthogonality_evidence(tolerance=1e-12)
    validate(ev_bad_tgt)
    assert bool(ev_bad_tgt.valid) is False
    assert np.isclose(float(ev_bad_tgt.max_orthogonality_defect), 1.0, atol=1e-12)

    both_orth = GeneralRestrictionTransport(orth, orth)
    ev_both = both_orth.orthogonality_evidence(tolerance=1e-12)
    validate(ev_both)
    assert bool(ev_both.valid) is True
    assert float(ev_both.max_orthogonality_defect) < 1e-12
