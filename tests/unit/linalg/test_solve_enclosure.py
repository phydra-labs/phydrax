from dataclasses import replace
from fractions import Fraction
from typing import NoReturn

import jax.numpy as jnp
import numpy as np
import pytest
from jax.typing import ArrayLike

from phydrax import config, linalg
from phydrax.axes import AxisArray
from phydrax.linalg import _solve_enclosure as enclosure


def _prepare(
    matrix: ArrayLike,
    /,
    *,
    source: linalg.AbstractVectorSpace | None = None,
    target: linalg.AbstractVectorSpace | None = None,
    rhs_layout: linalg.RHSLayout | None = None,
    materialization: linalg.MaterializationPolicy | None = None,
) -> linalg.PreparedLinearSolve:
    problem = linalg.LinearSystem(
        linalg.DenseLinearOperator(matrix, source=source, target=target)
    )
    return linalg.prepare(
        problem,
        linalg.LinearSolvePolicy(linalg.DenseLU(), materialization=materialization),
        rhs_layout=rhs_layout,
    )


def _unexpected_native() -> NoReturn:
    raise AssertionError("Preflight/replay must not execute a numerical candidate.")


@pytest.mark.parametrize(
    "resources",
    [
        linalg.ExactProofResources(max_dimension=1),
        linalg.ExactProofResources(max_workspace_entries=1),
        linalg.ExactProofResources(max_bits=1),
    ],
    ids=["dimension", "workspace", "bits"],
)
def test_replay_propagates_insufficient_proof_resources(
    resources: linalg.ExactProofResources,
) -> None:
    prepared = _prepare(2 * jnp.eye(2, dtype=jnp.float32))
    rhs = jnp.ones(2, dtype=jnp.float32)
    receipt = linalg.certify_linear_solve_enclosure(prepared, rhs)
    assert linalg.verify_linear_solve_enclosure(prepared, rhs, receipt)
    with pytest.raises(linalg.ExactProofResourceError):
        linalg.verify_linear_solve_enclosure(prepared, rhs, receipt, resources=resources)


@pytest.mark.parametrize("double", [False, True])
def test_nominal_proof_decodes_received_binary_third(double: bool) -> None:
    dtype = np.float64 if double else np.float32
    with config.context(config.NumericsConfig(enable_x64=double)):
        prepared = _prepare(jnp.asarray([[1]], dtype=dtype))
        rhs = jnp.asarray([1 / 3], dtype=dtype)
        receipt = linalg.certify_linear_solve_enclosure(prepared, rhs)
        exact = Fraction.from_float(float(dtype(1 / 3)))
        assert exact != Fraction(1, 3)
        assert receipt.status is linalg.LinearSolveEnclosureStatus.PROVED
        assert receipt.primal == linalg.FamilyEnclosure(Fraction(0), ((exact, exact),))
        assert receipt.primal_center == (exact,)
        assert receipt.transpose is None
        assert receipt.matrix_cotangent is None
        assert linalg.verify_linear_solve_enclosure(prepared, rhs, receipt)


def test_nonsymmetric_boxes_use_coordinate_transpose_not_metric_adjoint() -> None:
    dtype = jnp.float32
    source = linalg.ArraySpace(
        (1, 2),
        dtype=dtype,
        space_id="unknowns",
        pairing=linalg.DiagonalPairing(jnp.asarray([[2, 7]], dtype=dtype)),
    )
    target = linalg.ArraySpace(
        (2, 1),
        dtype=dtype,
        space_id="equations",
        pairing=linalg.DiagonalPairing(jnp.asarray([[5], [3]], dtype=dtype)),
    )
    prepared = _prepare(
        jnp.asarray([[2, 1], [-1, 3]], dtype=dtype), source=source, target=target
    )
    rhs = jnp.asarray([[1], [2]], dtype=dtype)
    seed = jnp.asarray([[3, -2]], dtype=dtype)
    receipt = linalg.certify_linear_solve_enclosure(prepared, rhs, seed=seed)
    assert receipt.status is linalg.LinearSolveEnclosureStatus.PROVED
    assert receipt.primal is not None and receipt.primal.boxes is not None
    assert receipt.transpose is not None and receipt.transpose.boxes is not None
    assert (
        receipt.primal_candidate is not None and receipt.transpose_candidate is not None
    )
    assert receipt.primal_candidate.status == (linalg.LinearSolveStatus.SUCCESS,) * 3
    assert receipt.transpose_candidate.status == (linalg.LinearSolveStatus.SUCCESS,)
    assert (
        receipt.transpose_candidate.provenance.plan_id == prepared.template.plan.plan_id
    )
    assert receipt.primal_candidate.diagnostics.residual_norm.shape == (3,)
    assert receipt.transpose_candidate.diagnostics.residual_norm.shape == ()
    for (lo, hi), exact in zip(
        receipt.primal.boxes, (Fraction(1, 7), Fraction(5, 7)), strict=True
    ):
        assert lo <= exact <= hi
    assert receipt.rhs_cotangent == receipt.transpose.boxes
    for (lo, hi), exact in zip(receipt.transpose.boxes, (1, -1), strict=True):
        assert lo <= exact <= hi
    assert receipt.matrix_cotangent is not None
    for row, (negative, positive) in zip(
        receipt.matrix_cotangent, ((-1, -5), (1, 5)), strict=True
    ):
        assert row[0][0] <= Fraction(negative, 7) <= row[0][1]
        assert row[1][0] <= Fraction(positive, 7) <= row[1][1]
    assert linalg.verify_linear_solve_enclosure(prepared, rhs, receipt, seed=seed)
    with pytest.raises(ValueError, match="seed"):
        linalg.certify_linear_solve_enclosure(prepared, rhs, seed=rhs)


def test_cotangent_product_checks_all_endpoint_combinations() -> None:
    prepared = _prepare(jnp.asarray([[1]], dtype=jnp.float32))
    rhs = jnp.asarray([1], dtype=jnp.float32)
    receipt = linalg.certify_linear_solve_enclosure(
        prepared, rhs, rhs_radius=(2,), seed=rhs, seed_radius=(3,)
    )
    assert receipt.status is linalg.LinearSolveEnclosureStatus.PROVED
    assert receipt.primal == linalg.FamilyEnclosure(
        Fraction(0), ((Fraction(-1), Fraction(3)),)
    )
    assert receipt.transpose == linalg.FamilyEnclosure(
        Fraction(0), ((Fraction(-2), Fraction(4)),)
    )
    assert receipt.matrix_cotangent == (((Fraction(-12), Fraction(6)),),)


def test_asymmetric_radii_require_independent_transpose_weights() -> None:
    prepared = _prepare(jnp.asarray([[1000, 0], [0, 1]], dtype=jnp.float32))
    rhs = jnp.asarray([1, 2], dtype=jnp.float32)
    seed = jnp.asarray([3, -2], dtype=jnp.float32)
    matrix_radius = ((0, 100), (0, 0))
    primal_only = linalg.certify_linear_solve_enclosure(
        prepared, rhs, matrix_radius=matrix_radius, seed=seed
    )
    assert primal_only.status is linalg.LinearSolveEnclosureStatus.PRIMAL_ONLY
    assert primal_only.primal is not None and primal_only.primal.theta < 1
    assert primal_only.primal.boxes is not None
    assert primal_only.transpose == linalg.FamilyEnclosure(Fraction(100), None)
    assert primal_only.rhs_cotangent is None
    assert primal_only.matrix_cotangent is None
    assert linalg.verify_linear_solve_enclosure(
        prepared, rhs, primal_only, matrix_radius=matrix_radius, seed=seed
    )
    both = linalg.certify_linear_solve_enclosure(
        prepared, rhs, matrix_radius=matrix_radius, seed=seed, transpose_weights=(1, 1000)
    )
    assert both.status is linalg.LinearSolveEnclosureStatus.PROVED
    assert both.transpose is not None and both.transpose.theta == Fraction(1, 10)
    assert both.rhs_cotangent is not None and both.matrix_cotangent is not None
    assert linalg.verify_linear_solve_enclosure(
        prepared,
        rhs,
        both,
        matrix_radius=matrix_radius,
        seed=seed,
        transpose_weights=(1, 1000),
    )


def test_zero_residual_and_unit_contraction_do_not_prove() -> None:
    rhs = jnp.asarray([0], dtype=jnp.float32)
    prepared = _prepare(jnp.asarray([[1]], dtype=jnp.float32))
    receipt = linalg.certify_linear_solve_enclosure(prepared, rhs, matrix_radius=((1,),))
    assert receipt.status is linalg.LinearSolveEnclosureStatus.INCONCLUSIVE
    assert receipt.primal == linalg.FamilyEnclosure(Fraction(1), None)
    assert receipt.primal_candidate is not None
    assert receipt.primal_candidate.status == (linalg.LinearSolveStatus.SUCCESS,) * 2
    assert linalg.verify_linear_solve_enclosure(
        prepared, rhs, receipt, matrix_radius=((1,),)
    )

    singular = _prepare(jnp.asarray([[0]], dtype=jnp.float32))
    refusal = linalg.certify_linear_solve_enclosure(singular, rhs)
    assert refusal.status is linalg.LinearSolveEnclosureStatus.NATIVE_CANDIDATE_FAILED
    assert refusal.primal is None and refusal.certificate_id is None
    assert refusal.primal_candidate is not None
    assert refusal.primal_candidate.status == (linalg.LinearSolveStatus.SINGULAR,) * 2
    assert not linalg.verify_linear_solve_enclosure(singular, rhs, refusal)


def test_failed_native_transpose_keeps_the_proved_primal() -> None:
    prepared = _prepare(jnp.asarray([[0.5]], dtype=jnp.float32))
    rhs = jnp.asarray([1], dtype=jnp.float32)
    seed = jnp.asarray([np.finfo(np.float32).max], dtype=jnp.float32)
    receipt = linalg.certify_linear_solve_enclosure(prepared, rhs, seed=seed)
    assert receipt.status is linalg.LinearSolveEnclosureStatus.NATIVE_CANDIDATE_FAILED
    assert receipt.primal == linalg.FamilyEnclosure(
        Fraction(0), ((Fraction(2), Fraction(2)),)
    )
    assert receipt.transpose is None
    assert receipt.transpose_candidate is not None
    assert receipt.transpose_candidate.status == (
        linalg.LinearSolveStatus.NONFINITE_OUTPUT,
    )
    assert receipt.rhs_cotangent is None and receipt.matrix_cotangent is None


def test_candidate_bit_refusal_retains_native_diagnostics() -> None:
    prepared = _prepare(jnp.asarray([[3]], dtype=jnp.float32))
    rhs = jnp.asarray([1], dtype=jnp.float32)
    resources = linalg.ExactProofResources(max_bits=16)
    receipt = linalg.certify_linear_solve_enclosure(prepared, rhs, resources=resources)
    assert receipt.status is linalg.LinearSolveEnclosureStatus.RESOURCE_REFUSED
    assert receipt.primal_candidate is not None
    assert receipt.primal_candidate.status == (linalg.LinearSolveStatus.SUCCESS,) * 2
    assert receipt.reason and receipt.primal is None and receipt.certificate_id is None


def test_shape_dtype_weights_and_resource_refusals_precede_native_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matrix = jnp.eye(2, dtype=jnp.float32)
    prepared = _prepare(matrix)
    tiny_materialization = _prepare(
        matrix, materialization=linalg.MaterializationPolicy(max_bytes=12)
    )
    rhs = jnp.ones((2,), dtype=jnp.float32)
    monkeypatch.setattr(enclosure, "_run_primal_candidate", _unexpected_native)
    for resources in (
        linalg.ExactProofResources(max_dimension=1),
        linalg.ExactProofResources(max_workspace_entries=1),
    ):
        receipt = linalg.certify_linear_solve_enclosure(
            prepared, rhs, resources=resources
        )
        assert receipt.status is linalg.LinearSolveEnclosureStatus.RESOURCE_REFUSED
        assert receipt.reason and receipt.primal_candidate is None
        assert receipt.primal is None and receipt.certificate_id is None
    bit_limited = linalg.certify_linear_solve_enclosure(
        prepared, rhs, matrix_radius=(("1e100000000", 0), (0, 0))
    )
    materialization_limited = linalg.certify_linear_solve_enclosure(
        tiny_materialization, rhs
    )
    for refusal in (bit_limited, materialization_limited):
        assert refusal.status is linalg.LinearSolveEnclosureStatus.RESOURCE_REFUSED
        assert refusal.reason and refusal.primal_candidate is None
    with pytest.raises(ValueError, match="shape"):
        linalg.certify_linear_solve_enclosure(prepared, rhs, matrix_radius=((0,), (0,)))
    with pytest.raises(ValueError, match="nonnegative"):
        linalg.certify_linear_solve_enclosure(prepared, rhs, rhs_radius=(0, -1))
    with pytest.raises(ValueError, match="positive"):
        linalg.certify_linear_solve_enclosure(prepared, rhs, primal_weights=(1, 0))
    with pytest.raises(ValueError, match="require a seed"):
        linalg.certify_linear_solve_enclosure(prepared, rhs, transpose_weights=(1, 1))
    with pytest.raises(ValueError, match="finite"):
        linalg.certify_linear_solve_enclosure(prepared, rhs.at[0].set(jnp.nan))
    with pytest.raises(TypeError, match="dtype"):
        linalg.certify_linear_solve_enclosure(
            prepared, jnp.asarray([1, 2], dtype=jnp.int32)
        )


def test_native_rhs_layout_refused_before_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matrix = jnp.eye(2, dtype=jnp.float32)
    rhs = jnp.ones((2,), dtype=jnp.float32)
    compatible = _prepare(matrix, rhs_layout=linalg.RHSLayout((3,), names=("witness",)))
    other = _prepare(matrix, rhs_layout=linalg.RHSLayout((1,)))
    receipt = linalg.certify_linear_solve_enclosure(compatible, rhs)
    assert receipt.status is linalg.LinearSolveEnclosureStatus.PROVED
    monkeypatch.setattr(enclosure, "_run_primal_candidate", _unexpected_native)
    with pytest.raises(linalg.LinearCapabilityError, match="layout-free"):
        linalg.certify_linear_solve_enclosure(compatible, rhs, seed=rhs)
    with pytest.raises(linalg.LinearCapabilityError, match="layout-free"):
        linalg.certify_linear_solve_enclosure(other, rhs)
    nondense = linalg.prepare(linalg.LinearSystem(linalg.DiagonalLinearOperator(rhs)))
    with pytest.raises(linalg.LinearCapabilityError, match="explicitly dense"):
        linalg.certify_linear_solve_enclosure(nondense, rhs)


def test_replay_rebinds_content_revision_and_every_family_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dtype = jnp.float32
    matrix = jnp.eye(2, dtype=dtype)
    prepared = _prepare(matrix)
    rhs = jnp.asarray([1, 2], dtype=dtype)
    seed = jnp.asarray([3, 4], dtype=dtype)
    receipt = linalg.certify_linear_solve_enclosure(prepared, rhs, seed=seed)
    changed_problem = linalg.LinearSystem(
        linalg.DenseLinearOperator(matrix.at[0, 0].set(2))
    )
    changed = linalg.bind_numeric(prepared.template, changed_problem)
    refreshed = linalg.refresh(prepared, changed_problem)
    revised = linalg.refresh(prepared, prepared.problem)
    for binding in (changed, refreshed, revised):
        assert binding.template.plan.plan_id == prepared.template.plan.plan_id

    monkeypatch.setattr(enclosure, "_run_primal_candidate", _unexpected_native)
    monkeypatch.setattr(enclosure, "solve_transpose", _unexpected_native)
    verify = linalg.verify_linear_solve_enclosure
    assert verify(prepared, rhs, receipt, seed=seed, rhs_radius=(0, 0))
    for binding in (changed, refreshed, revised):
        assert not verify(binding, rhs, receipt, seed=seed)
    assert not verify(prepared, rhs + 1, receipt, seed=seed)
    assert not verify(prepared, rhs, receipt, seed=seed + 1)
    assert not verify(prepared, rhs, receipt, seed=seed, matrix_radius=((1, 0), (0, 0)))
    assert not verify(prepared, rhs, receipt, seed=seed, rhs_radius=(1, 0))
    assert not verify(prepared, rhs, receipt, seed=seed, seed_radius=(0, 1))
    assert not verify(prepared, rhs, receipt, seed=seed, primal_weights=(2, 1))
    assert not verify(prepared, rhs, receipt, seed=seed, transpose_weights=(1, 2))
    assert not verify(prepared, rhs, receipt)


def test_replay_binds_axes_even_when_space_ids_are_equal() -> None:
    matrix = jnp.eye(2, dtype=jnp.float32)
    rhs = jnp.ones((2,), dtype=jnp.float32)
    seed = AxisArray(rhs, dims=("displacement",))
    substituted = AxisArray(rhs, dims=("velocity",))
    prepared = _prepare(
        matrix, source=linalg.AxisArraySpace(seed, space_id="custom-source")
    )
    changed = _prepare(
        matrix, source=linalg.AxisArraySpace(substituted, space_id="custom-source")
    )
    receipt = linalg.certify_linear_solve_enclosure(prepared, rhs, seed=seed)
    assert receipt.status is linalg.LinearSolveEnclosureStatus.PROVED
    assert linalg.verify_linear_solve_enclosure(prepared, rhs, receipt, seed=seed)
    assert not linalg.verify_linear_solve_enclosure(
        prepared, rhs, receipt, seed=substituted
    )
    assert not linalg.verify_linear_solve_enclosure(
        changed, rhs, receipt, seed=substituted
    )


def test_replay_rejects_resealed_narrower_boxes() -> None:
    prepared = _prepare(jnp.asarray([[1]], dtype=jnp.float32))
    rhs = jnp.asarray([1], dtype=jnp.float32)
    receipt = linalg.certify_linear_solve_enclosure(
        prepared, rhs, rhs_radius=(1,), seed=rhs
    )
    assert receipt.status is linalg.LinearSolveEnclosureStatus.PROVED
    assert receipt.primal is not None
    narrowed = replace(receipt.primal, boxes=((Fraction(1), Fraction(1)),))
    resources = linalg.ExactProofResources()
    source = enclosure._admit_source(
        prepared, rhs, rhs_radius=(1,), seed=rhs, resources=resources
    )
    forged = enclosure._seal(replace(receipt, primal=narrowed), source, resources)
    assert forged.certificate_id != receipt.certificate_id
    assert not linalg.verify_linear_solve_enclosure(
        prepared, rhs, forged, rhs_radius=(1,), seed=rhs
    )
