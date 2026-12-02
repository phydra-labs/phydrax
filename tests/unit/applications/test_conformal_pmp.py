#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


import json
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from typing import NoReturn

import numpy as np
import pytest

from phydrax.applications import conformal_bootstrap as cb
from phydrax.applications.conformal_bootstrap import (
    _certified_frontend,
    audit_pmp_samples,
    ConformalPolynomialMatrixProgram,
    DampedRationalPrefactor,
    parse_sdpb_output,
    parse_sdpb_vector,
    PolynomialMatrixBlock,
    reconstruct_pmp_functional,
)
from phydrax.linalg import ExactProofResourceError, ExactProofResources


def _program() -> ConformalPolynomialMatrixProgram:
    block = PolynomialMatrixBlock(
        DampedRationalPrefactor("0.3678794411714423215955", "1"),
        (
            (
                (
                    ("1", "0", "0", "0", "1"),
                    ("0", "0", "1", "0", "0.0833333333333333333333"),
                ),
            ),
        ),
        sample_points=("0", "1"),
        sample_scalings=("1", "1"),
        reduced_sample_scalings=("1", "1"),
    )
    return ConformalPolynomialMatrixProgram(
        ("0", "-1"),
        ("1", "0"),
        (block,),
        frontend_id="independent-polynomial-fixture",
        frontend_precision_bits=256,
    )


def test_conformal_pmp_serialization_preserves_exact_decimal_payload() -> None:
    program = _program()
    record = json.loads(program.to_json_bytes())
    assert record["objective"] == ["0", "-1"]
    polynomial = record["PositiveMatrixWithPrefactorArray"][0]["polynomials"][0][0][1]
    assert polynomial[-1] == "0.0833333333333333333333"
    source_payload = json.dumps(
        {
            "kind": "conformal-polynomial-matrix-program",
            "record": record,
            "frontend_id": program.frontend_id,
            "frontend_precision_bits": program.frontend_precision_bits,
            "maximum_decimal_bytes": program.maximum_decimal_bytes,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    assert program.pmp_id == sha256(source_payload.encode("ascii")).hexdigest()


def test_conformal_pmp_rejects_nonsymmetric_blocks() -> None:
    prefactor = DampedRationalPrefactor("0.5", "1")
    with pytest.raises(ValueError, match="symmetric"):
        PolynomialMatrixBlock(
            prefactor,
            (
                ((("1",),), (("2",),)),
                ((("3",),), (("1",),)),
            ),
        )


def test_finite_pmp_audit_reports_only_sampled_positive_semidefiniteness() -> None:
    program = _program()
    # ty: ignore[invalid-argument-type]
    accepted = audit_pmp_samples(program, (1.0, 0.0), (0.0, 0.5, 1.0))
    assert bool(accepted.accepted)
    np.testing.assert_allclose(accepted.normalization_residual, 0.0)
    assert "not-continuum" in accepted.claim
    # ty: ignore[invalid-argument-type]
    rejected = audit_pmp_samples(program, (1.0, -24.0), (1.0,))
    assert not bool(rejected.positive_semidefinite)
    assert not bool(rejected.accepted)
    output = (
        b'terminateReason = "found primal-dual optimal solution";\n'
        b"primalObjective = 1.840265763132049246688;\n"
        b"dualObjective = 1.840265763132049246687;\n"
        b"dualityGap = 3.5e-31;\n"
        b"primalError = 8.0e-136;\n"
        b"dualError = 3.6e-131;\n"
    )
    summary = parse_sdpb_output(output)
    assert summary.terminate_reason == "found primal-dual optimal solution"
    assert summary.duality_gap == "3.5e-31"


def test_sdpb_dual_vector_reconstructs_functional_and_refuses_incomplete_report() -> None:
    free = parse_sdpb_vector(b"1 1\n-1.840265763132049246688\n")
    functional = reconstruct_pmp_functional(_program(), free)
    assert functional == ("1", "-1.840265763132049246688")
    with pytest.raises(ValueError, match="exactly one"):
        parse_sdpb_output(b'terminateReason = "maxIterations exceeded";\n')
    with pytest.raises(ValueError, match="payload size"):
        parse_sdpb_vector(b"2 1\n1\n")


def _scalar_sos_program(
    polynomial: tuple[str, ...],
    /,
    *,
    poles: tuple[str, ...] = (),
    normalization: str = "1",
) -> ConformalPolynomialMatrixProgram:
    return ConformalPolynomialMatrixProgram(
        ("0.25",),
        (normalization,),
        (
            PolynomialMatrixBlock(
                DampedRationalPrefactor("0.5", "1", poles), (((polynomial,),),)
            ),
        ),
        frontend_id="exact-scalar-control",
        frontend_precision_bits=128,
    )


def _promote(
    program: ConformalPolynomialMatrixProgram,
    functional: tuple[str, ...],
    receipt: cb.PMPContinuumCertificate,
    /,
    *,
    bound: str = "0.25",
    gap: float = 0.0,
    block_error: float = 0.0,
    spin_tail: bool = True,
    study_evidence_id: str | None = None,
    resources: ExactProofResources = ExactProofResources(),
) -> cb.CertifiedBootstrapResult:
    return cb.certify_bootstrap_bound(
        program,
        functional,
        receipt,
        bound,
        primal_dual_gap=gap,
        maximum_primal_dual_gap=1e-8,
        block_error_bound=block_error,
        maximum_block_error=1e-8,
        spin_tail_certified=spin_tail,
        study_evidence_id=study_evidence_id,
        resources=resources,
    )


def _reseal(receipt: cb.PMPContinuumCertificate, /) -> cb.PMPContinuumCertificate:
    return replace(
        receipt,
        certificate_id=_certified_frontend._continuum_certificate_id(
            receipt.pmp_id, receipt.functional, receipt.blocks
        ),
    )


def test_exact_sos_rejects_subtolerance_negative_tail_and_forgery() -> None:
    program = _scalar_sos_program(("1", "-1e-41"))
    functional = ("1",)
    witness = cb.HalfLineSOSWitness((("1",),), (("0",),))
    receipt = cb.certify_pmp_continuum_positivity(program, functional, (witness,))
    block = receipt.blocks[0]

    assert 1 + Fraction("-1e-41") * (2 * 10**41) == -1
    assert block.status == "coefficient-disagreement"
    assert block.disagreement == cb.PMPCoefficientDisagreement(
        0, 0, 1, Fraction("-1e-41")
    )
    assert block.constant_proof is not None and block.constant_proof.positive_semidefinite
    assert block.linear_proof is not None and block.linear_proof.positive_semidefinite
    assert cb.verify_pmp_continuum_positivity(program, functional, receipt)
    assert not receipt.continuum_positive
    refused = _promote(program, functional, receipt)
    assert refused.status == "inconclusive"
    assert refused.failed_gates == ("polynomial-positivity",)

    forged = _reseal(
        replace(receipt, blocks=(replace(block, status="proved", disagreement=None),))
    )
    assert forged.certificate_id != receipt.certificate_id
    assert forged.continuum_positive
    assert not cb.verify_pmp_continuum_positivity(program, functional, forged)
    assert _promote(program, functional, forged).failed_gates == ("receipt",)


def _matrix_sos_program(off_diagonal_linear: str, /) -> ConformalPolynomialMatrixProgram:
    # With functional (1, 1/2), block zero is u(x)u(x)^T + x w w^T,
    # u(x) = (1 + x, 2 + 3x), w = (1, 2). Block one is 2I.
    prefactor = DampedRationalPrefactor("1", "1")
    off_diagonal = (("2", off_diagonal_linear, "3"), ("0", "2"))
    diagonal = (("1",), ("2",))
    zero = (("0",), ("0",))
    return ConformalPolynomialMatrixProgram(
        ("0.125", "0.25"),
        ("0", "2"),
        (
            PolynomialMatrixBlock(
                prefactor,
                (
                    ((("1", "2", "1", "0"), ("0", "2")), off_diagonal),
                    (off_diagonal, (("4", "15", "9"), ("0", "2"))),
                ),
            ),
            PolynomialMatrixBlock(prefactor, ((diagonal, zero), (zero, diagonal))),
        ),
        frontend_id="ordered-matrix-control",
        frontend_precision_bits=128,
    )


def test_exact_sos_replays_components_and_ordered_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    program = _matrix_sos_program("6")
    functional = ("1", "0.5")
    witnesses = (
        cb.HalfLineSOSWitness(
            (
                ("1", "2", "1", "3"),
                ("2", "4", "2", "6"),
                ("1", "2", "1", "3"),
                ("3", "6", "3", "9"),
            ),
            (("1", "2"), ("2", "4")),
            matrix_dimension=2,
        ),
        cb.HalfLineSOSWitness(
            (("2", "0"), ("0", "2")),
            (("0", "0"), ("0", "0")),
            matrix_dimension=2,
        ),
    )
    receipt = cb.certify_pmp_continuum_positivity(program, functional, witnesses)
    first, second = receipt.blocks
    assert receipt.continuum_positive
    assert first.constant_proof is not None
    assert len(first.constant_proof.factor_rows) == 1
    assert abs(Fraction(witnesses[0].constant_gram[0][1])) > Fraction(
        witnesses[0].constant_gram[0][0]
    )

    def unexpected_factorization(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("The consumer must replay the original proof, not refactor.")

    monkeypatch.setattr(
        _certified_frontend, "certify_exact_psd", unexpected_factorization
    )
    assert cb.verify_pmp_continuum_positivity(program, functional, receipt)
    missing_proof = _reseal(
        replace(receipt, blocks=(replace(first, constant_proof=None), second))
    )
    assert missing_proof.continuum_positive
    assert not cb.verify_pmp_continuum_positivity(program, functional, missing_proof)
    result = _promote(program, functional, receipt, bound="0.2500")
    assert result.status == "certified"
    assert result.normalization_value == 1
    assert result.objective_value == Fraction(1, 4)
    assert not cb.verify_pmp_continuum_positivity(program, ("1", "0.75"), receipt)
    assert not cb.verify_pmp_continuum_positivity(program, ("1.0", "0.5"), receipt)
    assert _promote(program, ("1", "0.75"), receipt).failed_gates == ("receipt",)

    swapped = _reseal(
        replace(
            receipt,
            blocks=(
                replace(second, block_index=0, block_id=first.block_id),
                replace(first, block_index=1, block_id=second.block_id),
            ),
        )
    )
    assert swapped.certificate_id != receipt.certificate_id
    assert not cb.verify_pmp_continuum_positivity(program, functional, swapped)

    changed = _matrix_sos_program("6.0000000000000000000000000000000000000001")
    assert changed.pmp_id != program.pmp_id
    assert not cb.verify_pmp_continuum_positivity(changed, functional, receipt)
    resealed = _reseal(
        replace(
            receipt,
            pmp_id=changed.pmp_id,
            blocks=(replace(first, block_id=changed.blocks[0].block_id), second),
        )
    )
    assert resealed.certificate_id != receipt.certificate_id
    assert not cb.verify_pmp_continuum_positivity(changed, functional, resealed)
    assert _promote(changed, functional, resealed).failed_gates == ("receipt",)


def test_exact_sos_negative_gram_refutes_only_supplied_representation() -> None:
    program = _scalar_sos_program(("1",))
    functional = ("1",)
    # The x^2 terms 1 - 1/2 - 1/2 cancel, but the Gram is indefinite.
    indefinite = cb.HalfLineSOSWitness(
        (("1", "0", "-0.5"), ("0", "1", "0"), ("-0.5", "0", "0")),
        (("0",),),
    )
    receipt = cb.certify_pmp_continuum_positivity(program, functional, (indefinite,))
    evidence = receipt.blocks[0]
    assert evidence.status == "gram-refuted"
    assert evidence.disagreement is None
    assert evidence.constant_proof is not None
    direction = evidence.constant_proof.negative_direction
    assert direction is not None
    assert (
        sum(
            left * Fraction(value) * right
            for left, row in zip(direction, indefinite.constant_gram, strict=True)
            for value, right in zip(row, direction, strict=True)
        )
        < 0
    )
    assert cb.verify_pmp_continuum_positivity(program, functional, receipt)
    assert _promote(program, functional, receipt).status == "inconclusive"

    witness = cb.HalfLineSOSWitness((("1.000",),), (("-0.00",),))
    normalized = cb.HalfLineSOSWitness((("1",),), (("0",),))
    assert witness.witness_id == normalized.witness_id
    positive = cb.certify_pmp_continuum_positivity(program, functional, (witness,))
    assert positive.continuum_positive
    assert positive.certificate_id != receipt.certificate_id


@pytest.mark.parametrize("value", ("NaN", "Infinity", "-Infinity"))
def test_exact_sos_rejects_nonfinite_witness_or_functional(value: str) -> None:
    with pytest.raises(ValueError, match="finite"):
        cb.HalfLineSOSWitness(((value,),), (("0",),))
    program = _scalar_sos_program(("1",))
    witness = cb.HalfLineSOSWitness((("1",),), (("0",),))
    with pytest.raises(ValueError, match="finite"):
        cb.certify_pmp_continuum_positivity(program, (value,), (witness,))


def test_exact_sos_resource_refusal_is_not_a_refutation() -> None:
    program = _scalar_sos_program(("1", "4", "4"))
    functional = ("1",)
    witness = cb.HalfLineSOSWitness((("1", "2"), ("2", "4")), (("0",),))
    restricted = ExactProofResources(max_dimension=1)
    refused = cb.certify_pmp_continuum_positivity(
        program, functional, (witness,), resources=restricted
    )
    assert refused.blocks[0].status == "resource-refused"
    assert refused.blocks[0].refusal_reason
    assert not refused.continuum_positive
    assert not cb.verify_pmp_continuum_positivity(program, functional, refused)
    proved = cb.certify_pmp_continuum_positivity(program, functional, (witness,))
    with pytest.raises(ExactProofResourceError):
        cb.verify_pmp_continuum_positivity(
            program, functional, proved, resources=restricted
        )
    result = _promote(program, functional, proved, resources=restricted)
    assert result.status == "inconclusive"
    assert result.failed_gates == ("resources",)
    assert result.proof_refusal_reason


def test_exact_pmp_promotion_checks_objective_normalization_and_independent_gates() -> (
    None
):
    functional = ("1",)
    witness = cb.HalfLineSOSWitness((("1",),), (("0",),))
    program = _scalar_sos_program(("1",), poles=("-1",))
    receipt = cb.certify_pmp_continuum_positivity(program, functional, (witness,))
    assert _promote(program, functional, receipt).status == "certified"
    assert _promote(program, functional, receipt, bound="2").failed_gates == (
        "objective",
    )
    assert _promote(program, functional, receipt, gap=1e-7).failed_gates == (
        "primal-dual-gap",
    )
    assert _promote(program, functional, receipt, block_error=1e-7).failed_gates == (
        "block-error",
    )
    assert _promote(program, functional, receipt, spin_tail=False).failed_gates == (
        "spin-tail",
    )
    conditional = _promote(
        program, functional, receipt, bound="2", study_evidence_id="independent-study"
    )
    assert conditional.status == "conditional"
    assert conditional.objective_value is None
    assert conditional.study_evidence_id == "independent-study"
    with pytest.raises(ValueError, match="independent evidence ID"):
        _promote(program, functional, receipt, study_evidence_id=receipt.certificate_id)

    unnormalized = _scalar_sos_program(("1",), normalization="2")
    receipt = cb.certify_pmp_continuum_positivity(unnormalized, functional, (witness,))
    assert cb.verify_pmp_continuum_positivity(unnormalized, functional, receipt)
    result = _promote(unnormalized, functional, receipt, spin_tail=False)
    assert result.status == "numerical-candidate"
    assert result.normalization_value == 2
    assert result.failed_gates == ("normalization", "spin-tail")


@pytest.mark.parametrize("pole", ("0", "2"))
def test_polynomial_certificate_does_not_certify_prefactor_at_pole(pole: str) -> None:
    program = _scalar_sos_program(("1",), poles=(pole,))
    functional = ("1",)
    witness = cb.HalfLineSOSWitness((("1",),), (("0",),))
    receipt = cb.certify_pmp_continuum_positivity(program, functional, (witness,))
    assert receipt.continuum_positive
    assert cb.verify_pmp_continuum_positivity(program, functional, receipt)
    assert program.blocks[0].prefactor.to_record()["poles"] == [pole]
    result = _promote(program, functional, receipt)
    assert result.status == "numerical-candidate"
    assert result.failed_gates == ("prefactor",)
