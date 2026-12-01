#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Global-block PMP compilation, half-line SOS certificates, and bound studies."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from itertools import pairwise
from typing import Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ...linalg._exact_proof_resources import ExactProofResourceError, ExactProofResources
from ...linalg._exact_psd import certify_exact_psd, ExactPSDCertificate, verify_exact_psd
from ...typing import checked
from ._global_blocks import PreparedGlobalScalarBlocks
from ._pmp import (
    _parse_decimal,
    ConformalPolynomialMatrixProgram,
    DampedRationalPrefactor,
    PolynomialMatrixBlock,
)


BootstrapCertificateStatus: TypeAlias = Literal[
    "certified", "conditional", "numerical-candidate", "inconclusive"
]
NavigatorStatus: TypeAlias = Literal["converged", "inconclusive", "empty"]

type PMPBlockProofStatus = Literal[
    "proved", "coefficient-disagreement", "gram-refuted", "resource-refused"
]
type BootstrapPromotionGate = Literal[
    "receipt",
    "polynomial-positivity",
    "resources",
    "prefactor",
    "normalization",
    "objective",
    "primal-dual-gap",
    "block-error",
    "spin-tail",
]


class GlobalBlockPMPPlan(StrictModule):
    """Finite polynomial frontend for prepared global-block derivatives."""

    blocks: PreparedGlobalScalarBlocks
    minimum_dimensions: tuple[float, ...] = eqx.field(static=True)
    maximum_dimensions: tuple[float, ...] = eqx.field(static=True)
    polynomial_degree: int = eqx.field(static=True)
    sample_count: int = eqx.field(static=True)
    significant_digits: int = eqx.field(static=True)
    maximum_fit_error: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        blocks: PreparedGlobalScalarBlocks,
        minimum_dimensions: Sequence[float],
        maximum_dimensions: Sequence[float],
        /,
        *,
        polynomial_degree: int,
        sample_count: int,
        significant_digits: int = 17,
        maximum_fit_error: float = 1e-6,
    ) -> None:
        minimum = tuple(float(value) for value in minimum_dimensions)
        maximum = tuple(float(value) for value in maximum_dimensions)
        degree = int(polynomial_degree)
        samples = int(sample_count)
        digits = int(significant_digits)
        error = float(maximum_fit_error)
        if len(minimum) != len(blocks.plan.spins) or len(maximum) != len(minimum):
            raise ValueError("One dimension interval is required per prepared spin.")
        if any(
            not math.isfinite(left)
            or not math.isfinite(right)
            or left >= right
            or left <= blocks._unitarity_bound(spin)
            for left, right, spin in zip(minimum, maximum, blocks.plan.spins, strict=True)
        ):
            raise ValueError("PMP dimension intervals must lie above unitarity.")
        if degree < 0 or samples < degree + 2 or digits < 8 or error <= 0.0:
            raise ValueError("Polynomial fitting controls are invalid.")
        content = {
            "kind": "global-block-pmp-plan",
            "blocks": blocks.prepared_id,
            "minimum_dimensions": minimum,
            "maximum_dimensions": maximum,
            "polynomial_degree": degree,
            "sample_count": samples,
            "significant_digits": digits,
            "maximum_fit_error": error,
        }
        self.blocks = blocks
        self.minimum_dimensions = minimum
        self.maximum_dimensions = maximum
        self.polynomial_degree = degree
        self.sample_count = samples
        self.significant_digits = digits
        self.maximum_fit_error = error
        self.plan_id = canonical_fingerprint(content)


class GlobalBlockPMPFitEvidence(StrictModule):
    """Sampled fit evidence for the published polynomials; not an error bound.

    ``maximum_relative_errors`` holds, per spin, the exact residual of the
    published decimal polynomials against the block table at the fit nodes,
    relative to ``max(1, |block|)`` and rounded upward. Off-node block error is
    not measured. ``maximum_publication_deviations`` holds, per spin, an exact
    Bernstein-range bound on ``|published - unrounded fit|`` over the whole gap
    interval, rounded upward.
    """

    maximum_relative_errors: Array
    maximum_publication_deviations: Array
    sample_dimensions: Array
    finite: Array
    accepted: Array
    evidence_id: str = eqx.field(static=True)


class CompiledGlobalBlockPMP(StrictModule):
    plan: GlobalBlockPMPPlan
    program: ConformalPolynomialMatrixProgram
    evidence: GlobalBlockPMPFitEvidence
    compiled_id: str = eqx.field(static=True)


def compile_global_blocks_to_pmp(plan: GlobalBlockPMPPlan, /) -> CompiledGlobalBlockPMP:
    """Fit each prepared derivative component on a declared compact gap interval.

    The fit evidence is sampled at the fit nodes; a certified bootstrap result
    still requires a caller-supplied ``block_error_bound``.
    """
    from ...discretization._coordinate_enclosure import polynomial_bounds
    from ...geometry._rational import fraction_up

    if not isinstance(plan, GlobalBlockPMPPlan):
        raise TypeError("plan must be GlobalBlockPMPPlan.")
    blocks: list[PolynomialMatrixBlock] = []
    errors: list[float] = []
    deviations: list[float] = []
    dimensions_by_spin: list[np.ndarray] = []
    functional_count = (
        len(plan.blocks.plan.derivative_orders)
        * plan.blocks.plan.evaluation_points.shape[0]
    )
    for spin, minimum, maximum in zip(
        plan.blocks.plan.spins,
        plan.minimum_dimensions,
        plan.maximum_dimensions,
        strict=True,
    ):
        chebyshev_nodes = np.cos(
            np.pi * (np.arange(plan.sample_count) + 0.5) / plan.sample_count
        )
        dimensions = minimum + 0.5 * (maximum - minimum) * (1.0 + chebyshev_nodes)
        dimensions.sort()
        coordinate = dimensions - minimum
        table = np.stack(
            [
                np.asarray(plan.blocks.derivative_table(value, spin)).reshape(-1)
                for value in dimensions
            ],
            axis=0,
        )
        if table.shape != (plan.sample_count, functional_count):
            raise ValueError("Prepared block derivative table changed frontend shape.")
        if not np.all(np.isfinite(table)):
            raise ValueError("Global-block derivative table is not finite.")
        polynomials: list[tuple[str, ...]] = []
        offsets = tuple(Fraction(value) - Fraction(minimum) for value in dimensions)
        width = Fraction(maximum) - Fraction(minimum)
        residual = Fraction(0)
        deviation = Fraction(0)
        for functional in range(functional_count):
            coefficients = np.polynomial.polynomial.polyfit(
                coordinate,
                table[:, functional],
                plan.polynomial_degree,
            )
            published = tuple(
                format(float(value), f".{plan.significant_digits}g")
                for value in coefficients
            )
            polynomials.append(published)
            exact = tuple(Fraction(value) for value in published)
            for offset, sample in zip(
                offsets, table[:, functional].tolist(), strict=True
            ):
                value = Fraction(0)
                for coefficient in reversed(exact):
                    value = value * offset + coefficient
                target = Fraction(sample)
                residual = max(residual, abs(target - value) / max(1, abs(target)))
            lower, upper = polynomial_bounds(
                {
                    (power,): (coefficient - Fraction(fitted)) * width**power
                    for power, (coefficient, fitted) in enumerate(
                        zip(exact, coefficients.tolist(), strict=True)
                    )
                },
                "box",
                1,
            )
            deviation = max(deviation, Fraction(-lower), Fraction(upper))
        errors.append(fraction_up(residual))
        deviations.append(fraction_up(deviation))
        dimensions_by_spin.append(dimensions)
        blocks.append(
            PolynomialMatrixBlock(
                DampedRationalPrefactor("1", "1"),
                (((tuple(polynomials)),),),
                sample_points=tuple(
                    format(float(value - minimum), f".{plan.significant_digits}g")
                    for value in dimensions
                ),
                sample_scalings=("1",) * plan.sample_count,
                reduced_sample_scalings=("1",) * plan.sample_count,
            )
        )
    accepted = bool(np.all(np.asarray(errors) <= plan.maximum_fit_error))
    if not accepted:
        raise ValueError("Global-block polynomial fit exceeds maximum_fit_error.")
    objective = ("0",) * functional_count
    normalization = ("1",) + ("0",) * (functional_count - 1)
    program = ConformalPolynomialMatrixProgram(
        objective,
        normalization,
        tuple(blocks),
        frontend_id=plan.plan_id,
        frontend_precision_bits=math.ceil(plan.significant_digits * math.log2(10.0)),
    )
    sample_table = np.stack(dimensions_by_spin, axis=0)
    evidence_id = canonical_fingerprint(
        {
            "kind": "global-block-pmp-fit-evidence",
            "plan": plan.plan_id,
            "errors": errors,
            "publication_deviations": deviations,
            "sample_dimensions": array_tree_fingerprint(sample_table),
        }
    )
    evidence = GlobalBlockPMPFitEvidence(
        maximum_relative_errors=jnp.asarray(errors),
        maximum_publication_deviations=jnp.asarray(deviations),
        sample_dimensions=jnp.asarray(sample_table),
        finite=jnp.asarray(np.all(np.isfinite(sample_table))),
        accepted=jnp.asarray(accepted),
        evidence_id=evidence_id,
    )
    compiled_id = canonical_fingerprint(
        {
            "kind": "compiled-global-block-pmp",
            "plan": plan.plan_id,
            "pmp": program.pmp_id,
            "evidence": evidence_id,
        }
    )
    return CompiledGlobalBlockPMP(
        plan=plan,
        program=program,
        evidence=evidence,
        compiled_id=compiled_id,
    )


type _RationalMatrix = tuple[tuple[Fraction, ...], ...]

_ZERO = Fraction(0)


def _canonical_decimal(value: Decimal, /) -> str:
    # Decimal.normalize() can round according to the ambient context.
    if value.is_zero():
        return "0"
    parts = value.as_tuple()
    digits = "".join(map(str, parts.digits))
    significant = digits.rstrip("0")
    exponent = int(parts.exponent) + len(digits) - len(significant)
    sign = "-" if parts.sign else ""
    return f"{sign}{significant}e{exponent}" if exponent else f"{sign}{significant}"


def _canonical_gram(
    matrix: Sequence[Sequence[str]], /, *, name: str
) -> tuple[tuple[str, ...], ...]:
    if not matrix or any(len(row) != len(matrix) for row in matrix):
        raise ValueError(f"{name} must be nonempty and square.")
    result = tuple(
        tuple(_canonical_decimal(_parse_decimal(value, name=name)[1]) for value in row)
        for row in matrix
    )
    if any(
        result[row][column] != result[column][row]
        for row in range(len(result))
        for column in range(row)
    ):
        raise ValueError("SOS Gram matrices must be exactly symmetric.")
    return result


def _sos_witness_id(
    constant: tuple[tuple[str, ...], ...],
    linear: tuple[tuple[str, ...], ...],
    dimension: int,
    /,
) -> str:
    return canonical_fingerprint(
        {
            "kind": "exact-half-line-sos-witness",
            "constant_gram": constant,
            "linear_gram": linear,
            "matrix_dimension": dimension,
        }
    )


@dataclass(frozen=True, slots=True)
class HalfLineSOSWitness:
    """Supplied exact-decimal Gram matrices in power-major monomial order."""

    constant_gram: tuple[tuple[str, ...], ...]
    linear_gram: tuple[tuple[str, ...], ...]
    matrix_dimension: int
    witness_id: str

    def __init__(
        self,
        constant_gram: Sequence[Sequence[str]],
        linear_gram: Sequence[Sequence[str]],
        /,
        *,
        matrix_dimension: int = 1,
    ) -> None:
        constant = _canonical_gram(constant_gram, name="constant_gram")
        linear = _canonical_gram(linear_gram, name="linear_gram")
        dimension = int(matrix_dimension)
        if dimension < 1 or len(constant) % dimension or len(linear) % dimension:
            raise ValueError("SOS Gram dimensions must contain complete matrix blocks.")
        object.__setattr__(self, "constant_gram", constant)
        object.__setattr__(self, "linear_gram", linear)
        object.__setattr__(self, "matrix_dimension", dimension)
        object.__setattr__(
            self, "witness_id", _sos_witness_id(constant, linear, dimension)
        )


@dataclass(frozen=True, slots=True)
class PMPCoefficientDisagreement:
    """An exact source-minus-witness coefficient at a zero-based matrix entry."""

    row: int
    column: int
    power: int
    difference: Fraction


@dataclass(frozen=True, slots=True)
class PMPBlockContinuumEvidence:
    """Proof, refutation of the supplied representation, or resource refusal."""

    block_index: int
    block_id: str
    witness: HalfLineSOSWitness
    constant_proof: ExactPSDCertificate | None
    linear_proof: ExactPSDCertificate | None
    disagreement: PMPCoefficientDisagreement | None
    status: PMPBlockProofStatus
    refusal_reason: str | None


@dataclass(frozen=True, slots=True)
class PMPContinuumCertificate:
    """Receipt for polynomial-part positivity on the closed half-line."""

    pmp_id: str
    functional: tuple[str, ...]
    blocks: tuple[PMPBlockContinuumEvidence, ...]
    certificate_id: str

    @property
    def continuum_positive(self) -> bool:
        """The stored polynomial-part claim; call the verifier before using it."""
        return bool(self.blocks) and all(
            block.status == "proved" for block in self.blocks
        )


def _exact_decimal(
    value: str, resources: ExactProofResources, /, *, name: str
) -> Decimal:
    resources.require_workspace(len(value))
    return _parse_decimal(value, name=name)[1]


def _gram_fractions(
    matrix: tuple[tuple[str, ...], ...], resources: ExactProofResources, /
) -> _RationalMatrix:
    def exact_entry(value: str) -> Fraction:
        parsed = _exact_decimal(value, resources, name="SOS Gram entry")
        rational = resources.fraction(parsed)
        if _canonical_decimal(parsed) != value:
            raise ValueError("SOS Gram entries must use their canonical exact text.")
        return rational

    return tuple(tuple(exact_entry(value) for value in row) for row in matrix)


def _exact_grams(
    witness: HalfLineSOSWitness,
    dimension: int,
    resources: ExactProofResources,
    /,
) -> tuple[_RationalMatrix, _RationalMatrix]:
    if dimension < 1 or witness.matrix_dimension != dimension:
        raise ValueError("SOS witness matrix dimension does not match its block.")
    constant, linear = witness.constant_gram, witness.linear_gram
    for matrix in (constant, linear):
        size = len(matrix)
        resources.require_dimension(size)
        if not size or size % dimension or any(len(row) != size for row in matrix):
            raise ValueError("SOS Gram shape does not match its matrix dimension.")
    resources.require_workspace(len(constant) ** 2 + len(linear) ** 2)
    if witness.witness_id != _sos_witness_id(constant, linear, dimension):
        raise ValueError("SOS witness identity does not match its Gram matrices.")
    return _gram_fractions(constant, resources), _gram_fractions(linear, resources)


def _coefficient_disagreement(
    block: PolynomialMatrixBlock,
    functional: tuple[Fraction, ...],
    constant: _RationalMatrix,
    linear: _RationalMatrix,
    resources: ExactProofResources,
    /,
) -> PMPCoefficientDisagreement | None:
    dimension = len(block.polynomials)
    constant_order = len(constant) // dimension
    linear_order = len(linear) // dimension
    workspace = len(functional) + len(constant) ** 2 + len(linear) ** 2
    source_terms = sum(
        len(polynomial)
        for row in block.polynomials
        for entry in row
        for polynomial in entry
    )
    resources.require_workspace(workspace + source_terms)
    for row, entries in enumerate(block.polynomials):
        for column, entry in enumerate(entries):
            count = max(max(map(len, entry)), 2 * constant_order - 1, 2 * linear_order)
            resources.require_workspace(workspace + count)
            differences = [_ZERO] * count
            for weight, polynomial in zip(functional, entry, strict=True):
                for power, value in enumerate(polynomial):
                    term = resources.multiply(weight, resources.fraction(value))
                    differences[power] = resources.add(differences[power], term)
            # The monomial basis orders (power, component). Both (p, q) and
            # (q, p) contribute; they are not interchangeable for matrix entries.
            for gram, order, shift in (
                (constant, constant_order, 0),
                (linear, linear_order, 1),
            ):
                for left in range(order):
                    gram_row = gram[left * dimension + row]
                    for right in range(order):
                        power = left + right + shift
                        differences[power] = resources.subtract(
                            differences[power], gram_row[right * dimension + column]
                        )
            for power, difference in enumerate(differences):
                if difference:
                    return PMPCoefficientDisagreement(row, column, power, difference)
    return None


def _proof_status(
    constant: ExactPSDCertificate,
    linear: ExactPSDCertificate,
    disagreement: PMPCoefficientDisagreement | None,
    /,
) -> PMPBlockProofStatus:
    if not constant.positive_semidefinite or not linear.positive_semidefinite:
        return "gram-refuted"
    return "proved" if disagreement is None else "coefficient-disagreement"


def _prove_block(
    index: int,
    block: PolynomialMatrixBlock,
    witness: HalfLineSOSWitness,
    functional: tuple[Fraction, ...],
    resources: ExactProofResources,
    /,
) -> PMPBlockContinuumEvidence:
    constant_proof = linear_proof = None
    disagreement = None
    refusal = None
    try:
        constant, linear = _exact_grams(witness, len(block.polynomials), resources)
        constant_proof = certify_exact_psd(constant, resources=resources)
        linear_proof = certify_exact_psd(linear, resources=resources)
        disagreement = _coefficient_disagreement(
            block, functional, constant, linear, resources
        )
        status = _proof_status(constant_proof, linear_proof, disagreement)
    except ExactProofResourceError as error:
        status = "resource-refused"
        refusal = str(error)
    return PMPBlockContinuumEvidence(
        index,
        block.block_id,
        witness,
        constant_proof,
        linear_proof,
        disagreement,
        status,
        refusal,
    )


def _rational_record(value: Fraction, /) -> tuple[str, str]:
    return hex(value.numerator), hex(value.denominator)


def _block_evidence_record(evidence: PMPBlockContinuumEvidence, /) -> dict[str, object]:
    disagreement = evidence.disagreement
    return {
        "block_index": evidence.block_index,
        "block_id": evidence.block_id,
        "witness_id": evidence.witness.witness_id,
        "constant_proof": (
            evidence.constant_proof.certificate_id if evidence.constant_proof else None
        ),
        "linear_proof": (
            evidence.linear_proof.certificate_id if evidence.linear_proof else None
        ),
        "disagreement": (
            (
                disagreement.row,
                disagreement.column,
                disagreement.power,
                _rational_record(disagreement.difference),
            )
            if disagreement is not None
            else None
        ),
        "status": evidence.status,
        "refusal_reason": evidence.refusal_reason,
    }


def _continuum_certificate_id(
    pmp_id: str,
    functional: tuple[str, ...],
    blocks: tuple[PMPBlockContinuumEvidence, ...],
    /,
) -> str:
    return canonical_fingerprint(
        {
            "kind": "pmp-polynomial-part-continuum-certificate",
            "pmp_id": pmp_id,
            "functional": functional,
            "blocks": [_block_evidence_record(evidence) for evidence in blocks],
        }
    )


def _declared_functional(
    program: ConformalPolynomialMatrixProgram,
    functional: Sequence[str],
    resources: ExactProofResources,
    /,
) -> tuple[str, ...]:
    if not isinstance(program, ConformalPolynomialMatrixProgram):
        raise TypeError("program must be ConformalPolynomialMatrixProgram.")
    if len(functional) != len(program.objective):
        raise ValueError("Functional dimension does not match the PMP.")
    resources.require_workspace(len(functional) + len(program.blocks))
    return tuple(str(value) for value in functional)


def _exact_functional(
    functional: tuple[str, ...], resources: ExactProofResources, /
) -> tuple[Fraction, ...]:
    return tuple(
        resources.fraction(_exact_decimal(value, resources, name="PMP functional"))
        for value in functional
    )


def certify_pmp_continuum_positivity(
    program: ConformalPolynomialMatrixProgram,
    functional: Sequence[str],
    witnesses: Sequence[HalfLineSOSWitness],
    /,
    *,
    resources: ExactProofResources = ExactProofResources(),
) -> PMPContinuumCertificate:
    """Prove exact SOS identities for the polynomial parts, not their prefactors."""
    declared = _declared_functional(program, functional, resources)
    if len(witnesses) != len(program.blocks) or any(
        not isinstance(witness, HalfLineSOSWitness) for witness in witnesses
    ):
        raise TypeError("One HalfLineSOSWitness is required per PMP block.")
    ordered = enumerate(zip(program.blocks, witnesses, strict=True))
    try:
        weights = _exact_functional(declared, resources)
    except ExactProofResourceError as error:
        refusal = str(error)
        blocks = tuple(
            PMPBlockContinuumEvidence(
                index,
                block.block_id,
                witness,
                None,
                None,
                None,
                "resource-refused",
                refusal,
            )
            for index, (block, witness) in ordered
        )
    else:
        blocks = tuple(
            _prove_block(index, block, witness, weights, resources)
            for index, (block, witness) in ordered
        )
    return PMPContinuumCertificate(
        program.pmp_id,
        declared,
        blocks,
        _continuum_certificate_id(program.pmp_id, declared, blocks),
    )


def _replay_block(
    index: int,
    block: PolynomialMatrixBlock,
    evidence: PMPBlockContinuumEvidence,
    weights: tuple[Fraction, ...],
    resources: ExactProofResources,
    /,
) -> bool:
    if (
        not isinstance(evidence, PMPBlockContinuumEvidence)
        or type(evidence.block_index) is not int
        or evidence.block_index != index
        or evidence.block_id != block.block_id
        or block.block_id != block._source_id()
        or evidence.status == "resource-refused"
        or evidence.refusal_reason is not None
        or not isinstance(evidence.witness, HalfLineSOSWitness)
        or not isinstance(evidence.constant_proof, ExactPSDCertificate)
        or not isinstance(evidence.linear_proof, ExactPSDCertificate)
    ):
        return False
    constant, linear = _exact_grams(evidence.witness, len(block.polynomials), resources)
    if not (
        verify_exact_psd(constant, evidence.constant_proof, resources=resources)
        and verify_exact_psd(linear, evidence.linear_proof, resources=resources)
    ):
        return False
    disagreement = _coefficient_disagreement(block, weights, constant, linear, resources)
    return evidence.disagreement == disagreement and evidence.status == _proof_status(
        evidence.constant_proof, evidence.linear_proof, disagreement
    )


def _replay_pmp_receipt(
    program: ConformalPolynomialMatrixProgram,
    declared: tuple[str, ...],
    certificate: PMPContinuumCertificate,
    resources: ExactProofResources,
    /,
) -> tuple[Fraction, ...] | None:
    if (
        certificate.pmp_id != program.pmp_id
        or certificate.functional != declared
        or not program.blocks
        or not isinstance(certificate.blocks, tuple)
        or len(certificate.blocks) != len(program.blocks)
        or program.pmp_id != program._source_id()
    ):
        return None
    try:
        weights = _exact_functional(declared, resources)
        for index, (block, evidence) in enumerate(
            zip(program.blocks, certificate.blocks, strict=True)
        ):
            if not _replay_block(index, block, evidence, weights, resources):
                return None
    except ExactProofResourceError:
        raise
    except (TypeError, ValueError):
        return None
    if certificate.certificate_id != _continuum_certificate_id(
        program.pmp_id, declared, certificate.blocks
    ):
        return None
    return weights


def verify_pmp_continuum_positivity(
    program: ConformalPolynomialMatrixProgram,
    functional: Sequence[str],
    certificate: PMPContinuumCertificate,
    /,
    *,
    resources: ExactProofResources = ExactProofResources(),
) -> bool:
    """Replay a proof or refutation against the original sources; never factor."""
    if not isinstance(certificate, PMPContinuumCertificate):
        raise TypeError("certificate must be PMPContinuumCertificate.")
    declared = _declared_functional(program, functional, resources)
    return _replay_pmp_receipt(program, declared, certificate, resources) is not None


def _pmp_dot(
    coefficients: tuple[str, ...],
    functional: tuple[Fraction, ...],
    resources: ExactProofResources,
    /,
) -> Fraction:
    total = _ZERO
    for coefficient, weight in zip(coefficients, functional, strict=True):
        total = resources.add(
            total, resources.multiply(weight, resources.fraction(coefficient))
        )
    return total


@dataclass(frozen=True, slots=True)
class CertifiedBootstrapResult:
    """Promotion result for a finite PMP objective or conditional external study."""

    status: BootstrapCertificateStatus
    bound: str
    normalization_value: Fraction | None
    objective_value: Fraction | None
    study_evidence_id: str | None
    primal_dual_gap: float
    maximum_primal_dual_gap: float
    block_error_bound: float
    maximum_block_error: float
    spin_tail_certified: bool
    failed_gates: tuple[BootstrapPromotionGate, ...]
    proof_refusal_reason: str | None
    certificate_id: str
    result_id: str


def certify_bootstrap_bound(
    program: ConformalPolynomialMatrixProgram,
    functional: Sequence[str],
    certificate: PMPContinuumCertificate,
    bound: str,
    /,
    *,
    primal_dual_gap: float,
    maximum_primal_dual_gap: float,
    block_error_bound: float,
    maximum_block_error: float,
    spin_tail_certified: bool,
    study_evidence_id: str | None = None,
    resources: ExactProofResources = ExactProofResources(),
) -> CertifiedBootstrapResult:
    """Replay finite-PMP feasibility and its objective, or report a conditional study."""
    if not isinstance(certificate, PMPContinuumCertificate):
        raise TypeError("certificate must be PMPContinuumCertificate.")
    raw_bound = str(bound)
    resources.require_workspace(len(raw_bound))
    bound_text, bound_value = _parse_decimal(raw_bound, name="Bootstrap bound")
    declared = _declared_functional(program, functional, resources)
    if study_evidence_id is not None and (
        not study_evidence_id.strip()
        or study_evidence_id == certificate.certificate_id
        or study_evidence_id == program.pmp_id
    ):
        raise ValueError("An external study claim needs an independent evidence ID.")
    if not isinstance(spin_tail_certified, bool):
        raise TypeError("spin_tail_certified must be bool.")
    gap = float(primal_dual_gap)
    maximum_gap = float(maximum_primal_dual_gap)
    error = float(block_error_bound)
    maximum_error = float(maximum_block_error)
    if any(
        not math.isfinite(value) or value < 0
        for value in (gap, maximum_gap, error, maximum_error)
    ):
        raise ValueError("Bootstrap error controls must be finite and non-negative.")

    status: BootstrapCertificateStatus = "inconclusive"
    failed: list[BootstrapPromotionGate] = []
    normalization = objective = None
    refusal = None
    try:
        weights = _replay_pmp_receipt(program, declared, certificate, resources)
        if weights is None:
            failed.append("receipt")
        elif not certificate.continuum_positive:
            failed.append("polynomial-positivity")
        else:
            status = "numerical-candidate"
            normalization = _pmp_dot(program.normalization, weights, resources)
            if normalization != 1:
                failed.append("normalization")
            if not all(
                block.prefactor._positive_on_closed_half_line()
                for block in program.blocks
            ):
                failed.append("prefactor")
            if study_evidence_id is None:
                objective = _pmp_dot(program.objective, weights, resources)
                if objective != resources.fraction(bound_value):
                    failed.append("objective")
    except ExactProofResourceError as proof_error:
        failed.append("resources")
        refusal = str(proof_error)
    if gap > maximum_gap:
        failed.append("primal-dual-gap")
    if error > maximum_error:
        failed.append("block-error")
    if not spin_tail_certified:
        failed.append("spin-tail")
    if not failed:
        status = "certified" if study_evidence_id is None else "conditional"

    content = {
        "kind": "source-replayed-bootstrap-result",
        "status": status,
        "pmp_id": program.pmp_id,
        "functional": declared,
        "bound": bound_text,
        "normalization_value": (
            _rational_record(normalization) if normalization is not None else None
        ),
        "objective_value": _rational_record(objective) if objective is not None else None,
        "study_evidence_id": study_evidence_id,
        "primal_dual_gap": gap,
        "maximum_primal_dual_gap": maximum_gap,
        "block_error_bound": error,
        "maximum_block_error": maximum_error,
        "spin_tail_certified": spin_tail_certified,
        "failed_gates": failed,
        "proof_refusal_reason": refusal,
        "certificate_id": certificate.certificate_id,
    }
    return CertifiedBootstrapResult(
        status,
        bound_text,
        normalization,
        objective,
        study_evidence_id,
        gap,
        maximum_gap,
        error,
        maximum_error,
        spin_tail_certified,
        tuple(failed),
        refusal,
        certificate.certificate_id,
        canonical_fingerprint(content),
    )


@dataclass(frozen=True, slots=True)
class BootstrapNavigatorLevel:
    derivative_order: int
    spin_cutoff: int
    coordinates: tuple[float, ...]
    navigator_values: tuple[float, ...]
    level_id: str

    def __init__(
        self,
        derivative_order: int,
        spin_cutoff: int,
        coordinates: Sequence[float],
        navigator_values: Sequence[float],
        /,
    ) -> None:
        derivative = int(derivative_order)
        spin = int(spin_cutoff)
        points = tuple(float(value) for value in coordinates)
        values = tuple(float(value) for value in navigator_values)
        if derivative < 1 or spin < 0 or len(points) < 2 or len(points) != len(values):
            raise ValueError("Navigator level dimensions are invalid.")
        if tuple(sorted(points)) != points or len(set(points)) != len(points):
            raise ValueError("Navigator coordinates must be unique and increasing.")
        if not all(math.isfinite(value) for value in (*points, *values)):
            raise ValueError("Navigator coordinates and values must be finite.")
        content = {
            "kind": "bootstrap-navigator-level",
            "derivative_order": derivative,
            "spin_cutoff": spin,
            "coordinates": points,
            "navigator_values": values,
        }
        object.__setattr__(self, "derivative_order", derivative)
        object.__setattr__(self, "spin_cutoff", spin)
        object.__setattr__(self, "coordinates", points)
        object.__setattr__(self, "navigator_values", values)
        object.__setattr__(self, "level_id", canonical_fingerprint(content))


@dataclass(frozen=True, slots=True)
class BootstrapNavigatorStudy:
    status: NavigatorStatus
    intervals: tuple[tuple[float, float], ...]
    nested: bool
    final_width: float
    study_id: str


def analyze_bootstrap_navigator(
    levels: Sequence[BootstrapNavigatorLevel],
    /,
    *,
    maximum_final_width: float,
) -> BootstrapNavigatorStudy:
    """Audit nested one-dimensional feasible islands across truncation levels."""

    levels_ = tuple(levels)
    if not levels_ or any(
        not isinstance(value, BootstrapNavigatorLevel) for value in levels_
    ):
        raise TypeError("levels must contain BootstrapNavigatorLevel values.")
    if tuple((value.derivative_order, value.spin_cutoff) for value in levels_) != tuple(
        sorted((value.derivative_order, value.spin_cutoff) for value in levels_)
    ):
        raise ValueError("Navigator levels must be ordered by truncation coordinates.")
    intervals: list[tuple[float, float]] = []
    for level in levels_:
        feasible = tuple(
            coordinate
            for coordinate, value in zip(
                level.coordinates,
                level.navigator_values,
                strict=True,
            )
            if value <= 0.0
        )
        if not feasible:
            content = {
                "kind": "bootstrap-navigator-study",
                "levels": [value.level_id for value in levels_],
                "status": "empty",
            }
            return BootstrapNavigatorStudy(
                "empty",
                tuple(intervals),
                False,
                math.inf,
                canonical_fingerprint(content),
            )
        intervals.append((min(feasible), max(feasible)))
    nested = all(
        current[0] >= previous[0] and current[1] <= previous[1]
        for previous, current in pairwise(intervals)
    )
    final_width = intervals[-1][1] - intervals[-1][0]
    status: NavigatorStatus = (
        "converged"
        if nested and final_width <= float(maximum_final_width)
        else "inconclusive"
    )
    content = {
        "kind": "bootstrap-navigator-study",
        "levels": [value.level_id for value in levels_],
        "status": status,
        "intervals": intervals,
        "nested": nested,
        "final_width": final_width,
        "maximum_final_width": float(maximum_final_width),
    }
    return BootstrapNavigatorStudy(
        status,
        tuple(intervals),
        nested,
        final_width,
        canonical_fingerprint(content),
    )


__all__ = [
    "BootstrapCertificateStatus",
    "BootstrapNavigatorLevel",
    "BootstrapNavigatorStudy",
    "BootstrapPromotionGate",
    "CertifiedBootstrapResult",
    "CompiledGlobalBlockPMP",
    "GlobalBlockPMPFitEvidence",
    "GlobalBlockPMPPlan",
    "HalfLineSOSWitness",
    "NavigatorStatus",
    "PMPBlockContinuumEvidence",
    "PMPBlockProofStatus",
    "PMPCoefficientDisagreement",
    "PMPContinuumCertificate",
    "analyze_bootstrap_navigator",
    "certify_bootstrap_bound",
    "certify_pmp_continuum_positivity",
    "compile_global_blocks_to_pmp",
    "verify_pmp_continuum_positivity",
]
