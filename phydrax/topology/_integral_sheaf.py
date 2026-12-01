#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import operator
from collections.abc import Sequence
from typing import final, NamedTuple

import equinox as eqx
import numpy as np

from .._fingerprint import canonical_fingerprint, LazyCanonicalSequence
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..algebraic._exact_integer import _IntegerWork, _SmithTrace
from ..discretization import CellComplexTopology
from ..typing import checked
from ._advanced import _cellular_sheaf_occurrences, _validate_sheaf_restriction_shape
from ._integer import _apply_integer_bounded, ExactIntegerCOO
from ._integral import _chain_smith, _ChainSmith, _smith_torsion, _smith_work
from ._resources import (
    TopologyReductionEvidence,
    TopologyResourceError,
    TopologyResourcePolicy,
)


_ALGORITHM = "phydrax-integral-sheaf-chain-smith"
_COEFFICIENT_ID = "Z"


def _integer(value: int, /) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(
            "Integral sheaf ranks and coefficients must be integers, not bools."
        )
    try:
        return operator.index(value)
    except TypeError as error:
        raise TypeError(
            "Integral sheaf ranks and coefficients must be integers."
        ) from error


def _hex_vector(values: tuple[int, ...], /) -> LazyCanonicalSequence:
    return LazyCanonicalSequence(lambda: map(hex, values))


@final
class IntegralSheafRestriction(StrictModule, NonTrainableState):
    """One integer restriction from the lower to the upper stalk of an occurrence.

    ``degree`` identifies the upper cell degree and ``occurrence`` is the zero-based
    storage slot of its oriented incidence relation. Coefficients are in the original
    stalk bases (upper rows, lower columns), before the incidence sign is applied.
    An empty nested sequence denotes zero rows with columns inferred from the stalk.
    """

    degree: int = eqx.field(static=True)
    occurrence: int = eqx.field(static=True)
    coefficients: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    column_count: int | None = eqx.field(static=True)

    def __init__(
        self,
        degree: int,
        occurrence: int,
        coefficients: Sequence[Sequence[int]] | np.ndarray,
        /,
    ) -> None:
        degree_ = _integer(degree)
        occurrence_ = _integer(occurrence)
        if degree_ < 1 or occurrence_ < 0:
            raise ValueError(
                "Restriction degree must be positive and occurrence nonnegative."
            )
        if isinstance(coefficients, np.ndarray):
            if coefficients.ndim != 2:
                raise ValueError("Integral sheaf restrictions must be rank-two matrices.")
            width: int | None = coefficients.shape[1]
        else:
            width = len(coefficients[0]) if len(coefficients) else None
        rows = tuple(tuple(_integer(value) for value in row) for row in coefficients)
        if any(len(row) != width for row in rows):
            raise ValueError("Integral sheaf restrictions must be rectangular.")
        self.degree = degree_
        self.occurrence = occurrence_
        self.coefficients = rows
        self.column_count = width


@final
class IntegralSheafGenerator(StrictModule, NonTrainableState):
    """An original-coordinate cocycle, with a preimage of its finite-order multiple."""

    representative: tuple[int, ...] = eqx.field(static=True)
    order: int | None = eqx.field(static=True)
    coboundary_preimage: tuple[int, ...] | None = eqx.field(static=True)


@final
class IntegralSheafCohomologyDegree(StrictModule, NonTrainableState):
    """Free and torsion generators and exact Smith replay data for one degree.

    Each entry of ``coordinates`` is ``(active cell ID, stalk basis index)``.
    Coordinates follow cell storage order and then increasing fiber index.
    Generators are free first, then in invariant-factor order. A preimage is in
    the preceding degree's coordinate order. Both Smith traces contain elementary
    operations encoded as ``(kind, target, source, multiplier)``: kinds 0–4 are
    row swap, column swap, row add, column add, and row negate, respectively.
    """

    degree: int = eqx.field(static=True)
    coordinate_id: str = eqx.field(static=True)
    coordinates: tuple[tuple[int, int], ...] = eqx.field(static=True)
    free_rank: int = eqx.field(static=True)
    torsion_invariants: tuple[int, ...] = eqx.field(static=True)
    generators: tuple[IntegralSheafGenerator, ...]
    outgoing_operations: _SmithTrace = eqx.field(static=True)
    quotient_operations: _SmithTrace = eqx.field(static=True)


@final
class IntegralSheafCohomologyResult(StrictModule, NonTrainableState):
    """Source-bound cohomology over Z of a finite declared cellular stalk system."""

    degrees: tuple[IntegralSheafCohomologyDegree, ...]
    evidence: TopologyReductionEvidence
    source_id: str = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def degree(self, degree: int, /) -> IntegralSheafCohomologyDegree:
        index = _integer(degree)
        if not 0 <= index < len(self.degrees):
            raise KeyError(
                f"No integral sheaf cohomology result exists in degree {index}."
            )
        return self.degrees[index]


class _CochainLayout(NamedTuple):
    coordinate_id: str
    coordinates: tuple[tuple[int, int], ...]
    ranks: tuple[int, ...]
    offsets: tuple[int, ...]


def _layouts(
    topology: CellComplexTopology,
    stalk_ranks: Sequence[Sequence[int] | np.ndarray],
    policy: TopologyResourcePolicy,
    work: _IntegerWork,
    /,
) -> tuple[_CochainLayout, ...]:
    if len(stalk_ranks) != len(topology.entity_sets):
        raise ValueError("Integral sheaf requires one stalk rank per cell slot.")
    slots = sum(entity.count for entity in topology.entity_sets)
    if slots > policy.max_cells:
        raise TopologyResourceError("Integral sheaf cell slots exceed max_cells.")
    work.charge(slots + len(topology.entity_sets))
    layouts: list[_CochainLayout] = []
    total = 0
    max_coordinates = min(policy.max_cells, np.iinfo(np.int32).max)
    for degree, (entities, raw_ranks) in enumerate(
        zip(topology.entity_sets, stalk_ranks, strict=True)
    ):
        if (isinstance(raw_ranks, np.ndarray) and raw_ranks.ndim != 1) or len(
            raw_ranks
        ) != entities.count:
            raise ValueError("Integral sheaf requires one stalk rank per cell slot.")
        coordinates: list[tuple[int, int]] = []
        active_stalks: list[tuple[int, int]] = []
        offsets: list[int] = []
        ranks: list[int] = []
        for cell_id, active, value in zip(
            np.asarray(entities.entity_ids),
            np.asarray(entities.active_mask),
            raw_ranks,
            strict=True,
        ):
            rank = _integer(value)
            if rank < 0:
                raise ValueError("Integral sheaf stalk ranks must be nonnegative.")
            ranks.append(rank if active else 0)
            offsets.append(len(coordinates) if active else -1)
            if active:
                total += rank
                if total > max_coordinates:
                    raise TopologyResourceError(
                        "Integral sheaf fiber coordinates exceed max_cells or COO index range."
                    )
                work.charge(rank)
                label = int(cell_id)
                active_stalks.append((label, rank))
                coordinates.extend((label, index) for index in range(rank))
        identifier = canonical_fingerprint(
            {
                "kind": "integral-sheaf-cochain-coordinates",
                "topology": topology.topology_id,
                "entities": entities.entity_set_id,
                "degree": degree,
                "stalks": active_stalks,
            }
        )
        layouts.append(
            _CochainLayout(identifier, tuple(coordinates), tuple(ranks), tuple(offsets))
        )
    return tuple(layouts)


class _CochainSystem(NamedTuple):
    source_id: str
    layouts: tuple[_CochainLayout, ...]
    differentials: tuple[ExactIntegerCOO, ...]
    contributions: int


def _compile_system(
    topology: CellComplexTopology,
    stalk_ranks: Sequence[Sequence[int] | np.ndarray],
    restrictions: Sequence[IntegralSheafRestriction],
    policy: TopologyResourcePolicy,
    work: _IntegerWork,
    /,
) -> _CochainSystem:
    slots = sum(incidence.relation.capacity for incidence in topology.incidences)
    if len(restrictions) > slots:
        raise ValueError(
            "Integral sheaf restrictions must address distinct active occurrences."
        )
    work.charge(slots + len(restrictions))
    work.workspace(slots * 4 + len(restrictions) * 2)
    by_occurrence: dict[tuple[int, int], IntegralSheafRestriction] = {}
    for restriction in restrictions:
        if not isinstance(restriction, IntegralSheafRestriction):
            raise TypeError(
                "Integral sheaf requires original IntegralSheafRestriction values."
            )
        key = (restriction.degree, restriction.occurrence)
        if key in by_occurrence:
            raise ValueError(
                "Integral sheaf requires exactly one restriction per active occurrence."
            )
        by_occurrence[key] = restriction
    layouts = _layouts(topology, stalk_ranks, policy, work)
    differentials = [
        ExactIntegerCOO.zero(
            len(layouts[0].coordinates),
            0,
            source_id=f"{topology.topology_id}:before-first-cochain-degree",
            target_id=layouts[0].coordinate_id,
        )
    ]
    occurrence_ids: list[str] = []
    contributions = 0
    for incidence in topology.incidences:
        source, target = layouts[incidence.degree - 1 : incidence.degree + 1]
        coefficients: dict[tuple[int, int], int] = {}
        for slot, lower, upper, sign in _cellular_sheaf_occurrences(incidence):
            source_offset, target_offset = source.offsets[lower], target.offsets[upper]
            if source_offset < 0 or target_offset < 0:
                continue
            restriction = by_occurrence.pop((incidence.degree, slot), None)
            if restriction is None:
                raise ValueError(
                    "Integral sheaf requires one restriction per active occurrence."
                )
            rows, columns = target.ranks[upper], source.ranks[lower]
            width = restriction.column_count
            _validate_sheaf_restriction_shape(
                (len(restriction.coefficients), columns if width is None else width),
                rows,
                columns,
            )
            work.charge(rows * (1 + columns))
            for row, values in enumerate(restriction.coefficients, start=target_offset):
                for column, value in enumerate(values, start=source_offset):
                    if not value:
                        continue
                    contributions += 1
                    if contributions > policy.max_boundary_nonzeros:
                        raise TopologyResourceError(
                            "Integral restrictions exceed max_boundary_nonzeros before accumulation."
                        )
                    work.charge(2)
                    work.integer(value)
                    key = (row, column)
                    updated = work.integer(coefficients.get(key, 0) + sign * value)
                    if updated:
                        coefficients[key] = updated
                    elif key in coefficients:
                        del coefficients[key]
            occurrence_ids.append(
                canonical_fingerprint(
                    {
                        "degree": incidence.degree,
                        "slot": slot,
                        "lower": lower,
                        "upper": upper,
                        "sign": sign,
                        "shape": (rows, columns),
                        "restriction": LazyCanonicalSequence(
                            lambda: map(_hex_vector, restriction.coefficients)
                        ),
                    }
                )
            )
        differentials.append(
            ExactIntegerCOO(
                len(target.coordinates),
                len(source.coordinates),
                np.fromiter(
                    (row for row, _ in coefficients),
                    dtype=np.int32,
                    count=len(coefficients),
                ),
                np.fromiter(
                    (column for _, column in coefficients),
                    dtype=np.int32,
                    count=len(coefficients),
                ),
                tuple(coefficients.values()),
                source_id=source.coordinate_id,
                target_id=target.coordinate_id,
            )
        )
    if by_occurrence:
        raise ValueError(
            "Integral sheaf restrictions must address only active occurrences."
        )
    differentials.append(
        ExactIntegerCOO.zero(
            0,
            len(layouts[-1].coordinates),
            source_id=layouts[-1].coordinate_id,
            target_id=f"{topology.topology_id}:after-last-cochain-degree",
        )
    )
    return _CochainSystem(
        canonical_fingerprint(
            {
                "kind": "integral-sheaf-input",
                "topology": topology.topology_id,
                "coordinates": tuple(layout.coordinate_id for layout in layouts),
                "restrictions": occurrence_ids,
                "differentials": tuple(value.matrix_id for value in differentials),
            }
        ),
        layouts,
        tuple(differentials),
        contributions,
    )


def _dense_apply(
    matrix: np.ndarray, vector: tuple[int, ...], work: _IntegerWork, /
) -> tuple[int, ...]:
    rows, columns = matrix.shape
    work.charge(rows * (1 + 2 * columns))
    result: list[int] = []
    for row in range(rows):
        total = 0
        for column, value in enumerate(vector):
            if value:
                term = work.product(int(matrix[row, column]), value)
                total = work.integer(total + term)
        result.append(total)
    return tuple(result)


def _generators(
    reduction: _ChainSmith,
    outgoing: ExactIntegerCOO,
    incoming: ExactIntegerCOO,
    work: _IntegerWork,
    remaining: int,
    /,
) -> tuple[tuple[IntegralSheafGenerator, ...], int]:
    outer, quotient = reduction
    kernel = outer.right[:, outer.rank :]
    kernel_rank = kernel.shape[1]
    free = kernel_rank - quotient.rank
    torsion = sum(quotient.diagonal[index, index] > 1 for index in range(quotient.rank))
    entries = (free + torsion) * outgoing.column_count + torsion * incoming.column_count
    if entries > remaining:
        raise TopologyResourceError(
            "Integral sheaf generators exceed max_representative_entries."
        )
    left_inverse, right_inverse = quotient.left_inverse, outer.right_inverse
    if left_inverse is None or right_inverse is None:
        raise RuntimeError(
            "Integral sheaf reduction did not track its inverse transforms."
        )
    work.charge(entries + quotient.rank)
    generators = []
    indexes = tuple(range(quotient.rank, kernel_rank)) + tuple(
        index for index in range(quotient.rank) if quotient.diagonal[index, index] > 1
    )
    for index in indexes:
        representative = _dense_apply(
            kernel, tuple(int(value) for value in left_inverse[:, index]), work
        )
        if any(_apply_integer_bounded(outgoing, representative, work)):
            raise ValueError("Integral sheaf representative is not a cocycle.")
        # In these coordinates the image is generated by d_i e_i. Checking e_i,
        # not only an annihilating multiple in the source, proves exact order.
        kernel_coordinates = _dense_apply(right_inverse, representative, work)
        quotient_coordinates = _dense_apply(
            quotient.left, kernel_coordinates[outer.rank :], work
        )
        work.charge(len(kernel_coordinates) + len(quotient_coordinates))
        if any(kernel_coordinates[: outer.rank]) or any(
            value != int(position == index)
            for position, value in enumerate(quotient_coordinates)
        ):
            raise ValueError(
                "Integral sheaf representative has incorrect quotient coordinates."
            )
        order = None
        preimage = None
        if index < quotient.rank:
            order = int(quotient.diagonal[index, index])
            preimage = tuple(int(value) for value in quotient.right[:, index])
            work.charge(len(representative))
            multiple = tuple(work.product(order, value) for value in representative)
            if multiple != _apply_integer_bounded(incoming, preimage, work):
                raise ValueError(
                    "Integral sheaf coboundary preimage does not prove the multiple."
                )
        generators.append(IntegralSheafGenerator(representative, order, preimage))
    return tuple(generators), entries


def _result_id(
    source_id: str,
    evidence: TopologyReductionEvidence,
    degrees: tuple[IntegralSheafCohomologyDegree, ...],
    /,
) -> str:
    def operations(trace: _SmithTrace) -> LazyCanonicalSequence:
        return LazyCanonicalSequence(lambda: ((a, b, c, hex(d)) for a, b, c, d in trace))

    def degree_payload(
        degree: IntegralSheafCohomologyDegree,
    ) -> dict[str, int | str | LazyCanonicalSequence]:
        return {
            "degree": degree.degree,
            "coordinates": degree.coordinate_id,
            "free_rank": degree.free_rank,
            "torsion": _hex_vector(degree.torsion_invariants),
            "generators": LazyCanonicalSequence(
                lambda: (
                    (
                        _hex_vector(generator.representative),
                        None if generator.order is None else hex(generator.order),
                        None
                        if generator.coboundary_preimage is None
                        else _hex_vector(generator.coboundary_preimage),
                    )
                    for generator in degree.generators
                )
            ),
            "outgoing_operations": operations(degree.outgoing_operations),
            "quotient_operations": operations(degree.quotient_operations),
        }

    return canonical_fingerprint(
        {
            "kind": "integral-sheaf-cohomology-result",
            "source": source_id,
            "evidence": evidence.evidence_id,
            "degrees": LazyCanonicalSequence(lambda: map(degree_payload, degrees)),
        }
    )


def _reduce_system(
    system: _CochainSystem,
    policy: TopologyResourcePolicy,
    work: _IntegerWork,
    /,
    *,
    replay: tuple[IntegralSheafCohomologyDegree, ...] | None = None,
) -> tuple[tuple[IntegralSheafCohomologyDegree, ...], int]:
    result = []
    total = 0
    for degree, layout in enumerate(system.layouts):
        incoming, outgoing = system.differentials[degree : degree + 2]
        traces = (
            None
            if replay is None
            else (replay[degree].outgoing_operations, replay[degree].quotient_operations)
        )
        smith = _chain_smith(
            outgoing, incoming, policy, work, representatives=True, traces=traces
        )
        generators, count = _generators(
            smith, outgoing, incoming, work, policy.max_representative_entries - total
        )
        total += count
        result.append(
            IntegralSheafCohomologyDegree(
                degree,
                layout.coordinate_id,
                layout.coordinates,
                len(layout.coordinates) - smith.outgoing.rank - smith.quotient.rank,
                _smith_torsion(smith.quotient),
                generators,
                smith.outgoing.trace if traces is None else traces[0],
                smith.quotient.trace if traces is None else traces[1],
            )
        )
        del smith
    return tuple(result), total


@checked
def compute_integral_sheaf_cohomology(
    topology: CellComplexTopology,
    stalk_ranks: Sequence[Sequence[int] | np.ndarray],
    restrictions: Sequence[IntegralSheafRestriction],
    /,
    *,
    resources: TopologyResourcePolicy | None = None,
) -> IntegralSheafCohomologyResult:
    """Compute exact integral cellular cohomology with free stalks and typed restrictions.

    Supply a rank per cell slot and one original integral restriction per active
    occurrence, independent of sequence order. Inactive cells and routes do not
    contribute. A nonzero consecutive composition raises ``ValueError``; a resource
    refusal raises ``TopologyResourceError``. Neither case returns a result.
    """
    policy = TopologyResourcePolicy() if resources is None else resources
    work = _smith_work(policy)
    system = _compile_system(topology, stalk_ranks, restrictions, policy, work)
    degrees, representatives = _reduce_system(system, policy, work)
    evidence = TopologyReductionEvidence(
        _ALGORITHM,
        _COEFFICIENT_ID,
        {
            "boundary_nonzeros": sum(
                matrix.nonzero_count for matrix in system.differentials
            ),
            "signed_contributions": system.contributions,
            "operations": work.operations,
            "peak_coefficient_bits": work.peak_bits,
            "peak_dense_entries": work.peak_dense_entries,
            "smith_trace_entries": work.trace_entries,
            "representative_entries": representatives,
        },
    )
    return IntegralSheafCohomologyResult(
        degrees,
        evidence,
        system.source_id,
        _result_id(system.source_id, evidence, degrees),
    )


def verify_integral_sheaf_cohomology(
    topology: CellComplexTopology,
    stalk_ranks: Sequence[Sequence[int] | np.ndarray],
    restrictions: Sequence[IntegralSheafRestriction],
    result: IntegralSheafCohomologyResult,
    /,
    *,
    resources: TopologyResourcePolicy | None = None,
) -> bool:
    """Replay the exact elementary transforms and original-coordinate generator witnesses.

    Return false for a mismatched source or an invalid proof, without trusting a
    stored result identifier as mathematical evidence. Resource refusal raises
    ``TopologyResourceError`` instead of returning a mathematical verdict.
    """
    if not isinstance(topology, CellComplexTopology) or not isinstance(
        result, IntegralSheafCohomologyResult
    ):
        return False
    policy = TopologyResourcePolicy() if resources is None else resources
    work = _smith_work(policy)
    try:
        system = _compile_system(topology, stalk_ranks, restrictions, policy, work)
        if result.source_id != system.source_id or len(result.degrees) != len(
            system.layouts
        ):
            return False
        if not all(
            isinstance(value, IntegralSheafCohomologyDegree)
            and isinstance(value.outgoing_operations, tuple)
            and isinstance(value.quotient_operations, tuple)
            for value in result.degrees
        ):
            return False
        evidence = result.evidence
        if not (
            isinstance(evidence, TopologyReductionEvidence)
            and evidence.algorithm == _ALGORITHM
            and evidence.coefficient_id == _COEFFICIENT_ID
            and evidence.exact
            and evidence.verified
        ):
            return False
        degrees, _ = _reduce_system(system, policy, work, replay=result.degrees)
        return degrees == result.degrees and result.result_id == _result_id(
            system.source_id, evidence, degrees
        )
    except (ValueError, TypeError, IndexError):
        return False


__all__ = [
    "compute_integral_sheaf_cohomology",
    "IntegralSheafCohomologyDegree",
    "IntegralSheafCohomologyResult",
    "IntegralSheafGenerator",
    "IntegralSheafRestriction",
    "verify_integral_sheaf_cohomology",
]
