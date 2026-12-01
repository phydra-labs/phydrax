#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import NamedTuple

import equinox as eqx

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..algebraic._exact_integer import (
    _IntegerWork,
    _smith_reduce,
    _SmithReduction,
    _SmithTrace,
)
from ._complex import CellSubcomplex, compact_boundary
from ._integer import ExactIntegerCOO
from ._resources import TopologyResourceError, TopologyResourcePolicy


class IntegralHomologyDegree(StrictModule, NonTrainableState):
    """Free rank and positive torsion invariant factors in one degree."""

    degree: int = eqx.field(static=True)
    free_rank: int = eqx.field(static=True)
    torsion_invariants: tuple[int, ...] = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def __init__(self, degree: int, free_rank: int, torsion: Sequence[int], /) -> None:
        values = tuple(abs(int(value)) for value in torsion if abs(int(value)) > 1)
        if int(free_rank) < 0:
            raise ValueError("Integral homology free rank must be non-negative.")
        if any(right % left for left, right in zip(values[:-1], values[1:], strict=True)):
            raise ValueError("Integral torsion invariant factors must divide successors.")
        self.degree = int(degree)
        self.free_rank = int(free_rank)
        self.torsion_invariants = values
        self.result_id = canonical_fingerprint(
            {
                "kind": "integral-homology-degree",
                "degree": int(degree),
                "free_rank": int(free_rank),
                "torsion": list(values),
            }
        )


class IntegralHomologyResult(StrictModule, NonTrainableState):
    """Exact integral homology invariants computed with unimodular transforms."""

    degrees: tuple[IntegralHomologyDegree, ...]
    source_id: str = eqx.field(static=True)
    backend: str = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def __init__(
        self,
        degrees: Iterable[IntegralHomologyDegree],
        /,
        *,
        source_id: str,
        backend: str,
    ) -> None:
        values = tuple(degrees)
        self.degrees = values
        self.source_id = str(source_id)
        self.backend = str(backend)
        self.result_id = canonical_fingerprint(
            {
                "kind": "integral-homology-result",
                "source": self.source_id,
                "backend": self.backend,
                "degrees": [value.result_id for value in values],
            }
        )

    def degree(self, degree: int, /) -> IntegralHomologyDegree:
        for value in self.degrees:
            if value.degree == int(degree):
                return value
        raise KeyError(f"No integral homology result exists in degree {degree}.")


def _smith_work(policy: TopologyResourcePolicy, /) -> _IntegerWork:
    return _IntegerWork(
        policy.max_reduction_entries,
        policy.max_operations,
        policy.max_rational_bit_length,
        TopologyResourceError,
    )


class _ChainSmith(NamedTuple):
    outgoing: _SmithReduction
    quotient: _SmithReduction


def _chain_smith(
    outgoing: ExactIntegerCOO,
    incoming: ExactIntegerCOO,
    policy: TopologyResourcePolicy,
    work: _IntegerWork,
    /,
    *,
    representatives: bool = False,
    traces: tuple[_SmithTrace, _SmithTrace] | None = None,
) -> _ChainSmith:
    """Reduce ker(outgoing)/im(incoming), with both maps in source coordinates."""
    p, n, m = outgoing.row_count, outgoing.column_count, incoming.column_count
    if incoming.row_count != n or incoming.target_id != outgoing.source_id:
        raise ValueError(
            "Consecutive integer differentials have incompatible coordinates."
        )
    # Two input arrays and the outgoing diagonal, left, right and inverse transforms.
    base = 2 * p * n + n * m + p**2 + 2 * n**2
    work.workspace(base)
    work.charge(p * n + n * m + outgoing.nonzero_count + incoming.nonzero_count)
    out = _smith_reduce(
        outgoing.dense(resources=policy),
        work=work,
        right_inverse=True,
        record=representatives and traces is None,
        replay=traces[0] if traces is not None else None,
    )
    inverse = out.right_inverse
    if inverse is None:
        raise RuntimeError("Integer kernel reduction did not track its right inverse.")
    kernel = n - out.rank
    # The transformed incoming array, quotient diagonal, and quotient transforms.
    generator_workspace = 5 * n + 2 * p + 2 * m if representatives else 0
    work.workspace(
        base
        + n * m
        + kernel * m
        + (1 + representatives) * kernel**2
        + m**2
        + generator_workspace
    )
    transformed = work.matmul(inverse, incoming.dense(resources=policy))
    work.charge(out.rank * m)
    if any(transformed[: out.rank, :].flat):
        raise ValueError("Nonzero consecutive integer differential composition.")
    quotient = _smith_reduce(
        transformed[out.rank :, :],
        work=work,
        left_inverse=representatives,
        record=representatives and traces is None,
        replay=traces[1] if traces is not None else None,
    )
    return _ChainSmith(out, quotient)


def _smith_torsion(reduction: _SmithReduction, /) -> tuple[int, ...]:
    return tuple(
        int(reduction.diagonal[index, index])
        for index in range(reduction.rank)
        if reduction.diagonal[index, index] > 1
    )


def compute_integral_homology(
    complex: CellSubcomplex,
    /,
    *,
    resources: TopologyResourcePolicy | None = None,
) -> IntegralHomologyResult:
    """Compute exact free ranks and torsion via chain-compatible Smith transforms."""
    policy = TopologyResourcePolicy() if resources is None else resources
    counts = complex.layout.counts
    if sum(counts) > policy.max_cells:
        raise TopologyResourceError("Integral homology exceeds max_cells.")
    work = _smith_work(policy)
    results = []
    boundary = ExactIntegerCOO.from_boundary(compact_boundary(complex, 0))
    nonzeros = boundary.nonzero_count
    for degree, count in enumerate(counts):
        if degree < complex.max_degree:
            incoming = ExactIntegerCOO.from_boundary(
                compact_boundary(complex, degree + 1)
            )
        else:
            incoming = ExactIntegerCOO.zero(
                count,
                0,
                source_id=f"{complex.subcomplex_id}:degree:{degree + 1}",
                target_id=boundary.source_id,
            )
        nonzeros += incoming.nonzero_count
        if nonzeros > policy.max_boundary_nonzeros:
            raise TopologyResourceError(
                "Integral homology exceeds max_boundary_nonzeros."
            )
        outgoing, quotient = _chain_smith(boundary, incoming, policy, work)
        results.append(
            IntegralHomologyDegree(
                degree,
                count - outgoing.rank - quotient.rank,
                _smith_torsion(quotient),
            )
        )
        del outgoing, quotient
        boundary = incoming
    return IntegralHomologyResult(
        results,
        source_id=complex.subcomplex_id,
        backend="phydrax-exact-smith-normal-decomposition",
    )


__all__ = [
    "IntegralHomologyDegree",
    "IntegralHomologyResult",
    "compute_integral_homology",
]
