#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from numbers import Integral
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from .._array_archive import array_collection_digest
from .._fingerprint import canonical_fingerprint
from .._host_table_cache import host_table_cache, logical_table_bytes
from .._strict import StrictModule


def _spin(value: int) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise TypeError("Doubled SU2 spins must be integers.")
    result = int(value)
    if result < 0:
        raise ValueError("Doubled SU2 spins must be nonnegative integers.")
    return result


def su2_fusion(left: int, right: int, /) -> tuple[int, ...]:
    left_, right_ = _spin(left), _spin(right)
    return tuple(range(abs(left_ - right_), left_ + right_ + 1, 2))


def _triangle(left: int, right: int, output: int, /) -> bool:
    """Scalar fusion legality: triangle bounds and doubled-spin parity."""

    a, b, c = _spin(left), _spin(right), _spin(output)
    return abs(a - b) <= c <= a + b and (a + b + c) % 2 == 0


def _fact(value: int) -> int:
    return math.factorial(value) if value >= 0 else 0


class _SU2CouplingEntry(NamedTuple):
    """One exactly nonzero Condon--Shortley coefficient.

    The coefficient equals ``sign * sqrt(square)``; ``square`` is the exact
    rational square from Racah's closed form, so mathematical zeros are omitted
    by exact arithmetic rather than by a floating-point threshold.
    """

    left: int
    right: int
    output: int
    sign: int
    square: Fraction


@host_table_cache(
    max_entries=256,
    max_bytes=1048576,
    weight=lambda entries: sum(
        logical_table_bytes(
            (
                entry.left,
                entry.right,
                entry.output,
                entry.sign,
                entry.square.numerator,
                entry.square.denominator,
            )
        )
        for entry in entries
    ),
)
def _su2_clebsch_gordan_entries(
    left: int, right: int, output: int, /
) -> tuple[_SU2CouplingEntry, ...]:
    """Exact nonzero CG entries for doubled spins, ordered by projection index."""

    a, b, c = _spin(left), _spin(right), _spin(output)
    if not _triangle(a, b, c):
        raise ValueError("Requested SU2 fusion channel is forbidden.")
    x1 = (a + b - c) // 2
    x2 = (c + a - b) // 2
    x3 = (c - a + b) // 2
    triangle = Fraction(
        (c + 1) * _fact(x1) * _fact(x2) * _fact(x3), _fact((a + b + c) // 2 + 1)
    )
    entries: list[_SU2CouplingEntry] = []
    for ia, ma in enumerate(range(-a, a + 1, 2)):
        for ib, mb in enumerate(range(-b, b + 1, 2)):
            total_m = ma + mb
            if abs(total_m) > c or (total_m + c) % 2:
                continue
            projections = (
                _fact((c + total_m) // 2)
                * _fact((c - total_m) // 2)
                * _fact((a - ma) // 2)
                * _fact((a + ma) // 2)
                * _fact((b - mb) // 2)
                * _fact((b + mb) // 2)
            )
            total = Fraction(0)
            for k in range(x1 + 1):
                arguments = (
                    k,
                    x1 - k,
                    (a - ma) // 2 - k,
                    (b + mb) // 2 - k,
                    (c - b + ma) // 2 + k,
                    (c - a - mb) // 2 + k,
                )
                if any(value < 0 for value in arguments):
                    continue
                total += Fraction(
                    (-1) ** k, math.prod(_fact(value) for value in arguments)
                )
            if total == 0:
                continue
            entries.append(
                _SU2CouplingEntry(
                    left=ia,
                    right=ib,
                    output=(total_m + c) // 2,
                    sign=1 if total > 0 else -1,
                    square=triangle * projections * total * total,
                )
            )
    return tuple(entries)


def _exact_root(square: Fraction, /) -> float:
    return math.sqrt(square.numerator / square.denominator)


def su2_clebsch_gordan(left: int, right: int, output: int, /) -> Array:
    """Deterministic Condon--Shortley CG table for doubled spins.

    Entries are evaluated from exact rational squares, so accidentally
    vanishing projections are exact zeros. A forbidden fusion channel raises
    `ValueError` from scalar triangle/parity legality before the dense table is
    allocated.
    """

    a, b, c = _spin(left), _spin(right), _spin(output)
    entries = _su2_clebsch_gordan_entries(a, b, c)
    table = np.zeros((a + 1, b + 1, c + 1), dtype=np.float64)
    for entry in entries:
        table[entry.left, entry.right, entry.output] = entry.sign * _exact_root(
            entry.square
        )
    return jnp.asarray(table, dtype=jnp.float64)


def su2_wigner_3j(
    first: int,
    second: int,
    third: int,
    first_projection: int,
    second_projection: int,
    third_projection: int,
    /,
) -> float:
    """Condon--Shortley Wigner 3j symbol with doubled spins/projections."""

    a, b, c = map(_spin, (first, second, third))
    ma, mb, mc = map(int, (first_projection, second_projection, third_projection))
    if (
        not _triangle(a, b, c)
        or ma + mb + mc != 0
        or any(abs(value) > spin for value, spin in ((ma, a), (mb, b), (mc, c)))
        or any((value + spin) % 2 for value, spin in ((ma, a), (mb, b), (mc, c)))
    ):
        return 0.0
    cg = su2_clebsch_gordan(a, b, c)
    phase_exponent = (a - b - mc) // 2
    return float(
        ((-1.0) ** phase_exponent)
        * cg[(ma + a) // 2, (mb + b) // 2, (-mc + c) // 2]
        / math.sqrt(c + 1)
    )


def su2_wigner_3j_table(first: int, second: int, third: int, /) -> Array:
    """Return all projection-resolved Wigner 3j values in the native gauge."""

    a, b, c = map(_spin, (first, second, third))
    return jnp.asarray(
        tuple(
            tuple(
                tuple(su2_wigner_3j(a, b, c, ma, mb, mc) for mc in range(-c, c + 1, 2))
                for mb in range(-b, b + 1, 2)
            )
            for ma in range(-a, a + 1, 2)
        ),
        dtype=jnp.float64,
    )


def _delta(first: int, second: int, third: int) -> float:
    if not _triangle(first, second, third):
        return 0.0
    return math.sqrt(
        _fact((first + second - third) // 2)
        * _fact((first - second + third) // 2)
        * _fact((-first + second + third) // 2)
        / _fact((first + second + third) // 2 + 1)
    )


def su2_wigner_6j(
    first: int,
    second: int,
    third: int,
    fourth: int,
    fifth: int,
    sixth: int,
    /,
) -> float:
    """Racah finite-sum 6j symbol, all arguments doubled."""

    a, b, c, d, e, f = map(_spin, (first, second, third, fourth, fifth, sixth))
    prefactor = _delta(a, b, c) * _delta(a, e, f) * _delta(d, b, f) * _delta(d, e, c)
    if prefactor == 0.0:
        return 0.0
    x = ((a + b + c) // 2, (a + e + f) // 2, (d + b + f) // 2, (d + e + c) // 2)
    y = ((a + b + d + e) // 2, (a + c + d + f) // 2, (b + c + e + f) // 2)
    terms = []
    for z in range(max(x), min(y) + 1):
        denominator = math.prod(_fact(z - value) for value in x) * math.prod(
            _fact(value - z) for value in y
        )
        terms.append(((-1.0) ** z) * _fact(z + 1) / denominator)
    return prefactor * math.fsum(terms)


@host_table_cache(max_entries=512, max_bytes=1048576)
def _su2_recoupling_matrix_host(
    a: int, b: int, c: int, target: int, /
) -> tuple[tuple[int, ...], tuple[int, ...], np.ndarray]:
    left_channels = tuple(e for e in su2_fusion(a, b) if _triangle(e, c, target))
    right_channels = tuple(f for f in su2_fusion(b, c) if _triangle(a, f, target))
    matrix = np.zeros((len(left_channels), len(right_channels)), dtype=np.float64)
    if not matrix.size:
        return left_channels, right_channels, matrix
    phase = -1.0 if ((a + b + c + target) // 2) % 2 else 1.0
    for ie, e in enumerate(left_channels):
        for jf, f in enumerate(right_channels):
            matrix[ie, jf] = (
                phase
                * math.sqrt((e + 1) * (f + 1))
                * su2_wigner_6j(a, b, e, c, target, f)
            )
    return left_channels, right_channels, matrix


def su2_recoupling_matrix(
    first: int, second: int, third: int, total: int, /
) -> tuple[tuple[int, ...], tuple[int, ...], Array]:
    """F move from ((a b)e c)J to (a (b c)f)J via Racah 6j recoupling."""

    a, b, c, target = map(_spin, (first, second, third, total))
    left_channels, right_channels, matrix = _su2_recoupling_matrix_host(a, b, c, target)
    return left_channels, right_channels, jnp.asarray(matrix, dtype=jnp.float64)


def su2_f_symbol(
    first: int,
    second: int,
    third: int,
    total: int,
    left_channel: int,
    right_channel: int,
    /,
) -> Array:
    """Return one unitary F-move coefficient in the deterministic CG gauge."""

    a, b, c, target = map(_spin, (first, second, third, total))
    left, right, matrix = _su2_recoupling_matrix_host(a, b, c, target)
    if left_channel not in left or right_channel not in right:
        raise ValueError("Requested SU2 F-symbol channel is forbidden.")
    return jnp.asarray(
        matrix[left.index(left_channel), right.index(right_channel)],
        dtype=jnp.float64,
    )


def _su2_f_scalar(
    first: int,
    second: int,
    third: int,
    total: int,
    left_channel: int,
    right_channel: int,
    /,
) -> float:
    left, right, matrix = _su2_recoupling_matrix_host(first, second, third, total)
    if left_channel not in left or right_channel not in right:
        return 0.0
    return float(matrix[left.index(left_channel), right.index(right_channel)])


def _su2_f_value(
    first: int,
    second: int,
    third: int,
    total: int,
    left_channel: int,
    right_channel: int,
    /,
) -> Array:
    a, b, c, target = map(_spin, (first, second, third, total))
    return jnp.asarray(
        _su2_f_scalar(a, b, c, target, left_channel, right_channel),
        dtype=jnp.float64,
    )


def su2_pentagon_residual(
    first: int, second: int, third: int, fourth: int, total: int, /
) -> Array:
    """Compute the pentagon from five finite fusion-path bases and local F moves."""

    a, b, c, d, target = map(_spin, (first, second, third, fourth, total))
    tree_zero = tuple(
        (e, f)
        for e in su2_fusion(a, b)
        for f in su2_fusion(e, c)
        if _triangle(f, d, target)
    )
    tree_one = tuple(
        (g, f)
        for g in su2_fusion(b, c)
        for f in su2_fusion(a, g)
        if _triangle(f, d, target)
    )
    tree_two = tuple(
        (g, h)
        for g in su2_fusion(b, c)
        for h in su2_fusion(g, d)
        if _triangle(a, h, target)
    )
    tree_three = tuple(
        (i, h)
        for i in su2_fusion(c, d)
        for h in su2_fusion(b, i)
        if _triangle(a, h, target)
    )
    tree_four = tuple(
        (e, i)
        for e in su2_fusion(a, b)
        for i in su2_fusion(c, d)
        if _triangle(e, i, target)
    )
    zero_to_one = np.zeros((len(tree_one), len(tree_zero)), dtype=np.float64)
    for row, (g, f) in enumerate(tree_one):
        for col, (e, source_f) in enumerate(tree_zero):
            if f == source_f:
                zero_to_one[row, col] = _su2_f_scalar(a, b, c, f, e, g)
    one_to_two = np.zeros((len(tree_two), len(tree_one)), dtype=np.float64)
    for row, (g, h) in enumerate(tree_two):
        for col, (source_g, f) in enumerate(tree_one):
            if g == source_g:
                one_to_two[row, col] = _su2_f_scalar(a, g, d, target, f, h)
    two_to_three = np.zeros((len(tree_three), len(tree_two)), dtype=np.float64)
    for row, (i, h) in enumerate(tree_three):
        for col, (g, source_h) in enumerate(tree_two):
            if h == source_h:
                two_to_three[row, col] = _su2_f_scalar(b, c, d, h, g, i)
    zero_to_four = np.zeros((len(tree_four), len(tree_zero)), dtype=np.float64)
    for row, (e, i) in enumerate(tree_four):
        for col, (source_e, f) in enumerate(tree_zero):
            if e == source_e:
                zero_to_four[row, col] = _su2_f_scalar(e, c, d, target, f, i)
    four_to_three = np.zeros((len(tree_three), len(tree_four)), dtype=np.float64)
    for row, (i, h) in enumerate(tree_three):
        for col, (e, source_i) in enumerate(tree_four):
            if i == source_i:
                four_to_three[row, col] = _su2_f_scalar(a, b, i, target, e, h)
    first_path = (
        jnp.asarray(two_to_three) @ jnp.asarray(one_to_two) @ jnp.asarray(zero_to_one)
    )
    second_path = jnp.asarray(four_to_three) @ jnp.asarray(zero_to_four)
    return jnp.linalg.norm(first_path - second_path)


class SU2ReducedLeg(StrictModule):
    twice_spins: tuple[int, ...] = eqx.field(static=True)
    capacities: tuple[int, ...] = eqx.field(static=True)
    orientation: int = eqx.field(static=True)
    active_multiplicities: Array
    allocation_id: str = eqx.field(static=True)

    def __init__(
        self,
        twice_spins: Sequence[int],
        capacities: Sequence[int],
        /,
        *,
        orientation: int,
        active_multiplicities: ArrayLike | None = None,
    ) -> None:
        spins = tuple(_spin(value) for value in twice_spins)
        allocated = tuple(capacities)
        if not spins or len(spins) != len(allocated) or len(set(spins)) != len(spins):
            raise ValueError("SU2 spins and capacities must align uniquely.")
        if any(value < 1 for value in allocated):
            raise ValueError("SU2 capacities must be positive.")
        direction = int(orientation)
        if direction not in (-1, 1):
            raise ValueError("SU2 leg orientation must be +1 or -1.")
        active = jnp.asarray(
            allocated if active_multiplicities is None else active_multiplicities,
            dtype=jnp.int32,
        )
        if active.shape != (len(spins),):
            raise ValueError("One active multiplicity is required per SU2 spin.")
        active = eqx.error_if(
            active,
            jnp.any((active < 0) | (active > jnp.asarray(allocated))),
            "Active SU2 multiplicities exceed capacity.",
        )
        self.twice_spins, self.capacities, self.orientation = spins, allocated, direction
        self.active_multiplicities = active
        self.allocation_id = canonical_fingerprint(
            {
                "kind": "su2-reduced-leg",
                "spins": spins,
                "capacities": allocated,
                "orientation": direction,
            }
        )

    def dual(self) -> SU2ReducedLeg:
        return SU2ReducedLeg(
            self.twice_spins,
            self.capacities,
            orientation=-self.orientation,
            active_multiplicities=self.active_multiplicities,
        )


class SU2ReducedTensor(StrictModule):
    legs: tuple[SU2ReducedLeg, ...]
    sectors: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    blocks: tuple[Array, ...]
    total_twice_spin: int = eqx.field(static=True)
    tensor_id: str = eqx.field(static=True)

    def __init__(
        self,
        legs: Sequence[SU2ReducedLeg],
        sectors: Sequence[Sequence[int]],
        blocks: Sequence[ArrayLike],
        /,
        *,
        total_twice_spin: int = 0,
    ) -> None:
        legs_ = tuple(legs)
        sectors_ = tuple(tuple(sector) for sector in sectors)
        blocks_ = tuple(jnp.asarray(block) for block in blocks)
        target = _spin(total_twice_spin)
        if not legs_ or any(not isinstance(leg, SU2ReducedLeg) for leg in legs_):
            raise TypeError("SU2 reduced tensor legs are invalid.")
        if len(sectors_) != len(blocks_) or len(set(sectors_)) != len(sectors_):
            raise ValueError("SU2 sectors and blocks must align uniquely.")
        for sector, block in zip(sectors_, blocks_, strict=True):
            if len(sector) != len(legs_) or any(
                not 0 <= ordinal < len(leg.twice_spins)
                for ordinal, leg in zip(sector, legs_, strict=True)
            ):
                raise ValueError("SU2 sector ordinal is invalid.")
            expected = tuple(
                leg.capacities[ordinal]
                for leg, ordinal in zip(legs_, sector, strict=True)
            )
            if block.shape != expected:
                raise ValueError("SU2 reduced block shape differs from capacity.")
            reachable = {legs_[0].twice_spins[sector[0]]}
            for leg, ordinal in zip(legs_[1:], sector[1:], strict=True):
                reachable = {
                    result
                    for current in reachable
                    for result in su2_fusion(current, leg.twice_spins[ordinal])
                }
            if target not in reachable:
                raise ValueError("SU2 sector cannot fuse to the declared total spin.")
        self.legs, self.sectors, self.blocks, self.total_twice_spin = (
            legs_,
            sectors_,
            blocks_,
            target,
        )
        arrays = {f"block/{index:06d}": block for index, block in enumerate(blocks_)}
        self.tensor_id = canonical_fingerprint(
            {
                "kind": "su2-reduced-tensor",
                "legs": tuple(leg.allocation_id for leg in legs_),
                "sectors": sectors_,
                "total": target,
                "values": array_collection_digest(arrays),
            }
        )


def contract_su2_reduced(
    left: SU2ReducedTensor, right: SU2ReducedTensor, left_axis: int, right_axis: int, /
) -> SU2ReducedTensor | Array:
    """Contract invariant reduced tensors with exact multiplet dimensions."""

    if not isinstance(left, SU2ReducedTensor) or not isinstance(right, SU2ReducedTensor):
        raise TypeError("left and right must be SU2ReducedTensor values.")
    left_rank = len(left.legs)
    right_rank = len(right.legs)
    if (
        not isinstance(left_axis, Integral)
        or isinstance(left_axis, bool)
        or not isinstance(right_axis, Integral)
        or isinstance(right_axis, bool)
    ):
        raise TypeError("SU2 contraction axes must be integers.")
    if (
        not -left_rank <= left_axis < left_rank
        or not -right_rank <= right_axis < right_rank
    ):
        raise ValueError("SU2 contraction axis is outside its tensor rank.")
    la = left_axis + left_rank if left_axis < 0 else left_axis
    ra = right_axis + right_rank if right_axis < 0 else right_axis
    if left.legs[la].allocation_id != right.legs[ra].dual().allocation_id:
        raise ValueError("Contracted SU2 legs must be dual compatible.")
    left_free = tuple(index for index in range(len(left.legs)) if index != la)
    right_free = tuple(index for index in range(len(right.legs)) if index != ra)
    output_legs = tuple(left.legs[index] for index in left_free) + tuple(
        right.legs[index] for index in right_free
    )
    output_sectors: list[tuple[int, ...]] = []
    output_blocks: list[Array] = []
    output_sector_index: dict[tuple[int, ...], int] = {}
    scalar_dtype = (
        jnp.result_type(left.blocks[0], right.blocks[0])
        if left.blocks and right.blocks
        else jnp.float64
    )
    scalar = jnp.asarray(0.0, dtype=scalar_dtype)
    left_labels = list(range(left_rank))
    right_labels = [la if axis == ra else left_rank + axis for axis in range(right_rank)]
    output_labels = list(left_free) + [left_rank + axis for axis in right_free]
    right_by_ordinal: dict[int, list[tuple[tuple[int, ...], Array]]] = {}
    for rs, rb in zip(right.sectors, right.blocks, strict=True):
        right_free_sector = tuple(rs[index] for index in right_free)
        right_by_ordinal.setdefault(rs[ra], []).append((right_free_sector, rb))
    contracted_spins = left.legs[la].twice_spins
    for ls, lb in zip(left.sectors, left.blocks, strict=True):
        ordinal = ls[la]
        matching_right = right_by_ordinal.get(ordinal)
        if not matching_right:
            continue
        spin_weight = contracted_spins[ordinal] + 1
        left_free_sector = tuple(ls[index] for index in left_free)
        for right_free_sector, rb in matching_right:
            contribution = spin_weight * ein.contract(
                lb, left_labels, rb, right_labels, output_labels
            )
            if not output_legs:
                scalar = scalar + contribution
                continue
            sector = left_free_sector + right_free_sector
            existing_index = output_sector_index.get(sector)
            if existing_index is not None:
                output_blocks[existing_index] = (
                    output_blocks[existing_index] + contribution
                )
            else:
                output_sector_index[sector] = len(output_sectors)
                output_sectors.append(sector)
                output_blocks.append(contribution)
    if not output_legs:
        return scalar
    return SU2ReducedTensor(output_legs, output_sectors, output_blocks)


class SU2MultipletTruncationEvidence(StrictModule):
    retained_multiplet_dimension: Array
    available_multiplet_dimension: int = eqx.field(static=True)
    retained_multiplicities: Array
    discarded_weight: Array
    protected_multiplets_satisfied: Array
    valid: Array


def truncate_su2_multiplets(
    twice_spins: Sequence[int],
    singular_values: Sequence[ArrayLike],
    /,
    *,
    maximum_dimension: int,
    protected_twice_spins: Sequence[int] = (),
) -> tuple[tuple[Array, ...], SU2MultipletTruncationEvidence]:
    """Globally truncate only complete (2j+1)-dimensional multiplets."""

    spins = tuple(_spin(value) for value in twice_spins)
    spectra = tuple(jnp.asarray(value) for value in singular_values)
    if len(spins) != len(spectra) or any(value.ndim != 1 for value in spectra):
        raise ValueError("One singular-value vector is required per SU2 spin.")
    maximum = int(maximum_dimension)
    if maximum < 1:
        raise ValueError("maximum_dimension must be positive.")
    protected = tuple(_spin(value) for value in protected_twice_spins)
    if len(set(protected)) != len(protected):
        raise ValueError("Protected SU2 spins must be unique.")
    flat = jnp.concatenate(spectra)
    costs = jnp.concatenate(
        tuple(
            jnp.full(value.shape, spin + 1, dtype=jnp.int32)
            for spin, value in zip(spins, spectra, strict=True)
        )
    )
    protected_set = set(protected)
    selected = jnp.zeros(flat.shape, dtype=jnp.bool_)
    used = jnp.asarray(0, dtype=jnp.int32)
    cursor = 0
    for spin, values in zip(spins, spectra, strict=True):
        if spin in protected_set and values.shape[0] > 0:
            index = cursor + jnp.argmax(jnp.abs(values))
            selected = selected.at[index].set(True)
            used = used + spin + 1
        cursor += values.shape[0]
    order = jnp.argsort(-jnp.abs(flat), stable=True)
    ordered_preselected = selected[order]
    ordered_costs = costs[order]

    def _greedy_step(
        current_used: Array, item: tuple[Array, Array]
    ) -> tuple[Array, Array]:
        already_selected, cost = item
        take = (~already_selected) & (current_used + cost <= maximum)
        next_used = jnp.where(take, current_used + cost, current_used)
        return next_used, already_selected | take

    used, ordered_selected = jax.lax.scan(
        _greedy_step,
        used,
        (ordered_preselected, ordered_costs),
    )
    selected = jnp.zeros(flat.shape, dtype=jnp.bool_).at[order].set(ordered_selected)
    masks, counts = [], []
    cursor = 0
    for values in spectra:
        mask = selected[cursor : cursor + values.shape[0]]
        masks.append(mask)
        counts.append(jnp.sum(mask.astype(jnp.int32)))
        cursor += values.shape[0]
    spin_to_idx: dict[int, int] = {}
    for idx, spin in enumerate(spins):
        spin_to_idx.setdefault(spin, idx)
    checks = tuple(
        jnp.any(masks[spin_to_idx[spin]])
        if spin in spin_to_idx
        else jnp.asarray(False, dtype=jnp.bool_)
        for spin in protected
    )
    protected_ok = (
        jnp.all(jnp.stack(checks)) & (used <= maximum)
        if checks
        else jnp.asarray(True, dtype=jnp.bool_)
    )
    discarded = jnp.sum(jnp.where(selected, 0.0, costs * jnp.abs(flat) ** 2))
    evidence = SU2MultipletTruncationEvidence(
        used,
        sum(
            (spin + 1) * value.shape[0]
            for spin, value in zip(spins, spectra, strict=True)
        ),
        jnp.stack(counts),
        discarded,
        protected_ok,
        jnp.isfinite(discarded) & (discarded >= 0) & protected_ok,
    )
    return tuple(masks), evidence


class SU2SectorState(StrictModule):
    twice_spin: int = eqx.field(static=True)
    amplitudes: Array
    state_id: str = eqx.field(static=True)

    def __init__(
        self, twice_spin: int, amplitudes: ArrayLike, /, *, normalize: bool = True
    ) -> None:
        spin, values = _spin(twice_spin), jnp.asarray(amplitudes)
        if values.ndim != 1 or values.shape[0] < 1:
            raise ValueError("SU2 amplitudes must be a nonempty vector.")
        norm = jnp.linalg.norm(values)
        if normalize:
            values = values / eqx.error_if(
                norm,
                (~jnp.isfinite(norm)) | (norm <= 0),
                "SU2 state norm must be finite and positive.",
            )
        self.twice_spin, self.amplitudes = spin, values
        self.state_id = canonical_fingerprint(
            {
                "kind": "su2-sector-state",
                "spin": spin,
                "values": array_collection_digest({"amplitudes": values}),
            }
        )


class SU2InvariantOperator(StrictModule):
    twice_spins: tuple[int, ...] = eqx.field(static=True)
    blocks: tuple[Array, ...]
    operator_id: str = eqx.field(static=True)

    def __init__(
        self, twice_spins: Sequence[int], blocks: Sequence[ArrayLike], /
    ) -> None:
        spins, values = (
            tuple(_spin(value) for value in twice_spins),
            tuple(jnp.asarray(value) for value in blocks),
        )
        if not spins or len(spins) != len(values) or len(set(spins)) != len(spins):
            raise ValueError("SU2 sectors must align uniquely with blocks.")
        checked = []
        for value in values:
            if value.ndim != 2 or value.shape[0] != value.shape[1]:
                raise ValueError("SU2 operator blocks must be square.")
            checked.append(
                eqx.error_if(
                    value,
                    ~jnp.allclose(value, jnp.conj(value.T)),
                    "SU2 operator blocks must be Hermitian.",
                )
            )
        self.twice_spins, self.blocks = spins, tuple(checked)
        arrays = {f"block/{index:06d}": block for index, block in enumerate(checked)}
        self.operator_id = canonical_fingerprint(
            {
                "kind": "su2-invariant-operator",
                "spins": spins,
                "shapes": tuple(value.shape for value in values),
                "dtypes": tuple(str(value.dtype) for value in values),
                "values": array_collection_digest(arrays),
            }
        )

    def block(self, twice_spin: int, /) -> Array:
        spin = _spin(twice_spin)
        if spin not in self.twice_spins:
            raise ValueError("SU2 operator lacks the requested sector.")
        return self.blocks[self.twice_spins.index(spin)]


class SU2DMRGEvidence(StrictModule):
    energy: Array
    residual_norm: Array
    spectral_gap: Array
    protected_twice_spin: int = eqx.field(static=True)
    sweep_count: int = eqx.field(static=True)
    converged: Array
    valid: Array


def su2_finite_dmrg(
    operator: SU2InvariantOperator,
    /,
    *,
    protected_twice_spin: int,
    maximum_sweeps: int,
    residual_tolerance: float = 1e-10,
) -> tuple[SU2SectorState, SU2DMRGEvidence]:
    sweeps = int(maximum_sweeps)
    if sweeps < 1:
        raise ValueError("maximum_sweeps must be positive.")
    spin = _spin(protected_twice_spin)
    block = operator.block(spin)
    eigenvalues, eigenvectors = jnp.linalg.eigh(block)
    state = SU2SectorState(spin, eigenvectors[:, 0])
    residual_norm = jnp.linalg.norm(
        block @ state.amplitudes - eigenvalues[0] * state.amplitudes
    )
    gap = (
        eigenvalues[1] - eigenvalues[0]
        if block.shape[0] > 1
        else jnp.asarray(jnp.inf, dtype=eigenvalues.dtype)
    )
    converged = residual_norm <= float(residual_tolerance)
    return state, SU2DMRGEvidence(
        eigenvalues[0],
        residual_norm,
        gap,
        spin,
        sweeps,
        converged,
        jnp.isfinite(eigenvalues[0]) & jnp.isfinite(residual_norm),
    )


class SU2TDVPEvidence(StrictModule):
    times: Array
    norm_residuals: Array
    energy_values: Array
    valid: Array
    step_count: int = eqx.field(static=True)
    twice_spin: int = eqx.field(static=True)


def su2_finite_tdvp(
    initial_state: SU2SectorState,
    operator: SU2InvariantOperator,
    step_size: ArrayLike,
    /,
    *,
    step_count: int,
    imaginary_time: bool = False,
) -> tuple[SU2SectorState, SU2TDVPEvidence]:
    count = int(step_count)
    if count < 1:
        raise ValueError("step_count must be positive.")
    block = operator.block(initial_state.twice_spin)
    if block.shape[0] != initial_state.amplitudes.shape[0]:
        raise ValueError("SU2 state and operator capacities differ.")
    step = jnp.asarray(step_size, dtype=initial_state.amplitudes.real.dtype)
    step = eqx.error_if(
        step,
        (~jnp.isfinite(step)) | (step <= 0),
        "SU2 TDVP step must be finite and positive.",
    )
    propagator = jsp.linalg.expm(step * (-1.0 if imaginary_time else -1.0j) * block)
    values, times, norms, energies = initial_state.amplitudes, [], [], []
    for index in range(count):
        values = propagator @ values
        if imaginary_time:
            values = values / jnp.linalg.norm(values)
        norm = jnp.linalg.norm(values)
        times.append((index + 1) * step)
        norms.append(jnp.abs(norm - 1.0))
        energies.append(
            jnp.real(jnp.vdot(values, block @ values) / jnp.vdot(values, values))
        )
    result = SU2SectorState(initial_state.twice_spin, values, normalize=False)
    time_values, norm_values, energy_values = (
        jnp.stack(times),
        jnp.stack(norms),
        jnp.stack(energies),
    )
    valid = (
        jnp.all(jnp.isfinite(time_values))
        & jnp.all(jnp.isfinite(norm_values))
        & jnp.all(jnp.isfinite(energy_values))
    )
    return result, SU2TDVPEvidence(
        time_values, norm_values, energy_values, valid, count, initial_state.twice_spin
    )


def _su2_fusion_paths(
    site_twice_spins: tuple[int, ...], total_twice_spin: int, /
) -> tuple[tuple[int, ...], ...]:
    partial = ((site_twice_spins[0],),)
    for spin in site_twice_spins[1:]:
        partial = tuple(
            path + (output,) for path in partial for output in su2_fusion(path[-1], spin)
        )
    return tuple(path for path in partial if path[-1] == total_twice_spin)


class SU2MatrixProductState(StrictModule):
    """Finite SU2 MPS represented in its exact left fusion-path basis."""

    site_twice_spins: tuple[int, ...] = eqx.field(static=True)
    total_twice_spin: int = eqx.field(static=True)
    fusion_paths: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    amplitudes: Array
    structure_id: str = eqx.field(static=True)

    def __init__(
        self,
        site_twice_spins: Sequence[int],
        total_twice_spin: int,
        amplitudes: ArrayLike,
        /,
        *,
        normalize: bool = True,
    ) -> None:
        sites = tuple(_spin(value) for value in site_twice_spins)
        total = _spin(total_twice_spin)
        if len(sites) < 2:
            raise ValueError("An SU2 MPS requires at least two sites.")
        paths = _su2_fusion_paths(sites, total)
        values = jnp.asarray(amplitudes)
        if not paths or values.shape != (len(paths),):
            raise ValueError("SU2 MPS amplitudes must match all fusion paths.")
        norm = jnp.linalg.norm(values)
        if normalize:
            values = values / eqx.error_if(
                norm,
                (~jnp.isfinite(norm)) | (norm <= 0),
                "SU2 MPS norm must be finite and positive.",
            )
        self.site_twice_spins = sites
        self.total_twice_spin = total
        self.fusion_paths = paths
        self.amplitudes = values
        self.structure_id = canonical_fingerprint(
            {
                "kind": "su2-matrix-product-state",
                "sites": sites,
                "total": total,
                "fusion_paths": paths,
                "dtype": str(values.dtype),
            }
        )

    def norm(self, /) -> Array:
        return jnp.linalg.norm(self.amplitudes)


class SU2MatrixProductOperator(StrictModule):
    """Invariant finite-chain MPO as blocks on fusion-path multiplicities."""

    site_twice_spins: tuple[int, ...] = eqx.field(static=True)
    operator: SU2InvariantOperator
    structure_id: str = eqx.field(static=True)

    def __init__(
        self,
        site_twice_spins: Sequence[int],
        operator: SU2InvariantOperator,
        /,
    ) -> None:
        sites = tuple(_spin(value) for value in site_twice_spins)
        if len(sites) < 2 or not isinstance(operator, SU2InvariantOperator):
            raise TypeError("SU2 MPO sites or invariant operator are invalid.")
        for spin, block in zip(operator.twice_spins, operator.blocks, strict=True):
            paths = _su2_fusion_paths(sites, spin)
            if block.shape != (len(paths), len(paths)):
                raise ValueError("SU2 MPO block must span its fusion-path multiplicity.")
        self.site_twice_spins = sites
        self.operator = operator
        self.structure_id = canonical_fingerprint(
            {
                "kind": "su2-matrix-product-operator",
                "sites": sites,
                "operator": operator.operator_id,
            }
        )


def su2_mps_dmrg(
    initial_state: SU2MatrixProductState,
    operator: SU2MatrixProductOperator,
    /,
    *,
    maximum_sweeps: int,
    residual_tolerance: float = 1e-10,
) -> tuple[SU2MatrixProductState, SU2DMRGEvidence]:
    if not isinstance(initial_state, SU2MatrixProductState) or not isinstance(
        operator, SU2MatrixProductOperator
    ):
        raise TypeError("SU2 DMRG requires SU2 MPS and MPO values.")
    if initial_state.site_twice_spins != operator.site_twice_spins:
        raise ValueError("SU2 MPS and MPO site representations differ.")
    sector, evidence = su2_finite_dmrg(
        operator.operator,
        protected_twice_spin=initial_state.total_twice_spin,
        maximum_sweeps=maximum_sweeps,
        residual_tolerance=residual_tolerance,
    )
    return (
        SU2MatrixProductState(
            initial_state.site_twice_spins,
            initial_state.total_twice_spin,
            sector.amplitudes,
        ),
        evidence,
    )


def su2_mps_tdvp(
    initial_state: SU2MatrixProductState,
    operator: SU2MatrixProductOperator,
    step_size: ArrayLike,
    /,
    *,
    step_count: int,
    imaginary_time: bool = False,
) -> tuple[SU2MatrixProductState, SU2TDVPEvidence]:
    if not isinstance(initial_state, SU2MatrixProductState) or not isinstance(
        operator, SU2MatrixProductOperator
    ):
        raise TypeError("SU2 TDVP requires SU2 MPS and MPO values.")
    if initial_state.site_twice_spins != operator.site_twice_spins:
        raise ValueError("SU2 MPS and MPO site representations differ.")
    sector = SU2SectorState(
        initial_state.total_twice_spin,
        initial_state.amplitudes,
        normalize=False,
    )
    result, evidence = su2_finite_tdvp(
        sector,
        operator.operator,
        step_size,
        step_count=step_count,
        imaginary_time=imaginary_time,
    )
    return (
        SU2MatrixProductState(
            initial_state.site_twice_spins,
            initial_state.total_twice_spin,
            result.amplitudes,
            normalize=imaginary_time,
        ),
        evidence,
    )


__all__ = [
    "SU2DMRGEvidence",
    "SU2InvariantOperator",
    "SU2MatrixProductOperator",
    "SU2MatrixProductState",
    "SU2MultipletTruncationEvidence",
    "SU2ReducedLeg",
    "SU2ReducedTensor",
    "SU2SectorState",
    "SU2TDVPEvidence",
    "contract_su2_reduced",
    "su2_clebsch_gordan",
    "su2_finite_dmrg",
    "su2_finite_tdvp",
    "su2_fusion",
    "su2_mps_dmrg",
    "su2_mps_tdvp",
    "su2_pentagon_residual",
    "su2_recoupling_matrix",
    "su2_wigner_3j",
    "su2_wigner_3j_table",
    "su2_wigner_6j",
    "su2_f_symbol",
    "truncate_su2_multiplets",
]
