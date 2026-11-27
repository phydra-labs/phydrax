#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Collective byte-channel transport, periodic support routing, and failure fences."""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Any

import jax
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._execution_runtime import ExecutionGroup
from ..._fingerprint import canonical_fingerprint
from ...discretization._distributed_field import DistributedHaloPlan


_OWNER_LOCAL_IDENTITY_BUCKET_COUNT = 256


def _periodic_support_owner_routes(
    support_fractional_lower: ArrayLike,
    support_fractional_upper: ArrayLike,
    owner_fractional_bounds: tuple[tuple[ArrayLike, ArrayLike] | None, ...],
    periodic_axes: tuple[bool, ...],
    /,
) -> tuple[np.ndarray, ...]:
    """Route circumball witnesses only to owners whose points may intersect.

    Both AABBs are outward enclosures in fractional coordinates. Periodic axes
    admit every integer deck translation; outward-rounded subtraction before
    ``ceil``/``floor`` keeps routing conservative without a tolerance.
    """
    lower = np.asarray(support_fractional_lower, dtype=np.float64)
    upper = np.asarray(support_fractional_upper, dtype=np.float64)
    axes = tuple(periodic_axes)
    dimension = len(axes)
    if (
        lower.ndim != 2
        or lower.shape[1] != dimension
        or upper.shape != lower.shape
        or dimension not in (2, 3)
        or not np.all(np.isfinite(lower))
        or not np.all(np.isfinite(upper))
        or np.any(lower > upper)
        or any(not isinstance(axis, bool) for axis in axes)
        or not owner_fractional_bounds
    ):
        raise ValueError("Periodic support and owner bounds are malformed.")
    owners: list[tuple[np.ndarray, np.ndarray] | None] = []
    for bounds in owner_fractional_bounds:
        if bounds is None:
            owners.append(None)
            continue
        owner_lower = np.asarray(bounds[0], dtype=np.float64)
        owner_upper = np.asarray(bounds[1], dtype=np.float64)
        if (
            owner_lower.shape != (dimension,)
            or owner_upper.shape != (dimension,)
            or not np.all(np.isfinite(owner_lower))
            or not np.all(np.isfinite(owner_upper))
            or np.any(owner_lower > owner_upper)
        ):
            raise ValueError("An owner fractional AABB is malformed.")
        owners.append((owner_lower, owner_upper))

    routes: list[np.ndarray] = []
    for owner_bounds in owners:
        if owner_bounds is None:
            routes.append(np.zeros((0,), dtype=np.int64))
            continue
        owner_lower, owner_upper = owner_bounds
        selected = np.ones((lower.shape[0],), dtype=np.bool_)
        for axis, periodic in enumerate(axes):
            if periodic:
                difference_lower = np.nextafter(
                    lower[:, axis] - owner_upper[axis], -np.inf
                )
                difference_upper = np.nextafter(
                    upper[:, axis] - owner_lower[axis], np.inf
                )
                finite = np.isfinite(difference_lower) & np.isfinite(difference_upper)
                possible = np.ones((lower.shape[0],), dtype=np.bool_)
                if np.any(finite):
                    lower_integer = np.ceil(difference_lower[finite])
                    upper_integer = np.floor(difference_upper[finite])
                    possible[finite] = lower_integer <= upper_integer
                selected &= possible
            else:
                selected &= (lower[:, axis] <= owner_upper[axis]) & (
                    upper[:, axis] >= owner_lower[axis]
                )
        routes.append(np.flatnonzero(selected).astype(np.int64, copy=False))
    return tuple(routes)


def _periodic_fractional_bounds_from_cartesian(
    lower: ArrayLike,
    upper: ArrayLike,
    origin: ArrayLike,
    lattice: ArrayLike,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Outward exact-binary fractional enclosure of a Cartesian box."""
    from fractions import Fraction

    from ...geometry._rational import fraction_down, fraction_up
    from ..providers._native_periodic_power import _exact_lattice_inverse

    low = np.asarray(lower, dtype=np.float64)
    high = np.asarray(upper, dtype=np.float64)
    origin_ = np.asarray(origin, dtype=np.float64)
    vectors = np.asarray(lattice, dtype=np.float64)
    dimension = origin_.size
    if (
        low.shape != (dimension,)
        or high.shape != (dimension,)
        or vectors.shape != (dimension, dimension)
        or not np.all(np.isfinite(low))
        or not np.all(np.isfinite(high))
        or not np.all(np.isfinite(origin_))
        or not np.all(np.isfinite(vectors))
        or np.any(low > high)
    ):
        raise ValueError("A full-rank periodic Cartesian AABB is malformed.")
    inverse = _exact_lattice_inverse(vectors)
    exact_origin = tuple(Fraction.from_float(float(value)) for value in origin_)
    exact_low = tuple(
        Fraction.from_float(float(value)) - exact_origin[axis]
        for axis, value in enumerate(low)
    )
    exact_high = tuple(
        Fraction.from_float(float(value)) - exact_origin[axis]
        for axis, value in enumerate(high)
    )
    fractional_lower = []
    fractional_upper = []
    for coordinate in range(dimension):
        lower_sum = Fraction(0)
        upper_sum = Fraction(0)
        for axis in range(dimension):
            coefficient = inverse[axis][coordinate]
            first, second = exact_low[axis] * coefficient, exact_high[axis] * coefficient
            lower_sum += min(first, second)
            upper_sum += max(first, second)
        fractional_lower.append(fraction_down(lower_sum))
        fractional_upper.append(fraction_up(upper_sum))
    return (
        np.asarray(fractional_lower, dtype=np.float64),
        np.asarray(fractional_upper, dtype=np.float64),
    )


def _periodic_fractional_point_bounds(
    points: ArrayLike,
    origin: ArrayLike,
    lattice: ArrayLike,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact-outward fractional intervals for a local source-point bank."""
    from fractions import Fraction

    from ...geometry._rational import fraction_down, fraction_up
    from ..providers._native_periodic_power import _exact_lattice_inverse

    values = np.asarray(points, dtype=np.float64)
    origin_ = np.asarray(origin, dtype=np.float64)
    vectors = np.asarray(lattice, dtype=np.float64)
    dimension = origin_.size
    if (
        values.ndim != 2
        or values.shape[1] != dimension
        or vectors.shape != (dimension, dimension)
        or not np.all(np.isfinite(values))
        or not np.all(np.isfinite(origin_))
    ):
        raise ValueError("Periodic source points do not match their lattice frame.")
    if values.shape[0] == 0:
        empty = np.zeros((0, dimension), dtype=np.float64)
        return empty, empty.copy()
    inverse = _exact_lattice_inverse(vectors)
    exact_origin = tuple(Fraction.from_float(float(value)) for value in origin_)
    lower = np.empty((values.shape[0], dimension), dtype=np.float64)
    upper = np.empty_like(lower)
    for row in range(values.shape[0]):
        delta = tuple(
            Fraction.from_float(float(values[row, axis])) - exact_origin[axis]
            for axis in range(dimension)
        )
        for coordinate in range(dimension):
            fractional = sum(
                (delta[axis] * inverse[axis][coordinate] for axis in range(dimension)),
                Fraction(0),
            )
            lower[row, coordinate] = fraction_down(fractional)
            upper[row, coordinate] = fraction_up(fractional)
    return lower, upper


def _periodic_power_support_boxes(
    points: ArrayLike,
    origin: ArrayLike,
    lattice: ArrayLike,
    diameter: float,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Outward fractional AABBs of Cartesian-radius neighborhoods around sites."""
    from fractions import Fraction

    from ...geometry._rational import fraction_down, fraction_up
    from ..providers._native_periodic_power import (
        _exact_lattice_inverse,
        _upper_sqrt,
    )

    values = np.asarray(points, dtype=np.float64)
    origin_ = np.asarray(origin, dtype=np.float64)
    vectors = np.asarray(lattice, dtype=np.float64)
    dimension = origin_.size
    radius = float(diameter)
    if (
        values.ndim != 2
        or values.shape[1] != dimension
        or vectors.shape != (dimension, dimension)
        or not np.all(np.isfinite(values))
        or not np.isfinite(radius)
        or radius <= 0.0
    ):
        raise ValueError("Periodic power support sites/radius do not match the lattice.")
    if values.shape[0] == 0:
        empty = np.zeros((0, dimension), dtype=np.float64)
        return empty, empty.copy()
    inverse = _exact_lattice_inverse(vectors)
    exact_origin = tuple(Fraction.from_float(float(value)) for value in origin_)
    radius_squared = Fraction.from_float(radius) ** 2
    axis_radii = tuple(
        Fraction.from_float(
            _upper_sqrt(
                radius_squared
                * sum(
                    (inverse[row][axis] ** 2 for row in range(dimension)),
                    Fraction(0),
                )
            )
        )
        for axis in range(dimension)
    )
    lower = np.empty((values.shape[0], dimension), dtype=np.float64)
    upper = np.empty_like(lower)
    for row in range(values.shape[0]):
        delta = tuple(
            Fraction.from_float(float(values[row, axis])) - exact_origin[axis]
            for axis in range(dimension)
        )
        fractional = tuple(
            sum(
                (delta[axis] * inverse[axis][coordinate] for axis in range(dimension)),
                Fraction(0),
            )
            for coordinate in range(dimension)
        )
        for axis in range(dimension):
            lower[row, axis] = fraction_down(fractional[axis] - axis_radii[axis])
            upper[row, axis] = fraction_up(fractional[axis] + axis_radii[axis])
    return lower, upper


def _periodic_support_point_rows(
    support_lower: ArrayLike,
    support_upper: ArrayLike,
    point_lower: ArrayLike,
    point_upper: ArrayLike,
    periodic_axes: tuple[bool, ...],
    /,
) -> np.ndarray:
    """Owner-local source rows whose periodic images intersect any support box."""
    lower = np.asarray(support_lower, dtype=np.float64)
    upper = np.asarray(support_upper, dtype=np.float64)
    point_low = np.asarray(point_lower, dtype=np.float64)
    point_high = np.asarray(point_upper, dtype=np.float64)
    axes = tuple(periodic_axes)
    dimension = len(axes)
    if (
        lower.ndim != 2
        or lower.shape[1] != dimension
        or upper.shape != lower.shape
        or point_low.ndim != 2
        or point_low.shape[1] != dimension
        or point_high.shape != point_low.shape
        or np.any(lower > upper)
        or np.any(point_low > point_high)
        or not np.all(np.isfinite(lower))
        or not np.all(np.isfinite(upper))
        or not np.all(np.isfinite(point_low))
        or not np.all(np.isfinite(point_high))
        or any(not isinstance(axis, bool) for axis in axes)
    ):
        raise ValueError(
            "Periodic support boxes and source point intervals are malformed."
        )
    found = np.zeros((point_low.shape[0],), dtype=np.bool_)
    chunk_width = 256
    for start in range(0, lower.shape[0], chunk_width):
        stop = min(start + chunk_width, lower.shape[0])
        possible = np.ones((stop - start, point_low.shape[0]), dtype=np.bool_)
        for axis, periodic in enumerate(axes):
            if periodic:
                difference_lower = np.nextafter(
                    lower[start:stop, None, axis] - point_high[None, :, axis],
                    -np.inf,
                )
                difference_upper = np.nextafter(
                    upper[start:stop, None, axis] - point_low[None, :, axis],
                    np.inf,
                )
                finite = np.isfinite(difference_lower) & np.isfinite(difference_upper)
                axis_possible = np.ones(possible.shape, dtype=np.bool_)
                if np.any(finite):
                    lower_integer = np.ceil(difference_lower[finite])
                    upper_integer = np.floor(difference_upper[finite])
                    axis_possible[finite] = lower_integer <= upper_integer
                possible &= axis_possible
            else:
                possible &= (
                    lower[start:stop, None, axis] <= point_high[None, :, axis]
                ) & (upper[start:stop, None, axis] >= point_low[None, :, axis])
        found |= np.any(possible, axis=0)
    return np.flatnonzero(found).astype(np.int64, copy=False)


# Owner metadata travels as length-prefixed byte rows padded to a power of two,
# so one compiled gather per device group and width bucket serves every dtype,
# shape and call site.
_OWNER_METADATA_AXIS = "owner_metadata"


_OWNER_METADATA_MINIMUM_WIDTH = 64


_OWNER_METADATA_HEADER = 8


@functools.partial(jax.jit, static_argnums=0)
def _owner_metadata_rows(mesh: Any, rows: Array, /) -> Array:
    """Every member's byte row, replicated, from one row per member device."""
    from jax.sharding import PartitionSpec

    def gather(local: Array, /) -> Array:
        return jax.lax.all_gather(local[0], _OWNER_METADATA_AXIS, axis=0, tiled=False)

    return jax.shard_map(
        gather,
        mesh=mesh,
        in_specs=PartitionSpec(_OWNER_METADATA_AXIS),
        out_specs=PartitionSpec(),
        check_vma=False,
    )(rows)


def _owner_group_allgather(
    local_values: ArrayLike, execution_group: Any, axis_name: str, /
) -> np.ndarray:
    """Allgather only compact owner metadata on the registered execution group.

    Every member must contribute the same shape and dtype. The values travel
    as exact bytes through the stable compiled gather ``_owner_metadata_rows``,
    so repeated metadata exchanges reuse a few executables instead of
    tracing and compiling one collective per call.
    """
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from ..._execution_runtime import ExecutionGroup

    if not isinstance(execution_group, ExecutionGroup):
        raise TypeError("execution_group must be ExecutionGroup.")
    devices = execution_group.devices
    group_ranks = execution_group.spec.process_indices
    axis = str(axis_name).strip()
    if (
        not axis
        or len(devices) != len(group_ranks)
        or tuple(device.process_index for device in devices) != group_ranks
        or not execution_group.is_member
    ):
        raise ValueError(
            "Owner metadata collectives require one group device per member process."
        )
    values = np.ascontiguousarray(np.asarray(local_values))
    if values.ndim < 1 or values.dtype.hasobject:
        raise TypeError("Owner metadata must be a non-object array with a leading axis.")
    payload = values.reshape(-1).view(np.uint8)
    length = payload.size
    width = max(
        _OWNER_METADATA_MINIMUM_WIDTH,
        1 << (_OWNER_METADATA_HEADER + length - 1).bit_length(),
    )
    row = np.zeros((1, width), dtype=np.uint8)
    row[0, :_OWNER_METADATA_HEADER] = np.frombuffer(
        np.asarray(length, dtype="<u8").tobytes(), dtype=np.uint8
    )
    row[0, _OWNER_METADATA_HEADER : _OWNER_METADATA_HEADER + length] = payload
    mesh = Mesh(np.asarray(devices, dtype=object), (_OWNER_METADATA_AXIS,))
    distributed = jax.make_array_from_process_local_data(
        NamedSharding(mesh, PartitionSpec(_OWNER_METADATA_AXIS)),
        row,
        global_shape=(len(devices), width),
    )
    rows = np.asarray(jax.device_get(_owner_metadata_rows(mesh, distributed)))
    lengths = np.ascontiguousarray(rows[:, :_OWNER_METADATA_HEADER]).view("<u8")[:, 0]
    if np.any(lengths != length):
        raise ValueError(
            "Owner metadata collectives require the same shape and dtype on every member."
        )
    return (
        np.ascontiguousarray(
            rows[:, _OWNER_METADATA_HEADER : _OWNER_METADATA_HEADER + length]
        )
        .view(values.dtype)
        .reshape((len(devices), *values.shape))
    )


def _owner_group_differing_declarations(
    declaration: Mapping[str, object], execution_group: Any, axis_name: str, /
) -> tuple[str, ...]:
    """Collectively name the declaration components that differ across ranks."""
    names = tuple(sorted(declaration))
    local = np.frombuffer(
        b"".join(
            bytes.fromhex(canonical_fingerprint(declaration[name])) for name in names
        ),
        dtype=np.uint8,
    )
    rows = np.asarray(
        _owner_group_allgather(local, execution_group, axis_name), dtype=np.uint8
    )
    width = local.size // max(len(names), 1)
    return tuple(
        name
        for index, name in enumerate(names)
        if np.unique(rows[:, index * width : (index + 1) * width], axis=0).shape[0] > 1
    )


def _owner_pair_channel_plan(
    sender: int, receiver: int, part_count: int, /
) -> DistributedHaloPlan:
    """One sparse directed owner message and its reverse-reply row."""
    if (
        isinstance(sender, bool)
        or isinstance(receiver, bool)
        or isinstance(part_count, bool)
        or not 0 <= sender < part_count
        or not 0 <= receiver < part_count
        or sender == receiver
    ):
        raise ValueError("Owner channel endpoints must be distinct valid ranks.")
    return DistributedHaloPlan(
        np.asarray((sender, receiver), dtype=np.int32),
        np.asarray(((0, 1),), dtype=np.int32),
        part_count,
    )


@functools.partial(jax.jit, static_argnums=(0, 1, 2))
def _owner_message_channel(mesh: Any, sender: int, receiver: int, row: Array, /) -> Array:
    """Route a bucketed byte message without compiling per call-site or row shape."""
    from jax.sharding import PartitionSpec

    def exchange(local: Array, /) -> Array:
        return jax.lax.ppermute(local, _OWNER_METADATA_AXIS, ((sender, receiver),))

    return jax.shard_map(
        exchange,
        mesh=mesh,
        in_specs=PartitionSpec(_OWNER_METADATA_AXIS),
        out_specs=PartitionSpec(_OWNER_METADATA_AXIS),
        check_vma=False,
    )(row)


@functools.partial(jax.jit, static_argnums=(0, 1))
def _owner_ring_message_channel(mesh: Any, shift: int, row: Array, /) -> Array:
    """Route one ring-shift round of bucketed byte messages across all ranks."""
    from jax.sharding import PartitionSpec

    parts = mesh.shape[_OWNER_METADATA_AXIS]
    perm = tuple((sender, (sender + shift) % parts) for sender in range(parts))

    def exchange(local: Array, /) -> Array:
        return jax.lax.ppermute(local, _OWNER_METADATA_AXIS, perm)

    return jax.shard_map(
        exchange,
        mesh=mesh,
        in_specs=PartitionSpec(_OWNER_METADATA_AXIS),
        out_specs=PartitionSpec(_OWNER_METADATA_AXIS),
        check_vma=False,
    )(row)


def _owner_exchange_message_banks(
    outgoing_by_owner: tuple[np.ndarray, ...],
    local_rank: int,
    execution_group: Any,
    axis_name: str,
    /,
) -> dict[int, np.ndarray]:
    """Exchange local per-owner messages in O(P) ring-shift collective rounds."""
    if not outgoing_by_owner:
        raise ValueError("Owner message exchange requires at least one rank.")
    parts = len(outgoing_by_owner)
    if (
        isinstance(local_rank, bool)
        or not isinstance(local_rank, (int, np.integer))
        or not 0 <= int(local_rank) < parts
    ):
        raise ValueError("Owner message rank is outside the communication group.")
    rank = int(local_rank)
    banks = tuple(np.asarray(value) for value in outgoing_by_owner)
    width = banks[0].shape[1] if banks[0].ndim == 2 else -1
    dtype = banks[0].dtype
    if (
        width < 1
        or dtype.hasobject
        or any(
            value.ndim != 2 or value.shape[1] != width or value.dtype != dtype
            for value in banks
        )
        or banks[rank].shape[0] != 0
    ):
        raise ValueError("Per-owner message banks must share a typed row layout.")
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    local_counts = np.asarray([value.shape[0] for value in banks], dtype=np.int64)
    count_matrix = _owner_group_allgather(local_counts, execution_group, axis_name)
    if count_matrix.shape != (parts, parts) or np.any(count_matrix < 0):
        raise ValueError("Collective owner message counts are malformed.")
    if np.any(np.diag(count_matrix)):
        raise ValueError("Owner-local messages must not route through self channels.")
    if not np.array_equal(count_matrix[rank], local_counts):
        raise ValueError("Collective message counts disagree with this owner shard.")
    mesh = Mesh(
        np.asarray(execution_group.devices, dtype=object), (_OWNER_METADATA_AXIS,)
    )
    sharding = NamedSharding(mesh, PartitionSpec(_OWNER_METADATA_AXIS))
    incoming: dict[int, np.ndarray] = {}
    for shift in range(1, parts):
        counts_for_shift = [
            int(count_matrix[sender, (sender + shift) % parts]) for sender in range(parts)
        ]
        max_count = max(counts_for_shift)
        if max_count == 0:
            continue
        max_byte_count = max_count * width * dtype.itemsize
        bucket = max(
            _OWNER_METADATA_MINIMUM_WIDTH, 1 << (max_byte_count - 1).bit_length()
        )
        row = np.zeros((1, bucket), dtype=np.uint8)
        receiver = (rank + shift) % parts
        send_count = int(count_matrix[rank, receiver])
        if send_count > 0:
            if banks[receiver].shape[0] != send_count:
                raise ValueError("Owner message rows differ from the collective count.")
            send_bytes = send_count * width * dtype.itemsize
            row[0, :send_bytes] = (
                np.ascontiguousarray(banks[receiver]).view(np.uint8).reshape(-1)
            )
        distributed = jax.make_array_from_process_local_data(
            sharding, row, global_shape=(parts, bucket)
        )
        exchanged = _owner_ring_message_channel(mesh, shift, distributed)
        sender = (rank - shift) % parts
        recv_count = int(count_matrix[sender, rank])
        if recv_count > 0:
            if len(exchanged.addressable_shards) != 1:
                raise ValueError("Owner messages require one addressable process shard.")
            recv_bytes = recv_count * width * dtype.itemsize
            data = np.asarray(jax.device_get(exchanged.addressable_shards[0].data))
            incoming[sender] = (
                data[0, :recv_bytes].copy().view(dtype).reshape(recv_count, width)
            )
    return {sender: incoming[sender] for sender in sorted(incoming)}


def _owner_local_multiset_identity(
    kind: str,
    header: object,
    local_records: tuple[tuple[object, object], ...],
    source_id: str,
    source_revision: str | None,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> str:
    """Fingerprint stable owner-sharded records through fixed logical buckets."""
    import jax

    if (
        not isinstance(kind, str)
        or not kind
        or not isinstance(source_id, str)
        or source_revision is not None
        and (not isinstance(source_revision, str) or not source_revision)
        or not isinstance(execution_group, ExecutionGroup)
        or not isinstance(axis_name, str)
        or not axis_name.strip()
    ):
        raise ValueError("Distributed identity requires complete scientific inputs.")
    parts = len(execution_group.spec.process_indices)
    identity_header: dict[str, object] = {
        "kind": kind,
        "source_id": source_id,
        "header": header,
    }
    if source_revision is not None:
        identity_header["source_revision"] = source_revision
    header_digest = canonical_fingerprint(identity_header)
    headers = _owner_group_allgather(
        np.frombuffer(bytes.fromhex(header_digest), dtype=np.uint8),
        execution_group,
        f"{axis_name}_header",
    )
    if any(
        np.asarray(value, dtype=np.uint8).tobytes().hex() != header_digest
        for value in headers
    ):
        raise ValueError("Distributed identity declarations differ across ranks.")
    rank = execution_group.spec.process_indices.index(int(jax.process_index()))
    outgoing_rows: list[list[np.ndarray]] = [[] for _ in range(parts)]
    local_rows: list[np.ndarray] = []
    local_error = None
    try:
        for key, record in local_records:
            key_digest = bytes.fromhex(canonical_fingerprint(key))
            record_digest = bytes.fromhex(
                canonical_fingerprint(
                    {
                        "kind": kind,
                        "header": header_digest,
                        "key": key,
                        "record": record,
                    }
                )
            )
            bucket = key_digest[0]
            row = np.frombuffer(
                bytes((bucket,)) + key_digest + record_digest,
                dtype=np.uint8,
            ).copy()
            destination = bucket % parts
            if destination == rank:
                local_rows.append(row)
            else:
                outgoing_rows[destination].append(row)
    except Exception as error:
        local_error = str(error)
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_encode",
        "distributed identity record encoding",
    )
    outgoing = tuple(
        np.stack(rows) if rows else np.zeros((0, 65), dtype=np.uint8)
        for rows in outgoing_rows
    )
    incoming = _owner_exchange_message_banks(
        outgoing, rank, execution_group, f"{axis_name}_records"
    )
    entries: dict[int, list[tuple[bytes, bytes]]] = {}
    for row in (
        *local_rows,
        *(
            np.asarray(bank, dtype=np.uint8)[index]
            for bank in incoming.values()
            for index in range(np.asarray(bank).shape[0])
        ),
    ):
        bucket = int(row[0])
        if bucket % parts != rank:
            local_error = "A logical identity record reached the wrong bucket owner."
            continue
        entries.setdefault(bucket, []).append((bytes(row[1:33]), bytes(row[33:65])))
    bucket_digests = np.zeros((_OWNER_LOCAL_IDENTITY_BUCKET_COUNT, 33), dtype=np.uint8)
    for bucket in range(_OWNER_LOCAL_IDENTITY_BUCKET_COUNT):
        if bucket % parts != rank:
            continue
        records = sorted(entries.get(bucket, ()))
        if any(
            records[index - 1][0] == records[index][0] for index in range(1, len(records))
        ):
            local_error = (
                "Distributed scientific identity contains duplicate entity keys."
            )
            continue
        digest = canonical_fingerprint(
            {
                "kind": f"{kind}-logical-bucket",
                "bucket": bucket,
                "records": tuple(
                    (key_digest.hex(), record_digest.hex())
                    for key_digest, record_digest in records
                ),
            }
        )
        bucket_digests[bucket, 0] = 1
        bucket_digests[bucket, 1:] = np.frombuffer(bytes.fromhex(digest), dtype=np.uint8)
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_bucket",
        "distributed identity bucket validation",
    )
    gathered = _owner_group_allgather(
        bucket_digests, execution_group, f"{axis_name}_root"
    )
    presence = np.asarray(gathered[:, :, 0], dtype=np.int64)
    if np.any(np.sum(presence, axis=0) != 1):
        raise ValueError("Distributed identity logical buckets lack unique owners.")
    logical_buckets = tuple(
        (
            bucket,
            np.asarray(
                gathered[np.flatnonzero(presence[:, bucket])[0], bucket, 1:],
                dtype=np.uint8,
            )
            .tobytes()
            .hex(),
        )
        for bucket in range(_OWNER_LOCAL_IDENTITY_BUCKET_COUNT)
    )
    return canonical_fingerprint(
        {
            "kind": f"owner-local-{kind}",
            "source_id": source_id,
            "source_revision": source_revision,
            "header": header,
            "logical_buckets": logical_buckets,
        }
    )


def _owner_channel_exchange(
    plan: DistributedHaloPlan,
    local_values: np.ndarray,
    execution_group: Any,
    axis_name: str,
    /,
) -> np.ndarray:
    """Exchange one padded per-owner message bank through the shared halo route."""
    if not isinstance(plan, DistributedHaloPlan):
        raise TypeError("plan must be DistributedHaloPlan.")
    if local_values.ndim < 1 or local_values.shape[0] != plan.local_capacity:
        raise ValueError("Owner channel values must match the route's local capacity.")
    from .._overset_exchange import _owner_local_halo_exchange

    return _owner_local_halo_exchange(
        plan, local_values, execution_group.devices, axis_name
    )


def _owner_directory_bucket(identifiers: ArrayLike, part_count: int, /) -> np.ndarray:
    ids = np.asarray(identifiers)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or part_count <= 0
        or np.any(ids < 0)
        or (
            ids.dtype.kind == "u"
            and ids.size
            and int(np.max(ids)) > np.iinfo(np.int64).max
        )
    ):
        raise ValueError("Owner directory IDs must be nonnegative int64 values.")
    values = ids.astype(np.uint64, copy=True)
    with np.errstate(over="ignore"):
        values ^= values >> np.uint64(30)
        values *= np.uint64(0xBF58476D1CE4E5B9)
        values ^= values >> np.uint64(27)
        values *= np.uint64(0x94D049BB133111EB)
        values ^= values >> np.uint64(31)
    return (values % np.uint64(part_count)).astype(np.int32)


def _owner_group_fail_if_any(
    local_error: str | None,
    execution_group: Any,
    axis_name: str,
    context: str,
    /,
) -> None:
    failed = np.asarray(
        _owner_group_allgather(
            np.asarray([local_error is not None], dtype=np.bool_),
            execution_group,
            axis_name,
        ),
        dtype=np.bool_,
    ).reshape(-1)
    if np.any(failed):
        raise ValueError(
            local_error
            if local_error is not None
            else f"Another owner failed {context} validation."
        )


_OWNER_REASON_BYTES = 768


def _owner_group_fail_with_reasons(
    local_error: str | None,
    execution_group: Any,
    axis_name: str,
    /,
) -> None:
    """Raise one refusal naming every failing owner's own reason on all owners."""
    payload = np.zeros((_OWNER_REASON_BYTES + 1,), dtype=np.uint8)
    if local_error is not None:
        raw = local_error.encode("utf-8")[:_OWNER_REASON_BYTES]
        payload[0] = 1
        payload[1 : 1 + len(raw)] = np.frombuffer(raw, dtype=np.uint8)
    rows = np.asarray(
        _owner_group_allgather(payload, execution_group, axis_name), dtype=np.uint8
    ).reshape((-1, _OWNER_REASON_BYTES + 1))
    reasons = [
        f"owner {rank}: "
        + bytes(row[1:]).rstrip(b"\x00").decode("utf-8", errors="replace")
        for rank, row in enumerate(rows)
        if row[0]
    ]
    if reasons:
        raise ValueError("; ".join(reasons))
