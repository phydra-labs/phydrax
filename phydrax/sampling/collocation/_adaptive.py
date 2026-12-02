#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Mapping
from typing import Any, Literal, Protocol, TYPE_CHECKING, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
from jax import Array
from jax.core import Tracer

import phydrax.axes as cx
from phydrax.domain import GridBatch, GridSampling, PointBatch, PointSampling

from ..._doc import DOC_KEY0
from ..._frozendict import frozendict
from ..._sampling import DesignLike, resolve_design, UnitDesign
from ..._strict import StrictModule
from ..._validation import finite_real_scalar, positive_finite_float
from ...typing import parse, PRNGKey


if TYPE_CHECKING:
    from phydrax.domain import DomainFunction


class PointwiseSamplingTerm(Protocol):
    """Structural contract required from adaptive residual penalties."""

    @property
    def sampling(self) -> PointSampling | GridSampling: ...

    @property
    def component(self) -> Any: ...

    @property
    def policy(self) -> AbstractCollocationPolicy: ...

    def sample(self, *, key: PRNGKey) -> PointBatch | GridBatch: ...

    def pointwise_score(
        self,
        functions: Mapping[str, DomainFunction],
        batch: PointBatch | GridBatch,
        /,
        *,
        key: PRNGKey,
        **kwargs: Any,
    ) -> cx.AxisArray: ...


def _point_sampling(constraint: PointwiseSamplingTerm, /) -> PointSampling:
    sampling = constraint.sampling
    if not isinstance(sampling, PointSampling):
        raise TypeError("Adaptive collocation requires one PointSampling plan.")
    if not isinstance(sampling.count, int):
        raise TypeError("Adaptive collocation requires one integer point count.")
    return sampling


def _admit_scores(data: Array, /) -> Array:
    invalid = jnp.any(~jnp.isfinite(data) | (data < 0.0))
    message = "Active collocation scores must be finite and nonnegative."
    if isinstance(data, Tracer):
        return eqx.error_if(data, invalid, message)
    if bool(invalid):
        raise ValueError(message)
    return data


def _shifted_log_signal(
    scores: Array, exponent: Array, epsilon: Array, /
) -> tuple[Array, Array]:
    values = _admit_scores(scores)
    log_value = jnp.logaddexp(jnp.log(values), jnp.log(epsilon))
    maximum = jnp.max(log_value)
    # Shift BEFORE exponentiation: even an enormous finite exponent leaves
    # the maximizing lane at zero, rather than collapsing unrelated winners.
    return (log_value - maximum) * exponent, maximum * exponent


@jax.jit
def _normalized_importance(
    scores: Array,
    /,
    *,
    exponent: Array,
    uniform_fraction: Array,
    minimum_ess_fraction: Array,
    epsilon: Array,
) -> tuple[Array, Array, Array, Array]:
    """Normalize nonnegative residual scores with a uniform ESS guard."""
    values = jnp.asarray(scores, dtype=jnp.float64)
    count = values.shape[0]
    log_signal, _ = _shifted_log_signal(values, exponent, epsilon)
    signal_probability = jax.nn.softmax(log_signal)
    uniform_probability = jnp.asarray(1.0 / count, dtype=values.dtype)
    signal_concentration = jnp.sum(signal_probability * signal_probability)
    target_ess = jnp.maximum(minimum_ess_fraction * count, 1.0)
    target_concentration = 1.0 / target_ess
    excess_signal_concentration = signal_concentration - uniform_probability
    tolerance = 16.0 * jnp.finfo(values.dtype).eps
    admissible_signal_fraction_squared = jnp.where(
        excess_signal_concentration > tolerance,
        (target_concentration - uniform_probability) / excess_signal_concentration,
        1.0,
    )
    required_uniform_fraction = 1.0 - jnp.sqrt(
        jnp.clip(admissible_signal_fraction_squared, 0.0, 1.0)
    )
    effective_uniform_fraction = jnp.maximum(
        uniform_fraction,
        required_uniform_fraction,
    )
    importance = (
        effective_uniform_fraction * uniform_probability
        + (1.0 - effective_uniform_fraction) * signal_probability
    )
    importance_ess = 1.0 / jnp.sum(importance * importance)
    guard_triggered = effective_uniform_fraction > uniform_fraction + tolerance
    return (
        importance,
        importance_ess,
        effective_uniform_fraction,
        guard_triggered,
    )


CollocationAlgorithm: TypeAlias = Literal["periodic", "r3", "rar_d"]


class AbstractCollocationPolicy(StrictModule):
    """Lifecycle shared by solver-managed adaptive collocation policies."""

    refresh_every: int

    @abstractmethod
    def initialize(
        self,
        constraint: PointwiseSamplingTerm,
        /,
        *,
        key: PRNGKey = DOC_KEY0,
    ) -> Any:
        raise NotImplementedError

    @abstractmethod
    def should_refresh(self, population: Any, iter_: int | Array) -> Array:
        """Return whether a host-managed refresh is due."""
        raise NotImplementedError

    @abstractmethod
    def data_metrics(self, population: Any, /) -> dict[str, Array]:
        """Return scalar diagnostics for solver logging."""
        raise NotImplementedError

    @abstractmethod
    def refresh(
        self,
        constraint: PointwiseSamplingTerm,
        functions: Mapping[str, DomainFunction],
        population: Any,
        /,
        *,
        key: PRNGKey = DOC_KEY0,
        iter_: int | Array,
    ) -> Any:
        raise NotImplementedError

    @abstractmethod
    def loss_batch_and_weight(
        self,
        population: Any,
        /,
    ) -> tuple[Any, cx.AxisArray | None]:
        """Return the explicit loss batch and any point-local multiplier."""
        raise NotImplementedError

    @abstractmethod
    def refresh_residual_evaluations(self, population: Any, /) -> int:
        """Return the logical residual evaluations performed by one refresh."""
        raise NotImplementedError


class CollocationPopulation(StrictModule):
    """Persistent fixed-shape state for one adaptive residual penalty."""

    batch: PointBatch
    active: cx.AxisArray | None
    age: cx.AxisArray
    refresh_count: Array
    last_refresh: Array
    diagnostics: Any | None

    def __init__(
        self,
        batch: PointBatch,
        *,
        active: cx.AxisArray | None = None,
        age: cx.AxisArray | None = None,
        refresh_count: int | Array = 0,
        last_refresh: int | Array = 0,
        diagnostics: Any | None = None,
    ) -> None:
        axis, n = _single_axis_and_size(batch)
        if active is not None:
            _validate_axis_field(active, axis=axis, size=n, name="active")
        if age is None:
            age = cx.AxisArray(jnp.zeros((n,), dtype=jnp.int32), dims=(axis,))
        else:
            _validate_axis_field(age, axis=axis, size=n, name="age")
        self.batch = batch
        self.active = active
        self.age = age
        self.refresh_count = jnp.asarray(refresh_count, dtype=jnp.int32)
        self.last_refresh = jnp.asarray(last_refresh, dtype=jnp.int32)
        self.diagnostics = diagnostics

    def loss_weight(self) -> cx.AxisArray | None:
        return self.active


def _collocation_population_metrics(
    population: CollocationPopulation,
    /,
) -> dict[str, Array]:
    _, size = _single_axis_and_size(population.batch)
    active_count = (
        jnp.asarray(size, dtype=jnp.float64)
        if population.active is None
        else jnp.sum(jnp.asarray(population.active.data, dtype=jnp.float64))
    )
    return {
        "refresh_count": jnp.asarray(population.refresh_count, dtype=jnp.float64),
        "last_refresh": jnp.asarray(population.last_refresh, dtype=jnp.float64),
        "point_count": jnp.asarray(size, dtype=jnp.float64),
        "active_point_count": active_count,
        "effective_sample_size": active_count,
        "mean_age": jnp.mean(jnp.asarray(population.age.data, dtype=jnp.float64)),
    }


class CollocationPolicy(AbstractCollocationPolicy):
    """Configuration for the retained paired-point collocation policies."""

    algorithm: CollocationAlgorithm
    refresh_every: int
    sampler: UnitDesign
    candidate_multiplier: int
    exponent: Array
    uniform_floor: Array
    min_replace_fraction: Array
    max_retain_fraction: Array
    initial_active_fraction: Array
    refinement_fraction: Array
    epsilon: Array

    def __init__(
        self,
        algorithm: CollocationAlgorithm = "periodic",
        *,
        refresh_every: int = 100,
        sampler: DesignLike = "sobol_scrambled",
        candidate_multiplier: int = 10,
        exponent: float = 1.0,
        uniform_floor: float = 1.0,
        min_replace_fraction: float = 0.0,
        max_retain_fraction: float = 1.0,
        initial_active_fraction: float = 0.5,
        refinement_fraction: float = 0.05,
        epsilon: float = 1e-12,
    ) -> None:
        algorithm = parse(algorithm, CollocationAlgorithm, "algorithm")
        if int(refresh_every) <= 0:
            raise ValueError("refresh_every must be positive.")
        if int(candidate_multiplier) <= 0:
            raise ValueError("candidate_multiplier must be positive.")
        exponent = finite_real_scalar(exponent, "exponent")
        uniform_floor = finite_real_scalar(uniform_floor, "uniform_floor")
        if exponent < 0.0 or uniform_floor < 0.0:
            raise ValueError("exponent and uniform_floor must be non-negative.")
        if not 0.0 <= float(min_replace_fraction) <= 1.0:
            raise ValueError("min_replace_fraction must lie in [0, 1].")
        if not 0.0 <= float(max_retain_fraction) <= 1.0:
            raise ValueError("max_retain_fraction must lie in [0, 1].")
        if not 0.0 < float(initial_active_fraction) <= 1.0:
            raise ValueError("initial_active_fraction must lie in (0, 1].")
        if not 0.0 < float(refinement_fraction) <= 1.0:
            raise ValueError("refinement_fraction must lie in (0, 1].")
        epsilon = positive_finite_float(epsilon, "epsilon")
        self.algorithm = algorithm
        self.refresh_every = int(refresh_every)
        self.sampler = resolve_design(sampler)
        self.candidate_multiplier = int(candidate_multiplier)
        self.exponent = jnp.asarray(exponent, dtype=jnp.float64)
        self.uniform_floor = jnp.asarray(uniform_floor, dtype=jnp.float64)
        self.min_replace_fraction = jnp.asarray(min_replace_fraction, dtype=jnp.float64)
        self.max_retain_fraction = jnp.asarray(max_retain_fraction, dtype=jnp.float64)
        self.initial_active_fraction = jnp.asarray(
            initial_active_fraction, dtype=jnp.float64
        )
        self.refinement_fraction = jnp.asarray(refinement_fraction, dtype=jnp.float64)
        self.epsilon = jnp.asarray(epsilon, dtype=jnp.float64)

    def should_refresh(
        self,
        population: CollocationPopulation,
        iter_: int | Array,
    ) -> Array:
        step = jnp.asarray(iter_, dtype=jnp.int32)
        return (step - population.last_refresh) >= self.refresh_every

    def initialize(
        self,
        constraint: PointwiseSamplingTerm,
        /,
        *,
        key: PRNGKey = DOC_KEY0,
    ) -> CollocationPopulation:
        _point_sampling(constraint)
        batch = constraint.sample(key=key)
        if not isinstance(batch, PointBatch):
            raise TypeError("Adaptive collocation currently requires a PointBatch.")
        axis, n = _single_axis_and_size(batch)
        active = None
        if self.algorithm == "rar_d":
            n_active = max(1, int(round(n * float(self.initial_active_fraction))))
            active = cx.AxisArray(
                (jnp.arange(n) < n_active).astype("float64"),
                dims=(axis,),
            )
        return CollocationPopulation(batch, active=active)

    def loss_batch_and_weight(
        self,
        population: CollocationPopulation,
        /,
    ) -> tuple[PointBatch, cx.AxisArray | None]:
        return population.batch, population.loss_weight()

    def data_metrics(
        self,
        population: CollocationPopulation,
        /,
    ) -> dict[str, Array]:
        return _collocation_population_metrics(population)

    def refresh_residual_evaluations(
        self,
        population: CollocationPopulation,
        /,
    ) -> int:
        _, size = _single_axis_and_size(population.batch)
        if self.algorithm == "periodic":
            return 0
        if self.algorithm == "r3":
            return size
        if population.active is None:
            return size * self.candidate_multiplier
        active_count = int(jnp.sum(jnp.asarray(population.active.data) > 0))
        return 0 if active_count == size else size * self.candidate_multiplier

    def refresh(
        self,
        constraint: PointwiseSamplingTerm,
        functions: Mapping[str, DomainFunction],
        population: CollocationPopulation,
        /,
        *,
        key: PRNGKey = DOC_KEY0,
        iter_: int | Array,
    ) -> CollocationPopulation:
        step = jnp.asarray(iter_, dtype=jnp.int32)
        if self.algorithm == "periodic":
            batch = constraint.sample(key=key)
            if not isinstance(batch, PointBatch):
                raise TypeError("Adaptive collocation currently requires a PointBatch.")
            out = _replace_all(population, batch)
        elif self.algorithm == "r3":
            out = self._refresh_r3(constraint, functions, population, key=key)
        else:
            out = self._refresh_rar_d(constraint, functions, population, key=key)
        return CollocationPopulation(
            out.batch,
            active=out.active,
            age=out.age,
            refresh_count=population.refresh_count + 1,
            last_refresh=step,
        )

    def _scores(
        self,
        constraint: PointwiseSamplingTerm,
        functions: Mapping[str, DomainFunction],
        batch: PointBatch,
        /,
        *,
        key: PRNGKey,
    ) -> cx.AxisArray:
        score = constraint.pointwise_score(functions, batch, key=key)
        axis, n = _single_axis_and_size(batch)
        _validate_axis_field(score, axis=axis, size=n, name="pointwise score")
        data = jax.lax.stop_gradient(jnp.asarray(score.data, dtype=jnp.float64))
        return cx.AxisArray(_admit_scores(data), axes=score.layout)

    def _refresh_r3(
        self,
        constraint: PointwiseSamplingTerm,
        functions: Mapping[str, DomainFunction],
        population: CollocationPopulation,
        *,
        key: PRNGKey,
    ) -> CollocationPopulation:
        sampling = _point_sampling(constraint)
        axis, n = _single_axis_and_size(population.batch)
        scores = self._scores(
            constraint,
            functions,
            population.batch,
            key=jr.fold_in(key, 1),
        )
        score_data = jnp.asarray(scores.data, dtype=jnp.float64)
        retain = score_data > jnp.mean(score_data)
        max_retain = int(round(n * float(self.max_retain_fraction)))
        min_replace = int(round(n * float(self.min_replace_fraction)))
        max_retain = min(max_retain, n - min_replace)
        order = jnp.argsort(score_data)[::-1]
        eligible = order[retain[order]]
        keep_n = min(eligible.shape[0], max_retain)
        keep_idx = eligible[:keep_n]
        new_n = n - keep_n
        replacement = constraint.component.sample(
            PointSampling(
                new_n,
                layout=sampling.layout,
                design=self.sampler,
            ),
            key=jr.fold_in(key, 2),
        )
        if not isinstance(replacement, PointBatch):
            raise TypeError("R3 requires a PointBatch replacement population.")
        batch = _concat_batches(
            _take_batch(population.batch, keep_idx),
            replacement,
        )
        age = cx.AxisArray(
            jnp.concatenate(
                [
                    population.age.data[keep_idx] + 1,
                    jnp.zeros((new_n,), dtype=jnp.int32),
                ]
            ),
            dims=(axis,),
        )
        return CollocationPopulation(batch, age=age)

    def _refresh_rar_d(
        self,
        constraint: PointwiseSamplingTerm,
        functions: Mapping[str, DomainFunction],
        population: CollocationPopulation,
        *,
        key: PRNGKey,
    ) -> CollocationPopulation:
        sampling = _point_sampling(constraint)
        if population.active is None:
            raise ValueError("RAR-D population requires an active mask.")
        axis, n = _single_axis_and_size(population.batch)
        active_n = int(jnp.sum(population.active.data > 0))
        add_n = min(
            max(1, int(round(n * float(self.refinement_fraction)))),
            n - active_n,
        )
        if add_n == 0:
            return population
        candidate_n = n * self.candidate_multiplier
        candidate = constraint.component.sample(
            PointSampling(
                candidate_n,
                layout=sampling.layout,
                design=self.sampler,
            ),
            key=jr.fold_in(key, 1),
        )
        if not isinstance(candidate, PointBatch):
            raise TypeError("RAR-D requires PointBatch candidates.")
        scores = self._scores(
            constraint,
            functions,
            candidate,
            key=jr.fold_in(key, 2),
        )
        score_data = jnp.asarray(scores.data, dtype=jnp.float64)
        centered, peak = _shifted_log_signal(score_data, self.exponent, self.epsilon)
        log_mean = jax.scipy.special.logsumexp(centered) - jnp.log(
            jnp.asarray(candidate_n, dtype=score_data.dtype)
        )
        log_scale = jnp.minimum(-log_mean, peak - jnp.log(self.epsilon))
        logits = jnp.where(
            self.uniform_floor > 0.0,
            jnp.logaddexp(centered + log_scale, jnp.log(self.uniform_floor)),
            centered,
        )
        probabilities = jax.nn.softmax(logits)
        idx = jr.choice(
            jr.fold_in(key, 3),
            candidate_n,
            shape=(add_n,),
            replace=True,
            p=probabilities,
        )
        additions = _take_batch(candidate, idx)
        target_idx = jnp.arange(active_n, active_n + add_n)
        batch = _set_batch_rows(population.batch, target_idx, additions)
        active = population.active.data.at[target_idx].set(1.0)
        age = cx.AxisArray(
            population.age.data.at[target_idx].set(jnp.asarray(0, dtype=jnp.int32)),
            dims=(axis,),
        )
        return CollocationPopulation(
            batch,
            active=cx.AxisArray(active, dims=(axis,)),
            age=age,
        )


def PeriodicCollocation(**kwargs: Any) -> CollocationPolicy:
    return CollocationPolicy("periodic", **kwargs)


def R3(**kwargs: Any) -> CollocationPolicy:
    return CollocationPolicy("r3", **kwargs)


def RARD(**kwargs: Any) -> CollocationPolicy:
    return CollocationPolicy("rar_d", **kwargs)


def _single_axis_and_size(batch: PointBatch) -> tuple[str, int]:
    axes = batch.structure.axis_names
    if axes is None or len(axes) != 1:
        raise ValueError(
            "Adaptive collocation currently requires exactly one sampling axis."
        )
    axis = axes[0]
    size: int | None = None
    for leaf in jtu.tree_leaves(
        batch.points, is_leaf=lambda x: isinstance(x, cx.AxisArray)
    ):
        if isinstance(leaf, cx.AxisArray) and axis in leaf.named_shape:
            candidate = int(leaf.named_shape[axis])
            if size is None:
                size = candidate
            elif size != candidate:
                raise ValueError("Batch fields disagree on adaptive sampling-axis size.")
    if size is None:
        raise ValueError("Could not infer adaptive sampling-axis size.")
    return axis, size


def _validate_axis_field(field: cx.AxisArray, *, axis: str, size: int, name: str) -> None:
    if field.dims != (axis,):
        raise ValueError(f"{name} must have dims ({axis!r},), got {field.dims}.")
    if field.data.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {field.data.shape}.")


def _map_batch_fields(batch: PointBatch, fn: Callable[[object], object]) -> PointBatch:
    points = jtu.tree_map(fn, batch.points, is_leaf=lambda x: isinstance(x, cx.AxisArray))
    metadata = jtu.tree_map(
        fn,
        batch.metadata,
        is_leaf=lambda x: isinstance(x, cx.AxisArray),
    )
    return PointBatch(frozendict(points), batch.structure, metadata=frozendict(metadata))


def _take_batch(batch: PointBatch, indices: Array) -> PointBatch:
    axis, _ = _single_axis_and_size(batch)

    def take(field: object) -> object:
        if not isinstance(field, cx.AxisArray) or axis not in field.named_dims:
            return field
        pos = field.dims.index(axis)
        return cx.AxisArray(jnp.take(field.data, indices, axis=pos), dims=field.dims)

    return _map_batch_fields(batch, take)


def _concat_batches(left: PointBatch, right: PointBatch) -> PointBatch:
    if left.structure != right.structure:
        raise ValueError("Cannot concatenate batches with different structures.")
    axis, _ = _single_axis_and_size(right)

    def concat(a: object, b: object) -> object:
        if not isinstance(a, cx.AxisArray) or not isinstance(b, cx.AxisArray):
            if a != b:
                raise ValueError("Fixed batch leaves differ during concatenation.")
            return a
        if axis not in a.named_dims:
            return a
        pos = a.dims.index(axis)
        return cx.AxisArray(jnp.concatenate([a.data, b.data], axis=pos), dims=a.dims)

    points = jtu.tree_map(
        concat,
        left.points,
        right.points,
        is_leaf=lambda x: isinstance(x, cx.AxisArray),
    )
    if left.metadata.keys() != right.metadata.keys():
        raise ValueError("Cannot concatenate batches with different metadata fields.")
    metadata = jtu.tree_map(
        concat,
        left.metadata,
        right.metadata,
        is_leaf=lambda x: isinstance(x, cx.AxisArray),
    )
    return PointBatch(
        frozendict(points),
        left.structure,
        metadata=frozendict(metadata),
    )


def _set_batch_rows(target: PointBatch, indices: Array, source: PointBatch) -> PointBatch:
    axis, _ = _single_axis_and_size(target)

    def set_rows(a: object, b: object) -> object:
        if not isinstance(a, cx.AxisArray) or not isinstance(b, cx.AxisArray):
            return a
        if axis not in a.named_dims:
            return a
        pos = a.dims.index(axis)
        data = jnp.moveaxis(a.data, pos, 0)
        values = jnp.moveaxis(b.data, pos, 0)
        data = data.at[indices].set(values)
        return cx.AxisArray(jnp.moveaxis(data, 0, pos), dims=a.dims)

    points = jtu.tree_map(
        set_rows,
        target.points,
        source.points,
        is_leaf=lambda x: isinstance(x, cx.AxisArray),
    )
    if target.metadata.keys() != source.metadata.keys():
        raise ValueError(
            "Cannot replace rows from a batch with different metadata fields."
        )
    metadata = jtu.tree_map(
        set_rows,
        target.metadata,
        source.metadata,
        is_leaf=lambda x: isinstance(x, cx.AxisArray),
    )
    return PointBatch(
        frozendict(points),
        target.structure,
        metadata=frozendict(metadata),
    )


def _replace_all(
    population: CollocationPopulation,
    batch: PointBatch,
) -> CollocationPopulation:
    return CollocationPopulation(batch)


__all__ = [
    "AbstractCollocationPolicy",
    "CollocationPolicy",
    "CollocationPopulation",
    "PeriodicCollocation",
    "R3",
    "RARD",
]
