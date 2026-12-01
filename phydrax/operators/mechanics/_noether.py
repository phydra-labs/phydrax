#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple, TYPE_CHECKING

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from phydrax.domain import DomainFunction, FunctionBinding, PointwiseEvaluator
from phydrax.ein import contract

from ..._strict import StrictModule
from ...typing import checked, parse
from ._lagrangian import (
    _ADEngine,
    _ADMode,
    _along_trajectory,
    _configuration_gradient,
    _state_coordinate,
    _trajectory_dependencies,
    _trajectory_time_derivative,
    canonical_momentum,
)


if TYPE_CHECKING:
    from ...nn._keys import EvalKey


class NoetherBalanceTerms(StrictModule):
    r"""Pointwise values in $\dot J=S+r\cdot\xi+Q\cdot\xi$."""

    charge: Array
    charge_rate: Array
    symmetry_defect: Array
    equation_contribution: Array
    force_contribution: Array


@dataclass(frozen=True, slots=True)
class _Binding:
    time: str
    configuration: str
    velocity: str
    shape: tuple[int, ...]
    mode: _ADMode
    engine: _ADEngine
    charge_deps: tuple[str, ...]

    def along(
        self, field: DomainFunction, trajectory: DomainFunction, velocity: DomainFunction
    ) -> DomainFunction:
        return _along_trajectory(
            field,
            trajectory,
            velocity,
            configuration_var=self.configuration,
            velocity_var=self.velocity,
        )

    def derivative(self, field: DomainFunction, /) -> DomainFunction:
        return _trajectory_time_derivative(
            field, time_var=self.time, mode=self.mode, ad_engine=self.engine
        )


def _coordinates(deps: tuple[str, ...], args: tuple[Any, ...], /) -> dict[str, Any]:
    if len(deps) != len(args):
        raise ValueError(f"Expected one coordinate for each dependency {deps!r}.")
    return dict(zip(deps, args, strict=True))


def _at(
    field: DomainFunction,
    coordinates: Mapping[str, Any],
    key: EvalKey,
    kwargs: Mapping[str, Any],
    /,
) -> Any:
    return field.func(*(coordinates[label] for label in field.deps), key=key, **kwargs)


def _real(value: Any, shape: tuple[int, ...], role: str, /) -> Array:
    value = jnp.asarray(value)
    if value.shape != shape or not (
        jnp.issubdtype(value.dtype, jnp.floating)
        or jnp.issubdtype(value.dtype, jnp.integer)
    ):
        required = "a real scalar" if not shape else f"a real vector of shape {shape}"
        raise ValueError(
            f"{role} must return {required}; got {value.shape}, {value.dtype}."
        )
    return value


def _pair(covector: Array, vector: Array, /) -> Array:
    return contract("i,i->", jnp.atleast_1d(covector), jnp.atleast_1d(vector))


class _ChargeValues(NamedTuple):
    density: Array
    momentum: Array
    velocity: Array
    tau: Array
    eta: Array
    gauge: Array

    def charge(self, characteristic: Array, /) -> Array:
        return _pair(self.momentum, characteristic) + self.density * self.tau - self.gauge


class _ChargePaths(NamedTuple):
    density: DomainFunction
    momentum: DomainFunction
    velocity: DomainFunction
    tau: DomainFunction
    eta: DomainFunction
    gauge: DomainFunction | None

    def values(
        self,
        coordinates: Mapping[str, Any],
        shape: tuple[int, ...],
        key: EvalKey,
        kwargs: Mapping[str, Any],
        /,
    ) -> _ChargeValues:
        density = _real(_at(self.density, coordinates, key, kwargs), (), "Lagrangian")
        return _ChargeValues(
            density,
            _real(_at(self.momentum, coordinates, key, kwargs), shape, "Momentum"),
            _real(
                _at(self.velocity, coordinates, key, kwargs), shape, "Trajectory velocity"
            ),
            _real(_at(self.tau, coordinates, key, kwargs), (), "Time generator"),
            _real(
                _at(self.eta, coordinates, key, kwargs), shape, "Configuration generator"
            ),
            jnp.zeros_like(density)
            if self.gauge is None
            else _real(_at(self.gauge, coordinates, key, kwargs), (), "Boundary term"),
        )


_ChargeIndices = tuple[int, int, int, int, int | None]


class _NoetherCharge(StrictModule):
    sources: tuple[DomainFunction, ...]
    indices: _ChargeIndices = eqx.field(static=True)
    binding: _Binding = eqx.field(static=True)

    def paths(self) -> _ChargePaths:
        trajectory_index, lagrangian_index, tau_index, eta_index, gauge_index = (
            self.indices
        )
        trajectory = self.sources[trajectory_index]
        lagrangian = self.sources[lagrangian_index]
        binding = self.binding
        velocity = binding.derivative(trajectory)

        def along(field: DomainFunction) -> DomainFunction:
            return binding.along(field, trajectory, velocity)

        return _ChargePaths(
            along(lagrangian),
            along(
                canonical_momentum(
                    lagrangian,
                    velocity_var=binding.velocity,
                    mode=binding.mode,
                    ad_engine=binding.engine,
                )
            ),
            velocity,
            along(self.sources[tau_index]),
            along(self.sources[eta_index]),
            None if gauge_index is None else along(self.sources[gauge_index]),
        )

    def as_field(self) -> DomainFunction:
        return DomainFunction(
            domain=self.sources[self.indices[0]].domain,
            deps=self.binding.charge_deps,
            func=PointwiseEvaluator(
                self, binding=FunctionBinding(pass_key=True, pass_iter=True)
            ),
        )

    def __call__(self, *args: Any, key: EvalKey = None, **kwargs: Any) -> Array:
        coordinates = _coordinates(self.binding.charge_deps, args)
        values = self.paths().values(coordinates, self.binding.shape, key, kwargs)
        return values.charge(values.eta - values.velocity * values.tau)


def _along_rate(
    field: DomainFunction | None,
    value: Array,
    binding: _Binding,
    coordinates: Mapping[str, Any],
    key: EvalKey,
    kwargs: Mapping[str, Any],
    /,
) -> Array:
    if field is None or binding.time not in field.deps:
        return jnp.zeros_like(value)
    if jnp.issubdtype(value.dtype, jnp.integer):
        # Literal integer generators/gauges are valid real point values. Cast
        # before differentiating rather than admitting an AD float0 tangent.
        dtype = jnp.result_type(value, 0.0)
        source = field.func

        def as_real(*args: Any, **kw: Any) -> Array:
            return jnp.asarray(source(*args, **kw), dtype=dtype)

        field = DomainFunction(domain=field.domain, deps=field.deps, func=as_real)
    return _at(binding.derivative(field), coordinates, key, kwargs)


class NoetherBalance(StrictModule):
    """Prepared pointwise observation of a declared continuous-time symmetry.

    Construct with :func:`noether_balance`. The original source fields remain
    live PyTree leaves; derivative and pullback fields are bound when evaluated.
    """

    _sources: tuple[DomainFunction, ...]
    _charge_indices: _ChargeIndices = eqx.field(static=True)
    _charge_source_count: int = eqx.field(static=True)
    _force_index: int | None = eqx.field(static=True)
    _binding: _Binding = eqx.field(static=True)
    deps: tuple[str, ...] = eqx.field(static=True)

    def _charge_callable(self) -> _NoetherCharge:
        return _NoetherCharge(
            self._sources[: self._charge_source_count],
            self._charge_indices,
            self._binding,
        )

    @property
    def charge(self) -> DomainFunction:
        """Scalar charge field, requiring neither acceleration nor force."""
        return self._charge_callable().as_field()

    def evaluate(
        self, *coordinates: Any, key: EvalKey = None, **kwargs: Any
    ) -> NoetherBalanceTerms:
        """Evaluate all five scalars at one point in ``deps`` order."""
        charge_callable = self._charge_callable()
        paths = charge_callable.paths()
        binding = self._binding
        point = _coordinates(self.deps, coordinates)
        values = paths.values(point, binding.shape, key, kwargs)
        xi = values.eta - values.velocity * values.tau
        charge = values.charge(xi)
        charge_rate = _at(
            binding.derivative(charge_callable.as_field()), point, key, kwargs
        )
        trajectory = self._sources[self._charge_indices[0]]
        lagrangian = self._sources[self._charge_indices[1]]
        configuration_gradient = _configuration_gradient(
            lagrangian,
            configuration_var=binding.configuration,
            mode=binding.mode,
            ad_engine=binding.engine,
        )
        lq = (
            jnp.zeros_like(values.momentum)
            if configuration_gradient is None
            else _at(
                binding.along(configuration_gradient, trajectory, paths.velocity),
                point,
                key,
                kwargs,
            )
        )
        lt = (
            _at(
                binding.along(binding.derivative(lagrangian), trajectory, paths.velocity),
                point,
                key,
                kwargs,
            )
            if binding.time in lagrangian.deps
            else jnp.zeros_like(values.density)
        )
        tau_rate = _along_rate(paths.tau, values.tau, binding, point, key, kwargs)
        eta_rate = _along_rate(paths.eta, values.eta, binding, point, key, kwargs)
        gauge_rate = _along_rate(paths.gauge, values.gauge, binding, point, key, kwargs)
        symmetry_defect = (
            lt * values.tau
            + _pair(lq, values.eta)
            + _pair(values.momentum, eta_rate - values.velocity * tau_rate)
            + values.density * tau_rate
            - gauge_rate
        )
        residual = _at(binding.derivative(paths.momentum), point, key, kwargs) - lq
        if self._force_index is None:
            force_contribution = jnp.zeros_like(charge)
        else:
            force_path = binding.along(
                self._sources[self._force_index], trajectory, paths.velocity
            )
            force = _real(
                _at(force_path, point, key, kwargs), binding.shape, "Generalized force"
            )
            residual = residual - force
            force_contribution = _pair(force, xi)
        return NoetherBalanceTerms(
            charge, charge_rate, symmetry_defect, _pair(residual, xi), force_contribution
        )


@checked
def noether_balance(
    trajectory: DomainFunction,
    lagrangian: DomainFunction,
    /,
    *,
    time_generator: DomainFunction,
    configuration_generator: DomainFunction,
    boundary_term: DomainFunction | None = None,
    generalized_force: DomainFunction | None = None,
    time_var: str = "t",
    configuration_var: str = "q",
    velocity_var: str = "v",
    mode: _ADMode = "reverse",
    ad_engine: _ADEngine = "auto",
) -> NoetherBalance:
    r"""Bind a point-symmetry declaration and observe its Noether balance.

    With $p=L_v$, $v=\dot q$, $\xi=\eta-v\tau$, and gauge term $B$, the
    charge is $J=p\cdot\xi+L\tau-B$. The separately differentiated charge
    rate balances the variational symmetry defect, the equation contribution
    $(\dot p-L_q-Q)\cdot\xi$, and the source $Q\cdot\xi$.

    The time generator $\tau$ and boundary term $B$ are scalar fields; the
    configuration generator $\eta$ and generalized force $Q$ match the
    configuration event shape. The generators and boundary term may depend on
    time, configuration, or unchanged trajectory parameters, not velocity.
    Omit $B$ or $Q$ to set it to zero. Unchanged dependencies must have compatible
    coordinate schemas. Time must be a differentiable scalar coordinate of
    the trajectory. An absent Lagrangian time dependence means $L_t=0$.

    Charge evaluation only uses first derivatives of the trajectory and
    Lagrangian. The balance also needs second derivatives of these fields and
    first derivatives of the generators and gauge along the trajectory. Use
    only where these classical derivatives exist, not at jumps or impacts.
    This is a pointwise diagnostic, not a proof of global symmetry or conservation.
    """
    if len({time_var, configuration_var, velocity_var}) != 3:
        raise ValueError("Time, configuration, and velocity labels must be distinct.")
    if time_var not in trajectory.deps:
        raise ValueError(f"Trajectory must depend on its time coordinate {time_var!r}.")
    time = trajectory.domain.coordinate(time_var)
    if time.kind != "scalar" or not time.differentiable:
        raise ValueError("Time must be a differentiable scalar coordinate.")
    mode = parse(mode, _ADMode, "mode")
    ad_engine = parse(ad_engine, _ADEngine, "ad_engine")
    state = _state_coordinate(
        lagrangian, configuration_var=configuration_var, velocity_var=velocity_var
    )
    shape = state.event_shape
    if shape is None:
        raise RuntimeError("The validated velocity coordinate has no dense event shape.")
    charge_labels = set(trajectory.deps)
    force_labels: tuple[str, ...] = ()
    for role, source in (
        ("Lagrangian", lagrangian),
        ("Time generator", time_generator),
        ("Configuration generator", configuration_generator),
        ("Boundary term", boundary_term),
        ("Generalized force", generalized_force),
    ):
        if source is None:
            continue
        if role in ("Time generator", "Configuration generator", "Boundary term") and (
            velocity_var in source.deps
        ):
            raise ValueError(f"{role} cannot depend on velocity in a point symmetry.")
        for label in (configuration_var, velocity_var):
            if label in source.deps and not source.domain.coordinate(label).compatible(
                state
            ):
                raise ValueError(
                    f"{role} has an incompatible state coordinate {label!r}."
                )
        labels = _trajectory_dependencies(
            source,
            trajectory,
            configuration_var=configuration_var,
            velocity_var=velocity_var,
        )
        if role == "Generalized force":
            force_labels = labels
        else:
            charge_labels.update(labels)
    deps = tuple(label for label in trajectory.domain.labels if label in charge_labels)
    balance_deps = tuple(
        label
        for label in trajectory.domain.labels
        if label in charge_labels or label in force_labels
    )

    sources: list[DomainFunction] = []

    def index(source: DomainFunction) -> int:
        for position, existing in enumerate(sources):
            if existing is source:
                return position
        sources.append(source)
        return len(sources) - 1

    charge_indices = (
        index(trajectory),
        index(lagrangian),
        index(time_generator),
        index(configuration_generator),
        None if boundary_term is None else index(boundary_term),
    )
    charge_source_count = len(sources)
    force_index = None if generalized_force is None else index(generalized_force)
    return NoetherBalance(
        tuple(sources),
        charge_indices,
        charge_source_count,
        force_index,
        _Binding(time_var, configuration_var, velocity_var, shape, mode, ad_engine, deps),
        balance_deps,
    )


__all__ = ["NoetherBalance", "NoetherBalanceTerms", "noether_balance"]
