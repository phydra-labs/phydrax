#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from math import prod
from typing import Any, cast, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._assignment_core import hungarian_assignment_one
from .._compute._csr import csr_compute_available, dae_matching_and_scc
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._identity import callable_payload
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..typing import parse
from ._differential_algebraic import DAERole, DAEStructure, DifferentialAlgebraicSystem
from ._layout import InputLayout


DAETearingPolicy: TypeAlias = Literal["none", "automatic", "declared"]


def _identifier(value: str, owner: str, /) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{owner} must be a non-empty string.")
    return value.strip()


def _shape(value: Sequence[int], owner: str, /) -> tuple[int, ...]:
    result = tuple(value)
    if any(size <= 0 for size in result):
        raise ValueError(f"{owner} dimensions must be positive.")
    return result


def _positive_scale(value: ArrayLike, shape: tuple[int, ...], owner: str, /) -> Array:
    array = jnp.asarray(value)
    if jnp.issubdtype(array.dtype, jnp.complexfloating):
        raise TypeError(f"{owner} must be real-valued.")
    if array.shape not in ((), shape):
        raise ValueError(f"{owner} must be scalar or have shape {shape}.")
    if not jnp.issubdtype(array.dtype, jnp.inexact):
        array = array.astype("float64")
    scale = jnp.broadcast_to(array, shape)
    return eqx.error_if(
        scale,
        jnp.any(~jnp.isfinite(scale)) | jnp.any(scale <= 0),
        f"{owner} must be positive and finite.",
    )


def _unshaped_positive_scale(value: ArrayLike, owner: str, /) -> Array:
    array = jnp.asarray(value)
    if jnp.issubdtype(array.dtype, jnp.complexfloating):
        raise TypeError(f"{owner} must be real-valued.")
    if not jnp.issubdtype(array.dtype, jnp.inexact):
        array = array.astype("float64")
    return eqx.error_if(
        array,
        jnp.any(~jnp.isfinite(array)) | jnp.any(array <= 0),
        f"{owner} must be positive and finite.",
    )


class DAEDerivativeIncidence(StrictModule, NonTrainableState):
    variable_name: str = eqx.field(static=True)
    derivative_order: int = eqx.field(static=True)

    def __init__(self, variable_name: str, derivative_order: int = 0, /) -> None:
        if not isinstance(derivative_order, int) or isinstance(derivative_order, bool):
            raise TypeError("derivative_order must be an integer.")
        if derivative_order < 0:
            raise ValueError("derivative_order must be nonnegative.")
        self.variable_name = _identifier(variable_name, "variable_name")
        self.derivative_order = derivative_order


class DAEVariableBlock(StrictModule, NonTrainableState):
    name: str = eqx.field(static=True)
    shape: tuple[int, ...] = eqx.field(static=True)
    maximum_derivative_order: int = eqx.field(static=True)
    state_scale: Array
    rate_scale: Array

    def __init__(
        self,
        name: str,
        shape: Sequence[int] = (),
        maximum_derivative_order: int = 1,
        /,
        *,
        state_scale: ArrayLike = 1.0,
        rate_scale: ArrayLike = 1.0,
    ) -> None:
        if not isinstance(maximum_derivative_order, int) or isinstance(
            maximum_derivative_order, bool
        ):
            raise TypeError("maximum_derivative_order must be an integer.")
        if maximum_derivative_order < 0:
            raise ValueError("maximum_derivative_order must be nonnegative.")
        shape_ = _shape(shape, "DAEVariableBlock shape") if shape else ()
        self.name = _identifier(name, "DAEVariableBlock name")
        self.shape = shape_
        self.maximum_derivative_order = maximum_derivative_order
        self.state_scale = _positive_scale(
            state_scale, shape_, "DAEVariableBlock state_scale"
        )
        self.rate_scale = _positive_scale(
            rate_scale, shape_, "DAEVariableBlock rate_scale"
        )

    @property
    def size(self) -> int:
        return prod(self.shape) if self.shape else 1


class _DAEExecutionVariable(StrictModule, NonTrainableState):
    """Hashable structural variable metadata retained by compiled callables."""

    name: str = eqx.field(static=True)
    shape: tuple[int, ...] = eqx.field(static=True)
    maximum_derivative_order: int = eqx.field(static=True)

    @property
    def size(self) -> int:
        return prod(self.shape) if self.shape else 1


class DAEJet(StrictModule):
    """Finite named variable jet supplied to declared residual blocks."""

    derivatives: tuple[tuple[Array, ...], ...]
    variable_names: tuple[str, ...] = eqx.field(static=True)

    def __init__(
        self, variable_names: Sequence[str], derivatives: Sequence[Sequence[ArrayLike]], /
    ) -> None:
        names = tuple(variable_names)
        values = tuple(tuple(jnp.asarray(value) for value in jet) for jet in derivatives)
        if len(names) != len(values) or len(set(names)) != len(names):
            raise ValueError("DAEJet names and derivative blocks must be unique/aligned.")
        if any(not jet for jet in values):
            raise ValueError("Every DAEJet variable requires a zeroth derivative.")
        self.variable_names = names
        self.derivatives = values

    def value(self, variable_name: str, derivative_order: int = 0, /) -> Array:
        try:
            index = self.variable_names.index(variable_name)
        except ValueError as error:
            raise KeyError(f"Unknown DAE jet variable {variable_name!r}.") from error
        if derivative_order < 0 or derivative_order >= len(self.derivatives[index]):
            raise KeyError(
                f"Derivative order {derivative_order} is unavailable for {variable_name!r}."
            )
        return self.derivatives[index][derivative_order]

    def restrict(self, variable_names: Sequence[str], /) -> DAEJet:
        names = tuple(variable_names)
        return DAEJet(
            names,
            tuple(self.derivatives[self.variable_names.index(name)] for name in names),
        )


AutonomousDAEEquationResidual = Callable[[Array, DAEJet, Any], Array]
InputDAEEquationResidual = Callable[[Array, DAEJet, Array, Any], Array]
DAEEquationResidual = AutonomousDAEEquationResidual | InputDAEEquationResidual


class DAEEquationBlock(StrictModule, NonTrainableState):
    name: str = eqx.field(static=True)
    residual: DAEEquationResidual
    incidence: tuple[DAEDerivativeIncidence, ...]
    residual_scale: Array
    residual_semantic_id: str = eqx.field(static=True)
    residual_numeric_id: str = eqx.field(static=True)

    def __init__(
        self,
        name: str,
        residual: DAEEquationResidual,
        incidence: Sequence[DAEDerivativeIncidence],
        /,
        *,
        residual_semantic_id: str | None = None,
        residual_numeric_id: str | None = None,
        residual_scale: ArrayLike = 1.0,
    ) -> None:
        edges = tuple(incidence)
        if not callable(residual):
            raise TypeError("DAEEquationBlock residual must be callable.")
        if not edges or any(
            not isinstance(edge, DAEDerivativeIncidence) for edge in edges
        ):
            raise ValueError("DAEEquationBlock requires declared derivative incidence.")
        identities = tuple((edge.variable_name, edge.derivative_order) for edge in edges)
        if len(set(identities)) != len(identities):
            raise ValueError("DAEEquationBlock incidence edges must be unique.")
        residual_identity = callable_payload(
            residual,
            semantic_id=residual_semantic_id,
            numeric_id=residual_numeric_id,
        )
        self.name = _identifier(name, "DAEEquationBlock name")
        self.residual = residual
        self.incidence = edges
        self.residual_scale = _unshaped_positive_scale(
            residual_scale, "DAEEquationBlock residual_scale"
        )
        self.residual_semantic_id = residual_identity["semantic_content_id"]
        self.residual_numeric_id = residual_identity["numeric_content_id"]


class DAEPort(StrictModule, NonTrainableState):
    name: str = eqx.field(static=True)
    potentials: tuple[str, ...] = eqx.field(static=True)
    flows: tuple[str, ...] = eqx.field(static=True)

    def __init__(
        self, name: str, potentials: Sequence[str], flows: Sequence[str], /
    ) -> None:
        potentials_ = tuple(_identifier(value, "potential") for value in potentials)
        flows_ = tuple(_identifier(value, "flow") for value in flows)
        if not potentials_ and not flows_:
            raise ValueError(
                "A DAEPort requires at least one potential or flow variable."
            )
        if len(set(potentials_ + flows_)) != len(potentials_ + flows_):
            raise ValueError("DAEPort variables must be unique.")
        self.name = _identifier(name, "DAEPort name")
        self.potentials = potentials_
        self.flows = flows_


class DAEConnection(StrictModule, NonTrainableState):
    port_ids: tuple[str, ...] = eqx.field(static=True)
    orientations: tuple[int, ...] = eqx.field(static=True)

    def __init__(self, port_ids: Sequence[str], orientations: Sequence[int], /) -> None:
        ports = tuple(_identifier(value, "port_id") for value in port_ids)
        signs = tuple(orientations)
        if len(ports) < 2 or len(ports) != len(signs) or len(set(ports)) != len(ports):
            raise ValueError("A connection requires at least two unique oriented ports.")
        if any(sign not in (-1, 1) for sign in signs):
            raise ValueError("Connection orientations must be -1 or +1.")
        self.port_ids = ports
        self.orientations = signs


class DAEComponent(StrictModule, NonTrainableState):
    name: str = eqx.field(static=True)
    variables: tuple[DAEVariableBlock, ...]
    equations: tuple[DAEEquationBlock, ...]
    ports: tuple[DAEPort, ...]

    def __init__(
        self,
        name: str,
        variables: Sequence[DAEVariableBlock],
        equations: Sequence[DAEEquationBlock],
        ports: Sequence[DAEPort] = (),
        /,
    ) -> None:
        variables_ = tuple(variables)
        equations_ = tuple(equations)
        ports_ = tuple(ports)
        if not variables_ or any(
            not isinstance(value, DAEVariableBlock) for value in variables_
        ):
            raise ValueError("A DAEComponent requires variable blocks.")
        if any(not isinstance(value, DAEEquationBlock) for value in equations_):
            raise TypeError("component equations must be DAEEquationBlock values.")
        if any(not isinstance(value, DAEPort) for value in ports_):
            raise TypeError("component ports must be DAEPort values.")
        variable_names = tuple(value.name for value in variables_)
        if len(set(variable_names)) != len(variable_names):
            raise ValueError("Component variable names must be unique.")
        if len({value.name for value in equations_}) != len(equations_):
            raise ValueError("Component equation names must be unique.")
        if len({value.name for value in ports_}) != len(ports_):
            raise ValueError("Component port names must be unique.")
        variables_set = set(variable_names)
        for equation in equations_:
            unknown = {edge.variable_name for edge in equation.incidence} - variables_set
            if unknown:
                raise ValueError(
                    f"Equation {equation.name!r} references unknown variables {sorted(unknown)}."
                )
            variable_by_name = {value.name: value for value in variables_}
            excessive = tuple(
                (edge.variable_name, edge.derivative_order)
                for edge in equation.incidence
                if edge.derivative_order
                > variable_by_name[edge.variable_name].maximum_derivative_order
            )
            if excessive:
                raise ValueError(
                    f"Equation {equation.name!r} derivative incidence exceeds the "
                    f"declared variable maximum order: {excessive}."
                )
        for port in ports_:
            unknown = set(port.potentials + port.flows) - variables_set
            if unknown:
                raise ValueError(
                    f"Port {port.name!r} references unknown variables {sorted(unknown)}."
                )
        self.name = _identifier(name, "DAEComponent name")
        self.variables = variables_
        self.equations = equations_
        self.ports = ports_


class AcausalDAESource(StrictModule, NonTrainableState):
    components: tuple[DAEComponent, ...]
    connections: tuple[DAEConnection, ...]
    input_layout: InputLayout | None
    source_id: str = eqx.field(static=True)

    def __init__(
        self,
        components: Sequence[DAEComponent],
        connections: Sequence[DAEConnection] = (),
        /,
        *,
        input_layout: InputLayout | None = None,
    ) -> None:
        components_ = tuple(components)
        connections_ = tuple(connections)
        if not components_ or any(
            not isinstance(value, DAEComponent) for value in components_
        ):
            raise ValueError("AcausalDAESource requires DAE components.")
        if any(not isinstance(value, DAEConnection) for value in connections_):
            raise TypeError("connections must be DAEConnection values.")
        if input_layout is not None and not isinstance(input_layout, InputLayout):
            raise TypeError("input_layout must be an InputLayout or None.")
        names = tuple(value.name for value in components_)
        if len(set(names)) != len(names):
            raise ValueError("DAE component names must be unique.")
        port_ids = {
            f"{component.name}.{port.name}"
            for component in components_
            for port in component.ports
        }
        for connection in connections_:
            unknown = set(connection.port_ids) - port_ids
            if unknown:
                raise ValueError(
                    f"Connection references unknown ports {sorted(unknown)}."
                )
        self.components = components_
        self.connections = connections_
        self.input_layout = input_layout
        self.source_id = canonical_fingerprint(
            {
                "kind": "acausal-dae-source",
                "components": [
                    {
                        "name": component.name,
                        "variables": [
                            {
                                "name": variable.name,
                                "shape": list(variable.shape),
                                "maximum_derivative_order": variable.maximum_derivative_order,
                                "scales": array_tree_fingerprint(
                                    {
                                        "state": variable.state_scale,
                                        "rate": variable.rate_scale,
                                    }
                                ),
                            }
                            for variable in component.variables
                        ],
                        "equations": [
                            {
                                "name": equation.name,
                                "incidence": [
                                    [edge.variable_name, edge.derivative_order]
                                    for edge in equation.incidence
                                ],
                                "residual_semantic_id": equation.residual_semantic_id,
                                "residual_numeric_id": equation.residual_numeric_id,
                                "residual_scale": array_tree_fingerprint(
                                    equation.residual_scale
                                ),
                            }
                            for equation in component.equations
                        ],
                        "ports": [
                            {
                                "name": port.name,
                                "potentials": list(port.potentials),
                                "flows": list(port.flows),
                            }
                            for port in component.ports
                        ],
                    }
                    for component in components_
                ],
                "connections": [
                    {
                        "port_ids": list(connection.port_ids),
                        "orientations": list(connection.orientations),
                    }
                    for connection in connections_
                ],
                "input_layout": (
                    None if input_layout is None else input_layout.layout_id
                ),
            }
        )


class DAEStructuralPolicy(StrictModule, NonTrainableState):
    maximum_differentiations: int = eqx.field(static=True)
    maximum_tears: int = eqx.field(static=True)
    tearing: DAETearingPolicy = eqx.field(static=True)
    declared_tears: tuple[str, ...] = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        maximum_differentiations: int,
        maximum_tears: int,
        /,
        *,
        tearing: DAETearingPolicy = "none",
        declared_tears: Sequence[str] = (),
    ) -> None:
        if any(
            not isinstance(value, int) or isinstance(value, bool)
            for value in (maximum_differentiations, maximum_tears)
        ):
            raise TypeError("DAE structural capacities must be integers.")
        if maximum_differentiations < 0 or maximum_tears < 0:
            raise ValueError("DAE structural capacities must be nonnegative.")
        tearing = parse(tearing, DAETearingPolicy, "tearing")
        tears = tuple(_identifier(value, "declared tear") for value in declared_tears)
        if tearing != "declared" and tears:
            raise ValueError("declared_tears require tearing='declared'.")
        self.maximum_differentiations = maximum_differentiations
        self.maximum_tears = maximum_tears
        self.tearing = tearing
        self.declared_tears = tears
        self.policy_id = canonical_fingerprint(
            {
                "kind": "dae-structural-policy",
                "maximum_differentiations": maximum_differentiations,
                "maximum_tears": maximum_tears,
                "tearing": tearing,
                "declared_tears": list(tears),
            }
        )


class DAEStructuralAnalysis(StrictModule, NonTrainableState):
    variable_names: tuple[str, ...] = eqx.field(static=True)
    equation_names: tuple[str, ...] = eqx.field(static=True)
    original_incidence: tuple[tuple[tuple[str, int], ...], ...] = eqx.field(static=True)
    augmented_incidence: tuple[tuple[tuple[str, int], ...], ...] = eqx.field(static=True)
    matching: tuple[tuple[str, str], ...] = eqx.field(static=True)
    differentiation_counts: tuple[int, ...] = eqx.field(static=True)
    unmatched_equations: tuple[str, ...] = eqx.field(static=True)
    unmatched_variables: tuple[str, ...] = eqx.field(static=True)
    block_triangular_order: tuple[str, ...] = eqx.field(static=True)
    selected_tears: tuple[str, ...] = eqx.field(static=True)
    structural_index: int = eqx.field(static=True)
    hypothesis_scope: str = eqx.field(static=True)
    status: str = eqx.field(static=True)
    analysis_id: str = eqx.field(static=True)

    @property
    def successful(self) -> bool:
        return self.status == "success"


class _AssembledEquation(StrictModule, NonTrainableState):
    name: str = eqx.field(static=True)
    residual: Callable[..., Array]
    incidence: tuple[DAEDerivativeIncidence, ...]


class _Assembly(StrictModule, NonTrainableState):
    variables: tuple[DAEVariableBlock, ...]
    equations: tuple[_AssembledEquation, ...]
    residual_scales: tuple[Array, ...]
    input_layout: InputLayout | None
    source_id: str = eqx.field(static=True)


def _local_jet(
    jet: DAEJet,
    local_names: tuple[str, ...],
    global_names: tuple[str, ...],
    /,
) -> DAEJet:
    return DAEJet(
        local_names,
        tuple(jet.derivatives[jet.variable_names.index(name)] for name in global_names),
    )


class _AutonomousComponentResidual(StrictModule):
    residual: AutonomousDAEEquationResidual
    local_names: tuple[str, ...] = eqx.field(static=True)
    global_names: tuple[str, ...] = eqx.field(static=True)

    def __call__(self, time: Array, jet: DAEJet, args: Any, /) -> Array:
        return jnp.asarray(
            self.residual(
                time,
                _local_jet(jet, self.local_names, self.global_names),
                args,
            )
        )


class _InputComponentResidual(StrictModule):
    residual: InputDAEEquationResidual
    local_names: tuple[str, ...] = eqx.field(static=True)
    global_names: tuple[str, ...] = eqx.field(static=True)

    def __call__(self, time: Array, jet: DAEJet, inputs: Array, args: Any, /) -> Array:
        return jnp.asarray(
            self.residual(
                time,
                _local_jet(jet, self.local_names, self.global_names),
                inputs,
                args,
            )
        )


class _PotentialResidual(StrictModule):
    left: str = eqx.field(static=True)
    right: str = eqx.field(static=True)

    def __call__(self, time: Array, jet: DAEJet, args: Any, /) -> Array:
        del time, args
        return jet.value(self.left) - jet.value(self.right)


class _FlowResidual(StrictModule):
    variables: tuple[str, ...] = eqx.field(static=True)
    orientations: tuple[int, ...] = eqx.field(static=True)

    def __call__(self, time: Array, jet: DAEJet, args: Any, /) -> Array:
        del time, args
        values = tuple(
            sign * jet.value(name)
            for name, sign in zip(self.variables, self.orientations, strict=True)
        )
        result = values[0]
        for value in values[1:]:
            result = result + value
        return result


class _InputIgnoredResidual(StrictModule):
    residual: Callable[[Array, DAEJet, Any], Array]

    def __call__(self, time: Array, jet: DAEJet, inputs: Array, args: Any, /) -> Array:
        del inputs
        return self.residual(time, jet, args)


def _assemble(source: AcausalDAESource, /) -> _Assembly:
    variables = []
    equations = []
    equation_scales: dict[str, Array] = {}

    def append_equation(equation: _AssembledEquation, scale: Array, /) -> None:
        equations.append(equation)
        equation_scales[equation.name] = scale

    ports: dict[str, tuple[DAEComponent, DAEPort]] = {}
    for component in source.components:
        local_names = tuple(variable.name for variable in component.variables)
        global_names = tuple(f"{component.name}.{name}" for name in local_names)
        for variable, global_name in zip(component.variables, global_names, strict=True):
            variables.append(
                DAEVariableBlock(
                    global_name,
                    variable.shape,
                    variable.maximum_derivative_order,
                    state_scale=variable.state_scale,
                    rate_scale=variable.rate_scale,
                )
            )
        name_map = dict(zip(local_names, global_names, strict=True))
        for equation in component.equations:
            # The source input layout declares which residual arity every equation uses.
            residual = (
                _AutonomousComponentResidual(
                    cast(AutonomousDAEEquationResidual, equation.residual),
                    local_names,
                    global_names,
                )
                if source.input_layout is None
                else _InputComponentResidual(
                    cast(InputDAEEquationResidual, equation.residual),
                    local_names,
                    global_names,
                )
            )
            assembled = _AssembledEquation(
                f"{component.name}.{equation.name}",
                residual,
                tuple(
                    DAEDerivativeIncidence(
                        name_map[edge.variable_name], edge.derivative_order
                    )
                    for edge in equation.incidence
                ),
            )
            append_equation(assembled, equation.residual_scale)
        for port in component.ports:
            ports[f"{component.name}.{port.name}"] = (component, port)
    variables_by_name = {value.name: value for value in variables}
    for connection_index, connection in enumerate(source.connections):
        bound = tuple(ports[port_id] for port_id in connection.port_ids)
        potential_counts = {len(port.potentials) for _, port in bound}
        flow_counts = {len(port.flows) for _, port in bound}
        if len(potential_counts) != 1 or len(flow_counts) != 1:
            raise ValueError(
                "Connected DAE ports must expose identical potential/flow arity."
            )
        reference_component, reference_port = bound[0]
        for port_position, (component, port) in enumerate(bound[1:], start=1):
            for coordinate, (left_local, right_local) in enumerate(
                zip(reference_port.potentials, port.potentials, strict=True)
            ):
                left = f"{reference_component.name}.{left_local}"
                right = f"{component.name}.{right_local}"
                if variables_by_name[left].shape != variables_by_name[right].shape:
                    raise ValueError(
                        "Connected potential variable shapes must match exactly."
                    )
                residual = _PotentialResidual(left, right)
                assembled = _AssembledEquation(
                    f"connection[{connection_index}].potential[{port_position},{coordinate}]",
                    (
                        residual
                        if source.input_layout is None
                        else _InputIgnoredResidual(residual)
                    ),
                    (
                        DAEDerivativeIncidence(left, 0),
                        DAEDerivativeIncidence(right, 0),
                    ),
                )
                append_equation(
                    assembled,
                    jnp.maximum(
                        variables_by_name[left].state_scale,
                        variables_by_name[right].state_scale,
                    ),
                )
        for coordinate in range(next(iter(flow_counts))):
            flow_variables = tuple(
                f"{component.name}.{port.flows[coordinate]}" for component, port in bound
            )
            if len({variables_by_name[name].shape for name in flow_variables}) != 1:
                raise ValueError("Connected flow variable shapes must match exactly.")
            residual = _FlowResidual(flow_variables, connection.orientations)
            flow_scale = variables_by_name[flow_variables[0]].state_scale
            for name in flow_variables[1:]:
                flow_scale = jnp.maximum(flow_scale, variables_by_name[name].state_scale)
            assembled = _AssembledEquation(
                f"connection[{connection_index}].flow[{coordinate}]",
                (
                    residual
                    if source.input_layout is None
                    else _InputIgnoredResidual(residual)
                ),
                tuple(DAEDerivativeIncidence(name, 0) for name in flow_variables),
            )
            append_equation(assembled, flow_scale)
    ordered_equations = tuple(sorted(equations, key=lambda value: value.name))
    return _Assembly(
        tuple(sorted(variables, key=lambda value: value.name)),
        ordered_equations,
        tuple(equation_scales[equation.name] for equation in ordered_equations),
        source.input_layout,
        source.source_id,
    )


def _maximum_matching(
    equations: tuple[_AssembledEquation, ...], variable_names: tuple[str, ...], /
) -> tuple[dict[str, str], tuple[str, ...], tuple[str, ...]]:
    adjacency = {
        equation.name: tuple(sorted({edge.variable_name for edge in equation.incidence}))
        for equation in equations
    }
    pair_left: dict[str, str] = {}
    pair_right: dict[str, str] = {}
    distance: dict[str, int] = {}

    def breadth_first() -> bool:
        queue: deque[str] = deque()
        for equation in sorted(adjacency):
            if equation not in pair_left:
                distance[equation] = 0
                queue.append(equation)
            else:
                distance[equation] = -1
        found = False
        while queue:
            equation = queue.popleft()
            for variable in adjacency[equation]:
                paired = pair_right.get(variable)
                if paired is None:
                    found = True
                elif distance[paired] < 0:
                    distance[paired] = distance[equation] + 1
                    queue.append(paired)
        return found

    def depth_first(equation: str) -> bool:
        for variable in adjacency[equation]:
            paired = pair_right.get(variable)
            if paired is None or (
                distance.get(paired, -1) == distance[equation] + 1 and depth_first(paired)
            ):
                pair_left[equation] = variable
                pair_right[variable] = equation
                return True
        distance[equation] = -1
        return False

    while breadth_first():
        for equation in sorted(adjacency):
            if equation not in pair_left:
                depth_first(equation)
    return (
        pair_left,
        tuple(sorted(set(adjacency) - set(pair_left))),
        tuple(sorted(set(variable_names) - set(pair_right))),
    )


_structural_assignment = jax.jit(hungarian_assignment_one)


def _minimum_differentiation_matching(
    equations: tuple[_AssembledEquation, ...],
    variables: tuple[DAEVariableBlock, ...],
    /,
) -> tuple[dict[str, str], tuple[str, ...], tuple[str, ...]]:
    """Match highest declared derivatives before differentiating constraints.

    Cardinality alone can match an energy equation to its algebraic flow and a
    temperature equality to its differential state. Differentiating that
    equality then removes a physical constraint even for an index-one system.
    First seek a zero-differentiation perfect matching using the sparse graph.
    Only genuinely differentiated, square systems need weighted assignment.
    """
    names = tuple(variable.name for variable in variables)
    orders = {variable.name: variable.maximum_derivative_order for variable in variables}
    if not any(orders.values()):
        return _maximum_matching(equations, names)
    highest = tuple(
        _AssembledEquation(
            equation.name,
            equation.residual,
            tuple(
                edge
                for edge in equation.incidence
                if edge.derivative_order == orders[edge.variable_name]
            ),
        )
        for equation in equations
    )
    matching = _maximum_matching(highest, names)
    if not matching[1] and not matching[2]:
        return matching
    cardinality = _maximum_matching(equations, names)
    if cardinality[1] or cardinality[2]:
        return cardinality
    indices = {name: index for index, name in enumerate(names)}
    costs = np.zeros((len(equations), len(names)), dtype=np.float64)
    valid = np.zeros(costs.shape, dtype=np.bool_)
    for row, equation in enumerate(equations):
        for edge in equation.incidence:
            column = indices[edge.variable_name]
            cost = max(orders[edge.variable_name] - edge.derivative_order, 0)
            if not valid[row, column] or cost < costs[row, column]:
                costs[row, column] = cost
            valid[row, column] = True
    columns, _, _, feasible, _ = _structural_assignment(
        jnp.asarray(costs), jnp.asarray(valid)
    )
    if not bool(feasible):
        raise RuntimeError(
            "Native weighted assignment rejected a fully matched DAE graph."
        )
    return (
        {
            equation.name: names[column]
            for equation, column in zip(equations, np.asarray(columns), strict=True)
        },
        (),
        (),
    )


def _strong_components(
    graph: Mapping[str, tuple[str, ...]], /
) -> tuple[tuple[str, ...], ...]:
    index = 0
    tarjan_stack: list[str] = []
    indices: dict[str, int] = {}
    lows: dict[str, int] = {}
    on_stack: set[str] = set()
    output: list[tuple[str, ...]] = []

    for start in sorted(graph):
        if start in indices:
            continue
        indices[start] = index
        lows[start] = index
        index += 1
        tarjan_stack.append(start)
        on_stack.add(start)
        call_stack: list[tuple[str, tuple[str, ...], int]] = [
            (start, graph.get(start, ()), 0)
        ]
        while call_stack:
            node, neighbors, edge_idx = call_stack[-1]
            if edge_idx < len(neighbors):
                call_stack[-1] = (node, neighbors, edge_idx + 1)
                target = neighbors[edge_idx]
                if target not in indices:
                    indices[target] = index
                    lows[target] = index
                    index += 1
                    tarjan_stack.append(target)
                    on_stack.add(target)
                    call_stack.append((target, graph.get(target, ()), 0))
                elif target in on_stack:
                    lows[node] = min(lows[node], indices[target])
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    lows[parent] = min(lows[parent], lows[node])
                if lows[node] == indices[node]:
                    component: list[str] = []
                    while True:
                        member = tarjan_stack.pop()
                        on_stack.remove(member)
                        component.append(member)
                        if member == node:
                            break
                    output.append(tuple(sorted(component)))
    return tuple(sorted(output, key=lambda values: values[0]))


def _native_dae_matching_and_scc(
    equations: tuple[_AssembledEquation, ...],
    variables: tuple[DAEVariableBlock, ...],
    /,
) -> tuple[
    dict[str, str],
    tuple[str, ...],
    tuple[str, ...],
    tuple[tuple[str, ...], ...],
]:
    eq_sorted = sorted(equations, key=lambda item: item.name)
    var_sorted = sorted(variables, key=lambda item: item.name)
    var_index = {value.name: idx for idx, value in enumerate(var_sorted)}
    max_orders = np.asarray(
        [value.maximum_derivative_order for value in var_sorted], dtype=np.int32
    )
    eq_offsets = np.empty((len(eq_sorted) + 1,), dtype=np.int64)
    eq_offsets[0] = 0
    flat_vars: list[int] = []
    flat_orders: list[int] = []
    for idx, equation in enumerate(eq_sorted):
        for edge in equation.incidence:
            flat_vars.append(var_index[edge.variable_name])
            flat_orders.append(edge.derivative_order)
        eq_offsets[idx + 1] = len(flat_vars)

    result = dae_matching_and_scc(
        len(eq_sorted),
        len(var_sorted),
        max_orders,
        eq_offsets,
        np.asarray(flat_vars, dtype=np.int32),
        np.asarray(flat_orders, dtype=np.int32),
    )
    eq_to_var_list = result.eq_to_var.tolist()
    var_to_eq_list = result.var_to_eq.tolist()
    matching = {
        eq_sorted[eq_idx].name: var_sorted[var_idx].name
        for eq_idx, var_idx in enumerate(eq_to_var_list)
        if var_idx >= 0
    }
    unmatched_equations = tuple(
        eq_sorted[eq_idx].name
        for eq_idx, var_idx in enumerate(eq_to_var_list)
        if var_idx < 0
    )
    unmatched_variables = tuple(
        var_sorted[var_idx].name
        for var_idx, eq_idx in enumerate(var_to_eq_list)
        if eq_idx < 0
    )
    scc_verts = result.scc_vertices.tolist()
    scc_offs = result.scc_offsets.tolist()
    components = tuple(
        tuple(
            var_sorted[var_idx].name
            for var_idx in scc_verts[scc_offs[i] : scc_offs[i + 1]]
        )
        for i in range(len(scc_offs) - 1)
    )
    return matching, unmatched_equations, unmatched_variables, components


def analyze_dae_structure(
    source: AcausalDAESource, policy: DAEStructuralPolicy, /
) -> DAEStructuralAnalysis:
    """Analyze a finite declared derivative graph; never probe an opaque residual."""
    if not isinstance(source, AcausalDAESource):
        raise TypeError("source must be an AcausalDAESource.")
    if not isinstance(policy, DAEStructuralPolicy):
        raise TypeError("policy must be a DAEStructuralPolicy.")
    assembly = _assemble(source)
    variable_names = tuple(value.name for value in assembly.variables)
    variable_by_name = {value.name: value for value in assembly.variables}
    native_components: tuple[tuple[str, ...], ...] | None = None
    if csr_compute_available():
        matching, unmatched_equations, unmatched_variables, native_components = (
            _native_dae_matching_and_scc(assembly.equations, assembly.variables)
        )
    else:
        matching, unmatched_equations, unmatched_variables = (
            _minimum_differentiation_matching(assembly.equations, assembly.variables)
        )
    equation_by_name = {value.name: value for value in assembly.equations}
    differentiations = []
    augmented = []
    for equation in assembly.equations:
        matched = matching.get(equation.name)
        edge_order = max(
            (
                edge.derivative_order
                for edge in equation.incidence
                if edge.variable_name == matched
            ),
            default=0,
        )
        count = (
            max(variable_by_name[matched].maximum_derivative_order - edge_order, 0)
            if matched is not None
            else 0
        )
        differentiations.append(count)
        augmented.append(
            tuple(
                (edge.variable_name, edge.derivative_order + count)
                for edge in equation.incidence
                if edge.derivative_order + count
                <= variable_by_name[edge.variable_name].maximum_derivative_order
            )
        )
    if native_components is not None:
        components = native_components
    else:
        graph: dict[str, list[str]] = {name: [] for name in variable_names}
        for equation_name, matched in matching.items():
            graph[matched].extend(
                edge.variable_name
                for edge in equation_by_name[equation_name].incidence
                if edge.variable_name != matched
            )
        components = _strong_components(
            {name: tuple(sorted(set(targets))) for name, targets in graph.items()}
        )
    block_order = tuple(name for component in components for name in component)
    if policy.tearing == "declared":
        unknown = set(policy.declared_tears) - set(variable_names)
        if unknown:
            raise ValueError(
                f"Declared tears reference unknown variables {sorted(unknown)}."
            )
        selected_tears = policy.declared_tears
    elif policy.tearing == "automatic":
        selected_tears = tuple(
            component[0] for component in components if len(component) > 1
        )
    else:
        selected_tears = ()
    maximum = max(differentiations, default=0)
    if len(assembly.equations) != len(assembly.variables):
        status = "nonsquare"
    elif unmatched_equations or unmatched_variables:
        status = "structurally-singular"
    elif maximum > policy.maximum_differentiations:
        status = "differentiation-capacity-exceeded"
    elif len(selected_tears) > policy.maximum_tears:
        status = "tear-capacity-exceeded"
    else:
        status = "success"
    structural_index = maximum + 1 if status == "success" else -1
    original = tuple(
        tuple((edge.variable_name, edge.derivative_order) for edge in equation.incidence)
        for equation in assembly.equations
    )
    analysis_id = canonical_fingerprint(
        {
            "kind": "dae-structural-analysis",
            "source": source.source_id,
            "policy": policy.policy_id,
            "variables": list(variable_names),
            "equations": [value.name for value in assembly.equations],
            "matching": sorted(matching.items()),
            "differentiations": differentiations,
            "tears": list(selected_tears),
            "status": status,
        }
    )
    return DAEStructuralAnalysis(
        variable_names,
        tuple(value.name for value in assembly.equations),
        original,
        tuple(augmented),
        tuple(sorted(matching.items())),
        tuple(differentiations),
        unmatched_equations,
        unmatched_variables,
        block_order,
        selected_tears,
        structural_index,
        "declared finite derivative incidence under quasi-regularity",
        status,
        analysis_id,
    )


def _execution_layout(
    variables: tuple[_DAEExecutionVariable, ...], /
) -> tuple[tuple[tuple[tuple[int, int], ...], ...], int]:
    offsets = []
    cursor = 0
    for variable in variables:
        block = []
        for _ in range(max(variable.maximum_derivative_order, 1)):
            block.append((cursor, cursor + variable.size))
            cursor += variable.size
        offsets.append(tuple(block))
    return tuple(offsets), cursor


def _jet_from_execution(
    variables: tuple[_DAEExecutionVariable, ...],
    offsets: tuple[tuple[tuple[int, int], ...], ...],
    state: Array,
    rate: Array,
    /,
) -> DAEJet:
    values = []
    for variable, blocks in zip(variables, offsets, strict=True):
        derivatives = [
            state[lower:upper].reshape(variable.shape) for lower, upper in blocks
        ]
        if variable.maximum_derivative_order > 0:
            lower, upper = blocks[-1]
            derivatives.append(rate[lower:upper].reshape(variable.shape))
        values.append(tuple(derivatives))
    return DAEJet(tuple(value.name for value in variables), tuple(values))


def _shifted_jet(jet: DAEJet, /) -> DAEJet:
    return DAEJet(
        jet.variable_names,
        tuple(
            tuple(
                derivatives[index + 1]
                if index + 1 < len(derivatives)
                else jnp.zeros_like(value)
                for index, value in enumerate(derivatives)
            )
            for derivatives in jet.derivatives
        ),
    )


def _total_derivative(
    residual: Callable[..., Array],
    count: int,
    time: Array,
    jet: DAEJet,
    runtime: tuple[Any, ...],
    /,
) -> Array:
    if count == 0:
        return jnp.asarray(residual(time, jet, *runtime))

    def previous(t: Array, values: tuple[tuple[Array, ...], ...]) -> Array:
        return _total_derivative(
            residual,
            count - 1,
            t,
            DAEJet(jet.variable_names, values),
            runtime,
        )

    shifted = _shifted_jet(jet)
    return jax.jvp(
        previous, (time, jet.derivatives), (jnp.ones_like(time), shifted.derivatives)
    )[1]


class _ReducedResidualCore(StrictModule):
    variables: tuple[_DAEExecutionVariable, ...]
    equations: tuple[_AssembledEquation, ...]
    offsets: tuple[tuple[tuple[int, int], ...], ...] = eqx.field(static=True)
    differentiations: tuple[int, ...] = eqx.field(static=True)

    def evaluate(
        self,
        time: Array,
        state: Array,
        state_rate: Array,
        runtime: tuple[Any, ...],
        /,
    ) -> Array:
        jet = _jet_from_execution(self.variables, self.offsets, state, state_rate)
        rows = [
            _total_derivative(equation.residual, count, time, jet, runtime).reshape((-1,))
            for equation, count in zip(self.equations, self.differentiations, strict=True)
        ]
        for variable, blocks in zip(self.variables, self.offsets, strict=True):
            for order in range(max(variable.maximum_derivative_order - 1, 0)):
                lower, upper = blocks[order]
                next_lower, next_upper = blocks[order + 1]
                rows.append(state_rate[lower:upper] - state[next_lower:next_upper])
        return jnp.concatenate(tuple(rows))


class _AutonomousReducedResidual(StrictModule):
    core: _ReducedResidualCore

    def __call__(
        self, time: Array, state: Array, state_rate: Array, args: Any, /
    ) -> Array:
        return self.core.evaluate(time, state, state_rate, (args,))


class _InputReducedResidual(StrictModule):
    core: _ReducedResidualCore

    def __call__(
        self,
        time: Array,
        state: Array,
        state_rate: Array,
        inputs: Array,
        args: Any,
        /,
    ) -> Array:
        return self.core.evaluate(time, state, state_rate, (inputs, args))


class _ResidualAuditCore(StrictModule):
    variables: tuple[_DAEExecutionVariable, ...]
    equations: tuple[_AssembledEquation, ...]
    offsets: tuple[tuple[tuple[int, int], ...], ...] = eqx.field(static=True)

    def evaluate(
        self,
        time: Array,
        state: Array,
        state_rate: Array,
        runtime: tuple[Any, ...],
        /,
    ) -> Array:
        jet = _jet_from_execution(self.variables, self.offsets, state, state_rate)
        return jnp.concatenate(
            tuple(
                equation.residual(time, jet, *runtime).reshape((-1,))
                for equation in self.equations
            )
        )


class _AutonomousResidualAudit(StrictModule):
    core: _ResidualAuditCore

    def __call__(
        self, time: Array, state: Array, state_rate: Array, args: Any = None, /
    ) -> Array:
        return self.core.evaluate(time, state, state_rate, (args,))


class _InputResidualAudit(StrictModule):
    core: _ResidualAuditCore

    def __call__(
        self,
        time: Array,
        state: Array,
        state_rate: Array,
        inputs: Array,
        args: Any = None,
        /,
    ) -> Array:
        return self.core.evaluate(time, state, state_rate, (inputs, args))


class _Reconstruction(StrictModule):
    variables: tuple[_DAEExecutionVariable, ...]
    offsets: tuple[tuple[tuple[int, int], ...], ...] = eqx.field(static=True)

    def __call__(self, state: ArrayLike, rate: ArrayLike, /) -> DAEJet:
        return _jet_from_execution(
            self.variables, self.offsets, jnp.asarray(state), jnp.asarray(rate)
        )


class ReducedDAECompilation(StrictModule, NonTrainableState):
    system: DifferentialAlgebraicSystem
    reconstruction: _Reconstruction
    residual_audit: Callable[..., Array]
    structure: DAEStructure
    fixed_state_mask: Array
    fixed_rate_mask: Array
    analysis: DAEStructuralAnalysis
    compilation_id: str = eqx.field(static=True)


def _sample_inputs(source: AcausalDAESource, inputs: ArrayLike | None, /) -> Array | None:
    if source.input_layout is None:
        if inputs is not None:
            raise ValueError("An autonomous AcausalDAESource does not accept inputs.")
        return None
    values = (
        jnp.ones(source.input_layout.shape) if inputs is None else jnp.asarray(inputs)
    )
    if values.shape != source.input_layout.shape:
        raise ValueError(
            f"inputs must have shape {source.input_layout.shape}; got {values.shape}."
        )
    if jnp.issubdtype(values.dtype, jnp.complexfloating):
        raise TypeError("Acausal DAE inputs must be real-valued.")
    if not jnp.issubdtype(values.dtype, jnp.inexact):
        values = values.astype("float64")
    return values


def _verify_declared_incidence(
    assembly: _Assembly, inputs: Array | None, args: Any, /
) -> None:
    names = tuple(value.name for value in assembly.variables)
    ones = tuple(
        tuple(
            jnp.ones(variable.shape) for _ in range(variable.maximum_derivative_order + 1)
        )
        for variable in assembly.variables
    )
    jet = DAEJet(names, ones)
    runtime = (args,) if assembly.input_layout is None else (inputs, args)
    edges: list[tuple[str, str, int]] = []
    violations: list[Array] = []
    for equation in assembly.equations:
        declared = {
            (edge.variable_name, edge.derivative_order) for edge in equation.incidence
        }
        for variable_index, variable in enumerate(assembly.variables):
            for order in range(variable.maximum_derivative_order + 1):
                tangent_values = tuple(
                    tuple(
                        jnp.ones_like(value)
                        if other_index == variable_index and derivative_index == order
                        else jnp.zeros_like(value)
                        for derivative_index, value in enumerate(derivatives)
                    )
                    for other_index, derivatives in enumerate(jet.derivatives)
                )
                action = jax.jvp(
                    lambda values: equation.residual(
                        jnp.asarray(1.0), DAEJet(names, values), *runtime
                    ),
                    (jet.derivatives,),
                    (tangent_values,),
                )[1]
                if (variable.name, order) not in declared:
                    edges.append((equation.name, variable.name, order))
                    violations.append(jnp.any(jnp.abs(action) > 1.0e-12))
    if violations:
        detected = jax.device_get(jnp.stack(violations)).tolist()
        for (equation_name, variable_name, order), violated in zip(
            edges, detected, strict=True
        ):
            if violated:
                raise ValueError(
                    f"Equation {equation_name!r} has an undeclared JVP "
                    f"incidence on {variable_name!r} derivative {order}."
                )


def compile_acausal_dae(
    source: AcausalDAESource,
    policy: DAEStructuralPolicy,
    /,
    *,
    inputs: ArrayLike | None = None,
    args: Any = None,
) -> ReducedDAECompilation:
    """Lower successful declared structural analysis into the canonical DAE runtime."""
    analysis = analyze_dae_structure(source, policy)
    if not analysis.successful:
        raise ValueError(
            "DAE structural analysis failed closed with status "
            f"{analysis.status!r}; unmatched equations="
            f"{analysis.unmatched_equations}, unmatched variables="
            f"{analysis.unmatched_variables}."
        )
    if analysis.selected_tears:
        raise ValueError("DAE tearing is not executable; compile with tearing='none'.")
    assembly = _assemble(source)
    sample_inputs = _sample_inputs(source, inputs)
    execution_variables = tuple(
        _DAEExecutionVariable(
            variable.name,
            variable.shape,
            variable.maximum_derivative_order,
        )
        for variable in assembly.variables
    )
    _verify_declared_incidence(assembly, sample_inputs, args)
    offsets, state_size = _execution_layout(execution_variables)
    sample_jet = DAEJet(
        tuple(value.name for value in assembly.variables),
        tuple(
            tuple(
                jnp.ones(value.shape) for _ in range(value.maximum_derivative_order + 1)
            )
            for value in assembly.variables
        ),
    )
    runtime = (args,) if source.input_layout is None else (sample_inputs, args)
    equation_values = tuple(
        jnp.asarray(equation.residual(jnp.asarray(1.0), sample_jet, *runtime))
        for equation in assembly.equations
    )
    equation_sizes = tuple(value.size for value in equation_values)
    matching = dict(analysis.matching)
    variable_by_name = {value.name: value for value in assembly.variables}
    equation_scale_rows = []
    for equation, value, residual_scale in zip(
        assembly.equations,
        equation_values,
        assembly.residual_scales,
        strict=True,
    ):
        matched = matching[equation.name]
        expected_shape = variable_by_name[matched].shape
        if value.shape != expected_shape:
            raise ValueError(
                f"Equation {equation.name!r} residual shape {value.shape} does not "
                f"match its structurally matched variable {matched!r} shape "
                f"{expected_shape}."
            )
        if residual_scale.shape not in ((), value.shape):
            raise ValueError(
                f"Equation {equation.name!r} residual_scale must be scalar or have residual shape {value.shape}."
            )
        equation_scale_rows.append(
            jnp.broadcast_to(residual_scale, value.shape).reshape((-1,))
        )
    if sum(equation_sizes) != sum(value.size for value in assembly.variables):
        raise ValueError("Original DAE residual and variable scalar counts must match.")
    residual_core = _ReducedResidualCore(
        execution_variables,
        assembly.equations,
        offsets,
        analysis.differentiation_counts,
    )
    residual = (
        _AutonomousReducedResidual(residual_core)
        if source.input_layout is None
        else _InputReducedResidual(residual_core)
    )
    variable_roles: list[DAERole] = []
    for variable in assembly.variables:
        role: DAERole = (
            "differential" if variable.maximum_derivative_order > 0 else "algebraic"
        )
        variable_roles.extend(
            [role] * variable.size * max(variable.maximum_derivative_order, 1)
        )
    equation_roles: list[DAERole] = []
    for equation, size in zip(assembly.equations, equation_sizes, strict=True):
        matched = variable_by_name[matching[equation.name]]
        role = "differential" if matched.maximum_derivative_order > 0 else "algebraic"
        equation_roles.extend([role] * size)
    for variable in assembly.variables:
        equation_roles.extend(
            ["differential"]
            * variable.size
            * max(variable.maximum_derivative_order - 1, 0)
        )
    structure = DAEStructure(
        tuple(variable_roles), equation_roles=tuple(equation_roles), component_axis=-1
    )
    state_scale = jnp.concatenate(
        tuple(
            variable.state_scale.reshape((-1,))
            for variable in assembly.variables
            for _ in range(max(variable.maximum_derivative_order, 1))
        )
    )
    rate_scale = jnp.concatenate(
        tuple(
            variable.rate_scale.reshape((-1,))
            for variable in assembly.variables
            for _ in range(max(variable.maximum_derivative_order, 1))
        )
    )
    residual_scale_rows = list(equation_scale_rows)
    for variable in assembly.variables:
        kinematic_scale = jnp.maximum(variable.state_scale, variable.rate_scale)
        residual_scale_rows.extend(
            kinematic_scale.reshape((-1,))
            for _ in range(max(variable.maximum_derivative_order - 1, 0))
        )
    residual_scale = jnp.concatenate(tuple(residual_scale_rows))
    system_id = f"reduced-dae:{analysis.analysis_id}"
    system = DifferentialAlgebraicSystem(
        residual,
        state_shape=(state_size,),
        structure=structure,
        input_layout=source.input_layout,
        state_scale=state_scale,
        state_rate_scale=rate_scale,
        residual_scale=residual_scale,
        system_id=system_id,
    )
    differential = structure.differential_variable_mask((state_size,))
    compilation_id = canonical_fingerprint(
        {
            "kind": "reduced-dae-compilation",
            "source": source.source_id,
            "analysis": analysis.analysis_id,
            "system": system_id,
        }
    )
    audit_core = _ResidualAuditCore(execution_variables, assembly.equations, offsets)
    residual_audit = (
        _AutonomousResidualAudit(audit_core)
        if source.input_layout is None
        else _InputResidualAudit(audit_core)
    )
    return ReducedDAECompilation(
        system,
        _Reconstruction(execution_variables, offsets),
        residual_audit,
        structure,
        differential,
        ~differential,
        analysis,
        compilation_id,
    )


__all__ = [
    "AcausalDAESource",
    "AutonomousDAEEquationResidual",
    "DAEComponent",
    "DAEConnection",
    "DAEDerivativeIncidence",
    "DAEEquationBlock",
    "DAEEquationResidual",
    "DAEJet",
    "InputDAEEquationResidual",
    "DAEPort",
    "DAEStructuralAnalysis",
    "DAEStructuralPolicy",
    "DAEVariableBlock",
    "ReducedDAECompilation",
    "analyze_dae_structure",
    "compile_acausal_dae",
]
