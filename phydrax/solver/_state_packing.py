#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Native complex-state policy and optional real-coordinate state packing."""

from __future__ import annotations

import math
from typing import Any, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from phydrax.typing import parse, PyTree

from .._dtype_names import precision_dtype_name
from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..linalg import (
    AbstractRealCoordinateMap,
    ArraySpace,
    ComplexCartesianCoordinates,
    prepare_real_coordinate_tree,
    RealCoordinateEvidence,
)
from ._temporal_events import (
    DifferentialEvent,
    DifferentialEventCondition,
    SteadyStateCondition,
)


ComplexStateStrategy: TypeAlias = Literal["native", "real_coordinates", "reject"]
RealizedComplexStateStrategy: TypeAlias = Literal["native", "real_coordinates"]


@final
class ComplexStatePolicy(StrictModule, NonTrainableState):
    """Select how complex differential states are represented during integration.

    Native Phydrax temporal solvers integrate complex states directly without
    coordinate packing, so ``strategy`` defaults to ``"native"``. Select
    ``"real_coordinates"`` to pack complex states into isometric real coordinates
    or ``"reject"`` to refuse complex states.
    """

    strategy: ComplexStateStrategy = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(self, strategy: ComplexStateStrategy = "native", /) -> None:
        resolved = parse(strategy, ComplexStateStrategy, "strategy")
        self.strategy = resolved
        self.policy_id = canonical_fingerprint(
            {
                "kind": "complex-state-policy",
                "strategy": resolved,
            }
        )


@final
class _PackedComplexLeaf(StrictModule):
    real: Array
    imag: Array

    def __init__(self, value: ArrayLike, /) -> None:
        array = jnp.asarray(value)
        if not jnp.iscomplexobj(array):
            raise TypeError("Packed argument leaves must be complex-valued.")
        self.real = jnp.real(array)
        self.imag = jnp.imag(array)


def _is_complex_arraylike(value: Any, /) -> bool:
    return bool(eqx.is_array_like(value) and jnp.iscomplexobj(value))


def _pack_complex_tree(tree: Any, /) -> Any:
    return jax.tree.map(
        lambda value: (
            _PackedComplexLeaf(value) if _is_complex_arraylike(value) else value
        ),
        tree,
        is_leaf=_is_complex_arraylike,
    )


def _unpack_complex_tree(tree: Any, /) -> Any:
    return jax.tree.map(
        lambda value: (
            jax.lax.complex(value.real, value.imag)
            if isinstance(value, _PackedComplexLeaf)
            else value
        ),
        tree,
        is_leaf=lambda value: isinstance(value, _PackedComplexLeaf),
    )


@final
class _PackedEventGuard(StrictModule):
    guard: Any
    state_adapter: _PreparedStateAdapter

    def __call__(self, t: Array, y: PyTree[Any], args: Any) -> Array:
        return jnp.asarray(
            self.guard(
                t,
                self.state_adapter.unpack_state(y),
                self.state_adapter.unpack_args(args),
            )
        )


@final
class _PackedEventReset(StrictModule):
    reset: Any
    state_adapter: _PreparedStateAdapter

    def __call__(self, t: Array, y: PyTree[Any], args: Any) -> PyTree[Array]:
        public_next = self.reset(
            t,
            self.state_adapter.unpack_state(y),
            self.state_adapter.unpack_args(args),
        )
        return self.state_adapter.pack_state(public_next, owner="Event reset state")


def _validate_real_coordinate_mode(
    shape: tuple[int, ...],
    coordinates: AbstractRealCoordinateMap | None,
    evidence: RealCoordinateEvidence | None,
    /,
) -> tuple[tuple[int, ...], bool]:
    if not isinstance(coordinates, AbstractRealCoordinateMap):
        raise TypeError("Real-coordinate mode requires a declared coordinate map.")
    if not isinstance(evidence, RealCoordinateEvidence):
        raise TypeError("Real-coordinate mode requires canonical evidence.")
    source_spec = coordinates.source_space.structure()
    coordinate_spec = coordinates.coordinate_space.structure()
    tree_mode = not isinstance(source_spec, jax.ShapeDtypeStruct)
    if not isinstance(coordinate_spec, jax.ShapeDtypeStruct):
        raise TypeError("Real-coordinate packing requires one flat array target.")
    if not tree_mode and tuple(source_spec.shape) != shape:
        raise ValueError("The coordinate-map source shape does not match the state.")
    if not jnp.issubdtype(coordinate_spec.dtype, jnp.floating):
        raise TypeError("Backend real coordinates must be real floating arrays.")
    return tuple(coordinate_spec.shape), tree_mode


@final
class _PreparedStateAdapter(StrictModule, NonTrainableState):
    """Immutable public-state to backend-coordinate conversion contract."""

    mode: RealizedComplexStateStrategy = eqx.field(static=True)
    state_shape: tuple[int, ...] = eqx.field(static=True)
    backend_shape: tuple[int, ...] = eqx.field(static=True)
    public_dtype: str = eqx.field(static=True)
    backend_dtype: str = eqx.field(static=True)
    tree_mode: bool = eqx.field(static=True)
    evidence: RealCoordinateEvidence | None
    coordinates: AbstractRealCoordinateMap | None

    def __init__(
        self,
        *,
        mode: RealizedComplexStateStrategy,
        state_shape: tuple[int, ...],
        public_dtype: str,
        backend_dtype: str,
        evidence: RealCoordinateEvidence | None,
        coordinates: AbstractRealCoordinateMap | None = None,
        tree_mode: bool = False,
    ) -> None:
        shape = tuple(state_shape)
        if any(size <= 0 for size in shape):
            raise ValueError("Temporal state shape must contain positive dimensions.")
        resolved_mode = parse(mode, RealizedComplexStateStrategy, "mode")
        if resolved_mode == "real_coordinates":
            backend_shape, resolved_tree = _validate_real_coordinate_mode(
                shape, coordinates, evidence
            )
        else:
            if coordinates is not None or evidence is not None:
                raise ValueError("Native mode cannot retain real-coordinate evidence.")
            backend_shape = shape
            resolved_tree = bool(tree_mode)
        self.mode = resolved_mode
        self.state_shape = shape
        self.backend_shape = backend_shape
        self.public_dtype = str(public_dtype)
        self.backend_dtype = str(backend_dtype)
        self.evidence = evidence
        self.coordinates = coordinates
        self.tree_mode = resolved_tree

    @property
    def active(self) -> bool:
        return self.mode == "real_coordinates"

    def _public_value(self, value: Any, owner: str, /) -> Any:
        if self.coordinates is None:
            if self.tree_mode:
                return jax.tree.map(jnp.asarray, value)
            array = jnp.asarray(value)
            if tuple(array.shape) != self.state_shape:
                raise ValueError(
                    f"{owner} must have public state shape {self.state_shape}; "
                    f"got {array.shape}."
                )
            return array.astype(jnp.dtype(self.public_dtype))
        if self.tree_mode:
            return self.coordinates.validate_state(value)
        array = jnp.asarray(value)
        if tuple(array.shape) != self.state_shape:
            raise ValueError(
                f"{owner} must have public state shape {self.state_shape}; "
                f"got {array.shape}."
            )
        return array.astype(jnp.dtype(self.public_dtype))

    def pack_state(self, value: Any, /, *, owner: str = "State") -> Any:
        public = self._public_value(value, owner)
        if self.coordinates is None:
            return public
        defect = self.coordinates.defect(public)
        leaves = tuple(jnp.asarray(leaf) for leaf in jax.tree.leaves(public))
        epsilon = max(float(jnp.finfo(leaf.real.dtype).eps) for leaf in leaves)
        predicate = ~jnp.isfinite(defect) | (defect > 128.0 * epsilon)
        checked = jax.tree.map(
            lambda leaf: eqx.error_if(
                leaf,
                predicate,
                f"{owner} violates its declared real-coordinate domain.",
            ),
            public,
        )
        return self.coordinates.to_real_coordinates(checked)

    def unpack_state(self, value: Any, /) -> Any:
        if self.coordinates is None:
            if self.tree_mode:
                return value
            array = jnp.asarray(value)
            if tuple(array.shape) != self.backend_shape:
                raise ValueError("Backend state does not match its prepared shape.")
            return array.astype(jnp.dtype(self.public_dtype))
        if self.tree_mode:
            return self.coordinates.from_real_coordinates(
                self.coordinates.validate_coordinates(value)
            )
        array = jnp.asarray(value)
        if tuple(array.shape) != self.backend_shape:
            raise ValueError(
                f"Packed backend state must have shape {self.backend_shape}; "
                f"got {array.shape}."
            )
        return self.coordinates.from_real_coordinates(array)

    def pack_tangent(
        self,
        value: ArrayLike,
        tangent_shape: tuple[int, ...],
        /,
        *,
        owner: str = "Tangent",
    ) -> Array:
        array = jnp.asarray(value)
        expected = tuple(tangent_shape)
        if tuple(array.shape) != expected:
            raise ValueError(
                f"{owner} must have public tangent shape {expected}; got {array.shape}."
            )
        if self.coordinates is None:
            return array.astype(jnp.dtype(self.public_dtype))
        if expected != self.state_shape:
            raise ValueError(
                "Real-coordinate packing requires equal point and tangent shapes "
                "unless a tangent coordinate map is declared."
            )
        return jnp.asarray(self.pack_state(array, owner=owner))

    def unpack_tangent(
        self,
        value: ArrayLike,
        tangent_shape: tuple[int, ...],
        /,
    ) -> Array:
        expected = tuple(tangent_shape)
        if self.coordinates is None:
            array = jnp.asarray(value)
            if tuple(array.shape) != expected:
                raise ValueError(
                    f"Backend tangent must have shape {expected}; got {array.shape}."
                )
            return array.astype(jnp.dtype(self.public_dtype))
        if expected != self.state_shape:
            raise ValueError(
                "Real-coordinate unpacking requires equal point and tangent shapes "
                "unless a tangent coordinate map is declared."
            )
        return jnp.asarray(self.unpack_state(value))

    def pack_diffusion(
        self,
        value: ArrayLike,
        noise_shape: tuple[int, ...],
        /,
        *,
        output_shape: tuple[int, ...] | None = None,
    ) -> Array:
        if self.tree_mode:
            raise ValueError(
                "PyTree stochastic diffusion requires a declared tree noise layout."
            )
        array = jnp.asarray(value)
        trailing = tuple(noise_shape)
        leading = self.state_shape if output_shape is None else tuple(output_shape)
        expected = leading + trailing
        if tuple(array.shape) != expected:
            raise ValueError(
                f"Diffusion must have public tangent-plus-noise shape {expected}; "
                f"got {array.shape}."
            )
        array = array.astype(jnp.dtype(self.public_dtype))
        if self.coordinates is None:
            return array
        if leading != self.state_shape:
            raise ValueError(
                "Real-coordinate diffusion packing requires equal point and tangent "
                "shapes unless a tangent coordinate map is declared."
            )
        noise_size = math.prod(trailing) if trailing else 1
        columns = array.reshape(leading + (noise_size,))
        packed = jax.vmap(
            self.coordinates.to_real_coordinates,
            in_axes=-1,
            out_axes=-1,
        )(columns)
        return packed.reshape(self.backend_shape + trailing)

    def unpack_values(self, value: Any, sample_rank: int, /) -> Any:
        rank = int(sample_rank)
        if self.coordinates is None:
            if self.tree_mode:
                return value
            array = jnp.asarray(value)
            if rank < 0 or rank > array.ndim:
                raise ValueError("sample_rank lies outside the saved backend value rank.")
            return array.astype(jnp.dtype(self.public_dtype))
        array = jnp.asarray(value)
        if rank < 0 or rank > array.ndim:
            raise ValueError("sample_rank lies outside the saved backend value rank.")
        if tuple(array.shape[rank:]) != self.backend_shape:
            raise ValueError(
                "Saved backend values do not end with the prepared coordinate shape."
            )
        sample_shape = tuple(array.shape[:rank])
        flattened = array.reshape((-1,) + self.backend_shape)
        public = jax.vmap(self.coordinates.from_real_coordinates)(flattened)
        if self.tree_mode:
            source_specs = self.coordinates.source_space.structure()
            return jax.tree.map(
                lambda leaf, spec: leaf.reshape(sample_shape + tuple(spec.shape)),
                public,
                source_specs,
            )
        return public.reshape(sample_shape + self.state_shape)

    def pack_args(self, args: Any, /) -> Any:
        return _pack_complex_tree(args) if self.active else args

    def unpack_args(self, args: Any, /) -> Any:
        return _unpack_complex_tree(args) if self.active else args

    def wrap_event(self, event: DifferentialEvent | None, /) -> DifferentialEvent | None:
        if event is None or not self.active:
            return event
        if not isinstance(event, DifferentialEvent):
            raise TypeError("wrap_event requires a DifferentialEvent or None.")
        wrapped_leaves: list[DifferentialEventCondition | SteadyStateCondition] = []
        for cond in event.flat_conditions:
            if isinstance(cond, SteadyStateCondition):
                wrapped_leaves.append(cond)
            else:
                wrapped_reset = (
                    None if cond.reset is None else _PackedEventReset(cond.reset, self)
                )
                wrapped_leaves.append(
                    DifferentialEventCondition(
                        _PackedEventGuard(cond.guard, self),
                        direction=cond.direction,
                        priority=cond.priority,
                        terminal=cond.terminal,
                        reset=wrapped_reset,
                        condition_id=cond.condition_id,
                    )
                )
        wrapped_tree = jax.tree.unflatten(event.condition_treedef, wrapped_leaves)
        return DifferentialEvent(
            wrapped_tree,
            root_method=event.root_method,
            root_termination=event.root_termination,
            simultaneous_tolerance=event.simultaneous_tolerance,
            grazing_tolerance=event.grazing_tolerance,
            minimum_event_separation=event.minimum_event_separation,
            maximum_events=event.maximum_events,
        )


def _default_complex_coordinates(
    state: Any,
    state_is_array: bool,
    shape: tuple[int, ...],
    public_dtype: str,
    leaves: tuple[Array, ...],
    /,
) -> AbstractRealCoordinateMap:
    if state_is_array:
        return ComplexCartesianCoordinates(
            ArraySpace(
                shape,
                dtype=leaves[0].dtype,
                space_id=canonical_fingerprint(
                    {
                        "kind": "temporal-complex-source-space",
                        "shape": list(shape),
                        "dtype": public_dtype,
                    }
                ),
            ),
            pair_axis=0,
        )
    maps = jax.tree.map(
        lambda leaf: (
            ComplexCartesianCoordinates(ArraySpace(leaf.shape, dtype=leaf.dtype))
            if jnp.issubdtype(leaf.dtype, jnp.complexfloating)
            else None
        ),
        state,
    )
    return prepare_real_coordinate_tree(state, maps)


def _validate_coordinates_and_geometry(
    state: Any,
    coordinates: AbstractRealCoordinateMap,
    state_coordinates: AbstractRealCoordinateMap | None,
    state_geometry: Any | None,
    /,
) -> str:
    if (
        state_geometry is not None
        and not state_geometry.trivial
        and state_coordinates is None
    ):
        raise ValueError(
            "Nontrivial state geometry requires an explicit linear real-coordinate map."
        )
    if state_geometry is not None:
        point = jnp.asarray(state)
        tangent = jnp.asarray(
            state_geometry.project_tangent(point, jnp.zeros_like(point))
        )
        if tangent.shape != point.shape:
            raise ValueError(
                "Unequal point and tangent spaces require native state storage "
                "until a tangent coordinate map is declared."
            )
    validated = coordinates.validate_state(state)
    defect = coordinates.defect(validated)
    validated = jax.tree.map(
        lambda leaf: eqx.error_if(
            leaf,
            ~jnp.isfinite(defect),
            "Real-coordinate state defect must be finite.",
        ),
        validated,
    )
    coordinates.coordinate_space.structure()
    coord_leaves = tuple(
        jnp.asarray(leaf)
        for leaf in jax.tree.leaves(coordinates.to_real_coordinates(validated))
    )
    if any(not jnp.issubdtype(leaf.dtype, jnp.floating) for leaf in coord_leaves):
        raise TypeError("Backend coordinates must be real floating arrays.")
    return coordinates.evidence.coordinate_dtype


def _resolve_complex_state_strategy(
    policy: ComplexStatePolicy | None,
    state_coordinates: AbstractRealCoordinateMap | None,
    complex_state: bool,
    default_complex_strategy: ComplexStateStrategy,
    /,
) -> ComplexStateStrategy:
    if policy is not None and not isinstance(policy, ComplexStatePolicy):
        raise TypeError("complex_state_policy must be ComplexStatePolicy or None.")
    if state_coordinates is not None and not isinstance(
        state_coordinates, AbstractRealCoordinateMap
    ):
        raise TypeError("state_coordinates must be AbstractRealCoordinateMap or None.")
    if policy is not None:
        effective: ComplexStateStrategy = policy.strategy
    elif state_coordinates is not None:
        effective = "real_coordinates"
    else:
        effective = parse(
            default_complex_strategy, ComplexStateStrategy, "default_complex_strategy"
        )
    if effective == "reject":
        if complex_state:
            raise ValueError("Complex temporal state was rejected by ComplexStatePolicy.")
        if state_coordinates is not None:
            raise ValueError(
                "ComplexStatePolicy(strategy='reject') cannot accept state_coordinates."
            )
    if effective == "native" and state_coordinates is not None:
        raise ValueError(
            "ComplexStatePolicy(strategy='native') cannot accept state_coordinates."
        )
    return effective


def _resolve_public_dtype(
    state_is_array: bool,
    state_coordinates: AbstractRealCoordinateMap | None,
    leaves: tuple[Array, ...],
    /,
) -> str:
    if not state_is_array and state_coordinates is not None:
        return state_coordinates.evidence.source_dtype
    return precision_dtype_name(leaves[0].dtype)


def prepare_state_adapter(
    initial_state: Any,
    policy: ComplexStatePolicy | None,
    state_coordinates: AbstractRealCoordinateMap | None,
    state_geometry: Any | None,
    /,
    *,
    default_complex_strategy: ComplexStateStrategy = "native",
) -> _PreparedStateAdapter:
    """Prepare native or real-coordinate state packing for one differential solve."""
    state_is_array = eqx.is_array_like(initial_state)
    state = (
        jnp.asarray(initial_state)
        if state_is_array
        else jax.tree.map(jnp.asarray, initial_state)
    )
    leaves = tuple(jnp.asarray(leaf) for leaf in jax.tree.leaves(state))
    if not leaves:
        raise ValueError("Differential state must contain array leaves.")
    complex_state = any(jnp.iscomplexobj(leaf) for leaf in leaves)
    effective_strategy = _resolve_complex_state_strategy(
        policy, state_coordinates, complex_state, default_complex_strategy
    )
    shape = tuple(state.shape) if state_is_array else (sum(leaf.size for leaf in leaves),)
    public_dtype = _resolve_public_dtype(state_is_array, state_coordinates, leaves)
    if effective_strategy != "real_coordinates" or (
        state_coordinates is None and not complex_state
    ):
        return _PreparedStateAdapter(
            mode="native",
            state_shape=shape,
            public_dtype=public_dtype,
            backend_dtype=public_dtype,
            evidence=None,
            tree_mode=not state_is_array,
        )

    coordinates = (
        state_coordinates
        if state_coordinates is not None
        else _default_complex_coordinates(
            state, state_is_array, shape, public_dtype, leaves
        )
    )
    backend_dtype = _validate_coordinates_and_geometry(
        state, coordinates, state_coordinates, state_geometry
    )
    resolved_shape = shape if state_is_array else coordinates.evidence.source_shape
    return _PreparedStateAdapter(
        mode="real_coordinates",
        state_shape=resolved_shape,
        public_dtype=coordinates.evidence.source_dtype,
        backend_dtype=backend_dtype,
        evidence=coordinates.evidence,
        coordinates=coordinates,
    )


def validate_real_backend_tree(tree: Any, /) -> None:
    """Assert that real-coordinate packing left no complex array leaves."""
    if any(
        eqx.is_array_like(value) and jnp.iscomplexobj(value)
        for value in jax.tree.leaves(tree)
    ):
        raise ValueError("Real-coordinate packing left a visible complex backend leaf.")


__all__ = [
    "ComplexStatePolicy",
    "ComplexStateStrategy",
    "RealizedComplexStateStrategy",
    "_PreparedStateAdapter",
    "prepare_state_adapter",
    "validate_real_backend_tree",
]
