#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from typing import Any, final, Literal, Protocol, runtime_checkable, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from phydrax.typing import PyTree

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from ..typing import parse
from ._spaces import AbstractVectorSpace, PyTreeSpace


RematerializationPolicy: TypeAlias = Literal["store", "rematerialize"]


class LinearizationPolicy(StrictModule):
    rematerialization: RematerializationPolicy = eqx.field(static=True)

    def __init__(self, rematerialization: RematerializationPolicy = "store", /) -> None:
        rematerialization = parse(
            rematerialization, RematerializationPolicy, "rematerialization"
        )
        self.rematerialization = rematerialization


@final
class _LinearizedPullback(StrictModule):
    """Transpose the one prepared tangent only when an adjoint is requested."""

    source: AbstractVectorSpace
    pushforward: Callable[[PyTree[Any]], PyTree[Array]]

    def __call__(self, cotangent: PyTree[Any], /) -> PyTree[Array]:
        # A named boundary keeps JAX debug metadata independent of the stored tape.
        def evaluate_pushforward(tangent: PyTree[Any]) -> PyTree[Array]:
            return self.pushforward(tangent)

        transposed = jax.linear_transpose(evaluate_pushforward, self.source.zeros())
        return transposed(cotangent)[0]


class PreparedLinearization(StrictModule):
    """Reusable primal value, pushforward, and pullback at one fixed point."""

    source: AbstractVectorSpace
    target: AbstractVectorSpace
    point: PyTree[Array]
    primal: PyTree[Array]
    pushforward: Callable[[PyTree[Any]], PyTree[Array]]
    pullback: Callable[[PyTree[Any]], PyTree[Array]]
    auxiliary: Any
    policy: LinearizationPolicy
    linearization_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        source: AbstractVectorSpace,
        target: AbstractVectorSpace,
        point: PyTree[Array],
        primal: PyTree[Array],
        pushforward: Callable[[PyTree[Any]], PyTree[Array]],
        pullback: Callable[[PyTree[Any]], PyTree[Array]],
        policy: LinearizationPolicy,
        linearization_id: str,
        auxiliary: Any = None,
    ) -> None:
        self.source = source
        self.target = target
        self.point = point
        self.primal = primal
        self.pushforward = pushforward
        self.pullback = pullback
        self.auxiliary = auxiliary
        self.policy = policy
        self.linearization_id = linearization_id

    def jvp(self, tangent: PyTree[Any], /) -> PyTree[Array]:
        return self.target.validate(self.pushforward(self.source.validate(tangent)))

    def vjp(self, cotangent: PyTree[Any], /) -> PyTree[Array]:
        return self.source.validate(self.pullback(self.target.validate(cotangent)))


@runtime_checkable
class _OutputStructuredCallable(Protocol):
    @property
    def out_struct(self) -> PyTree[Any]: ...

    def __call__(self, point: PyTree[Any], /) -> PyTree[Any]: ...


def _restore_auxiliary_arrays(
    auxiliary: PyTree[Any], structure: PyTree[Any], /
) -> PyTree[Any]:
    def restore(value: Any, specification: Any) -> Any:
        if isinstance(specification, jax.ShapeDtypeStruct):
            result = jnp.asarray(value, dtype=specification.dtype)
            if result.shape != specification.shape:
                raise ValueError("Linearization auxiliary array shape changed.")
            return result
        return value

    return jax.tree.map(
        restore,
        auxiliary,
        structure,
        is_leaf=lambda value: isinstance(value, jax.ShapeDtypeStruct),
    )


def prepare_linearization(
    function: Callable[[PyTree[Any]], PyTree[Any]],
    point: PyTree[Any],
    /,
    *,
    source: AbstractVectorSpace | None = None,
    target: AbstractVectorSpace | None = None,
    has_aux: bool = False,
    policy: LinearizationPolicy | None = None,
    linearization_id: str | None = None,
) -> PreparedLinearization:
    """Evaluate once and retain reusable JVP/VJP actions.

    Auxiliary outputs retain their declared array/static roles, including
    constant boolean and integer diagnostic arrays. Static metadata is unchanged.
    """
    if not callable(function):
        raise TypeError("function must be callable.")
    policy_ = LinearizationPolicy() if policy is None else policy
    if not isinstance(policy_, LinearizationPolicy):
        raise TypeError("policy must be a LinearizationPolicy or None.")
    source_ = PyTreeSpace(point) if source is None else source
    if not isinstance(source_, AbstractVectorSpace):
        raise TypeError("source must be an AbstractVectorSpace or None.")
    point_ = source_.validate(point)
    converted = eqx.filter_closure_convert(function, source_.structure())

    def evaluate_converted(value: PyTree[Any]) -> PyTree[Any]:
        return converted(value)

    executed = (
        eqx.filter_checkpoint(converted)
        if policy_.rematerialization == "rematerialize"
        else evaluate_converted
    )
    if has_aux:
        if not isinstance(converted, _OutputStructuredCallable):
            raise TypeError("Closure conversion must retain its output structure.")
        output_structure = converted.out_struct
        if not isinstance(output_structure, tuple) or len(output_structure) != 2:
            raise ValueError("Auxiliary linearization must return (value, auxiliary).")
        primal, pushforward, auxiliary = jax.linearize(executed, point_, has_aux=True)
        # A closure-converted jaxpr can return constant array outputs as Python
        # literals. Restore only its declared array roles; metadata stays static.
        auxiliary = _restore_auxiliary_arrays(auxiliary, output_structure[1])
    else:
        primal, pushforward = jax.linearize(executed, point_)
        auxiliary = None
    pushforward = eqx.filter_closure_convert(pushforward, source_.structure())
    target_ = PyTreeSpace(primal) if target is None else target
    if not isinstance(target_, AbstractVectorSpace):
        raise TypeError("target must be an AbstractVectorSpace or None.")
    primal_ = target_.validate(primal)
    pullback = _LinearizedPullback(source_, pushforward)

    identifier = (
        canonical_fingerprint(
            {
                "kind": "prepared-linearization",
                "source": source_.space_id,
                "target": target_.space_id,
                "rematerialization": policy_.rematerialization,
            }
        )
        if linearization_id is None
        else str(linearization_id)
    )
    if not identifier:
        raise ValueError("linearization_id must be non-empty.")
    return PreparedLinearization(
        source=source_,
        target=target_,
        point=point_,
        primal=primal_,
        pushforward=pushforward,
        pullback=pullback,
        auxiliary=auxiliary,
        policy=policy_,
        linearization_id=identifier,
    )


__all__ = [
    "LinearizationPolicy",
    "PreparedLinearization",
    "RematerializationPolicy",
    "prepare_linearization",
]
